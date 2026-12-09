from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import requests

from app.config import GITHUB_TOKEN

SUPPORTED_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".cpp", ".c", ".h", ".hpp",
    ".cs", ".go", ".rs", ".rb", ".php", ".html", ".css", ".scss", ".json",
    ".yaml", ".yml", ".toml", ".md", ".sql", ".sh", ".ps1", ".bat", ".txt"
}

SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build",
    ".next", ".idea", ".vscode", "coverage"
}

MAX_FILE_BYTES = 150_000  # 150 KB per file
MAX_FILES = 60


@dataclass
class RepoFile:
    path: str
    content: str
    extension: str
    size_bytes: int


def parse_github_url(repo_url: str) -> Tuple[str, str]:
    cleaned = repo_url.strip()
    if "](" in cleaned:
        cleaned = cleaned.split("](", 1)[-1].rstrip(")")
    cleaned = cleaned.strip("[]() ").rstrip("/")
    if cleaned.endswith(".git"):
        cleaned = cleaned[:-4]
    match = re.search(r"github\.com[:/]([^/]+)/([^/]+)$", cleaned)
    if not match:
        raise ValueError(f"Invalid GitHub repository URL: {repo_url}")
    return match.group(1), match.group(2)


def _github_headers() -> Dict[str, str]:
    headers = {"Accept": "application/vnd.github+json"}
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    return headers


def get_default_branch(owner: str, repo: str, timeout: int = 15) -> str:
    url = f"https://api.github.com/repos/{owner}/{repo}"
    resp = requests.get(url, headers=_github_headers(), timeout=timeout)
    if resp.status_code == 404:
        raise FileNotFoundError(f"Repository not found or private: {owner}/{repo}")
    resp.raise_for_status()
    return resp.json().get("default_branch", "main")


def _is_skipped_path(path: str) -> bool:
    parts = set(path.split("/"))
    return bool(parts.intersection(SKIP_DIRS))


def fetch_repository_files(
    repo_url: str,
    branch: Optional[str] = None,
    max_files: int = MAX_FILES,
    max_file_bytes: int = MAX_FILE_BYTES,
) -> Dict[str, object]:
    owner, repo = parse_github_url(repo_url)
    target_branch = branch or get_default_branch(owner, repo)

    tree_url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/{target_branch}?recursive=1"
    tree_resp = requests.get(tree_url, headers=_github_headers(), timeout=20)
    tree_resp.raise_for_status()
    tree_items = tree_resp.json().get("tree", [])

    fetched_files: List[RepoFile] = []
    language_counts: Dict[str, int] = {}

    for item in tree_items:
        if item.get("type") != "blob":
            continue
        path = item.get("path", "")
        size = int(item.get("size", 0))

        if not path or _is_skipped_path(path) or size > max_file_bytes:
            continue

        ext = "." + path.rsplit(".", 1)[-1].lower() if "." in path else ""
        if ext not in SUPPORTED_EXTENSIONS:
            continue

        raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{target_branch}/{path}"
        file_resp = requests.get(raw_url, timeout=15)
        if file_resp.status_code != 200:
            continue

        try:
            text = file_resp.content.decode("utf-8")
        except UnicodeDecodeError:
            continue

        fetched_files.append(
            RepoFile(path=path, content=text, extension=ext, size_bytes=len(file_resp.content))
        )
        language_counts[ext] = language_counts.get(ext, 0) + 1

        if len(fetched_files) >= max_files:
            break

    return {
        "owner": owner,
        "repo": repo,
        "branch": target_branch,
        "file_count": len(fetched_files),
        "languages": language_counts,
        "files": fetched_files,
    }