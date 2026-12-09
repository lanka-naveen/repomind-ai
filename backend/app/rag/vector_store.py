from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from google import genai
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import DATA_DIR, EMBEDDING_MODEL, GEMINI_API_KEY
from app.ingestion.github_fetcher import RepoFile


DEFAULT_EMBEDDING_MODEL = "models/gemini-embedding-001"


def _normalize_embedding_model(model_name: Optional[str]) -> str:
    cleaned = (model_name or "").strip().strip('"').strip("'")
    if not cleaned or "/" not in cleaned and not cleaned.startswith("gemini-"):
        return DEFAULT_EMBEDDING_MODEL
    if cleaned.startswith("models/"):
        return cleaned
    return f"models/{cleaned}"


@dataclass
class CodeChunk:
    chunk_id: str
    file_path: str
    start_line: int
    end_line: int
    content: str


class CodeVectorStore:
    def __init__(
        self,
        api_key: str = GEMINI_API_KEY,
        embedding_model: str = EMBEDDING_MODEL or DEFAULT_EMBEDDING_MODEL,
        index_root: Path = DATA_DIR / "indexes",
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.embedding_model = _normalize_embedding_model(embedding_model)
        self.index_root = Path(index_root)
        self.index_root.mkdir(parents=True, exist_ok=True)
        self._client: Optional[genai.Client] = None
        self.chunks: List[CodeChunk] = []
        self.embeddings: Optional[np.ndarray] = None
        self.repo_slug: Optional[str] = None

    def _get_client(self) -> genai.Client:
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is missing. Set it in Environment Variables or backend/.env")
        if self._client is None:
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def split_files(
        self,
        files: List[RepoFile],
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
    ) -> List[CodeChunk]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )
        chunks: List[CodeChunk] = []
        for f in files:
            text = f.content or ""
            if not text.strip():
                continue
            splits = splitter.split_text(text)
            cursor = 0
            for idx, part in enumerate(splits):
                found_at = text.find(part, cursor)
                if found_at == -1:
                    found_at = text.find(part)
                if found_at == -1:
                    start_line = 1
                    end_line = max(1, part.count("\n") + 1)
                else:
                    start_line = text.count("\n", 0, found_at) + 1
                    end_line = start_line + max(0, part.count("\n"))
                    cursor = found_at + len(part)
                chunks.append(
                    CodeChunk(
                        chunk_id=f"{f.path}::chunk_{idx}",
                        file_path=f.path,
                        start_line=start_line,
                        end_line=end_line,
                        content=part,
                    )
                )
        return chunks

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        client = self._get_client()
        vectors: List[List[float]] = []
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch = [t for t in texts[i : i + batch_size] if t and t.strip()]
            if not batch:
                continue
            res = client.models.embed_content(
                model=self.embedding_model,
                contents=batch,
            )
            for emb in res.embeddings:
                vectors.append(list(emb.values))
        if not vectors:
            return np.zeros((0, 0), dtype=np.float32)
        arr = np.array(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        return arr / norms

    def index_files(self, files: List[RepoFile], repo_slug: str) -> int:
        self.repo_slug = repo_slug
        self.chunks = self.split_files(files)
        if not self.chunks:
            self.embeddings = np.zeros((0, 0), dtype=np.float32)
            self.save_index(repo_slug)
            return 0
        self.embeddings = self._embed_texts([c.content for c in self.chunks])
        self.save_index(repo_slug)
        return len(self.chunks)

    def has_index(self, repo_slug: str) -> bool:
        target_dir = self.index_root / repo_slug
        return (target_dir / "chunks.json").exists() and (target_dir / "embeddings.npy").exists()

    def save_index(self, repo_slug: str) -> Path:
        target_dir = self.index_root / repo_slug
        target_dir.mkdir(parents=True, exist_ok=True)
        with (target_dir / "chunks.json").open("w", encoding="utf-8") as fh:
            json.dump([asdict(c) for c in self.chunks], fh, indent=2)
        if self.embeddings is not None and self.embeddings.size > 0:
            np.save(target_dir / "embeddings.npy", self.embeddings)
        return target_dir

    def load_index(self, repo_slug: str) -> bool:
        target_dir = self.index_root / repo_slug
        chunks_file = target_dir / "chunks.json"
        emb_file = target_dir / "embeddings.npy"
        if not chunks_file.exists():
            return False
        with chunks_file.open("r", encoding="utf-8") as fh:
            raw_chunks = json.load(fh)
        self.chunks = [CodeChunk(**item) for item in raw_chunks]
        self.embeddings = np.load(emb_file, allow_pickle=False) if emb_file.exists() else None
        self.repo_slug = repo_slug
        return True

    def search(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        if not self.chunks or self.embeddings is None or self.embeddings.size == 0:
            return []
        q_vecs = self._embed_texts([query])
        if q_vecs.size == 0:
            return []
        q_vec = q_vecs[0]
        scores = self.embeddings @ q_vec
        top_indices = np.argsort(-scores)[:top_k]
        results: List[Dict[str, Any]] = []
        for idx in top_indices:
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "file_path": chunk.file_path,
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                    "content": chunk.content,
                    "score": float(scores[int(idx)]),
                }
            )
        return results