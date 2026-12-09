from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.agents.graph import RepoMindAgent
from app.config import DATA_DIR
from app.ingestion.github_fetcher import fetch_repository_files
from app.rag.vector_store import CodeVectorStore

STORES: Dict[str, CodeVectorStore] = {}


class IngestRequest(BaseModel):
    repo_url: str = Field(..., min_length=5)
    branch: str | None = None
    max_files: int = Field(default=50, ge=1, le=200)


class QueryRequest(BaseModel):
    repo_slug: str = Field(..., min_length=1)
    question: str = Field(..., min_length=2)
    top_k: int = Field(default=4, ge=1, le=10)


class ReviewRequest(BaseModel):
    repo_slug: str = Field(..., min_length=1)
    focus: str = Field(default="bugs, error handling, architecture", min_length=2)
    top_k: int = Field(default=6, ge=1, le=12)


def _preload_disk_indexes() -> None:
    index_root = DATA_DIR / "indexes"
    if not index_root.exists():
        return
    for entry in index_root.iterdir():
        if entry.is_dir():
            slug = entry.name
            if slug not in STORES:
                store = CodeVectorStore()
                if store.load_index(slug):
                    STORES[slug] = store


@asynccontextmanager
async def lifespan(_: FastAPI):
    _preload_disk_indexes()
    yield


app = FastAPI(title="RepoMind AI Backend", version="0.1.0", lifespan=lifespan)


def _get_store(repo_slug: str) -> CodeVectorStore:
    if repo_slug in STORES:
        return STORES[repo_slug]
    store = CodeVectorStore()
    if store.load_index(repo_slug):
        STORES[repo_slug] = store
        return store
    raise HTTPException(
        status_code=404,
        detail=f"Repository index '{repo_slug}' not found. Call /ingest first.",
    )


@app.get("/health")
def health_check() -> Dict[str, str]:
    return {"status": "ok", "service": "repomind-ai"}


@app.post("/ingest")
def ingest_repository(req: IngestRequest) -> Dict[str, object]:
    try:
        repo_data = fetch_repository_files(req.repo_url, branch=req.branch, max_files=req.max_files)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"GitHub fetch failed: {exc}") from exc

    repo_slug = f"{repo_data['owner']}_{repo_data['repo']}"
    store = CodeVectorStore()
    chunk_count = store.index_files(repo_data["files"], repo_slug=repo_slug)
    STORES[repo_slug] = store

    return {
        "repo_slug": repo_slug,
        "owner": repo_data["owner"],
        "repo": repo_data["repo"],
        "branch": repo_data["branch"],
        "file_count": repo_data["file_count"],
        "chunk_count": chunk_count,
        "languages": repo_data["languages"],
    }


@app.post("/query")
def query_repository(req: QueryRequest) -> Dict[str, object]:
    store = _get_store(req.repo_slug)
    chunks = store.search(req.question, top_k=req.top_k)
    try:
        agent = RepoMindAgent()
        return agent.answer_question(req.question, chunks)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"LLM query failed: {exc}") from exc


@app.post("/review")
def review_repository(req: ReviewRequest) -> Dict[str, object]:
    store = _get_store(req.repo_slug)
    chunks = store.search(req.focus, top_k=req.top_k)
    try:
        agent = RepoMindAgent()
        return agent.review_code(chunks)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"LLM review failed: {exc}") from exc


STATIC_DIR = Path(__file__).resolve().parents[1] / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")