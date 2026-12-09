from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.agents.graph import RepoMindAgent
from app.config import DATA_DIR, EMBEDDING_MODEL, GEMINI_API_KEY, GEMINI_MODEL
from app.ingestion.github_fetcher import fetch_repository_files
from app.rag.vector_store import CodeVectorStore

app = FastAPI(title="RepoMind AI", version="1.2.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = DATA_DIR.parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

store = CodeVectorStore(
    api_key=GEMINI_API_KEY,
    embedding_model=EMBEDDING_MODEL,
    index_root=DATA_DIR / "indexes",
)
agent = RepoMindAgent(
    api_key=GEMINI_API_KEY,
    model_name=GEMINI_MODEL,
)


class IngestRequest(BaseModel):
    repo_url: str = Field(..., min_length=3)
    max_files: int = Field(default=40, ge=1, le=100)


class QueryRequest(BaseModel):
    repo_slug: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=12)


class ReviewRequest(BaseModel):
    repo_slug: str = Field(..., min_length=1)
    focus: str = Field(default="bugs, edge cases, security")
    top_k: int = Field(default=6, ge=1, le=15)


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidates = [fenced.group(1)] if fenced else []
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(text[start : end + 1])
    for raw in candidates:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue
    return None


def _build_enriched_response(raw_answer: str, repo_slug: str, question: str) -> Dict[str, Any]:
    parsed = _extract_json_block(raw_answer)
    if parsed:
        answer_text = str(parsed.get("answer") or raw_answer).strip()
        diagram_text = str(parsed.get("architecture_diagram") or "").strip()
        raw_followups = parsed.get("follow_up_qa") or []
        follow_up_qa: List[Dict[str, str]] = []
        if isinstance(raw_followups, list):
            for item in raw_followups[:5]:
                if isinstance(item, dict) and item.get("question"):
                    follow_up_qa.append(
                        {
                            "question": str(item["question"]).strip(),
                            "answer": str(item.get("answer") or "Refer to the main answer above.").strip(),
                        }
                    )
        if not diagram_text:
            diagram_text = (
                f"[Client UI (HTML/JS)]\n"
                f"       │\n"
                f"       ▼\n"
                f"[FastAPI Backend (/query)]\n"
                f"       │\n"
                f"       ▼\n"
                f"[NumPy Vector Index: {repo_slug}]\n"
                f"       │\n"
                f"       ▼\n"
                f"[Gemini Agent -> Answer + Diagram + Follow-ups]"
            )
        if not follow_up_qa:
            follow_up_qa = [
                {
                    "question": f"How can {repo_slug} handle edge cases or errors better?",
                    "answer": "Add explicit input validation, guard clauses, and structured error handling around external calls.",
                },
                {
                    "question": f"Which files in {repo_slug} are most critical for maintenance?",
                    "answer": "Focus first on entry-point modules, core business logic, and configuration/state handlers.",
                },
            ]
        return {
            "answer": answer_text,
            "architecture_diagram": diagram_text,
            "follow_up_qa": follow_up_qa,
        }

    default_diagram = (
        f"[Browser / Mobile UI]\n"
        f"        │\n"
        f"        ▼\n"
        f"[FastAPI Server]\n"
        f"        │\n"
        f"        ▼\n"
        f"[Vector Search ({repo_slug})]\n"
        f"        │\n"
        f"        ▼\n"
        f"[Gemini LLM Response]"
    )
    default_followups = [
        {
            "question": f"What are the main components involved in: {question[:70]}?",
            "answer": "Check the cited files and functions in the main explanation to trace data flow step by step.",
        },
        {
            "question": "What edge cases or potential bugs should be tested first?",
            "answer": "Test empty/invalid inputs, boundary conditions, async/API failures, and state resets.",
        },
    ]
    return {
        "answer": raw_answer,
        "architecture_diagram": default_diagram,
        "follow_up_qa": default_followups,
    }


@app.get("/")
def serve_ui() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(index_path)


@app.post("/ingest")
def ingest_repository(payload: IngestRequest) -> Dict[str, Any]:
    clean_url = payload.repo_url.strip()
    if not clean_url:
        raise HTTPException(status_code=400, detail="Repository URL cannot be empty")
    try:
        repo_data = fetch_repository_files(clean_url, max_files=payload.max_files)
        owner = str(repo_data.get("owner") or "").strip()
        repo = str(repo_data.get("repo") or "").strip()
        fallback_slug = clean_url.rstrip("/").split("/")[-1].replace(".git", "")
        repo_slug = f"{owner}_{repo}".strip("_") if (owner or repo) else fallback_slug
        files = repo_data.get("files", [])
        chunk_count = store.index_files(files, repo_slug=repo_slug)
        return {
            "repo_slug": repo_slug,
            "branch": repo_data.get("branch", "main"),
            "file_count": repo_data.get("file_count", len(files)),
            "chunk_count": chunk_count,
            "languages": repo_data.get("languages", {}),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingest failed: {exc}") from exc


@app.post("/query")
def query_repository(payload: QueryRequest) -> Dict[str, Any]:
    slug = payload.repo_slug.strip()
    if not store.load_index(slug):
        raise HTTPException(status_code=404, detail=f"Index not found for repo_slug '{slug}'. Ingest it first.")
    try:
        matches = store.search(payload.question.strip(), top_k=payload.top_k)
        chunks_list = matches if isinstance(matches, list) else []
        structured_prompt = (
            f"{payload.question.strip()}\n\n"
            "Return your response as valid JSON with keys:\n"
            '1. "answer": clear markdown explanation with file/line citations.\n'
            '2. "architecture_diagram": concise ASCII flow diagram (max 12 lines) showing key modules/data flow.\n'
            '3. "follow_up_qa": list of 3 objects, each with "question" and "answer" for deeper learning.\n'
            "Do not wrap in extra commentary outside JSON."
        )
        result = agent.answer_question(
            question=structured_prompt,
            chunks=chunks_list,
        )
        raw_ans = result.get("answer") if isinstance(result, dict) else str(result)
        enriched = _build_enriched_response(raw_ans, slug, payload.question.strip())
        sources = result.get("sources") if isinstance(result, dict) and result.get("sources") else chunks_list
        return {
            "repo_slug": slug,
            "answer": enriched["answer"],
            "architecture_diagram": enriched["architecture_diagram"],
            "follow_up_qa": enriched["follow_up_qa"],
            "sources": sources,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"LLM query failed: {exc}") from exc


@app.post("/review")
def review_repository(payload: ReviewRequest) -> Dict[str, Any]:
    slug = payload.repo_slug.strip()
    if not store.load_index(slug):
        raise HTTPException(status_code=404, detail=f"Index not found for repo_slug '{slug}'. Ingest it first.")
    try:
        focus_text = payload.focus.strip() or "bugs, edge cases, security"
        matches = store.search(f"code review focus: {focus_text}", top_k=payload.top_k)
        chunks_list = matches if isinstance(matches, list) else []
        if focus_text and chunks_list:
            tagged_chunks = [
                {
                    **c,
                    "content": f"[Review Focus: {focus_text}]\n{c.get('content', '')}",
                }
                if isinstance(c, dict)
                else c
                for c in chunks_list
            ]
        else:
            tagged_chunks = chunks_list
        result = agent.review_code(chunks=tagged_chunks)
        review_text = result.get("review") if isinstance(result, dict) else str(result)
        sources = result.get("files_inspected") or result.get("sources") or chunks_list
        return {
            "repo_slug": slug,
            "review": review_text,
            "sources": sources,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Code review failed: {exc}") from exc