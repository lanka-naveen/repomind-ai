# RepoMind AI

RAG-based GitHub codebase assistant built with **FastAPI**, **Google GenAI** (`gemini-embedding-001` & `RepoMindAgent`), **NumPy** vector search, persistent disk indexing, and a custom single-file frontend (`static/index.html`).

## Architecture & Features

- **Ingestion (`/ingest`):** Fetches repository files from GitHub, splits code into line-tracked chunks (`CodeChunk`), generates normalized embeddings, and persists `chunks.json` + `embeddings.npy` under `data/indexes/<owner>_<repo>/`.
- **Disk Persistence & Lifespan Preload:** Automatically loads saved repository indexes on startup via FastAPI `lifespan` and on demand via `_get_store(repo_slug)`.
- **Code Q&A (`/query`) & Code Review (`/review`):** Retrieves top-k matching chunks and runs `RepoMindAgent` to return answers, reviews, and file/line citations.
- **Web UI (`/`):** Serves `static/index.html` with interactive mode switching and chase animations.

## Local Setup (Windows PowerShell)

```powershell
cd E:\repomind-ai\backend
.\.venv\Scripts\Activate.ps1