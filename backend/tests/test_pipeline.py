import numpy as np
from fastapi.testclient import TestClient

from app.ingestion.github_fetcher import RepoFile, parse_github_url
from app.main import STORES, app
from app.rag.vector_store import CodeVectorStore

client = TestClient(app)


def test_parse_github_url_variants():
    assert parse_github_url("https://github.com/octocat/Hello-World") == ("octocat", "Hello-World")
    assert parse_github_url("https://github.com/octocat/Hello-World.git/") == ("octocat", "Hello-World")
    assert parse_github_url("https://github.com/octocat/Hello-World") == ("octocat", "Hello-World")


def test_split_files_line_numbers():
    sample = [
        RepoFile(
            path="sample.py",
            content="def add(a, b):\n    return a + b\n\ndef mul(a, b):\n    return a * b\n",
            extension=".py",
            size_bytes=60,
        )
    ]
    store = CodeVectorStore()
    chunks = store.split_files(sample, chunk_size=35, chunk_overlap=5)
    assert len(chunks) >= 2
    assert chunks[0].file_path == "sample.py"
    assert chunks[0].start_line >= 1


def test_health_and_query_with_mock_store(monkeypatch):
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    store = CodeVectorStore()
    store.chunks = []
    STORES["demo_repo"] = store

    class DummyAgent:
        def answer_question(self, question, chunks):
            return {"mode": "qa", "question": question, "answer": "Mocked answer", "sources": []}

    monkeypatch.setattr("app.main.RepoMindAgent", DummyAgent)
    resp = client.post("/query", json={"repo_slug": "demo_repo", "question": "How does this work?"})
    assert resp.status_code == 200
    assert resp.json()["answer"] == "Mocked answer"
    STORES.pop("demo_repo", None)


def test_disk_persistence_across_restart(tmp_path):
    repo_slug = "demo_owner_sample-repo"
    store = CodeVectorStore(index_root=tmp_path)
    store.repo_slug = repo_slug
    store.chunks = store.split_files(
        [
            RepoFile(
                path="calc.py",
                content="def add(a, b):\n    return a + b\n",
                extension=".py",
                size_bytes=32,
            )
        ]
    )
    store.embeddings = np.ones((len(store.chunks), 4), dtype=np.float32)
    store.save_index(repo_slug)

    STORES.clear()
    reloaded = CodeVectorStore(index_root=tmp_path)
    assert reloaded.load_index(repo_slug) is True
    assert len(reloaded.chunks) == 1
    assert reloaded.chunks[0].file_path == "calc.py"
    assert reloaded.embeddings is not None
    assert reloaded.embeddings.shape == (1, 4)