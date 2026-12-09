from __future__ import annotations

from typing import Any, Dict, List
from google import genai

from app.config import GEMINI_API_KEY, GEMINI_MODEL


class RepoMindAgent:
    def __init__(self, api_key: str = GEMINI_API_KEY, model_name: str = GEMINI_MODEL) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing. Set it in E:\\repomind-ai\\backend\\.env")
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

    def _format_context(self, chunks: List[Dict[str, Any]]) -> str:
        if not chunks:
            return "No relevant code chunks retrieved."
        formatted: List[str] = []
        for item in chunks:
            formatted.append(
                f"--- File: {item.get('file_path')} (Lines {item.get('start_line')}-{item.get('end_line')}, score={item.get('score', 0):.3f}) ---\n"
                f"{item.get('content', '')}"
            )
        return "\n\n".join(formatted)

    def _generate(self, prompt: str) -> str:
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
        )
        return (response.text or "").strip()

    def answer_question(self, question: str, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        context = self._format_context(chunks)
        prompt = (
            "You are RepoMind AI, a careful software engineering assistant.\n"
            "Answer the user's question strictly using the provided repository code snippets.\n"
            "Always cite exact file paths and line numbers when available.\n"
            "If the context does not contain enough information, say what is missing clearly.\n\n"
            f"Question:\n{question}\n\n"
            f"Retrieved Repository Context:\n{context}"
        )
        answer = self._generate(prompt)
        return {
            "mode": "qa",
            "question": question,
            "answer": answer,
            "sources": [
                {
                    "file_path": c.get("file_path"),
                    "start_line": c.get("start_line"),
                    "end_line": c.get("end_line"),
                    "score": c.get("score"),
                }
                for c in chunks
            ],
        }

    def review_code(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        context = self._format_context(chunks)
        prompt = (
            "You are a senior software engineer performing a concise code review.\n"
            "Inspect the provided repository snippets and list:\n"
            "1. Potential bugs or edge cases\n"
            "2. Security, error handling, or performance concerns\n"
            "3. Actionable improvements with file paths\n\n"
            f"Repository Snippets:\n{context}"
        )
        review = self._generate(prompt)
        return {
            "mode": "review",
            "review": review,
            "files_inspected": sorted({str(c.get("file_path")) for c in chunks if c.get("file_path")}),
        }