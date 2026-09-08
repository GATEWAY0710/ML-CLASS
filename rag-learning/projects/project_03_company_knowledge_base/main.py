"""
Project 3 - Company Knowledge Base: FastAPI app.

Run it:
    python main.py

Then open http://localhost:8000/docs.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from knowledge_base import KnowledgeBase

app = FastAPI(title="Company Knowledge Base", version="1.0.0")

kb = KnowledgeBase()


class AskRequest(BaseModel):
    question: str
    top_k: int = 3


class Source(BaseModel):
    text: str
    source: str
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "ollama": kb.generator.is_available()}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")
    if not kb.generator.is_available():
        raise HTTPException(status_code=503, detail="Ollama is not running")

    result = kb.ask(request.question, top_k=request.top_k)
    return AskResponse(
        question=result["question"],
        answer=result["answer"],
        sources=[
            Source(text=s["text"], source=s["metadata"]["source"], score=s["score"])
            for s in result["sources"]
        ],
    )


@app.post("/retrieve")
def retrieve(request: AskRequest) -> dict:
    """Retrieval only (no generation) - useful for debugging."""
    results = kb.retrieve(request.question, top_k=request.top_k)
    return {
        "question": request.question,
        "sources": [
            {"text": s["text"], "source": s["metadata"]["source"], "score": s["score"]}
            for s in results
        ],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)