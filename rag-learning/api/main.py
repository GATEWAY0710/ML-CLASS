"""
api/main.py - a FastAPI web API for the RAG system.

This turns the RAG pipeline (example 08) into a web service:

    POST /ask
        body: {"question": "How many vacation days do I get?"}
        response: {"answer": "...", "sources": [...]}

    GET /health
        checks that Ollama is running

Run it:
    python api/main.py
    (or: uvicorn api.main:app --reload)

Then open http://localhost:8000/docs for the interactive API browser.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from rag.chunking import chunk_recursive
from rag.embeddings import TextEmbedder
from rag.generator import OllamaGenerator
from rag.vector_store import FAISSVectorStore, StoredDocument

app = FastAPI(
    title="RAG Learning API",
    description="A simple RAG web service built from scratch.",
    version="1.0.0",
)


# ---------------------------------------------------------------------
# Request/response models
# ---------------------------------------------------------------------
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


# ---------------------------------------------------------------------
# Build the index once at startup
# ---------------------------------------------------------------------
def _build_index() -> tuple[TextEmbedder, FAISSVectorStore]:
    docs_dir = Path(__file__).resolve().parents[1] / "data" / "documents"
    chunks: list[StoredDocument] = []
    for path in sorted(docs_dir.glob("*")):
        if path.suffix.lower() not in (".md", ".txt"):
            continue
        text = path.read_text(encoding="utf-8")
        for i, chunk in enumerate(chunk_recursive(text, chunk_size=300, overlap=50)):
            chunks.append(
                StoredDocument(
                    id=f"{path.name}#{i}",
                    text=chunk,
                    metadata={"source": path.name, "chunk_index": i},
                )
            )
    embedder = TextEmbedder()
    store = FAISSVectorStore(dimension=embedder.dimension)
    store.add(chunks, embedder.embed_texts([c.text for c in chunks]))
    return embedder, store


embedder, store = _build_index()
generator = OllamaGenerator()


# ---------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------
@app.get("/health")
def health() -> dict:
    """Check that the API and Ollama are up."""
    return {
        "status": "ok",
        "ollama": generator.is_available(),
        "indexed_chunks": len(store),
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """Full RAG: retrieve relevant chunks, then generate an answer."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")

    if not generator.is_available():
        raise HTTPException(
            status_code=503,
            detail="Ollama is not running. Start the Ollama app and try again.",
        )

    # Retrieve.
    results = store.search(
        embedder.embed_text(request.question), top_k=request.top_k
    )
    context = [r.text for r in results]

    # Generate.
    answer = generator.generate(request.question, context)

    return AskResponse(
        question=request.question,
        answer=answer,
        sources=[
            Source(text=r.text, source=r.metadata["source"], score=r.score)
            for r in results
        ],
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)