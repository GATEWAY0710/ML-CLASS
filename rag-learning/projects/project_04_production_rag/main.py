"""
Project 4 - Production RAG: FastAPI app with request logging.

Run it:
    python main.py

Endpoints:
    GET  /health   - status + indexed chunk count
    POST /ask      - full RAG (answer + sources)
    GET  /logs     - recent requests (question, latency, sources used)
"""

from __future__ import annotations

import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from qdrant_store import QdrantVectorStore

from rag.chunking import chunk_recursive
from rag.embeddings import TextEmbedder
from rag.generator import OllamaGenerator
from rag.vector_store import StoredDocument

app = FastAPI(title="Production RAG", version="1.0.0")

# In-memory request log (a real system would use a database).
request_log: list[dict] = []


# ---------------------------------------------------------------------
# Build the index at startup
# ---------------------------------------------------------------------
def _build_index() -> tuple[TextEmbedder, QdrantVectorStore]:
    docs_dir = Path(__file__).resolve().parents[2] / "data" / "documents"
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
    store = QdrantVectorStore(dimension=embedder.dimension)
    store.add(chunks, embedder.embed_texts([c.text for c in chunks]))
    return embedder, store


embedder, store = _build_index()
generator = OllamaGenerator()


# ---------------------------------------------------------------------
# Models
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
# Endpoints
# ---------------------------------------------------------------------
@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "ollama": generator.is_available(),
        "indexed_chunks": len(store),
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")
    if not generator.is_available():
        raise HTTPException(status_code=503, detail="Ollama is not running")

    start = time.perf_counter()

    # Retrieve.
    results = store.search(embedder.embed_text(request.question), top_k=request.top_k)
    context = [r.text for r in results]

    # Generate.
    answer = generator.generate(request.question, context)

    latency = time.perf_counter() - start

    # Log the request.
    request_log.append({
        "question": request.question,
        "answer": answer,
        "latency_s": round(latency, 3),
        "sources": [r.metadata["source"] for r in results],
        "top_score": round(results[0].score, 3) if results else None,
    })

    return AskResponse(
        question=request.question,
        answer=answer,
        sources=[
            Source(text=r.text, source=r.metadata["source"], score=r.score)
            for r in results
        ],
    )


@app.get("/logs")
def logs() -> dict:
    """Recent requests with latency and sources used."""
    return {"count": len(request_log), "requests": request_log[-20:]}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)