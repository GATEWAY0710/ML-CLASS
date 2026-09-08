"""
Project 3 - Company Knowledge Base.

A retrieval class that combines hybrid search (dense + BM25 + RRF) with
cross-encoder reranking. Used by main.py (the FastAPI app).

Usage (as a library):
    from knowledge_base import KnowledgeBase
    kb = KnowledgeBase()
    results = kb.retrieve("What is the password policy?", top_k=3)
"""

from __future__ import annotations

import re
from pathlib import Path

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from rag.chunking import chunk_recursive
from rag.embeddings import TextEmbedder
from rag.generator import OllamaGenerator
from rag.vector_store import FAISSVectorStore, StoredDocument


def _tokenize(text: str) -> list[str]:
    """Lowercase and split into words."""
    return re.findall(r"[a-z0-9]+", text.lower())


class KnowledgeBase:
    """Hybrid retrieval + reranking + generation over the company docs."""

    def __init__(self, rerank: bool = False):
        """
        rerank=True enables cross-encoder reranking.

        Note: the default reranker (ms-marco-MiniLM-L-12-v2) is trained on
        web search data and may NOT improve results on your domain. Try
        both settings and keep what scores better on your eval set.
        """
        self.rerank = rerank
        self.embedder = TextEmbedder()
        self.generator = OllamaGenerator()

        # Load + chunk the documents.
        docs_dir = Path(__file__).resolve().parents[2] / "data" / "documents"
        self.chunks: list[StoredDocument] = []
        for path in sorted(docs_dir.glob("*")):
            if path.suffix.lower() not in (".md", ".txt"):
                continue
            text = path.read_text(encoding="utf-8")
            for i, chunk in enumerate(chunk_recursive(text, chunk_size=300, overlap=50)):
                self.chunks.append(
                    StoredDocument(
                        id=f"{path.name}#{i}",
                        text=chunk,
                        metadata={"source": path.name, "chunk_index": i},
                    )
                )

        # Dense index.
        self.store = FAISSVectorStore(dimension=self.embedder.dimension)
        self.store.add(self.chunks, self.embedder.embed_texts([c.text for c in self.chunks]))

        # Sparse index.
        self.bm25 = BM25Okapi([_tokenize(c.text) for c in self.chunks])

        # Reranker (loaded lazily to keep startup fast).
        self._reranker: CrossEncoder | None = None

    # ------------------------------------------------------------------
    def _dense(self, query: str, top_k: int) -> list[tuple[int, float]]:
        results = self.store.search(self.embedder.embed_text(query), top_k=top_k)
        id_to_index = {c.id: i for i, c in enumerate(self.chunks)}
        return [(id_to_index[r.id], r.score) for r in results]

    def _dense_scores(self, query: str) -> dict[int, float]:
        """Map chunk index -> dense similarity score (for reporting)."""
        results = self.store.search(self.embedder.embed_text(query), top_k=len(self.chunks))
        id_to_index = {c.id: i for i, c in enumerate(self.chunks)}
        return {id_to_index[r.id]: r.score for r in results}

    def _sparse(self, query: str, top_k: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(_tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [(i, scores[i]) for i in ranked[:top_k]]

    def _rrf(self, *ranked_lists: list[tuple[int, float]], k: int = 60) -> list[int]:
        scores: dict[int, float] = {}
        for ranked in ranked_lists:
            for rank, (idx, _score) in enumerate(ranked):
                scores[idx] = scores.get(idx, 0.0) + 1.0 / (rank + k)
        return sorted(scores, key=scores.get, reverse=True)

    # ------------------------------------------------------------------
    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """Hybrid retrieval + optional reranking. Returns chunk dicts."""
        # Stage 1: hybrid (dense + sparse + RRF), generous top_k.
        candidates = self._rrf(
            self._dense(query, top_k=10),
            self._sparse(query, top_k=10),
        )[:10]

        # Dense scores for reporting.
        dense_scores = self._dense_scores(query)

        # Stage 2: rerank with a cross-encoder.
        if self.rerank:
            if self._reranker is None:
                self._reranker = CrossEncoder("ms-marco-MiniLM-L-12-v2")
            pairs = [(query, self.chunks[i].text) for i in candidates]
            scores = self._reranker.predict(pairs)
            ranked = sorted(zip(candidates, scores), key=lambda p: p[1], reverse=True)
            candidates = [i for i, _ in ranked[:top_k]]
        else:
            candidates = candidates[:top_k]

        return [
            {
                "text": self.chunks[i].text,
                "metadata": self.chunks[i].metadata,
                "score": dense_scores.get(i, 0.0),
            }
            for i in candidates
        ]

    # ------------------------------------------------------------------
    def ask(self, question: str, top_k: int = 3) -> dict:
        """Full RAG: retrieve + generate. Returns answer and sources."""
        results = self.retrieve(question, top_k=top_k)
        context = [r["text"] for r in results]
        answer = self.generator.generate(question, context)
        return {"question": question, "answer": answer, "sources": results}


if __name__ == "__main__":
    kb = KnowledgeBase()
    result = kb.ask("What is the password policy?")
    print("Question:", result["question"])
    print("Answer:  ", result["answer"])
    print("Sources:")
    for s in result["sources"]:
        print(f"  - {s['metadata']['source']}  {s['text'][:60]}...")