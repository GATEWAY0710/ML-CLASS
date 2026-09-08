"""
vector_store.py - stores vectors and searches them.

A vector store is a database for vectors. You give it:
    - a vector (the numbers that represent a piece of text)
    - an id (a unique name for that piece of text)
    - metadata (extra info like the source file and page number)

Later you ask it: "here is a query vector, which stored vectors are
closest to it?" It returns the closest ones (the most similar texts).

This module provides a FAISS-based vector store. FAISS is a library from
Meta for fast similarity search. We use it because it is simple, fast,
and runs entirely on your machine.

We also provide a Qdrant-based store (a real vector database) and a
pgvector-based store (vectors inside PostgreSQL). See examples 05 and 08.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np


@dataclass
class StoredDocument:
    """One piece of text stored in the vector store."""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    """One result returned by a similarity search."""

    id: str
    text: str
    metadata: dict[str, Any]
    score: float  # similarity score (higher = more similar)


class FAISSVectorStore:
    """
    A simple vector store built on FAISS.

    Usage:
        store = FAISSVectorStore(dimension=384)
        store.add(documents, vectors)
        results = store.search(query_vector, top_k=3)
    """

    def __init__(self, dimension: int):
        import faiss

        self.dimension = dimension
        # IndexFlatIP = "Index, Flat, Inner Product".
        #   Index    -> a FAISS index (a structure for fast search)
        #   Flat     -> we compare against every vector (exact, no approximation)
        #   Inner Product -> similarity = dot product. Because our embeddings
        #                    are normalized (length 1), dot product == cosine.
        self.index = faiss.IndexFlatIP(dimension)
        self.documents: dict[str, StoredDocument] = {}

    # ------------------------------------------------------------------
    def add(self, documents: Iterable[StoredDocument], vectors: np.ndarray) -> None:
        """
        Store documents together with their vectors.

        documents: the text pieces (each with an id and metadata).
        vectors:   a numpy array of shape (num_documents, dimension).
                   vectors[i] must be the embedding of documents[i].
        """
        docs = list(documents)
        vectors = np.asarray(vectors, dtype=np.float32)

        if len(docs) != vectors.shape[0]:
            raise ValueError(
                f"Got {len(docs)} documents but {vectors.shape[0]} vectors."
            )
        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Vectors have dimension {vectors.shape[1]}, "
                f"expected {self.dimension}."
            )

        # FAISS keeps its own internal ids (0, 1, 2, ...).
        start_id = self.index.ntotal
        self.index.add(vectors)

        # We keep a map from FAISS internal id -> our document.
        for i, doc in enumerate(docs):
            self.documents[start_id + i] = doc

    # ------------------------------------------------------------------
    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        """
        Find the top_k stored documents most similar to query_vector.

        Returns a list of SearchResult, sorted from most to least similar.
        """
        if self.index.ntotal == 0:
            return []

        query = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        # faiss.search returns (scores, internal_ids)
        scores, ids = self.index.search(query, top_k)

        results: list[SearchResult] = []
        for score, internal_id in zip(scores[0], ids[0]):
            if internal_id == -1:  # -1 means "no result"
                continue
            doc = self.documents[int(internal_id)]
            results.append(
                SearchResult(
                    id=doc.id,
                    text=doc.text,
                    metadata=doc.metadata,
                    score=float(score),
                )
            )
        return results

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self.index.ntotal

    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        """Save the index and documents to disk so we can reload later."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        import faiss

        faiss.write_index(self.index, str(path.with_suffix(".faiss")))
        payload = {
            doc_id: {"text": doc.text, "metadata": doc.metadata}
            for doc_id, doc in self.documents.items()
        }
        with open(path.with_suffix(".json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path) -> "FAISSVectorStore":
        """Load a previously saved store."""
        import faiss

        path = Path(path)
        store = cls.__new__(cls)
        store.index = faiss.read_index(str(path.with_suffix(".faiss")))
        store.dimension = store.index.d
        store.documents = {}
        with open(path.with_suffix(".json"), "r", encoding="utf-8") as f:
            payload = json.load(f)
        for internal_id, data in payload.items():
            store.documents[int(internal_id)] = StoredDocument(
                id=data["text"][:40],  # placeholder; real id stored in metadata
                text=data["text"],
                metadata=data["metadata"],
            )
        return store


if __name__ == "__main__":
    # Quick self-test: store 3 fake vectors and search.
    store = FAISSVectorStore(dimension=4)
    docs = [
        StoredDocument(id="a", text="Python tutorial", metadata={"source": "a.txt"}),
        StoredDocument(id="b", text="Cooking rice", metadata={"source": "b.txt"}),
        StoredDocument(id="c", text="Python advanced", metadata={"source": "c.txt"}),
    ]
    vectors = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    store.add(docs, vectors)
    print(f"Stored {len(store)} documents.")
    results = store.search(np.array([1.0, 0.0, 0.0, 0.0]), top_k=2)
    for r in results:
        print(f"  score={r.score:.3f}  id={r.id}  text={r.text}")