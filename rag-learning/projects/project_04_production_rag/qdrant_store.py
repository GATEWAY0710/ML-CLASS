"""
Project 4 - Production RAG: a Qdrant-backed vector store.

This is a drop-in replacement for FAISSVectorStore that uses Qdrant.
It supports the same interface: add(), search(), __len__().

Qdrant runs in-memory by default (QDRANT_IN_MEMORY=true in .env).
Set QDRANT_IN_MEMORY=false and QDRANT_URL to use a real server.
"""

from __future__ import annotations

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from rag.config import get_settings
from rag.vector_store import SearchResult, StoredDocument


class QdrantVectorStore:
    """A Qdrant-backed vector store with the same API as FAISSVectorStore."""

    def __init__(self, dimension: int, collection: str = "production_rag"):
        settings = get_settings()
        if settings.qdrant_in_memory:
            self.client = QdrantClient(":memory:")
        else:
            self.client = QdrantClient(url=settings.qdrant_url)

        self.collection = collection
        self.dimension = dimension

        # Recreate the collection so the store starts clean.
        if self.client.collection_exists(collection):
            self.client.delete_collection(collection_name=collection)
        self.client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
        )

    # ------------------------------------------------------------------
    def add(self, documents: list[StoredDocument], vectors) -> None:
        """Store documents with their vectors."""
        points = [
            PointStruct(
                id=i,  # Qdrant needs integer or UUID ids
                vector=vectors[i].tolist(),
                payload={
                    "doc_id": d.id,
                    "text": d.text,
                    **d.metadata,
                },
            )
            for i, d in enumerate(documents)
        ]
        self.client.upsert(collection_name=self.collection, points=points)

    # ------------------------------------------------------------------
    def search(self, query_vector, top_k: int = 5) -> list[SearchResult]:
        """Find the top_k closest vectors."""
        results = self.client.query_points(
            collection_name=self.collection,
            query=query_vector.tolist(),
            limit=top_k,
        ).points

        return [
            SearchResult(
                id=hit.payload["doc_id"],
                text=hit.payload["text"],
                metadata={
                    k: v for k, v in hit.payload.items()
                    if k not in ("doc_id", "text")
                },
                score=hit.score,
            )
            for hit in results
        ]

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self.client.count(collection_name=self.collection).count


if __name__ == "__main__":
    # Quick self-test.
    import numpy as np

    store = QdrantVectorStore(dimension=4)
    docs = [
        StoredDocument(id="a", text="hello world", metadata={"source": "test"}),
        StoredDocument(id="b", text="goodbye world", metadata={"source": "test"}),
    ]
    store.add(docs, np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]]))
    results = store.search(np.array([1.0, 0.1, 0, 0]), top_k=2)
    print(f"Stored {len(store)} vectors.")
    for r in results:
        print(f"  {r.id}: score={r.score:.3f}  {r.text}")