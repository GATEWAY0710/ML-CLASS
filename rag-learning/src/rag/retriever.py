"""
retriever.py - finds the most relevant pieces for a question.

A retriever is the "search engine" of a RAG system. Given a question:

    1. It embeds the question into a vector.
    2. It searches the vector store for the closest vectors.
    3. It returns the top_k most relevant text chunks.

The retriever does NOT generate an answer. It only finds the pieces of
information that might help answer the question. The generator (see
generator.py) does the answering.
"""

from __future__ import annotations

from rag.embeddings import TextEmbedder
from rag.vector_store import FAISSVectorStore, SearchResult


class Retriever:
    """
    Retrieves relevant chunks from a vector store for a given question.

    Usage:
        retriever = Retriever(embedder, store)
        results = retriever.retrieve("What is the leave policy?", top_k=3)
    """

    def __init__(self, embedder: TextEmbedder, store: FAISSVectorStore):
        self.embedder = embedder
        self.store = store

    # ------------------------------------------------------------------
    def retrieve(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """
        Find the top_k chunks most relevant to `query`.

        Steps:
            1. Turn the question into a vector (embed it).
            2. Ask the vector store for the closest vectors.
            3. Return the matching text chunks.
        """
        query_vector = self.embedder.embed_text(query)
        return self.store.search(query_vector, top_k=top_k)


if __name__ == "__main__":
    # A quick demo using real embeddings.
    from rag.vector_store import StoredDocument

    embedder = TextEmbedder()
    store = FAISSVectorStore(dimension=embedder.dimension)

    docs = [
        StoredDocument(
            id="1",
            text="Employees receive 25 days of annual leave per year.",
            metadata={"source": "handbook.pdf", "page": 12},
        ),
        StoredDocument(
            id="2",
            text="The office is located in Berlin, Germany.",
            metadata={"source": "handbook.pdf", "page": 3},
        ),
        StoredDocument(
            id="3",
            text="New employees complete a two-week onboarding program.",
            metadata={"source": "handbook.pdf", "page": 5},
        ),
    ]
    vectors = embedder.embed_texts([d.text for d in docs])
    store.add(docs, vectors)

    retriever = Retriever(embedder, store)
    results = retriever.retrieve("How many vacation days do I get?", top_k=2)

    print("Question: How many vacation days do I get?")
    for r in results:
        print(f"  score={r.score:.3f}  {r.text}")