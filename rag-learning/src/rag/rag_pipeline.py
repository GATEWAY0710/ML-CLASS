"""
rag_pipeline.py - connects everything into one RAG system.

This is the "glue" that puts all the pieces together:

    User Question
         |
         v
    [Retriever]  finds relevant chunks
         |
         v
    [Generator]  builds prompt + asks Ollama
         |
         v
       Answer

The pipeline is deliberately simple so you can see every step. In
examples/08_basic_rag we build the same thing step by step; here it is
packaged as a reusable class.
"""

from __future__ import annotations

from rag.embeddings import TextEmbedder
from rag.generator import OllamaGenerator
from rag.retriever import Retriever
from rag.vector_store import FAISSVectorStore, StoredDocument


class RAGPipeline:
    """
    A complete, framework-free RAG system.

    Usage:
        pipeline = RAGPipeline()
        pipeline.index_documents(docs)          # store your documents
        answer = pipeline.ask("Your question")  # get an answer
    """

    def __init__(self, top_k: int = 4):
        self.top_k = top_k
        self.embedder = TextEmbedder()
        self.store = FAISSVectorStore(dimension=self.embedder.dimension)
        self.retriever = Retriever(self.embedder, self.store)
        self.generator = OllamaGenerator()

    # ------------------------------------------------------------------
    def index_documents(self, documents: list[StoredDocument]) -> None:
        """
        Embed and store a list of documents.

        This is the "ingestion" step: text -> vectors -> vector store.
        """
        texts = [d.text for d in documents]
        vectors = self.embedder.embed_texts(texts)
        self.store.add(documents, vectors)
        print(f"Indexed {len(documents)} documents.")

    # ------------------------------------------------------------------
    def retrieve(self, question: str, top_k: int | None = None) -> list:
        """Return the most relevant chunks for a question (no answer)."""
        return self.retriever.retrieve(question, top_k=top_k or self.top_k)

    # ------------------------------------------------------------------
    def ask(self, question: str) -> str:
        """
        Full RAG: retrieve relevant chunks, then generate an answer.

        Returns just the answer text. Use `ask_with_sources` if you also
        want to see which documents the answer came from.
        """
        results = self.retrieve(question)
        context = [r.text for r in results]
        return self.generator.generate(question, context)

    # ------------------------------------------------------------------
    def ask_with_sources(self, question: str) -> dict:
        """
        Like `ask`, but also returns the sources used.

        Returns:
            {
                "question": ...,
                "answer": ...,
                "sources": [ {text, metadata, score}, ... ]
            }
        """
        results = self.retrieve(question)
        context = [r.text for r in results]
        answer = self.generator.generate(question, context)
        return {
            "question": question,
            "answer": answer,
            "sources": [
                {"text": r.text, "metadata": r.metadata, "score": r.score}
                for r in results
            ],
        }


if __name__ == "__main__":
    # Demo: index a few documents and ask a question.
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

    pipeline = RAGPipeline()
    pipeline.index_documents(docs)

    result = pipeline.ask_with_sources("How many vacation days do I get?")
    print("\nQuestion:", result["question"])
    print("Answer:", result["answer"])
    print("\nSources used:")
    for s in result["sources"]:
        print(f"  - {s['metadata'].get('source')} (score {s['score']:.3f})")