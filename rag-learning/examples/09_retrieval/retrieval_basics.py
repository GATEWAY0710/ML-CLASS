"""
09_retrieval - dense vs sparse vs hybrid retrieval.

Retrieval is the "search engine" of RAG. There are two families:

    DENSE retrieval  (vector search)
        - Embed the question and the documents into vectors.
        - Find documents whose vector is closest to the question.
        - Good at: meaning, synonyms, paraphrases.
        - Bad at: exact keywords, rare names, codes.

    SPARSE retrieval (BM25 / keyword search)
        - Count how many query words appear in each document.
        - Good at: exact keywords, names, codes, numbers.
        - Bad at: meaning ("car" won't match "vehicle").

    HYBRID retrieval
        - Run both, then merge the rankings.
        - Best of both worlds.

This example builds all three from scratch and compares them on a real
question where they disagree.
"""

from __future__ import annotations

import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from rag.embeddings import TextEmbedder
from rag.vector_store import FAISSVectorStore, StoredDocument


# ---------------------------------------------------------------------
# 1. Load + chunk the documents (same as example 08)
# ---------------------------------------------------------------------
def load_chunks() -> list[StoredDocument]:
    from rag.chunking import chunk_recursive

    docs_dir = Path(__file__).resolve().parents[2] / "data" / "documents"
    chunks = []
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
    return chunks


# ---------------------------------------------------------------------
# 2. Dense retrieval (vector search)
# ---------------------------------------------------------------------
class DenseRetriever:
    """Embed the question, search the vector store."""

    def __init__(self, chunks: list[StoredDocument]):
        self.embedder = TextEmbedder()
        self.store = FAISSVectorStore(dimension=self.embedder.dimension)
        vectors = self.embedder.embed_texts([c.text for c in chunks])
        self.store.add(chunks, vectors)

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        results = self.store.search(self.embedder.embed_text(query), top_k=top_k)
        return [(r.text, r.score) for r in results]


# ---------------------------------------------------------------------
# 3. Sparse retrieval (BM25 keyword search)
# ---------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    """Lowercase and split into words."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    """Keyword search using the BM25 algorithm (rank-bm25 package)."""

    def __init__(self, chunks: list[StoredDocument]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        # Sort by score, highest first.
        ranked = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:top_k]
        return [(self.chunks[i].text, scores[i]) for i in ranked]


# ---------------------------------------------------------------------
# 4. Hybrid retrieval (Reciprocal Rank Fusion)
# ---------------------------------------------------------------------
def reciprocal_rank_fusion(
    dense_results: list[tuple[str, float]],
    sparse_results: list[tuple[str, float]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """
    Merge two ranked lists into one.

    RRF score = sum over each list of 1 / (rank + k)

    A document ranked #1 gets 1/(1+60) = 0.0164.
    A document ranked #5 gets 1/(5+60) = 0.0154.
    A document not in a list gets 0.

    The k constant (usually 60) makes the scores less extreme.
    """
    scores: dict[str, float] = {}

    for ranked_list in (dense_results, sparse_results):
        for rank, (text, _score) in enumerate(ranked_list):
            scores[text] = scores.get(text, 0.0) + 1.0 / (rank + k)

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return ranked


class HybridRetriever:
    """Run dense + sparse, then merge with RRF."""

    def __init__(self, chunks: list[StoredDocument]):
        self.dense = DenseRetriever(chunks)
        self.sparse = BM25Retriever(chunks)

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        dense = self.dense.retrieve(query, top_k=top_k * 2)
        sparse = self.sparse.retrieve(query, top_k=top_k * 2)
        return reciprocal_rank_fusion(dense, sparse)[:top_k]


# ---------------------------------------------------------------------
# 5. Demo
# ---------------------------------------------------------------------
def main():
    print("Loading and chunking documents...")
    chunks = load_chunks()
    print(f"  {len(chunks)} chunks.\n")

    print("Building dense retriever (embeddings)...")
    dense = DenseRetriever(chunks)
    print("Building sparse retriever (BM25)...")
    sparse = BM25Retriever(chunks)
    print("Building hybrid retriever (dense + sparse + RRF)...")
    hybrid = HybridRetriever(chunks)
    print()

    # A question where keyword search and vector search disagree.
    # "doctor's note" is a rare exact phrase -> BM25 should find it.
    # "sick leave" is a concept -> dense should find it.
    questions = [
        "What is the policy about doctor's notes?",
        "How much annual leave do I get?",
        "What are the core working hours?",
    ]

    for question in questions:
        print("=" * 60)
        print(f"QUESTION: {question}")
        print("=" * 60)

        d = dense.retrieve(question, top_k=3)
        s = sparse.retrieve(question, top_k=3)
        h = hybrid.retrieve(question, top_k=3)

        print(f"\n  DENSE  (vector search):")
        for text, score in d:
            print(f"    {score:+.3f}  {text[:70]}...")

        print(f"\n  SPARSE (BM25 keyword):")
        for text, score in s:
            print(f"    {score:+.3f}  {text[:70]}...")

        print(f"\n  HYBRID (RRF fusion):")
        for text, score in h:
            print(f"    {score:+.3f}  {text[:70]}...")
        print()


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------
# Exercise ideas
# ---------------------------------------------------------------------
# 1. Ask a question with an exact code or name (e.g. "IT portal").
#    Which retriever finds it best?
# 2. Ask a question with synonyms ("vacation" instead of "annual leave").
#    Which retriever fails?
# 3. Change the RRF constant k from 60 to 1. What changes?
# 4. Weighted hybrid: multiply dense scores by 0.7 and sparse by 0.3
#    before fusing. Does it help?