"""
10_reranking - improving retrieval with a cross-encoder.

The problem with bi-encoder retrieval (examples 08-09):
    The question and each document are embedded SEPARATELY, then compared
    with a dot product. This is fast (we can search millions of vectors)
    but the comparison is shallow.

The cross-encoder solution:
    A cross-encoder takes the question AND a document TOGETHER as one input
    and outputs a relevance score. It "reads" both texts at once, so it
    understands the relationship much better. But it is SLOW - we can only
    run it on a few dozen candidates.

The two-stage pattern (used in production RAG):

    Stage 1: Bi-encoder retrieves top 20-50 candidates (fast, cheap).
    Stage 2: Cross-encoder reranks those candidates (slow, accurate).
             We keep only the top 3-5.

This example:
    1. Retrieves top 5 with the bi-encoder (dense vector search).
    2. Reranks them with a cross-encoder.
    3. Shows how the order changes.
"""

from __future__ import annotations

from pathlib import Path

from sentence_transformers import CrossEncoder

from rag.chunking import chunk_recursive
from rag.embeddings import TextEmbedder
from rag.vector_store import FAISSVectorStore, StoredDocument


def main():
    # ------------------------------------------------------------------
    # Load + chunk the documents
    # ------------------------------------------------------------------
    print("Loading and chunking documents...")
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
    print(f"  {len(chunks)} chunks.\n")

    # ------------------------------------------------------------------
    # Stage 1: bi-encoder retrieval (fast, shallow)
    # ------------------------------------------------------------------
    print("Building bi-encoder index...")
    embedder = TextEmbedder()
    store = FAISSVectorStore(dimension=embedder.dimension)
    store.add(chunks, embedder.embed_texts([c.text for c in chunks]))
    print()

    question = "How many vacation days do employees get?"
    print(f"QUESTION: {question}\n")

    print("Stage 1 - bi-encoder retrieval (top 5):")
    results = store.search(embedder.embed_text(question), top_k=5)
    for i, r in enumerate(results):
        print(f"  rank {i+1}  score={r.score:.3f}  [{r.metadata['source']}]  {r.text[:60]}...")
    print()

    # ------------------------------------------------------------------
    # Stage 2: cross-encoder reranking
    # ------------------------------------------------------------------
    print("Loading cross-encoder reranker (ms-marco-MiniLM-L-12-v2)...")
    print("  (first run downloads ~420MB, then it is cached)")
    reranker = CrossEncoder("ms-marco-MiniLM-L-12-v2")
    print()

    # The cross-encoder scores (question, document) pairs.
    pairs = [(question, r.text) for r in results]
    scores = reranker.predict(pairs)

    # Sort by cross-encoder score, highest first.
    reranked = sorted(
        zip(scores, results), key=lambda pair: pair[0], reverse=True
    )

    print("Stage 2 - cross-encoder reranking:")
    for i, (score, r) in enumerate(reranked):
        print(f"  rank {i+1}  score={score:.3f}  [{r.metadata['source']}]  {r.text[:60]}...")
    print()

    # ------------------------------------------------------------------
    # Compare the two orderings
    # ------------------------------------------------------------------
    print("Comparison:")
    print("  Bi-encoder order:  " + " > ".join(
        f"#{i+1}" for i in range(len(results))))
    print("  Reranked order:    " + " > ".join(
        f"#{reranked.index((s, r)) + 1}" for s, r in zip(scores, results)))
    print()
    print("The cross-encoder usually moves the truly relevant chunk to the top.")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------
# Exercise ideas
# ---------------------------------------------------------------------
# 1. Ask a question where the bi-encoder's #1 result is wrong. Does the
#    cross-encoder fix it?
# 2. Retrieve top 10 with the bi-encoder, rerank, and keep top 3.
#    Compare with just taking the bi-encoder's top 3.
# 3. Time both stages. How much slower is the cross-encoder per document?
# 4. Try a different reranker model (e.g. "cross-encoder/ms-marco-TinyBERT-L-2")
#    and compare quality vs speed.