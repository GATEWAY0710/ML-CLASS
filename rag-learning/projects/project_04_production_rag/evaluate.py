"""
Project 4 - Production RAG: evaluation harness.

Runs the retrieval evaluation set and prints metrics. This is the
"nightly evaluation job" from Lesson 25 - run it after any change to
catch quality regressions.

Run it:
    python evaluate.py
"""

from __future__ import annotations

from pathlib import Path

from qdrant_store import QdrantVectorStore

from rag.chunking import chunk_recursive
from rag.embeddings import TextEmbedder
from rag.evaluation import evaluate_retrieval
from rag.vector_store import StoredDocument


def build_index() -> tuple[TextEmbedder, QdrantVectorStore]:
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


def main() -> None:
    print("Building index...")
    embedder, store = build_index()
    print()

    # The evaluation set (same as example 13).
    eval_set = [
        {"question": "How many vacation days do employees get?",
         "relevant": {"employee_handbook.md#1"}},
        {"question": "What are the core working hours?",
         "relevant": {"employee_handbook.md#2"}},
        {"question": "Can employees work from home?",
         "relevant": {"employee_handbook.md#3"}},
        {"question": "What is the password policy?",
         "relevant": {"it_security_policy.txt#0"}},
    ]

    totals = {"precision@k": 0.0, "recall@k": 0.0,
              "hit_rate": 0.0, "mrr": 0.0, "ndcg@k": 0.0}

    print("=" * 60)
    print("RETRIEVAL EVALUATION")
    print("=" * 60)

    for item in eval_set:
        results = store.search(
            embedder.embed_text(item["question"]), top_k=3
        )
        retrieved = [r.id for r in results]
        metrics = evaluate_retrieval(item["relevant"], retrieved, k=3)

        for name in totals:
            totals[name] += metrics[name]

        print(f"\n  Q: {item['question']}")
        print(f"    relevant:  {sorted(item['relevant'])}")
        print(f"    retrieved: {retrieved}")
        print(f"    precision@3={metrics['precision@k']:.2f}  "
              f"recall@3={metrics['recall@k']:.2f}  "
              f"mrr={metrics['mrr']:.2f}  ndcg@3={metrics['ndcg@k']:.2f}")

    n = len(eval_set)
    print("\n  AVERAGES:")
    for name, value in totals.items():
        print(f"    {name:12s} = {value / n:.3f}")

    # A simple pass/fail gate: recall must be >= 0.75.
    avg_recall = totals["recall@k"] / n
    print()
    if avg_recall >= 0.75:
        print("  PASS: recall >= 0.75")
    else:
        print("  FAIL: recall < 0.75 - investigate retrieval quality!")


if __name__ == "__main__":
    main()