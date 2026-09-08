"""
13_rag_evaluation - measuring how good a RAG system is.

A RAG system has two parts, measured separately:

    RETRIEVAL quality  - did we find the RIGHT chunks?
        precision@k, recall@k, hit rate, MRR, NDCG

    GENERATION quality - did the LLM produce a good answer?
        faithfulness (does the answer stick to the context?)
        answer relevance (does the answer answer the question?)

This example:
    1. Builds a small evaluation dataset (question + ground-truth chunk ids).
    2. Runs the retriever on each question.
    3. Computes retrieval metrics from scratch (src/rag/evaluation.py).
    4. Runs the full RAG pipeline and checks the answers manually.

The metrics are computed FROM SCRATCH so you can see exactly what each
one means. (Libraries like Ragas and DeepEval automate this - see
docs/18_rag_evaluation.md.)
"""

from __future__ import annotations

from pathlib import Path

from rag.chunking import chunk_recursive
from rag.embeddings import TextEmbedder
from rag.evaluation import evaluate_retrieval
from rag.generator import OllamaGenerator
from rag.vector_store import FAISSVectorStore, StoredDocument


def main():
    # ------------------------------------------------------------------
    # Build the index
    # ------------------------------------------------------------------
    print("Building index...")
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
    store = FAISSVectorStore(dimension=embedder.dimension)
    store.add(chunks, embedder.embed_texts([c.text for c in chunks]))
    print(f"  {len(chunks)} chunks indexed.\n")

    # ------------------------------------------------------------------
    # Evaluation dataset: question -> ids of the chunks that contain
    # the answer. (In a real project you'd build this by hand or with
    # an LLM; here we know our documents.)
    # ------------------------------------------------------------------
    eval_set = [
        {
            "question": "How many vacation days do employees get?",
            "relevant": {"employee_handbook.md#1"},
        },
        {
            "question": "What are the core working hours?",
            "relevant": {"employee_handbook.md#2"},
        },
        {
            "question": "Can employees work from home?",
            "relevant": {"employee_handbook.md#3"},
        },
        {
            "question": "What is the password policy?",
            "relevant": {"it_security_policy.txt#0"},
        },
    ]

    # ------------------------------------------------------------------
    # 1. Retrieval evaluation
    # ------------------------------------------------------------------
    print("=" * 60)
    print("RETRIEVAL EVALUATION")
    print("=" * 60)

    # Aggregate the metrics across all questions.
    totals = {"precision@k": 0.0, "recall@k": 0.0,
              "hit_rate": 0.0, "mrr": 0.0, "ndcg@k": 0.0}

    for item in eval_set:
        question = item["question"]
        relevant = item["relevant"]

        results = store.search(embedder.embed_text(question), top_k=3)
        retrieved = [r.id for r in results]

        metrics = evaluate_retrieval(relevant, retrieved, k=3)
        for name in totals:
            totals[name] += metrics[name]

        print(f"\n  Q: {question}")
        print(f"    relevant:  {sorted(relevant)}")
        print(f"    retrieved: {retrieved}")
        print(f"    precision@3={metrics['precision@k']:.2f}  "
              f"recall@3={metrics['recall@k']:.2f}  "
              f"hit_rate={metrics['hit_rate']:.2f}  "
              f"mrr={metrics['mrr']:.2f}  "
              f"ndcg@3={metrics['ndcg@k']:.2f}")

    n = len(eval_set)
    print("\n  AVERAGES:")
    for name, value in totals.items():
        print(f"    {name:12s} = {value / n:.3f}")
    print()

    # ------------------------------------------------------------------
    # 2. Generation evaluation (needs Ollama)
    # ------------------------------------------------------------------
    generator = OllamaGenerator()
    if not generator.is_available():
        print("Ollama is not running - skipping generation evaluation.")
        print("Start Ollama and run again to see the full example.")
        return

    print("=" * 60)
    print("GENERATION EVALUATION")
    print("=" * 60)
    print("For each question we check the answer manually against two")
    print("criteria: faithfulness (uses only the context) and relevance")
    print("(answers the question).\n")

    for item in eval_set:
        question = item["question"]
        results = store.search(embedder.embed_text(question), top_k=3)
        context = [r.text for r in results]
        answer = generator.generate(question, context)

        print(f"  Q: {question}")
        print(f"  A: {answer}")
        print(f"  [ ] faithful to context?   [ ] answers the question?")
        print()


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------
# Exercise ideas
# ---------------------------------------------------------------------
# 1. Add 2 more questions to the eval set. Do the averages change?
# 2. Change top_k from 3 to 5. Does recall improve? Does precision drop?
# 3. Compare retrieval metrics for dense vs hybrid retrieval (example 09).
#    Which has better MRR?
# 4. Try Ragas or DeepEval (pip install ragas) for automated generation
#    evaluation with an LLM judge.