"""
evaluation.py - measures how good a RAG system is.

A RAG system has two parts that can be measured separately:

1. RETRIEVAL quality - did we find the RIGHT chunks?
   Metrics: precision, recall, hit rate, MRR, NDCG.

2. GENERATION quality - did the LLM produce a good answer?
   Metrics: faithfulness, answer relevance, groundedness.

This module implements the retrieval metrics FROM SCRATCH so you can see
exactly what each one computes. (Ragas and DeepEval are libraries that do
this for you - we mention them in docs/13_rag_evaluation.md.)

To use these metrics you need a small evaluation dataset:
    - a question
    - the "relevant" document ids (the ground truth)
    - the ids that the retriever actually returned
"""

from __future__ import annotations

import math


# ---------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------
def precision_at_k(relevant_ids: set[str], retrieved_ids: list[str], k: int | None = None) -> float:
    """
    Precision@k = (number of relevant docs in top-k) / k

    "Of the k documents we retrieved, how many were actually relevant?"
    High precision = few irrelevant results.
    """
    if k is None:
        k = len(retrieved_ids)
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / len(top_k)


def recall_at_k(relevant_ids: set[str], retrieved_ids: list[str], k: int | None = None) -> float:
    """
    Recall@k = (number of relevant docs in top-k) / (total relevant docs)

    "Of ALL the relevant documents, how many did we manage to find?"
    High recall = we didn't miss relevant documents.
    """
    if k is None:
        k = len(retrieved_ids)
    top_k = retrieved_ids[:k]
    if not relevant_ids:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / len(relevant_ids)


def hit_rate(relevant_ids: set[str], retrieved_ids: list[str]) -> float:
    """
    Hit rate = 1 if at least one relevant document was retrieved, else 0.

    This is the simplest metric: "did we find ANYTHING useful?"
    """
    return 1.0 if any(doc_id in relevant_ids for doc_id in retrieved_ids) else 0.0


def mrr(relevant_ids: set[str], retrieved_ids: list[str]) -> float:
    """
    MRR (Mean Reciprocal Rank) = 1 / (rank of the first relevant document).

    If the first relevant document is at position 1, MRR = 1.0 (perfect).
    If it is at position 3, MRR = 1/3.
    If none were found, MRR = 0.

    MRR cares about WHERE the first good result appears.
    """
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(relevant_ids: set[str], retrieved_ids: list[str], k: int | None = None) -> float:
    """
    NDCG@k (Normalized Discounted Cumulative Gain).

    This is the most "fair" ranking metric:
    - It rewards relevant documents appearing EARLY in the list.
    - It is normalized so a perfect ranking scores 1.0.

    The idea: a relevant document at position 1 is worth more than the
    same document at position 5. We "discount" the gain by log2(rank+1).
    """
    if k is None:
        k = len(retrieved_ids)
    top_k = retrieved_ids[:k]

    def dcg(ids: list[str]) -> float:
        score = 0.0
        for rank, doc_id in enumerate(ids, start=1):
            if doc_id in relevant_ids:
                score += 1.0 / math.log2(rank + 1)
        return score

    # Ideal ordering: all relevant documents first.
    ideal = sorted(relevant_ids, key=lambda _: 0)  # order doesn't matter
    ideal_list = list(relevant_ids) + [d for d in top_k if d not in relevant_ids]
    ideal_list = ideal_list[:k]

    dcg_value = dcg(top_k)
    idcg_value = dcg(ideal_list)
    return dcg_value / idcg_value if idcg_value > 0 else 0.0


# ---------------------------------------------------------------------
# A helper to run all retrieval metrics at once
# ---------------------------------------------------------------------
def evaluate_retrieval(
    relevant_ids: set[str], retrieved_ids: list[str], k: int | None = None
) -> dict[str, float]:
    """Compute all retrieval metrics for one query."""
    return {
        "precision@k": precision_at_k(relevant_ids, retrieved_ids, k),
        "recall@k": recall_at_k(relevant_ids, retrieved_ids, k),
        "hit_rate": hit_rate(relevant_ids, retrieved_ids),
        "mrr": mrr(relevant_ids, retrieved_ids),
        "ndcg@k": ndcg_at_k(relevant_ids, retrieved_ids, k),
    }


if __name__ == "__main__":
    # Demo with a made-up example.
    # Ground truth: documents A and C are relevant to the question.
    relevant = {"A", "C"}
    # The retriever returned: A (good, rank 1), B (bad), C (good, rank 3)
    retrieved = ["A", "B", "C", "D"]

    print("Relevant docs:  ", relevant)
    print("Retrieved docs: ", retrieved)
    print()
    for name, value in evaluate_retrieval(relevant, retrieved, k=3).items():
        print(f"  {name:12s} = {value:.3f}")