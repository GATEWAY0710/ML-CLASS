# Lesson 18 — RAG Evaluation

> **What you will learn:** how to measure a RAG system — retrieval metrics
> and generation metrics — and how to build an evaluation dataset.

---

## 1. Two parts, two evaluations

A RAG system has two parts that must be measured separately:

```
Question
   |
   v
[Retriever]  ->  chunks      <- RETRIEVAL quality
   |
   v
[Generator]  ->  answer      <- GENERATION quality
```

A perfect retriever + a bad generator = bad answers.
A bad retriever + a perfect generator = bad answers.
You must measure both.

---

## 2. Retrieval metrics

To measure retrieval you need ground truth: for each question, which chunks
contain the answer.

| Metric | Question it answers | Formula |
|--------|--------------------|---------|
| Precision@k | Of the k retrieved, how many are relevant? | hits / k |
| Recall@k | Of all relevant, how many did we find? | hits / total relevant |
| Hit rate | Did we find anything useful? | 1 if any hit else 0 |
| MRR | How early is the first good result? | 1 / rank of first hit |
| NDCG@k | Are good results ranked early? | discounted gain, normalized |

### Example

```
relevant:  {A, C}
retrieved: [A, B, C, D]   (k=3)

precision@3 = 2/3 = 0.67
recall@3    = 2/2 = 1.00
hit_rate    = 1.0
mrr         = 1/1 = 1.0     (A is at rank 1)
ndcg@3      = 0.91          (A at 1, C at 3)
```

### Reading the metrics

- **Precision low** → too many irrelevant chunks retrieved. Fix: rerank,
  better embeddings, smaller `top_k`.
- **Recall low** → relevant chunks missed. Fix: hybrid retrieval, larger
  `top_k`, better chunking.
- **MRR/NDCG low** → the right chunk is there but ranked too low. Fix:
  reranking.

---

## 3. Generation metrics

Generation quality is harder to measure automatically. Two key criteria:

| Criterion | Question | How to check |
|-----------|----------|--------------|
| **Faithfulness** | Does the answer stick to the context? | Compare answer vs context (LLM judge) |
| **Answer relevance** | Does the answer answer the question? | Compare answer vs question (LLM judge) |

Libraries like **Ragas** and **DeepEval** automate this by using an LLM as
a judge. For learning, checking manually (as in example 13) is fine.

---

## 4. Building an evaluation dataset

For each question you need:

```python
{
    "question": "How many vacation days do employees get?",
    "relevant": {"employee_handbook.md#1"},   # ground-truth chunk ids
}
```

Ways to build it:
1. **By hand** — you know your documents (small projects).
2. **LLM-assisted** — generate questions from chunks, then verify.
3. **From logs** — collect real user questions and mark the good answers.

---

## 5. Run the example

```bash
python examples/13_rag_evaluation/rag_evaluation.py
```

---

## Exercises

### Beginner
1. Add 2 more questions to the eval set. Do the averages change?

### Intermediate
2. Change `top_k` from 3 to 5. Does recall improve? Does precision drop?

### Challenge
3. Compare retrieval metrics for dense vs hybrid retrieval (Lesson 13).
   Which has better MRR?
4. Try Ragas or DeepEval (`pip install ragas`) for automated generation
   evaluation with an LLM judge.