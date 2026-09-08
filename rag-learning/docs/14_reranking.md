# Lesson 14 — Reranking

> **What you will learn:** why bi-encoder retrieval is shallow, how a
> cross-encoder reranker fixes it, and the two-stage retrieval pattern.

---

## 1. The problem: bi-encoders are shallow

A bi-encoder embeds the question and each document **separately**, then
compares the vectors with a dot product:

```
question -> [encoder] -> vector_q
document -> [encoder] -> vector_d
score = dot(vector_q, vector_d)
```

This is fast — we can search millions of vectors — but the comparison is
shallow. The encoder never "reads" the question and the document together.

---

## 2. The solution: cross-encoders

A cross-encoder takes the question AND a document **together** as one input:

```
[question + document] -> [encoder] -> relevance score
```

It reads both texts at once, so it understands the relationship much
better. But it is slow — one forward pass per (question, document) pair.

---

## 3. The two-stage pattern

Production RAG uses both:

```
Stage 1: bi-encoder retrieves top 20-50 candidates   (fast, cheap)
Stage 2: cross-encoder reranks those candidates      (slow, accurate)
         keep only the top 3-5
```

The cross-encoder only sees the candidates the bi-encoder found. If the
right answer is not in the top 50, reranking cannot save it — so Stage 1
must be generous.

---

## 4. Code

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("ms-marco-MiniLM-L-12-v2")

pairs = [(question, r.text) for r in candidates]
scores = reranker.predict(pairs)

reranked = sorted(zip(scores, candidates), key=lambda p: p[0], reverse=True)
```

The cross-encoder scores are not probabilities — they are raw logits.
Only the *order* matters.

---

## 5. Run the example

```bash
python examples/10_reranking/reranking_basics.py
```

First run downloads the reranker model (~420MB), then it is cached.

---

## Exercises

### Beginner
1. Ask a question where the bi-encoder's #1 result is wrong. Does the
   cross-encoder fix it?

### Intermediate
2. Retrieve top 10 with the bi-encoder, rerank, and keep top 3. Compare
   with just taking the bi-encoder's top 3.

### Challenge
3. Time both stages. How much slower is the cross-encoder per document?
4. Try a different reranker model (e.g. `cross-encoder/ms-marco-TinyBERT-L-2`)
   and compare quality vs speed.