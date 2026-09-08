# Lesson 13 — Hybrid Search

> **What you will learn:** why hybrid search beats either approach alone,
> how Reciprocal Rank Fusion works, and when to use it.

---

## 1. The problem with one retriever

Dense retrieval understands meaning but misses exact terms.
Sparse retrieval finds exact terms but misses meaning.

Real questions need both:

> "How do I report a security incident to the IT portal?"

- "security incident" is a *concept* → dense retrieval
- "IT portal" is an *exact name* → sparse retrieval

Using only one retriever loses half the signal.

---

## 2. The hybrid pattern

```
question
   |
   +----> dense retrieval  -> ranked list A
   |
   +----> sparse retrieval -> ranked list B
   |
   v
merge (RRF)
   |
   v
final ranking
```

---

## 3. Reciprocal Rank Fusion (RRF)

RRF merges two ranked lists without needing to compare their raw scores
(which are on completely different scales — cosine similarity vs BM25).

```
RRF score(doc) = Σ over lists  1 / (rank + k)
```

| Document | Dense rank | Sparse rank | RRF score (k=60) |
|----------|-----------|-------------|------------------|
| A | 1 | 3 | 1/61 + 1/63 = 0.0323 |
| B | 2 | — | 1/62 = 0.0161 |
| C | — | 1 | 1/61 = 0.0164 |

Document A wins because it is good in BOTH lists. A document that is #1 in
one list but absent from the other loses to a document that is decent in
both.

---

## 4. When to use hybrid

| Situation | Recommendation |
|-----------|----------------|
| Documents contain names, codes, numbers | Hybrid (or sparse) |
| Documents are long-form prose | Dense is usually enough |
| You need the best recall | Hybrid |
| You have limited compute | Dense only |

---

## 5. Run the example

```bash
python examples/09_retrieval/retrieval_basics.py
```

---

## Exercises

### Beginner
1. Ask a question with an exact code or name. Which retriever finds it best?

### Intermediate
2. Ask a question with synonyms. Which retriever fails?

### Challenge
3. Change the RRF constant `k` from 60 to 1. What changes?
4. Weighted hybrid: multiply dense scores by 0.7 and sparse by 0.3 before
   fusing. Does it help?