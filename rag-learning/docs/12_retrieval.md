# Lesson 12 — Retrieval

> **What you will learn:** the two retrieval families (dense and sparse),
> their strengths and weaknesses, and how to compare them.

---

## 1. What retrieval is

Retrieval is the "search engine" of RAG. Given a question, it finds the
most relevant chunks. It does NOT generate an answer — the generator does
that.

There are two families of retrieval:

| | Dense (vector) | Sparse (keyword) |
|--|----------------|------------------|
| How it works | Embed question + docs, compare vectors | Count matching words |
| Good at | Meaning, synonyms, paraphrases | Exact keywords, names, codes |
| Bad at | Exact keywords, rare names | Meaning ("car" ≠ "vehicle") |
| Example | FAISS, Qdrant, pgvector | BM25 |

---

## 2. Dense retrieval

```python
query_vector = embedder.embed_text(question)
results = store.search(query_vector, top_k=5)
```

The question and the documents are embedded into the same vector space.
The closest vectors are the most relevant.

**Strength:** "How much vacation do I get?" matches "Employees receive 25
days of annual leave" even though they share almost no words.

**Weakness:** a rare exact term like "IT portal" or a product code may not
be found, because the embedding is about *meaning*, not *spelling*.

---

## 3. Sparse retrieval (BM25)

BM25 scores each document by how many query words it contains, weighted by
rarity:

```python
from rank_bm25 import BM25Okapi

bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
scores = bm25.get_scores(tokenize(question))
```

**Strength:** exact matches. "doctor's note" finds the chunk that literally
contains "doctor's note".

**Weakness:** no understanding of meaning. "car" will never match "vehicle".

---

## 4. Hybrid retrieval

Run both, then merge the rankings. The standard merge is **Reciprocal Rank
Fusion (RRF)**:

```
RRF score = sum over each list of 1 / (rank + k)
```

- Rank 1 → 1/(1+60) = 0.0164
- Rank 5 → 1/(5+60) = 0.0154
- Not in a list → 0

A document that is #2 in both lists beats a document that is #1 in one and
absent from the other. The constant `k` (usually 60) softens the scores.

```python
def reciprocal_rank_fusion(dense, sparse, k=60):
    scores = {}
    for ranked in (dense, sparse):
        for rank, (text, _) in enumerate(ranked):
            scores[text] = scores.get(text, 0.0) + 1.0 / (rank + k)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
```

---

## 5. Run the example

```bash
python examples/09_retrieval/retrieval_basics.py
```

You will see the same question answered by dense, sparse, and hybrid
retrieval, and where each one wins.

---

## Exercises

### Beginner
1. Ask a question with an exact code or name (e.g. "IT portal").
   Which retriever finds it best?

### Intermediate
2. Ask a question with synonyms ("vacation" instead of "annual leave").
   Which retriever fails?

### Challenge
3. Change the RRF constant `k` from 60 to 1. What changes?
4. Weighted hybrid: multiply dense scores by 0.7 and sparse by 0.3 before
   fusing. Does it help?