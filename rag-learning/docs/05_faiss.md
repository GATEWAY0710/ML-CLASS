# Lesson 05 — FAISS: Your First Vector Search

> **What you will learn:** what FAISS is, how to create an index, add
> vectors, search them, and map results back to documents.

---

## 1. What is FAISS?

**FAISS** (Facebook AI Similarity Search) is a library from Meta for fast
similarity search. It is a **library**, not a server — it lives inside your
Python process.

```
pip install faiss-cpu
```

FAISS is the simplest way to build a vector search system, and it is a great
way to learn the concepts before moving to a real vector database.

---

## 2. The full pipeline

```
1. Create sample documents
2. Generate embeddings (text -> vectors)
3. Store vectors in a FAISS index
4. Embed a query
5. Search the index for closest vectors
6. Map results back to documents
```

---

## 3. Creating an index

An **index** is a data structure that stores vectors and makes search fast.

```python
import faiss

dimension = 384
index = faiss.IndexFlatIP(dimension)
```

Let's decode the name `IndexFlatIP`:

| Part | Meaning |
|------|---------|
| **Index** | A structure for storing and searching vectors |
| **Flat** | Compare against every vector (exact, no approximation) |
| **IP** | Inner Product — similarity = dot product |

Because our embeddings are normalized (length 1), the dot product equals
cosine similarity. That is why we use `IndexFlatIP`.

---

## 4. Adding vectors

```python
index.add(vectors)   # vectors: numpy array of shape (n, 384)
```

FAISS assigns each vector an internal id: `0, 1, 2, ...` in the order you
add them. You keep a separate map from internal id → your document.

---

## 5. Searching

```python
scores, ids = index.search(query_vector, top_k)
```

- `query_vector` — the embedding of your question, shape `(1, 384)`.
- `top_k` — how many results you want.
- `scores` — similarity scores (higher = more similar).
- `ids` — the internal ids of the closest vectors.

Then you map each internal id back to your document:

```python
for score, internal_id in zip(scores[0], ids[0]):
    doc = documents[internal_id]
    print(score, doc.text)
```

---

## 6. The complete example

```bash
python examples/04_faiss/faiss_basics.py
```

Output (approximately):

```
Step 6: Results (mapped back to documents):
  Query: 'How many vacation days do I get?'

  Rank 1:
    Score:    0.5094   (higher = more similar)
    Document: Employees receive 25 days of annual leave per year.
    Source:   handbook.pdf, page 12
```

---

## 7. Index types

| Index | Exact? | Speed | Use when |
|-------|--------|-------|----------|
| `IndexFlatIP` | Exact | Slow for millions | Learning, small data |
| `IndexFlatL2` | Exact | Slow for millions | When you want L2 distance |
| `IndexHNSWFlat` | Approximate | Very fast | Large data, production |
| `IndexIVFFlat` | Approximate | Fast | Very large data |

For learning, `IndexFlatIP` is perfect — it is exact and simple.

---

## 8. What FAISS does NOT do

- No metadata filtering (you filter after search yourself).
- No CRUD on individual points (well, you can remove by id, but it's manual).
- No persistence (you save/load the index file yourself).
- No server (it's in-process).

These are exactly the things a **vector database** like Qdrant adds
(Lesson 07).

---

## Exercises

### Beginner
1. Add more documents about different topics and see how rankings change.
2. Change `top_k` to 1 and 5. What changes?

### Intermediate
3. Ask a question that has NO matching document. What does FAISS return?
   Is that a problem?

### Challenge
4. Try a query about "passwords" — does it find the security document?
   Why or why not?