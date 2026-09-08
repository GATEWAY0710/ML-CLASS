# Lesson 07 — Qdrant: A Real Vector Database

> **What you will learn:** why Qdrant exists, its architecture, and how to
> use collections, points, payloads, similarity search, metadata filtering,
> and CRUD operations.

---

## 1. Why Qdrant exists

FAISS is a **library** — it lives inside your Python process. Qdrant is a
**vector database** — a separate program (a server) that stores vectors and
answers search requests over the network.

Qdrant adds what FAISS lacks:

| Feature | FAISS | Qdrant |
|---------|-------|--------|
| Metadata filtering during search | No (filter after) | Yes |
| CRUD on individual points | Manual | Built-in |
| Persistence to disk | Manual | Built-in |
| Serve multiple apps/users | No | Yes |
| Network access | No | Yes (REST/gRPC) |

---

## 2. Qdrant architecture

```
        Your Python app
              |
              |  HTTP / gRPC
              v
        Qdrant server
        ┌─────────────────────────┐
        │  Collection "company_docs" │
        │  ┌─────────────────────┐ │
        │  │ Point 1             │ │
        │  │  id: 1              │ │
        │  │  vector: [0.1,...]  │ │
        │  │  payload: {...}     │ │
        │  ├─────────────────────┤ │
        │  │ Point 2             │ │
        │  │  ...                │ │
        │  └─────────────────────┘ │
        └─────────────────────────┘
```

---

## 3. Running Qdrant

### Option A: In-memory (for learning, no install)

```python
from qdrant_client import QdrantClient
client = QdrantClient(":memory:")
```

This runs Qdrant inside your Python process. Perfect for learning.

### Option B: As a server (Docker)

```bash
docker run -p 6333:6333 qdrant/qdrant
```

```python
client = QdrantClient(url="http://localhost:6333")
```

---

## 4. Core concepts

### Collection

A named group of vectors, like a *table* in SQL. When you create it, you
specify the vector size and the distance metric:

```python
client.create_collection(
    collection_name="company_docs",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)
```

### Point

One stored item: `id + vector + payload`.

```python
PointStruct(
    id=1,
    vector=[0.1, 0.2, ...],
    payload={"source": "handbook.pdf", "page": 12},
)
```

### Payload

The metadata attached to a point. Qdrant can filter on payload fields
during search.

### Similarity search

```python
results = client.query_points(
    collection_name="company_docs",
    query=query_vector,
    limit=3,
).points
```

### Metadata filtering

```python
results = client.query_points(
    collection_name="company_docs",
    query=query_vector,
    limit=3,
    query_filter=Filter(
        must=[FieldCondition(key="department", match=MatchValue(value="HR"))]
    ),
).points
```

### CRUD

```python
client.retrieve(collection_name="company_docs", ids=[1])   # Read
client.set_payload(collection_name="company_docs", payload={"reviewed": True}, points=[1])  # Update
client.delete(collection_name="company_docs", points_selector=[4])  # Delete
```

---

## 5. Qdrant vs FAISS

| | FAISS | Qdrant |
|--|-------|--------|
| Type | Library | Server |
| Setup | `pip install faiss-cpu` | Docker or in-memory |
| Filtering | After search | During search |
| CRUD | Manual | Built-in |
| Persistence | Manual save/load | Automatic |
| Best for | Learning, small data | Production, real apps |

---

## Exercises

### Beginner
1. Add a `user` field to the payload. Search with a filter that only returns
   documents owned by a specific user.

### Intermediate
2. Use `client.scroll()` to list all points in a collection.

### Challenge
3. Change the distance metric to DOT and re-run. Do the rankings change?
4. Run Qdrant as a real server (`docker run -p 6333:6333 qdrant/qdrant`) and
   set `QDRANT_IN_MEMORY=false`. The same code should work.