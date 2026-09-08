# Lesson 04 — Vector Databases

> **What you will learn:** what a vector database is, how it differs from a
> normal SQL database, and the core concepts: collections, points, vectors,
> metadata, and indexes.

---

## 1. What is a vector database?

A **vector database** is a database designed to store vectors and search
them by **similarity**.

You give it:

```
vector  +  id  +  metadata
```

You ask it:

> "Here is a query vector. Which stored vectors are closest to it?"

It returns the closest ones, sorted by similarity.

---

## 2. Why normal SQL search is different

A normal SQL database (like PostgreSQL without pgvector) searches by
**exact match**:

```sql
SELECT * FROM documents WHERE title = 'Python tutorial';
```

This finds rows where the title is *exactly* "Python tutorial". It cannot
answer "find documents *similar in meaning* to this question."

A vector database searches by **similarity**:

```
query_vector = embed("How do I learn Python?")
→ closest vectors: "Python programming tutorial", "Python for beginners"
```

| | SQL (exact match) | Vector DB (similarity) |
|--|-------------------|------------------------|
| **Question** | "Is this exactly equal?" | "Is this similar?" |
| **Data** | Numbers, text, dates | Vectors |
| **Search** | `WHERE x = y` | "nearest neighbors" |
| **Result** | Exact rows | Ranked by similarity |

---

## 3. Why vector databases are useful

- **Semantic search** — find things by meaning, not keywords.
- **RAG** — find the most relevant document chunks for a question.
- **Recommendations** — "items similar to this one."
- **Deduplication** — find near-duplicate texts.
- **Anomaly detection** — find vectors far from everything else.

---

## 4. Core concepts

### Collection

A **collection** is a named group of vectors, like a *table* in SQL.

```
collection: "company_docs"
```

### Point (record)

A **point** is one stored item. It has three parts:

```
Point
│
├── ID          "doc_001"
├── Vector      [0.12, -0.45, 0.89, ...]   (384 numbers)
└── Metadata    {"source": "handbook.pdf", "page": 12}
```

### ID

A unique name for the point, so you can find, update, or delete it later.

### Vector

The numbers that represent the text's meaning (the embedding).

### Metadata / payload

Extra information attached to the point. This is what makes vector
databases practical:

```python
{
    "text": "Employees receive annual leave...",
    "source": "employee_handbook.pdf",
    "page": 12,
    "department": "HR"
}
```

Metadata lets you **filter** before searching:

> "Find the 5 most similar vectors, but only from `source = handbook.pdf`."

### Index

An **index** is a data structure that makes similarity search fast.

Without an index, searching 1 million vectors means comparing the query to
all 1 million (slow). With an index, the database organizes vectors so it
can skip most of them (fast).

| Index type | Speed | Exact? |
|------------|-------|--------|
| Flat (brute force) | Slow | Exact |
| HNSW | Very fast | Approximate |
| IVF | Fast | Approximate |

FAISS (Lesson 05) uses these same ideas.

---

## 5. The conceptual structure

```
Collection: "company_docs"
│
├── Point 1
│   ├── ID: "doc_001"
│   ├── Vector: [0.12, -0.45, ...]
│   └── Metadata: {"source": "handbook.pdf", "page": 12}
│
├── Point 2
│   ├── ID: "doc_002"
│   ├── Vector: [0.98, 0.01, ...]
│   └── Metadata: {"source": "security_policy.txt", "page": 1}
│
└── Point 3
    ├── ID: "doc_003"
    ├── Vector: [-0.30, 0.21, ...]
    └── Metadata: {"source": "handbook.pdf", "page": 3}
```

---

## 6. Vector databases we will use

| Tool | What it is | When to use |
|------|-----------|-------------|
| **FAISS** (Lesson 05) | A library, not a server | Learning, small/medium data, in-process |
| **Qdrant** (Lesson 07) | A real vector database server | Production, metadata filtering, CRUD |
| **pgvector** (Lesson 08) | Vectors inside PostgreSQL | When you already use PostgreSQL |

---

## Exercises

### Beginner
1. Draw the structure of a collection with 3 points, each with different
   metadata.

### Intermediate
2. Why would you want to filter by metadata *before* searching by similarity?
   Give a real example.

### Challenge
3. A flat index compares the query to every vector. If you have 1 million
   vectors and each comparison takes 1 microsecond, how long does one search
   take? Why do real systems need approximate indexes?