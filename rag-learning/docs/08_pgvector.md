# Lesson 08 — pgvector: Vectors in PostgreSQL

> **What you will learn:** why combine PostgreSQL with vectors, how to create
> vector columns, run similarity search in SQL, and when to choose pgvector
> over FAISS or Qdrant.

---

## 1. Why combine PostgreSQL with vectors?

**pgvector** is an extension for PostgreSQL that adds a `vector` data type
and similarity search operators.

The big advantage: **one database for everything.**

- Your users, orders, and documents live in PostgreSQL.
- Your vectors live in the same database.
- You can filter with normal SQL (`WHERE`, `JOIN`) and search by similarity
  at the same time.
- Transactions, backups, and access control all work as usual.

---

## 2. Setting up pgvector

### Install the extension

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

### Create a table with a vector column

```sql
CREATE TABLE documents (
    id         SERIAL PRIMARY KEY,
    doc_id     TEXT NOT NULL,
    content    TEXT NOT NULL,
    source     TEXT,
    page       INT,
    embedding  vector(384)
);
```

The `vector(384)` column stores 384-dimensional vectors.

---

## 3. Inserting vectors

pgvector accepts vectors as strings:

```python
embedding_str = "[" + ",".join(f"{x:.6f}" for x in vector) + "]"

INSERT INTO documents (doc_id, content, source, page, embedding)
VALUES ('hr_001', 'Employees receive 25 days...', 'handbook.pdf', 12, :embedding)
```

---

## 4. Similarity search in SQL

pgvector provides three distance operators:

| Operator | Meaning | Use |
|----------|---------|-----|
| `<=>` | Cosine distance | Text search (default) |
| `<->` | L2 (Euclidean) distance | When length matters |
| `<#>` | Inner product | When vectors are normalized |

```sql
SELECT doc_id, content, source,
       1 - (embedding <=> :query) AS similarity
FROM documents
ORDER BY embedding <=> :query
LIMIT 3;
```

- `embedding <=> :query` = cosine **distance** (0 = identical).
- `ORDER BY ... ASC` = closest first.
- `1 - distance` = similarity score.

---

## 5. Combining vector search with SQL filters

This is pgvector's superpower — normal SQL and vector search together:

```sql
SELECT doc_id, content, source,
       1 - (embedding <=> :query) AS similarity
FROM documents
WHERE source = 'employee_handbook.pdf'   -- normal SQL filter
ORDER BY embedding <=> :query
LIMIT 3;
```

---

## 6. Indexes for speed

For large tables, add an HNSW index:

```sql
CREATE INDEX ON documents USING hnsw (embedding vector_cosine_ops);
```

This makes similarity search fast by skipping most vectors.

---

## 7. When to choose which

| Tool | Choose when |
|------|-------------|
| **FAISS** | Learning, small data, in-process, no server |
| **Qdrant** | Dedicated vector DB, heavy metadata filtering, CRUD, many users |
| **pgvector** | You already use PostgreSQL and want one database |

---

## Exercises

### Beginner
1. Add a `department` column and filter by it in the `WHERE` clause.

### Intermediate
2. Use the L2 distance operator (`<->`) instead of cosine (`<=>`). Compare
   the results.

### Challenge
3. Create an HNSW index on the embedding column. Does the query get faster
   with many rows?
4. Add a `JOIN`: store users in one table, documents in another, and only
   return documents owned by the current user.