# Lesson 06 — Metadata

> **What you will learn:** what metadata is, why it matters, and how to use
> it for filtering, source tracking, and access control.

---

## 1. What is metadata?

**Metadata** is extra information attached to a stored vector. It describes
the vector without being part of the vector itself.

```python
{
    "text": "Employees receive annual leave...",
    "source": "employee_handbook.pdf",
    "page": 12,
    "department": "HR"
}
```

The vector is the numbers that represent the text's meaning. The metadata is
everything else you want to know about that text.

---

## 2. Why metadata matters

### Source tracking

When a RAG system answers a question, the user wants to know *where* the
answer came from:

```
Answer: Employees receive 25 days of annual leave per year.
Sources:
- employee_handbook.pdf, page 12
```

Without metadata, you cannot show sources.

### Filtering

You often want to search only a subset of documents:

> "Find the most similar chunks, but only from `source = handbook.pdf`."

### Access control

In a multi-user system, a user should only see documents they are allowed
to see. Metadata can store the owner:

```python
{"owner": "alice", "department": "HR"}
```

Then you filter by `owner = current_user` before searching.

### Document management

Metadata lets you track, update, and delete specific documents:

```python
{"doc_id": "hr_001", "uploaded_at": "2026-01-15", "version": 3}
```

---

## 3. Metadata in FAISS

FAISS itself does not store metadata. We keep it in a Python dictionary
alongside the index:

```python
store.documents[internal_id] = StoredDocument(
    id="hr_001",
    text="Employees receive 25 days of annual leave...",
    metadata={"source": "employee_handbook.pdf", "page": 12},
)
```

When we search, we get back the internal id, then look up the document and
its metadata.

**The limitation:** FAISS filters *after* search. If you search 1 million
vectors and only 3 match your filter, FAISS still compares against all
1 million. A real vector database filters *during* search.

---

## 4. Metadata in Qdrant

Qdrant stores metadata as a **payload** attached to each point, and it
filters *during* search:

```python
results = client.query_points(
    collection_name="company_docs",
    query=query_vector,
    limit=3,
    query_filter=Filter(
        must=[FieldCondition(key="department", match=MatchValue(value="HR"))]
    ),
)
```

---

## 5. Common metadata fields

| Field | Example | Why |
|-------|---------|-----|
| `text` | The chunk text | Needed to show the user the source |
| `source` | `employee_handbook.pdf` | Where the text came from |
| `page` | `12` | Which page |
| `doc_id` | `hr_001` | Unique document identifier |
| `department` | `HR` | For filtering |
| `owner` | `alice` | For access control |
| `uploaded_at` | `2026-01-15` | For time-based filtering |
| `version` | `3` | For document versioning |

---

## Exercises

### Beginner
1. Add a `user` field to metadata. How would you make sure a user only sees
   their own documents?

### Intermediate
2. Add a `date` field. How would you search only documents from this year?

### Challenge
3. Why is filtering DURING search (Qdrant) better than filtering AFTER search
   (FAISS)? (Hint: think about 1 million vectors where only 3 match.)