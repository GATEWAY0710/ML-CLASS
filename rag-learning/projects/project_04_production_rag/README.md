# Project 4 — Production RAG

**Goal:** build a production-style RAG system: Qdrant as the vector store,
an evaluation harness, and request logging.

## What you build

```
question
   |
   v
[Qdrant vector store]  (persistent, filterable)
   |
   v
[Ollama]  ->  answer + sources
   |
   v
[logging]  ->  every request logged with latency
```

Plus an evaluation script that measures retrieval quality on a test set.

## What it uses

- `qdrant-client` — persistent vector store (in-memory mode for learning)
- `rag.chunking`, `rag.embeddings`, `rag.generator`
- `rag.evaluation` — retrieval metrics
- `fastapi` — web API with request logging

## Files

| File | Purpose |
|------|---------|
| `qdrant_store.py` | A Qdrant-backed vector store (drop-in for FAISS) |
| `main.py` | FastAPI app with logging |
| `evaluate.py` | Runs the evaluation set and prints metrics |

## Run it

```bash
python main.py          # start the API
python evaluate.py      # run the evaluation
```

## Try it

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the password policy?"}'
```

## Extend it

- Point Qdrant at a real server (`QDRANT_IN_MEMORY=false`).
- Add per-user filtering (Lesson 20).
- Add a nightly evaluation job that reports metric drift (Lesson 25).