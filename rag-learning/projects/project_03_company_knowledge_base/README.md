# Project 3 — Company Knowledge Base

**Goal:** build a company knowledge base with hybrid search, reranking, and
a FastAPI web interface.

## What you build

A knowledge base over the company documents (`data/documents/`) that uses
the advanced techniques from Lessons 12-14:

```
question
   |
   +----> dense retrieval (FAISS)   -> ranked list A
   |
   +----> sparse retrieval (BM25)   -> ranked list B
   |
   v
RRF fusion -> top 10
   |
   v
cross-encoder reranking -> top 3
   |
   v
Ollama -> answer + sources
```

## What it uses

- `rag.chunking`, `rag.embeddings`, `rag.vector_store`
- `rank_bm25` — sparse retrieval
- `sentence_transformers.CrossEncoder` — reranking (optional)
- `rag.generator` — Ollama
- `fastapi` — web API

## Files

| File | Purpose |
|------|---------|
| `knowledge_base.py` | The hybrid + rerank retrieval class |
| `main.py` | FastAPI app exposing `/ask` and `/retrieve` |

## Run it

```bash
python main.py
```

Then open http://localhost:8000/docs.

## Try it

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the password policy?"}'
```

## A note on reranking

Reranking is **off by default** (`rerank=False`). The default reranker
(`ms-marco-MiniLM-L-12-v2`) is trained on web search data and can rank
domain documents oddly. Enable it with `KnowledgeBase(rerank=True)` and
compare — keep whichever scores better on your evaluation set (Lesson 18).

## Extend it

- Add query rewriting (Lesson 16) before retrieval.
- Add per-user filtering (Lesson 20).
- Add an evaluation endpoint that runs the eval set (Lesson 18).