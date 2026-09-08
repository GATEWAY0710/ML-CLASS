# Lesson 25 — Production RAG

> **What you will learn:** the differences between a learning RAG system and
> a production one — scale, monitoring, deployment, and cost.

---

## 1. Learning vs production

| Aspect | Learning (this course) | Production |
|--------|----------------------|------------|
| Vector store | FAISS in memory | Qdrant / pgvector / Pinecone |
| Embeddings | `all-MiniLM-L6-v2` (local) | Same, or a hosted API |
| LLM | Ollama (local) | Ollama, or a hosted API |
| Indexing | On startup, every run | Background pipeline, incremental |
| Monitoring | None | Logging, metrics, alerts |
| Access control | None | Auth + per-user filtering |
| Scale | 13 chunks | Millions of chunks, many users |

---

## 2. The production architecture

```
                    ┌─────────────────────────────┐
                    │   Ingestion pipeline        │
                    │  new docs -> load -> chunk  │
                    │  -> embed -> store          │
                    └──────────────┬──────────────┘
                                   v
                    ┌─────────────────────────────┐
                    │   Vector store (Qdrant/     │
                    │   pgvector, replicated)     │
                    └──────────────┬──────────────┘
                                   ^
                    ┌──────────────┴──────────────┐
                    │   API service (FastAPI)     │
                    │  auth -> retrieve -> rerank │
                    │  -> generate -> answer      │
                    └──────────────┬──────────────┘
                                   v
                    ┌─────────────────────────────┐
                    │   Monitoring & evaluation   │
                    │  logs, metrics, eval set    │
                    └─────────────────────────────┘
```

---

## 3. Key production concerns

### Scale
- **Vector store** — FAISS is in-process; Qdrant/pgvector serve many users.
- **Indexing** — re-index only changed documents, not everything.
- **Caching** — cache frequent questions and their answers.

### Monitoring
- **Latency** — time each stage (retrieve, rerank, generate).
- **Quality** — run the evaluation set (Lesson 18) on every change.
- **Errors** — log failed requests, Ollama outages, empty retrievals.

### Deployment
- **Containerize** — Docker image for the API.
- **Secrets** — `.env` in production, never in the repo.
- **Scaling** — multiple API replicas behind a load balancer.

### Cost
- **Embeddings** — local models are free but use CPU/GPU.
- **LLM** — Ollama is free but needs a GPU for large models.
- **Hosted alternatives** — OpenAI/Anthropic embeddings + chat cost per
  token; fine for small scale.

---

## 4. The evaluation loop

Production RAG is never "done". The loop:

```
collect real questions
      |
      v
add to evaluation set
      |
      v
run metrics (Lesson 18)
      |
      v
improve (rerank? hybrid? better chunks?)
      |
      v
deploy, monitor, repeat
```

---

## Exercises

### Beginner
1. List the three biggest differences between the course RAG and a
   production RAG.

### Intermediate
2. Add logging to the FastAPI app: log each request, its latency, and the
   sources used.

### Challenge
3. Containerize the API with a Dockerfile.
4. Set up an evaluation job that runs the eval set nightly and reports
   metric drift.