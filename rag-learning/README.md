# RAG Learning — Build a RAG System from Scratch

A complete, beginner-friendly course on **Retrieval-Augmented Generation**
and **vector databases**. You build everything from scratch first — no
frameworks hiding the details — then learn LangChain, LangGraph, and FastAPI
on top.

```
Question ──► Embed ──► Vector Search ──► Relevant Chunks ──► Prompt ──► Ollama ──► Answer
```

Everything runs **locally**: Hugging Face embeddings, FAISS/Qdrant/pgvector,
and Ollama for the LLM. No API keys, no cloud, no cost.

---

## What you will learn

| Part | Topic | Docs | Examples |
|------|-------|------|----------|
| 1 | Vector fundamentals | `docs/01` | `examples/01` |
| 2 | Embeddings | `docs/02` | `examples/02` |
| 3 | Similarity search | `docs/03` | `examples/03` |
| 4 | Vector databases | `docs/04` | — |
| 5 | FAISS | `docs/05` | `examples/04` |
| 6 | Metadata filtering | `docs/06` | `examples/04` |
| 7 | Qdrant | `docs/07` | `examples/05` |
| 8 | pgvector | `docs/08` | `examples/05` |
| 9 | Document processing | `docs/09` | `examples/06` |
| 10 | Chunking | `docs/10` | `examples/07` |
| 11 | Basic RAG from scratch | `docs/11` | `examples/08` |
| 12 | Retrieval (dense vs sparse) | `docs/12` | `examples/09` |
| 13 | Hybrid search (RRF) | `docs/13` | `examples/09` |
| 14 | Reranking | `docs/14` | `examples/10` |
| 15 | Prompts and context | `docs/15` | — |
| 16 | Query transformation | `docs/16` | `examples/11` |
| 17 | Conversational RAG | `docs/17` | `examples/12` |
| 18 | RAG evaluation | `docs/18` | `examples/13` |
| 19 | Hallucination and grounding | `docs/19` | — |
| 20 | RAG security | `docs/20` | — |
| 21 | Advanced RAG | `docs/21` | — |
| 22 | LangChain | `docs/22` | `examples/14` |
| 23 | LangGraph | `docs/23` | `examples/15` |
| 24 | FastAPI | `docs/24` | `api/` |
| 25 | Production RAG | `docs/25` | `projects/` |

---

## Setup

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
pip install -e .          # installs the src/rag package
```

### 2. Configure `.env`

```bash
cp .env.example .env
```

Edit `.env`:
- `OLLAMA_CHAT_MODEL` — your Ollama model (default `qwen2.5:3b`)
- `PG_PASSWORD` — your PostgreSQL password (for the pgvector example)

### 3. Start Ollama

1. Install [Ollama](https://ollama.com).
2. Start the Ollama app.
3. Pull a chat model:

```bash
ollama pull qwen2.5:3b
```

### 4. Verify

```bash
python src/rag/config.py          # shows your settings
python examples/01_vectors/vectors_basics.py
```

---

## How to use this course

1. **Read the docs in order** — each one is a short lesson with exercises.
2. **Run each example** — every example is verified and runnable.
3. **Do the exercises** — the `# Exercise ideas` section at the bottom of
   each example tells you what to try.
4. **Build the projects** — after Part 11, try `projects/project_01`; after
   Part 25, try `projects/project_04`.

### The examples that need Ollama

Examples 08, 11, 12, 13, 14, 15 and the projects need Ollama running.
They check for it and print a friendly message if it is not running.

### The examples that need PostgreSQL

`examples/05_qdrant/pgvector_basics.py` needs a running PostgreSQL with the
`vector` extension. See `examples/05_qdrant/setup_db.sql` and put your
password in `.env`. Without it, the example exits gracefully.

---

## Repository layout

```
rag-learning/
├── docs/            # 25 lessons (markdown)
├── examples/        # 15 runnable examples (01-15)
├── src/rag/         # the reusable RAG package (framework-free)
├── api/             # FastAPI web API
├── projects/        # 4 capstone projects
├── data/            # sample documents
├── requirements.txt
├── .env.example
└── pyproject.toml
```

---

## The `src/rag` package

Everything in the course is built on this small package — no framework:

| Module | What it does |
|--------|--------------|
| `config.py` | Reads settings from `.env` |
| `embeddings.py` | Wraps sentence-transformers |
| `chunking.py` | 5 chunking strategies |
| `vector_store.py` | FAISS wrapper |
| `retriever.py` | Dense retrieval |
| `generator.py` | Ollama LLM wrapper |
| `rag_pipeline.py` | The full RAG pipeline |
| `evaluation.py` | Retrieval metrics from scratch |

---

## Interview questions

After finishing the course, you should be able to answer:

1. What is RAG and why does it reduce hallucination?
2. What is the difference between dense and sparse retrieval?
3. How does Reciprocal Rank Fusion merge two rankings?
4. Why is a cross-encoder better than a bi-encoder for reranking?
5. What is HyDE and why does it work?
6. How do you measure retrieval quality? Generation quality?
7. What is prompt injection and how do you defend against it?
8. When would you choose FAISS vs Qdrant vs pgvector?
9. What is the two-stage retrieval pattern?
10. How does LangGraph differ from a linear LangChain chain?

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `Ollama is not running` | Start the Ollama app, then re-run |
| `password authentication failed` | Put the real `PG_PASSWORD` in `.env` |
| Slow first run | The embedding model downloads once (~90MB) |
| `ModuleNotFoundError: rag` | Run `pip install -e .` from this folder |