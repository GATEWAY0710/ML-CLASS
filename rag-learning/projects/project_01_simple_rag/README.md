# Project 1 — Simple RAG

**Goal:** build a working RAG system over the sample documents, with a
command-line interface.

## What you build

```
$ python main.py "How many vacation days do I get?"

Question: How many vacation days do I get?
Answer: Employees receive 25 days of annual leave per year.
Sources:
  - employee_handbook.md (chunk 1, score 0.577)
```

## What it uses

- `rag.chunking` — recursive chunking
- `rag.embeddings` — all-MiniLM-L6-v2
- `rag.vector_store` — FAISS
- `rag.generator` — Ollama

## Steps

1. Load `data/documents/*.md` and `*.txt`.
2. Chunk each document (300 chars, 50 overlap).
3. Embed and store in FAISS.
4. For each question: embed → search top 3 → build prompt → ask Ollama.
5. Print the answer and the sources.

## Run it

```bash
python main.py "How many vacation days do I get?"
python main.py "What is the password policy?"
python main.py "Can employees work from home?"
```

Requirements: Ollama running, chat model pulled.

## Extend it

- Add a `--top-k` flag.
- Add a `--verbose` flag that prints the retrieved chunks.
- Ask a question not in the documents — does it say "I don't know"?