# Project 2 — PDF RAG

**Goal:** build a RAG system that answers questions about PDF documents.

## What you build

```
$ python main.py data/sample/company_report.pdf "What is the revenue?"

Question: What is the revenue?
Answer: Revenue grew to $12.4M in 2025, up 18% year over year.
Sources:
  - company_report.pdf (page 2, score 0.612)
```

## What it uses

- `pypdf` — extract text from PDF pages
- `rag.chunking` — recursive chunking
- `rag.embeddings` — all-MiniLM-L6-v2
- `rag.vector_store` — FAISS
- `rag.generator` — Ollama

## Steps

1. Load a PDF with `pypdf`, keeping the page number per page.
2. Chunk each page (300 chars, 50 overlap), storing `page` in metadata.
3. Embed and store in FAISS.
4. For each question: embed → search → build prompt → ask Ollama.
5. Print the answer and the sources (with page numbers).

## Run it

```bash
python main.py path/to/file.pdf "Your question"
```

Requirements: Ollama running, chat model pulled.

## Extend it

- Accept multiple PDFs.
- Add a `--top-k` flag.
- Print the page number in the sources (already in the metadata).