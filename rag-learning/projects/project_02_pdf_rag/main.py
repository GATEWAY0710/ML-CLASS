"""
Project 2 - RAG over PDF documents.

Usage:
    python main.py path/to/file.pdf "Your question"
    python main.py --top-k 5 path/to/file.pdf "Your question"

Requirements: Ollama running, chat model pulled.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pypdf import PdfReader

from rag.chunking import chunk_recursive
from rag.embeddings import TextEmbedder
from rag.generator import OllamaGenerator
from rag.vector_store import FAISSVectorStore, StoredDocument


def load_pdf_pages(path: Path) -> list[tuple[int, str]]:
    """Extract text from each page of a PDF, keeping the page number."""
    reader = PdfReader(str(path))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((page_number, text))
    return pages


def build_index(pdf_path: Path) -> tuple[TextEmbedder, FAISSVectorStore]:
    """Load the PDF, chunk each page, embed, and store."""
    pages = load_pdf_pages(pdf_path)
    if not pages:
        raise ValueError(f"No text found in {pdf_path.name}")

    chunks: list[StoredDocument] = []
    for page_number, text in pages:
        for i, chunk in enumerate(chunk_recursive(text, chunk_size=300, overlap=50)):
            chunks.append(
                StoredDocument(
                    id=f"{pdf_path.name}#p{page_number}#{i}",
                    text=chunk,
                    metadata={
                        "source": pdf_path.name,
                        "page": page_number,
                        "chunk_index": i,
                    },
                )
            )

    embedder = TextEmbedder()
    store = FAISSVectorStore(dimension=embedder.dimension)
    store.add(chunks, embedder.embed_texts([c.text for c in chunks]))
    return embedder, store


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG over a PDF document")
    parser.add_argument("pdf", help="path to the PDF file")
    parser.add_argument("question", help="the question to ask")
    parser.add_argument("--top-k", type=int, default=3, help="number of chunks to retrieve")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"File not found: {pdf_path}")
        sys.exit(1)

    generator = OllamaGenerator()
    if not generator.is_available():
        print("Ollama is not running. Start the Ollama app and try again.")
        sys.exit(1)

    print(f"Loading {pdf_path.name}...")
    embedder, store = build_index(pdf_path)
    print()

    # Retrieve.
    results = store.search(embedder.embed_text(args.question), top_k=args.top_k)
    context = [r.text for r in results]

    # Generate.
    answer = generator.generate(args.question, context)

    print(f"Question: {args.question}")
    print(f"Answer:   {answer}")
    print("Sources:")
    for r in results:
        print(f"  - {r.metadata['source']} (page {r.metadata['page']}, "
              f"score {r.score:.3f})")


if __name__ == "__main__":
    main()