"""
Project 1 - Simple RAG with a command-line interface.

Usage:
    python main.py "How many vacation days do I get?"
    python main.py --top-k 5 "What is the password policy?"
    python main.py --verbose "Can employees work from home?"

Requirements: Ollama running, chat model pulled.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag.chunking import chunk_recursive
from rag.embeddings import TextEmbedder
from rag.generator import OllamaGenerator
from rag.vector_store import FAISSVectorStore, StoredDocument


def build_index() -> tuple[TextEmbedder, FAISSVectorStore]:
    """Load, chunk, embed, and store the sample documents."""
    docs_dir = Path(__file__).resolve().parents[2] / "data" / "documents"
    chunks: list[StoredDocument] = []
    for path in sorted(docs_dir.glob("*")):
        if path.suffix.lower() not in (".md", ".txt"):
            continue
        text = path.read_text(encoding="utf-8")
        for i, chunk in enumerate(chunk_recursive(text, chunk_size=300, overlap=50)):
            chunks.append(
                StoredDocument(
                    id=f"{path.name}#{i}",
                    text=chunk,
                    metadata={"source": path.name, "chunk_index": i},
                )
            )

    embedder = TextEmbedder()
    store = FAISSVectorStore(dimension=embedder.dimension)
    store.add(chunks, embedder.embed_texts([c.text for c in chunks]))
    return embedder, store


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple RAG over the sample documents")
    parser.add_argument("question", help="the question to ask")
    parser.add_argument("--top-k", type=int, default=3, help="number of chunks to retrieve")
    parser.add_argument("--verbose", action="store_true", help="print the retrieved chunks")
    args = parser.parse_args()

    generator = OllamaGenerator()
    if not generator.is_available():
        print("Ollama is not running. Start the Ollama app and try again.")
        sys.exit(1)

    print("Building index...")
    embedder, store = build_index()
    print()

    # Retrieve.
    results = store.search(embedder.embed_text(args.question), top_k=args.top_k)
    context = [r.text for r in results]

    if args.verbose:
        print("Retrieved chunks:")
        for r in results:
            print(f"  score={r.score:.3f}  [{r.metadata['source']}]  {r.text[:70]}...")
        print()

    # Generate.
    answer = generator.generate(args.question, context)

    print(f"Question: {args.question}")
    print(f"Answer:   {answer}")
    print("Sources:")
    for r in results:
        print(f"  - {r.metadata['source']} (chunk {r.metadata['chunk_index']}, "
              f"score {r.score:.3f})")


if __name__ == "__main__":
    main()