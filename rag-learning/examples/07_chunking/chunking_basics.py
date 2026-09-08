"""
07_chunking - splitting documents into pieces.

Why chunk?
    A RAG system cannot send a whole 50-page document to the LLM. Instead
    we split it into small chunks, embed each chunk, and retrieve the most
    relevant chunks for each question.

The chunk size trade-off:
    Too small  -> each chunk misses context
                  ("the company" with no idea which company)
    Too large  -> each chunk has lots of irrelevant text
                  (similarity scores get diluted)

This example shows five chunking strategies from the rag package:
    1. Fixed-size   - cut every N characters
    2. Sentence     - group N sentences
    3. Paragraph    - one paragraph per chunk
    4. Recursive    - cut at natural boundaries (paragraph > line > sentence > word)
    5. Semantic     - cut where the topic changes (uses embeddings)

We also show a BAD example (too small) and a GOOD example (right size)
so you can see the difference.
"""

from pathlib import Path

from rag.chunking import (
    chunk_by_fixed_size,
    chunk_by_paragraph,
    chunk_by_sentence,
    chunk_recursive,
    chunk_semantic,
)
from rag.embeddings import TextEmbedder


def main():
    # Load a real document from the repo.
    doc_path = Path(__file__).resolve().parents[2] / "data" / "documents" / "employee_handbook.md"
    text = doc_path.read_text(encoding="utf-8")

    print(f"Loaded {doc_path.name} ({len(text)} characters)")
    print()

    # ------------------------------------------------------------------
    # BAD example: too small
    # ------------------------------------------------------------------
    print("=" * 60)
    print("BAD: fixed-size chunking with chunk_size=50")
    print("=" * 60)
    bad_chunks = chunk_by_fixed_size(text, chunk_size=50, overlap=0)
    for i, c in enumerate(bad_chunks[:4]):
        print(f"  [{i}] {c!r}")
    print(f"  ... ({len(bad_chunks)} chunks total)")
    print("  Problem: chunks cut mid-word, no context.")
    print()

    # ------------------------------------------------------------------
    # GOOD example: recursive chunking
    # ------------------------------------------------------------------
    print("=" * 60)
    print("GOOD: recursive chunking (300 chars, 50 overlap)")
    print("=" * 60)
    good_chunks = chunk_recursive(text, chunk_size=300, overlap=50)
    for i, c in enumerate(good_chunks[:4]):
        print(f"  [{i}] ({len(c)} chars) {c[:90]}...")
    print(f"  ... ({len(good_chunks)} chunks total)")
    print("  Chunks cut at sentence/paragraph boundaries.")
    print()

    # ------------------------------------------------------------------
    # Compare all strategies
    # ------------------------------------------------------------------
    print("=" * 60)
    print("COMPARISON of all strategies")
    print("=" * 60)

    strategies = {
        "fixed-size (300/50)": chunk_by_fixed_size(text, 300, 50),
        "sentence (3 per chunk)": chunk_by_sentence(text, 3),
        "paragraph": chunk_by_paragraph(text),
        "recursive (300/50)": chunk_recursive(text, 300, 50),
    }

    for name, chunks in strategies.items():
        sizes = [len(c) for c in chunks]
        print(f"  {name:<24} chunks={len(chunks):<3} size min={min(sizes):<4} "
              f"avg={sum(sizes)//len(sizes):<4} max={max(sizes)}")

    # ------------------------------------------------------------------
    # Semantic chunking (needs embeddings - slower)
    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("SEMANTIC chunking (uses embeddings, threshold=0.75)")
    print("=" * 60)
    embedder = TextEmbedder()
    semantic_chunks = chunk_semantic(text, embedder, threshold=0.75)
    for i, c in enumerate(semantic_chunks):
        print(f"  [{i}] ({len(c)} chars) {c[:90]}...")
    print()

    # ------------------------------------------------------------------
    # Show what a chunk looks like in a RAG system
    # ------------------------------------------------------------------
    print("=" * 60)
    print("A chunk as it would be stored in a vector store:")
    print("=" * 60)
    chunk = good_chunks[0]
    print(f"  text: {chunk[:120]}...")
    print(f"  metadata: {{'source': 'employee_handbook.md', 'chunk_index': 0}}")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------
# Exercise ideas
# ---------------------------------------------------------------------
# 1. Try chunk_size=100 and chunk_size=1000. How does the number of chunks
#    change? Which size seems best for the handbook?
# 2. Compare chunk_by_sentence(text, 1) vs chunk_by_sentence(text, 5).
#    When would you want 1 sentence per chunk?
# 3. Write a question that would be answered well by a small chunk, and one
#    that needs a large chunk. (Hint: "What is the leave policy?" needs
#    context; "What is the company called?" might not.)
# 4. Look at the semantic chunks. Do they match the document's sections
#    (Welcome, Annual Leave, Working Hours, ...)?