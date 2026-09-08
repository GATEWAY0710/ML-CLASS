"""
chunking.py - splits long documents into small pieces (chunks).

Why do we need chunking?
    A RAG system answers questions using the most relevant pieces of your
    documents. If a document is 50 pages long, we cannot send all of it to
    the LLM (too much text, too slow, too expensive). Instead we:

        1. Split the document into small chunks (a few sentences each).
        2. Embed each chunk separately.
        3. When a question arrives, find the chunks most similar to it.

    The chunk size matters:
        - Too small  -> each chunk misses context (e.g. "the company" with
                        no idea which company).
        - Too large  -> each chunk contains lots of irrelevant text, so
                        similarity scores get diluted.

This module implements several chunking strategies FROM SCRATCH so you can
see exactly what each one does. (LangChain has its own versions - we will
compare them in Part 22.)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


# ---------------------------------------------------------------------
# 1. Fixed-size chunking
# ---------------------------------------------------------------------
def chunk_by_fixed_size(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    """
    Split text into chunks of a fixed number of characters.

    chunk_size: how many characters per chunk.
    overlap:    how many characters from the end of one chunk are repeated
                at the start of the next chunk.

    Why overlap?
        If a sentence is split in half by a chunk boundary, the second half
        has no idea what the first half said. Overlap keeps a little context
        so the meaning survives the cut.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size")

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunks.append(text[start:end])
        if end == text_len:
            break
        start = end - overlap

    return chunks


# ---------------------------------------------------------------------
# 2. Sentence chunking
# ---------------------------------------------------------------------
def split_sentences(text: str) -> list[str]:
    """Split text into sentences using a simple regex."""
    # Split after . ! ? followed by a space or end of string.
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


def chunk_by_sentence(text: str, max_sentences: int = 3) -> list[str]:
    """
    Group sentences into chunks of up to max_sentences sentences each.
    This keeps each chunk grammatically complete.
    """
    sentences = split_sentences(text)
    chunks: list[str] = []
    for i in range(0, len(sentences), max_sentences):
        group = sentences[i : i + max_sentences]
        chunks.append(" ".join(group))
    return chunks


# ---------------------------------------------------------------------
# 3. Paragraph chunking
# ---------------------------------------------------------------------
def chunk_by_paragraph(text: str) -> list[str]:
    """
    Split text into paragraphs (blocks separated by blank lines).
    Each paragraph becomes one chunk.
    """
    paragraphs = re.split(r"\n\s*\n", text.strip())
    return [p.strip() for p in paragraphs if p.strip()]


# ---------------------------------------------------------------------
# 4. Recursive character chunking
# ---------------------------------------------------------------------
def chunk_recursive(
    text: str,
    chunk_size: int = 300,
    overlap: int = 50,
    separators: list[str] | None = None,
) -> list[str]:
    """
    The "smart" fixed-size approach used by LangChain.

    Idea:
        Instead of cutting at an arbitrary character, we try to cut at a
        natural boundary. We try separators in order:
            ["\n\n", "\n", ". ", " "]   (paragraph, line, sentence, word)

        If a piece is still too big after trying all separators, we cut it
        at the character level as a last resort.

    This keeps chunks mostly at paragraph/sentence boundaries, which is
    much better for meaning than a blind character cut.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " "]

    def _split(text: str, seps: list[str]) -> list[str]:
        if len(text) <= chunk_size:
            return [text]
        if not seps:
            # No separator left: cut at the character level.
            return chunk_by_fixed_size(text, chunk_size, overlap)
        sep = seps[0]
        pieces = text.split(sep)
        # Rebuild pieces that are still too large by recursing.
        result: list[str] = []
        for piece in pieces:
            if len(piece) <= chunk_size:
                result.append(piece)
            else:
                result.extend(_split(piece, seps[1:]))
        return result

    # Split, then merge small pieces back up to chunk_size.
    raw = _split(text, separators)
    chunks: list[str] = []
    current = ""
    for piece in raw:
        if len(current) + len(piece) + 1 <= chunk_size:
            current = f"{current} {piece}".strip()
        else:
            if current:
                chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks


# ---------------------------------------------------------------------
# 5. Semantic chunking (simple version)
# ---------------------------------------------------------------------
def chunk_semantic(
    text: str,
    embedder,
    max_chunk_size: int = 400,
    threshold: float = 0.75,
) -> list[str]:
    """
    Split text into chunks based on MEANING rather than fixed sizes.

    Idea:
        1. Split the text into sentences.
        2. Embed each sentence.
        3. Compare each sentence to the previous one using cosine similarity.
        4. If the similarity drops below `threshold`, the topic probably
           changed -> start a new chunk.

    This needs an embedding model, so it is slower than the other methods,
    but it produces chunks that each cover ONE topic.

    Note: this is a simplified version. Real semantic chunkers also look at
    the similarity between a sentence and the whole chunk so far.
    """
    sentences = split_sentences(text)
    if not sentences:
        return []

    vectors = embedder.embed_texts(sentences)
    chunks: list[str] = []
    current = sentences[0]

    for i in range(1, len(sentences)):
        sim = _cosine(vectors[i - 1], vectors[i])
        # If the topic changed OR the chunk is getting too big, close it.
        if sim < threshold or len(current) + len(sentences[i]) > max_chunk_size:
            chunks.append(current)
            current = sentences[i]
        else:
            current = f"{current} {sentences[i]}"

    chunks.append(current)
    return chunks


def _cosine(a, b) -> float:
    """Cosine similarity between two vectors (see 03_similarity)."""
    import numpy as np

    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
    return float(np.dot(a, b) / denom)


# ---------------------------------------------------------------------
# A helper that shows all strategies on one text.
# ---------------------------------------------------------------------
def demo_chunking(text: str, embedder=None) -> None:
    """Print the result of every chunking strategy on `text`."""
    print("=" * 60)
    print("FIXED-SIZE chunking (300 chars, 50 overlap)")
    print("=" * 60)
    for i, c in enumerate(chunk_by_fixed_size(text, 300, 50)):
        print(f"  [{i}] ({len(c)} chars) {c[:80]}...")

    print()
    print("=" * 60)
    print("SENTENCE chunking (3 sentences per chunk)")
    print("=" * 60)
    for i, c in enumerate(chunk_by_sentence(text, 3)):
        print(f"  [{i}] {c[:80]}...")

    print()
    print("=" * 60)
    print("PARAGRAPH chunking")
    print("=" * 60)
    for i, c in enumerate(chunk_by_paragraph(text)):
        print(f"  [{i}] {c[:80]}...")

    print()
    print("=" * 60)
    print("RECURSIVE chunking (300 chars, 50 overlap)")
    print("=" * 60)
    for i, c in enumerate(chunk_recursive(text, 300, 50)):
        print(f"  [{i}] ({len(c)} chars) {c[:80]}...")

    if embedder is not None:
        print()
        print("=" * 60)
        print("SEMANTIC chunking (threshold 0.75)")
        print("=" * 60)
        for i, c in enumerate(chunk_semantic(text, embedder)):
            print(f"  [{i}] {c[:80]}...")


if __name__ == "__main__":
    sample = (
        "The company was founded in 2010 by two engineers. "
        "It makes software for small businesses. "
        "The main product is an accounting tool. "
        "Employees receive 25 days of annual leave. "
        "The leave policy is described in the employee handbook. "
        "New employees must complete a two-week onboarding program. "
        "The onboarding covers security training and product training. "
        "The office is located in Berlin, Germany. "
        "The company has offices in Berlin and London. "
        "Remote work is allowed two days per week. "
    )
    demo_chunking(sample)