"""
embeddings.py - turns text into vectors (numbers).

What is an embedding?
    A model that converts a piece of text into a list of numbers (a vector).
    The numbers are chosen so that texts with similar MEANING end up with
    similar numbers.

    Example:
        "Python is a programming language"  ->  [0.12, -0.45, 0.89, ...]  (384 numbers)
        "Python programming tutorial"        ->  [0.11, -0.44, 0.88, ...]  (very close!)
        "How to cook rice"                   ->  [-0.30, 0.21, -0.05, ...]  (far away)

    The model we use is "all-MiniLM-L6-v2" from Hugging Face. It runs
    entirely on your machine (no internet needed after the first download).

Why do we need embeddings?
    Computers cannot compare words directly, but they CAN compare numbers.
    Once text is a vector, we can measure "how similar" two texts are by
    measuring how close their vectors are. That is the heart of RAG.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from rag.config import get_settings


class TextEmbedder:
    """
    A wrapper around a sentence-transformers embedding model.

    Usage:
        embedder = TextEmbedder()
        vector = embedder.embed_text("Hello world")        # one text
        vectors = embedder.embed_texts(["a", "b", "c"])    # many texts
    """

    def __init__(self, model_name: str | None = None):
        # Lazy import: we only load the heavy model when someone actually
        # creates a TextEmbedder. This keeps other scripts fast.
        from sentence_transformers import SentenceTransformer

        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        print(f"Loading embedding model: {self.model_name} ...")
        self.model = SentenceTransformer(self.model_name)
        print("Embedding model ready.\n")

    # ------------------------------------------------------------------
    def embed_text(self, text: str) -> np.ndarray:
        """
        Convert ONE piece of text into a vector.

        Returns a numpy array of shape (embedding_dim,), e.g. (384,).
        """
        return self.embed_texts([text])[0]

    # ------------------------------------------------------------------
    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """
        Convert MANY pieces of text into vectors.

        Returns a numpy array of shape (num_texts, embedding_dim).
        """
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)

        # encode() returns a numpy array of shape (n, dim).
        # normalize_embeddings=True makes every vector length 1, which
        # makes cosine similarity equal to the dot product (see 03_similarity).
        vectors = self.model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    # ------------------------------------------------------------------
    @property
    def dimension(self) -> int:
        """The number of numbers in each vector (e.g. 384)."""
        # Newer sentence-transformers renamed this method. Try the new name
        # first, fall back to the old one for older versions.
        if hasattr(self.model, "get_embedding_dimension"):
            return self.model.get_embedding_dimension()
        return self.model.get_sentence_embedding_dimension()


# ---------------------------------------------------------------------
# A tiny helper so you can test embeddings quickly:
#   python src/rag/embeddings.py
# ---------------------------------------------------------------------
if __name__ == "__main__":
    embedder = TextEmbedder()

    sentences = [
        "Python is a programming language",
        "Python programming tutorial",
        "How to cook rice",
    ]

    vectors = embedder.embed_texts(sentences)
    print(f"Embedded {len(sentences)} sentences.")
    print(f"Each vector has {vectors.shape[1]} numbers (dimensions).")
    print()
    for sentence, vector in zip(sentences, vectors):
        print(f"  Text: {sentence!r}")
        print(f"  Vector (first 8 numbers): {vector[:8]}")
        print()