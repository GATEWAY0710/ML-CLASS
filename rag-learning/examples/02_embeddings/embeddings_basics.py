"""
02_embeddings - turning text into numbers.

An EMBEDDING is a vector that represents the MEANING of a piece of text.

    "Python is a programming language"  ->  [0.12, -0.45, 0.89, ...]  (384 numbers)

The magic: texts with similar meaning get similar vectors.
    "Python is a programming language"  and  "Python programming tutorial"
    are close together.

    "How to cook rice"  is far away.

Why do we need this?
    Computers cannot compare words, but they CAN compare numbers.
    Once text is a vector, we can measure similarity with math.

The model:
    We use "all-MiniLM-L6-v2" from Hugging Face. It runs locally on your
    machine (the first run downloads it, afterwards it is cached).

    - "MiniLM"  = a small, fast transformer model
    - "L6"      = 6 layers (deeper = smarter but slower)
    - "v2"      = version 2
    - It produces 384-dimensional vectors.
"""

from rag.embeddings import TextEmbedder


def main():
    # 1. Load the embedding model (downloads on first run).
    embedder = TextEmbedder()

    # 2. Some example texts.
    sentences = [
        "Python is a programming language",
        "Python programming tutorial",
        "How to cook rice",
        "The cat sat on the mat",
        "A dog barked at the mailman",
    ]

    # 3. Convert all texts to vectors.
    vectors = embedder.embed_texts(sentences)

    print(f"Embedded {len(sentences)} sentences.")
    print(f"Each vector has {vectors.shape[1]} numbers (dimensions).")
    print()

    # 4. Inspect the vectors.
    for sentence, vector in zip(sentences, vectors):
        print(f"  Text: {sentence!r}")
        print(f"  Vector (first 6 numbers): {[round(float(x), 3) for x in vector[:6]]}")
        print(f"  Vector length: {float(__import__('numpy').linalg.norm(vector)):.3f}")
        print()

    # 5. Embed a single query (same model, same dimension).
    query = "Python programming language"
    query_vector = embedder.embed_text(query)
    print(f"Query: {query!r}")
    print(f"Query vector dimension: {query_vector.shape[0]}")
    print()

    # 6. A first peek at similarity (full details in 03_similarity).
    #    We use cosine similarity: 1.0 = identical meaning, 0 = unrelated.
    import numpy as np

    def cosine(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    print("Similarity between query and each sentence:")
    for sentence, vector in zip(sentences, vectors):
        sim = cosine(query_vector, vector)
        print(f"  {sim:6.3f}  {sentence!r}")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------
# Exercise ideas
# ---------------------------------------------------------------------
# 1. Add your own sentences and see how the similarities change.
# 2. Compare "I love programming" with "I love cooking" - why are they
#    closer than you might expect? (Both are about "I love ...")
# 3. Embed the same sentence twice. Are the vectors identical? Why?
# 4. Try a different embedding model (e.g. "all-mpnet-base-v2", 768 dims)
#    by passing model_name to TextEmbedder. Compare the similarity scores.