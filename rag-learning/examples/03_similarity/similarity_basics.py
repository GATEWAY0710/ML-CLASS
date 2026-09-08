"""
03_similarity - measuring how close two vectors are.

Once text is a vector, "how similar are these two texts?" becomes
"how close are these two vectors?"

We learn three ways to measure closeness:

1. COSINE SIMILARITY  - the angle between two vectors (0 to 1)
2. EUCLIDEAN DISTANCE - the straight-line distance (0 to infinity)
3. DOT PRODUCT        - a fast shortcut when vectors are normalized

The classic example:
    Query:  "How do I learn Python?"
    Doc A:  "Python programming tutorial"     <- close (same topic)
    Doc B:  "How to cook rice"                <- far (different topic)

We implement cosine similarity FROM SCRATCH first, so you see exactly
what it computes. Then we compare with numpy.
"""

import math

import numpy as np

from rag.embeddings import TextEmbedder


# ---------------------------------------------------------------------
# 1. Cosine similarity from scratch
# ---------------------------------------------------------------------
def cosine_similarity(vector_a, vector_b):
    """
    Cosine similarity measures the ANGLE between two vectors.

    Formula:
        cos(theta) = (a . b) / (|a| * |b|)

        a . b   = dot product = sum(a_i * b_i)
        |a|     = length of a = sqrt(sum(a_i^2))

    Result:
        1.0  -> same direction (very similar)
        0.0  -> perpendicular (unrelated)
       -1.0  -> opposite direction (very dissimilar)

    For text embeddings, values are almost always between 0 and 1.
    """
    # Dot product: multiply matching numbers, then add them all up.
    dot = sum(x * y for x, y in zip(vector_a, vector_b))

    # Lengths of each vector.
    len_a = math.sqrt(sum(x * x for x in vector_a))
    len_b = math.sqrt(sum(y * y for y in vector_b))

    # Avoid dividing by zero.
    if len_a == 0 or len_b == 0:
        return 0.0

    return dot / (len_a * len_b)


# ---------------------------------------------------------------------
# 2. Euclidean distance from scratch
# ---------------------------------------------------------------------
def euclidean_distance(vector_a, vector_b):
    """
    Euclidean distance is the straight-line distance between two points.

    Formula:
        d = sqrt( sum( (a_i - b_i)^2 ) )

    Result:
        0.0  -> identical vectors
        bigger -> farther apart

    NOTE: distance is the OPPOSITE of similarity.
    Small distance = similar. Large distance = dissimilar.
    """
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(vector_a, vector_b)))


# ---------------------------------------------------------------------
# 3. Dot product
# ---------------------------------------------------------------------
def dot_product(vector_a, vector_b):
    """Dot product = sum of element-wise products."""
    return sum(x * y for x, y in zip(vector_a, vector_b))


# ---------------------------------------------------------------------
# Demo with real embeddings
# ---------------------------------------------------------------------
def main():
    embedder = TextEmbedder()

    query = "How do I learn Python?"
    documents = [
        "Python programming tutorial",
        "Python for beginners course",
        "How to cook rice",
        "Best rice recipes for dinner",
    ]

    query_vector = embedder.embed_text(query)
    doc_vectors = embedder.embed_texts(documents)

    print(f"Query: {query!r}")
    print()
    print("Comparing the query with each document:")
    print(f"{'Document':<35} {'Cosine':>8} {'Euclid':>8} {'Dot':>8}")
    print("-" * 62)
    for doc, vec in zip(documents, doc_vectors):
        cos = cosine_similarity(query_vector, vec)
        euc = euclidean_distance(query_vector, vec)
        dot = dot_product(query_vector, vec)
        print(f"{doc[:33]:<35} {cos:8.3f} {euc:8.3f} {dot:8.3f}")

    print()
    print("What to notice:")
    print("  - Python docs have HIGH cosine (close to 1) and SMALL distance.")
    print("  - Rice docs have LOW cosine and LARGE distance.")
    print("  - Cosine and dot product rank documents the same way here,")
    print("    because our embeddings are normalized (length 1).")
    print()

    # -----------------------------------------------------------------
    # Why cosine is usually preferred for text
    # -----------------------------------------------------------------
    print("Why cosine similarity?")
    print("  Cosine ignores the LENGTH of the vectors and only looks at")
    print("  the DIRECTION. A long document and a short document about the")
    print("  same topic get similar cosine scores, even though their")
    print("  vectors have different lengths.")
    print()

    # -----------------------------------------------------------------
    # numpy versions (what you'd actually use in practice)
    # -----------------------------------------------------------------
    print("numpy versions (for comparison):")
    for doc, vec in zip(documents, doc_vectors):
        cos_np = float(np.dot(query_vector, vec) / (
            np.linalg.norm(query_vector) * np.linalg.norm(vec)))
        euc_np = float(np.linalg.norm(query_vector - vec))
        print(f"  {doc[:33]:<35} cos={cos_np:8.3f}  euc={euc_np:8.3f}")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------
# Exercise ideas
# ---------------------------------------------------------------------
# 1. Add a document "Python is used for data science" - where does it rank?
# 2. Compute cosine similarity between "cat" and "dog", then "cat" and
#    "car". Which pair is more similar? Why?
# 3. Two identical texts: what are cosine, euclidean, and dot product?
# 4. When would euclidean distance be a better choice than cosine?
#    (Hint: think about when vector LENGTH carries meaning.)