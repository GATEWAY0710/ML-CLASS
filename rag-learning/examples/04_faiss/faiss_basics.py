"""
04_faiss - your first vector search system.

FAISS (Facebook AI Similarity Search) is a library from Meta for fast
similarity search. It is the simplest way to build a vector search system.

The full pipeline:

    1. Create sample documents (text pieces).
    2. Generate embeddings (text -> vectors).
    3. Store the vectors in a FAISS index.
    4. Embed a query.
    5. Search the index for the closest vectors.
    6. Map the results back to the original documents.

We use the FAISSVectorStore from the rag package, which wraps FAISS.
This example shows each step explicitly so you can see what happens.
"""

import numpy as np

from rag.embeddings import TextEmbedder
from rag.vector_store import FAISSVectorStore, StoredDocument


def main():
    # ------------------------------------------------------------------
    # Step 1: Create sample documents
    # ------------------------------------------------------------------
    documents = [
        StoredDocument(
            id="1",
            text="Employees receive 25 days of annual leave per year.",
            metadata={"source": "handbook.pdf", "page": 12},
        ),
        StoredDocument(
            id="2",
            text="The office is located in Berlin, Germany.",
            metadata={"source": "handbook.pdf", "page": 3},
        ),
        StoredDocument(
            id="3",
            text="New employees complete a two-week onboarding program.",
            metadata={"source": "handbook.pdf", "page": 5},
        ),
        StoredDocument(
            id="4",
            text="Remote work is allowed up to two days per week.",
            metadata={"source": "handbook.pdf", "page": 7},
        ),
        StoredDocument(
            id="5",
            text="Passwords must be at least 12 characters long.",
            metadata={"source": "security_policy.txt", "page": 1},
        ),
    ]

    print(f"Step 1: Created {len(documents)} sample documents.")
    print()

    # ------------------------------------------------------------------
    # Step 2: Generate embeddings
    # ------------------------------------------------------------------
    embedder = TextEmbedder()
    texts = [d.text for d in documents]
    vectors = embedder.embed_texts(texts)

    print(f"Step 2: Generated embeddings.")
    print(f"  Shape of vectors array: {vectors.shape}")
    print(f"  (each document became a {vectors.shape[1]}-dimensional vector)")
    print()

    # ------------------------------------------------------------------
    # Step 3: Store vectors in a FAISS index
    # ------------------------------------------------------------------
    store = FAISSVectorStore(dimension=embedder.dimension)
    store.add(documents, vectors)

    print(f"Step 3: Stored {len(store)} vectors in the FAISS index.")
    print()

    # ------------------------------------------------------------------
    # Step 4: Embed a query
    # ------------------------------------------------------------------
    query = "How many vacation days do I get?"
    query_vector = embedder.embed_text(query)
    print(f"Step 4: Embedded the query: {query!r}")
    print()

    # ------------------------------------------------------------------
    # Step 5: Search the index
    # ------------------------------------------------------------------
    top_k = 3
    results = store.search(query_vector, top_k=top_k)

    print(f"Step 5: Searched for the {top_k} closest vectors.")
    print()

    # ------------------------------------------------------------------
    # Step 6: Map results back to documents
    # ------------------------------------------------------------------
    print("Step 6: Results (mapped back to documents):")
    print(f"  Query: {query!r}")
    print()
    for i, r in enumerate(results, start=1):
        print(f"  Rank {i}:")
        print(f"    Score:    {r.score:.4f}   (higher = more similar)")
        print(f"    Document: {r.text}")
        print(f"    Source:   {r.metadata.get('source')}, page {r.metadata.get('page')}")
        print()

    # ------------------------------------------------------------------
    # Bonus: save and reload the index
    # ------------------------------------------------------------------
    store.save("data/sample/faiss_demo_index")
    reloaded = FAISSVectorStore.load("data/sample/faiss_demo_index")
    print(f"Bonus: Saved and reloaded the index. Reloaded {len(reloaded)} documents.")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------
# Exercise ideas
# ---------------------------------------------------------------------
# 1. Add more documents about different topics and see how rankings change.
# 2. Change top_k to 1 and 5. What changes?
# 3. Ask a question that has NO matching document. What does FAISS return?
#    (It still returns the closest vectors - is that a problem?)
# 4. Try a query about "passwords" - does it find the security document?