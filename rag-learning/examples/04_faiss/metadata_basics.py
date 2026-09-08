"""
04b_metadata - why metadata matters.

Metadata is extra information attached to each stored vector:

    {
        "text": "Employees receive annual leave...",
        "source": "employee_handbook.pdf",
        "page": 12,
        "department": "HR"
    }

Why does metadata matter?
    1. SOURCE TRACKING - you can tell the user WHERE an answer came from.
    2. FILTERING - search only within certain documents, pages, or users.
    3. ACCESS CONTROL - only let users search documents they own.
    4. DEBUGGING - understand why a document was retrieved.

This example shows:
    - storing metadata with vectors
    - filtering results by metadata
    - using metadata to show sources
"""

from rag.embeddings import TextEmbedder
from rag.vector_store import FAISSVectorStore, StoredDocument


def main():
    embedder = TextEmbedder()
    store = FAISSVectorStore(dimension=embedder.dimension)

    # ------------------------------------------------------------------
    # Documents with rich metadata
    # ------------------------------------------------------------------
    documents = [
        StoredDocument(
            id="hr_001",
            text="Employees receive 25 days of annual leave per year.",
            metadata={"source": "employee_handbook.pdf", "page": 12, "department": "HR"},
        ),
        StoredDocument(
            id="hr_002",
            text="Leave must be approved by your manager two weeks in advance.",
            metadata={"source": "employee_handbook.pdf", "page": 12, "department": "HR"},
        ),
        StoredDocument(
            id="it_001",
            text="Passwords must be at least 12 characters long.",
            metadata={"source": "it_security_policy.txt", "page": 1, "department": "IT"},
        ),
        StoredDocument(
            id="it_002",
            text="Report suspicious emails to the security team immediately.",
            metadata={"source": "it_security_policy.txt", "page": 2, "department": "IT"},
        ),
    ]

    vectors = embedder.embed_texts([d.text for d in documents])
    store.add(documents, vectors)
    print(f"Stored {len(store)} documents with metadata.")
    print()

    # ------------------------------------------------------------------
    # 1. Search WITHOUT filtering (all departments)
    # ------------------------------------------------------------------
    query = "What should I do with a suspicious email?"
    query_vector = embedder.embed_text(query)

    print(f"Query: {query!r}")
    print()
    print("Search WITHOUT metadata filter:")
    results = store.search(query_vector, top_k=3)
    for r in results:
        dept = r.metadata.get("department")
        print(f"  score={r.score:.3f}  [{dept}]  {r.text[:60]}...")
    print()

    # ------------------------------------------------------------------
    # 2. Search WITH a metadata filter (only HR documents)
    # ------------------------------------------------------------------
    # FAISS itself does not filter. We filter AFTER search by checking
    # metadata. (Real vector databases like Qdrant filter DURING search -
    # see 05_qdrant.)
    print("Search WITH filter (department == 'HR'):")
    results = store.search(query_vector, top_k=5)
    hr_results = [r for r in results if r.metadata.get("department") == "HR"]
    for r in hr_results[:3]:
        print(f"  score={r.score:.3f}  [{r.metadata.get('department')}]  {r.text[:60]}...")
    print()

    # ------------------------------------------------------------------
    # 3. Using metadata to show sources
    # ------------------------------------------------------------------
    print("Showing sources (important for RAG answers):")
    for r in results[:2]:
        print(f"  - {r.metadata.get('source')}, page {r.metadata.get('page')}")
    print()

    # ------------------------------------------------------------------
    # 4. Metadata as a document ID
    # ------------------------------------------------------------------
    # We can also use metadata to find a specific document later.
    print("Metadata lets us track and manage documents:")
    for doc in documents:
        print(f"  id={doc.id}  source={doc.metadata['source']}  page={doc.metadata['page']}")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------
# Exercise ideas
# ---------------------------------------------------------------------
# 1. Add a "user" field to metadata. How would you make sure a user only
#    sees their own documents? (This is the seed of multi-tenant RAG.)
# 2. Add a "date" field. How would you search only documents from this year?
# 3. Why is filtering DURING search (Qdrant) better than filtering AFTER
#    search (FAISS)? (Hint: think about what happens when you search 1
#    million vectors and only 3 match the filter.)