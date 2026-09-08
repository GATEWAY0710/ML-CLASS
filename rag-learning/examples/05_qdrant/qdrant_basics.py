"""
05_qdrant - a real vector database.

FAISS is a library: it lives inside your Python process. Qdrant is a
VECTOR DATABASE: it is a separate program (a server) that stores vectors
and answers search requests over the network.

Why does Qdrant exist?
    - It stores metadata and filters DURING search (FAISS filters after).
    - It supports CRUD (create, read, update, delete) on individual points.
    - It can serve many users/apps at once.
    - It persists data to disk (survives restarts).

How we run it here:
    Qdrant can run in two ways:
      1. As a server (Docker or local binary) - the "real" way.
      2. In-memory inside Python - perfect for learning (no install).

    This example uses the in-memory mode so it runs out of the box.
    To use a real server, set QDRANT_IN_MEMORY=false in .env and run:
        docker run -p 6333:6333 qdrant/qdrant

Core concepts (from Lesson 04):
    Collection  = a named group of vectors (like a SQL table)
    Point       = one stored item
    Vector      = the numbers representing a text
    Payload     = metadata attached to a point
"""

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from rag.config import get_settings
from rag.embeddings import TextEmbedder


def main():
    settings = get_settings()
    embedder = TextEmbedder()

    # ------------------------------------------------------------------
    # 1. Connect to Qdrant (in-memory for learning)
    # ------------------------------------------------------------------
    if settings.qdrant_in_memory:
        client = QdrantClient(":memory:")
        print("Connected to Qdrant IN-MEMORY (no server needed).")
    else:
        client = QdrantClient(url=settings.qdrant_url)
        print(f"Connected to Qdrant server at {settings.qdrant_url}")
    print()

    # ------------------------------------------------------------------
    # 2. Create a collection
    # ------------------------------------------------------------------
    collection_name = "company_docs"

    # A collection needs to know the vector size and the distance metric.
    # COSINE is the standard choice for text embeddings.
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=embedder.dimension,   # 384
            distance=Distance.COSINE,
        ),
    )
    print(f"Created collection: {collection_name}")
    print(f"  vector size: {embedder.dimension}")
    print(f"  distance:    cosine")
    print()

    # ------------------------------------------------------------------
    # 3. Add points (vector + payload)
    # ------------------------------------------------------------------
    # NOTE: Qdrant point IDs must be integers or UUIDs (not strings).
    # We use integers here and keep the human-readable id in the payload.
    documents = [
        {
            "id": 1,
            "text": "Employees receive 25 days of annual leave per year.",
            "payload": {"doc_id": "hr_001", "source": "employee_handbook.pdf", "page": 12, "department": "HR"},
        },
        {
            "id": 2,
            "text": "Leave must be approved by your manager two weeks in advance.",
            "payload": {"doc_id": "hr_002", "source": "employee_handbook.pdf", "page": 12, "department": "HR"},
        },
        {
            "id": 3,
            "text": "Passwords must be at least 12 characters long.",
            "payload": {"doc_id": "it_001", "source": "it_security_policy.txt", "page": 1, "department": "IT"},
        },
        {
            "id": 4,
            "text": "Report suspicious emails to the security team immediately.",
            "payload": {"doc_id": "it_002", "source": "it_security_policy.txt", "page": 2, "department": "IT"},
        },
    ]

    # Embed all texts first.
    vectors = embedder.embed_texts([d["text"] for d in documents])

    # Build PointStruct objects: id + vector + payload.
    points = [
        PointStruct(
            id=d["id"],
            vector=vectors[i].tolist(),
            payload={**d["payload"], "text": d["text"]},
        )
        for i, d in enumerate(documents)
    ]

    client.upsert(collection_name=collection_name, points=points)
    print(f"Added {len(points)} points to the collection.")
    print()

    # ------------------------------------------------------------------
    # 4. Similarity search (no filter)
    # ------------------------------------------------------------------
    query = "What should I do with a suspicious email?"
    query_vector = embedder.embed_text(query)

    print(f"Query: {query!r}")
    print()
    print("Search WITHOUT filter:")
    results = client.query_points(
        collection_name=collection_name,
        query=query_vector.tolist(),
        limit=3,
    ).points
    for r in results:
        dept = r.payload.get("department")
        print(f"  score={r.score:.3f}  [{dept}]  {r.payload['text'][:55]}...")
    print()

    # ------------------------------------------------------------------
    # 5. Search WITH a metadata filter (DURING search)
    # ------------------------------------------------------------------
    # This is the big difference from FAISS: Qdrant filters while searching,
    # so it never even looks at points that don't match the filter.
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    print("Search WITH filter (department == 'HR'):")
    results = client.query_points(
        collection_name=collection_name,
        query=query_vector.tolist(),
        limit=3,
        query_filter=Filter(
            must=[
                FieldCondition(
                    key="department",
                    match=MatchValue(value="HR"),
                )
            ]
        ),
    ).points
    for r in results:
        print(f"  score={r.score:.3f}  [{r.payload.get('department')}]  {r.payload['text'][:55]}...")
    print()

    # ------------------------------------------------------------------
    # 6. CRUD operations
    # ------------------------------------------------------------------
    print("CRUD operations:")

    # READ: get a point by id
    point = client.retrieve(collection_name=collection_name, ids=[1])
    print(f"  READ  id=1 -> {point[0].payload['text'][:50]}...")

    # UPDATE: change the payload of a point
    client.set_payload(
        collection_name=collection_name,
        payload={"reviewed": True},
        points=[1],
    )
    point = client.retrieve(collection_name=collection_name, ids=[1])
    print(f"  UPDATE id=1 -> payload now has 'reviewed': {point[0].payload.get('reviewed')}")

    # DELETE: remove a point
    client.delete(collection_name=collection_name, points_selector=[4])
    count = client.count(collection_name=collection_name).count
    print(f"  DELETE id=4 -> collection now has {count} points")

    # ------------------------------------------------------------------
    # 7. Clean up
    # ------------------------------------------------------------------
    client.delete_collection(collection_name=collection_name)
    print(f"\nDeleted collection: {collection_name}")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------
# Exercise ideas
# ---------------------------------------------------------------------
# 1. Add a "user" field to the payload. Search with a filter that only
#    returns documents owned by a specific user.
# 2. Use client.scroll() to list all points in the collection.
# 3. Change the distance metric to DOT and re-run. Do the rankings change?
# 4. Try running Qdrant as a real server (docker run -p 6333:6333 qdrant/qdrant)
#    and set QDRANT_IN_MEMORY=false. The same code should work.