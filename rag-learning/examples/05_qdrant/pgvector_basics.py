"""
05b_pgvector - vectors inside PostgreSQL.

pgvector is an EXTENSION for PostgreSQL that adds a vector data type and
similarity search. It lets you keep your normal data (users, orders,
documents) AND your vectors in the same database.

Why combine PostgreSQL with vectors?
    - One database for everything (no separate vector DB to manage).
    - Vectors live next to the structured data they belong to.
    - You can filter with normal SQL (WHERE, JOIN) and search by
      similarity at the same time.
    - Transactions, backups, and access control all work as usual.

When to choose pgvector vs FAISS vs Qdrant:
    - FAISS:  learning, in-process, no server.
    - Qdrant: dedicated vector DB, heavy metadata filtering, CRUD.
    - pgvector: you already use PostgreSQL and want one database.

Prerequisites:
    1. PostgreSQL running on your machine.
    2. The pgvector extension installed.
    3. Run the setup script once:
         psql -U postgres -h localhost -f examples/05_qdrant/setup_db.sql
    4. Put your credentials in .env (PG_HOST, PG_PORT, PG_DB, PG_USER,
       PG_PASSWORD).

This example uses SQLAlchemy to talk to PostgreSQL.
"""

import os

import numpy as np
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from rag.config import get_settings
from rag.embeddings import TextEmbedder


def main():
    settings = get_settings()
    embedder = TextEmbedder()

    # ------------------------------------------------------------------
    # 1. Connect to PostgreSQL
    # ------------------------------------------------------------------
    print(f"Connecting to PostgreSQL at {settings.pg_host}:{settings.pg_port}/{settings.pg_db}")
    engine = create_engine(settings.pg_dsn)

    # Pre-flight check: can we connect? Is the vector extension available?
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print("  Connection OK.")
    except Exception as e:
        print(f"\n  Could not connect to PostgreSQL: {e}")
        print("  Please check your .env settings and run setup_db.sql.")
        print("  See examples/05_qdrant/setup_db.sql for instructions.")
        return

    try:
        with engine.connect() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        print("  pgvector extension ready.")
    except Exception as e:
        print(f"\n  Could not enable pgvector: {e}")
        print("  The 'vector' extension must be installed on your PostgreSQL.")
        return

    # ------------------------------------------------------------------
    # 2. Create a table with a vector column
    # ------------------------------------------------------------------
    # We create the table with raw SQL so you can see exactly what a
    # vector column looks like. The column type is "vector(384)".
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS documents"))
        conn.execute(
            text(
                """
                CREATE TABLE documents (
                    id         SERIAL PRIMARY KEY,
                    doc_id     TEXT NOT NULL,
                    content    TEXT NOT NULL,
                    source     TEXT,
                    page       INT,
                    embedding  vector(384)
                )
                """
            )
        )
    print("  Created table 'documents' with a vector(384) column.")
    print()

    # ------------------------------------------------------------------
    # 3. Insert documents with embeddings
    # ------------------------------------------------------------------
    documents = [
        ("hr_001", "Employees receive 25 days of annual leave per year.",
         "employee_handbook.pdf", 12),
        ("hr_002", "Leave must be approved by your manager two weeks in advance.",
         "employee_handbook.pdf", 12),
        ("it_001", "Passwords must be at least 12 characters long.",
         "it_security_policy.txt", 1),
        ("it_002", "Report suspicious emails to the security team immediately.",
         "it_security_policy.txt", 2),
    ]

    texts = [d[1] for d in documents]
    vectors = embedder.embed_texts(texts)

    with engine.begin() as conn:
        for (doc_id, content, source, page), vector in zip(documents, vectors):
            conn.execute(
                text(
                    "INSERT INTO documents (doc_id, content, source, page, embedding) "
                    "VALUES (:doc_id, :content, :source, :page, :embedding)"
                ),
                {
                    "doc_id": doc_id,
                    "content": content,
                    "source": source,
                    "page": page,
                    # pgvector accepts vectors as strings like "[0.1,0.2,...]"
                    "embedding": "[" + ",".join(f"{x:.6f}" for x in vector) + "]",
                },
            )
    print(f"  Inserted {len(documents)} documents with embeddings.")
    print()

    # ------------------------------------------------------------------
    # 4. Similarity search with SQL
    # ------------------------------------------------------------------
    query = "What should I do with a suspicious email?"
    query_vector = embedder.embed_text(query)
    query_str = "[" + ",".join(f"{x:.6f}" for x in query_vector) + "]"

    # The magic is the "<=>" operator: cosine distance.
    #   embedding <=> :query   = cosine DISTANCE (0 = identical)
    #   ORDER BY ... ASC       = closest first
    #   (1 - distance)         = similarity score
    sql = """
        SELECT doc_id, content, source, page,
               1 - (embedding <=> :query) AS similarity
        FROM documents
        ORDER BY embedding <=> :query
        LIMIT 3
    """

    print(f"Query: {query!r}")
    print()
    with engine.connect() as conn:
        rows = conn.execute(text(sql), {"query": query_str}).fetchall()

    print("Results (ORDER BY cosine distance):")
    for row in rows:
        print(f"  sim={row.similarity:.3f}  [{row.source}]  {row.content[:55]}...")
    print()

    # ------------------------------------------------------------------
    # 5. Combine vector search with a normal SQL filter
    # ------------------------------------------------------------------
    print("Vector search + SQL filter (source = 'employee_handbook.pdf'):")
    sql_filtered = """
        SELECT doc_id, content, source,
               1 - (embedding <=> :query) AS similarity
        FROM documents
        WHERE source = 'employee_handbook.pdf'
        ORDER BY embedding <=> :query
        LIMIT 3
    """
    with engine.connect() as conn:
        rows = conn.execute(text(sql_filtered), {"query": query_str}).fetchall()
    for row in rows:
        print(f"  sim={row.similarity:.3f}  [{row.source}]  {row.content[:55]}...")
    print()

    # ------------------------------------------------------------------
    # 6. Clean up (optional)
    # ------------------------------------------------------------------
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE documents"))
    print("  Cleaned up: dropped the documents table.")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------
# Exercise ideas
# ---------------------------------------------------------------------
# 1. Add a "department" column and filter by it in the WHERE clause.
# 2. Use the L2 distance operator (<->) instead of cosine (<=>). Compare.
# 3. Create an HNSW index on the embedding column:
#      CREATE INDEX ON documents USING hnsw (embedding vector_cosine_ops);
#    Does the query get faster with many rows?
# 4. Add a JOIN: store users in one table, documents in another, and only
#    return documents owned by the current user.