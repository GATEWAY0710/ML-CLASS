"""
config.py - reads settings from the .env file.

Why do we need this?
    Different machines have different settings:
    - your Ollama model name might be "llama3.2" while a friend uses "mistral"
    - your PostgreSQL password is private
    - you might run Qdrant in memory or as a server

    Instead of hardcoding these values in every script, we read them from
    one place: the .env file. This file is copied from .env.example and
    filled in by each user.

How it works:
    1. We find the repository root folder (the folder that contains .env).
    2. python-dotenv loads the .env file into environment variables.
    3. get_settings() returns a Settings object with all values.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------
# Find the repository root and load the .env file.
#
# This file lives at:  rag-learning/src/rag/config.py
# parents[0] = rag/        (the folder containing config.py)
# parents[1] = src/        (the folder containing rag/)
# parents[2] = rag-learning (the repository root, where .env lives)
# ---------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")


def _get_bool(name: str, default: bool) -> bool:
    """Read a boolean setting from the environment."""
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    """All settings for the RAG project, loaded from .env."""

    # --- Ollama (local LLM) ---
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    ollama_chat_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:3b")
    )

    # --- Embeddings ---
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    embedding_dim: int = field(
        default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "384"))
    )

    # --- Qdrant ---
    qdrant_url: str = field(
        default_factory=lambda: os.getenv("QDRANT_URL", "http://localhost:6333")
    )
    qdrant_in_memory: bool = field(
        default_factory=lambda: _get_bool("QDRANT_IN_MEMORY", True)
    )

    # --- PostgreSQL + pgvector ---
    pg_host: str = field(default_factory=lambda: os.getenv("PG_HOST", "localhost"))
    pg_port: int = field(default_factory=lambda: int(os.getenv("PG_PORT", "5432")))
    pg_db: str = field(default_factory=lambda: os.getenv("PG_DB", "rag_learning"))
    pg_user: str = field(default_factory=lambda: os.getenv("PG_USER", "postgres"))
    pg_password: str = field(
        default_factory=lambda: os.getenv("PG_PASSWORD", "postgres")
    )

    @property
    def pg_dsn(self) -> str:
        """A single connection string for PostgreSQL."""
        return (
            f"postgresql+psycopg2://{self.pg_user}:{self.pg_password}"
            f"@{self.pg_host}:{self.pg_port}/{self.pg_db}"
        )


_settings: Settings | None = None


def get_settings() -> Settings:
    """Return the shared Settings object (created once, reused after)."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


if __name__ == "__main__":
    # Run this file directly to see your current settings:
    #   python src/rag/config.py
    s = get_settings()
    print("Current settings:")
    print(f"  Ollama URL:      {s.ollama_base_url}")
    print(f"  Ollama model:    {s.ollama_chat_model}")
    print(f"  Embedding model: {s.embedding_model}")
    print(f"  Embedding dim:   {s.embedding_dim}")
    print(f"  Qdrant in-mem:   {s.qdrant_in_memory}")
    print(f"  PG DSN:          {s.pg_dsn}")