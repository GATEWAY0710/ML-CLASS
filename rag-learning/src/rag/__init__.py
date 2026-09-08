"""
rag - a small, beginner-friendly RAG package.

This package contains the building blocks of a RAG system, written
WITHOUT any framework (no LangChain). Each module teaches one piece:

    config.py        - reads settings from the .env file
    embeddings.py    - turns text into vectors (numbers)
    chunking.py      - splits long documents into small pieces
    vector_store.py  - stores vectors and searches them
    retriever.py     - finds the most relevant pieces for a question
    generator.py     - asks the local LLM (Ollama) to answer
    rag_pipeline.py  - connects everything into one RAG system
    evaluation.py    - measures how good the RAG system is

You can import any piece on its own, for example:

    from rag.embeddings import TextEmbedder
    embedder = TextEmbedder()
    vector = embedder.embed_text("Hello world")
"""

from rag.config import Settings, get_settings

__all__ = ["Settings", "get_settings"]