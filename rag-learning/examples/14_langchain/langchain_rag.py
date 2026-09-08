"""
14_langchain - RAG with LangChain (built on langchain-core).

LangChain is a framework that standardizes RAG building blocks. Instead of
writing every step by hand (examples 08-13), you use its abstractions:

    LLM          - generates text          (we subclass it for Ollama)
    Embeddings   - turns text into vectors (we subclass it for our embedder)
    BaseRetriever- finds relevant docs     (we subclass it for FAISS)
    Prompt       - builds the prompt
    Runnable     - chains steps together

We deliberately build on langchain-core ONLY (no langchain-community,
langchain-ollama, etc.) so you can see exactly what each abstraction does.
The custom subclasses are ~10 lines each.

The chain (a Runnable):

    question
      |
      v
    [retriever]  ->  context docs
      |
      v
    [prompt]     ->  formatted prompt
      |
      v
    [llm]        ->  answer
      |
      v
    [parser]     ->  clean text

Requirements: Ollama must be running (see example 08).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, List, Optional

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.llms import LLM
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnablePassthrough

from rag.chunking import chunk_recursive
from rag.embeddings import TextEmbedder
from rag.generator import OllamaGenerator
from rag.vector_store import FAISSVectorStore, StoredDocument


# ---------------------------------------------------------------------
# 1. Custom Embeddings subclass (wraps our TextEmbedder)
# ---------------------------------------------------------------------
class LocalEmbeddings(Embeddings):
    """Adapts our TextEmbedder to the LangChain Embeddings interface."""

    def __init__(self):
        self._embedder = TextEmbedder()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._embedder.embed_texts(texts).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self._embedder.embed_text(text).tolist()


# ---------------------------------------------------------------------
# 2. Custom LLM subclass (wraps our OllamaGenerator)
# ---------------------------------------------------------------------
class OllamaLLM(LLM):
    """Adapts our OllamaGenerator to the LangChain LLM interface."""

    model: str = "qwen2.5:3b"

    @property
    def _llm_type(self) -> str:
        return "ollama-local"

    def _call(self, prompt: str, stop: Optional[List[str]] = None,
              run_manager=None, **kwargs) -> str:
        generator = OllamaGenerator(model=self.model)
        return generator.raw_generate(prompt)

    def _stream(self, prompt: str, stop: Optional[List[str]] = None,
                run_manager=None, **kwargs) -> Iterator[str]:
        yield self._call(prompt, stop=stop, **kwargs)


# ---------------------------------------------------------------------
# 3. Custom Retriever subclass (wraps our FAISS store)
# ---------------------------------------------------------------------
class FAISSRetriever(BaseRetriever):
    """Adapts our FAISSVectorStore to the LangChain BaseRetriever interface."""

    embedder: TextEmbedder
    store: FAISSVectorStore
    top_k: int = 4

    def _get_relevant_documents(self, query: str) -> List[Document]:
        results = self.store.search(self.embedder.embed_text(query), top_k=self.top_k)
        return [
            Document(
                page_content=r.text,
                metadata={**r.metadata, "score": r.score},
            )
            for r in results
        ]


# ---------------------------------------------------------------------
# 4. Build the index
# ---------------------------------------------------------------------
def build_index() -> tuple[TextEmbedder, FAISSVectorStore]:
    docs_dir = Path(__file__).resolve().parents[2] / "data" / "documents"
    chunks: list[StoredDocument] = []
    for path in sorted(docs_dir.glob("*")):
        if path.suffix.lower() not in (".md", ".txt"):
            continue
        text = path.read_text(encoding="utf-8")
        for i, chunk in enumerate(chunk_recursive(text, chunk_size=300, overlap=50)):
            chunks.append(
                StoredDocument(
                    id=f"{path.name}#{i}",
                    text=chunk,
                    metadata={"source": path.name, "chunk_index": i},
                )
            )
    embedder = TextEmbedder()
    store = FAISSVectorStore(dimension=embedder.dimension)
    store.add(chunks, embedder.embed_texts([c.text for c in chunks]))
    return embedder, store


# ---------------------------------------------------------------------
# 5. Demo
# ---------------------------------------------------------------------
def main():
    generator = OllamaGenerator()
    if not generator.is_available():
        print("Ollama is not running. Please start it and run again.")
        return

    print("Building index...")
    embedder, store = build_index()
    print()

    # --- The LangChain pieces ---
    embeddings = LocalEmbeddings()
    llm = OllamaLLM()
    retriever = FAISSRetriever(embedder=embedder, store=store, top_k=4)

    # The prompt template. {context} and {question} are filled by the chain.
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Answer using ONLY the "
                   "provided context. If the context does not contain the "
                   "answer, say \"I don't know\". Be concise.\n\n"
                   "Context:\n{context}"),
        ("human", "{question}"),
    ])

    # --- The chain: retriever -> prompt -> llm -> parser ---
    # RunnablePassthrough passes the question through unchanged.
    # The lambda formats the retrieved docs into a single context string.
    chain = (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    questions = [
        "How many vacation days do employees get?",
        "What is the password policy?",
        "Can employees work from home?",
    ]

    for question in questions:
        print("=" * 60)
        print(f"QUESTION: {question}")
        print("=" * 60)
        answer = chain.invoke(question)
        print(f"ANSWER:   {answer}")
        print()

    # --- Show the retrieved docs for one question ---
    print("=" * 60)
    print("RETRIEVED DOCS for 'What is the password policy?'")
    print("=" * 60)
    docs = retriever.invoke("What is the password policy?")
    for i, doc in enumerate(docs, 1):
        print(f"  [{i}] score={doc.metadata['score']:.3f}  "
              f"source={doc.metadata['source']}")
        print(f"      {doc.page_content[:80]}...")


def _format_docs(docs: List[Document]) -> str:
    """Join retrieved documents into one context string."""
    return "\n\n".join(f"[Document {i + 1}]\n{d.page_content}"
                       for i, d in enumerate(docs))


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------
# Exercise ideas
# ---------------------------------------------------------------------
# 1. Add a second retriever (BM25 from example 09) and combine them with
#    LangChain's EnsembleRetriever pattern (or just merge manually).
# 2. Add a reranking step as a RunnableLambda between retriever and prompt.
# 3. Change the prompt template to include chat history.
# 4. Use chain.stream() instead of chain.invoke() to see streaming output.