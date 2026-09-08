"""
11_query_transformation - improving retrieval by rewriting the question.

Sometimes the user's question is not the best search query. Three classic
techniques fix this:

    1. MULTI-QUERY:  ask the LLM to generate several paraphrases of the
                      question, search with all of them, merge the results.
                      -> catches different phrasings of the same question.

    2. HyDE:          ask the LLM to write a HYPOTHETICAL answer to the
                      question, then search with THAT instead of the
                      question.
                      -> the hypothetical answer is closer to the documents
                         than the question is.

    3. STEP-BACK:     ask the LLM to rephrase the question at a higher
                      level (more general), then search with both.
                      -> "What is the password policy?" becomes
                         "What are the security policies?"

All three use the LLM to transform the query BEFORE retrieval. They cost
one extra LLM call but often improve retrieval quality.

Requirements: Ollama must be running (see example 08).
"""

from __future__ import annotations

from pathlib import Path

from rag.chunking import chunk_recursive
from rag.embeddings import TextEmbedder
from rag.generator import OllamaGenerator
from rag.vector_store import FAISSVectorStore, StoredDocument


# ---------------------------------------------------------------------
# Build the index (same as example 08)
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
# Query transformation techniques
# ---------------------------------------------------------------------
def multi_query(generator: OllamaGenerator, question: str, n: int = 3) -> list[str]:
    """Ask the LLM for n paraphrases of the question."""
    prompt = f"""Rewrite the following question in {n} different ways.
Each version must mean the same thing but use different words.
Return one version per line, numbered.

Question: {question}

Versions:"""
    response = generator.raw_generate(prompt)
    queries = []
    for line in response.splitlines():
        line = line.strip()
        # Strip numbering like "1." or "1)"
        if line and line[0].isdigit():
            line = line.split(".", 1)[-1].split(")", 1)[-1].strip()
        if line:
            queries.append(line)
    return queries[:n]


def hyde(generator: OllamaGenerator, question: str) -> str:
    """Ask the LLM to write a hypothetical answer, use it as the query."""
    prompt = f"""Write a short hypothetical answer to the following question.
Write it as if it came from a company handbook. Be factual and specific.

Question: {question}

Hypothetical answer:"""
    return generator.raw_generate(prompt)


def step_back(generator: OllamaGenerator, question: str) -> str:
    """Ask the LLM for a more general version of the question."""
    prompt = f"""Rephrase the following question at a higher, more general level.
The goal is to find documents about the same topic even if they use
different words.

Question: {question}

General question:"""
    return generator.raw_generate(prompt)


# ---------------------------------------------------------------------
# Search helpers
# ---------------------------------------------------------------------
def search(embedder: TextEmbedder, store: FAISSVectorStore,
           query: str, top_k: int = 3) -> list[tuple[str, float]]:
    results = store.search(embedder.embed_text(query), top_k=top_k)
    return [(r.text, r.score) for r in results]


def merge_results(*result_lists: list[tuple[str, float]],
                  top_k: int = 3) -> list[tuple[str, float]]:
    """Merge several ranked lists, keeping the best score per chunk."""
    best: dict[str, float] = {}
    for results in result_lists:
        for text, score in results:
            if text not in best or score > best[text]:
                best[text] = score
    return sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:top_k]


# ---------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------
def main():
    generator = OllamaGenerator()
    if not generator.is_available():
        print("Ollama is not running. Please start it and run again.")
        return

    print("Building index...")
    embedder, store = build_index()
    print()

    question = "What is the policy about taking time off work?"
    print(f"QUESTION: {question}\n")

    # --- Baseline: search with the raw question ---
    print("=" * 60)
    print("BASELINE: search with the raw question")
    print("=" * 60)
    for text, score in search(embedder, store, question):
        print(f"  {score:+.3f}  {text[:70]}...")
    print()

    # --- Multi-query ---
    print("=" * 60)
    print("MULTI-QUERY: 3 paraphrases, merged results")
    print("=" * 60)
    queries = multi_query(generator, question)
    for i, q in enumerate(queries, 1):
        print(f"  variant {i}: {q}")
    merged = merge_results(
        *[search(embedder, store, q) for q in queries]
    )
    for text, score in merged:
        print(f"  {score:+.3f}  {text[:70]}...")
    print()

    # --- HyDE ---
    print("=" * 60)
    print("HyDE: search with a hypothetical answer")
    print("=" * 60)
    hypo = hyde(generator, question)
    print(f"  hypothetical answer: {hypo[:100]}...")
    for text, score in search(embedder, store, hypo):
        print(f"  {score:+.3f}  {text[:70]}...")
    print()

    # --- Step-back ---
    print("=" * 60)
    print("STEP-BACK: search with a more general question")
    print("=" * 60)
    general = step_back(generator, question)
    print(f"  general question: {general}")
    for text, score in search(embedder, store, general):
        print(f"  {score:+.3f}  {text[:70]}...")
    print()


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------
# Exercise ideas
# ---------------------------------------------------------------------
# 1. Try a question with an exact term ("IT portal"). Does multi-query help?
# 2. Compare the retrieved chunks for the raw question vs HyDE.
#    Which finds more relevant chunks?
# 3. Add a 4th technique: query decomposition - split a complex question
#    into sub-questions and search for each.
# 4. Combine query transformation with hybrid retrieval (example 09).