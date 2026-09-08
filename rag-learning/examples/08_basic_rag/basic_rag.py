"""
08_basic_rag - RAG from scratch (NO LangChain).

This is the heart of the course. We build a complete RAG system using
only the pieces we learned in Lessons 01-10:

    User Question
         |
         v
    Query Embedding
         |
         v
    Vector Search
         |
         v
    Relevant Chunks
         |
         v
    Prompt Construction
         |
         v
    Ollama LLM
         |
         v
       Answer

Every step is explicit. There is no framework hiding anything.

Requirements:
    - Ollama must be running (start the Ollama app on your machine).
    - The chat model from .env (default: qwen2.5:3b) must be pulled.
"""

from pathlib import Path

from rag.chunking import chunk_recursive
from rag.embeddings import TextEmbedder
from rag.generator import OllamaGenerator
from rag.vector_store import FAISSVectorStore, StoredDocument


def main():
    # ------------------------------------------------------------------
    # Step 0: Check that Ollama is running
    # ------------------------------------------------------------------
    generator = OllamaGenerator()
    if not generator.is_available():
        print("=" * 60)
        print("Ollama is not running.")
        print("Please start the Ollama app on your machine, then run again.")
        print("  (Windows: start 'Ollama' from the Start menu)")
        print("  (Linux:   run 'ollama serve')")
        print("=" * 60)
        return

    # ------------------------------------------------------------------
    # Step 1: Load documents
    # ------------------------------------------------------------------
    print("Step 1: Loading documents...")
    docs_dir = Path(__file__).resolve().parents[2] / "data" / "documents"
    raw_docs = []
    for path in sorted(docs_dir.glob("*")):
        if path.suffix.lower() in (".md", ".txt"):
            raw_docs.append((path.name, path.read_text(encoding="utf-8")))
    print(f"  Loaded {len(raw_docs)} documents.")
    print()

    # ------------------------------------------------------------------
    # Step 2: Chunk the documents
    # ------------------------------------------------------------------
    print("Step 2: Chunking documents...")
    chunks = []
    for source, text in raw_docs:
        for i, chunk in enumerate(chunk_recursive(text, chunk_size=300, overlap=50)):
            chunks.append(
                StoredDocument(
                    id=f"{source}#{i}",
                    text=chunk,
                    metadata={"source": source, "chunk_index": i},
                )
            )
    print(f"  Created {len(chunks)} chunks.")
    print()

    # ------------------------------------------------------------------
    # Step 3: Embed the chunks
    # ------------------------------------------------------------------
    print("Step 3: Embedding chunks...")
    embedder = TextEmbedder()
    vectors = embedder.embed_texts([c.text for c in chunks])
    print(f"  Embedded {vectors.shape[0]} chunks, each {vectors.shape[1]} dims.")
    print()

    # ------------------------------------------------------------------
    # Step 4: Store vectors in FAISS
    # ------------------------------------------------------------------
    print("Step 4: Storing vectors in FAISS...")
    store = FAISSVectorStore(dimension=embedder.dimension)
    store.add(chunks, vectors)
    print(f"  Stored {len(store)} vectors.")
    print()

    # ------------------------------------------------------------------
    # Step 5: Ask a question
    # ------------------------------------------------------------------
    question = "How many vacation days do employees get?"

    # 5a. Embed the question
    print(f"Step 5: Answering the question: {question!r}")
    query_vector = embedder.embed_text(question)

    # 5b. Search for the most relevant chunks
    results = store.search(query_vector, top_k=3)
    print(f"  Retrieved {len(results)} relevant chunks:")
    for r in results:
        print(f"    score={r.score:.3f}  [{r.metadata['source']}]  {r.text[:60]}...")
    print()

    # 5c. Build the prompt (context + question)
    context = [r.text for r in results]
    prompt = generator.build_prompt(question, context)
    print("  Prompt sent to Ollama:")
    print("  " + "-" * 50)
    for line in prompt.splitlines():
        print(f"  {line}")
    print("  " + "-" * 50)
    print()

    # 5d. Generate the answer
    print("  Generating answer with Ollama...")
    answer = generator.generate(question, context)
    print()
    print(f"  ANSWER: {answer}")
    print()

    # ------------------------------------------------------------------
    # Step 6: Show the sources
    # ------------------------------------------------------------------
    print("Sources used:")
    for r in results:
        print(f"  - {r.metadata['source']} (chunk {r.metadata['chunk_index']}, "
              f"score {r.score:.3f})")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------
# Exercise ideas
# ---------------------------------------------------------------------
# 1. Ask different questions: "What is the password policy?", "Can I work
#    from home?", "How do I report a security incident?"
# 2. Change top_k from 3 to 1 and to 5. How does the answer change?
# 3. Ask a question NOT in the documents (e.g. "What is the salary?").
#    Does the model say "I don't know"?
# 4. Remove the "Answer using only the context" instruction from the prompt.
#    What happens? (This shows why grounding matters.)