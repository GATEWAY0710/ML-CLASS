"""
15_langgraph - RAG as a stateful graph with LangGraph.

LangGraph turns the RAG pipeline into a GRAPH of nodes. Each node is a
function that reads and updates a shared state. Edges decide the flow.

Why a graph?
    - You can add loops (e.g. retry retrieval, ask for clarification).
    - You can add conditional branches (e.g. no context -> different answer).
    - You can inspect and control every step.

Our graph:

    START
      |
      v
    [retrieve]  ->  state["context"]
      |
      v
    [decide]  (conditional edge)
      |  context found?  ->  [generate]  ->  END
      |  no context?     ->  [no_context_answer]  ->  END

State is a dict with keys: question, context, answer.

Requirements: Ollama must be running (see example 08).
"""

from __future__ import annotations

import operator
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from rag.chunking import chunk_recursive
from rag.embeddings import TextEmbedder
from rag.generator import OllamaGenerator
from rag.vector_store import FAISSVectorStore, StoredDocument


# ---------------------------------------------------------------------
# 1. The state (what flows between nodes)
# ---------------------------------------------------------------------
class RAGState(TypedDict):
    question: str
    context: list[str]          # retrieved chunks
    answer: str


# ---------------------------------------------------------------------
# 2. The nodes (each is a function: state -> new state)
# ---------------------------------------------------------------------
def retrieve(state: RAGState) -> RAGState:
    """Embed the question and find the most relevant chunks."""
    print(f"  [node: retrieve] searching for: {state['question']}")
    results = store.search(embedder.embed_text(state["question"]), top_k=3)
    context = [r.text for r in results]
    print(f"  [node: retrieve] found {len(context)} chunks")
    return {"context": context}


def generate(state: RAGState) -> RAGState:
    """Build the grounded prompt and ask Ollama."""
    print(f"  [node: generate] answering with {len(state['context'])} chunks")
    answer = generator.generate(state["question"], state["context"])
    return {"answer": answer}


def no_context_answer(state: RAGState) -> RAGState:
    """Fallback when retrieval found nothing useful."""
    print("  [node: no_context_answer] no context available")
    return {"answer": "I don't know - the documents do not contain an answer."}


# ---------------------------------------------------------------------
# 3. The conditional edge (decides where to go next)
# ---------------------------------------------------------------------
def decide(state: RAGState) -> str:
    """Route to generate if we have context, else to the fallback."""
    if state["context"]:
        return "generate"
    return "no_context_answer"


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
# 5. Build the graph
# ---------------------------------------------------------------------
def build_graph():
    graph = StateGraph(RAGState)

    # Add the nodes.
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("no_context_answer", no_context_answer)

    # Add the edges.
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        decide,
        {"generate": "generate", "no_context_answer": "no_context_answer"},
    )
    graph.add_edge("generate", END)
    graph.add_edge("no_context_answer", END)

    return graph.compile()


# ---------------------------------------------------------------------
# 6. Demo
# ---------------------------------------------------------------------
def main():
    global embedder, store, generator

    generator = OllamaGenerator()
    if not generator.is_available():
        print("Ollama is not running. Please start it and run again.")
        return

    print("Building index...")
    embedder, store = build_index()
    print()

    app = build_graph()

    questions = [
        "How many vacation days do employees get?",
        "What is the salary for new employees?",   # not in the documents
    ]

    for question in questions:
        print("=" * 60)
        print(f"QUESTION: {question}")
        print("=" * 60)
        result = app.invoke({"question": question, "context": [], "answer": ""})
        print(f"ANSWER:   {result['answer']}")
        print()


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------
# Exercise ideas
# ---------------------------------------------------------------------
# 1. Add a "rewrite" node before retrieve that rephrases the question
#    (reuse the rephrasing from example 12).
# 2. Add a loop: if the answer contains "I don't know", go back to
#    retrieve with a rewritten query (max 2 attempts).
# 3. Add a "rerank" node between retrieve and generate.
# 4. Print the full state after each node to see what flows through.