# Lesson 23 — LangGraph

> **What you will learn:** how to model RAG as a stateful graph, with nodes,
> edges, and conditional routing.

---

## 1. What LangGraph is

LangGraph builds LLM applications as **graphs**. Each node is a function
that reads and updates a shared **state**. Edges decide the flow.

Why a graph instead of a linear chain?

- **Loops** — retry retrieval, ask for clarification.
- **Conditional branches** — different paths for different situations.
- **Inspectability** — you can see and control every step.

---

## 2. The state

State is a typed dict that flows through the graph:

```python
class RAGState(TypedDict):
    question: str
    context: list[str]      # retrieved chunks
    answer: str
```

Each node receives the state and returns the parts it updates:

```python
def retrieve(state: RAGState) -> RAGState:
    results = store.search(embedder.embed_text(state["question"]), top_k=3)
    return {"context": [r.text for r in results]}
```

---

## 3. Nodes, edges, conditional edges

```python
graph = StateGraph(RAGState)

graph.add_node("retrieve", retrieve)
graph.add_node("generate", generate)
graph.add_node("no_context_answer", no_context_answer)

graph.add_edge(START, "retrieve")

graph.add_conditional_edges(
    "retrieve",
    decide,                       # function returning the next node name
    {"generate": "generate", "no_context_answer": "no_context_answer"},
)

graph.add_edge("generate", END)
graph.add_edge("no_context_answer", END)
```

The conditional edge is the key feature:

```python
def decide(state: RAGState) -> str:
    if state["context"]:
        return "generate"
    return "no_context_answer"
```

---

## 4. Our graph

```
START
  |
  v
[retrieve]  ->  state["context"]
  |
  v
[decide]  (conditional edge)
  |  context found?  ->  [generate]  ->  END
  |  no context?     ->  [no_context_answer]  ->  END
```

---

## 5. Run the example

```bash
python examples/15_langgraph/langgraph_rag.py
```

Requirements: Ollama must be running.

---

## Exercises

### Beginner
1. Print the full state after each node to see what flows through.

### Intermediate
2. Add a "rewrite" node before retrieve that rephrases the question
   (reuse the rephrasing from Lesson 17).

### Challenge
3. Add a loop: if the answer contains "I don't know", go back to retrieve
   with a rewritten query (max 2 attempts).
4. Add a "rerank" node between retrieve and generate.