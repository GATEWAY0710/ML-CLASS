# Lesson 22 — LangChain

> **What you will learn:** what LangChain is, its core abstractions, and how
> to build a RAG chain on langchain-core with custom subclasses.

---

## 1. What LangChain is

LangChain is a framework that standardizes LLM application building blocks.
Instead of writing every step by hand, you use its abstractions and chain
them together.

The core abstractions (all in `langchain-core`):

| Abstraction | What it does | Our subclass |
|-------------|--------------|--------------|
| `LLM` | Generates text | `OllamaLLM` (wraps our generator) |
| `Embeddings` | Text → vectors | `LocalEmbeddings` (wraps our embedder) |
| `BaseRetriever` | Finds relevant docs | `FAISSRetriever` (wraps our store) |
| `ChatPromptTemplate` | Builds prompts | used directly |
| `Runnable` | Chains steps | used directly |

---

## 2. Why custom subclasses?

We deliberately build on **langchain-core only** — no `langchain-community`,
`langchain-ollama`, etc. The official integration packages hide the details.
By writing ~10-line subclasses, you see exactly what each abstraction does:

```python
class OllamaLLM(LLM):
    @property
    def _llm_type(self) -> str:
        return "ollama-local"

    def _call(self, prompt, stop=None, run_manager=None, **kwargs) -> str:
        generator = OllamaGenerator(model=self.model)
        return generator.raw_generate(prompt)
```

That's it. LangChain now treats our Ollama wrapper like any other LLM.

---

## 3. The chain

A chain is a `Runnable` — a pipeline where each step feeds the next:

```python
chain = (
    {"context": retriever | _format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
```

Step by step:

1. `retriever | _format_docs` — retrieve docs, join into one string.
2. `RunnablePassthrough()` — pass the question through unchanged.
3. `prompt` — fill the template's `{context}` and `{question}`.
4. `llm` — generate the answer.
5. `StrOutputParser()` — extract the text from the LLM result.

Invoke it:

```python
answer = chain.invoke("How many vacation days do I get?")
```

---

## 4. Run the example

```bash
python examples/14_langchain/langchain_rag.py
```

Requirements: Ollama must be running.

---

## Exercises

### Beginner
1. Change the prompt template. What happens if you remove the grounding
   instruction?

### Intermediate
2. Add a reranking step as a `RunnableLambda` between retriever and prompt.

### Challenge
3. Add a second retriever (BM25 from Lesson 13) and combine them.
4. Use `chain.stream()` instead of `chain.invoke()` to see streaming output.