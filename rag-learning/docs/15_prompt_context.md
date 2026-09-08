# Lesson 15 — Prompts and Context

> **What you will learn:** how to design the prompt that turns retrieved
> chunks into a grounded answer, and common prompt pitfalls.

---

## 1. The anatomy of a RAG prompt

A RAG prompt has four parts:

```
[1. Role]        You are a helpful assistant that answers questions using
                 ONLY the provided context.

[2. Context]     Context:
                 [Document 1]
                 Employees receive 25 days of annual leave per year. ...

                 [Document 2]
                 ...

[3. Question]    Question: How many vacation days do employees get?

[4. Instructions] Instructions:
                 - Answer using only the context above.
                 - If the context does not contain the answer, say "I don't know".
                 - Be concise and clear.

                 Answer:
```

---

## 2. Why each part matters

### Role
Sets the model's behavior. "Answer using ONLY the provided context" is the
single most important sentence — it grounds the model.

### Context
The retrieved chunks, labeled `[Document 1]`, `[Document 2]`, ... so the
model can refer to them.

### Question
The user's actual question.

### Instructions
- **"Answer only from context"** → prevents hallucination.
- **"Say 'I don't know'"** → prevents the model from making things up when
  the context is insufficient.
- **"Be concise"** → keeps answers short and readable.

---

## 3. Common pitfalls

| Pitfall | Symptom | Fix |
|---------|---------|-----|
| No grounding instruction | Model invents facts | Add "answer only from context" |
| No "I don't know" | Model guesses | Add the fallback instruction |
| Too much context | Confused answers | Reduce `top_k` or chunk size |
| Irrelevant context | Wrong answers | Improve retrieval (hybrid, rerank) |
| Context order | Model favors first chunk | Put best chunk first (rerank) |

---

## 4. The `build_prompt` helper

`src/rag/generator.py` provides `build_prompt(question, context_chunks)`:

```python
from rag.generator import OllamaGenerator

generator = OllamaGenerator()
prompt = generator.build_prompt(
    "How many vacation days do I get?",
    ["Employees receive 25 days of annual leave per year."],
)
```

---

## Exercises

### Beginner
1. Remove the "Answer using only the context" line. Ask a question not in
   the documents. What happens?

### Intermediate
2. Remove the "I don't know" instruction. Ask about salaries (not in the
   documents). Does the model still refuse?

### Challenge
3. Put the least relevant chunk first and the most relevant last. Does the
   answer change? (This is why reranking matters.)
4. Add "Answer in 2 sentences maximum" to the instructions. Compare.