# Lesson 17 — Conversational RAG

> **What you will learn:** how to build a chat assistant that remembers the
> conversation, and why query rephrasing is essential for retrieval.

---

## 1. The problem with isolated questions

A real assistant must remember the conversation:

```
User:  How many vacation days do I get?
Bot:   Employees receive 25 days of annual leave per year.
User:  Can I carry them over?          <- "them" = vacation days
Bot:   Yes, up to 5 days.
```

The second question only makes sense with the first one. Two mechanisms
make this work: **chat history** and **query rephrasing**.

---

## 2. Chat history

We keep the previous messages and send them to the model:

```python
messages = [
    {"role": "system", "content": "Answer using ONLY the context. ..."},
    {"role": "user", "content": "How many vacation days do I get?"},
    {"role": "assistant", "content": "Employees receive 25 days..."},
    {"role": "user", "content": "Can I carry them over?"},
]
```

The model sees the whole conversation, so "them" makes sense.

---

## 3. Query rephrasing

The chat history helps the *model*, but the *retriever* still searches with
the raw question. "Can I carry them over?" embedded alone finds nothing.

So before retrieval, we ask the model to rewrite the question so it stands
alone:

```
History:
user: How many vacation days do I get?
assistant: Employees receive 25 days of annual leave per year.

Latest question: Can I carry them over?

Rewritten question: Can unused vacation days be carried over to the next year?
```

The rewritten question is used for retrieval; the original question (with
history) is used for the answer.

---

## 4. The full flow per turn

```
history + new question
          |
          v
[rephrase]  -> standalone question
          |
          v
[retrieve]  -> relevant chunks
          |
          v
[answer]    -> answer (with history + chunks)
          |
          v
append to history, repeat
```

---

## 5. Run the example

```bash
python examples/12_conversational_rag/conversational_rag.py
```

Requirements: Ollama must be running.

---

## Exercises

### Beginner
1. Ask "What about sick leave?" WITHOUT the first two turns. Compare the
   answer with the one that has history.

### Intermediate
2. Add a follow-up that refers to something from 5 turns ago. Does the
   model still remember? (Hint: history is capped at 6 messages.)

### Challenge
3. Print the rephrased question for each turn. When does it change?
4. Turn this into an interactive loop: `while True: input() -> chat.ask()`