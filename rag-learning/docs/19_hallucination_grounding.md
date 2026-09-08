# Lesson 19 — Hallucination and Grounding

> **What you will learn:** what hallucination is, why RAG reduces it, and
> the techniques that keep the model grounded in your documents.

---

## 1. What hallucination is

A language model is a text predictor. When it does not know the answer, it
does not say "I don't know" — it **makes something up** that sounds
plausible. This is called hallucination.

Example (no RAG):

```
Q: What is the company's password policy?
A: Passwords must be at least 8 characters and changed every 30 days.
   (invented — the model never saw your policy)
```

---

## 2. Why RAG reduces hallucination

RAG grounds the model: it only answers from the retrieved context.

```
Q: What is the company's password policy?
Context: [Document 1] All employees must use strong passwords of at least
         12 characters. Passwords must be changed every 90 days.
A: Passwords must be at least 12 characters and changed every 90 days.
   (grounded — taken from the context)
```

The model still *can* hallucinate, but the prompt makes it much less likely.

---

## 3. The three grounding techniques

### 1. "Answer only from context"

The single most important instruction in the prompt:

```
- Answer using only the context above.
```

### 2. "Say 'I don't know'"

Give the model an escape hatch:

```
- If the context does not contain the answer, say "I don't know".
```

Without this, the model prefers to guess.

### 3. Low temperature

`temperature=0.2` makes the model pick the most likely tokens, reducing
creative (hallucinated) output.

---

## 4. When hallucination still happens

| Cause | Example | Fix |
|-------|---------|-----|
| Context lacks the answer | Question about salaries, not in docs | Better retrieval, more docs |
| Irrelevant context retrieved | Wrong chunk found | Hybrid search, reranking |
| Model ignores instructions | Answers anyway | Stronger prompt, lower temperature |
| Chunk too small | Half a sentence retrieved | Better chunking, overlap |

---

## 5. Detecting hallucination

- **Manual:** read the answer and check it against the sources.
- **Faithfulness metric:** ask an LLM judge "does the answer stick to the
  context?" (see Lesson 18).
- **Source citation:** make the model cite which document it used, then
  verify the citation exists.

---

## Exercises

### Beginner
1. Remove the "answer only from context" instruction and ask a question not
   in the documents. What happens?

### Intermediate
2. Ask a question about salaries (not in the documents) WITH the grounding
   instructions. Does the model say "I don't know"?

### Challenge
3. Add source citation to the prompt: "End your answer with the document
   number you used." Then verify the citation is real.
4. Write a small faithfulness checker: split the answer into sentences and
   check each one appears (approximately) in the context.