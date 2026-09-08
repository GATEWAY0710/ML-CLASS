# Lesson 16 — Query Transformation

> **What you will learn:** three techniques that rewrite the user's question
> before retrieval to get better search results.

---

## 1. Why rewrite the question?

The user's question is not always the best search query:

- "Can I carry them over?" — meaningless without history.
- "What about time off?" — vague; the documents say "annual leave".
- "How do I get reimbursed?" — the documents say "expenses".

Query transformation uses the LLM to rewrite the question BEFORE retrieval.
It costs one extra LLM call but often improves retrieval quality.

---

## 2. Multi-query

Ask the LLM for several paraphrases, search with all of them, merge:

```
"Can I carry them over?"
  -> "Can unused vacation days be carried over?"
  -> "Is it possible to roll over annual leave?"
  -> "What happens to leftover holiday days?"
```

Each paraphrase is embedded and searched. Results are merged (best score
per chunk wins). Catches different phrasings of the same question.

---

## 3. HyDE (Hypothetical Document Embeddings)

Ask the LLM to write a **hypothetical answer** to the question, then search
with THAT instead of the question:

```
Question: "How many vacation days do I get?"
Hypothetical answer: "Employees receive 25 days of annual leave per year.
Unused leave can be carried over up to 5 days..."
```

Why does this work? The hypothetical answer is written in the *language of
the documents* (handbook style), so its embedding is closer to the real
chunks than the question's embedding is.

---

## 4. Step-back prompting

Ask the LLM to rephrase the question at a more general level:

```
"What is the password policy?"
  -> "What are the security policies?"
```

The general question matches broader documents, which often contain the
specific answer.

---

## 5. Run the example

```bash
python examples/11_query_transformation/query_transformation.py
```

Requirements: Ollama must be running.

---

## Exercises

### Beginner
1. Try a question with an exact term ("IT portal"). Does multi-query help?

### Intermediate
2. Compare the retrieved chunks for the raw question vs HyDE. Which finds
   more relevant chunks?

### Challenge
3. Add a 4th technique: query decomposition — split a complex question into
   sub-questions and search for each.
4. Combine query transformation with hybrid retrieval (Lesson 13).