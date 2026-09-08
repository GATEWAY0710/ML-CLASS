# Lesson 21 — Advanced RAG

> **What you will learn:** the advanced techniques that turn a basic RAG
> system into a production-grade one, and how they fit together.

---

## 1. The advanced RAG pipeline

```
                    ┌─────────────────────────────┐
                    │        Query side           │
                    │  query rewriting            │
                    │  multi-query / HyDE         │
                    │  step-back / decomposition  │
                    └──────────────┬──────────────┘
                                   v
                    ┌─────────────────────────────┐
                    │        Retrieval            │
                    │  hybrid (dense + BM25)      │
                    │  metadata filtering         │
                    │  reranking (cross-encoder)  │
                    └──────────────┬──────────────┘
                                   v
                    ┌─────────────────────────────┐
                    │        Generation           │
                    │  grounded prompt            │
                    │  chat history               │
                    │  citations                  │
                    └──────────────┬──────────────┘
                                   v
                    ┌─────────────────────────────┐
                    │        Post-processing      │
                    │  hallucination check        │
                    │  answer filtering           │
                    └─────────────────────────────┘
```

---

## 2. The techniques, summarized

### Query side (Lesson 16)
- **Multi-query** — search with several paraphrases, merge results.
- **HyDE** — search with a hypothetical answer instead of the question.
- **Step-back** — search with a more general question too.
- **Decomposition** — split complex questions into sub-questions.

### Retrieval side (Lessons 12-14)
- **Hybrid search** — dense + BM25, merged with RRF.
- **Metadata filtering** — restrict to the user's documents, date range, etc.
- **Reranking** — cross-encoder reorders the top candidates.

### Generation side (Lessons 15, 17, 19)
- **Grounded prompt** — "answer only from context".
- **Chat history** — conversational memory.
- **Citations** — the model names its sources.

### Post-processing
- **Hallucination check** — verify the answer against the context.
- **Answer filtering** — block prompt-injection escapes.

---

## 3. When to add each technique

| Technique | Add when |
|-----------|----------|
| Hybrid search | Documents contain names/codes, or recall is low |
| Reranking | The right chunk is retrieved but ranked too low |
| Query rewriting | Users ask vague or conversational questions |
| Metadata filtering | Multiple users / document types |
| Citations | Users need to verify answers |
| Hallucination check | Wrong answers are costly |

---

## 4. The cost of advanced RAG

Every technique adds latency and complexity:

| Technique | Extra cost |
|-----------|-----------|
| Hybrid search | One more index + fusion |
| Reranking | One cross-encoder pass per candidate |
| Query rewriting | One extra LLM call per question |
| Citations | Longer answers |

Start simple (Lesson 11), measure (Lesson 18), then add only what improves
your metrics.

---

## Exercises

### Beginner
1. List the techniques you would add to the basic RAG system for a company
   helpdesk. Justify each one.

### Intermediate
2. Combine hybrid retrieval + reranking: retrieve with RRF, then rerank the
   top 10 with a cross-encoder. Compare with plain dense retrieval.

### Challenge
3. Build the full advanced pipeline: query rewriting → hybrid retrieval →
   reranking → grounded generation with citations → hallucination check.
4. Measure the latency of each stage. Where is the bottleneck?