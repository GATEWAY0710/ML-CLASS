# Lesson 11 — Basic RAG from Scratch

> **What you will learn:** the complete RAG pipeline, built step by step
> with no framework, and how to run it.

---

## 1. What RAG is

**RAG** = **R**etrieval-**A**ugmented **G**eneration.

A language model only knows what it learned during training. If you ask it
about *your* company's policies, it has no idea. RAG fixes this by giving
the model the relevant documents at query time:

```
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
```

The model never "learns" your documents. It just reads the relevant pieces
for each question. This is why RAG is cheap, private, and always up to date.

---

## 2. The six steps

### Step 1: Load documents

Read the files (see Lesson 09).

### Step 2: Chunk

Split each document into pieces of ~200-500 characters (see Lesson 10).

### Step 3: Embed

Turn each chunk into a vector with `TextEmbedder` (see Lesson 02).

### Step 4: Store

Put the vectors in FAISS (see Lesson 05).

### Step 5: Retrieve

Embed the question, search for the closest vectors, take the top 3-5 chunks.

### Step 6: Generate

Build a prompt with the chunks as context, send it to Ollama, get the answer.

---

## 3. The prompt

The prompt is where RAG happens. It tells the model:

```
You are a helpful assistant that answers questions using ONLY the provided context.

Context:
[Document 1]
Employees receive 25 days of annual leave per year. ...

[Document 2]
...

Question: How many vacation days do employees get?

Instructions:
- Answer using only the context above.
- If the context does not contain the answer, say "I don't know".
- Be concise and clear.

Answer:
```

The "answer only from context" instruction is what prevents hallucination.

---

## 4. Run the example

```bash
python examples/08_basic_rag/basic_rag.py
```

Requirements:
- Ollama must be running (start the Ollama app).
- The chat model from `.env` must be pulled (`ollama pull qwen2.5:3b`).

---

## 5. The `RAGPipeline` class

The same six steps are packaged in `src/rag/rag_pipeline.py`:

```python
from rag.rag_pipeline import RAGPipeline

pipeline = RAGPipeline()
pipeline.index_documents(docs)
result = pipeline.ask_with_sources("How many vacation days do I get?")
print(result["answer"])
```

---

## Exercises

### Beginner
1. Ask different questions: "What is the password policy?", "Can I work
   from home?", "How do I report a security incident?"

### Intermediate
2. Change `top_k` from 3 to 1 and to 5. How does the answer change?

### Challenge
3. Ask a question NOT in the documents (e.g. "What is the salary?").
   Does the model say "I don't know"?
4. Remove the "Answer using only the context" instruction from the prompt.
   What happens? (This shows why grounding matters.)