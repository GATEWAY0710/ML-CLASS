# Lesson 10 — Chunking

> **What you will learn:** why chunking is required, the chunk size
> trade-off, and five chunking strategies with their trade-offs.

---

## 1. Why chunking is required

A RAG system cannot send a whole 50-page document to the LLM:

- Too much text → slow, expensive, exceeds the model's context window.
- Too much irrelevant text → the answer gets diluted.

So we split documents into **chunks** (small pieces), embed each chunk
separately, and retrieve only the most relevant chunks for each question.

---

## 2. The chunk size trade-off

```
Too small
→ missing context
→ "the company" with no idea which company

Too large
→ irrelevant information
→ similarity scores diluted by unrelated text
```

| Chunk size | Problem |
|------------|---------|
| Too small (e.g. 50 chars) | Chunks cut mid-word, no context |
| Too large (e.g. 5000 chars) | Each chunk covers many topics |
| Just right (e.g. 200-500 chars) | One topic per chunk, enough context |

---

## 3. Chunk overlap

**Overlap** repeats a little of the previous chunk at the start of the next
one. This preserves context across chunk boundaries:

```
Chunk 1: [.... sentence A | sentence B ....]
Chunk 2: [.... sentence B | sentence C ....]
                     ^^^^^^
                     overlap
```

If a sentence is split by a chunk boundary, the second half still knows
what the first half said.

---

## 4. Chunking strategies

### Fixed-size chunking

Cut every N characters:

```python
def chunk_by_fixed_size(text, chunk_size=300, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks
```

**Pros:** simple, predictable. **Cons:** cuts mid-sentence, ignores meaning.

### Sentence chunking

Group N sentences per chunk:

```python
def chunk_by_sentence(text, max_sentences=3):
    sentences = split_sentences(text)
    return [" ".join(sentences[i:i+max_sentences])
            for i in range(0, len(sentences), max_sentences)]
```

**Pros:** grammatically complete chunks. **Cons:** a sentence can be very
long or very short.

### Paragraph chunking

One paragraph per chunk. **Pros:** natural topic boundaries.
**Cons:** paragraphs vary wildly in length.

### Recursive chunking

Try separators in order: paragraph → line → sentence → word. Cut at the
first natural boundary that fits. This is what LangChain's
`RecursiveCharacterTextSplitter` does.

**Pros:** best balance of natural boundaries and size control.

### Semantic chunking

Use embeddings to detect topic changes:

```
1. Split into sentences
2. Embed each sentence
3. Compare each sentence to the previous one
4. If similarity drops below a threshold → new chunk
```

**Pros:** chunks each cover ONE topic. **Cons:** slow (needs embeddings).

---

## 5. Run the example

```bash
python examples/07_chunking/chunking_basics.py
```

You will see the BAD example (chunk_size=50, cuts mid-word) and the GOOD
example (recursive, cuts at boundaries), plus a comparison of all five
strategies.

---

## Exercises

### Beginner
1. Try `chunk_size=100` and `chunk_size=1000`. How does the chunk count
   change? Which size seems best for the handbook?

### Intermediate
2. Compare `chunk_by_sentence(text, 1)` vs `chunk_by_sentence(text, 5)`.
   When would you want 1 sentence per chunk?

### Challenge
3. Write a question that would be answered well by a small chunk, and one
   that needs a large chunk.
4. Look at the semantic chunks. Do they match the document's sections
   (Welcome, Annual Leave, Working Hours, ...)?