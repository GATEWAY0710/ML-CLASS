# Lesson 02 — Embeddings

> **What you will learn:** what an embedding is, why text must become numbers,
> how an embedding model works, and how to use one in Python.

---

## 1. What is an embedding?

An **embedding** is a vector that represents the **meaning** of a piece of
text.

```
"Python is a programming language"  ->  [0.12, -0.45, 0.89, ...]  (384 numbers)
```

The magic property:

> **Texts with similar meaning get similar vectors.**

```
"Python is a programming language"   ->  [0.12, -0.45, 0.89, ...]
"Python programming tutorial"         ->  [0.11, -0.44, 0.88, ...]   (very close!)
"How to cook rice"                    ->  [-0.30, 0.21, -0.05, ...]  (far away)
```

---

## 2. Why text needs to become numbers

Computers are great at math and terrible at meaning.

- A computer cannot tell you that "car" and "automobile" mean the same thing.
- A computer CAN tell you that two vectors are close together.

So the pipeline is always:

```
text  --embedding model-->  vector  --math-->  similarity
```

Once text is a vector, everything else (search, clustering, classification)
is just math on numbers.

---

## 3. How an embedding model works (the idea)

An embedding model is a neural network trained on a huge amount of text.
During training it learns to place similar texts close together in vector
space.

```
        "dog"  "puppy"
          \     /
           \   /
            \ /
             *  <-- both near here (animals)
            / \
           /   \
          /     \
      "car"     "truck"
```

The model we use is **`all-MiniLM-L6-v2`** from Hugging Face:

| Part | Meaning |
|------|---------|
| `all` | Trained on a general-purpose dataset |
| `MiniLM` | A small, fast transformer architecture |
| `L6` | 6 layers |
| `v2` | Version 2 |
| Output | 384-dimensional vectors |

It runs **entirely on your machine**. The first run downloads it (~90 MB),
afterwards it is cached locally.

---

## 4. Dense vs sparse embeddings

| | Dense embeddings | Sparse embeddings |
|--|------------------|-------------------|
| **What** | Every number is non-zero (usually) | Most numbers are zero |
| **Size** | Small (384, 768, 1024) | Huge (50,000+) |
| **Meaning** | Captures semantics | Captures exact word matches |
| **Example** | `all-MiniLM-L6-v2` | TF-IDF, BM25 |
| **Good at** | Understanding meaning | Finding exact keywords |

RAG systems often use **both** — this is called *hybrid search* (Lesson 13).

---

## 5. Using an embedding model in Python

```python
from rag.embeddings import TextEmbedder

embedder = TextEmbedder()                      # loads the model
vector = embedder.embed_text("Hello world")    # one text -> one vector
vectors = embedder.embed_texts(["a", "b"])     # many texts -> many vectors
```

What happens inside `embed_texts`:

1. The text is split into tokens (sub-words).
2. Each token becomes a vector.
3. The model combines them into one vector for the whole text.
4. The vector is **normalized** (length = 1), which makes later math simpler.

The result is a numpy array of shape `(num_texts, 384)`.

---

## 6. Run the example

```bash
python examples/02_embeddings/embeddings_basics.py
```

You will see output like:

```
Similarity between query and each sentence:
   0.904  'Python is a programming language'
   0.733  'Python programming tutorial'
   0.002  'How to cook rice'
```

---

## Exercises

### Beginner
1. Add your own sentences to the list and see how similarities change.
2. Embed the same sentence twice. Are the vectors identical? Why?

### Intermediate
3. Compare "I love programming" with "I love cooking". Why are they closer
   than you might expect? (Both share the structure "I love ...".)

### Challenge
4. Try a different embedding model, e.g. `all-mpnet-base-v2` (768 dims), by
   passing `model_name` to `TextEmbedder`. Compare the similarity scores.
   Which model seems better at telling "Python" and "cooking" apart?