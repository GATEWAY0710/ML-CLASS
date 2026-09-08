# Lesson 03 — Similarity and Distance

> **What you will learn:** how to measure how close two vectors are, using
> cosine similarity, euclidean distance, and the dot product — and why
> similarity is the heart of search.

---

## 1. The question

Once text is a vector, "how similar are these two texts?" becomes
"how close are these two vectors?"

```
Query:  "How do I learn Python?"

Doc A:  "Python programming tutorial"     <- close (same topic)
Doc B:  "How to cook rice"                <- far (different topic)
```

We need a **number** that says how close two vectors are.

---

## 2. Cosine similarity

**Cosine similarity** measures the **angle** between two vectors.

```
        b
       /
      /   <- angle theta
     /
    a
```

Two vectors pointing in the same direction have angle 0 → similarity 1.0.
Two perpendicular vectors have angle 90° → similarity 0.0.

### The formula

```
cos(theta) = (a . b) / (|a| * |b|)
```

Where:

- `a . b` = **dot product** = `sum(a_i * b_i)` (multiply matching numbers, add them up)
- `|a|` = **length** of a = `sqrt(sum(a_i^2))`

### From scratch in Python

```python
import math

def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))          # dot product
    len_a = math.sqrt(sum(x * x for x in a))        # length of a
    len_b = math.sqrt(sum(y * y for y in b))        # length of b
    if len_a == 0 or len_b == 0:
        return 0.0
    return dot / (len_a * len_b)
```

### Why cosine is great for text

Cosine **ignores the length** of the vectors and only looks at the
**direction**. A long document and a short document about the same topic
get similar cosine scores — which is usually what we want.

---

## 3. Euclidean distance

**Euclidean distance** is the straight-line distance between two points.

```
        b
        |
        |   <- the straight line between them
        |
        a
```

### The formula

```
d = sqrt( sum( (a_i - b_i)^2 ) )
```

### From scratch in Python

```python
import math

def euclidean_distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
```

### Distance vs similarity

Distance is the **opposite** of similarity:

| | Similar | Dissimilar |
|--|---------|------------|
| Cosine similarity | close to 1.0 | close to 0.0 |
| Euclidean distance | close to 0.0 | large |

---

## 4. Dot product

The **dot product** is the simplest measure:

```
a . b = sum(a_i * b_i)
```

On its own, the dot product is affected by vector **length** — a long vector
gives a bigger dot product even if the direction is the same.

But here is the trick: **if both vectors are normalized (length = 1), then**

```
dot product == cosine similarity
```

That is why our embedding model normalizes vectors. It lets FAISS (Lesson 05)
use the fast dot product while effectively computing cosine similarity.

---

## 5. The practical example

```bash
python examples/03_similarity/similarity_basics.py
```

Output (approximately):

```
Query: 'How do I learn Python?'

Document                              Cosine   Euclid      Dot
--------------------------------------------------------------
Python programming tutorial            0.743    0.717    0.743
Python for beginners course            0.839    0.567    0.839
How to cook rice                       0.094    1.346    0.094
Best rice recipes for dinner          -0.035    1.439   -0.035
```

Notice:

- Python docs: **high cosine, small distance** → similar.
- Rice docs: **low cosine, large distance** → dissimilar.
- Cosine and dot product rank identically (because vectors are normalized).

---

## 6. Which one should you use?

| Measure | Use when |
|---------|----------|
| **Cosine similarity** | Text search (default choice) |
| **Euclidean distance** | Vector length carries meaning (e.g. image features) |
| **Dot product** | Vectors are normalized (fastest) |

---

## Exercises

### Beginner
1. Add a document "Python is used for data science". Where does it rank?
2. Two identical texts: what are cosine, euclidean, and dot product?

### Intermediate
3. Compute cosine similarity between "cat" and "dog", then "cat" and "car".
   Which pair is more similar? Why?

### Challenge
4. When would euclidean distance be a better choice than cosine? (Hint:
   think about when vector LENGTH carries meaning.)