# Lesson 01 — Vector Fundamentals

> **What you will learn:** what a vector is, what dimensions and coordinates
> mean, how to measure a vector's length, and why machine learning uses
> vectors for everything.

---

## 1. What is a vector?

A **vector** is just a list of numbers.

```python
vector = [0.2, 0.5, -0.1, 0.8]
```

That's it. Nothing more mysterious than a list of numbers.

This vector has **4 numbers**, so we say it has **4 dimensions**.

| Term | Meaning | In our example |
|------|---------|----------------|
| **Vector** | A list of numbers | `[0.2, 0.5, -0.1, 0.8]` |
| **Dimension** | How many numbers are in the vector | 4 |
| **Coordinate** | One of the numbers | `0.2` is the first coordinate |
| **Magnitude / length** | How "long" the vector is | `0.9695` |

---

## 2. Coordinates

Each number in a vector is a **coordinate** — a measurement along one axis.

Think of a 2D vector `[x, y]` as a point on a map:

```
        y
        |
        |   * (3, 4)
        |  /
        | /
        |/______ x
```

- `x = 3` means "3 steps right"
- `y = 4` means "4 steps up"

A 3D vector `[x, y, z]` adds depth. A 384-dimensional vector lives in a
space we cannot draw — but the math works exactly the same way.

---

## 3. Vector length (magnitude)

The **length** of a vector is the distance from the origin (the point where
all coordinates are 0) to the point.

For a 2D vector `[3, 4]`:

```
length = sqrt(3^2 + 4^2) = sqrt(9 + 16) = sqrt(25) = 5
```

This is the famous 3-4-5 triangle from school.

The general formula works for **any** number of dimensions:

```
length = sqrt(x1^2 + x2^2 + x3^2 + ... + xn^2)
```

In Python:

```python
import math

def vector_length(v):
    return math.sqrt(sum(x * x for x in v))

print(vector_length([3.0, 4.0]))   # 5.0
```

---

## 4. Why machine learning uses vectors

Machine learning models cannot understand words, images, or sounds directly.
They can only do math on numbers.

So we convert everything into vectors:

| Thing | Becomes |
|-------|---------|
| A word | A vector of numbers |
| A sentence | A vector of numbers |
| An image | A vector of numbers |
| A user's preferences | A vector of numbers |

The key idea:

> **Similar things end up with similar vectors.**

A model that converts text into vectors is called an **embedding model**
(see Lesson 02). Once things are vectors, we can measure similarity with
math (see Lesson 03).

---

## 5. Vector arithmetic

Vectors support normal math operations, done element-by-element:

```python
import numpy as np

a = np.array([1.0, 2.0, 3.0])
b = np.array([4.0, 5.0, 6.0])

a + b   # [5.0, 7.0, 9.0]   element-wise addition
a * b   # [4.0, 10.0, 18.0] element-wise multiplication
np.dot(a, b)  # 32.0  the dot product
```

The **dot product** is especially important — it is the foundation of
similarity measurement (Lesson 03).

---

## 6. Run the example

```bash
python examples/01_vectors/vectors_basics.py
```

---

## Exercises

### Beginner
1. Make a 5D vector and compute its length by hand, then check with numpy.
2. What is the length of a vector where all numbers are 0? Why?

### Intermediate
3. Two vectors are **orthogonal** (perpendicular) if their dot product is 0.
   Find two 2D vectors with dot product 0.

### Challenge
4. The vector `[1, 1]` has length `sqrt(2)`. The vector `[1, 1, 1, 1]` has
   length 2. What is the length of a vector with 384 ones? What does this
   tell you about high-dimensional spaces?