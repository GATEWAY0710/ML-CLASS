"""
01_vectors - what is a vector?

A vector is just a list of numbers. That's it.

    vector = [0.2, 0.5, -0.1, 0.8]

This vector has 4 numbers, so we say it has 4 DIMENSIONS.

Why do we care?
    In machine learning, we represent things (words, sentences, images)
    as vectors. Once something is a vector, we can do math on it:
    add vectors, measure distances, find similar things.

This example shows the basic ideas:
    - dimensions
    - coordinates
    - vector length (magnitude)
    - how vectors live in "space"
"""

import math

import numpy as np


# ---------------------------------------------------------------------
# 1. A vector is just a list of numbers
# ---------------------------------------------------------------------
vector = [0.2, 0.5, -0.1, 0.8]

print("1. A vector is a list of numbers")
print(f"   vector = {vector}")
print(f"   dimensions = {len(vector)}  (the number of numbers)")
print()

# ---------------------------------------------------------------------
# 2. Coordinates
# ---------------------------------------------------------------------
# Each number is a COORDINATE along one axis (dimension).
# Think of a 2D vector [x, y] as a point on a map:
#   x = how far right
#   y = how far up
# A 3D vector [x, y, z] adds depth. A 384D vector lives in a space we
# cannot draw, but the math is the same.

point_2d = [3.0, 4.0]
print("2. Coordinates")
print(f"   A 2D vector {point_2d} is a point: 3 steps right, 4 steps up.")
print()

# ---------------------------------------------------------------------
# 3. Vector length (magnitude)
# ---------------------------------------------------------------------
# The length of a vector is the distance from the origin (0,0,0,...) to
# the point. For a 2D vector [3, 4], the length is sqrt(3^2 + 4^2) = 5
# (the famous 3-4-5 triangle).

length = math.sqrt(3**2 + 4**2)
print("3. Vector length (magnitude)")
print(f"   length of [3, 4] = sqrt(3^2 + 4^2) = {length}")
print()

# The general formula works for any number of dimensions:
def vector_length(v):
    """Length of a vector = sqrt(sum of squares of all numbers)."""
    return math.sqrt(sum(x * x for x in v))

print(f"   length of {vector} = {vector_length(vector):.4f}")
print(f"   numpy agrees:       {np.linalg.norm(vector):.4f}")
print()

# ---------------------------------------------------------------------
# 4. Vectors in machine learning
# ---------------------------------------------------------------------
# In ML, each number in a vector is a FEATURE - a measurement of something.
# For text, the numbers are chosen by a model so that similar texts get
# similar numbers (we explore this in 02_embeddings).

print("4. Why vectors matter in ML")
print("   - A word/sentence/image becomes a point in a high-dimensional space.")
print("   - Similar things end up CLOSE together in that space.")
print("   - 'Closeness' is measured with math (see 03_similarity).")
print()

# ---------------------------------------------------------------------
# 5. Vector arithmetic (a taste of what's coming)
# ---------------------------------------------------------------------
a = np.array([1.0, 2.0, 3.0])
b = np.array([4.0, 5.0, 6.0])

print("5. Vector arithmetic with numpy")
print(f"   a = {a}")
print(f"   b = {b}")
print(f"   a + b = {a + b}   (element-wise addition)")
print(f"   a * b = {a * b}   (element-wise multiplication)")
print(f"   a . b (dot product) = {np.dot(a, b)}")
print(f"   |a| = {np.linalg.norm(a):.4f}   (length)")
print()

# ---------------------------------------------------------------------
# Exercise ideas
# ---------------------------------------------------------------------
# 1. Make a 5D vector and compute its length by hand, then check with numpy.
# 2. What is the length of a vector where all numbers are 0? Why?
# 3. Two vectors are "orthogonal" (perpendicular) if their dot product is 0.
#    Find two 2D vectors with dot product 0.