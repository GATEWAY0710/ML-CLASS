# Self-Attention & Transformers — Class Notes

---

## Table of Contents
1. [What is a Transformer?](#1-what-is-a-transformer)
2. [The Problem with Sequential Processing](#2-the-problem-with-sequential-processing)
3. [Self-Attention: The Core Idea](#3-self-attention-the-core-idea)
4. [Query, Key, Value](#4-query-key-value)
5. [Scaled Dot-Product Attention (The Math)](#5-scaled-dot-product-attention-the-math)
6. [Multi-Head Attention](#6-multi-head-attention)
7. [Positional Encoding](#7-positional-encoding)
8. [The Transformer Block](#8-the-transformer-block)
9. [Causal Masking](#9-causal-masking)
10. [Transformer vs RNN vs LSTM Comparison](#10-transformer-vs-rnn-vs-lstm-comparison)
11. [Why GPT is a Transformer](#11-why-gpt-is-a-transformer)
12. [Key Concepts Quick Reference](#12-key-concepts-quick-reference)
13. [Before You Run the Code](#13-before-you-run-the-code)

---

## 1. What is a Transformer?

A **Transformer** is a neural network architecture that processes entire sequences **simultaneously** using a mechanism called **self-attention**.

In the RNN and LSTM sections, we processed sequences **one token at a time**, left to right. The model read token 1, updated memory, read token 2, updated memory, and so on. This is intuitive but fundamentally limited.

A Transformer reads **ALL tokens at once** and lets every token compute a "relevance score" with every other token in parallel. No sequential bottleneck. No vanishing gradients over time steps.

The Transformer was introduced in the 2017 paper "Attention Is All You Need" (Vaswani et al.) and is the foundation of GPT, ChatGPT, BERT, and essentially every modern language model.

---

## 2. The Problem with Sequential Processing

RNNs and LSTMs have two fundamental limitations:

### Speed: Cannot parallelize

Token 100 must wait for tokens 1-99 to be processed first. On modern GPUs with thousands of cores, this wastes enormous compute power. A sequence of 1000 tokens requires 1000 sequential steps.

### Distance: Information degrades

Even with LSTM's cell state, information from token 1 must survive through 99 updates to reach token 100. Each update introduces noise. After enough steps, the signal degrades.

### The Transformer solution

Instead of processing tokens one by one, the Transformer processes ALL tokens simultaneously. Every token directly "looks at" every other token to compute relevance — no sequential dependency, no degradation over distance.

```
RNN/LSTM:   token1 → token2 → token3 → ... → token100  (sequential)
Transformer: token1 ↔ token2 ↔ token3 ↔ ... ↔ token100  (parallel)
```

---

## 3. Self-Attention: The Core Idea

**Self-attention** is the mechanism that lets every token look at every other token and compute a relevance score.

### A concrete example

Consider: "The cat sat on the mat because it was tired"

When the model processes "it", self-attention computes a relevance score between "it" and EVERY other word:

```
"The"   → 0.05   (low — not relevant)
"cat"   → 0.65   (HIGH — "it" refers to the cat!)
"sat"   → 0.08
"on"    → 0.03
"the"   → 0.04
"mat"   → 0.25   (moderate — the mat is nearby)
"because"→ 0.10
"it"    → 0.15   (self-reference)
"was"   → 0.08
"tired" → 0.40   (relevant — explains WHY)
```

Then "it" creates a NEW representation that is a **weighted combination** of all words, weighted by these relevance scores. The result: "it" now "knows" it refers to "cat" — directly, in ONE step, regardless of distance.

### Key insight

In a vanilla RNN, "it" would have to wait for all intermediate tokens to be processed, and by the time it reaches "it", the memory of "cat" might have degraded. In a Transformer, "it" directly attends to "cat" in a single parallel operation.

---

## 4. Query, Key, Value

Self-attention uses three vectors for each token:

### Query (Q): "What am I looking for?"

Each token creates a **query vector** that describes what information it NEEDS. When "it" processes, its query might encode: "I need to find what I refer to."

### Key (K): "What do I contain?"

Each token creates a **key vector** that describes what information it OFFERS. "cat"'s key might encode: "I am an animal, a noun, a subject."

### Value (V): "What is my actual content?"

Each token creates a **value vector** that holds its actual information. "cat"'s value contains its full meaning — what the model "knows" about the cat.

### The search analogy

Think of it like a library:

- **Query**: Your search query ("I need books about cats")
- **Key**: The label on each book shelf ("Fiction", "Science", "Pets", ...)
- **Value**: The actual book content

You compare your query to every key (how relevant is each shelf?), then take the values from the most relevant shelves.

### How they are computed

Each token starts as an embedding vector (e.g., 64 numbers). Three separate linear layers create Q, K, and V:

```
Q = embedding × W_q    (what do I need?)
K = embedding × W_k    (what do I offer?)
V = embedding × W_v    (what is my content?)
```

The weight matrices W_q, W_k, W_v are **learned during training**.

---

## 5. Scaled Dot-Product Attention (The Math)

The attention mechanism computes:

```
Attention(Q, K, V) = softmax(Q · K^T / sqrt(d_k)) · V
```

Step by step:

### Step 1: Compute attention scores

```
scores = Q · K^T
```

This is a matrix multiplication. For each pair of tokens (i, j), it computes a dot product between token i's query and token j's key. The result: a score representing "how relevant is token j to token i?"

### Step 2: Scale

```
scores = scores / sqrt(d_k)
```

Where `d_k` is the dimension of the key vectors (e.g., 16). Without scaling, the dot products can become very large, causing the softmax to produce extremely peaked distributions (almost one-hot). Scaling keeps the values in a reasonable range.

### Step 3: Apply softmax

```
weights = softmax(scores)
```

For each token, the weights across all other tokens now sum to 1. High weight = high relevance. This converts raw scores into a probability distribution.

### Step 4: Compute output

```
output = weights · V
```

Each token's output is a weighted sum of ALL tokens' values. Tokens with high attention weights contribute more.

### Visual example

For a 4-token sequence "a b c d" with 2 attention heads, the attention matrix might look like:

```
         a     b     c     d
    a [ 0.8   0.1   0.05  0.05]    "a" mostly attends to itself
    b [ 0.2   0.6   0.1   0.1 ]    "b" attends to "a" and itself
    c [ 0.1   0.1   0.5   0.3 ]    "c" attends to itself and "d"
    d [ 0.05  0.05  0.3   0.6 ]    "d" attends to "c" and itself
```

---

## 6. Multi-Head Attention

One attention head can learn one type of relationship (e.g., "pronoun → referent"). But language has many types of relationships simultaneously:

- **Syntactic**: subject → verb, adjective → noun
- **Semantic**: pronoun → referent, cause → effect
- **Positional**: nearby words are often related
- **Long-range**: the title of a book relates to the last sentence

**Multi-head attention** runs MULTIPLE attention computations in parallel (like multiple spotlights looking at the sequence from different angles), then concatenates the results.

### In code

```python
nn.MultiheadAttention(embed_dim=64, num_heads=4)
```

With `embed_dim=64` and `num_heads=4`:
- Each head gets `64 / 4 = 16` dimensions
- Each head learns its own Q, K, V projections
- All 4 heads run in parallel
- Results are concatenated back to 64 dimensions

### Why multiple heads help

Head 1 might learn: "track pronoun references"
Head 2 might learn: "track grammatical structure"
Head 3 might learn: "track nearby context"
Head 4 might learn: "track sentiment"

Together, they capture multiple types of relationships simultaneously.

---

## 7. Positional Encoding

Self-attention is **permutation-invariant** — it processes all tokens at once and has no inherent sense of ORDER.

"cat sat mat" and "mat sat cat" produce the same attention scores without positional information.

**Positional encoding** fixes this by ADDING a vector to each token's embedding that encodes WHERE it is in the sequence.

### Learned positional encoding (what our scripts use)

A simple lookup table:
- Position 0 → learned vector [0.1, -0.3, 0.5, ...]
- Position 1 → learned vector [-0.2, 0.4, 0.1, ...]
- Position 2 → learned vector [0.3, 0.1, -0.4, ...]

These vectors are learned during training, just like token embeddings.

### In code

```python
self.pos_embedding = nn.Embedding(max_seq_len, embed_dim)
# ...
positions = torch.arange(seq_len)
embedded = token_embedding + pos_embedding(positions)
```

The positional encoding is simply ADDED to the token embedding. The model then learns to use this combined signal.

### Fixed sinusoidal encoding (original paper)

The original Transformer paper used a fixed formula based on sine and cosine functions at different frequencies. This generalizes to sequences longer than those seen during training. Our scripts use learned encodings for simplicity.

---

## 8. The Transformer Block

A Transformer is made of one or more **Transformer blocks** (also called layers). Each block has two sub-layers:

### Sub-layer 1: Multi-Head Self-Attention

```
input → Multi-Head Attention → output
```

Each token attends to all other tokens.

### Add & Norm (Residual Connection + Layer Normalization)

```
output = LayerNorm(input + attention_output)
```

The **residual connection** adds the original input back to the attention output. This helps gradients flow during training (similar to why skip connections work in deep networks).

**Layer normalization** stabilizes training by normalizing the values.

### Sub-layer 2: Feed-Forward Network

```
output = Linear(GELU(Linear(x)))
```

A small MLP applied independently to each position. This processes the attention output further.

### Add & Norm (again)

```
final_output = LayerNorm(ff_input + ff_output)
```

### Full block diagram

```
Input
  ↓
┌─────────────────────────────┐
│ Multi-Head Self-Attention   │
│ Add & Norm                  │
│ Feed-Forward Network        │
│ Add & Norm                  │
└─────────────────────────────┘
  ↓
Output
```

We stack N blocks. Each block refines the representations. The first block might learn simple patterns (nearby tokens), deeper blocks learn complex patterns (long-range dependencies, abstract concepts).

---

## 9. Causal Masking

For next-token prediction, token at position 5 should only attend to positions 1-5 — NOT positions 6, 7, 8, etc. (which are "the future").

Without a mask, the model could "cheat" by peeking at the answer during training.

### The causal mask

A square matrix where `mask[i][j] = -inf` if `j > i`:

```
Position:    1     2     3     4
         [   0   -inf  -inf  -inf ]     Token 1 can only see itself
         [   0     0   -inf  -inf ]     Token 2 sees 1 and itself
         [   0     0     0   -inf ]     Token 3 sees 1, 2, and itself
         [   0     0     0     0  ]     Token 4 sees everything so far
```

After softmax, `-inf` becomes 0 — future tokens are invisible.

### In code

```python
mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
mask = mask.masked_fill(mask == 1, float('-inf'))
out = transformer(embedded, mask=mask)
```

### During generation

When generating text, we feed the entire sequence (seed + generated tokens so far) through the transformer in ONE forward pass. The causal mask ensures each token only attends to earlier tokens — exactly what we want.

---

## 10. Transformer vs RNN vs LSTM Comparison

| Feature | RNN | LSTM | Transformer |
|---------|-----|------|-------------|
| **Processing** | Sequential (one by one) | Sequential (one by one) | Parallel (all at once) |
| **Memory** | Hidden state only | Hidden + Cell state | Self-attention (all tokens) |
| **Long-range** | Poor | Good | Excellent (direct attention) |
| **Speed (training)** | Slow (can't parallelize) | Slow (can't parallelize) | Fast (parallelizable) |
| **Speed (inference)** | Fast (one token at a time) | Fast (one token at a time) | Slower (processes full sequence) |
| **Parameters** | Fewest | 4× RNN | Most (attention + FFN) |
| **Position awareness** | Built-in (sequential) | Built-in (sequential) | Needs positional encoding |
| **Code** | `nn.RNN` | `nn.LSTM` | `nn.TransformerEncoder` |

### The tradeoff

Transformers are **much faster to train** (parallelizable) and **better at long-range dependencies** (direct attention), but have **more parameters** and are **slower for inference** (process the full sequence each time).

For short sequences, RNN/LSTM may be faster for inference. For long sequences and training at scale, Transformers win decisively.

---

## 11. Why GPT is a Transformer

GPT (Generative Pre-trained Transformer) is a **decoder-only Transformer** — exactly what our scripts implement:

1. Token embedding + positional encoding
2. Stack of transformer blocks with causal masking
3. Linear layer → next-token prediction
4. Autoregressive generation (predict → feed back → repeat)

The difference between our tiny model and GPT-4:

| | Our Script | GPT-4 |
|--|-----------|-------|
| Parameters | ~100K | ~1.8 trillion |
| Training data | One book | Internet-scale text |
| Embed dim | 64-128 | 12,288 |
| Layers | 2-4 | 120 |
| Attention heads | 4-8 | 96 |
| Vocabulary | ~40 | ~100,000 |

But the **architecture is fundamentally the same**. You now understand the core of how GPT works.

---

## 12. Key Concepts Quick Reference

| Concept | Definition | In our code |
|---------|-----------|-------------|
| **Self-Attention** | Every token computes relevance with every other token | `nn.MultiheadAttention` |
| **Query (Q)** | "What am I looking for?" — each token's search request | Part of attention layer |
| **Key (K)** | "What do I offer?" — each token's label for matching | Part of attention layer |
| **Value (V)** | "What is my content?" — each token's actual information | Part of attention layer |
| **Scaled Dot-Product** | `softmax(Q·K^T / sqrt(d_k)) · V` — the attention formula | Built into `nn.MultiheadAttention` |
| **Multi-Head Attention** | Multiple attention patterns in parallel | `nn.MultiheadAttention(embed_dim, num_heads)` |
| **Positional Encoding** | Vectors added to embeddings to encode token position | `nn.Embedding(max_seq_len, embed_dim)` |
| **Causal Mask** | Prevents tokens from attending to future positions | `torch.triu(..., diagonal=1)` → `-inf` |
| **Transformer Block** | Attention + FFN + residual connections + layer norm | `nn.TransformerEncoderLayer` |
| **Residual Connection** | Adding input back to output to help gradient flow | Built into `TransformerEncoderLayer` |
| **Layer Normalization** | Normalizes values to stabilize training | Built into `TransformerEncoderLayer` |
| **Feed-Forward Network** | Small MLP applied to each position independently | Built into `TransformerEncoderLayer` |
| **Decoder-Only** | Transformer that only generates (like GPT), no encoder | Our architecture |

---

## 13. Before You Run the Code

### Prerequisites

Same as RNN and LSTM:
```bash
pip install torch
```

No new packages needed — `nn.TransformerEncoder`, `nn.MultiheadAttention`, and `nn.TransformerEncoderLayer` are all built into PyTorch.

### Running the scripts (in order)

Same datasets, same tasks as RNN and LSTM — direct comparison.

**Step 1: `run_pytorch_dummy.py`**
- Same 4 character patterns
- Transformer processes all 6 tokens simultaneously
- Compare loss convergence with RNN/LSTM

**Step 2: `run_pytorch_csv.py`**
- Same 500 animal sentences
- All 20 tokens processed in parallel
- Compare generated text quality

**Step 3: `run_pytorch_real.py`**
- Same Alice Chapter 1
- 3 layers of transformer blocks, 4 attention heads
- Better long-range coherence than RNN/LSTM

**Step 4: `run_pytorch_real_text.py`**
- Same full novel
- Largest model: 128 embed dim, 256 hidden dim, 8 heads, 4 layers
- Best generation quality of all three architectures

### What to compare across RNN / LSTM / Transformer

Run the same script in all three folders and compare:
1. **Final loss**: Transformer should be lowest (direct attention > recurrence)
2. **Generated text**: Transformer should be most coherent
3. **Training speed per epoch**: Transformer may be faster (parallelized attention)
4. **Parameter count**: Transformer has most parameters

---

## Summary

The Transformer replaces sequential processing with **self-attention**: every token looks at every other token simultaneously. This enables:

1. **Parallelization** — all tokens processed at once, much faster training
2. **Direct long-range connections** — token 1 can directly attend to token 100
3. **Multiple perspectives** — multi-head attention captures different types of relationships

Combined with positional encoding (to preserve order), causal masking (to prevent cheating), and residual connections (for training stability), the Transformer is the most powerful sequence model available.

This is the architecture behind GPT, ChatGPT, BERT, and every modern language model. You now understand the core of how they work.

---

*These notes accompany the Transformer scripts in `deep_learning/TRANSFORMER/`. Read the notes first, then run the scripts in order to see every concept in action.*
