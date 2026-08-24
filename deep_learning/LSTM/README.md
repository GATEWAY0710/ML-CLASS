# Long Short-Term Memory (LSTM) — Class Notes

---

## Table of Contents
1. [What is an LSTM?](#1-what-is-an-lstm)
2. [The Vanishing Gradient Problem](#2-the-vanishing-gradient-problem)
3. [The Cell State — A Memory Highway](#3-the-cell-state--a-memory-highway)
4. [The Three Gates](#4-the-three-gates)
5. [How Gates Work (The Math)](#5-how-gates-work-the-math)
6. [Step-by-Step Example](#6-step-by-step-example)
7. [LSTM vs RNN Comparison](#7-lstm-vs-rnn-comparison)
8. [When to Use Which](#8-when-to-use-which)
9. [In Code: LSTM vs RNN](#9-in-code-lstm-vs-rnn)
10. [Key Concepts Quick Reference](#10-key-concepts-quick-reference)
11. [Before You Run the Code](#11-before-you-run-the-code)

---

## 1. What is an LSTM?

A **Long Short-Term Memory (LSTM)** network is an improved version of a vanilla RNN. It was invented in 1997 specifically to solve the problem of **forgetting information in long sequences**.

In the RNN section, we learned that an RNN reads sequences one token at a time, maintaining a hidden state as memory. This works great for short sequences (5-20 tokens), but fails for longer ones (50-100+ tokens).

An LSTM fixes this by adding:
1. A **cell state** — a separate memory highway that carries information across time steps
2. **Three gates** — mechanisms that control what information to keep, add, or output

The result: LSTMs can remember important information from hundreds of time steps ago, making them much better at processing long text, long time series, and any sequence where early information matters.

---

## 2. The Vanishing Gradient Problem

To understand why LSTM was invented, you need to understand the problem it solves.

### How RNNs learn

During training, an RNN uses **backpropagation through time (BPTT)** — the gradient (error signal) flows **backward** from the loss to every time step. The RNN uses this gradient to update its weights.

### What goes wrong

At each time step going backward, the gradient is **multiplied** by the same weight matrices. If those multiplications produce numbers smaller than 1, the gradient shrinks:

```
gradient at step 50 = original_gradient × (small_number)^50 ≈ 0
```

After 50 time steps, the gradient is essentially zero. The RNN **cannot learn** from tokens it saw 50+ steps ago.

### A concrete example

Imagine the RNN reads this sentence:

> "The cat, which had been sitting on the warm windowsill all afternoon while the rain gently tapped against the glass, **was** now purring."

To predict "was", the RNN needs to remember "cat" from 20+ tokens ago. A vanilla RNN struggles with this — by the time it reaches "was", the memory of "cat" has been overwritten by all the intervening words.

An LSTM, with its cell state, can carry the information "cat" all the way through to "was" without it degrading.

### The name

"Long Short-Term Memory" is a bit confusing, but it means exactly what it sounds like:
- **Short-term memory**: the hidden state (like RNN) — remembers recent tokens
- **Long-term memory**: the cell state (new!) — remembers important tokens from far back

---

## 3. The Cell State — A Memory Highway

The cell state is the key innovation of LSTM. Think of it as a **conveyor belt** running alongside the sequence:

```
Time step:    1       2       3       4       5
              |       |       |       |       |
Cell state:  c_1 --> c_2 --> c_3 --> c_4 --> c_5
              |       |       |       |       |
            (info from step 1 can reach step 5 with minimal change)
```

In a vanilla RNN, the hidden state is **completely recomputed** at every step:

```
h_t = tanh(W * [h_{t-1}, x_t] + b)
```

The old hidden state is mixed with the new input using a squashing function (tanh), which **shrinks everything toward zero**. After many steps, information from early tokens is gone.

In an LSTM, the cell state is updated by **adding and scaling** — not by squashing:

```
c_t = f * c_{t-1} + i * c_tilde
```

If the forget gate `f` is close to 1 and the input gate `i` is close to 0, the cell state passes through **almost unchanged**:

```
c_t ≈ 1.0 * c_{t-1} + 0.0 * c_tilde = c_{t-1}
```

This is how information survives across hundreds of time steps — the cell state is a highway where information can flow with minimal friction.

---

## 4. The Three Gates

At each time step, the LSTM decides three things:

### Gate 1: Forget Gate — "What should I throw away?"

The forget gate looks at the previous hidden state `h_{t-1}` and the new input `x_t`, and outputs a number between 0 and 1 for **each element** of the cell state:

- **0** = completely forget this piece of memory
- **1** = keep this piece of memory entirely

Example: Reading "Alice went to the store and bought a cat. She named it Whiskers."
- When we reach "Whiskers", the forget gate might close (output ~0) for the information about "went to the store" — it is no longer relevant.
- But it stays open (output ~1) for "bought a cat" — because "it" in the next sentence refers to the cat.

### Gate 2: Input Gate — "What new information should I store?"

The input gate decides what **new** information to write into the cell state. It has two parts:

1. A sigmoid gate that decides **which values** to update (0 = don't update, 1 = update)
2. A tanh layer that creates **candidate values** to potentially add

Example: When we read the word "Whiskers", the input gate stores the cat's name in the cell state — it will be important for resolving pronouns later.

### Gate 3: Output Gate — "What should I output right now?"

The output gate decides what part of the cell state to expose as the **hidden state** `h_t` — the output for this time step.

The cell state might contain lots of information (the cat's name, the setting, the weather), but the output gate selectively reveals only what is relevant for the current prediction.

Example: After reading "She named it", the output gate releases the information about the cat's name from the cell state, helping predict "Whiskers" as the next token.

---

## 5. How Gates Work (The Math)

At each time step `t`, given the previous hidden state `h_{t-1}` and the new input `x_t`:

### Step 1: Forget Gate

```
f = sigmoid(W_f · [h_{t-1}, x_t] + b_f)
```

- `sigmoid` outputs values between 0 and 1
- `W_f` and `b_f` are learned weights
- Result: a vector of values between 0 and 1 (one per cell state element)

### Step 2: Input Gate + Candidate

```
i = sigmoid(W_i · [h_{t-1}, x_t] + b_i)         # which values to update
c_tilde = tanh(W_c · [h_{t-1}, x_t] + b_c)       # candidate new values
```

- `i` decides which positions get new information
- `c_tilde` creates the actual new values (between -1 and 1)

### Step 3: Update Cell State

```
c_t = f ⊙ c_{t-1} + i ⊙ c_tilde
```

- `⊙` means element-wise multiplication (each element of f multiplied by corresponding element of c_{t-1})
- Old memory is scaled by forget gate, new info is scaled by input gate
- This is the key equation — this is how long-term memory works

### Step 4: Output Gate

```
o = sigmoid(W_o · [h_{t-1}, x_t] + b_o)
h_t = o ⊙ tanh(c_t)
```

- `o` decides what to expose
- `tanh(c_t)` normalizes the cell state to between -1 and 1
- The result `h_t` is both the output and the hidden state passed to the next step

### Summary diagram

```
                    ┌─────────────────────────────────────────┐
                    │              CELL STATE (c_t)           │
                    │   ═══════════════════════════════════   │
   c_{t-1} ═══════►│  × f  ────────────►  +  ──────────────► │═══► c_t
                    │       (forget)         │  (update)      │
                    │                         ▲                │
                    │                         i × c_tilde     │
                    │                        (new info)       │
                    └─────────────────────────────────────────┘
                                         │
                                    h_t = o × tanh(c_t)
                                         │
                                         ▼
                                      OUTPUT
```

---

## 6. Step-by-Step Example

Let us trace an LSTM processing the text "the cat s" (predicting the next character).

**Vocabulary**: `{' ':0, 'a':1, 'c':2, 'e':3, 'h':4, 's':5, 't':6}`

### Step 1: Read 't' (token 6)
- Cell state starts as all zeros: `c_0 = [0, 0, 0, ...]`
- Forget gate: mostly open (nothing to forget yet)
- Input gate: stores information about 't'
- Cell state: `c_1 = [0.1, 0.3, -0.2, ...]` (now contains "t")
- Hidden state: `h_1 = [0.05, 0.15, -0.1, ...]`

### Step 2: Read 'h' (token 4)
- Forget gate: keeps the 't' information
- Input gate: adds 'h' information
- Cell state: `c_2 = [0.2, 0.5, 0.1, ...]` (now contains "th")
- Hidden state: `h_2 = [0.1, 0.25, 0.05, ...]`

### Step 3: Read 'e' (token 3)
- Cell state now contains "the"
- The forget gate keeps all relevant info from "th"

### Steps 4-6: Read ' ', 'c', 'a'
- Cell state accumulates "the ca"
- Early information about "the" is STILL in the cell state (forget gate kept it open)

### Step 7: Read 't' (token 6) — predict next
- Cell state now contains "the cat"
- Output gate releases relevant info
- Linear layer produces logits for next token
- Model predicts ' ' (space) with high confidence → "the cat " ✓

**Key observation**: The 't' from step 1 is still influencing the prediction at step 7, because the cell state preserved it. A vanilla RNN would have largely forgotten it by now.

---

## 7. LSTM vs RNN Comparison

| Feature | Vanilla RNN | LSTM |
|---------|-------------|------|
| **Memory** | Hidden state only | Hidden state + Cell state |
| **Gates** | None | 3 gates (forget, input, output) |
| **Long-term memory** | Poor (vanishing gradients) | Excellent (cell state highway) |
| **Parameters** | Fewer | ~4x more (3 extra weight matrices) |
| **Training speed** | Faster per epoch | Slower per epoch |
| **Short sequences (< 20 tokens)** | Good enough | Overkill |
| **Long sequences (20+ tokens)** | Struggles | Much better |
| **Code change** | `nn.RNN(...)` | `nn.LSTM(...)` |
| **Returns** | `out, h_n` | `out, (h_n, c_n)` |

### The tradeoff

LSTMs have about **4 times more parameters** than vanilla RNNs (because of the three gates). This means:
- Each training step is slower
- But the model learns faster (needs fewer epochs)
- And it produces better results on longer sequences

For short sequences (like our dummy character patterns), the difference is small. For longer sequences (like Alice in Wonderland), LSTM is significantly better.

---

## 8. When to Use Which

| Scenario | Recommendation |
|----------|---------------|
| Very short sequences (< 10 tokens) | Vanilla RNN is fine |
| Medium sequences (10-50 tokens) | LSTM is better |
| Long sequences (50+ tokens) | LSTM is much better |
| Very long sequences (1000+ tokens) | Consider Transformers |
| Real-time / low-latency requirements | RNN (faster inference) |
| Maximum accuracy | LSTM or Transformer |
| Learning / teaching | LSTM is the natural next step after RNN |

---

## 9. In Code: LSTM vs RNN

The only code change is swapping one line in the model definition:

### RNN
```python
self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
# ...
out, h_n = self.rnn(embedded)
```

### LSTM
```python
self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
# ...
out, (h_n, c_n) = self.lstm(embedded)
```

That is it. Everything else — embedding, linear layer, training loop, generation — stays exactly the same.

The LSTM returns `c_n` (cell state) in addition to `h_n` (hidden state), but we do not use `c_n` for prediction — it is used internally by the LSTM gates.

---

## 10. Key Concepts Quick Reference

| Concept | Definition | In our code |
|---------|-----------|-------------|
| **Vanishing Gradient** | Gradients shrink to zero over long sequences, preventing learning | The problem LSTM solves |
| **Cell State** | A separate memory highway that carries information across time steps | `c_n` in the LSTM output |
| **Forget Gate** | Decides what old information to discard from the cell state | Part of `nn.LSTM` internals |
| **Input Gate** | Decides what new information to store in the cell state | Part of `nn.LSTM` internals |
| **Output Gate** | Decides what to expose from the cell state as the hidden state | Part of `nn.LSTM` internals |
| **Gate (general)** | A sigmoid-activated layer that outputs 0-1, acting as a soft on/off switch | `sigmoid(W · [h, x] + b)` |
| **Sigmoid** | Function that outputs values between 0 and 1 | Used in all three gates |
| **Tanh** | Function that outputs values between -1 and 1 | Used for candidate values and output normalization |
| **Hidden State (h_n)** | Short-term memory — what the model "outputs" at each step | `h_n[-1]` used for prediction |
| **LSTM vs RNN** | LSTM has gates + cell state; RNN has neither | `nn.LSTM` vs `nn.RNN` |

---

## 11. Before You Run the Code

### Prerequisites

Same as RNN:
```bash
pip install torch
```

### Running the scripts (in order)

Each script mirrors the RNN section exactly — same datasets, same tasks, same seeds. The only difference is `nn.LSTM` instead of `nn.RNN`. This makes it easy to compare the two.

**Step 1: `run_pytorch_dummy.py`**
- Same 4 character patterns as RNN
- Compare loss curves: LSTM should converge faster

**Step 2: `run_pytorch_csv.py`**
- Same 500 animal sentences
- Compare generated text quality

**Step 3: `run_pytorch_real.py`**
- Same Alice in Wonderland Chapter 1
- LSTM should produce more coherent text on longer sequences

**Step 4: `run_pytorch_real_text.py`**
- Same full novel
- Larger model, more training
- Best demonstration of LSTM's advantage over RNN

### What to compare

Run the same script in both `RNN/` and `LSTM/` and compare:
1. **Final loss**: LSTM should be lower
2. **Generated text quality**: LSTM should be more coherent, especially on longer outputs
3. **Training time**: LSTM is slower per epoch but may reach good results in fewer epochs

---

## Summary

LSTM solves the vanishing gradient problem that plagues vanilla RNNs by adding:
- A **cell state** (memory highway) that carries information across time steps
- Three **gates** (forget, input, output) that control what to keep, add, and expose

The result: LSTMs can remember important information from far back in a sequence, making them much better at processing long text, long time series, and any task where early information matters.

The code change is minimal (`nn.RNN` → `nn.LSTM`), but the improvement in learning capability is significant.

---

*These notes accompany the LSTM scripts in `deep_learning/LSTM/`. Read the notes first, then run the scripts in order to see every concept in action.*
