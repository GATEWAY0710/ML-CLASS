# Recurrent Neural Networks (RNNs) — Class Notes

---

## Table of Contents
1. [What is an RNN?](#1-what-is-an-rnn)
2. [What is a Sequence?](#2-what-is-a-sequence)
3. [Tokenization](#3-tokenization)
4. [Embeddings](#4-embeddings)
5. [The RNN Cell — How It Works](#5-the-rnn-cell--how-it-works)
6. [Unrolling Through Time](#6-unrolling-through-time)
7. [Next-Token Prediction](#7-next-token-prediction)
8. [Training an RNN](#8-training-an-rnn)
9. [Text Generation (Autoregressive Generation)](#9-text-generation-autoregressive-generation)
10. [Temperature — Controlling Creativity](#10-temperature--controlling-creativity)
11. [Key Concepts Quick Reference](#11-key-concepts-quick-reference)
12. [Before You Run the Code](#12-before-you-run-the-code)

---

## 1. What is an RNN?

A **Recurrent Neural Network (RNN)** is a type of neural network designed to process **sequences** — ordered lists of data where the **order matters**.

We have already learned two types of neural networks:
- **MLPs (Multi-Layer Perceptrons)**: Neurons are arranged in rows. Every neuron talks to every neuron in the next row. Great for tabular data (spreadsheets, tables of numbers).
- **CNNs (Convolutional Neural Networks)**: Small pattern detectors slide over images looking for edges, curves, and shapes. Great for pictures.

Neither of these naturally understands **order**. Consider these two sentences:

> "The cat ate the dog."
> "The dog ate the cat."

They contain the exact same words, but mean completely different things. An MLP or CNN processing these sentences as a bag of words would see them as identical. An RNN, however, reads words **one at a time from left to right**, keeping a running summary of everything it has read. By the time it reaches the last word, it "remembers" the earlier words, so it knows WHO ate WHOM.

This is what makes RNNs special: **they process sequences in order and maintain memory of what they have seen.**

---

## 2. What is a Sequence?

A **sequence** is any data where the **order of elements matters**.

Examples of sequences:
| Domain | Sequence | Why order matters |
|--------|----------|-------------------|
| **Text** | `['t', 'h', 'e', ' ', 'c', 'a', 't']` | "the cat" ≠ "cat the" |
| **Time series** | `[22.1, 22.3, 22.5, 22.8]` (temperatures) | Monday's temp followed by Tuesday's tells a story |
| **Music** | `[C4, E4, G4]` (a chord) vs `[G4, E4, C4]` | Same notes, different feel |
| **DNA** | `['A', 'T', 'G', 'C', 'A', 'G']` | Gene function depends on base order |

An RNN can learn patterns in ANY of these sequences. In this course, we focus on **text** — the most intuitive and visible example.

---

## 3. Tokenization

Before an RNN can read text, we must convert it into numbers. Computers do not understand letters — they understand numbers. **Tokenization** is the process of breaking text into numbered pieces.

### Step 1: Collect all unique characters

Take a small text:
```
"the cat sat"
```

The unique characters are: `[' ', 'a', 'c', 'e', 'h', 's', 't']`

### Step 2: Assign each character a unique integer ID

```
' ' -> 0
'a' -> 1
'c' -> 2
'e' -> 3
'h' -> 4
's' -> 5
't' -> 6
```

This mapping is called the **vocabulary**. Every unique token gets a unique integer.

### Step 3: Convert text to a sequence of integers

```
"the cat" -> [6, 4, 3, 0, 2, 1, 6]
```

Now the RNN can process it!

### Character-level vs Word-level tokenization

There are two main approaches:

**Character-level** (what our scripts use):
- Tokens are individual characters: `'a'`, `'b'`, `' '`, `'.'`
- Vocabulary is small (26 letters + digits + punctuation ≈ 40-70 tokens)
- Sequences are longer ("hello" = 5 tokens)
- Pros: no unknown words, simple
- Cons: sequences are long, must learn spelling from scratch

**Word-level**:
- Tokens are whole words: `"the"`, `"cat"`, `"sat"`
- Vocabulary is large (10,000+ tokens)
- Sequences are shorter ("the cat sat" = 3 tokens)
- Pros: shorter sequences, faster
- Cons: unknown words not in vocabulary, large embedding table

For learning purposes, character-level is simpler and lets us see exactly what the model does at every step.

### Encoding and Decoding

- **Encoding**: text -> integers. Example: `"cat"` -> `[2, 1, 6]`
- **Decoding**: integers -> text. Example: `[2, 1, 6]` -> `"cat"`

Our scripts build the vocabulary from the training text, then use `char_to_idx` (encode) and `idx_to_char` (decode) dictionaries.

---

## 4. Embeddings

After tokenization, each token is an integer like `4`. But integers are arbitrary labels — the number 4 does not "know" that it represents the letter 'h'. The RNN cannot learn meaningful patterns from bare integers.

**Embeddings** solve this by converting each integer into a **dense vector** — a list of several numbers (e.g., 64 numbers) that are learned during training.

### What an embedding looks like

```
Integer 4 ('h') might become: [0.12, -0.54, 0.33, 0.87, ..., -0.21]  (64 numbers)
Integer 3 ('e') might become: [0.15, -0.51, 0.29, 0.82, ..., -0.18]  (64 numbers)
Integer 0 (' ') might become: [-0.88, 0.72, -0.10, 0.05, ...,  0.44]  (64 numbers)
```

### What embeddings learn

During training, the embedding vectors shift so that:
- Tokens used in **similar contexts** end up **close together** in vector space
- Tokens used in **different contexts** end up **far apart**

For example, in a large text corpus:
- `'h'` and `'l'` might end up relatively close (both common in English)
- `'q'` and `' '` (space) might also be close (both often precede words)
- `'z'` and `'x'` might be far from common letters

### Why not just use one-hot vectors?

A one-hot vector for token 4 in a vocabulary of 7 would be:
```
[0, 0, 0, 0, 1, 0, 0]
```
This is 7 numbers, mostly zeros. It wastes memory and has no information about relationships. An embedding compresses this into 64 numbers that **learn relationships** during training.

### In PyTorch

```python
nn.Embedding(vocab_size=7, embedding_dim=64)
```
Input: integer `4`
Output: a vector of 64 learned numbers

---

## 5. The RNN Cell — How It Works

The RNN cell is the core building block. It reads one token at a time and updates its **hidden state** — a vector that acts as the network's memory.

### The hidden state

The hidden state is a vector (e.g., 128 numbers) that starts as all zeros. At each time step, the RNN cell **reads one token** and **updates the hidden state**. The new hidden state is a combination of:
1. What it saw before (the old hidden state)
2. What it just read (the new token)

### The math

At each time step `t`:

```
h_t = tanh(W_hh * h_{t-1}  +  W_xh * x_t  +  b)
```

Where:
- `h_t` = new hidden state (the updated memory)
- `h_{t-1}` = old hidden state (what the RNN remembered before)
- `x_t` = the embedded vector for the current token
- `W_hh` = weights that transform the old memory
- `W_xh` = weights that transform the new input
- `b` = bias vector
- `tanh` = activation function (squashes values between -1 and 1)

### Walkthrough example

Suppose we are processing the text `"cat"` with vocabulary `{'c':0, 'a':1, 't':2}`:

**Step 1 — Token 'c' (ID=0):**
- Hidden state before: `h_0 = [0, 0, 0, ...]` (all zeros)
- Embed token 0: `x_0 = [0.1, -0.5, 0.3, ...]` (embedding vector)
- Compute: `h_1 = tanh(W_hh * [0,0,...] + W_xh * [0.1, -0.5, ...] + b)`
- Hidden state after: `h_1 = [0.2, -0.1, 0.7, ...]` (now contains info about 'c')

**Step 2 — Token 'a' (ID=1):**
- Embed token 1: `x_1 = [0.4, 0.2, -0.1, ...]`
- Compute: `h_2 = tanh(W_hh * h_1 + W_xh * x_1 + b)`
- Hidden state after: `h_2 = [0.5, 0.3, 0.1, ...]` (now contains info about "ca")

**Step 3 — Token 't' (ID=2):**
- Embed token 2: `x_2 = [-0.2, 0.6, 0.4, ...]`
- Compute: `h_3 = tanh(W_hh * h_2 + W_xh * x_2 + b)`
- Hidden state after: `h_3 = [0.8, -0.2, 0.6, ...]` (now contains info about "cat")

After reading all 3 tokens, `h_3` is the RNN's **summary of the entire input**. It has "absorbed" the meaning of the whole sequence "cat".

### The key insight

The hidden state at step `t` is influenced by EVERY token from step 1 to step `t`. This is how the RNN "remembers" — the current hidden state is a function of ALL previous inputs, not just the last one.

---

## 6. Unrolling Through Time

When we process a sequence, the RNN cell is applied **repeatedly** — once for each token. We say the RNN is "unrolled" through time.

```
Input:     'c'       'a'       't'       [predict next]
           |         |         |         |
Embed:    [x_0]     [x_1]     [x_2]
           |         |         |         |
RNN Cell:  h_0 ->   h_1 ->   h_2 ->   h_3
           |         |         |         |
Output:              ?         ?       logits
                     (unused)  (unused)  (used for prediction)
```

Key points:
- **h_0** is always zeros (the RNN starts with no memory)
- **h_3** (the final hidden state) is the summary of the entire sequence
- We use **h_3** to make the prediction (what comes next)
- The intermediate hidden states (h_1, h_2) are used internally but discarded for prediction

### In PyTorch

```python
self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
# ...
out, h_n = self.rnn(embedded)
# out contains ALL hidden states: shape (batch, seq_len, hidden_dim)
# h_n contains ONLY the final hidden state: shape (1, batch, hidden_dim)
last_hidden = h_n[-1]  # take the final hidden state
```

---

## 7. Next-Token Prediction

The RNN's task is: **given a sequence of tokens, predict what comes next.**

### How prediction works

1. Process the input sequence through the RNN to get the final hidden state `h_last`
2. Feed `h_last` through a **linear layer** that maps from `hidden_dim` to `vocab_size`
3. This produces **logits** — raw scores for every token in the vocabulary
4. Apply **softmax** to convert logits to probabilities
5. The token with the **highest probability** is the model's prediction

```
h_last (128 numbers) --> Linear Layer --> logits (vocab_size numbers) --> softmax --> probabilities
```

### Example

After reading `"the cat "` (7 tokens), the RNN's hidden state goes through the linear layer to produce:

```
Token:    'a'    'b'    'c'    ...   's'    ...   'w'    ...
Logit:    3.2    0.5    1.1    ...   5.8    ...   0.3    ...
Prob:     0.12   0.01   0.02   ...   0.61   ...   0.01   ...
```

The model predicts `'s'` with 61% confidence — so the continuation would be `"the cat s"` (likely heading toward "sat" or "swam").

### The loss function

During training, we compare the model's prediction to the **actual next token** using **cross-entropy loss**:
- If the actual next token is `'s'` and the model gave `'s'` a high probability → low loss (good)
- If the actual next token is `'s'` and the model gave `'a'` a high probability → high loss (bad)

The loss measures how wrong the model is. Training minimizes this loss.

---

## 8. Training an RNN

### Training loop (simplified)

```
For each epoch (training round):
    For each batch of sequences:
        1. Forward pass:  feed sequence through RNN, get predictions
        2. Compute loss:  compare predictions to actual next tokens
        3. Backward pass: calculate gradients (how to adjust weights)
        4. Update:        nudge weights to reduce loss
```

### What the model learns

After many epochs of training on a text corpus:
- The **embedding layer** learns which characters appear in similar contexts
- The **RNN cell** learns patterns: after "th", an 'e' is likely; after "q", a 'u' is likely
- The **linear layer** learns to map the final hidden state to the right next-token prediction

### Training metrics

- **Loss**: starts high (random predictions), decreases as the model learns
- **Perplexity** (optional): `e^loss` — roughly, how many equally-likely tokens the model is choosing between. Perplexity of 1 = perfect prediction; perplexity of vocab_size = random guessing

---

## 9. Text Generation (Autoregressive Generation)

Once trained, the RNN can **generate text** one token at a time. This is called **autoregressive generation** because each prediction depends on all previous outputs.

### The generation loop

```
1. Start with a seed:            "hel"
2. Feed seed through RNN,        RNN predicts "l"
3. Append prediction:            "hell"
4. Feed "hell" through RNN,      RNN predicts "o"
5. Append prediction:            "hello"
6. Feed "hello" through RNN,     RNN predicts " "
7. Append prediction:            "hello "
8. Keep going...
```

Each prediction is **conditioned on everything before it**. The RNN does not "plan ahead" — it only knows what it has already read. This is why generated text sometimes goes off track: a small error at step 5 changes what the model sees at step 6, which changes step 7, and so on (errors compound).

### In code

```python
def generate(self, start_tokens, max_new_tokens):
    tokens = list(start_tokens)
    for _ in range(max_new_tokens):
        x = torch.tensor([tokens])          # current sequence
        logits = self.forward(x)             # predict next token
        next_token = sample(logits)          # pick one token
        tokens.append(next_token)            # add to sequence
    return tokens
```

This is exactly how GPT and other large language models generate text — just with billions more parameters.

---

## 10. Temperature — Controlling Creativity

When generating text, we can control how "creative" or "conservative" the model is using a parameter called **temperature**.

### How it works

After the model produces logits (raw scores for each token), we divide them by the temperature before applying softmax:

```
probabilities = softmax(logits / temperature)
```

| Temperature | Effect | Result |
|-------------|--------|--------|
| **0.1 - 0.3** | Very focused | Almost always picks the most likely token. Text is repetitive but correct. |
| **0.5 - 0.8** | Balanced | Mix of likely and slightly unexpected tokens. Reads naturally. |
| **1.0** | Neutral | Samples from the model's true probability distribution. |
| **1.2 - 2.0** | Creative/Wild | Picks unlikely tokens more often. Text is surprising but may be nonsensical. |

### Example

Given the seed `"the cat s"`, the model's probabilities might be:
```
's' -> 0.60
'a' -> 0.25
'h' -> 0.10
其他 -> 0.05
```

- **Temperature 0.2**: picks `'s'` (highest probability) almost every time → `"the cat sat the cat sat..."`
- **Temperature 0.7**: usually picks `'s'`, sometimes `'a'` → `"the cat sat on the..."` or `"the cat swam in..."`
- **Temperature 1.5**: might pick `'h'` → `"the cat sh..."` (unusual but possible)

### Why this matters

Temperature lets us control the trade-off between:
- **Coherence** (low temperature): text makes grammatical sense but is boring
- **Creativity** (high temperature): text is surprising but may be gibberish

---

## 11. Key Concepts Quick Reference

| Concept | Definition | In our code |
|---------|-----------|-------------|
| **Sequence** | Ordered list of elements where position matters | A string of characters: `"the cat"` |
| **Token** | One unit of a sequence (character, word, or subword) | A single character: `'t'` |
| **Tokenization** | Converting text into a sequence of token IDs | `"cat"` -> `[2, 1, 6]` |
| **Vocabulary** | The set of all unique tokens and their integer IDs | `{'c': 0, 'a': 1, 't': 2}` |
| **Encoding** | Converting text to integers | `"cat"` -> `[2, 1, 6]` |
| **Decoding** | Converting integers back to text | `[2, 1, 6]` -> `"cat"` |
| **Embedding** | Converting an integer token ID into a dense vector | `nn.Embedding(vocab_size, embed_dim)` |
| **Hidden State** | The RNN's memory — a vector updated at each time step | `h_n` in the RNN output |
| **Time Step** | One step in processing a sequence (one token) | Reading the 3rd character in a string |
| **Unrolling** | Applying the RNN cell repeatedly, once per time step | `out, h_n = self.rnn(embedded)` |
| **RNN Cell** | The basic unit that reads one token and updates hidden state | `nn.RNN(embed_dim, hidden_dim)` |
| **Next-Token Prediction** | Predicting what token comes after a sequence | Output of `self.fc(last_hidden)` |
| **Cross-Entropy Loss** | Measures how wrong the model's predictions are | `nn.CrossEntropyLoss()` |
| **Autoregressive Generation** | Generating text one token at a time, feeding each back as input | The `generate()` method |
| **Temperature** | Parameter controlling randomness in generation | `logits / temperature` before softmax |
| **Epoch** | One complete pass through the training data | One loop in `for epoch in range(...)` |
| **Batch** | A subset of training data processed at once | Groups of sequences processed together |
| **Seed** | The initial text given to start generation | `"alice"` in `model.generate(["alice"])` |

---

## 12. Before You Run the Code

### Prerequisites

Install PyTorch (if not already installed):
```bash
pip install torch
```

No other packages are needed beyond what was already installed (numpy, pandas, matplotlib, scikit-learn).

### Running the scripts (in order)

Each script builds on the previous one, from simplest to most complex:

**Step 1: `run_pytorch_dummy.py`**
- Hand-crafted character patterns: `"abcabc"`, `"xyzxyz"`, `"123123"`, `"helloworld"`
- Zero downloads, fully visible data
- Run this first to see exactly what the RNN does with every token

**Step 2: `run_pytorch_csv.py`**
- Auto-generates 500 short sentences about animals
- Saves to CSV, builds vocabulary from scratch
- Shows the full tokenization pipeline with real English-like text

**Step 3: `run_pytorch_real.py`**
- Downloads Chapter 1 of Alice in Wonderland (~15K characters)
- Character-level language model trained on real prose
- Generates text from seed strings at multiple temperatures

**Step 4: `run_pytorch_real_images.py`**
- Downloads the full Alice in Wonderland novel (~50K characters)
- Larger model (128 embed dim, 256 hidden dim)
- Generates longer, more coherent passages
- Shows conservative vs balanced vs wild generation

### What to look for when running

1. **The vocabulary**: how many unique characters exist, what they are
2. **Training examples**: the input→target pairs (see the sliding window in action)
3. **Loss decreasing**: watch the loss drop each epoch — the model is learning
4. **Generated text**: compare seeds to outputs — does the model learn patterns?
5. **Temperature differences**: same seed, different temperatures = different text

### Troubleshooting

- **"No module named torch"**: Run `pip install torch` before the scripts
- **Download fails**: The scripts have built-in fallback text if the internet is unavailable
- **Training is slow**: CPU training is fine for these small models. GPU is not required.

---

## Summary

RNNs read sequences one token at a time, maintaining a hidden state that accumulates context. After reading the full sequence, the hidden state is used to predict the next token. To generate text, we feed predictions back as inputs, creating new text one token at a time.

This is the foundation behind GPT, ChatGPT, and every modern language model — just scaled up to billions of parameters and trained on the entire internet.

---

*These notes accompany the RNN scripts in `deep_learning/RNN/`. Read the notes first, then run the scripts in order to see every concept in action.*
