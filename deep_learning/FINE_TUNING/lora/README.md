# LoRA (Low-Rank Adaptation) — Class Notes

---

## Table of Contents
1. [What is LoRA?](#1-what-is-lora)
2. [The Problem with Full Fine-Tuning](#2-the-problem-with-full-fine-tuning)
3. [The Key Insight: Low-Rank Updates](#3-the-key-insight-low-rank-updates)
4. [How LoRA Works](#4-how-lora-works)
5. [The Math](#5-the-math)
6. [Rank (r) and Alpha](#6-rank-r-and-alpha)
7. [Which Layers to Apply LoRA To](#7-which-layers-to-apply-lora-to)
8. [Merging LoRA Weights](#8-merging-lora-weights)
9. [Memory Savings](#9-memory-savings)
10. [LoRA vs Other Approaches](#10-lora-vs-other-approaches)
11. [Key Concepts Quick Reference](#11-key-concepts-quick-reference)
12. [Before You Run the Code](#12-before-you-run-the-code)

---

## 1. What is LoRA?

**LoRA (Low-Rank Adaptation)** is a technique for fine-tuning large models by training only a tiny fraction of the parameters.

Instead of updating all weights in a large model (expensive), LoRA:
1. **Freezes** the entire base model
2. **Injects** small trainable matrices alongside the frozen weights
3. **Trains** only those small matrices

The result: you can fine-tune a 7-billion-parameter model while only training ~0.1% of its parameters.

---

## 2. The Problem with Full Fine-Tuning

Fine-tuning a large model requires storing:

| What | Memory (for 7B model) |
|------|----------------------|
| Model weights (32-bit) | ~28 GB |
| Gradients | ~28 GB |
| Optimizer state (Adam) | ~56 GB |
| **Total** | **~112 GB** |

A consumer GPU has 8-24 GB. Full fine-tuning of large models is impossible on consumer hardware.

Even for a small model like GPT-2 (124M params), full fine-tuning needs ~2GB+ just for gradients and optimizer state.

---

## 3. The Key Insight: Low-Rank Updates

When you fine-tune a model, the **change** in weights (delta W) is small. Research (Hu et al., 2021) showed that these weight updates have a **low-rank structure** — they can be approximated by the product of two small matrices.

### What is rank?

The **rank** of a matrix is the number of independent directions it spans. A full weight matrix W (shape d x d) has rank up to d. But the UPDATE delta W during fine-tuning typically has much lower rank — it only changes the model in a few key directions.

### The implication

Instead of learning a full d x d update matrix (d² parameters), we can learn two small matrices whose product approximates it:

```
delta_W ≈ B · A
```

Where:
- A is (r x d) — r rows, d columns
- B is (d x r) — d rows, r columns
- r is small (e.g., 8)

The product B·A has shape (d x d) but only contains 2·d·r parameters.

---

## 4. How LoRA Works

### Before LoRA

```
Input x
  ↓
h = W · x        (W is the frozen weight matrix)
  ↓
Output h
```

### With LoRA

```
Input x
  ↓
h = W · x + (B · A) · x
  ↓
Output h
```

- **W** is frozen (never updated)
- **A** and **B** are trainable (small matrices)
- The LoRA path adds a small learned adjustment

### Initialization

- **A** is initialized with small random values
- **B** is initialized to **zero**

Why does B start at zero? So that initially, `B·A = 0`, meaning LoRA has **no effect** — the model behaves exactly like the pre-trained model. As training progresses, B and A learn the adjustments.

---

## 5. The Math

### Original forward pass

```
h = W · x
```

### LoRA forward pass

```
h = W · x + (alpha / r) * (B · A) · x
```

### Weight update

After training, the effective weight matrix is:

```
W_new = W + (alpha / r) * (B · A)
```

### Parameter count example

For a weight matrix of shape (1024, 1024) with rank r=8:

| | Parameters |
|--|-----------|
| Original W | 1024 × 1024 = 1,048,576 |
| LoRA A (8 × 1024) | 8,192 |
| LoRA B (1024 × 8) | 8,192 |
| **Total trainable** | **16,384 (1.5%)** |

---

## 6. Rank (r) and Alpha

### Rank (r)

The size of the small matrices. Controls how much capacity LoRA has to adapt.

| r | Capacity | Parameters | Typical use |
|---|----------|-----------|-------------|
| 4 | Low | Fewest | Simple tasks, small datasets |
| 8 | Medium | Moderate | General purpose (default) |
| 16 | High | More | Complex tasks, larger datasets |
| 32 | Very high | Many | Very different task from original |

Higher r = more adaptation capacity, but more parameters and more memory.

### Alpha

A scaling factor that controls the strength of the LoRA adjustment.

```
lora_output = (alpha / r) * (B · A) · x
```

- Higher alpha = stronger adaptation
- Typical values: 16, 32
- The ratio alpha/r matters more than the absolute values

---

## 7. Which Layers to Apply LoRA To

LoRA is typically applied to the **attention layers** of a transformer:

- Query projection (W_q)
- Key projection (W_k)
- Value projection (W_v)
- Output projection (W_o)

The feed-forward layers are usually left frozen (they contain less task-specific information).

### In the `peft` library

```python
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    target_modules=["q_attn", "c_attn", "c_proj"],
    lora_dropout=0.1,
)
```

---

## 8. Merging LoRA Weights

After training, we can **merge** the LoRA weights into the base model:

```
W_new = W + (alpha / r) * (B · A)
```

### Why merge?

- After merging, the model runs at **full speed** (no extra computation)
- The LoRA matrices can be discarded
- The result is a single weight matrix

### In code

```python
# After training
merged_weight = base_weight + (alpha / r) * (B @ A)
```

### LoRA adapters are portable

The LoRA matrices (A and B) are tiny (a few MB). You can:
1. Train LoRA on one task
2. Save just the LoRA matrices
3. Share them (a few MB instead of GB)
4. Apply them to the base model later

This is how Hugging Face shares fine-tuned models — the base model is downloaded once, and only the small LoRA adapters are shared.

---

## 9. Memory Savings

| Approach | Trainable params | Memory for gradients/optimizer |
|----------|-----------------|-------------------------------|
| Full fine-tuning | 100% | ~4× model size |
| Feature extraction | ~1% | Tiny |
| **LoRA** | **~0.1%** | **Tiny** |

For a 7B model:
- Full fine-tuning: ~112 GB (impossible on consumer GPU)
- LoRA: ~28 GB for the frozen model + tiny for LoRA (fits on 32GB GPU)

---

## 10. LoRA vs Other Approaches

| Approach | Trainable params | Memory | Quality | Speed |
|----------|-----------------|--------|---------|-------|
| Full fine-tuning | 100% | Very high | Highest | Slow |
| Feature extraction | ~1% | Low | Medium | Fast |
| **LoRA** | **~0.1%** | **Medium** | **High** | **Medium** |
| QLoRA (next section) | ~0.1% | Low | High | Medium |

LoRA achieves near-full-fine-tuning quality while training only 0.1% of parameters.

---

## 11. Key Concepts Quick Reference

| Concept | Definition | In code |
|---------|-----------|---------|
| **LoRA** | Low-Rank Adaptation — train small matrices instead of full weights | `peft.LoraConfig` |
| **Rank (r)** | Size of the small LoRA matrices | `r=8` |
| **Alpha** | Scaling factor for LoRA adjustment | `lora_alpha=16` |
| **A matrix** | Small trainable matrix (r x d) | Part of LoRA |
| **B matrix** | Small trainable matrix (d x r), starts at zero | Part of LoRA |
| **Base model** | The frozen pre-trained model | `AutoModelForCausalLM.from_pretrained(...)` |
| **Adapter** | The small trainable LoRA matrices | `get_peft_model(...)` |
| **Merging** | Combining LoRA weights into the base model | `W_new = W + BA` |
| **Target modules** | Which layers get LoRA applied | `target_modules=[...]` |
| **PEFT** | Parameter-Efficient Fine-Tuning (the library) | `from peft import ...` |

---

## 12. Before You Run the Code

### Prerequisites

```bash
pip install torch transformers peft datasets accelerate
```

### What the script does

`run_lora_text.py`:
1. Downloads `distilgpt2` (~82M params) from Hugging Face
2. Applies LoRA (rank=8, alpha=16) to the attention layers
3. Shows that only ~0.1% of parameters are trainable
4. Generates text BEFORE fine-tuning (baseline)
5. Fine-tunes on a small pirate-style text corpus
6. Generates text AFTER fine-tuning
7. Compares the two — the model should now generate pirate-style text

### What to look for

1. **Parameter counts**: total vs trainable (should be ~0.1%)
2. **Baseline vs fine-tuned**: the model should change style after fine-tuning
3. **Loss decreasing**: the model is learning the pirate style
4. **First download**: takes a few minutes, then caches locally

---

*These notes accompany the LoRA scripts in `deep_learning/FINE_TUNING/lora/`.*
