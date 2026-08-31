# QLoRA (Quantized LoRA) — Class Notes

---

## Table of Contents
1. [What is QLoRA?](#1-what-is-qlora)
2. [The Problem: Memory for Large Models](#2-the-problem-memory-for-large-models)
3. [Quantization](#3-quantization)
4. [QLoRA = Quantization + LoRA](#4-qlora--quantization--lora)
5. [The BitsAndBytes Library](#5-the-bitsandbytes-library)
6. [Memory Savings](#6-memory-savings)
7. [QLoRA vs LoRA vs Full Fine-Tuning](#7-qlora-vs-lora-vs-full-fine-tuning)
8. [The PEFT Ecosystem](#8-the-peft-ecosystem)
9. [Key Concepts Quick Reference](#9-key-concepts-quick-reference)
10. [Before You Run the Code](#10-before-you-run-the-code)

---

## 1. What is QLoRA?

**QLoRA (Quantized LoRA)** combines two techniques:
1. **Quantization**: compress the base model to 4-bit precision
2. **LoRA**: train small adapters on top of the compressed model

This lets you fine-tune very large models (7B, 13B, 70B parameters) on a **single consumer GPU** — something that was previously impossible.

QLoRA was introduced in 2023 by Dettmers et al. and is the standard way to fine-tune large language models on consumer hardware.

---

## 2. The Problem: Memory for Large Models

A model's memory footprint depends on its precision:

| Precision | Bits per weight | 7B model size |
|-----------|----------------|---------------|
| FP32 (full) | 32 bits (4 bytes) | ~28 GB |
| FP16/BF16 | 16 bits (2 bytes) | ~14 GB |
| INT8 | 8 bits (1 byte) | ~7 GB |
| **NF4** | **4 bits (0.5 bytes)** | **~3.5 GB** |

A consumer GPU has 8-24 GB. Even loading a 7B model in FP16 uses 14 GB — leaving little room for gradients, optimizer state, and activations during fine-tuning.

---

## 3. Quantization

**Quantization** reduces the number of bits used to represent each weight.

### How it works

Instead of storing each weight as a 32-bit float, we store it as a small integer (4-bit = 0-15) plus a scaling factor.

```
Original weight: 0.7342  (32-bit float)
Quantized:       ~11      (4-bit integer, 0-15)
Scale:           0.0667   (how to map 11 back to ~0.7342)
```

### NF4 (NormalFloat4)

The QLoRA paper introduced **NF4** — a special 4-bit format designed for neural network weights. It distributes the 16 possible values optimally for the typical distribution of weights (which cluster near zero).

### Double Quantization

QLoRA also uses **double quantization**: the quantization constants themselves are quantized, saving additional memory.

---

## 4. QLoRA = Quantization + LoRA

```
Step 1: Load base model in 4-bit (quantized)
Step 2: Apply LoRA adapters (trainable, in higher precision)
Step 3: Fine-tune only the LoRA adapters
```

### Why this works

- The **base model** is stored in 4-bit (small memory footprint)
- The **LoRA adapters** are stored in FP16/FP32 (trainable, high precision)
- During forward/backward passes, the 4-bit weights are temporarily dequantized to FP16 for computation
- Only the LoRA adapters get gradients and updates

### The key insight

The 4-bit base model is "good enough" — it retains most of the pre-trained knowledge. The LoRA adapters learn the task-specific adjustments in full precision.

---

## 5. The BitsAndBytes Library

**BitsAndBytes** is the library that implements quantization for Hugging Face models.

### In code

```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,              # Load in 4-bit
    bnb_4bit_quant_type="nf4",      # NF4 quantization
    bnb_4bit_compute_dtype=torch.float16,  # Compute in FP16
    bnb_4bit_use_double_quant=True, # Double quantization
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
)
```

---

## 6. Memory Savings

| Approach | Model memory | Gradients/optimizer | Total (7B model) |
|----------|-------------|---------------------|------------------|
| Full fine-tuning (FP32) | 28 GB | 84 GB | ~112 GB |
| Full fine-tuning (FP16) | 14 GB | 42 GB | ~56 GB |
| LoRA (FP16) | 14 GB | tiny | ~14 GB |
| **QLoRA (4-bit)** | **3.5 GB** | **tiny** | **~4 GB** |

QLoRA can fine-tune a 7B model in ~4 GB of memory — fitting on a single consumer GPU.

---

## 7. QLoRA vs LoRA vs Full Fine-Tuning

| Approach | Base model precision | Trainable params | Memory | Quality |
|----------|---------------------|------------------|--------|---------|
| Full fine-tuning | FP32 | 100% | Very high | Highest |
| LoRA | FP16 | ~0.1% | Medium | High |
| **QLoRA** | **NF4 (4-bit)** | **~0.1%** | **Low** | **High** |

QLoRA achieves nearly the same quality as LoRA while using ~4x less memory for the base model.

### The tradeoff

QLoRA is slightly less accurate than LoRA (because the base model is quantized), but the memory savings make it possible to fine-tune much larger models.

---

## 8. The PEFT Ecosystem

**PEFT (Parameter-Efficient Fine-Tuning)** is the Hugging Face library that provides many parameter-efficient methods:

| Method | How it works | Trainable params |
|--------|-------------|------------------|
| **LoRA** | Low-rank matrices injected into weights | ~0.1% |
| **QLoRA** | LoRA + 4-bit quantization | ~0.1% |
| **Adapters** | Small adapter layers between transformer blocks | ~1% |
| **Prefix Tuning** | Learnable prefix vectors prepended to input | ~0.1% |
| **Prompt Tuning** | Learnable prompt vectors | ~0.01% |
| **IA3** | Scaling vectors for attention | ~0.01% |

All of these freeze the base model and train only a small set of parameters.

---

## 9. Key Concepts Quick Reference

| Concept | Definition | In code |
|---------|-----------|---------|
| **Quantization** | Reducing precision of weights (32-bit → 4-bit) | `BitsAndBytesConfig` |
| **NF4** | NormalFloat4 — a 4-bit format for neural weights | `bnb_4bit_quant_type="nf4"` |
| **Double Quantization** | Quantizing the quantization constants too | `bnb_4bit_use_double_quant=True` |
| **QLoRA** | Quantized LoRA — 4-bit base + LoRA adapters | `load_in_4bit=True` + `LoraConfig` |
| **Dequantization** | Temporarily converting 4-bit weights to FP16 for compute | Done automatically |
| **PEFT** | Parameter-Efficient Fine-Tuning (library) | `from peft import ...` |
| **device_map** | Where to place the model (GPU/CPU) | `device_map="auto"` |

---

## 10. Before You Run the Code

### Prerequisites

```bash
pip install torch transformers peft datasets accelerate bitsandbytes
```

### What the script does

`run_qlora_text.py`:
1. Downloads `facebook/opt-125m` (~125M params) from Hugging Face
2. Loads it in **4-bit** (NF4 quantization)
3. Applies LoRA on top
4. Shows that only ~0.1% of parameters are trainable
5. Generates text BEFORE fine-tuning (baseline)
6. Fine-tunes on the same pirate-style text as the LoRA script
7. Generates text AFTER fine-tuning
8. Compares with the LoRA script results

### Comparing LoRA vs QLoRA

Run both `lora/run_lora_text.py` and `qlora/run_qlora_text.py`:
- Same dataset, same LoRA config
- Different base models (distilgpt2 vs opt-125m)
- Different precision (FP32 vs 4-bit)
- Compare loss curves and generated text quality

### Note on GPU

QLoRA is designed for GPU. On CPU it will work but be slow. The `opt-125m` model is small enough to run on CPU, but for the full QLoRA experience (large models), a GPU is recommended.

---

*These notes accompany the QLoRA scripts in `deep_learning/FINE_TUNING/qlora/`.*
