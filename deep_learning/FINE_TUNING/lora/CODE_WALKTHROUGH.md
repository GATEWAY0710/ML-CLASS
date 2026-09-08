# LoRA & QLoRA — Line-by-Line Code Walkthrough

This document explains **every line** of the three LoRA/QLoRA scripts, why we
wrote it, and what it does. It is meant for students who want to understand the
code deeply, not just run it.

The three files covered:

| File | What it teaches |
|------|-----------------|
| `lora_pytorch.py` | The **concept** of LoRA implemented from scratch (a `LoRALinear` layer) |
| `run_lora_text.py` | Using the real `peft` library to LoRA-fine-tune `distilgpt2` on pirate text |
| `qlora/run_qlora_text.py` | **QLoRA** — loading a model in 4-bit, then applying LoRA on top |

---

## Table of Contents

1. [Part 1: `lora_pytorch.py` — LoRA from Scratch](#part-1-lora_pytorchpy--lora-from-scratch)
2. [Part 2: `run_lora_text.py` — LoRA with the `peft` Library](#part-2-run_lora_textpy--lora-with-the-peft-library)
3. [Part 3: `qlora/run_qlora_text.py` — QLoRA (4-bit + LoRA)](#part-3-qlorarun_qlora_textpy--qlora-4-bit--lora)
4. [Key Differences Between the Three Files](#key-differences-between-the-three-files)
5. [Common Questions](#common-questions)

---

# Part 1: `lora_pytorch.py` — LoRA from Scratch

This file builds a **minimal LoRA implementation** using only PyTorch. It does
NOT use the `peft` library. The goal is to understand *exactly* what LoRA does
under the hood, so that when we use `peft` in the run scripts, it's not magic.

## The imports

```python
import torch
import torch.nn as nn
```

- `import torch` — the core PyTorch library. Gives us tensors, autograd
  (automatic differentiation), and the neural network module.
- `import torch.nn as nn` — the neural network submodule. Gives us `nn.Module`
  (the base class for all layers), `nn.Parameter`, and `nn.Linear`.

**Why we need them:** We are building a custom neural network layer, so we need
`nn.Module` (to make a layer), `nn.Parameter` (to hold trainable weights), and
`torch` (for the tensor math like matrix multiplication).

---

## The `LoRALinear` class

```python
class LoRALinear(nn.Module):
```

This defines a new class called `LoRALinear` that **inherits** from `nn.Module`.

**Why:** In PyTorch, every layer (Linear, Conv2d, etc.) is a subclass of
`nn.Module`. By inheriting, our layer automatically gets:
- The ability to be moved to GPU with `.to(device)`
- The ability to be saved/loaded with `torch.save`
- Automatic tracking of all its parameters
- The `train()` / `eval()` modes

The long docstring (lines 6–98) is a conceptual explanation of LoRA. It is not
executed — it's just documentation for the reader. It explains:
- The problem with full fine-tuning (memory)
- The key insight that weight updates are low-rank
- The math `W_new = W + BA`
- What rank and alpha mean
- How merging works

---

## `__init__` — setting up the layer

```python
def __init__(self, in_features, out_features, rank=8, alpha=16):
    super().__init__()
```

- `__init__` is the **constructor** — it runs when we create a `LoRALinear`.
- `in_features` — the number of input features (the size of the input vector).
- `out_features` — the number of output features (the size of the output vector).
- `rank=8` — the LoRA rank `r`. Defaults to 8.
- `alpha=16` — the LoRA scaling factor. Defaults to 16.
- `super().__init__()` — calls the parent `nn.Module` constructor. **This is
  required** — without it, the module won't be set up correctly and PyTorch
  will complain.

```python
    self.in_features = in_features
    self.out_features = out_features
    self.rank = rank
    self.alpha = alpha
```

These just **store the parameters** as attributes on the object so we can use
them later (in `forward` and `merge`). Storing them as `self.xxx` makes them
available to all methods of the class.

```python
    # The original weight matrix (frozen - never updated)
    self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
    self.bias = nn.Parameter(torch.zeros(out_features))
```

- `nn.Parameter(...)` wraps a tensor so PyTorch knows it's a **trainable
  parameter** and will track its gradient.
- `torch.randn(out_features, in_features)` creates a matrix of shape
  `(out_features, in_features)` filled with random values from a standard
  normal distribution (mean 0, std 1).
- `* 0.02` scales those random values down to be small (std 0.02). This is a
  common initialization trick — small weights prevent the layer from producing
  huge outputs at the start.
- `self.weight` is the **original weight matrix W** (shape `out x in`).
- `self.bias` is the bias vector, initialized to zeros.

**Why:** This mimics a normal `nn.Linear` layer. In the real `peft` library,
this weight would come from the pre-trained model. Here we just create a random
one so we can demonstrate the LoRA math.

```python
    # LoRA matrices (trainable)
    self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.01)
    self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
```

- `self.lora_A` — the **A matrix**, shape `(rank, in_features)`. Initialized
  with small random values (`* 0.01`).
- `self.lora_B` — the **B matrix**, shape `(out_features, rank)`. Initialized
  to **all zeros**.

**Why A is random but B is zero:** This is the crucial LoRA initialization
trick. Because B starts at zero, the product `B @ A = 0`, so the LoRA path has
**no effect** at the start. The model behaves exactly like the original
pre-trained model. As training proceeds, B and A learn the adjustments. If both
started random, the model would be disrupted immediately.

```python
    # Freeze the original weight
    self.weight.requires_grad = False
    self.bias.requires_grad = False
```

- `requires_grad = False` tells PyTorch **not to compute gradients** for these
  parameters, and therefore **not to update them** during training.

**Why:** This is the whole point of LoRA — the original weight W is **frozen**.
We only train the small A and B matrices. This is what saves memory: we don't
store gradients or optimizer state for the huge frozen weight.

---

## `forward` — the LoRA computation

```python
def forward(self, x):
    # Original path: W · x
    base = torch.nn.functional.linear(x, self.weight, self.bias)
```

- `forward` is called automatically when we do `layer(x)`. It defines how the
  layer transforms its input.
- `torch.nn.functional.linear(x, weight, bias)` computes `x @ weight.T + bias`.
  This is the **original path**: `h = W · x`.
- `base` holds the output of the frozen weight matrix.

```python
    # LoRA path: (alpha/r) * (B · A) · x
    lora = (self.alpha / self.rank) * torch.nn.functional.linear(
        torch.nn.functional.linear(x, self.lora_A), self.lora_B
    )
```

This is the LoRA path, computed in two steps:
1. `torch.nn.functional.linear(x, self.lora_A)` — applies A to the input:
   `x @ A.T`, producing shape `(batch, rank)`.
2. The outer `torch.nn.functional.linear(..., self.lora_B)` — applies B to that
   result: `(x @ A.T) @ B.T`, producing shape `(batch, out_features)`.

Together this computes `(B · A) · x` — the low-rank update.

- `(self.alpha / self.rank)` — the **scaling factor**. We multiply the LoRA
  output by `alpha / r`. This controls how strong the adaptation is.

**Why the scaling factor:** Without it, the magnitude of the LoRA update would
depend on the rank r. The `alpha/r` ratio lets us control adaptation strength
independently of the rank.

```python
    return base + lora
```

- Adds the original output and the LoRA adjustment: `h = W·x + (alpha/r)·(B·A)·x`.

**Why:** This is the complete LoRA forward pass. The frozen path provides the
pre-trained knowledge; the LoRA path adds a small learned adjustment for the
new task.

---

## `merge` — combining LoRA into the base weight

```python
def merge(self):
    """Merge LoRA weights into the base weight (for inference)."""
    with torch.no_grad():
        merged = self.weight + (self.alpha / self.rank) * (self.lora_B @ self.lora_A)
        self.weight.copy_(merged)
        # After merging, LoRA has no additional effect
        self.lora_A.zero_()
        self.lora_B.zero_()
```

- `with torch.no_grad():` — disables gradient tracking. We're just doing math
  on the weights, not training, so we don't need gradients. This saves memory
  and is faster.
- `self.lora_B @ self.lora_A` — matrix multiply B and A to get the full
  `(out_features, in_features)` update matrix.
- `(self.alpha / self.rank) * (...)` — apply the scaling factor.
- `merged = self.weight + ...` — add the LoRA update to the original weight.
- `self.weight.copy_(merged)` — write the merged values back into `self.weight`.
- `self.lora_A.zero_()` and `self.lora_B.zero_()` — set A and B to zero.

**Why:** After training, we can "fold" the LoRA matrices into the base weight.
Now the model runs at **full speed** with no extra computation, because the
LoRA path is zero (B·A = 0). This is how LoRA models are deployed — you merge
and then discard the small adapter matrices.

---

## `apply_lora` — replacing layers in a model

```python
def apply_lora(model, target_modules, rank=8, alpha=16):
```

This is a helper function that takes a model and replaces specific linear
layers with `LoRALinear` versions. It's a simplified version of what `peft`
does automatically.

```python
    for name, module in model.named_modules():
        if name in target_modules and isinstance(module, nn.Linear):
```

- `model.named_modules()` — iterates over every sub-module in the model,
  yielding `(name, module)` pairs. The name is like `"layer0.attn.q_proj"`.
- `if name in target_modules` — only process layers whose name is in our
  target list.
- `and isinstance(module, nn.Linear)` — only process layers that are actually
  linear layers (we can't apply LoRA to a conv layer this way).

```python
            lora_layer = LoRALinear(
                module.in_features, module.out_features, rank, alpha
            )
```

- Creates a new `LoRALinear` with the same input/output sizes as the original
  linear layer.

```python
            # Copy the original weights
            lora_layer.weight.data.copy_(module.weight.data)
            lora_layer.bias.data.copy_(module.bias.data)
```

- Copies the original layer's weights and bias into the new LoRA layer. This
  preserves the pre-trained knowledge.

```python
            # Replace the module
            parent = model
            parts = name.split('.')
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], lora_layer)
```

- `name.split('.')` — splits the name like `"a.b.c"` into `["a", "b", "c"]`.
- The loop walks down the module tree to find the **parent** of the target
  layer (everything except the last part).
- `setattr(parent, parts[-1], lora_layer)` — replaces the last attribute with
  our new LoRA layer.

**Why:** This is how we surgically swap out specific layers for LoRA versions
without touching the rest of the model.

```python
    return model
```

- Returns the modified model.

---

# Part 2: `run_lora_text.py` — LoRA with the `peft` Library

This is the **real-world** version. Instead of implementing LoRA ourselves, we
use Hugging Face's `peft` (Parameter-Efficient Fine-Tuning) library, which does
all the heavy lifting.

## Imports

```python
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
```

- `os` — operating system interface (used for paths, though minimal here).
- `numpy as np` — numerical computing (used for setting the random seed).
- `torch` — PyTorch core.
- `torch.nn as nn` — neural network modules.
- `torch.optim as optim` — optimizers (we use `AdamW`).

```python
# Hugging Face libraries
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
```

- `AutoModelForCausalLM` — a class that automatically loads the correct
  **causal language model** architecture for a given model name. A causal LM
  predicts the next token given the previous ones (like GPT).
- `AutoTokenizer` — automatically loads the correct **tokenizer** (the thing
  that converts text to numbers and back).
- `LoraConfig` — a configuration object that tells `peft` how to set up LoRA.
- `get_peft_model` — the function that actually wraps a base model with LoRA.
- `TaskType` — an enum describing the type of task (here, `CAUSAL_LM`).

**Why these:** We're fine-tuning a text-generation model, so we need a causal
LM, its tokenizer, and the PEFT tools to apply LoRA.

```python
# Set random seeds for predictability
np.random.seed(42)
torch.manual_seed(42)
```

- `np.random.seed(42)` — makes NumPy's random numbers reproducible.
- `torch.manual_seed(42)` — makes PyTorch's random numbers reproducible.

**Why:** Setting the seed to 42 means every run produces the same random
initialization and (mostly) the same results. This makes experiments
reproducible — important for learning and debugging.

---

## Section 1: Loading the pre-trained model

```python
MODEL_NAME = "distilgpt2"
```

- The name of the Hugging Face model we want. `distilgpt2` is a **distilled**
  (smaller) version of GPT-2, with ~82M parameters. It's small enough to run
  on a laptop CPU.

```python
print(f"--- Loading pre-trained model: {MODEL_NAME} ---")
print("(first run downloads ~300MB from Hugging Face, then caches locally)")
```

- Prints status messages so the user knows what's happening. The first run
  downloads the model; subsequent runs use the local cache.

```python
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
```

- Loads the tokenizer for `distilgpt2`. The tokenizer converts text into token
  IDs (integers) that the model understands, and converts token IDs back into
  text.

```python
# distilgpt2 has no padding token - we add one
tokenizer.pad_token = tokenizer.eos_token
```

- `distilgpt2` doesn't define a padding token. We set the padding token to be
  the same as the end-of-sequence token.
- **Why:** Some operations (like batching sequences of different lengths)
  require a padding token. We reuse the EOS token as a simple workaround.

```python
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
```

- Loads the actual model with its pre-trained weights from Hugging Face.

```python
total_params = sum(p.numel() for p in model.parameters())
```

- `model.parameters()` — iterates over all parameters (weights) in the model.
- `p.numel()` — returns the number of elements in a parameter tensor.
- `sum(...)` — adds them all up to get the **total number of parameters**.

```python
print(f"Model loaded: {MODEL_NAME}")
print(f"Total parameters: {total_params:,} ({total_params/1e6:.1f}M)")
```

- Prints the total parameter count, formatted with commas and in millions.
  This is the "before LoRA" baseline we'll compare against.

---

## Section 2: Our custom dataset

```python
TRAINING_TEXT = """
Ahoy matey! The sea be calling me name.
...
"""
```

- A multi-line string of **pirate-style** sentences. This is our tiny custom
  dataset. We want the model to learn to generate text in this style.

**Why pirate text:** It's a small, distinctive style that makes the effect of
fine-tuning obvious. After training, the model should clearly shift to
"pirate-speak."

```python
encodings = tokenizer(TRAINING_TEXT, return_tensors="pt")
input_ids = encodings["input_ids"]
```

- `tokenizer(TRAINING_TEXT, ...)` — converts the text into token IDs.
- `return_tensors="pt"` — return the result as PyTorch tensors (not lists).
- `encodings["input_ids"]` — extracts the tensor of token IDs, shape
  `(1, num_tokens)`.

**Why:** The model can't read text — it only understands numbers. The tokenizer
maps each word/subword to an integer ID.

---

## Section 3: Applying LoRA

```python
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,              # rank: size of the small matrices
    lora_alpha=16,    # scaling factor
    target_modules=["q_attn", "c_attn", "c_proj"],  # attention layers
    lora_dropout=0.1,
)
```

This creates a LoRA configuration:
- `task_type=TaskType.CAUSAL_LM` — tells peft this is a causal language model
  (next-token prediction).
- `r=8` — the rank. Size of the small A and B matrices.
- `lora_alpha=16` — the scaling factor.
- `target_modules=["q_attn", "c_attn", "c_proj"]` — the names of the layers to
  apply LoRA to. These are the attention projection layers in `distilgpt2`.
- `lora_dropout=0.1` — dropout applied to the LoRA path during training (helps
  prevent overfitting).

```python
model = get_peft_model(model, lora_config)
```

- This is the key line. `get_peft_model` **wraps** the base model with LoRA:
  - Freezes all the base model's parameters
  - Injects the small A and B matrices into the target layers
  - Returns a new model where only the LoRA parameters are trainable

```python
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
```

- Counts only the parameters with `requires_grad = True` — i.e., the LoRA
  matrices. This is the "after LoRA" trainable count.

```python
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters (LoRA): {trainable_params:,} "
      f"({trainable_params/total_params:.3%})")
```

- Prints the comparison. You should see something like ~0.1% trainable. This
  is the dramatic demonstration of LoRA's efficiency.

---

## Section 4: Baseline generation (before fine-tuning)

```python
baseline_prompt = "The captain said,"
baseline_inputs = tokenizer(baseline_prompt, return_tensors="pt")
```

- Defines a prompt and tokenizes it. This is the input we'll give the model.

```python
with torch.no_grad():
    baseline_output = model.generate(
        **baseline_inputs,
        max_new_tokens=30,
        do_sample=True,
        temperature=0.7,
        pad_token_id=tokenizer.eos_token_id
    )
```

- `with torch.no_grad():` — disables gradient tracking (we're only generating,
  not training). Saves memory and is faster.
- `model.generate(...)` — generates text token by token.
- `**baseline_inputs` — unpacks the tokenized input as keyword arguments.
- `max_new_tokens=30` — generate up to 30 new tokens.
- `do_sample=True` — sample from the probability distribution (makes output
  varied) instead of always picking the most likely token.
- `temperature=0.7` — controls randomness. Lower = more predictable, higher =
  more creative. 0.7 is a good balance.
- `pad_token_id=tokenizer.eos_token_id` — tells generate what token to use for
  padding.

```python
baseline_text = tokenizer.decode(baseline_output[0], skip_special_tokens=True)
```

- `tokenizer.decode(...)` — converts the generated token IDs back into text.
- `baseline_output[0]` — the first (only) sequence in the batch.
- `skip_special_tokens=True` — removes special tokens (like EOS) from the
  output text.

**Why baseline:** We generate text BEFORE fine-tuning to see what the model
produces with its original (non-pirate) knowledge. This gives us a "before"
to compare against the "after."

---

## Section 5: Fine-tuning with LoRA

```python
optimizer = optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=5e-4
)
```

- `optim.AdamW(...)` — creates an AdamW optimizer (Adam with weight decay).
- `[p for p in model.parameters() if p.requires_grad]` — **only** the trainable
  (LoRA) parameters. The frozen base model parameters are excluded.
- `lr=5e-4` — the learning rate (0.0005).

**Why only trainable params:** This is what makes LoRA memory-efficient. The
optimizer only stores state for the tiny LoRA matrices, not the whole model.

```python
n_epochs = 50
loss_history = []
```

- `n_epochs = 50` — train for 50 passes over the data.
- `loss_history = []` — a list to store the loss each epoch (for the summary).

```python
for epoch in range(1, n_epochs + 1):
    model.train()
    optimizer.zero_grad()
```

- `model.train()` — puts the model in training mode (enables dropout, etc.).
- `optimizer.zero_grad()` — resets the gradients from the previous step.
  Without this, gradients would accumulate across steps.

```python
    # Forward pass: predict next token at every position
    outputs = model(input_ids=input_ids, labels=input_ids)
    loss = outputs.loss
```

- `model(input_ids=input_ids, labels=input_ids)` — passes the token IDs through
  the model. Because we provide `labels`, the model automatically computes the
  **next-token prediction loss** (cross-entropy between predicted and actual
  next token).
- `outputs.loss` — extracts the loss value.

**Why `labels=input_ids`:** For causal LM training, the target for position i
is the token at position i+1. By passing the same sequence as labels, the model
internally shifts them so it learns to predict the next token.

```python
    loss.backward()
    optimizer.step()
```

- `loss.backward()` — computes gradients via backpropagation.
- `optimizer.step()` — updates the (LoRA) parameters using the gradients.

```python
    loss_history.append(loss.item())
```

- `loss.item()` — extracts the loss as a plain Python number.
- Appends it to the history list.

```python
    if epoch % 10 == 0:
        print(f"  Epoch {epoch}/{n_epochs} - Loss: {loss.item():.4f}")
```

- Every 10 epochs, print the current loss so we can watch it decrease.

---

## Section 6: Generation after fine-tuning

```python
model.eval()
```

- Puts the model in **evaluation mode** (disables dropout). Important for
  consistent generation.

```python
with torch.no_grad():
    fine_tuned_output = model.generate(
        **baseline_inputs,
        ...
    )
```

- Same generation call as the baseline, using the SAME prompt. This lets us
  directly compare before/after.

```python
prompts = [
    "The pirate shouted,",
    "We sailed to the",
    "The treasure map showed",
]
```

- A few more prompts to test the fine-tuned model's pirate style.

```python
for prompt in prompts:
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(...)
    text = tokenizer.decode(output[0], skip_special_tokens=True)
    print(f"  Prompt: \"{prompt}\"")
    print(f"  Output: \"{text}\"")
```

- For each prompt: tokenize it, generate text, decode it, and print the
  prompt/output pair.

```python
print(f"\nSummary:")
print(f"  Model: {MODEL_NAME} ({total_params:,} params)")
print(f"  LoRA trainable: {trainable_params:,} params ({trainable_params/total_params:.3%})")
print(f"  Final loss: {loss_history[-1]:.4f}")
```

- Prints a summary: model name, total params, LoRA trainable params (and
  percentage), and the final loss.

---

# Part 3: `qlora/run_qlora_text.py` — QLoRA (4-bit + LoRA)

This script is nearly identical to `run_lora_text.py`, but adds **quantization**:
it loads the model in 4-bit precision before applying LoRA. This is QLoRA.

## The key difference: quantization

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
```

- Adds `BitsAndBytesConfig` — the class that configures quantization.

```python
MODEL_NAME = "facebook/opt-125m"
```

- Uses a different model: `facebook/opt-125m` (~125M params). Slightly bigger
  than `distilgpt2`, and it has a different architecture (OPT instead of GPT).

```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,          # Load weights in 4-bit precision
    bnb_4bit_quant_type="nf4",  # NormalFloat4 quantization
    bnb_4bit_compute_dtype=torch.float16,  # Compute in float16
    bnb_4bit_use_double_quant=True,        # Double quantization (extra savings)
)
```

This configures 4-bit quantization:
- `load_in_4bit=True` — load the model weights in 4-bit precision instead of
  32-bit. This reduces memory by ~8x.
- `bnb_4bit_quant_type="nf4"` — use **NormalFloat4** quantization, a special
  4-bit format designed for neural networks that distributes values optimally.
- `bnb_4bit_compute_dtype=torch.float16` — even though weights are stored in
  4-bit, **compute** (the actual math) is done in float16 for accuracy.
- `bnb_4bit_use_double_quant=True` — apply **double quantization** (quantize
  the quantization constants too) for extra memory savings.

```python
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",  # Automatically place on GPU if available
)
```

- Loads the model with the quantization config.
- `quantization_config=bnb_config` — tells it to load in 4-bit.
- `device_map="auto"` — automatically places the model on GPU if available,
  otherwise CPU.

**Why QLoRA:** By storing weights in 4-bit, we can fit much larger models in
memory. Then LoRA (which trains in higher precision) lets us fine-tune them.
This is how people fine-tune 7B+ models on a single consumer GPU.

## The rest

The rest of the script is **identical in structure** to `run_lora_text.py`:

- Same pirate text dataset (so we can compare LoRA vs QLoRA results).
- Same `LoraConfig` setup, but with different target modules:
  ```python
  target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
  ```
  These are the attention projection layer names in the OPT architecture
  (different from GPT-2's `q_attn`, `c_attn`, `c_proj`).
- Same training loop (AdamW, 50 epochs, next-token prediction).
- Same baseline/after generation comparison.

The summary adds the quantization info:
```python
print(f"  Quantization: 4-bit (NF4)")
```

---

# Key Differences Between the Three Files

| Aspect | `lora_pytorch.py` | `run_lora_text.py` | `run_qlora_text.py` |
|--------|-------------------|--------------------|----------------------|
| **Purpose** | Teach LoRA concept | Real LoRA fine-tuning | Real QLoRA fine-tuning |
| **Library** | Pure PyTorch | `peft` | `peft` + `bitsandbytes` |
| **Model** | None (random weights) | `distilgpt2` (82M) | `facebook/opt-125m` (125M) |
| **Quantization** | None | None (32-bit) | 4-bit (NF4) |
| **Target modules** | Any linear layer | `q_attn`, `c_attn`, `c_proj` | `q_proj`, `k_proj`, `v_proj`, `out_proj` |
| **What you learn** | The math of LoRA | Using PEFT in practice | Memory-efficient fine-tuning |

---

# Common Questions

**Q: Why does B start at zero?**
A: So that initially `B·A = 0` and LoRA has no effect. The model starts exactly
as the pre-trained model and gradually learns adjustments. If both started
random, the model would be disrupted immediately.

**Q: Why only ~0.1% of parameters are trainable?**
A: LoRA only adds small A and B matrices to a few attention layers. Everything
else (the vast majority of the model) is frozen. The small matrices capture the
low-rank weight updates needed for the new task.

**Q: What's the difference between LoRA and QLoRA?**
A: LoRA freezes the base model and trains small matrices. QLoRA does the same,
but ALSO stores the base model in 4-bit precision, saving ~8x memory. QLoRA =
Quantized LoRA.

**Q: Why use `with torch.no_grad()` for generation?**
A: Generation only does forward passes (no training), so we don't need
gradients. Disabling them saves memory and speeds things up.

**Q: What does `labels=input_ids` do?**
A: For a causal LM, it makes the model predict the next token at every
position. The model internally shifts the labels so token i is predicted from
tokens 0..i-1. This is how we train text generation.

**Q: Why set a random seed?**
A: So results are reproducible. The same seed → the same random initialization
and (mostly) the same training trajectory, which makes experiments comparable.

---

*This walkthrough accompanies the LoRA and QLoRA scripts in
`deep_learning/FINE_TUNING/lora/` and `deep_learning/FINE_TUNING/qlora/`.*
