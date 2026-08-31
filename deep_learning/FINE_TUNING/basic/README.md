# Fine-Tuning — Class Notes (Basic)

---

## Table of Contents
1. [What is Fine-Tuning?](#1-what-is-fine-tuning)
2. [Transfer Learning](#2-transfer-learning)
3. [Why Fine-Tuning Works](#3-why-fine-tuning-works)
4. [Full Fine-Tuning](#4-full-fine-tuning)
5. [Feature Extraction](#5-feature-extraction)
6. [Gradual Unfreezing](#6-gradual-unfreezing)
7. [Discriminative Learning Rates](#7-discriminative-learning-rates)
8. [Choosing an Approach](#8-choosing-an-approach)
9. [In Code: Freezing Layers](#9-in-code-freezing-layers)
10. [Key Concepts Quick Reference](#10-key-concepts-quick-reference)
11. [Before You Run the Code](#11-before-you-run-the-code)

---

## 1. What is Fine-Tuning?

**Fine-tuning** is the process of taking a model that was already trained on a large dataset and adapting it to a new, smaller dataset.

So far in this course, we trained every model **from scratch** — starting with random weights and training on our data. But in the real world, almost nobody does this. Instead:

1. Someone trains a huge model on a huge dataset (e.g., ImageNet, the entire internet)
2. We download that pre-trained model
3. We adapt it to our specific task with a small amount of data

This is how GPT, ChatGPT, BERT, and every modern AI system works.

---

## 2. Transfer Learning

**Transfer learning** is the broader concept: using knowledge learned from one task to help with a different task.

### The intuition

A model trained on ImageNet (1.4 million images, 1000 classes) has already learned **general features**:

```
Layer 1: edges, corners, colors
Layer 2: shapes, textures
Layer 3: object parts (eyes, wheels, leaves)
Layer 4: whole objects (cats, cars, trees)
```

These general features are useful for **any** image task. A cat detector, a tumor detector, and a self-driving car all need to recognize edges, shapes, and textures first.

Instead of re-learning "what does an edge look like?", we keep those features and just adapt the final layers to our specific task.

### Analogy

Imagine you already know how to drive a car. Learning to drive a truck is much easier than learning to drive from scratch — you already know the basics (steering, braking, traffic rules). You only need to adapt to the differences (bigger vehicle, different blind spots).

---

## 3. Why Fine-Tuning Works

| | From Scratch | Fine-Tuning |
|--|--------------|-------------|
| **Data needed** | Millions of examples | Hundreds to thousands |
| **Training time** | Weeks on GPU | Hours on GPU |
| **Compute cost** | Millions of dollars | Negligible |
| **Starting point** | Random weights | Pre-trained weights |
| **Convergence** | Slow (hundreds of epochs) | Fast (a few epochs) |
| **Final accuracy** | Lower (with small data) | Higher (with small data) |

The pre-trained model has already learned the "grammar" of the data (edges, shapes, syntax). Fine-tuning only needs to learn the "vocabulary" of our specific task (cat vs dog, positive vs negative sentiment).

---

## 4. Full Fine-Tuning

**Full fine-tuning** unfreezes ALL layers and trains every parameter on the new dataset.

### How it works

```
Pre-trained model (all layers unfrozen)
        ↓
Train ALL parameters on new dataset
        ↓
Adapted model
```

### When to use it

- The new dataset is **large** (thousands+ examples)
- The new task is **very different** from the original task
- You have enough compute and memory

### Pros and Cons

| Pros | Cons |
|------|------|
| Highest potential accuracy | Most compute required |
| Adapts all features to new task | Risk of overfitting on small data |
| | Risk of "catastrophic forgetting" (destroying pre-trained features) |

### Catastrophic forgetting

If the learning rate is too high, full fine-tuning can **destroy** the useful pre-trained features. The model "forgets" what it learned on ImageNet and overfits to the small new dataset. This is why discriminative learning rates (below) are important.

---

## 5. Feature Extraction

**Feature extraction** freezes ALL pre-trained layers and only trains the new classification head.

### How it works

```
Pre-trained model (all layers FROZEN)
        ↓
Only the new head is trained
        ↓
Adapted model
```

The frozen pre-trained layers act as a **fixed feature extractor** — they transform raw images into useful feature vectors. The new head learns to classify those feature vectors.

### When to use it

- The new dataset is **small** (hundreds of examples)
- The new task is **similar** to the original task
- You have limited compute

### Pros and Cons

| Pros | Cons |
|------|------|
| Very fast (only ~1% of params trained) | Lower potential accuracy |
| Low memory (only head gradients stored) | Cannot adapt pre-trained features |
| No risk of catastrophic forgetting | |

### In code

```python
# Freeze all pre-trained layers
for param in model.parameters():
    param.requires_grad = False

# Unfreeze only the new head
for param in model.fc.parameters():
    param.requires_grad = True

# Only train the head
optimizer = optim.Adam(
    [p for p in model.parameters() if p.requires_grad],
    lr=0.001
)
```

---

## 6. Gradual Unfreezing

**Gradual unfreezing** is a middle ground: start with everything frozen, then progressively unfreeze layers during training.

### How it works

```
Phase 1: Train head only (everything else frozen)
Phase 2: Unfreeze last layer, train head + last layer
Phase 3: Unfreeze second-to-last layer, train head + last 2 layers
... and so on
```

### Why it helps

- Early layers (edges, shapes) are the most general and least task-specific
- Late layers (object parts) are more task-specific and benefit from adaptation
- By unfreezing gradually, we let the model adapt slowly without destroying general features

### When to use it

- Medium-sized datasets
- When you want a balance between feature extraction and full fine-tuning

---

## 7. Discriminative Learning Rates

**Discriminative learning rates** use different learning rates for different layers.

### The intuition

- **Early layers** (edges, shapes): already good, should change SLOWLY
  → use a LOW learning rate (e.g., 1e-5)
- **Late layers** (object parts): somewhat good, should change moderately
  → use a MEDIUM learning rate (e.g., 1e-4)
- **New head** (our new classes): needs to learn from scratch
  → use a HIGH learning rate (e.g., 1e-3)

### Why it matters

If we use the same high learning rate for all layers, the pre-trained features get destroyed by large updates. If we use the same low learning rate for all layers, the new head learns too slowly.

### In code (conceptual)

```python
optimizer = optim.Adam([
    {'params': model.features.parameters(), 'lr': 1e-5},  # early layers
    {'params': model.classifier.parameters(), 'lr': 1e-3}, # new head
])
```

---

## 8. Choosing an Approach

| Scenario | Recommended Approach |
|----------|---------------------|
| Small dataset, similar task | Feature extraction |
| Small dataset, different task | Feature extraction + gradual unfreezing |
| Medium dataset | Gradual unfreezing + discriminative LR |
| Large dataset | Full fine-tuning + discriminative LR |
| Limited compute/memory | Feature extraction or LoRA (next section) |
| Maximum accuracy | Full fine-tuning (with enough data) |

---

## 9. In Code: Freezing Layers

### Freeze all layers

```python
for param in model.parameters():
    param.requires_grad = False
```

### Unfreeze specific layers

```python
for param in model.fc.parameters():
    param.requires_grad = True
```

### Count trainable parameters

```python
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Trainable: {trainable:,} / {total:,} ({trainable/total:.2%})")
```

### Only train trainable parameters

```python
optimizer = optim.Adam(
    [p for p in model.parameters() if p.requires_grad],
    lr=0.001
)
```

---

## 10. Key Concepts Quick Reference

| Concept | Definition | In code |
|---------|-----------|---------|
| **Transfer Learning** | Using knowledge from one task for another | Loading pre-trained weights |
| **Fine-Tuning** | Adapting a pre-trained model to a new task | Training on new dataset |
| **Pre-Trained Model** | Model already trained on a large dataset | `models.resnet18(weights=...)` |
| **Full Fine-Tuning** | Train ALL parameters | All `requires_grad = True` |
| **Feature Extraction** | Freeze pre-trained layers, train head only | `requires_grad = False` on features |
| **Gradual Unfreezing** | Unfreeze layers progressively during training | Unfreeze one layer at a time |
| **Discriminative LR** | Different learning rates for different layers | Per-parameter-group optimizer |
| **Catastrophic Forgetting** | Destroying pre-trained features with large updates | Avoid with low LR on early layers |
| **Head** | The final classification layer (new for our task) | `model.fc` |
| **Backbone** | The pre-trained feature-extraction layers | `model.features` |

---

## 11. Before You Run the Code

### Prerequisites

```bash
pip install torch torchvision
```

### Running the scripts

> **Speed note:** Full fine-tuning of ResNet-18 on CPU is slow, so both scripts
> use a reduced 2,000-image training subset and fewer epochs to keep them
> runnable on a laptop.

**Step 1: `run_finetune_full.py`**
- Loads pre-trained ResNet-18 (ImageNet weights)
- Replaces final layer with 2-class output (cat, dog)
- Trains ALL parameters (full fine-tuning)
- Also trains the SAME architecture from scratch for comparison
- Shows the dramatic difference in loss and accuracy

**Step 2: `run_finetune_feature_extract.py`**
- Same setup, but FREEZES all pre-trained layers
- Only trains the new head (~1% of parameters)
- Much faster, less compute
- Compare accuracy with full fine-tuning

### What to look for

1. **Parameter counts**: full fine-tuning trains 100%, feature extraction trains ~1%
2. **Accuracy**: fine-tuning should beat from-scratch, especially with few epochs
3. **Training speed**: feature extraction is much faster per epoch

---

*These notes accompany the basic fine-tuning scripts in `deep_learning/FINE_TUNING/basic/`.*
