import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Hugging Face libraries
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType

# Set random seeds for predictability
np.random.seed(42)
torch.manual_seed(42)

# =====================================================================
# 1. Loading a Pre-Trained Model from Hugging Face
# =====================================================================
# We use distilgpt2 - a small version of GPT-2 (~82M parameters).
# It was pre-trained on a large text corpus and can generate text.
# We will fine-tune it on a small custom dataset using LoRA.

MODEL_NAME = "distilgpt2"

print(f"--- Loading pre-trained model: {MODEL_NAME} ---")
print("(first run downloads ~300MB from Hugging Face, then caches locally)")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# distilgpt2 has no padding token - we add one
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

total_params = sum(p.numel() for p in model.parameters())
print(f"Model loaded: {MODEL_NAME}")
print(f"Total parameters: {total_params:,} ({total_params/1e6:.1f}M)")
print()

# =====================================================================
# 2. Our Custom Fine-Tuning Dataset
# =====================================================================
# We fine-tune the model on a small corpus of "pirate-style" sentences.
# After fine-tuning, the model should generate text in this style.

TRAINING_TEXT = """
Ahoy matey! The sea be calling me name.
Shiver me timbers, that be a mighty fine ship.
Walk the plank, ye scallywag!
The treasure be buried on the island, arrr.
Aye, we be sailing to the horizon at dawn.
Yo ho ho and a bottle of rum!
The captain be a fearsome old sea dog.
Batten down the hatches, a storm be coming!
There be gold in them there waters.
Avast ye, we spotted a ship on the horizon!
"""

print("--- Our Custom Fine-Tuning Dataset ---")
print("We fine-tune the model on pirate-style text:")
print(TRAINING_TEXT)
print()

# Tokenize the training text
# We create input-target pairs: for each position, predict the next token
encodings = tokenizer(TRAINING_TEXT, return_tensors="pt")
input_ids = encodings["input_ids"]

print(f"Training text tokenized: {input_ids.shape[1]} tokens")
print()

# =====================================================================
# 3. Applying LoRA
# =====================================================================
# LoRA freezes the base model and injects small trainable matrices
# into the attention layers. Only ~0.1% of parameters are trained.

print("--- Applying LoRA ---")

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,              # rank: size of the small matrices
    lora_alpha=16,    # scaling factor
    target_modules=["q_attn", "c_attn", "c_proj"],  # attention layers
    lora_dropout=0.1,
)

model = get_peft_model(model, lora_config)

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters (LoRA): {trainable_params:,} "
      f"({trainable_params/total_params:.3%})")
print()

# =====================================================================
# 4. Baseline: Generate Text BEFORE Fine-Tuning
# =====================================================================
print("--- Baseline: Text generated BEFORE fine-tuning ---")
print("(the model has never seen pirate-style text)")

baseline_prompt = "The captain said,"
baseline_inputs = tokenizer(baseline_prompt, return_tensors="pt")
with torch.no_grad():
    baseline_output = model.generate(
        **baseline_inputs,
        max_new_tokens=30,
        do_sample=True,
        temperature=0.7,
        pad_token_id=tokenizer.eos_token_id
    )
baseline_text = tokenizer.decode(baseline_output[0], skip_special_tokens=True)
print(f"  Prompt: \"{baseline_prompt}\"")
print(f"  Output: \"{baseline_text}\"")
print()

# =====================================================================
# 5. Fine-Tuning with LoRA
# =====================================================================
print("--- Fine-Tuning with LoRA ---")

optimizer = optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=5e-4
)

# Simple next-token prediction training
# We shift the input so the model predicts token i+1 from tokens 0..i
n_epochs = 50
loss_history = []

print(f"Training for {n_epochs} epochs on pirate text...")
for epoch in range(1, n_epochs + 1):
    model.train()
    optimizer.zero_grad()

    # Forward pass: predict next token at every position
    outputs = model(input_ids=input_ids, labels=input_ids)
    loss = outputs.loss
    loss.backward()
    optimizer.step()

    loss_history.append(loss.item())

    if epoch % 10 == 0:
        print(f"  Epoch {epoch}/{n_epochs} - Loss: {loss.item():.4f}")

print("Fine-tuning complete!\n")

# =====================================================================
# 6. Generate Text AFTER Fine-Tuning
# =====================================================================
print("--- Text generated AFTER fine-tuning ---")
print("(the model has now learned pirate-style text)")

model.eval()
with torch.no_grad():
    fine_tuned_output = model.generate(
        **baseline_inputs,
        max_new_tokens=30,
        do_sample=True,
        temperature=0.7,
        pad_token_id=tokenizer.eos_token_id
    )
fine_tuned_text = tokenizer.decode(fine_tuned_output[0], skip_special_tokens=True)
print(f"  Prompt: \"{baseline_prompt}\"")
print(f"  Output: \"{fine_tuned_text}\"")
print()

# Try a few more prompts
prompts = [
    "The pirate shouted,",
    "We sailed to the",
    "The treasure map showed",
]

print("--- More prompts after fine-tuning ---")
for prompt in prompts:
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=25,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id
        )
    text = tokenizer.decode(output[0], skip_special_tokens=True)
    print(f"  Prompt: \"{prompt}\"")
    print(f"  Output: \"{text}\"")
    print()

print(f"\nSummary:")
print(f"  Model: {MODEL_NAME} ({total_params:,} params)")
print(f"  LoRA trainable: {trainable_params:,} params ({trainable_params/total_params:.3%})")
print(f"  Final loss: {loss_history[-1]:.4f}")
