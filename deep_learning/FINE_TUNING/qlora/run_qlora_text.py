import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Hugging Face libraries
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType

# Set random seeds for predictability
np.random.seed(42)
torch.manual_seed(42)

# =====================================================================
# 1. Loading a Pre-Trained Model in 4-Bit (QLoRA)
# =====================================================================
# QLoRA = Quantized LoRA.
# We load the model in 4-bit precision (instead of 32-bit), which
# reduces memory by ~8x. Then we apply LoRA on top.
#
# This is how people fine-tune 7B+ models on a single consumer GPU.

MODEL_NAME = "facebook/opt-125m"

print(f"--- Loading pre-trained model in 4-bit: {MODEL_NAME} ---")
print("(first run downloads ~250MB from Hugging Face, then caches locally)")

# BitsAndBytesConfig controls the quantization
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,          # Load weights in 4-bit precision
    bnb_4bit_quant_type="nf4",  # NormalFloat4 quantization
    bnb_4bit_compute_dtype=torch.float16,  # Compute in float16
    bnb_4bit_use_double_quant=True,        # Double quantization (extra savings)
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",  # Automatically place on GPU if available
)

total_params = sum(p.numel() for p in model.parameters())
print(f"Model loaded in 4-bit: {MODEL_NAME}")
print(f"Total parameters: {total_params:,} ({total_params/1e6:.1f}M)")
print()

# =====================================================================
# 2. Our Custom Fine-Tuning Dataset
# =====================================================================
# Same pirate-style text as the LoRA script, so we can compare.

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

encodings = tokenizer(TRAINING_TEXT, return_tensors="pt")
input_ids = encodings["input_ids"]

print(f"Training text tokenized: {input_ids.shape[1]} tokens")
print()

# =====================================================================
# 3. Applying LoRA on Top of the 4-Bit Model
# =====================================================================
print("--- Applying LoRA on the 4-bit model ---")

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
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
# 5. Fine-Tuning with QLoRA
# =====================================================================
print("--- Fine-Tuning with QLoRA (4-bit base + LoRA) ---")

optimizer = optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=5e-4
)

n_epochs = 50
loss_history = []

print(f"Training for {n_epochs} epochs on pirate text...")
for epoch in range(1, n_epochs + 1):
    model.train()
    optimizer.zero_grad()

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
print(f"  Quantization: 4-bit (NF4)")
print(f"  LoRA trainable: {trainable_params:,} params ({trainable_params/total_params:.3%})")
print(f"  Final loss: {loss_history[-1]:.4f}")
