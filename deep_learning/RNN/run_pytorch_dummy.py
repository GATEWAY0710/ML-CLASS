import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

# =====================================================================
# 1. Defining the RNN Architecture Directly
# =====================================================================
class PyTorchRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=32, hidden_dim=64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        embedded = self.embedding(x)
        out, h_n = self.rnn(embedded)
        last_hidden = h_n[-1]
        logits = self.fc(last_hidden)
        return logits

    @torch.no_grad()
    def generate(self, start_tokens, max_new_tokens, temperature=1.0, device='cpu'):
        self.eval()
        tokens = list(start_tokens)
        for _ in range(max_new_tokens):
            x = torch.tensor([tokens], dtype=torch.long, device=device)
            logits = self.forward(x)
            logits = logits / max(temperature, 1e-8)
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).item()
            tokens.append(next_token)
        return tokens

# Set random seeds for predictability
np.random.seed(42)
torch.manual_seed(42)

# =====================================================================
# 2. Creating a Simple Manual Dataset (No Downloads!)
# =====================================================================
# RNNs process SEQUENCES - ordered lists of tokens. The most basic task
# is: given some tokens, predict what comes NEXT.
#
# We give the RNN several character patterns to learn:
#   "abcabcabc" - after "abcab" predict "c"
#   "xyzxyzxyz" - after "xyz" predict "x"
#   "123123123" - after "12" predict "3"
#   "helloworldhelloworld" - after "world" predict "h"
#
# The RNN must learn these repeating patterns from just a few examples!

patterns = [
    "abcabcabcabc",
    "xyzxyzxyzxyz",
    "123123123123",
    "helloworldhelloworld",
]

print("=" * 60)
print("              OUR DUMMY CHARACTER PATTERNS")
print("=" * 60)
for p in patterns:
    print(f"  \"{p}\"")
print()

# Step 1: Build a vocabulary - every unique character gets an integer ID.
all_chars = sorted(set("".join(patterns)))
char_to_idx = {c: i for i, c in enumerate(all_chars)}
idx_to_char = {i: c for c, i in char_to_idx.items()}
vocab_size = len(all_chars)

print(f"Vocabulary ({vocab_size} unique characters):")
for c, idx in char_to_idx.items():
    print(f"  '{c}' -> {idx}")
print()

# Step 2: Create training pairs using a sliding window.
# For "abcabc", with window=4:
#   input:  [a, b, c, a]  ->  target: b  (what comes after a,b,c,a?)
#   input:  [b, c, a, b]  ->  target: c
#   input:  [c, a, b, c]  ->  target: a
#   input:  [a, b, c, a]  ->  target: b  (pattern repeats!)

SEQ_LEN = 6  # How many tokens the RNN sees before predicting

X_data = []
y_data = []
for pattern in patterns:
    encoded = [char_to_idx[c] for c in pattern]
    for i in range(len(encoded) - SEQ_LEN):
        X_data.append(encoded[i:i + SEQ_LEN])
        y_data.append(encoded[i + SEQ_LEN])

X_data = torch.tensor(X_data, dtype=torch.long)
y_data = torch.tensor(y_data, dtype=torch.long)

print(f"Training data: {len(X_data)} input-target pairs")
print(f"Each input is a sequence of {SEQ_LEN} characters.")
print(f"\nFirst 5 training examples:")
for i in range(5):
    input_str = "".join(idx_to_char[t.item()] for t in X_data[i])
    target_char = idx_to_char[y_data[i].item()]
    print(f"  Input: \"{input_str}\"  ->  Next char: '{target_char}'")
print()

# =====================================================================
# 3. Building and Training the RNN
# =====================================================================
model = PyTorchRNN(vocab_size, embed_dim=32, hidden_dim=64)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

loss_history = []

print("Training the PyTorch RNN on our dummy patterns for 200 rounds (epochs)...")
for epoch in range(1, 201):
    optimizer.zero_grad()
    outputs = model(X_data)
    loss = criterion(outputs, y_data)
    loss.backward()
    optimizer.step()

    loss_history.append(loss.item())

    if epoch % 40 == 0:
        print(f"  Epoch {epoch}/200 - Loss: {loss.item():.4f}")

print("Training complete!\n")

# =====================================================================
# 4. Generating Text from the Trained RNN
# =====================================================================
# Now the fun part! We give the RNN a seed (the first few characters of a
# pattern) and ask it to continue generating. It should complete the pattern!

seeds = ["abc", "xyz", "123", "hello"]

print("=" * 60)
print("              GENERATING TEXT FROM SEEDS")
print("=" * 60)
for seed in seeds:
    seed_tokens = [char_to_idx[c] for c in seed]
    generated = model.generate(seed_tokens, max_new_tokens=10, temperature=0.1)
    gen_text = "".join(idx_to_char[t] for t in generated)
    print(f"  Seed: \"{seed}\"  ->  Generated: \"{gen_text}\"")
print("=" * 60)

# =====================================================================
# 5. Testing on Partially Unseen Seeds
# =====================================================================
# What if we start in the MIDDLE of a pattern? Can the RNN figure out
# where it is and continue correctly?

print("\nTesting on seeds that start mid-pattern:")
mid_seeds = ["bca", "yzx", "231"]
for seed in mid_seeds:
    seed_tokens = [char_to_idx[c] for c in seed]
    generated = model.generate(seed_tokens, max_new_tokens=8, temperature=0.1)
    gen_text = "".join(idx_to_char[t] for t in generated)
    print(f"  Seed: \"{seed}\"  ->  Generated: \"{gen_text}\"")
print()

# =====================================================================
# 6. Plotting the Loss Curve (Using Matplotlib)
# =====================================================================
fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
ax.plot(range(1, 201), loss_history, label="Training Loss", color="royalblue", linewidth=2.5)
ax.set_title("PyTorch RNN Loss Curve (Dummy Character Patterns)", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Epoch", fontsize=12)
ax.set_ylabel("Loss (Error)", fontsize=12)
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(fontsize=10)

script_dir = os.path.dirname(os.path.abspath(__file__))
plot_path = os.path.join(script_dir, "pytorch_dummy_loss_curve.png")
fig.savefig(plot_path, dpi=300)
plt.close(fig)

print(f"Loss curve plot saved to: {plot_path}")
