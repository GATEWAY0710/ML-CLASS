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
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256):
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
# 2. Loading the Full Book Corpus
# =====================================================================
# This is the largest script: a FULL novel, not just a chapter.
# chapter. More data = richer patterns = better text generation.
# We download the complete text of Alice in Wonderland from Project Gutenberg.

script_dir = os.path.dirname(os.path.abspath(__file__))
cache_path = os.path.join(script_dir, "alice_full_corpus.txt")

print("--- Loading Full Book Corpus ---")

if os.path.exists(cache_path):
    print(f"Loading cached full corpus from: {cache_path}")
    with open(cache_path, 'r', encoding='utf-8') as f:
        raw_text = f.read()
else:
    print("Downloading full Alice in Wonderland from Project Gutenberg...")
    import urllib.request
    url = "https://www.gutenberg.org/cache/epub/11/pg11.txt"
    try:
        with urllib.request.urlopen(url) as response:
            raw_text = response.read().decode('utf-8', errors='ignore')
        with open(cache_path, 'w', encoding='utf-8') as f:
            f.write(raw_text)
        print(f"Full corpus cached to: {cache_path}")
    except Exception as e:
        print(f"Download failed ({e}), trying alternate URL...")
        url = "https://www.gutenberg.org/files/11/11-0.txt"
        try:
            with urllib.request.urlopen(url) as response:
                raw_text = response.read().decode('utf-8', errors='ignore')
            with open(cache_path, 'w', encoding='utf-8') as f:
                f.write(raw_text)
            print(f"Full corpus cached to: {cache_path}")
        except Exception as e2:
            print(f"Both downloads failed ({e2}), using built-in fallback.")
            # Fallback: duplicate the Chapter 1 text several times
            fallback_path = os.path.join(script_dir, "alice_corpus.txt")
            if os.path.exists(fallback_path):
                with open(fallback_path, 'r') as f:
                    chapter = f.read()
                raw_text = chapter * 3  # Repeat to get more training data
            else:
                raw_text = "alice was beginning to get very tired of sitting by her sister on the bank. " * 200

# Clean: remove Gutenberg boilerplate
start_markers = ["alice was beginning", "chapter i.", "chapter 1"]
for marker in start_markers:
    if marker in raw_text.lower():
        idx = raw_text.lower().index(marker)
        raw_text = raw_text[idx:]
        break

end_markers = ["end of the project gutenberg", "end of project gutenberg",
               "*** end"]
for marker in end_markers:
    if marker in raw_text.lower():
        idx = raw_text.lower().index(marker)
        raw_text = raw_text[:idx]
        break

text = raw_text.lower().strip()

print(f"Full corpus loaded: {len(text)} characters")
print(f"\nFirst 300 characters:")
print(f"  \"{text[:300]}...\"")
print()

# =====================================================================
# 3. Building the Character-Level Vocabulary
# =====================================================================
all_chars = sorted(set(text))
char_to_idx = {c: i for i, c in enumerate(all_chars)}
idx_to_char = {i: c for c, i in char_to_idx.items()}
vocab_size = len(all_chars)

print(f"Vocabulary: {vocab_size} unique characters")
print(f"Characters: {''.join(all_chars)}")
print()

# =====================================================================
# 4. Creating Training Pairs (Sliding Window)
# =====================================================================
SEQ_LEN = 80  # Longer context window for the larger corpus.

all_tokens = [char_to_idx[c] for c in text]

X_data = []
y_data = []
for i in range(len(all_tokens) - SEQ_LEN):
    X_data.append(all_tokens[i:i + SEQ_LEN])
    y_data.append(all_tokens[i + SEQ_LEN])

X_data = torch.tensor(X_data, dtype=torch.long)
y_data = torch.tensor(y_data, dtype=torch.long)

print(f"Training data: {len(X_data)} input-target pairs")
print(f"Each input is a window of {SEQ_LEN} characters.\n")

# =====================================================================
# 5. Building and Training the RNN (larger model)
# =====================================================================
# This is the "CIFAR-10 scale" script: bigger model, more data, longer
# training, and more impressive text generation results.

model = PyTorchRNN(vocab_size, embed_dim=128, hidden_dim=256)
total_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {total_params:,}")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.002)

loss_history = []

batch_size = 256
n_train = len(X_data)
n_epochs = 15

print(f"\nTraining PyTorch RNN on full Alice in Wonderland for {n_epochs} rounds...")
for epoch in range(1, n_epochs + 1):
    perm = torch.randperm(n_train)
    epoch_loss = 0.0
    n_batches = 0

    for i in range(0, n_train, batch_size):
        batch_idx = perm[i:i + batch_size]
        optimizer.zero_grad()
        outputs = model(X_data[batch_idx])
        loss = criterion(outputs, y_data[batch_idx])
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        n_batches += 1

    avg_loss = epoch_loss / n_batches
    loss_history.append(avg_loss)

    if epoch % 5 == 0:
        print(f"  Epoch {epoch}/{n_epochs} - Loss: {avg_loss:.4f}")

print("Training complete!\n")

# =====================================================================
# 6. Generating Longer Text Passages
# =====================================================================
# With a larger model and more training data, the generated text should be
# noticeably more coherent than the smaller script.

seeds = [
    "alice",
    "the white rabbit said",
    "she looked at the",
    "down, down, down went",
]

print("=" * 60)
print("       GENERATING TEXT (FULL-SCALE MODEL)")
print("=" * 60)

for seed in seeds:
    seed_tokens = [char_to_idx.get(c, 0) for c in seed]

    # Three temperatures to show the difference
    for temp, label in [(0.3, "Conservative"), (0.8, "Balanced"), (1.5, "Wild")]:
        generated = model.generate(seed_tokens, max_new_tokens=150, temperature=temp)
        gen_text = "".join(idx_to_char.get(t, '?') for t in generated)
        # Wrap text for readability
        print(f"\n  Seed: \"{seed}\"  |  Temperature: {temp} ({label})")
        # Print in lines of ~70 chars for readability
        while gen_text:
            print(f"    \"{gen_text[:70]}\"")
            gen_text = gen_text[70:]
    print()
    print("-" * 60)

print()

# =====================================================================
# 7. Plotting the Loss Curve (Using Matplotlib)
# =====================================================================
fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
ax.plot(range(1, n_epochs + 1), loss_history, label="Training Loss",
        color="crimson", linewidth=2.5)
ax.set_title("PyTorch RNN Loss Curve (Full Alice in Wonderland)",
             fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Epoch", fontsize=12)
ax.set_ylabel("Loss (Error)", fontsize=12)
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(fontsize=10)

plot_path = os.path.join(script_dir, "pytorch_alice_full_loss_curve.png")
fig.savefig(plot_path, dpi=300)
plt.close(fig)

print(f"Loss curve plot saved to: {plot_path}")
