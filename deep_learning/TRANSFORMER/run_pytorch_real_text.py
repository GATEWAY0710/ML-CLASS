import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

# =====================================================================
# 1. Defining the Transformer Architecture Directly
# =====================================================================
class PyTorchTransformer(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256,
                 num_heads=8, num_layers=4, max_seq_len=100):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = nn.Embedding(max_seq_len, embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=hidden_dim,
            batch_first=True, activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(embed_dim, vocab_size)

    def _generate_causal_mask(self, seq_len, device):
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask

    def forward(self, x):
        batch_size, seq_len = x.shape
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        embedded = self.embedding(x) + self.pos_embedding(positions)
        causal_mask = self._generate_causal_mask(seq_len, x.device)
        out = self.transformer(embedded, mask=causal_mask)
        last_hidden = out[:, -1, :]
        logits = self.fc(last_hidden)
        return logits

    @torch.no_grad()
    def generate(self, start_tokens, max_new_tokens, temperature=1.0, device='cpu'):
        self.eval()
        tokens = list(start_tokens)
        for _ in range(max_new_tokens):
            input_tokens = tokens[-self.max_seq_len:]
            x = torch.tensor([input_tokens], dtype=torch.long, device=device)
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
            fallback_path = os.path.join(script_dir, "alice_corpus.txt")
            if os.path.exists(fallback_path):
                with open(fallback_path, 'r') as f:
                    chapter = f.read()
                raw_text = chapter * 3
            else:
                raw_text = "alice was beginning to get very tired of sitting by her sister on the bank. " * 200

# Clean: remove Gutenberg boilerplate
start_markers = ["alice was beginning", "chapter i.", "chapter 1"]
for marker in start_markers:
    if marker in raw_text.lower():
        idx = raw_text.lower().index(marker)
        raw_text = raw_text[idx:]
        break

end_markers = ["end of the project gutenberg", "end of project gutenberg", "*** end"]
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
SEQ_LEN = 80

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
# 5. Building and Training the Transformer (largest model)
# =====================================================================
model = PyTorchTransformer(
    vocab_size, embed_dim=128, hidden_dim=256,
    num_heads=8, num_layers=4, max_seq_len=100
)

total_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {total_params:,}\n")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0005)

loss_history = []

batch_size = 256
n_train = len(X_data)
n_epochs = 15

print(f"Training PyTorch Transformer on full Alice in Wonderland for {n_epochs} rounds...")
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
seeds = [
    "alice",
    "the white rabbit said",
    "she looked at the",
    "down, down, down went",
]

print("=" * 60)
print("   GENERATING TEXT (FULL-SCALE TRANSFORMER MODEL)")
print("=" * 60)

for seed in seeds:
    seed_tokens = [char_to_idx.get(c, 0) for c in seed]

    for temp, label in [(0.3, "Conservative"), (0.8, "Balanced"), (1.5, "Wild")]:
        generated = model.generate(seed_tokens, max_new_tokens=150, temperature=temp)
        gen_text = "".join(idx_to_char.get(t, '?') for t in generated)
        print(f"\n  Seed: \"{seed}\"  |  Temperature: {temp} ({label})")
        while gen_text:
            print(f"    \"{gen_text[:70]}\"")
            gen_text = gen_text[70:]
    print()
    print("-" * 60)

print()

# =====================================================================
# 7. Plotting the Loss Curve
# =====================================================================
fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
ax.plot(range(1, n_epochs + 1), loss_history, label="Training Loss",
        color="crimson", linewidth=2.5)
ax.set_title("PyTorch Transformer Loss Curve (Full Alice in Wonderland)",
             fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Epoch", fontsize=12)
ax.set_ylabel("Loss (Error)", fontsize=12)
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(fontsize=10)

plot_path = os.path.join(script_dir, "pytorch_alice_full_loss_curve.png")
fig.savefig(plot_path, dpi=300)
plt.close(fig)

print(f"Loss curve plot saved to: {plot_path}")
