import os
import numpy as np
import pandas as pd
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
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128):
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
# 2. Generating a Small Text CSV Dataset
# =====================================================================
# We create our own small text corpus - a collection of short sentences
# about animals doing things. This teaches the RNN real English-like
# patterns: "the cat sat", "a dog ran fast", etc.
#
# CSV format: one column "text" containing short sentences.

def generate_text_csv(csv_path, seed=42):
    """Create a small CSV of short text sentences."""
    rng = np.random.default_rng(seed)

    subjects = ["the cat", "a dog", "the bird", "a fish", "the rabbit",
                "a boy", "the girl", "a cat", "the dog", "a bird"]
    verbs = ["sat", "ran", "jumped", "walked", "slept", "ate", "played",
             "sang", "danced", "swam"]
    objects = ["on the mat", "in the park", "by the tree", "near the house",
               "under the table", "over the fence", "through the door",
               "around the room", "across the field", "into the water"]
    extras = ["", " quickly", " slowly", " happily", " quietly",
              " very fast", " this morning", " right now", " again"]

    rows = []
    for _ in range(500):
        subj = rng.choice(subjects)
        verb = rng.choice(verbs)
        obj = rng.choice(objects)
        extra = rng.choice(extras)
        # Add a period at the end to mark sentence boundaries
        sentence = f"{subj} {verb} {obj}{extra}."
        rows.append({"text": sentence})

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    return df

script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "text_sentences.csv")

print("--- Loading / Generating Text CSV Dataset ---")
if os.path.exists(csv_path):
    print(f"Found existing text CSV, loading: {csv_path}")
    df = pd.read_csv(csv_path)
else:
    print("No text CSV found - generating one now...")
    df = generate_text_csv(csv_path)
    print(f"Text CSV saved to: {csv_path}")

print(f"Loaded {len(df)} sentences.")
print(f"\nSample sentences:")
for i in range(5):
    print(f"  {i+1}. \"{df['text'].iloc[i]}\"")
print()

# =====================================================================
# 3. Building the Character-Level Vocabulary
# =====================================================================
# Every unique character in our corpus gets an integer ID.
# This is TOKENIZATION at the character level.

all_text = " ".join(df["text"].tolist())
all_chars = sorted(set(all_text))
char_to_idx = {c: i for i, c in enumerate(all_chars)}
idx_to_char = {i: c for c, i in char_to_idx.items()}
vocab_size = len(all_chars)

print(f"Vocabulary: {vocab_size} unique characters")
print(f"Characters: {''.join(all_chars)}")
print()

# Show the mapping
print("Character -> Index mapping:")
for i, c in enumerate(all_chars):
    display = repr(c) if c in (' ', '\n', '\t') else f"'{c}'"
    print(f"  {display:>6s} -> {i}")
print()

# =====================================================================
# 4. Creating Training Pairs (Sliding Window)
# =====================================================================
# Convert all text to token IDs, then create input-target pairs.
# For each position i in the text:
#   input  = text[i : i + SEQ_LEN]     (a window of characters)
#   target = text[i + SEQ_LEN]          (the next character to predict)

SEQ_LEN = 20  # The RNN sees 20 characters, then predicts the 21st.

all_tokens = [char_to_idx[c] for c in all_text]

X_data = []
y_data = []
for i in range(len(all_tokens) - SEQ_LEN):
    X_data.append(all_tokens[i:i + SEQ_LEN])
    y_data.append(all_tokens[i + SEQ_LEN])

X_data = torch.tensor(X_data, dtype=torch.long)
y_data = torch.tensor(y_data, dtype=torch.long)

print(f"Training data: {len(X_data)} input-target pairs")
print(f"Each input is a window of {SEQ_LEN} characters.\n")

# Show a few training examples decoded back to text
print("First 5 training examples (decoded back to text):")
for i in range(5):
    input_text = "".join(idx_to_char[t.item()] for t in X_data[i])
    target_char = idx_to_char[y_data[i].item()]
    print(f"  Input: \"{input_text}\"  ->  Next: '{target_char}'")
print()

# =====================================================================
# 5. Building and Training the RNN
# =====================================================================
model = PyTorchRNN(vocab_size, embed_dim=64, hidden_dim=128)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.002)

loss_history = []

batch_size = 128
n_train = len(X_data)

print("Training PyTorch RNN on our text corpus for 40 rounds (epochs)...")
for epoch in range(1, 41):
    # Shuffle training data each epoch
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

    if epoch % 10 == 0:
        print(f"  Epoch {epoch}/40 - Loss: {avg_loss:.4f}")

print("Training complete!\n")

# =====================================================================
# 6. Generating Sentences from Seed Strings
# =====================================================================
seeds = [
    "the cat",
    "a dog ran",
    "the bird sat",
]

print("=" * 60)
print("              GENERATING TEXT FROM SEEDS")
print("=" * 60)
for seed in seeds:
    # Convert seed text to token IDs
    seed_tokens = [char_to_idx.get(c, 0) for c in seed]
    generated = model.generate(seed_tokens, max_new_tokens=40, temperature=0.5)
    gen_text = "".join(idx_to_char.get(t, '?') for t in generated)
    print(f"\n  Seed:    \"{seed}\"")
    print(f"  Output:  \"{gen_text}\"")
print("\n" + "=" * 60)

# =====================================================================
# 7. Plotting the Loss Curve (Using Matplotlib)
# =====================================================================
fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
ax.plot(range(1, 41), loss_history, label="Training Loss", color="royalblue", linewidth=2.5)
ax.set_title("PyTorch RNN Loss Curve (Character-Level Text Prediction)", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Epoch", fontsize=12)
ax.set_ylabel("Loss (Error)", fontsize=12)
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(fontsize=10)

plot_path = os.path.join(script_dir, "pytorch_csv_loss_curve.png")
fig.savefig(plot_path, dpi=300)
plt.close(fig)

print(f"\nLoss curve plot saved to: {plot_path}")
