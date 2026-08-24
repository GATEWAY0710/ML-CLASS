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
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128,
                 num_heads=4, num_layers=3, max_seq_len=60):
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
# 2. Loading the Real Text Corpus
# =====================================================================
script_dir = os.path.dirname(os.path.abspath(__file__))
cache_path = os.path.join(script_dir, "alice_corpus.txt")

print("--- Loading Real Text Corpus ---")

if os.path.exists(cache_path):
    print(f"Loading cached corpus from: {cache_path}")
    with open(cache_path, 'r', encoding='utf-8') as f:
        raw_text = f.read()
else:
    print(f"Downloading Alice in Wonderland from Project Gutenberg...")
    import urllib.request
    CORPUS_URL = "https://www.gutenberg.org/files/11/11-0.txt"
    try:
        with urllib.request.urlopen(CORPUS_URL) as response:
            raw_text = response.read().decode('utf-8')
        with open(cache_path, 'w', encoding='utf-8') as f:
            f.write(raw_text)
        print(f"Corpus cached to: {cache_path}")
    except Exception as e:
        print(f"Download failed ({e}), using built-in fallback text.")
        raw_text = """Alice was beginning to get very tired of sitting by her sister on the
bank, and of having nothing to do: once or twice she had peeped into
the book her sister was reading, but it had no pictures or conversations in
it, 'and what is the use of a book,' thought Alice 'without pictures or
conversations?' So she was considering in her own mind (as well as she
could, for the hot day made her feel very sleepy and stupid), whether the
pleasure of making a daisy-chain would be worth the trouble of getting up
and picking the daisies, when suddenly a White Rabbit with pink eyes ran
close by her. There was nothing so very remarkable in that; nor did Alice
think it so very much out of the way to hear the Rabbit say to itself,
'Oh dear! Oh dear! I shall be late!' (when she thought it over afterwards,
it occurred to her that she ought to have wondered at this, but at the time
it all seemed quite natural); but when the Rabbit actually took a watch out
of its waistcoat-pocket, and looked at it, and then hurried on, Alice started
to her feet, for it flashed across her mind that she had never before seen
a rabbit with either a waistcoat-pocket, or a watch to take out of it, and
burning with curiosity, she ran across the field after it, and fortunately
was just in time to see it pop down a large rabbit-hole under the hedge.
In another moment down went Alice after it, never once considering how in
the world she was to get out again. The rabbit-hole went straight on like a
tunnel for some way, and then dipped suddenly down, so suddenly that Alice
had not a moment to think about stopping herself before she found herself
falling down a very deep well. Either the well was very deep, or she fell
very slowly, for she had plenty of time as she went down to look about her
and to wonder what was going to happen next. First, she tried to look down
and make out what she was coming to, but it was too dark to see anything;
then, she looked at the sides of the well, and noticed that they were filled
with cupboards and book-shelves; here and there she saw maps and pictures
hung upon pegs. She took down a jar from one of the shelves as she passed;
it was labelled 'ORANGE MARMALADE', but to her great disappointment it was
empty: she did not like to drop the jar for fear of killing somebody, so
managed to put it into one of the cupboards as she fell past it. 'Well!'
thought Alice to herself, 'after a fall like this, I shall think nothing of
tumbling down stairs! How brave they'll all think me at home! Why, I wouldn't
say anything about it, even if I fell off the top of the house!' (which was
very likely true.) Down, down, down. Would the fall never come to an end?
'I wonder how many miles I've fallen by this time?' she said aloud. 'I must
be getting somewhere near the centre of the earth. Let me see: that would be
four thousand miles down, I think—' (yes, that's about the right distance—)
'but then I wonder what latitude I'm in? (latitude or longitude, though,'
said Alice) 'I don't know the least what latitude is, but what a beautiful
name!'"""

start_marker = "Alice was beginning"
end_marker = "*** END OF THE PROJECT GUTENBERG"
if start_marker in raw_text:
    start_idx = raw_text.index(start_marker)
    raw_text = raw_text[start_idx:]
if end_marker in raw_text:
    end_idx = raw_text.index(end_marker)
    raw_text = raw_text[:end_idx]

text = raw_text.lower()

print(f"Corpus loaded: {len(text)} characters")
print(f"\nFirst 500 characters of the corpus:")
print(f"  \"{text[:500]}...\"")
print()

# =====================================================================
# 3. Building the Character-Level Vocabulary
# =====================================================================
all_chars = sorted(set(text))
char_to_idx = {c: i for i, c in enumerate(all_chars)}
idx_to_char = {i: c for c, i in char_to_idx.items()}
vocab_size = len(all_chars)

print(f"Vocabulary: {vocab_size} unique characters")
print()

# =====================================================================
# 4. Creating Training Pairs (Sliding Window)
# =====================================================================
SEQ_LEN = 50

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
# 5. Building and Training the Transformer
# =====================================================================
model = PyTorchTransformer(
    vocab_size, embed_dim=64, hidden_dim=128,
    num_heads=4, num_layers=3, max_seq_len=60
)

total_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {total_params:,}\n")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

loss_history = []

batch_size = 256
n_train = len(X_data)

print("Training PyTorch Transformer on Alice in Wonderland for 20 rounds (epochs)...")
for epoch in range(1, 21):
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
        print(f"  Epoch {epoch}/20 - Loss: {avg_loss:.4f}")

print("Training complete!\n")

# =====================================================================
# 6. Generating Text from the Trained Transformer
# =====================================================================
seeds = [
    "alice",
    "the rabbit",
    "down the",
    "she saw",
]

print("=" * 60)
print("    GENERATING TEXT FROM THE TRAINED TRANSFORMER")
print("=" * 60)
print("(Temperature 0.5 = focused, 1.2 = creative)\n")

for seed in seeds:
    seed_tokens = [char_to_idx.get(c, 0) for c in seed]

    gen_focused = model.generate(seed_tokens, max_new_tokens=100, temperature=0.5)
    text_focused = "".join(idx_to_char.get(t, '?') for t in gen_focused)

    gen_creative = model.generate(seed_tokens, max_new_tokens=100, temperature=1.2)
    text_creative = "".join(idx_to_char.get(t, '?') for t in gen_creative)

    print(f"  Seed: \"{seed}\"")
    print(f"  Focused (temp=0.5):   \"{text_focused}\"")
    print(f"  Creative (temp=1.2):  \"{text_creative}\"")
    print()

print("=" * 60)

# =====================================================================
# 7. Plotting the Loss Curve
# =====================================================================
fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
ax.plot(range(1, 21), loss_history, label="Training Loss", color="crimson", linewidth=2.5)
ax.set_title("PyTorch Transformer Loss Curve (Alice in Wonderland Character-Level LM)",
             fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Epoch", fontsize=12)
ax.set_ylabel("Loss (Error)", fontsize=12)
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(fontsize=10)

plot_path = os.path.join(script_dir, "pytorch_alice_loss_curve.png")
fig.savefig(plot_path, dpi=300)
plt.close(fig)

print(f"\nLoss curve plot saved to: {plot_path}")
