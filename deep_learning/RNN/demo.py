import torch
import torch.nn as nn

# --- 1. THE MODEL CLASS (Your exact structure) ---
class PyTorchRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=3, hidden_dim=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        print(f"\n[1] INPUT (Token IDs) shape: {x.shape}")
        print(f"    Value: {x.tolist()}")

        embedded = self.embedding(x)
        print(f"\n[2] AFTER EMBEDDING (Translator) shape: {embedded.shape}")
        print("    Value (Coordinates for each letter):")
        print(embedded.detach().numpy())

        out, h_n = self.rnn(embedded)
        print(f"\n[3] RNN OUTPUTS:")
        print(f"    All hidden states ('out') shape: {out.shape}")
        print(f"    Final hidden state ('h_n') shape: {h_n.shape}")

        last_hidden = h_n[-1]
        print(f"\n[4] FINAL MEMORY PAGE ('last_hidden') shape: {last_hidden.shape}")
        print(f"    Value: {last_hidden.detach().numpy()}")

        logits = self.fc(last_hidden)
        print(f"\n[5] RAW SCOREBOARD ('logits') shape: {logits.shape}")
        print("    Value (Raw scores for H, E, L, O, Space):")
        print(logits.detach().numpy())
        return logits

# --- 2. THE LIVE DEMO SETUP ---

# Vocabulary Map:
# 'H'=0, 'E'=1, 'L'=2, 'O'=3, ' '=4
char_to_id = {'H': 0, 'E': 1, 'L': 2, 'O': 3, ' ': 4}
id_to_char = {v: k for k, v in char_to_id.items()}
vocab_size = len(char_to_id)

# Initialize model with small dimensions so it is readable on screen
torch.manual_seed(42) # Keeps the random numbers identical every run
model = PyTorchRNN(vocab_size=vocab_size, embed_dim=3, hidden_dim=4)

# Prepare input text: "HELL"
input_text = "HELL"
input_ids = [char_to_id[char] for char in input_text]

# Convert to PyTorch tensor with a batch dimension: shape (1, 4)
x = torch.tensor([input_ids], dtype=torch.long)

# Run the forward pass to see the printouts
print("=== TRACING THE FORWARD PASS ===")
logits = model(x)

# --- 3. FINAL SAMPLING (The Dice Roll) ---
print("\n=== THE GUESSING STEP ===")

# Turn scores into percentages using Softmax
probs = torch.softmax(logits, dim=-1)
print(f"[6] PROBABILITIES (Percentages) shape: {probs.shape}")
for idx, p in enumerate(probs[0]):
    print(f"    Letter '{id_to_char[idx]}': {p.item()*100:.2f}%")

# Roll the weighted dice
next_token = torch.multinomial(probs, num_samples=1).item()
print(f"\n[7] DICE ROLL RESULT: Token ID {next_token} -> Letter '{id_to_char[next_token]}'")
print(f"    Resulting text: \"{input_text + id_to_char[next_token]}\"")
