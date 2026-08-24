import math
import torch
import torch.nn as nn


class PyTorchTransformer(nn.Module):
    """
    Hey there! Welcome to the PyTorch Transformer Model!

    In the RNN and LSTM sections, we processed sequences ONE TOKEN AT A TIME,
    left to right. The model read token 1, updated its memory, read token 2,
    updated its memory, and so on. This is intuitive but has two big problems:

    PROBLEM 1: SLOW — Token 100 MUST wait for tokens 1-99 to be processed
    first. You cannot parallelize. On modern GPUs with thousands of cores,
    this wastes enormous compute power.

    PROBLEM 2: DISTANCE — Even with LSTM's cell state, information from token 1
    must travel through 99 updates to reach token 100. Each update introduces
    noise. After enough steps, the signal degrades.

    THE TRANSFORMER FIXES BOTH by processing ALL tokens SIMULTANEOUSLY using
    a mechanism called SELF-ATTENTION.

    ---
    SELF-ATTENTION: The Big Idea

    Instead of reading tokens one by one, self-attention lets EVERY token
    look at EVERY OTHER TOKEN at the same time and compute a "relevance score."

    Example: "The cat sat on the mat because it was tired"

    When processing "it", self-attention computes a relevance score between
    "it" and EVERY other word:
        "The"  → 0.1  (low — not relevant)
        "cat"  → 0.7  (HIGH — "it" refers to the cat!)
        "sat"  → 0.1
        "on"   → 0.05
        "the"  → 0.05
        "mat"  → 0.3  (moderate — the mat is nearby)
        ...
        "tired" → 0.5 (relevant — explains WHY the cat is "it")

    Then "it" creates a NEW representation that is a weighted combination
    of all words, weighted by these relevance scores. The result: "it" now
    "knows" it refers to "cat" — directly, in ONE step, regardless of distance.

    ---
    QUERY, KEY, VALUE: How Attention Computes Relevance

    Think of it like a library search:

    QUERY: "What am I looking for?" — Each token creates a query vector
           that describes what information it NEEDS.
    KEY:   "What do I contain?" — Each token creates a key vector that
           describes what information it OFFERS.
    VALUE: "What is my actual content?" — Each token creates a value vector
           that holds its actual information.

    The attention process:
    1. Token "it" creates a QUERY: "I need to know what I refer to"
    2. Every token (including "it") creates a KEY: "Here is what I offer"
    3. "it"'s QUERY is compared to every token's KEY → relevance scores
    4. The scores become weights (via softmax)
    5. "it"'s new representation = weighted sum of all tokens' VALUES

    The math:
        Attention(Q, K, V) = softmax(Q · K^T / sqrt(d_k)) · V

    Where:
        Q · K^T     = dot product (how similar is each query to each key?)
        / sqrt(d_k) = scaling (prevents scores from getting too large)
        softmax      = converts scores to probabilities (sum to 1)
        · V          = weighted sum of values

    ---
    MULTI-HEAD ATTENTION: Multiple Perspectives

    One attention head might learn to track "what does this pronoun refer to?"
    Another might learn "what is the grammatical subject?"
    Another might learn "what is the sentiment?"

    Multi-head attention runs MULTIPLE attention computations in parallel
    (like multiple spotlights looking at the sequence from different angles),
    then combines the results.

    In code: nn.MultiheadAttention(embed_dim, num_heads)

    ---
    POSITIONAL ENCODING: Knowing the Order

    Self-attention processes ALL tokens at once — it has no inherent sense
    of ORDER. "cat sat mat" and "mat sat cat" look the same to attention.

    We fix this by ADDING a positional encoding to each token's embedding.
    This is a vector that encodes WHERE the token is in the sequence
    (position 1, position 2, ...).

    We use LEARNED positional encodings (a simple lookup table) rather than
    fixed sinusoidal ones — easier to understand and works just as well for
    our purposes.

    ---
    THE TRANSFORMER BLOCK

    Each block has two sub-layers:

    1. Multi-Head Self-Attention
       + Add & Norm (residual connection + layer normalization)
    2. Feed-Forward Network (a small MLP applied to each position)
       + Add & Norm

    The residual connections help gradients flow during training.
    Layer normalization stabilizes training.

    We stack N blocks on top of each other (N=2 for small tasks, N=4+ for
    larger ones).

    ---
    CAUSAL MASKING: Preventing Cheating

    For NEXT-TOKEN PREDICTION, token at position 5 should only attend to
    positions 1-5 (not position 6, 7, 8... which are "the future").

    We use a CAUSAL MASK that sets all "future" attention scores to
    negative infinity, so softmax turns them into zero. This ensures the
    model cannot cheat by peeking at the answer.

    This is how GPT works: it is a decoder-only transformer with causal masking.

    ---
    SUMMARY: RNN vs LSTM vs TRANSFORMER

    RNN:        reads tokens one by one, forgets long ago
    LSTM:       reads tokens one by one, remembers longer with gates
    Transformer: reads ALL tokens at once, attends to everything directly
    """

    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128,
                 num_heads=4, num_layers=2, max_seq_len=100):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len

        # Token embedding: converts integer IDs to dense vectors
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # Learned positional encoding: a lookup table of position vectors.
        # Position 0 gets one vector, position 1 gets another, etc.
        # These are ADDED to the token embeddings to inject order information.
        self.pos_embedding = nn.Embedding(max_seq_len, embed_dim)

        # Transformer Encoder: a stack of transformer blocks.
        # Each block contains:
        #   1. Multi-head self-attention + residual + layer norm
        #   2. Feed-forward network + residual + layer norm
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            batch_first=True,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output layer: maps final representation to vocabulary logits
        self.fc = nn.Linear(embed_dim, vocab_size)

    def _generate_causal_mask(self, seq_len, device):
        """
        Create a causal (look-ahead) mask.

        This is a square matrix where mask[i][j] = -inf if j > i,
        meaning token i CANNOT attend to token j if j comes after i.

        Example for seq_len=4:
            [[  0, -inf, -inf, -inf],
             [  0,    0, -inf, -inf],
             [  0,    0,    0, -inf],
             [  0,    0,    0,    0 ]]

        After applying softmax, -inf becomes 0 — future tokens are invisible.
        """
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask

    def forward(self, x):
        """
        The Forward Pass: process all tokens simultaneously with self-attention.

        Parameters:
            x (torch.Tensor): Input token IDs, shape (batch, seq_len).

        Returns:
            torch.Tensor: Logits for each token, shape (batch, vocab_size).
        """
        batch_size, seq_len = x.shape

        # Step 1: Embed tokens
        # (batch, seq_len) -> (batch, seq_len, embed_dim)
        token_emb = self.embedding(x)

        # Step 2: Add positional encodings
        # Create position indices [0, 1, 2, ..., seq_len-1]
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        pos_emb = self.pos_embedding(positions)

        # Step 3: Combine token + position embeddings
        # Each token vector now contains BOTH its meaning AND its position
        embedded = token_emb + pos_emb

        # Step 4: Apply causal mask so tokens cannot attend to future positions
        causal_mask = self._generate_causal_mask(seq_len, x.device)

        # Step 5: Pass through transformer blocks
        # Self-attention + feed-forward, repeated num_layers times
        out = self.transformer(embedded, mask=causal_mask)

        # Step 6: Take the LAST position's output for next-token prediction
        # out[:, -1, :] = the representation of the last token,
        # which has attended to ALL previous tokens.
        last_hidden = out[:, -1, :]  # (batch, embed_dim)

        # Step 7: Predict the next token
        logits = self.fc(last_hidden)  # (batch, vocab_size)
        return logits

    @torch.no_grad()
    def generate(self, start_tokens, max_new_tokens, temperature=1.0, device='cpu'):
        """
        Autoregressive text generation: same concept as RNN/LSTM,
        but each forward pass processes the ENTIRE sequence at once
        (much faster than sequential processing for long sequences).

        Parameters:
            start_tokens (list[int]): The seed token IDs.
            max_new_tokens (int): How many new tokens to generate.
            temperature (float): Controls randomness.
            device: The device to run on.

        Returns:
            list[int]: The full token sequence (seed + generated).
        """
        self.eval()
        tokens = list(start_tokens)

        for _ in range(max_new_tokens):
            # Truncate to max_seq_len if sequence gets too long
            input_tokens = tokens[-self.max_seq_len:]
            x = torch.tensor([input_tokens], dtype=torch.long, device=device)
            logits = self.forward(x)  # (1, vocab_size)
            logits = logits / max(temperature, 1e-8)
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).item()
            tokens.append(next_token)

        return tokens
