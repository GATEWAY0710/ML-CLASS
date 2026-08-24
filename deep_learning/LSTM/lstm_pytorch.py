import torch
import torch.nn as nn


class PyTorchLSTM(nn.Module):
    """
    Hey there! Welcome to the PyTorch LSTM (Long Short-Term Memory) Model!

    In the RNN section we learned how a Recurrent Neural Network reads
    sequences one token at a time, keeping a HIDDEN STATE as memory.
    But vanilla RNNs have a serious problem: VANISHING GRADIENTS.

    Here is the problem in plain English:
    When a sequence is short (5-10 tokens), the RNN remembers everything.
    But when a sequence is long (50-100+ tokens), the RNN FORGETS what
    it saw at the beginning. Why? Because during training, the error
    signal (gradient) gets multiplied by small numbers at every time step.
    After 50 steps, the gradient is basically zero — the RNN cannot learn
    from tokens it saw long ago.

    Imagine reading a 200-page book, but by the time you reach page 150,
    you have completely forgotten what happened on page 1. That is what
    happens to a vanilla RNN with long sequences.

    AN LSTM FIXES THIS with three special mechanisms called GATES and a
    separate memory highway called the CELL STATE.

    ---
    THE CELL STATE (the conveyor belt):

    The cell state is a vector that runs straight through time with only
    minor modifications. Information can flow along it unchanged for many
    time steps — like a conveyor belt in a factory. This is how the LSTM
    remembers things from far back in the sequence.

    ---
    THE THREE GATES:

    Each time step, the LSTM decides three things using three "gates":

    1. FORGET GATE: "What should I throw away from my memory?"
       - Looks at the previous hidden state and the new input
       - Outputs a number between 0 and 1 for each piece of memory
       - 0 = completely forget this, 1 = keep this entirely
       - Example: reading "Alice went to the store and bought a cat.
         She named it Whiskers." When we reach "cat", the forget gate
         might start forgetting "went to the store" (no longer relevant).

    2. INPUT GATE: "What new information should I store?"
       - Decides which new values to write into the cell state
       - Example: when we read "Whiskers", the input gate stores the
         name — it is important for later (pronouns like "it" refer to it).

    3. OUTPUT GATE: "What should I output from my memory right now?"
       - Decides what part of the cell state to expose as the hidden state
       - Example: when predicting the next word after "She named it",
         the output gate releases the information about the cat's name.

    ---
    THE MATH (simplified):

    For each gate, we compute:
        gate = sigmoid(W * [h_{t-1}, x_t] + b)

    sigmoid outputs a value between 0 and 1 — a "soft switch":
        0.0 = gate is fully CLOSED (nothing passes through)
        0.5 = gate is half-open
        1.0 = gate is fully OPEN (everything passes through)

    Then:
        Forget gate:  f = sigmoid(W_f * [h_{t-1}, x_t] + b_f)
        Input gate:   i = sigmoid(W_i * [h_{t-1}, x_t] + b_i)
        Candidate:    c_tilde = tanh(W_c * [h_{t-1}, x_t] + b_c)
        Output gate:  o = sigmoid(W_o * [h_{t-1}, x_t] + b_o)

        Cell state update:  c_t = f * c_{t-1} + i * c_tilde
        Hidden state:       h_t = o * tanh(c_t)

    The key line is the cell state update:
        c_t = f * c_{t-1} + i * c_tilde
    The forget gate (f) scales the OLD memory, and the input gate (i)
    scales the NEW candidate. This is how information is kept or replaced.

    ---
    IN PRACTICE:

    You do NOT need to implement the gates yourself — PyTorch's nn.LSTM
    does it all. The only difference from nn.RNN is:

        self.rnn = nn.RNN(...)     ->  self.lstm = nn.LSTM(...)
        out, h_n = self.rnn(x)     ->  out, (h_n, c_n) = self.lstm(x)

    The LSTM returns TWO states: h_n (hidden) and c_n (cell state).
    Both are used internally; for text generation we use h_n just like before.

    ---
    WHEN TO USE LSTM vs RNN:

    - Short sequences (< 20 tokens):  RNN is fine, simpler, faster
    - Long sequences (20+ tokens):    LSTM is much better, actually remembers
    - Very long sequences (100+):     Consider Transformer models (the future!)
    """

    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # The key difference from RNN: nn.LSTM instead of nn.RNN.
        # Everything else (input sizes, batch_first) is identical.
        # nn.LSTM automatically builds the three gates and cell state.
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)

        # Linear layer: maps the final hidden state to vocabulary logits.
        # Same as RNN — we use h_n[-1] for prediction.
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        """
        The Forward Pass: reading a sequence and predicting the next token.

        Parameters:
            x (torch.Tensor): Input token IDs, shape (batch, seq_len).

        Returns:
            torch.Tensor: Logits for each token in vocabulary, shape (batch, vocab_size).
        """
        # Step 1: Convert integer tokens to dense vectors.
        # (batch, seq_len) -> (batch, seq_len, embed_dim)
        embedded = self.embedding(x)

        # Step 2: Feed the sequence through the LSTM.
        # out contains the hidden state at EVERY time step (batch, seq_len, hidden_dim).
        # (h_n, c_n) contains the final states:
        #   h_n = final hidden state (1, batch, hidden_dim) — same as RNN
        #   c_n = final cell state   (1, batch, hidden_dim) — NEW, the long-term memory
        out, (h_n, c_n) = self.lstm(embedded)

        # Step 3: Take the last hidden state for prediction.
        # Same as RNN — h_n carries the sequence summary.
        last_hidden = h_n[-1]  # (batch, hidden_dim)

        # Step 4: Predict the next token.
        logits = self.fc(last_hidden)
        return logits

    @torch.no_grad()
    def generate(self, start_tokens, max_new_tokens, temperature=1.0, device='cpu'):
        """
        Autoregressive text generation: same as RNN, one token at a time.

        Parameters:
            start_tokens (list[int]): The seed token IDs.
            max_new_tokens (int): How many new tokens to generate.
            temperature (float): Controls randomness (0.1=focused, 1.5=wild).
            device: The device to run on.

        Returns:
            list[int]: The full token sequence (seed + generated).
        """
        self.eval()
        tokens = list(start_tokens)

        for _ in range(max_new_tokens):
            x = torch.tensor([tokens], dtype=torch.long, device=device)
            logits = self.forward(x)  # (1, vocab_size) — already next-token prediction
            logits = logits / max(temperature, 1e-8)
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).item()
            tokens.append(next_token)

        return tokens
