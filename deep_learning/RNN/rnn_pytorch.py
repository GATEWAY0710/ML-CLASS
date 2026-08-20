import torch
import torch.nn as nn


class PyTorchRNN(nn.Module):
    """
    Hey there! Welcome to the PyTorch Recurrent Neural Network (RNN) Model!

    So far we used:
      - MLPs: teams of neurons in rows, every neuron talks to every neuron
        in the next row. Great for tables of numbers.
      - CNNs: sliding pattern detectors over IMAGES, finding edges, curves,
        and bigger patterns. Great for pictures.

    But what about TEXT? Words and characters come in a specific ORDER.
    "dog bites man" and "man bites dog" have the same words but VERY
    different meanings! An MLP or CNN does not naturally understand ORDER.

    An RNN fixes this by reading one token at a time, left to right, and
    keeping a HIDDEN STATE - a running summary of everything it has seen
    so far. Think of it like reading a sentence: by the time you reach the
    last word, you remember the earlier words because they shaped your
    understanding.

    Here is the step-by-step flow:

    1. TOKENIZATION: Break text into individual pieces.
       "hello" -> ['h', 'e', 'l', 'l', 'o'] -> [7, 4, 11, 11, 14]
       Each character gets a unique integer ID from our vocabulary.

    2. EMBEDDING: Turn each integer into a dense vector of numbers.
       The integer 7 becomes [0.12, -0.54, 0.33, ...] (e.g. 64 numbers).
       Why? Integers are arbitrary labels. Embeddings LEARN relationships:
       "a" and "the" might end up close together because they are both
       articles, while "z" is far away.

    3. RNN (the core): Process one embedded token at a time.
       At each time step t:
         new_hidden = tanh(W_hh * old_hidden + W_xh * embedded_token + bias)
       The hidden state ACCUMULATES context. After reading "The cat sat on
       the ", the hidden state "knows" we are describing a scene with a cat.

    4. NEXT-TOKEN PREDICTION: The final hidden state is fed into a linear
       layer that produces a score (logit) for EVERY token in the vocabulary.
       The highest score = the model's guess for what comes next.

    5. GENERATION (autoregressive): To generate text:
       - Give the model a seed: "hel"
       - It predicts the next character: "l" (so we have "hell")
       - Feed "hell" back in, predict: "o" (so we have "hello")
       - Feed "hello" back in, predict: " " (so we have "hello ")
       - Keep going! The model generates one token at a time,
         each prediction depends on everything before it.

    This is exactly how GPT and other language models work - just much bigger!
    """

    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Embedding: converts integer token IDs into dense vectors.
        # Instead of a one-hot vector of size vocab_size (mostly zeros),
        # each token becomes a compact vector of size embed_dim.
        # These vectors are LEARNED during training.
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # The core RNN: reads one embedded token at a time.
        # input_size = embed_dim (each token is an embed_dim-sized vector)
        # hidden_size = hidden_dim (the "memory" is a hidden_dim-sized vector)
        # batch_first = True means input shape is (batch, seq_len, features)
        #   instead of (seq_len, batch, features) - easier to work with.
        self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)

        # Linear layer: maps the final hidden state to a score for each token.
        # If vocab_size = 30, this outputs 30 numbers - one per token.
        # The highest number is the model's prediction for "what comes next."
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

        # Step 2: Feed the sequence through the RNN.
        # out contains the hidden state at EVERY time step (batch, seq_len, hidden_dim).
        # h_n contains ONLY the final hidden state (1, batch, hidden_dim).
        # We use h_n[-1] - the final hidden state after reading the whole sequence.
        out, h_n = self.rnn(embedded)

        # Step 3: Take the last hidden state - this is the RNN's "summary"
        # of the entire input sequence. It has "absorbed" all the context.
        last_hidden = h_n[-1]  # (batch, hidden_dim)

        # Step 4: Predict the next token from the summary.
        # (batch, hidden_dim) -> (batch, vocab_size)
        logits = self.fc(last_hidden)
        return logits

    @torch.no_grad()
    def generate(self, start_tokens, max_new_tokens, temperature=1.0, device='cpu'):
        """
        Autoregressive text generation: predict one token, feed it back,
        predict the next, and repeat.

        Parameters:
            start_tokens (list[int]): The seed token IDs to start from.
            max_new_tokens (int): How many new tokens to generate.
            temperature (float): Controls randomness.
                0.0 = always pick the most likely token (deterministic).
                1.0 = sample from the model's true probabilities.
                >1.0 = more random/creative.
            device: The device to run on.

        Returns:
            list[int]: The full token sequence (seed + generated).
        """
        self.eval()
        tokens = list(start_tokens)

        for _ in range(max_new_tokens):
            # Turn the current sequence into a tensor of shape (1, seq_len)
            x = torch.tensor([tokens], dtype=torch.long, device=device)

            # Get predictions for the next token
            logits = self.forward(x)  # (1, vocab_size) — already the next-token prediction

            # Apply temperature: scale logits before softmax
            logits = logits / max(temperature, 1e-8)
            probs = torch.softmax(logits, dim=-1)

            # Sample from the probability distribution
            next_token = torch.multinomial(probs, num_samples=1).item()

            tokens.append(next_token)

        return tokens
