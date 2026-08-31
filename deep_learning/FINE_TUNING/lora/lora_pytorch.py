import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """
    Hey there! Welcome to LoRA (Low-Rank Adaptation)!

    In the basic fine-tuning section, we learned two approaches:
      - FULL FINE-TUNING: train ALL parameters (expensive)
      - FEATURE EXTRACTION: freeze everything, train head only (limited)

    LoRA is a THIRD approach that gives us the best of both worlds:
      - We can adapt the model to a new task (like full fine-tuning)
      - But we only train a tiny fraction of parameters (like feature extraction)

    ---
    THE PROBLEM WITH FULL FINE-TUNING

    A large model like GPT-2 has ~124 million parameters. Fine-tuning all
    of them requires:
      - Storing the full model in memory (124M params x 4 bytes = ~500MB)
      - Storing gradients for all 124M params (another ~500MB)
      - Storing optimizer state (Adam stores 2 more copies: ~1GB)
      - Total: ~2GB+ just for a small model

    For a 7B model, this becomes ~28GB+ — too much for a consumer GPU.

    ---
    THE KEY INSIGHT: WEIGHT UPDATES ARE LOW-RANK

    When you fine-tune a model, the CHANGE in weights (delta W) is small.
    Research (Hu et al., 2021) showed that these weight updates have a
    LOW-RANK structure — they can be approximated by the product of two
    small matrices.

    Instead of updating the full weight matrix W (shape d x d),
    we learn a small update:
        W_new = W + BA

    Where:
        W = original frozen weights (d x d) — NEVER updated
        A = small matrix (r x d) — trained
        B = small matrix (d x r) — trained
        r = rank (a small number, e.g., 8)

    If d = 1024 and r = 8:
        W has 1024 x 1024 = 1,048,576 parameters
        A has 8 x 1024 = 8,192 parameters
        B has 1024 x 8 = 8,192 parameters
        Total trainable: 16,384 parameters (1.5% of W!)

    ---
    THE FORWARD PASS

    Original:      h = W · x
    With LoRA:     h = W · x + (B · A) · x

    The base model W is frozen. Only A and B are trained.
    The LoRA path (B·A) adds a small learned adjustment.

    ---
    WHY THIS WORKS

    The pre-trained model W already knows how to process text/images.
    Fine-tuning only needs to make SMALL adjustments for the new task.
    These adjustments are low-rank — they can be captured by a small
    number of directions (rank r).

    ---
    RANK (r) AND ALPHA

    r (rank): The size of the small matrices. Higher r = more capacity
              to adapt, but more parameters. Typical values: 4, 8, 16, 32.

    alpha: A scaling factor. The LoRA output is scaled by alpha/r.
           Higher alpha = stronger adaptation. Typical: 16, 32.

    ---
    MERGING LORA WEIGHTS

    After training, we can MERGE the LoRA weights into the base model:
        W_new = W + (alpha/r) * B · A

    This gives us a single weight matrix with NO extra computation at
    inference time. The model runs just as fast as the original.

    ---
    MEMORY SAVINGS

    For a 7B model with LoRA (r=8 on attention layers):
      - Trainable parameters: ~0.1% (a few million)
      - Memory for gradients/optimizer: tiny
      - The frozen base model still needs to be in memory, but we don't
        store gradients or optimizer state for it.

    This is why LoRA lets us fine-tune huge models on consumer GPUs.
    """

    def __init__(self, in_features, out_features, rank=8, alpha=16):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha

        # The original weight matrix (frozen - never updated)
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        self.bias = nn.Parameter(torch.zeros(out_features))

        # LoRA matrices (trainable)
        # A: (rank, in_features) - initialized small
        # B: (out_features, rank) - initialized to zero
        # B starts at zero so LoRA has NO effect initially (h = W·x)
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

        # Freeze the original weight
        self.weight.requires_grad = False
        self.bias.requires_grad = False

    def forward(self, x):
        # Original path: W · x
        base = torch.nn.functional.linear(x, self.weight, self.bias)

        # LoRA path: (alpha/r) * (B · A) · x
        lora = (self.alpha / self.rank) * torch.nn.functional.linear(
            torch.nn.functional.linear(x, self.lora_A), self.lora_B
        )

        return base + lora

    def merge(self):
        """Merge LoRA weights into the base weight (for inference)."""
        with torch.no_grad():
            merged = self.weight + (self.alpha / self.rank) * (self.lora_B @ self.lora_A)
            self.weight.copy_(merged)
            # After merging, LoRA has no additional effect
            self.lora_A.zero_()
            self.lora_B.zero_()


def apply_lora(model, target_modules, rank=8, alpha=16):
    """
    Replace target linear layers in a model with LoRA versions.

    This is a simplified version of what the `peft` library does.
    In the run scripts, we use `peft` which handles this automatically.

    Parameters:
        model: The model to modify.
        target_modules: List of layer names to apply LoRA to.
        rank: LoRA rank.
        alpha: LoRA scaling factor.
    """
    for name, module in model.named_modules():
        if name in target_modules and isinstance(module, nn.Linear):
            lora_layer = LoRALinear(
                module.in_features, module.out_features, rank, alpha
            )
            # Copy the original weights
            lora_layer.weight.data.copy_(module.weight.data)
            lora_layer.bias.data.copy_(module.bias.data)
            # Replace the module
            parent = model
            parts = name.split('.')
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], lora_layer)
    return model
