import torch
import torch.nn as nn

class PyTorchCNN(nn.Module):
    """
    Hey there! Welcome to the PyTorch Convolutional Neural Network (CNN) Model!

    So far we used Multi-Layer Perceptrons (MLPs) - teams of kids in rows where
    every kid talks to EVERY kid in the next row. That is great for tables of
    numbers (wine traits, exam scores), but images are DIFFERENT:

    An image is a 2D grid of numbers, and pixels that are NEXT TO each other matter.
    If we flatten an image into one long line, the network forgets which pixels
    are neighbors... and we would need millions of wires!

    A CNN fixes this by NOT connecting every pixel to everything. Instead:
    1. CONV LAYER: A small window (3x3) slides over the image like a magnifying
       glass, looking for patterns (edges, curves). At every stop it computes
       ONE number: "how strongly did my pattern match HERE?" The result is a
       "feature map" = a map of WHERE that pattern was found in the image.
    2. RELU: The excitement switch (same as the MLP!). Negative signals become 0.
    3. POOLING: Shrinks the picture by keeping the strongest signal in each 2x2 block.
    4. FLATTEN: Unwraps the final cube of feature maps into one long line...
    5. DENSE LAYERS: ...and then it is just the MLP we already know! These
       thinking cells make the final decision (which letter this is).
    """
    def __init__(self, num_classes, input_channels=1, input_h=28, input_w=28):
        super().__init__()
        # conv1: 32 "pattern detectives" that each slide a small 3x3 window.
        # padding=1 keeps the image the same size (no shrinking).
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)

        # conv2: 64 detectives, now looking for patterns MADE OF patterns.
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)

        # MaxPooling: shrink the grid by half (keep the strongest signal per 2x2 block).
        self.pool = nn.MaxPool2d(2)

        # Flatten: unwrap the cube of feature maps into one long line.
        self.flatten = nn.Flatten()

        # Q: How many numbers will the line contain? It depends on the input size!
        #    (64 feature maps x height x width). Instead of doing the math by hand,
        #    we send a dummy image through the conv+pool part and COUNT the numbers.
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, input_h, input_w)
            flat_size = self.flatten(
                self.pool(self.conv2(self.pool(self.conv1(dummy))))
            ).shape[1]

        # Now the "thinking" (MLP) part: 128 thinking cells...
        self.fc1 = nn.Linear(flat_size, 128)
        # ...and the output layer: one score (logit) per class (A, B, C, ...).
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        """
        The Forward Pass: Moving information forward.

        Information goes from the raw pixel grid, through the sliding pattern
        detectors, gets shrunk, unwrapped into a line, and finally reaches the
        MLP part which makes the decision.

        Parameters:
            x (torch.Tensor): The input image(s), shape (batch, channels, height, width).
                              NOTE: PyTorch wants CHANNELS FIRST!

        Returns:
            torch.Tensor: The output scores (logits) for each letter.
        """
        # Step 1: Slide the first set of pattern detectors + flip excitement switches
        out = torch.relu(self.conv1(x))
        # Step 2: Shrink the grid by half (keep strongest signals)
        out = self.pool(out)
        # Step 3: Slide deeper pattern detectors (patterns made of patterns!)
        out = torch.relu(self.conv2(out))
        # Step 4: Shrink again
        out = self.pool(out)
        # Step 5: Unwrap the feature maps into one long line
        out = self.flatten(out)
        # Step 6: The MLP part - thinking cells
        out = torch.relu(self.fc1(out))
        # Step 7: Final scores (logits) for each letter
        out = self.fc2(out)
        return out
