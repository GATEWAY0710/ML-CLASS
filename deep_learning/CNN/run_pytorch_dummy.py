import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# =====================================================================
# 1. Defining the CNN Architecture Directly
# =====================================================================
class PyTorchCNN(nn.Module):
    def __init__(self, num_classes, input_channels=1, input_h=5, input_w=5):
        super().__init__()
        # 32 "pattern detectives" sliding a 3x3 window (padding keeps size)
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        # 64 detectives looking for patterns made of patterns
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        # Shrink the grid by half
        self.pool = nn.MaxPool2d(2)
        # Unwrap the feature maps into one long line
        self.flatten = nn.Flatten()
        # Count how many numbers the line will contain (64 maps x height x width)
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, input_h, input_w)
            flat_size = self.flatten(
                self.pool(self.conv2(self.pool(self.conv1(dummy))))
            ).shape[1]
        # The "thinking" (MLP) part + the final scores
        self.fc1 = nn.Linear(flat_size, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        out = torch.relu(self.conv1(x))
        out = self.pool(out)
        out = torch.relu(self.conv2(out))
        out = self.pool(out)
        out = self.flatten(out)
        out = torch.relu(self.fc1(out))
        out = self.fc2(out)
        return out

# Set random seeds for predictability
np.random.seed(42)
torch.manual_seed(42)

# =====================================================================
# 1. Creating a Simple Manual Dataset (No Sklearn!)
# =====================================================================
# This time we are NOT predicting exam scores. We are teaching a CNN to
# READ LETTERS! We will hand-draw 3 letters on a tiny 5x5 pixel grid:
#   - Letter T (label 0)
#   - Letter L (label 1)
#   - Letter X (label 2)
#
# On the grid: 1 = ink (the pen touched the paper), 0 = blank paper.
def make_letter():
    return {
        'T': np.array([
            [1, 1, 1, 1, 1],
            [0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0],
        ], dtype=np.float32),
        'L': np.array([
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1],
        ], dtype=np.float32),
        'X': np.array([
            [1, 0, 0, 0, 1],
            [0, 1, 0, 1, 0],
            [0, 0, 1, 0, 0],
            [0, 1, 0, 1, 0],
            [1, 0, 0, 0, 1],
        ], dtype=np.float32),
    }

# A helper that slides a letter one or more pixels (like the student drew it
# slightly out of place - the CNN should still recognize it!)
def shift(grid, dr, dc):
    out = np.zeros_like(grid)
    src_r0 = max(0, -dr)
    src_c0 = max(0, -dc)
    dst_r0 = max(0, dr)
    dst_c0 = max(0, dc)
    h = min(grid.shape[0] - dst_r0, grid.shape[0] - src_r0)
    w = min(grid.shape[1] - dst_c0, grid.shape[1] - src_c0)
    out[dst_r0:dst_r0 + h, dst_c0:dst_c0 + w] = grid[src_r0:src_r0 + h, src_c0:src_c0 + w]
    return out

# A helper to "print" a letter so we can SEE what the CNN is looking at
def print_letter(name, grid):
    print(f"  {name}:")
    for row in grid:
        print("    " + " ".join("#" if v > 0.5 else "." for v in row))

letters = make_letter()

# Build the training set: each letter drawn in EVERY position of the grid.
# For each letter we place it at 9 different spots (shifts from -1 to +1 in
# both directions) = 27 images. Why? Because handwriting is never perfectly
# centered - and we want the CNN to learn "a T is a T wherever it is drawn".
X_dummy = []
y_dummy = []
for i, key in enumerate(['T', 'L', 'X']):
    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            X_dummy.append(shift(letters[key], dr, dc))
            y_dummy.append(i)
X_dummy = np.stack(X_dummy).astype(np.float32)
y_dummy = np.array(y_dummy, dtype=np.int64)

print("=====================================================================")
print("                      OUR DUMMY LETTER DATASET                       ")
print("=====================================================================")
print("Here are the 3 base letters (each also exists shifted into")
print("9 different positions -> 27 training images total):")
for i, key in enumerate(['T', 'L', 'X']):
    print_letter(f"Letter {key}", letters[key])
print("=====================================================================\n")

# Convert numpy arrays to PyTorch Tensors.
# A CNN wants the image as (batch, channels, height, width):
#   - 6 images, 1 color channel (black & white), 5x5 pixels.
X_dummy_t = torch.tensor(X_dummy, dtype=torch.float32).unsqueeze(1)
y_dummy_t = torch.tensor(y_dummy, dtype=torch.long)

# =====================================================================
# 2. Setting up our PyTorch CNN
# =====================================================================
# Output size: 3 (scores for T, L, X). Input is a 5x5 single-channel image.
model = PyTorchCNN(num_classes=3, input_h=5, input_w=5)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# =====================================================================
# 3. Training the Model
# =====================================================================
print("Training the PyTorch CNN on our dummy letter dataset...")
for epoch in range(1, 101):
    # Reset gradients
    optimizer.zero_grad()

    # Forward pass: guess the letters
    outputs = model(X_dummy_t)

    # Calculate error
    loss = criterion(outputs, y_dummy_t)

    # Backpropagation: calculate adjustments
    loss.backward()

    # Tweak the weights
    optimizer.step()

    if epoch % 20 == 0:
        print(f"  Epoch {epoch}/100 - Loss: {loss.item():.4f}")
print("Training complete!\n")

# =====================================================================
# 4. Testing on New Letters
# =====================================================================
# New "handwriting": the same letters, but drawn SLOPPILY - a thicker bar
# here, a shorter line there. The CNN must still read them!
sloppy = {
    'T': np.array([
        [0, 0, 1, 0, 0],
        [1, 1, 1, 1, 1],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
    ], dtype=np.float32),
    'L': np.array([
        [1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [1, 1, 1, 0, 0],
    ], dtype=np.float32),
    'X': np.array([
        [1, 0, 0, 0, 1],
        [0, 1, 1, 1, 0],
        [0, 0, 1, 0, 0],
        [0, 1, 0, 1, 0],
        [1, 0, 0, 0, 1],
    ], dtype=np.float32),
}

test_letters = [
    ("T with a thick middle", sloppy['T'], 0),
    ("L with a short base",   sloppy['L'], 1),
    ("X with a thick middle", sloppy['X'], 2),
]

print("=====================================================================")
print("                      TESTING NEW LETTERS                            ")
print("=====================================================================")
for name, grid, true_label in test_letters:
    sample = torch.tensor(grid, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        scores = model(sample)
        pred = torch.argmax(scores, dim=1).item()
    print_letter(name, grid)
    print(f"  -> Model predicts: letter {'T' if pred == 0 else 'L' if pred == 1 else 'X'}"
          f" (true: {'T' if true_label == 0 else 'L' if true_label == 1 else 'X'})\n")
print("=====================================================================")
