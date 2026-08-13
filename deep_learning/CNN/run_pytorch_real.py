import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# =====================================================================
# 1. Defining the CNN Architecture Directly
# =====================================================================
class PyTorchCNN(nn.Module):
    def __init__(self, num_classes, input_channels=1, input_h=8, input_w=8):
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
# 1. Loading the Real Dataset (The Digits Dataset)
# =====================================================================
print("--- Loading Digits Dataset ---")
digits = load_digits()
X_digits = digits.images       # (1797 images, 8x8 pixels each)
y_digits = digits.target       # the true digit (0-9)

print(f"Digits dataset loaded: {X_digits.shape[0]} images, "
      f"{X_digits.shape[1]}x{X_digits.shape[2]} pixels each, "
      f"{len(np.unique(y_digits))} digit classes.")

# Split into Training (80%) and Testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X_digits, y_digits, test_size=0.2, random_state=42)

# Image pixels are already on the same scale (0 to 16), so unlike the wine
# features we do NOT need a StandardScaler. We just shrink them to 0-1:
X_train = X_train / 16.0
X_test = X_test / 16.0

# Convert to PyTorch Tensors. A CNN wants images as (batch, channels, height, width).
# PyTorch = CHANNELS FIRST, so each 8x8 image becomes (1, 8, 8).
X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)
y_test_t = torch.tensor(y_test, dtype=torch.long)

# =====================================================================
# 2. Build the CNN for Digit Classification
# =====================================================================
# Output: 10 digit classes (0-9). Input: 8x8 single-channel images.
model_digits = PyTorchCNN(num_classes=10, input_h=8, input_w=8)

optimizer_digits = optim.Adam(model_digits.parameters(), lr=0.01)
criterion_digits = nn.CrossEntropyLoss()

# Keep track of the error over time so we can plot it
loss_history = []

# =====================================================================
# 3. Training the Model
# =====================================================================
print("\nTraining PyTorch CNN on Digits dataset for 100 rounds (epochs)...")
for epoch in range(1, 101):
    optimizer_digits.zero_grad()
    outputs = model_digits(X_train_t)
    loss = criterion_digits(outputs, y_train_t)
    loss.backward()
    optimizer_digits.step()

    loss_history.append(loss.item())

    if epoch % 20 == 0:
        print(f"  Epoch {epoch}/100 - Loss: {loss.item():.4f}")

# =====================================================================
# 4. Assessing Test Accuracy
# =====================================================================
with torch.no_grad():
    test_outputs = model_digits(X_test_t)
    predictions = torch.argmax(test_outputs, dim=1)
    correct_guesses = (predictions == y_test_t).sum().item()
    accuracy = (correct_guesses / len(y_test)) * 100

print(f"\nTraining complete!")
print(f"Model Accuracy on the Test Set: {accuracy:.2f}%")

# =====================================================================
# 5. Plotting the Loss Curve (Using Matplotlib)
# =====================================================================
fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
ax.plot(range(1, 101), loss_history, label="Training Loss", color="royalblue", linewidth=2.5)
ax.set_title("PyTorch CNN Training Loss Curve (Digits Dataset)", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Epoch (Training Round)", fontsize=12)
ax.set_ylabel("Error (Loss)", fontsize=12)
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(fontsize=10)

# Save the plot in the same folder as this script
script_dir = os.path.dirname(os.path.abspath(__file__))
plot_path = os.path.join(script_dir, "pytorch_digits_loss_curve.png")
fig.savefig(plot_path, dpi=300)
plt.close(fig)

print(f"Loss curve plot saved to: {plot_path}")
