import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from tensorflow import keras

# =====================================================================
# 1. Defining the CNN Architecture Directly
# =====================================================================
class PyTorchCNN(nn.Module):
    def __init__(self, num_classes, input_channels=1, input_h=32, input_w=32):
        super().__init__()
        # 32 "pattern detectives" sliding a 3x3 window (padding keeps size)
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        # 64 detectives looking for patterns made of patterns
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        # Shrink the grid by half
        self.pool = nn.MaxPool2d(2)
        # Unwrap the feature maps into one long line
        self.flatten = nn.Flatten()
        # Count how many numbers the line will contain (64 maps x height x width).
        # For 32x32 input: 64 x 8 x 8 = 4096 numbers.
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, input_h, input_w)
            flat_size = self.flatten(
                self.pool(self.conv2(self.pool(self.conv1(dummy))))
            ).shape[1]
        # The "thinking" (MLP) part + the final scores (one per class)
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
# 1. Loading the Real Dataset (CIFAR-10: real cat & dog photos!)
# =====================================================================
print("--- Loading CIFAR-10 Dataset (real photographs) ---")
print("(first run downloads ~170MB - afterwards it is cached)")

# We load CIFAR-10 through keras (installed in this venv), which downloads
# and caches the dataset for us. Both the PyTorch and TensorFlow scripts
# can use this - it simply gives us numpy arrays of real photos!
(x_train_all, y_train_all), (x_test_all, y_test_all) = keras.datasets.cifar10.load_data()

# CIFAR-10 has 10 classes of real photos. We keep ONLY:
#   class 3 = cat,  class 5 = dog
def keep_cats_dogs(X, y):
    mask = (X == 3) | (y == 5)
    X_keep = X[mask]
    y_keep = y[mask]
    # Remap: cat -> 0, dog -> 1
    y_remap = np.where(y_keep == 5, 1, 0)
    return X_keep, y_remap

X_train, y_train = keep_cats_dogs(x_train_all, y_train_all)
X_test, y_test = keep_cats_dogs(x_test_all, y_test_all)

print(f"Real photos loaded: {X_train.shape[0]} training + {X_test.shape[0]} test")
print(f"Each photo is {X_train.shape[1]}x{X_train.shape[2]} pixels with "
      f"{X_train.shape[3]} COLOR channels (Red, Green, Blue).")
print("We will predict: 0 = cat, 1 = dog\n")

# Scale pixels to 0-1 (they are currently 0-255)
X_train = X_train / 255.0
X_test = X_test / 255.0

# Convert to PyTorch Tensors. A CNN wants images as (batch, channels, height, width).
# PyTorch = CHANNELS FIRST, so a (32, 32, 3) photo becomes (3, 32, 32).
# np.transpose moves the color channel from last position to the front.
X_train_t = torch.tensor(np.transpose(X_train, (0, 3, 1, 2)), dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_test_t = torch.tensor(np.transpose(X_test, (0, 3, 1, 2)), dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.long)
print(x_train_all.shape)

# =====================================================================
# 2. Build the CNN for Cat vs Dog Classification
# =====================================================================
# Output: 2 classes (cat, dog). Input: 32x32 photos with 3 color channels!
# This is the FIRST time we use more than 1 channel - that is why we pass
# input_channels=3 to the CNN.
model = PyTorchCNN(num_classes=2, input_channels=3)

optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

loss_history = []

# Training in small groups (batches), like fit() does internally in TensorFlow
batch_size = 64
n_train = len(X_train_t)

# =====================================================================
# 3. Training the Model
# =====================================================================
print("Training PyTorch CNN on real cat & dog photos for 30 rounds (epochs)...")
for epoch in range(1, 31):
    # Shuffle the training photos each round so every epoch sees a new mix
    perm = torch.randperm(n_train)
    for i in range(0, n_train, batch_size):
        batch_idx = perm[i:i + batch_size]
        optimizer.zero_grad()
        outputs = model(X_train_t[batch_idx])
        loss = criterion(outputs, y_train_t[batch_idx])
        loss.backward()
        optimizer.step()

    loss_history.append(loss.item())

    if epoch % 5 == 0:
        print(f"  Epoch {epoch}/30 - Loss: {loss.item():.4f}")

# =====================================================================
# 4. Assessing Test Accuracy
# =====================================================================
with torch.no_grad():
    test_outputs = model(X_test_t)
    predictions = torch.argmax(test_outputs, dim=1)
    correct_guesses = (predictions == y_test_t).sum().item()
    accuracy = (correct_guesses / len(y_test)) * 100

print(f"\nTraining complete!")
print(f"Model Accuracy on the Test Set (Cat vs Dog): {accuracy:.2f}%")

# =====================================================================
# 5. Testing on a Few Fresh Photos
# =====================================================================
print("\nLooking at a few test photos the CNN never trained on:")
rng = np.random.default_rng(7)
idx = rng.choice(len(y_test), size=5, replace=False)
for i in idx:
    sample = X_test_t[i:i + 1]
    true_label = int(y_test[i])
    with torch.no_grad():
        scores = model(sample)
        pred = torch.argmax(scores, dim=1).item()
    true_name = "dog" if true_label == 1 else "cat"
    pred_name = "dog" if pred == 1 else "cat"
    print(f"  True: {true_name:4s} -> CNN predicted: {pred_name:4s} "
          f"{'Correct!' if pred == true_label else 'Wrong.'}")

# =====================================================================
# 6. Plotting the Loss Curve (Using Matplotlib)
# =====================================================================
fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
ax.plot(range(1, 31), loss_history, label="Training Loss", color="royalblue", linewidth=2.5)
ax.set_title("PyTorch CNN Loss Curve (CIFAR-10 Cat vs Dog)", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Epoch", fontsize=12)
ax.set_ylabel("Loss (Error)", fontsize=12)
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(fontsize=10)

script_dir = os.path.dirname(os.path.abspath(__file__))
plot_path = os.path.join(script_dir, "pytorch_catdog_loss_curve.png")
fig.savefig(plot_path, dpi=300)
plt.close(fig)

print(f"\nLoss curve plot saved to: {plot_path}")
