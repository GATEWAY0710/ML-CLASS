import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split

# =====================================================================
# 1. Defining the CNN Architecture Directly
# =====================================================================
class PyTorchCNN(nn.Module):
    def __init__(self, num_classes, input_channels=1, input_h=28, input_w=28):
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
        # For 28x28 input: 64 x 7 x 7 = 3136 numbers.
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, input_h, input_w)
            flat_size = self.flatten(
                self.pool(self.conv2(self.pool(self.conv1(dummy))))
            ).shape[1]
        # The "thinking" (MLP) part + the final scores (one per letter, A-Z)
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
# 2. Drawing Synthetic Alphabet Images (Making Our Own "Handwriting")
# =====================================================================
# We do not have a real photograph dataset, so we CREATE one: for each letter
# A-Z we render the letter as a 28x28 pixel image, a bit like a stamp.
# Every sample is slightly different (different font, rotation, thickness,
# position and a little noise) - just like different people's handwriting!
def draw_letter(letter, fontsize=95, rotation=0.0, font='DejaVu Sans',
                dx=0.0, dy=0.0):
    """Render one letter and return it as a 28x28 grid of pixel brightness (0-255)."""
    fig = plt.figure(figsize=(2.8, 2.8), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    ax.text(0.5 + dx, 0.5 + dy, letter, fontsize=fontsize, rotation=rotation,
            fontfamily=font, ha='center', va='center', color='black')
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    plt.close(fig)
    gray = img.mean(axis=2).astype(np.float32)
    # Crop to the ink + scale into a 28x28 grid
    ys, xs = np.where(gray > 60)
    if len(ys) == 0:
        return np.zeros((28, 28))
    y0, y1 = max(0, ys.min() - 3), min(h - 1, ys.max() + 3)
    x0, x1 = max(0, xs.min() - 3), min(w - 1, xs.max() + 3)
    crop = gray[y0:y1 + 1, x0:x1 + 1]
    ch, cw = crop.shape
    scale = min(26 / ch, 26 / cw)
    nh, nw = max(1, int(round(ch * scale))), max(1, int(round(cw * scale)))
    rows = (np.arange(nh) * ch / nh).astype(int)
    cols = (np.arange(nw) * cw / nw).astype(int)
    small = crop[np.ix_(rows, cols)]
    canvas = np.zeros((28, 28))
    y0c, x0c = (28 - nh) // 2, (28 - nw) // 2
    canvas[y0c:y0c + nh, x0c:x0c + nw] = small
    return canvas

def generate_alphabet_csv(csv_path, samples_per_letter=40, seed=42):
    """Create our own 'handwritten' A-Z dataset and save it as a CSV.

    CSV format: 1 label column (0 = A, 1 = B, ... 25 = Z)
                + 784 pixel columns (a 28x28 image unrolled into one line)
    """
    rng = np.random.default_rng(seed)
    fonts = ['DejaVu Sans', 'DejaVu Serif', 'DejaVu Sans Mono']
    all_rows = []
    labels = []

    print(f"Generating {26} letters x {samples_per_letter} samples = "
          f"{26 * samples_per_letter} images...")
    for i, letter in enumerate('ABCDEFGHIJKLMNOPQRSTUVWXYZ'):
        for _ in range(samples_per_letter):
            img = draw_letter(
                letter,
                fontsize=float(rng.uniform(80, 110)),
                rotation=float(rng.uniform(-12, 12)),
                font=fonts[rng.integers(0, len(fonts))],
                dx=float(rng.uniform(-0.03, 0.03)),
                dy=float(rng.uniform(-0.03, 0.03)),
            )
            # Add a little "paper noise" so it looks more real
            img = img + rng.normal(0, 8, img.shape)
            img = np.clip(img, 0, 255)
            all_rows.append(img.flatten())
            labels.append(i)

    df = pd.DataFrame(all_rows, dtype=np.float32)
    df.insert(0, 'label', labels)
    df.to_csv(csv_path, index=False)
    print(f"Alphabet CSV saved to: {csv_path}\n")
    return df

# =====================================================================
# 3. Loading (or Generating) the Alphabet CSV Dataset
# =====================================================================
print("--- Loading Custom Alphabet CSV Dataset ---")
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "alphabet_images.csv")

if os.path.exists(csv_path):
    print(f"Found existing alphabet CSV, loading: {csv_path}")
    df = pd.read_csv(csv_path)
else:
    print("No alphabet CSV found - generating one now (this is our 'handwriting')...")
    df = generate_alphabet_csv(csv_path)

print(f"Loaded {df.shape[0]} letter images with {df.shape[1] - 1} pixels each "
      f"({len(df['label'].unique())} classes: A-Z).")

# Show one row as ASCII art so we can SEE what a CSV row really means
print("\nHere is one sample letter from the CSV, drawn back as pixels:")
sample_row = df.iloc[0]
sample_label = int(sample_row['label'])
print(f"  (This row is labeled {sample_label} = letter '{chr(65 + sample_label)}')")
for r in range(28):
    print("  " + "".join("#" if sample_row.iloc[1:][r * 28:(r + 1) * 28].mean() > 128 else "." for _ in range(28)))
print("  ...the 784 numbers in one row of the CSV, reshaped into a 28x28 grid!\n")

# Features = the 784 pixel columns, Target = the letter (0-25)
X = df.iloc[:, 1:].values.astype(np.float32)
y = df['label'].values.astype(np.int64)

# Split into Training (80%) and Testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Reshape each unrolled row BACK into a 28x28 image and scale pixels to 0-1.
# PyTorch wants (batch, channels, height, width) - CHANNELS FIRST.
X_train = X_train.reshape(-1, 28, 28) / 255.0
X_test = X_test.reshape(-1, 28, 28) / 255.0

X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)
y_test_t = torch.tensor(y_test, dtype=torch.long)

# =====================================================================
# 4. Building and Training the CNN
# =====================================================================
# Output: 26 letter classes (A-Z). Input: 28x28 single-channel images.
model = PyTorchCNN(num_classes=26)

optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

loss_history = []

# Training in small groups (batches) instead of all images at once is the
# standard way CNNs are trained - it is what TensorFlow's fit() does internally!
batch_size = 64
n_train = len(X_train_t)

print("Training PyTorch CNN on our synthetic alphabet for 80 rounds (epochs)...")
for epoch in range(1, 81):
    # Shuffle the training images each round so every epoch sees a new mix
    perm = torch.randperm(n_train)
    for i in range(0, n_train, batch_size):
        batch_idx = perm[i:i + batch_size]
        optimizer.zero_grad()
        outputs = model(X_train_t[batch_idx])
        loss = criterion(outputs, y_train_t[batch_idx])
        loss.backward()
        optimizer.step()

    loss_history.append(loss.item())

    if epoch % 20 == 0:
        print(f"  Epoch {epoch}/80 - Loss: {loss.item():.4f}")

# =====================================================================
# 5. Assessing Test Accuracy
# =====================================================================
with torch.no_grad():
    test_outputs = model(X_test_t)
    predictions = torch.argmax(test_outputs, dim=1)
    correct_guesses = (predictions == y_test_t).sum().item()
    accuracy = (correct_guesses / len(y_test)) * 100

print(f"\nTraining complete!")
print(f"Model Accuracy on the Test Set (Recognizing Letters A-Z): {accuracy:.2f}%")

# =====================================================================
# 6. Testing on Brand-New Handwritten Letters
# =====================================================================
# The model has never seen these exact images. Can it read them?
new_letters = ['H', 'M', 'Q', 'B', 'X']
print("\nTesting on brand-new 'handwritten' letters:")
for letter in new_letters:
    img = draw_letter(letter, rotation=float(np.random.uniform(-10, 10)))
    sample = torch.tensor(img / 255.0, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        scores = model(sample)
        pred = torch.argmax(scores, dim=1).item()
    pred_letter = chr(65 + pred)
    print(f"  True letter: {letter}  ->  CNN predicted: {pred_letter}  "
          f"{'Correct!' if pred_letter == letter else ''}")

# =====================================================================
# 7. Plotting the Loss Curve (Using Matplotlib)
# =====================================================================
fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
ax.plot(range(1, 81), loss_history, label="Training Loss", color="royalblue", linewidth=2.5)
ax.set_title("PyTorch CNN Loss Curve (Synthetic Alphabet A-Z Dataset)", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Epoch", fontsize=12)
ax.set_ylabel("Loss (Error)", fontsize=12)
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(fontsize=10)

plot_path = os.path.join(script_dir, "pytorch_alphabet_loss_curve.png")
fig.savefig(plot_path, dpi=300)
plt.close(fig)

print(f"\nLoss curve plot saved to: {plot_path}")
