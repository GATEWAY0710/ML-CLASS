import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split

from tensorflow import keras

# =====================================================================
# 1. Defining the CNN Architecture Directly
# =====================================================================
class TensorFlowCNN(keras.Model):
    def __init__(self, num_classes):
        super().__init__()
        # 32 "pattern detectives" sliding a 3x3 window (padding keeps size)
        self.conv1 = keras.layers.Conv2D(32, kernel_size=3, padding='same', activation='relu')
        # Shrink the grid by half
        self.pool = keras.layers.MaxPool2D(pool_size=2)
        # 64 detectives looking for patterns made of patterns
        self.conv2 = keras.layers.Conv2D(64, kernel_size=3, padding='same', activation='relu')
        # Unwrap the feature maps into one long line
        self.flatten = keras.layers.Flatten()
        # The "thinking" (MLP) part + the final scores (one per letter, A-Z).
        # No flatten math needed - TensorFlow measures the line lazily!
        self.fc1 = keras.layers.Dense(128, activation='relu')
        self.fc2 = keras.layers.Dense(num_classes)

    def call(self, x):
        out = self.conv1(x)
        out = self.pool(out)
        out = self.conv2(out)
        out = self.pool(out)
        out = self.flatten(out)
        out = self.fc1(out)
        out = self.fc2(out)
        return out

# Set random seeds for predictability
np.random.seed(42)
tf.random.set_seed(42)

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
# TensorFlow wants (batch, height, width, channels) - CHANNELS LAST.
X_train = X_train.reshape(-1, 28, 28) / 255.0
X_test = X_test.reshape(-1, 28, 28) / 255.0

X_train_t = X_train[..., np.newaxis]
X_test_t = X_test[..., np.newaxis]

# =====================================================================
# 4. Building and Training the CNN
# =====================================================================
# Output: 26 letter classes (A-Z). No input size needed - lazy shapes!
model = TensorFlowCNN(num_classes=26)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

print("Training TensorFlow CNN on our synthetic alphabet for 80 rounds (epochs)...")
history = model.fit(
    X_train_t,
    y_train,
    epochs=80,
    verbose=0,
    batch_size=64
)

# Print training progression summaries
for epoch in [20, 40, 60, 80]:
    loss_val = history.history['loss'][epoch - 1]
    acc_val = history.history['accuracy'][epoch - 1]
    print(f"  Epoch {epoch}/80 - Loss: {loss_val:.4f} - Accuracy: {acc_val:.2%}")

# =====================================================================
# 5. Assessing Test Accuracy
# =====================================================================
test_loss, test_accuracy = model.evaluate(X_test_t, y_test, verbose=0)

print(f"\nTraining complete!")
print(f"Model Accuracy on the Test Set (Recognizing Letters A-Z): {test_accuracy * 100:.2f}%")

# =====================================================================
# 6. Testing on Brand-New Handwritten Letters
# =====================================================================
# The model has never seen these exact images. Can it read them?
new_letters = ['H', 'M', 'Q', 'B', 'X']
print("\nTesting on brand-new 'handwritten' letters:")
for letter in new_letters:
    img = draw_letter(letter, rotation=float(np.random.uniform(-10, 10)))
    sample = (img / 255.0)[np.newaxis, ..., np.newaxis]
    scores = model.predict(sample, verbose=0)
    pred = np.argmax(scores, axis=1)[0]
    pred_letter = chr(65 + pred)
    print(f"  True letter: {letter}  ->  CNN predicted: {pred_letter}  "
          f"{'Correct!' if pred_letter == letter else ''}")

# =====================================================================
# 7. Plotting the Loss Curve (Using Matplotlib)
# =====================================================================
loss_history = history.history['loss']

fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
ax.plot(range(1, 81), loss_history, label="Training Loss", color="crimson", linewidth=2.5)
ax.set_title("TensorFlow CNN Loss Curve (Synthetic Alphabet A-Z Dataset)", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Epoch", fontsize=12)
ax.set_ylabel("Loss (Error)", fontsize=12)
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(fontsize=10)

plot_path = os.path.join(script_dir, "tensorflow_alphabet_loss_curve.png")
fig.savefig(plot_path, dpi=300)
plt.close(fig)

print(f"\nLoss curve plot saved to: {plot_path}")
