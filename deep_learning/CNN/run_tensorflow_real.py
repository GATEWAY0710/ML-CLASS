import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.datasets import load_digits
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
        # The "thinking" (MLP) part + the final scores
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

# Image pixels are already on the same scale (0 to 16), so we just shrink
# them to 0-1 (no StandardScaler needed, unlike the wine features):
X_train = X_train / 16.0
X_test = X_test / 16.0

# TensorFlow expects images as (batch, height, width, channels) - CHANNELS LAST.
X_train_t = X_train[..., np.newaxis]
X_test_t = X_test[..., np.newaxis]

# =====================================================================
# 2. Build the CNN for Digit Classification
# =====================================================================
# Output: 10 digit classes (0-9). No input size needed - lazy shapes!
model_digits = TensorFlowCNN(num_classes=10)

model_digits.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# =====================================================================
# 3. Training the Model
# =====================================================================
print("\nTraining TensorFlow CNN on Digits dataset for 100 rounds (epochs)...")
history = model_digits.fit(
    X_train_t,
    y_train,
    epochs=100,
    verbose=0
)

# Print training progression summaries
for epoch in [20, 40, 60, 80, 100]:
    loss_val = history.history['loss'][epoch - 1]
    print(f"  Epoch {epoch}/100 - Loss: {loss_val:.4f}")

# =====================================================================
# 4. Assessing Test Accuracy
# =====================================================================
test_loss, test_accuracy = model_digits.evaluate(X_test_t, y_test, verbose=0)

print(f"\nTraining complete!")
print(f"Model Accuracy on the Test Set: {test_accuracy * 100:.2f}%")

# =====================================================================
# 5. Plotting the Loss Curve (Using Matplotlib)
# =====================================================================
loss_history = history.history['loss']

fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
ax.plot(range(1, 101), loss_history, label="Training Loss", color="crimson", linewidth=2.5)
ax.set_title("TensorFlow CNN Training Loss Curve (Digits Dataset)", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Epoch (Training Round)", fontsize=12)
ax.set_ylabel("Error (Loss)", fontsize=12)
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(fontsize=10)

# Save the plot in the same folder as this script
script_dir = os.path.dirname(os.path.abspath(__file__))
plot_path = os.path.join(script_dir, "tensorflow_digits_loss_curve.png")
fig.savefig(plot_path, dpi=300)
plt.close(fig)

print(f"Loss curve plot saved to: {plot_path}")
