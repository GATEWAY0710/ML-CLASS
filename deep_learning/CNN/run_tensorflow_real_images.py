import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

# =====================================================================
# 1. Defining the CNN Architecture Directly
# =====================================================================
class TensorFlowCNN(keras.Model):
    def __init__(self, num_classes):
        super().__init__()
        # 32 "pattern detectives" sliding a 3x3 window (padding keeps size).
        # Conv2D figures out the 3 color channels automatically on first use.
        self.conv1 = keras.layers.Conv2D(32, kernel_size=3, padding='same', activation='relu')
        # Shrink the grid by half
        self.pool = keras.layers.MaxPool2D(pool_size=2)
        # 64 detectives looking for patterns made of patterns
        self.conv2 = keras.layers.Conv2D(64, kernel_size=3, padding='same', activation='relu')
        # Unwrap the feature maps into one long line
        self.flatten = keras.layers.Flatten()
        # The "thinking" (MLP) part + the final scores (one per class).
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
# 1. Loading the Real Dataset (CIFAR-10: real cat & dog photos!)
# =====================================================================
print("--- Loading CIFAR-10 Dataset (real photographs) ---")
print("(first run downloads ~170MB - afterwards it is cached)")

# keras.datasets downloads and caches the real photo dataset for us.
(x_train_all, y_train_all), (x_test_all, y_test_all) = keras.datasets.cifar10.load_data()

# CIFAR-10 has 10 classes of real photos. We keep ONLY:
#   class 3 = cat,  class 5 = dog
def keep_cats_dogs(X, y):
    mask = (y == 3) | (y == 5)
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

# TensorFlow expects images as (batch, height, width, channels) - CHANNELS LAST.
# CIFAR-10 already stores photos this way, so nothing to rearrange!
X_train_t = X_train
X_test_t = X_test

# =====================================================================
# 2. Build the CNN for Cat vs Dog Classification
# =====================================================================
# Output: 2 classes (cat, dog). No input size needed - lazy shapes!
# Conv2D automatically sees the 3 color channels when data first flows in.
model = TensorFlowCNN(num_classes=2)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# =====================================================================
# 3. Training the Model
# =====================================================================
print("Training TensorFlow CNN on real cat & dog photos for 30 rounds (epochs)...")
history = model.fit(
    X_train_t,
    y_train,
    epochs=30,
    verbose=0,
    batch_size=64
)

# Print training progression summaries
for epoch in [5, 10, 15, 20, 25, 30]:
    loss_val = history.history['loss'][epoch - 1]
    acc_val = history.history['accuracy'][epoch - 1]
    print(f"  Epoch {epoch}/30 - Loss: {loss_val:.4f} - Accuracy: {acc_val:.2%}")

# =====================================================================
# 4. Assessing Test Accuracy
# =====================================================================
test_loss, test_accuracy = model.evaluate(X_test_t, y_test, verbose=0)

print(f"\nTraining complete!")
print(f"Model Accuracy on the Test Set (Cat vs Dog): {test_accuracy * 100:.2f}%")

# =====================================================================
# 5. Testing on a Few Fresh Photos
# =====================================================================
print("\nLooking at a few test photos the CNN never trained on:")
rng = np.random.default_rng(7)
idx = rng.choice(len(y_test), size=5, replace=False)
for i in idx:
    sample = X_test_t[i:i + 1]
    true_label = int(y_test[i])
    scores = model.predict(sample, verbose=0)
    pred = np.argmax(scores, axis=1)[0]
    true_name = "dog" if true_label == 1 else "cat"
    pred_name = "dog" if pred == 1 else "cat"
    print(f"  True: {true_name:4s} -> CNN predicted: {pred_name:4s} "
          f"{'Correct!' if pred == true_label else 'Wrong.'}")

# =====================================================================
# 6. Plotting the Loss Curve (Using Matplotlib)
# =====================================================================
loss_history = history.history['loss']

fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
ax.plot(range(1, 31), loss_history, label="Training Loss", color="crimson", linewidth=2.5)
ax.set_title("TensorFlow CNN Loss Curve (CIFAR-10 Cat vs Dog)", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Epoch", fontsize=12)
ax.set_ylabel("Loss (Error)", fontsize=12)
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(fontsize=10)

script_dir = os.path.dirname(os.path.abspath(__file__))
plot_path = os.path.join(script_dir, "tensorflow_catdog_loss_curve.png")
fig.savefig(plot_path, dpi=300)
plt.close(fig)

print(f"\nLoss curve plot saved to: {plot_path}")
