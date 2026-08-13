import numpy as np
import tensorflow as tf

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
# 1. Creating a Simple Manual Dataset (No Sklearn!)
# =====================================================================
# Same idea as the PyTorch version: hand-drawn 5x5 pixel grids for
# T (label 0), L (label 1) and X (label 2). 1 = ink, 0 = blank paper.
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

# TensorFlow expects images as (batch, height, width, channels) - CHANNELS LAST.
# So each 5x5 image becomes 5x5x1 (1 = one black-and-white channel).
X_dummy_t = X_dummy[..., np.newaxis]
y_dummy_t = y_dummy

# =====================================================================
# 2. Setting up our TensorFlow CNN
# =====================================================================
# Output size: 3 (scores for T, L, X). No input size needed - lazy shapes!
model = TensorFlowCNN(num_classes=3)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# =====================================================================
# 3. Training the Model
# =====================================================================
print("Training the TensorFlow CNN on our dummy letter dataset...")
history = model.fit(
    X_dummy_t,
    y_dummy_t,
    epochs=100,
    verbose=0
)

# Print training progression summaries
for epoch in [20, 40, 60, 80, 100]:
    loss_val = history.history['loss'][epoch - 1]
    print(f"  Epoch {epoch}/100 - Loss: {loss_val:.4f}")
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
    sample = grid[np.newaxis, ..., np.newaxis]
    scores = model.predict(sample, verbose=0)
    pred = np.argmax(scores, axis=1)[0]
    print_letter(name, grid)
    print(f"  -> Model predicts: letter {'T' if pred == 0 else 'L' if pred == 1 else 'X'}"
          f" (true: {'T' if true_label == 0 else 'L' if true_label == 1 else 'X'})\n")
print("=====================================================================")
