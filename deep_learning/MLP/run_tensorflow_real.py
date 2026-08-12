import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from tensorflow import keras

# =====================================================================
# 1. Defining the MLP Architecture Directly
# =====================================================================
class TensorFlowMLP(keras.Model):
    def __init__(self, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = keras.layers.Dense(hidden_dim, activation='relu')
        self.layer2 = keras.layers.Dense(output_dim)

    def call(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        return out

# Set random seeds for predictability
np.random.seed(42)
tf.random.set_seed(42)

# =====================================================================
# 1. Loading the Real Dataset (The Wine Dataset)
# =====================================================================
print("--- Loading Wine Dataset ---")
wine = load_wine()
X_wine = wine.data
y_wine = wine.target

print(f"Wine dataset loaded: {X_wine.shape[0]} samples, {X_wine.shape[1]} physical traits, {len(np.unique(y_wine))} wine classes.")

# Split into Training (80%) and Testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X_wine, y_wine, test_size=0.2, random_state=42)

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================================================================
# 2. Build the MLP for Wine Classification
# =====================================================================
# Hidden: 16 thinking cells
# Output: 3 wine classes
model_wine = TensorFlowMLP(hidden_dim=16, output_dim=3)

model_wine.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# =====================================================================
# 3. Training the Model
# =====================================================================
print("\nTraining TensorFlow MLP on Wine dataset for 100 rounds (epochs)...")
history = model_wine.fit(
    X_train_scaled, 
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
test_loss, test_accuracy = model_wine.evaluate(X_test_scaled, y_test, verbose=0)

print(f"\nTraining complete!")
print(f"Model Accuracy on the Test Set: {test_accuracy * 100:.2f}%")

# =====================================================================
# 5. Plotting the Loss Curve (Using Matplotlib)
# =====================================================================
loss_history = history.history['loss']

fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
ax.plot(range(1, 101), loss_history, label="Training Loss", color="crimson", linewidth=2.5)
ax.set_title("TensorFlow MLP Training Loss Curve (Wine Dataset)", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Epoch (Training Round)", fontsize=12)
ax.set_ylabel("Error (Loss)", fontsize=12)
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(fontsize=10)

# Save the plot in the same folder as this script
script_dir = os.path.dirname(os.path.abspath(__file__))
plot_path = os.path.join(script_dir, "tensorflow_loss_curve.png")
fig.savefig(plot_path, dpi=300)
plt.close(fig)

print(f"Loss curve plot saved to: {plot_path}")
