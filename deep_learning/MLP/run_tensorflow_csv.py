import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Set random seeds for predictability
np.random.seed(42)
tf.random.set_seed(42)

# =====================================================================
# 1. Defining the MLP Architecture Directly
# =====================================================================
class TensorFlowMLP(keras.Model):
    """
    Our TensorFlow Multi-Layer Perceptron (MLP) model defined directly in this script.
    """
    def __init__(self, hidden_dim, output_dim):
        super().__init__()
        # Dense layer 1: connects inputs to the hidden cells
        self.layer1 = keras.layers.Dense(hidden_dim, activation='relu')
        # Dense layer 2: connects hidden cells to the output
        self.layer2 = keras.layers.Dense(output_dim)

    def call(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        return out

# =====================================================================
# 2. Loading and Preprocessing the Custom CSV Dataset
# =====================================================================
print("--- Loading Custom Kaggle CSV Dataset (US Universities) ---")

# Dynamically locate the CSV file in the same directory as this script
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "US_Top_50_Universities_2026.csv")

# Load the dataset using pandas
df = pd.read_csv(csv_path)

print(f"Loaded {df.shape[0]} universities with columns: {list(df.columns)}")

# We will predict: Is the university Private (1) or Public (0)?
df['Target'] = df['Institution_Type'].map({'Private': 1, 'Public': 0})

# Select numerical features
feature_cols = ['National_Rank', 'Founded_Year', 'Research_Impact_Score', 'Intl_Student_Ratio', 'Employment_Rate']
X = df[feature_cols].values
y = df['Target'].values

print("\nSample data to inspect features and target:")
print(df[feature_cols + ['Institution_Type', 'Target']].head(3))

# Split into Training (80%) and Testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================================================================
# 3. Building and Training the MLP
# =====================================================================
# Hidden: 8 thinking cells. Output: 2 categories.
model = TensorFlowMLP(hidden_dim=8, output_dim=2)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

print("\nTraining TensorFlow MLP directly for 150 rounds (epochs)...")
history = model.fit(
    X_train_scaled, 
    y_train, 
    epochs=150, 
    verbose=0
)

# Print training progression summaries
for epoch in [30, 60, 90, 120, 150]:
    loss_val = history.history['loss'][epoch - 1]
    print(f"  Epoch {epoch}/150 - Loss: {loss_val:.4f}")

# =====================================================================
# 4. Assessing Test Accuracy
# =====================================================================
test_loss, test_accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)

print(f"\nTraining complete!")
print(f"Model Accuracy on Test Set (Predicting Public vs Private): {test_accuracy * 100:.2f}%")

# =====================================================================
# 5. Plotting the Loss Curve (Using Matplotlib)
# =====================================================================
loss_history = history.history['loss']

fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
ax.plot(range(1, 151), loss_history, label="Training Loss", color="crimson", linewidth=2.5)
ax.set_title("TensorFlow MLP Loss Curve (US Universities Dataset)", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Epoch", fontsize=12)
ax.set_ylabel("Loss (Error)", fontsize=12)
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(fontsize=10)

plot_path = os.path.join(script_dir, "tensorflow_csv_loss_curve.png")
fig.savefig(plot_path, dpi=300)
plt.close(fig)

print(f"Loss curve plot saved to: {plot_path}")
