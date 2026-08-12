import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Set random seeds for predictability
np.random.seed(42)
torch.manual_seed(42)

# =====================================================================
# 1. Defining the MLP Architecture Directly
# =====================================================================
class PyTorchMLP(nn.Module):
    """
    Our PyTorch Multi-Layer Perceptron (MLP) model defined directly in this script.
    """
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        # Linear layer 1: connects inputs to the hidden cells
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        # Activation function: excitement switch (ReLU)
        self.relu = nn.ReLU()
        # Linear layer 2: connects hidden cells to the output
        self.layer2 = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        out = self.layer1(x)
        out = self.relu(out)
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

# Neural networks love scaled features!
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert scaled data into PyTorch Tensors
X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.long)

# =====================================================================
# 3. Building and Training the MLP
# =====================================================================
# Input size: 5 features. Hidden: 8 thinking cells. Output: 2 categories.
model = PyTorchMLP(input_dim=5, hidden_dim=8, output_dim=2)

optimizer = optim.Adam(model.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss()

loss_history = []

print("\nTraining PyTorch MLP directly for 150 rounds (epochs)...")
for epoch in range(1, 151):
    optimizer.zero_grad()
    outputs = model(X_train_t)
    loss = criterion(outputs, y_train_t)
    loss.backward()
    optimizer.step()
    
    loss_history.append(loss.item())
    
    if epoch % 30 == 0:
        print(f"  Epoch {epoch}/150 - Loss: {loss.item():.4f}")

# =====================================================================
# 4. Assessing Test Accuracy
# =====================================================================
with torch.no_grad():
    test_outputs = model(X_test_t)
    predictions = torch.argmax(test_outputs, dim=1)
    correct_guesses = (predictions == y_test_t).sum().item()
    accuracy = (correct_guesses / len(y_test)) * 100

print(f"\nTraining complete!")
print(f"Model Accuracy on Test Set (Predicting Public vs Private): {accuracy:.2f}%")

# =====================================================================
# 5. Plotting the Loss Curve (Using Matplotlib)
# =====================================================================
fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
ax.plot(range(1, 151), loss_history, label="Training Loss", color="royalblue", linewidth=2.5)
ax.set_title("PyTorch MLP Loss Curve (US Universities Dataset)", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Epoch", fontsize=12)
ax.set_ylabel("Loss (Error)", fontsize=12)
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(fontsize=10)

plot_path = os.path.join(script_dir, "pytorch_csv_loss_curve.png")
fig.savefig(plot_path, dpi=300)
plt.close(fig)

print(f"Loss curve plot saved to: {plot_path}")
