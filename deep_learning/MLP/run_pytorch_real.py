import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# =====================================================================
# 1. Defining the MLP Architecture Directly
# =====================================================================
class PyTorchMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        out = self.layer1(x)
        out = self.relu(out)
        out = self.layer2(out)
        return out

# Set random seeds for predictability
np.random.seed(42)
torch.manual_seed(42)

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

# Convert split data to PyTorch Tensors
X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.long)

# =====================================================================
# 2. Build the MLP for Wine Classification
# =====================================================================
# Input size: 13 features
# Hidden: 16 thinking cells
# Output: 3 wine classes
model_wine = PyTorchMLP(input_dim=13, hidden_dim=16, output_dim=3)

optimizer_wine = optim.Adam(model_wine.parameters(), lr=0.01)
criterion_wine = nn.CrossEntropyLoss()

# Keep track of the error over time so we can plot it
loss_history = []

# =====================================================================
# 3. Training the Model
# =====================================================================
print("\nTraining PyTorch MLP on Wine dataset for 100 rounds (epochs)...")
for epoch in range(1, 101):
    optimizer_wine.zero_grad()
    outputs = model_wine(X_train_t)
    loss = criterion_wine(outputs, y_train_t)
    loss.backward()
    optimizer_wine.step()
    
    loss_history.append(loss.item())
    
    if epoch % 20 == 0:
        print(f"  Epoch {epoch}/100 - Loss: {loss.item():.4f}")

# =====================================================================
# 4. Assessing Test Accuracy
# =====================================================================
with torch.no_grad():
    test_outputs = model_wine(X_test_t)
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
ax.set_title("PyTorch MLP Training Loss Curve (Wine Dataset)", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Epoch (Training Round)", fontsize=12)
ax.set_ylabel("Error (Loss)", fontsize=12)
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(fontsize=10)

# Save the plot in the same folder as this script
script_dir = os.path.dirname(os.path.abspath(__file__))
plot_path = os.path.join(script_dir, "pytorch_loss_curve.png")
fig.savefig(plot_path, dpi=300)
plt.close(fig)

print(f"Loss curve plot saved to: {plot_path}")
