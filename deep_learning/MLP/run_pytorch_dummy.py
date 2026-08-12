import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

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
# 1. Creating a Simple Manual Dataset (No Sklearn!)
# =====================================================================
# We will create a tiny dataset representing 6 students.
# We want to predict if a student passes a math test (1 = Pass, 0 = Fail) 
# based on two features:
#   - Feature 1: Study hours per day
#   - Feature 2: Sleep hours per night
#
# Let's write the raw numbers down:
X_dummy = np.array([
    [1.0, 8.0],  # Student 1: Studied 1 hr, Slept 8 hrs -> Failed (0)
    [8.0, 5.0],  # Student 2: Studied 8 hrs, Slept 5 hrs -> Passed (1)
    [2.0, 7.0],  # Student 3: Studied 2 hrs, Slept 7 hrs -> Failed (0)
    [9.0, 8.0],  # Student 4: Studied 9 hrs, Slept 8 hrs -> Passed (1)
    [1.5, 6.0],  # Student 5: Studied 1.5 hrs, Slept 6 hrs -> Failed (0)
    [7.5, 7.5]   # Student 6: Studied 7.5 hrs, Slept 7.5 hrs -> Passed (1)
], dtype=np.float32)

y_dummy = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)

# Print the dataset so the student can see exactly what the data looks like:
print("=====================================================================")
print("                      OUR DUMMY EXAM DATASET                         ")
print("=====================================================================")
print("Here is the raw input matrix X (shape: 6 rows, 2 columns):")
print(X_dummy)
print("\nHere is the raw target labels vector y (shape: 6 values):")
print(y_dummy)
print("\nIn human terms:")
for i in range(len(X_dummy)):
    status = "Passed" if y_dummy[i] == 1 else "Failed"
    print(f"  Student {i+1}: Studied {X_dummy[i, 0]} hours, Slept {X_dummy[i, 1]} hours -> {status}")
print("=====================================================================\n")

# Convert numpy arrays to PyTorch Tensors
X_dummy_t = torch.tensor(X_dummy, dtype=torch.float32)
y_dummy_t = torch.tensor(y_dummy, dtype=torch.long)

# =====================================================================
# 2. Setting up our PyTorch MLP
# =====================================================================
# Input size: 2 (Study hours, Sleep hours)
# Hidden size: 8 (Thinking cells)
# Output size: 2 (Scores for Fail vs Pass)
model = PyTorchMLP(input_dim=2, hidden_dim=8, output_dim=2)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.1)

# =====================================================================
# 3. Training the Model
# =====================================================================
print("Training the PyTorch MLP on our dummy exam dataset...")
for epoch in range(1, 101):
    # Reset gradients
    optimizer.zero_grad()
    
    # Forward pass: guess the answers
    outputs = model(X_dummy_t)
    
    # Calculate error
    loss = criterion(outputs, y_dummy_t)
    
    # Backpropagation: calculate adjustments
    loss.backward()
    
    # Tweak the weights
    optimizer.step()
    
    if epoch % 20 == 0:
        print(f"  Epoch {epoch}/100 - Loss: {loss.item():.4f}")
print("Training complete!\n")

# =====================================================================
# 4. Testing on New Students
# =====================================================================
# Student A: Studied 8.5 hours, Slept 7.0 hours (should Pass!)
student_A = torch.tensor([[8.5, 7.0]], dtype=torch.float32)
# Student B: Studied 2.0 hours, Slept 2.0 hours (should Fail!)
student_B = torch.tensor([[2.0, 7.0]], dtype=torch.float32)

with torch.no_grad():
    # Predict for Student A
    scores_A = model(student_A)
    pred_A = torch.argmax(scores_A, dim=1).item()
    
    # Predict for Student B
    scores_B = model(student_B)
    pred_B = torch.argmax(scores_B, dim=1).item()

print("=====================================================================")
print("                      TESTING NEW STUDENTS                           ")
print("=====================================================================")
print(f"Student A: Studied 8.5 hours, Slept 7.0 hours.")
print(f"  -> Model predicts: {'Pass the exam!' if pred_A == 1 else 'Fail the exam.'}")
print(f"Student B: Studied 2.0 hours, Slept 2.0 hours.")
print(f"  -> Model predicts: {'Pass the exam!' if pred_B == 1 else 'Fail the exam.'}")
print("=====================================================================")
