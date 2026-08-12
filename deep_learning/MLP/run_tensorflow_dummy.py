import numpy as np
import tensorflow as tf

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
# 1. Creating a Simple Manual Dataset (No Sklearn!)
# =====================================================================
# We will use the exact same 6-student dataset:
#   - Feature 1: Study hours per day
#   - Feature 2: Sleep hours per night
#   - Target: Did they pass? (1 = Pass, 0 = Fail)
X_dummy = np.array([
    [1.0, 8.0],  # Student 1: Studied 1 hr, Slept 8 hrs -> Failed (0)
    [8.0, 5.0],  # Student 2: Studied 8 hrs, Slept 5 hrs -> Passed (1)
    [2.0, 7.0],  # Student 3: Studied 2 hrs, Slept 7 hrs -> Failed (0)
    [9.0, 8.0],  # Student 4: Studied 9 hrs, Slept 8 hrs -> Passed (1)
    [1.5, 6.0],  # Student 5: Studied 1.5 hrs, Slept 6 hrs -> Failed (0)
    [7.5, 7.5]   # Student 6: Studied 7.5 hrs, Slept 7.5 hrs -> Passed (1)
], dtype=np.float32)

y_dummy = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)

# Print the dataset so the student can inspect the raw data structure:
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

# =====================================================================
# 2. Setting up our TensorFlow MLP
# =====================================================================
# Hidden size: 8 (Thinking cells)
# Output size: 2 (Scores for Fail vs Pass)
model = TensorFlowMLP(hidden_dim=8, output_dim=2)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.1),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# =====================================================================
# 3. Training the Model
# =====================================================================
print("Training the TensorFlow MLP on our dummy exam dataset...")
model.fit(
    X_dummy, 
    y_dummy, 
    epochs=100, 
    verbose=1  # Shows loss values in output
)
print("Training complete!\n")

# =====================================================================
# 4. Testing on New Students
# =====================================================================
# Student A: Studied 8.5 hours, Slept 7.0 hours (should Pass!)
student_A = np.array([[8.5, 7.0]], dtype=np.float32)
# Student B: Studied 2.0 hours, Slept 2.0 hours (should Fail!)
student_B = np.array([[2.0, 2.0]], dtype=np.float32)

# Predict for Student A
scores_A = model.predict(student_A, verbose=0)
pred_A = np.argmax(scores_A, axis=1)[0]

# Predict for Student B
scores_B = model.predict(student_B, verbose=0)
pred_B = np.argmax(scores_B, axis=1)[0]

print("=====================================================================")
print("                      TESTING NEW STUDENTS                           ")
print("=====================================================================")
print(f"Student A: Studied 8.5 hours, Slept 7.0 hours.")
print(f"  -> Model predicts: {'Pass the exam!' if pred_A == 1 else 'Fail the exam.'}")
print(f"Student B: Studied 2.0 hours, Slept 2.0 hours.")
print(f"  -> Model predicts: {'Pass the exam!' if pred_B == 1 else 'Fail the exam.'}")
print("=====================================================================")
