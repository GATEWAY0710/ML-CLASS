import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision import models

# Set random seeds for predictability
np.random.seed(42)
torch.manual_seed(42)

# =====================================================================
# 0. Speed settings
# =====================================================================
# Full fine-tuning of ResNet-18 on CPU is SLOW, so we use a reduced
# subset + fewer epochs to keep it runnable on a laptop.
N_EPOCHS_FINETUNE = 3
N_EPOCHS_SCRATCH = 2
TRAIN_LIMIT = 2000  # use only the first 2000 training images
BATCH_SIZE = 64

# =====================================================================
# 1. Loading the CIFAR-10 Cat vs Dog Dataset
# =====================================================================
# We reuse the CIFAR-10 dataset (already downloaded for the CNN section).
# We keep only class 3 (cat) and class 5 (dog).

print("--- Loading CIFAR-10 Cat vs Dog Dataset ---")

# CIFAR-10 is 32x32, but ResNet expects 224x224. We resize.
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Load CIFAR-10 through torchvision
trainset = torchvision.datasets.CIFAR10(
    root=os.path.join(os.path.expanduser("~"), ".keras", "datasets"),
    train=True, download=True, transform=transform
)
testset = torchvision.datasets.CIFAR10(
    root=os.path.join(os.path.expanduser("~"), ".keras", "datasets"),
    train=False, download=True, transform=transform
)

# Keep only cat (3) and dog (5), remap to 0=cat, 1=dog
def filter_cats_dogs(dataset):
    idx = [i for i, (_, label) in enumerate(dataset) if label in (3, 5)]
    subset = torch.utils.data.Subset(dataset, idx)
    # Remap labels: cat(3)->0, dog(5)->1
    new_labels = []
    for _, label in subset:
        new_labels.append(1 if label == 5 else 0)
    return subset, new_labels

train_subset, train_labels = filter_cats_dogs(trainset)
test_subset, test_labels = filter_cats_dogs(testset)

# Shrink the training set for speed on CPU
train_subset = torch.utils.data.Subset(train_subset, list(range(TRAIN_LIMIT)))
train_labels = train_labels[:TRAIN_LIMIT]

# Wrap with a dataset that returns remapped labels
class CatDogDataset(torch.utils.data.Dataset):
    def __init__(self, subset, labels):
        self.subset = subset
        self.labels = labels
    def __len__(self):
        return len(self.subset)
    def __getitem__(self, i):
        img, _ = self.subset[i]
        return img, self.labels[i]

train_data = CatDogDataset(train_subset, train_labels)
test_data = CatDogDataset(test_subset, test_labels)

train_loader = torch.utils.data.DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

print(f"Training images: {len(train_data)} (cat + dog)")
print(f"Test images: {len(test_data)}")
print()

# =====================================================================
# 2. Loading the Pre-Trained ResNet-18
# =====================================================================
# ResNet-18 was trained on ImageNet (1.4M images, 1000 classes).
# It has already learned general image features (edges, shapes, objects).
# We load it with pre-trained weights and replace the final layer.

print("--- Loading Pre-Trained ResNet-18 (trained on ImageNet) ---")

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

# Print the architecture to see what we're working with
print("\nResNet-18 architecture:")
print(model)
print()

# The final layer (fc) outputs 1000 classes (ImageNet).
# We replace it with a 2-class output (cat, dog).
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 2)

print(f"Replaced final layer: {num_features} features -> 2 classes (cat, dog)")
print()

# =====================================================================
# 3. FULL FINE-TUNING: Unfreeze ALL layers
# =====================================================================
# In full fine-tuning, we train EVERY parameter.
# All layers are unfrozen (requires_grad = True by default).

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,} (100% - full fine-tuning)")
print()

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print(f"Using device: {device}\n")

# =====================================================================
# 4. Training (Full Fine-Tuning)
# =====================================================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
    return total_loss / len(loader), correct / total

def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    return correct / total

print(f"Training ResNet-18 (FULL FINE-TUNING) on CIFAR-10 cat vs dog for {N_EPOCHS_FINETUNE} epochs...")

for epoch in range(1, N_EPOCHS_FINETUNE + 1):
    loss, acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
    print(f"  Epoch {epoch}/{N_EPOCHS_FINETUNE} - Loss: {loss:.4f} - Train Acc: {acc:.2%}")

test_acc = evaluate(model, test_loader, device)
print(f"\nFull Fine-Tuning Test Accuracy: {test_acc:.2%}")
print()

# =====================================================================
# 5. Compare: Same Model Trained FROM SCRATCH
# =====================================================================
# To show the power of fine-tuning, we train the SAME architecture
# from scratch (random weights) and compare.

print("--- Training the SAME ResNet-18 FROM SCRATCH for comparison ---")

model_scratch = models.resnet18(weights=None)  # random weights
model_scratch.fc = nn.Linear(num_features, 2)
model_scratch = model_scratch.to(device)

optimizer_scratch = optim.Adam(model_scratch.parameters(), lr=0.0001)

print(f"Training ResNet-18 (FROM SCRATCH) on CIFAR-10 cat vs dog for {N_EPOCHS_SCRATCH} epochs...")

for epoch in range(1, N_EPOCHS_SCRATCH + 1):
    loss, acc = train_one_epoch(model_scratch, train_loader, criterion, optimizer_scratch, device)
    print(f"  Epoch {epoch}/{N_EPOCHS_SCRATCH} - Loss: {loss:.4f} - Train Acc: {acc:.2%}")

scratch_test_acc = evaluate(model_scratch, test_loader, device)
print(f"\nFrom-Scratch Test Accuracy: {scratch_test_acc:.2%}")
print()

print(f"\nFinal comparison:")
print(f"  Fine-Tuned:    {test_acc:.2%}")
print(f"  From Scratch:  {scratch_test_acc:.2%}")
