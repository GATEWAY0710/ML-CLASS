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
# Feature extraction still runs the full ResNet-18 forward pass on every
# image, which is slow on CPU, so we use a reduced subset + fewer epochs.
N_EPOCHS = 3
TRAIN_LIMIT = 2000  # use only the first 2000 training images
BATCH_SIZE = 64

# =====================================================================
# 1. Loading the CIFAR-10 Cat vs Dog Dataset
# =====================================================================
print("--- Loading CIFAR-10 Cat vs Dog Dataset ---")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

trainset = torchvision.datasets.CIFAR10(
    root=os.path.join(os.path.expanduser("~"), ".keras", "datasets"),
    train=True, download=True, transform=transform
)
testset = torchvision.datasets.CIFAR10(
    root=os.path.join(os.path.expanduser("~"), ".keras", "datasets"),
    train=False, download=True, transform=transform
)

def filter_cats_dogs(dataset):
    idx = [i for i, (_, label) in enumerate(dataset) if label in (3, 5)]
    subset = torch.utils.data.Subset(dataset, idx)
    new_labels = [1 if label == 5 else 0 for _, label in subset]
    return subset, new_labels

train_subset, train_labels = filter_cats_dogs(trainset)
test_subset, test_labels = filter_cats_dogs(testset)

# Shrink the training set for speed on CPU
train_subset = torch.utils.data.Subset(train_subset, list(range(TRAIN_LIMIT)))
train_labels = train_labels[:TRAIN_LIMIT]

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
print("--- Loading Pre-Trained ResNet-18 (trained on ImageNet) ---")

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 2)

# =====================================================================
# 3. FEATURE EXTRACTION: Freeze ALL pre-trained layers
# =====================================================================
# The key difference from full fine-tuning:
# We set requires_grad = False for ALL layers EXCEPT the new head.
# The pre-trained layers act as a FIXED feature extractor.
# Only the new classification head is trained.

print("--- Feature Extraction: Freezing all pre-trained layers ---")

for param in model.parameters():
    param.requires_grad = False

# The new head (fc) is the ONLY trainable part
for param in model.fc.parameters():
    param.requires_grad = True

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,} "
      f"({trainable_params / total_params:.2%} - only the new head)")
print()

criterion = nn.CrossEntropyLoss()
# Only pass trainable parameters to the optimizer
optimizer = optim.Adam(
    [p for p in model.parameters() if p.requires_grad],
    lr=0.001
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print(f"Using device: {device}\n")

# =====================================================================
# 4. Training (Feature Extraction)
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

print(f"Training ResNet-18 (FEATURE EXTRACTION - head only) for {N_EPOCHS} epochs...")

for epoch in range(1, N_EPOCHS + 1):
    loss, acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
    print(f"  Epoch {epoch}/{N_EPOCHS} - Loss: {loss:.4f} - Train Acc: {acc:.2%}")

test_acc = evaluate(model, test_loader, device)
print(f"\nFeature Extraction Test Accuracy: {test_acc:.2%}")
print(f"Only {trainable_params:,} parameters were trained "
      f"({trainable_params / total_params:.2%} of the model).")
