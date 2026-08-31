import torch
import torch.nn as nn


class FineTuningCNN(nn.Module):
    """
    Hey there! Welcome to the PyTorch Fine-Tuning Model!

    So far, we trained every model FROM SCRATCH:
      - MLP: random weights, trained on wine/exam data
      - CNN: random weights, trained on CIFAR-10
      - RNN/LSTM/Transformer: random weights, trained on text

    But in the real world, almost nobody trains from scratch. Why?
    Because training a large model from scratch requires:
      - Millions of examples
      - Weeks of GPU time
      - Millions of dollars in compute

    Instead, we use TRANSFER LEARNING: start with a model that was ALREADY
    trained on a huge dataset, then FINE-TUNE it on our smaller dataset.

    ---
    THE BIG IDEA: TRANSFER LEARNING

    A model trained on ImageNet (1.4 million images, 1000 classes) has
    already learned GENERAL features:
      - Layer 1: edges, corners, colors
      - Layer 2: shapes, textures
      - Layer 3: object parts (eyes, wheels, leaves)
      - Layer 4: whole objects (cats, cars, trees)

    These general features are useful for ANY image task. Instead of
    re-learning "what does an edge look like?", we keep those features and
    just adapt the final layers to our specific task.

    ---
    THE THREE APPROACHES

    1. FULL FINE-TUNING:
       - Unfreeze ALL layers
       - Train everything on the new dataset
       - Best when: new dataset is large, or very different from original
       - Most compute required

    2. FEATURE EXTRACTION:
       - FREEZE all pre-trained layers (requires_grad = False)
       - Only train the new classification head
       - Best when: new dataset is small, or similar to original
       - Least compute required
       - The pre-trained layers act as a fixed "feature extractor"

    3. GRADUAL UNFREEZING:
       - Start with everything frozen
       - Train the head first
       - Then unfreeze the last layer, train again
       - Then unfreeze the second-to-last, train again
       - ... and so on
       - Best when: medium dataset, want a balance

    ---
    DISCRIMINATIVE LEARNING RATES

    When fine-tuning, different layers should learn at different speeds:
      - Early layers (edges, shapes): already good, change SLOWLY
        -> use a LOW learning rate (e.g., 1e-5)
      - Late layers (object parts): somewhat good, change moderately
        -> use a MEDIUM learning rate (e.g., 1e-4)
      - New head (our new classes): needs to learn from scratch
        -> use a HIGH learning rate (e.g., 1e-3)

    This is called DISCRIMINATIVE LEARNING RATES. It prevents the
    pre-trained features from being destroyed by large updates.

    ---
    IN CODE: FREEZING LAYERS

    To freeze a layer, set requires_grad = False:
        for param in model.features.parameters():
            param.requires_grad = False

    Only parameters with requires_grad = True get updated by the optimizer:
        optimizer = optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=0.001
        )

    ---
    WHY FINE-TUNING WORKS SO WELL

    A pre-trained model has already learned the "grammar" of images
    (edges, shapes, textures). Fine-tuning only needs to learn the
    "vocabulary" of our specific task (cat vs dog). This is why:
      - Fine-tuning converges in a few epochs (vs hundreds from scratch)
      - Fine-tuning achieves higher accuracy with less data
      - Fine-tuning works even with tiny datasets (100s of images)

    ---
    THE MODEL BELOW

    This class demonstrates the concept. In the run scripts, we use a real
    pre-trained ResNet-18 from torchvision (trained on ImageNet) and
    fine-tune it on CIFAR-10 cat vs dog.
    """

    def __init__(self, num_classes, freeze_features=True):
        super().__init__()
        # In the real scripts, this is a pre-trained ResNet-18.
        # Here we show the structure conceptually.
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Linear(64 * 8 * 8, num_classes)

        if freeze_features:
            # Freeze all feature-extraction layers
            for param in self.features.parameters():
                param.requires_grad = False

    def forward(self, x):
        features = self.features(x)
        features = features.view(features.size(0), -1)
        return self.classifier(features)

    def trainable_params(self):
        """Count how many parameters are trainable."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def total_params(self):
        """Count all parameters."""
        return sum(p.numel() for p in self.parameters())
