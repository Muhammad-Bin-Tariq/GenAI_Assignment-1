"""
Chest X-Ray Classification (COVID-19 / NORMAL / PNEUMONIA)
Using a custom CNN built with PyTorch.

Hyperparameter study + full evaluation suite.
"""

import os
import copy
import time

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler

from torchvision import datasets, transforms
from torchvision.utils import make_grid

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_auc_score,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize

# ──────────────────────────────────────────────
# 0.  Paths & global settings
# ──────────────────────────────────────────────
DATA_ROOT = os.path.expanduser(
    "~/.cache/kagglehub/datasets/prashant268/"
    "chest-xray-covid19-pneumonia/versions/2/Data"
)
TRAIN_DIR = os.path.join(DATA_ROOT, "train")
TEST_DIR  = os.path.join(DATA_ROOT, "test")

CLASSES   = ["COVID19", "NORMAL", "PNEUMONIA"]   # alphabetical = folder order
NUM_CLASSES = len(CLASSES)
IMG_SIZE    = 224
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ──────────────────────────────────────────────
# 1.  Hyperparameters
# ──────────────────────────────────────────────
BATCH_SIZE    = 32          # (1) Batch size
LEARNING_RATE = 1e-3        # (2) Learning rate
NUM_EPOCHS    = 25          # (3) Max epochs
DROPOUT_RATIO = 0.5         # (4) Dropout ratio
PATIENCE      = 5           # (5) Early-stopping patience
L2_LAMBDA     = 1e-4        # (6) L2 weight-decay (passed to optimiser)
# L1 is applied manually inside the training loop

# ──────────────────────────────────────────────
# 2.  Data transforms  (7 & 8)
#     Train  → augmentation + normalisation
#     Val/Test → resize + normalisation only
# ──────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    # ── Data Augmentation ──
    transforms.RandomHorizontalFlip(p=0.5),            # flipping
    transforms.RandomVerticalFlip(p=0.1),
    transforms.RandomRotation(degrees=15),             # rotation
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),  # zoom
    # ── Normalisation / Standardisation ──
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

val_test_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# ──────────────────────────────────────────────
# 3.  Load datasets
# ──────────────────────────────────────────────
def load_datasets():
    train_ds = datasets.ImageFolder(TRAIN_DIR, transform=train_transforms)
    test_ds  = datasets.ImageFolder(TEST_DIR,  transform=val_test_transforms)

    print(f"\nDataset loaded from  : {DATA_ROOT}")
    print(f"Train samples        : {len(train_ds)}")
    print(f"Test  samples        : {len(test_ds)}")
    print(f"Classes (idx→name)   : {train_ds.class_to_idx}")

    # ── Weighted sampler to handle class imbalance ──
    targets   = torch.tensor(train_ds.targets)
    class_cnt = torch.bincount(targets)
    class_wts = 1.0 / class_cnt.float()
    sample_wts = class_wts[targets]
    sampler = WeightedRandomSampler(sample_wts, num_samples=len(sample_wts), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=4, pin_memory=True)
    return train_loader, test_loader, train_ds, test_ds


# ──────────────────────────────────────────────
# 4.  CNN Architecture
# ──────────────────────────────────────────────
class CNN(nn.Module):
    """
    Two convolutional blocks → global average pool → fully-connected head.
    Each conv block: Conv2d → BatchNorm → ReLU → MaxPool2d
    Dropout is applied in the classifier head for regularisation.
    """
    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = DROPOUT_RATIO):
        super(CNN, self).__init__()

        # ── Block 1 ──
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32,
                      kernel_size=3, padding=1),   # 224×224 → 224×224
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 224×224 → 112×112
            nn.Dropout2d(p=0.25),
        )

        # ── Block 2 ──
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # 112×112 → 112×112
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),         # 112×112 → 56×56
            nn.Dropout2d(p=0.25),
        )

        # ── Block 3 ──
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),         # 56×56 → 28×28
            nn.Dropout2d(p=0.25),
        )

        # ── Global Average Pooling ──
        self.gap = nn.AdaptiveAvgPool2d(1)   # → (batch, 128, 1, 1)

        # ── Fully Connected Classifier ──
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),           # (4) Dropout regularisation
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.gap(x)
        x = self.classifier(x)
        return x


# ──────────────────────────────────────────────
# 5.  Training utilities
# ──────────────────────────────────────────────
def l1_regularisation(model: nn.Module, lambda_l1: float = 1e-5) -> torch.Tensor:
    """Compute L1 penalty on all trainable weights."""
    l1 = torch.tensor(0.0, device=DEVICE)
    for param in model.parameters():
        l1 = l1 + param.abs().sum()
    return lambda_l1 * l1


def train_one_epoch(model, loader, criterion, optimiser, l1_lambda):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimiser.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels) + l1_regularisation(model, l1_lambda)
        loss.backward()
        optimiser.step()
        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total   += labels.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels, all_probs = [], [], []
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        loss    = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)
        probs = torch.softmax(outputs, dim=1)
        _, preds = probs.max(1)
        correct += preds.eq(labels).sum().item()
        total   += labels.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
    return (running_loss / total, correct / total,
            np.array(all_preds), np.array(all_labels), np.array(all_probs))


# ──────────────────────────────────────────────
# 6.  Training loop with early stopping
# ──────────────────────────────────────────────
def train(model, train_loader, test_loader):
    criterion  = nn.CrossEntropyLoss()
    # (6) L2 via weight_decay; (2) learning rate
    optimiser  = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=L2_LAMBDA)
    scheduler  = optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="min", factor=0.5, patience=2, verbose=True
    )

    L1_LAMBDA = 1e-5   # (6) L1 lambda

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss  = float("inf")
    best_weights   = copy.deepcopy(model.state_dict())
    patience_ctr   = 0               # (5) early-stopping counter

    print(f"\nTraining on {DEVICE}  |  max epochs={NUM_EPOCHS}  |  patience={PATIENCE}\n")
    print(f"{'Epoch':>6} | {'Train Loss':>10} | {'Train Acc':>9} | {'Val Loss':>8} | {'Val Acc':>7}")
    print("-" * 52)

    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimiser, L1_LAMBDA)
        vl_loss, vl_acc, _, _, _ = evaluate(model, test_loader, criterion)
        scheduler.step(vl_loss)

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(vl_loss)
        history["val_acc"].append(vl_acc)

        elapsed = time.time() - t0
        print(f"{epoch:>6} | {tr_loss:>10.4f} | {tr_acc*100:>8.2f}% | "
              f"{vl_loss:>8.4f} | {vl_acc*100:>6.2f}%  ({elapsed:.1f}s)")

        # ── Early stopping ──
        if vl_loss < best_val_loss:
            best_val_loss = vl_loss
            best_weights  = copy.deepcopy(model.state_dict())
            patience_ctr  = 0
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print(f"\n⏹  Early stopping triggered at epoch {epoch}.")
                break

    model.load_state_dict(best_weights)
    print("\n✅ Restored best weights.\n")
    return model, history


# ──────────────────────────────────────────────
# 7.  Evaluation & plots
# ──────────────────────────────────────────────
def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"],   label="Val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, [a * 100 for a in history["train_acc"]], label="Train")
    axes[1].plot(epochs, [a * 100 for a in history["val_acc"]],   label="Val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("training_history.png", dpi=150)
    plt.show()
    print("Saved training_history.png")


def full_evaluation(model, test_loader):
    criterion = nn.CrossEntropyLoss()
    _, acc, preds, labels, probs = evaluate(model, test_loader, criterion)

    # ── (b) Accuracy ──
    print(f"\n{'='*55}")
    print(f"  Test Accuracy : {acc * 100:.2f}%")

    # ── (c,d) Precision / Recall / F1 ──
    print(f"\n  Classification Report:")
    print(classification_report(labels, preds, target_names=CLASSES))

    # ── (a) Confusion Matrix ──
    cm = confusion_matrix(labels, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.show()
    print("Saved confusion_matrix.png")

    # ── (e) AUC-ROC ──
    labels_bin = label_binarize(labels, classes=[0, 1, 2])
    auc_scores = {}
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, cls in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
        roc_auc     = auc(fpr, tpr)
        auc_scores[cls] = roc_auc
        ax.plot(fpr, tpr, label=f"{cls}  (AUC={roc_auc:.3f})")

    macro_auc = roc_auc_score(labels_bin, probs, average="macro", multi_class="ovr")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves  |  Macro AUC = {macro_auc:.3f}")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("roc_curves.png", dpi=150)
    plt.show()
    print("Saved roc_curves.png")

    print(f"\n  Per-class AUC : {auc_scores}")
    print(f"  Macro AUC     : {macro_auc:.4f}")
    print(f"{'='*55}\n")


# ──────────────────────────────────────────────
# 8.  Visualise a batch
# ──────────────────────────────────────────────
def show_sample_batch(loader):
    images, labels = next(iter(loader))
    # de-normalise for display
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std  = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    images = images * std + mean
    images = torch.clamp(images, 0, 1)
    grid   = make_grid(images[:16], nrow=4)
    plt.figure(figsize=(10, 10))
    plt.imshow(grid.permute(1, 2, 0).numpy())
    plt.title("Sample training batch\n" +
              "  ".join([CLASSES[l] for l in labels[:16].tolist()]))
    plt.axis("off")
    plt.tight_layout()
    plt.savefig("sample_batch.png", dpi=150)
    plt.show()
    print("Saved sample_batch.png")


# ──────────────────────────────────────────────
# 9.  Main
# ──────────────────────────────────────────────
def main():
    print(f"\n{'='*55}")
    print(f"  Chest X-Ray CNN  –  PyTorch")
    print(f"  Device : {DEVICE}")
    print(f"  Hyperparameters:")
    print(f"    Batch size    : {BATCH_SIZE}")
    print(f"    Learning rate : {LEARNING_RATE}")
    print(f"    Max epochs    : {NUM_EPOCHS}")
    print(f"    Dropout ratio : {DROPOUT_RATIO}")
    print(f"    ES patience   : {PATIENCE}")
    print(f"    L2 lambda     : {L2_LAMBDA}")
    print(f"{'='*55}")

    # 1. Load data
    train_loader, test_loader, _, _ = load_datasets()

    # 2. Visualise a sample batch
    show_sample_batch(train_loader)

    # 3. Build model
    model = CNN(num_classes=NUM_CLASSES, dropout=DROPOUT_RATIO).to(DEVICE)
    print(f"\nModel architecture:\n{model}\n")
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")

    # 4. Train
    model, history = train(model, train_loader, test_loader)

    # 5. Plot training curves
    plot_history(history)

    # 6. Full evaluation on test set
    full_evaluation(model, test_loader)

    # 7. Save weights
    torch.save(model.state_dict(), "chest_xray_cnn.pth")
    print("Model saved to chest_xray_cnn.pth")


if __name__ == "__main__":
    main()

