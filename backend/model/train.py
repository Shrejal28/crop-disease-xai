"""
train.py
--------
Train EfficientNet-B2 on the PlantVillage dataset (38 classes).

Speed-ups applied
-----------------
  * NUM_WORKERS = 4 on Windows via 'spawn' start method  – parallel I/O
  * Smaller resize (160 px) + lighter augmentation       – faster per-batch
  * Larger batch size (64)                               – better GPU/CPU util
  * CosineAnnealingLR + early stopping (patience 5)
  * --fast flag: trains on a 20 % subset for quick smoke-tests

Usage
-----
    python train.py                   # full training
    python train.py --fast            # quick smoke-test (~20 % data)
    python train.py --data_dir PATH
"""

import os
import sys
import json
import argparse
import time
import multiprocessing
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms

# ── Reproducibility ────────────────────────────────────────────────────────
torch.manual_seed(42)

# ── Constants ──────────────────────────────────────────────────────────────
NUM_CLASSES   = 38
BATCH_SIZE    = 64          # larger batch → fewer Python loop iterations
NUM_EPOCHS    = 25
LEARNING_RATE = 1e-3
IMG_SIZE      = 160         # smaller resize → faster decode & transform
CROP_SIZE     = 128
EARLY_STOP    = 5

# Windows uses 'spawn'; safe to use multiple workers with spawn
NUM_WORKERS   = 4
PIN_MEMORY    = torch.cuda.is_available()

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

_HERE        = Path(__file__).parent
MODEL_SAVE   = _HERE / "efficientnet_b2_plantvillage.pth"
HISTORY_SAVE = _HERE / "training_history.json"


# ══════════════════════════════════════════════════════════════════════════
# Transforms  (lighter augmentation = faster CPU pipeline)
# ══════════════════════════════════════════════════════════════════════════

def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.CenterCrop(CROP_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.CenterCrop(CROP_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, val_tf


# ══════════════════════════════════════════════════════════════════════════
# Dataset wrapper  (plain Dataset – avoids Subset batch-fetch bug)
# ══════════════════════════════════════════════════════════════════════════

class TransformSubset(torch.utils.data.Dataset):
    """Subset of an ImageFolder with its own transform."""

    def __init__(self, samples, loader, transform):
        self.samples   = samples    # list of (path, label)
        self.loader    = loader
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = self.loader(path)
        if self.transform:
            img = self.transform(img)
        return img, label


# ══════════════════════════════════════════════════════════════════════════
# Data
# ══════════════════════════════════════════════════════════════════════════

def build_dataloaders(data_dir: str, fast: bool = False):
    train_tf, val_tf = get_transforms()

    base_ds     = datasets.ImageFolder(root=data_dir)
    class_names = base_ds.classes
    all_samples = base_ds.samples          # list of (path, label)
    n_total     = len(all_samples)

    # --fast: use 20 % of data for a quick smoke-test
    if fast:
        n_use = max(int(0.20 * n_total), BATCH_SIZE * 4)
        import random; random.seed(42)
        all_samples = random.sample(all_samples, n_use)
        n_total     = len(all_samples)
        print(f"[--fast] Using {n_total:,} images ({n_use/len(base_ds.samples)*100:.0f}% of dataset)", flush=True)

    n_train = int(0.70 * n_total)
    n_val   = int(0.20 * n_total)
    n_test  = n_total - n_train - n_val

    # Deterministic split
    g = torch.Generator().manual_seed(42)
    indices = torch.randperm(n_total, generator=g).tolist()
    train_samples = [all_samples[i] for i in indices[:n_train]]
    val_samples   = [all_samples[i] for i in indices[n_train:n_train + n_val]]
    test_samples  = [all_samples[i] for i in indices[n_train + n_val:]]

    train_set = TransformSubset(train_samples, base_ds.loader, train_tf)
    val_set   = TransformSubset(val_samples,   base_ds.loader, val_tf)
    test_set  = TransformSubset(test_samples,  base_ds.loader, val_tf)

    loader_kw = dict(
        batch_size        = BATCH_SIZE,
        num_workers       = NUM_WORKERS,
        pin_memory        = PIN_MEMORY,
        persistent_workers= True,
        prefetch_factor   = 2,
    )

    train_loader = DataLoader(train_set, shuffle=True,  **loader_kw)
    val_loader   = DataLoader(val_set,   shuffle=False, **loader_kw)
    test_loader  = DataLoader(test_set,  shuffle=False, **loader_kw)

    print(f"Dataset  : {n_total:,} images  |  {len(class_names)} classes", flush=True)
    print(f"Train    : {n_train:,}  |  Val: {n_val:,}  |  Test: {n_test:,}", flush=True)
    print(f"Workers  : {NUM_WORKERS}  |  Batch: {BATCH_SIZE}  |  Image: {CROP_SIZE}px", flush=True)

    return train_loader, val_loader, test_loader, class_names


# ══════════════════════════════════════════════════════════════════════════
# Model
# ══════════════════════════════════════════════════════════════════════════

def build_model(num_classes: int = NUM_CLASSES) -> nn.Module:
    model = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


# ══════════════════════════════════════════════════════════════════════════
# Training helpers
# ══════════════════════════════════════════════════════════════════════════

def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    running_loss = correct = total = 0
    use_amp = device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            loss    = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
        correct      += outputs.argmax(1).eq(labels).sum().item()
        total        += labels.size(0)

    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = correct = total = 0
    use_amp = device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            loss    = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        correct      += outputs.argmax(1).eq(labels).sum().item()
        total        += labels.size(0)

    return running_loss / total, 100.0 * correct / total


# ══════════════════════════════════════════════════════════════════════════
# Main training loop
# ══════════════════════════════════════════════════════════════════════════

def train(data_dir: str, fast: bool = False):
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Using device : {device}", flush=True)

    train_loader, val_loader, test_loader, class_names = build_dataloaders(data_dir, fast=fast)

    model     = build_model(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)
    scaler    = GradScaler("cuda", enabled=use_amp)

    history      = {"train_loss": [], "val_loss": [], "val_acc": [], "train_acc": []}
    best_val_acc = 0.0
    no_improve   = 0

    print("\n" + "=" * 70)
    print(f"{'Epoch':>6}  {'Train Loss':>10}  {'Train Acc':>9}  "
          f"{'Val Loss':>8}  {'Val Acc':>7}  {'Time':>6}")
    print("=" * 70, flush=True)

    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0

        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 2))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 2))

        flag = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE)
            flag       = "  * saved"
            no_improve = 0
        else:
            no_improve += 1

        print(
            f"{epoch:>6}  {train_loss:>10.4f}  {train_acc:>8.2f}%  "
            f"{val_loss:>8.4f}  {val_acc:>6.2f}%  {elapsed:>5.1f}s{flag}",
            flush=True,
        )

        if no_improve >= EARLY_STOP:
            print(f"\nEarly stopping: no improvement for {EARLY_STOP} epochs.", flush=True)
            break

    print("=" * 70)
    print(f"\nTraining complete. Best val accuracy: {best_val_acc:.2f}%", flush=True)

    with open(HISTORY_SAVE, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to {HISTORY_SAVE}", flush=True)

    # Final test evaluation
    model.load_state_dict(torch.load(MODEL_SAVE, map_location=device))
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"\nTest Loss: {test_loss:.4f}  |  Test Accuracy: {test_acc:.2f}%", flush=True)

    return history


# ══════════════════════════════════════════════════════════════════════════
# Entry point  –  must be inside if __name__ == "__main__" on Windows
#                 so that spawned worker processes don't re-run training
# ══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Required for Windows spawn multiprocessing
    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser(
        description="Train EfficientNet-B2 on PlantVillage"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=os.path.join(
            os.path.dirname(__file__), "..", "..",
            "data", "plantvillage dataset", "color"
        ),
        help="Path to the PlantVillage 'color' folder",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use 20%% of data for a quick smoke-test run",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.data_dir):
        print(f"ERROR: data_dir not found: {args.data_dir}")
        sys.exit(1)

    train(args.data_dir, fast=args.fast)
