"""
model.py — Small CNN for MNIST with early stopping.

Provides `train_and_evaluate(lr, batch_size, optimizer_name, num_epochs, seed)`
which returns (validation_accuracy, training_time_seconds).
"""

import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np


# ---------------------------------------------------------------------------
# CNN Architecture
# ---------------------------------------------------------------------------
class SmallCNN(nn.Module):
    """2-conv + 2-FC classifier for MNIST (28×28 grayscale)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),   # -> 16×28×28
            nn.ReLU(),
            nn.MaxPool2d(2),                                # -> 16×14×14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),   # -> 32×14×14
            nn.ReLU(),
            nn.MaxPool2d(2),                                # -> 32×7×7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
_data_cache: dict = {}


def _get_datasets(data_fraction: float = 0.2, seed: int = 42):
    """Return (train_subset, val_subset) of MNIST, cached across calls."""
    key = (data_fraction, seed)
    if key in _data_cache:
        return _data_cache[key]

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    full_train = datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )

    # Use a fraction of the training data for speed
    rng = np.random.RandomState(seed)
    n = len(full_train)
    all_indices = rng.choice(n, size=int(n * data_fraction), replace=False)
    
    # 80/20 train/val split
    split_idx = int(0.8 * len(all_indices))
    train_indices = all_indices[:split_idx]
    val_indices = all_indices[split_idx:]
    
    train_subset = Subset(full_train, train_indices)
    val_subset = Subset(full_train, val_indices)

    _data_cache[key] = (train_subset, val_subset)
    return train_subset, val_subset


# ---------------------------------------------------------------------------
# Training + evaluation
# ---------------------------------------------------------------------------
def train_and_evaluate(
    lr: float = 1e-3,
    batch_size: int = 64,
    optimizer_name: str = "adam",
    num_epochs: int = 5,
    seed: int = 42,
    data_fraction: float = 0.2,
    early_stop_patience: int = 2,
) -> tuple[float, float]:
    """
    Train the CNN on MNIST and return (validation_accuracy, wall_time_seconds).

    Parameters
    ----------
    lr : float
        Learning rate.
    batch_size : int
        Training batch size.
    optimizer_name : str
        One of 'adam', 'sgd', 'rmsprop'.
    num_epochs : int
        Maximum training epochs (early stopping may cut short).
    seed : int
        Random seed for reproducibility.
    data_fraction : float
        Fraction of MNIST training data to use (default 20%).
    early_stop_patience : int
        Stop if val loss doesn't improve for this many consecutive epochs.
    """
    # Seed everything
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Data
    train_ds, val_ds = _get_datasets(data_fraction, seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False,
                            num_workers=0, pin_memory=False)

    # Model
    model = SmallCNN().to(device)
    criterion = nn.CrossEntropyLoss()

    # Optimizer
    opt_name = optimizer_name.lower()
    if opt_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=lr)
    elif opt_name == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    elif opt_name == "rmsprop":
        optimizer = optim.RMSprop(model.parameters(), lr=lr)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    # Training loop with early stopping
    best_val_loss = float("inf")
    patience_counter = 0
    start_time = time.time()

    for epoch in range(num_epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

        # Validation loss
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                val_loss += criterion(model(images), labels).item() * images.size(0)
        val_loss /= len(val_ds)

        # Early stopping check
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                break

    train_time = time.time() - start_time

    # Final validation accuracy
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    val_accuracy = correct / total
    return val_accuracy, train_time


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    acc, t = train_and_evaluate(lr=1e-3, batch_size=64, optimizer_name="adam",
                                num_epochs=3, seed=42)
    print(f"Validation accuracy: {acc:.4f}  |  Training time: {t:.1f}s")
