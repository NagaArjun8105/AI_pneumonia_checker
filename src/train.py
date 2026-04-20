import os
from typing import Tuple, List

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from dataset import get_dataloaders
from model import build_model

# Force CPU execution for portability and reproducibility in viva/demo
DEVICE = "cpu"


def train(data_root: str = "data/xray",
          epochs: int = 5,
          lr: float = 1e-3) -> None:
    """Train the classifier head using a frozen feature extractor.

    This function performs the following academic-justified steps:
    - Builds a transfer-learning model (DenseNet121) with a replaced
      classifier and a frozen backbone (feature extractor).
    - Trains only the classifier head using Adam and CrossEntropyLoss.
    - Evaluates validation accuracy after each epoch and saves the
      checkpoint with the best validation accuracy to `model.pth`.

    Args:
        data_root: Root folder containing `train/` and `test/` folders.
        epochs: Number of training epochs.
        lr: Learning rate for the Adam optimizer.
    """

    # Get dataloaders and class names from dataset utilities. The
    # loader defaults are conservative (small batch, num_workers=0)
    train_loader, val_loader, class_names = get_dataloaders(data_root)
    num_classes = len(class_names)

    # Build model with backbone frozen by default (only classifier trains)
    model = build_model(num_classes=num_classes,
                        pretrained=True,
                        freeze_backbone=True,
                        device=DEVICE)

    # Use CrossEntropyLoss for multi-class classification (binary here)
    criterion = nn.CrossEntropyLoss()

    # Configure Adam to update only parameters that require gradients
    # (i.e., the classifier head). This pattern is robust to model
    # implementations that may expose different attribute names.
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(trainable_params, lr=lr)

    best_val_acc = 0.0

    # Lists to store metrics for plotting (saved after training)
    train_acc_list: List[float] = []
    val_acc_list: List[float] = []
    train_loss_list: List[float] = []
    val_loss_list: List[float] = []

    # Training loop: keep CPU-friendly bookkeeping (avoid GPU-specific ops)
    for epoch in range(1, epochs + 1):
        model.train()

        running_loss = 0.0
        correct_train = 0
        total_train = 0

        # Iterate over training batches
        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)

            # Compute CrossEntropy loss and update classifier head
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # Accumulate loss and simple accuracy statistics
            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            preds = outputs.argmax(dim=1)
            correct_train += (preds == labels).sum().item()
            total_train += batch_size

        # Compute epoch-level averages
        avg_train_loss = running_loss / max(total_train, 1)
        train_acc = correct_train / max(total_train, 1)

        # Record training metrics
        train_loss_list.append(avg_train_loss)
        train_acc_list.append(train_acc)

        # Validation: put model into eval mode and avoid grad computations
        model.eval()
        correct_val = 0
        total_val = 0
        running_val_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)
                outputs = model(images)
                # accumulate validation loss for plotting
                loss_val = criterion(outputs, labels)
                running_val_loss += loss_val.item() * labels.size(0)
                preds = outputs.argmax(dim=1)
                correct_val += (preds == labels).sum().item()
                total_val += labels.size(0)

        val_acc = correct_val / max(total_val, 1)
        avg_val_loss = running_val_loss / max(total_val, 1)

        # Record validation metrics
        val_loss_list.append(avg_val_loss)
        val_acc_list.append(val_acc)

        # Save checkpoint if this epoch produced a better validation accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "model.pth")

        # Print concise epoch summary suitable for viva demonstration
        print((f"Epoch [{epoch}/{epochs}] "
               f"Train Loss: {avg_train_loss:.4f} "
               f"Train Acc: {train_acc:.4f} "
               f"Val Acc: {val_acc:.4f} "
               f"Best Val Acc: {best_val_acc:.4f}"))

    # Final message summarizing training outcome
    if os.path.exists("model.pth"):
        print(f"Best model saved to model.pth with val acc {best_val_acc:.4f}")
    else:
        print("Training finished but no model was saved.")

    # After training, save accuracy and loss plots at high resolution (300 DPI)
    os.makedirs('static', exist_ok=True)

    # Accuracy curve
    try:
        epochs_range = list(range(1, len(train_acc_list) + 1))
        plt.figure()
        plt.plot(epochs_range, train_acc_list, label='Train')
        plt.plot(epochs_range, val_acc_list, label='Validation')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title('Training vs Validation Accuracy')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.savefig(os.path.join('static', 'accuracy_curve.png'), dpi=300, bbox_inches='tight')
        plt.close()
    except Exception as e:
        print('Failed to save accuracy curve:', e)

    # Loss curve
    try:
        plt.figure()
        plt.plot(epochs_range, train_loss_list, label='Train')
        plt.plot(epochs_range, val_loss_list, label='Validation')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training vs Validation Loss')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.savefig(os.path.join('static', 'loss_curve.png'), dpi=300, bbox_inches='tight')
        plt.close()
    except Exception as e:
        print('Failed to save loss curve:', e)


if __name__ == "__main__":
    # Run training with defaults; this is intentionally simple so the
    # behaviour is easy to explain during a viva.
    train()
