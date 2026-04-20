import os
from typing import List

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from dataset import get_dataloaders
from model import build_model


def evaluate_and_save_confusion(data_root: str = "data/xray",
                                model_path: str = "model.pth",
                                device: str = "cpu") -> None:
    """Run inference over validation/test set and save confusion matrix.

    Uses `get_dataloaders()` to obtain the validation loader (second return
    value) and the class names. Saves `confusion_matrix.png` at 300 DPI.
    """
    # Get loaders (train_loader, val_loader, class_names)
    _, test_loader, class_names = get_dataloaders(data_root)

    num_classes = len(class_names)

    # Build model and load weights
    model = build_model(num_classes=num_classes, pretrained=False, freeze_backbone=True, device=device)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        raise FileNotFoundError(f"Model weights not found at {model_path}")

    model.eval()

    y_true: List[int] = []
    y_pred: List[int] = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            if outputs.dim() == 1:
                outputs = outputs.unsqueeze(0)
            preds = outputs.argmax(dim=1).cpu().numpy()
            y_pred.extend(preds.tolist())
            y_true.extend(labels.cpu().numpy().tolist())

    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    # Plot and save
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(cmap='Blues', ax=ax, colorbar=True)
    ax.set_title('Confusion Matrix')
    os.makedirs('static', exist_ok=True)
    out_path = os.path.join('static', 'confusion_matrix.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('Saved confusion matrix at', out_path)


if __name__ == '__main__':
    evaluate_and_save_confusion()
