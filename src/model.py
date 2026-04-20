"""src.model
Model definitions and helpers for Chest X-ray classification using DenseNet121.

This module implements transfer learning with DenseNet121 using PyTorch.
Functions:
- build_model(...) -> constructs and returns a model ready for training
- save_model(...) and load_model(...) -> convenience I/O for checkpointing

Academic notes:
- We replace the final classifier to match the binary task (Normal vs Pneumonia).
- Optionally freeze backbone weights to train only the classifier head first.
"""

from typing import Tuple

import torch
import torch.nn as nn
import torchvision.models as models


def build_model(num_classes: int = 2,
                pretrained: bool = True,
                freeze_backbone: bool = True,
                device: str = "cpu") -> nn.Module:
    """Construct a DenseNet121 for binary classification.

    Args:
        num_classes: Number of output classes (2 for Normal/Pneumonia).
        pretrained: Load ImageNet pre-trained weights for transfer learning.
        freeze_backbone: If True, freeze feature extractor parameters.
        device: Device string, e.g. 'cpu'.

    Returns:
        model: torch.nn.Module moved to `device`.
    """

    # DenseNet121 is a good starting point for chest X-ray tasks.
    # Using pretrained weights transfers low-level radiographic features.
    model = models.densenet121(pretrained=pretrained)

    # DenseNet classifier is named `classifier` and is a Linear layer.
    num_features = model.classifier.in_features
    model.classifier = nn.Linear(num_features, num_classes)

    if freeze_backbone:
        # Freeze all parameters except the classifier head
        for name, param in model.named_parameters():
            if "classifier" not in name:
                param.requires_grad = False

    model = model.to(device)
    return model


def save_model(model: nn.Module, path: str) -> None:
    """Save model state_dict to `path`.

    Saving only the state_dict keeps checkpoints compact and portable for
    academic dissemination.
    """
    torch.save(model.state_dict(), path)


def load_model(path: str,
               num_classes: int = 2,
               pretrained_backbone: bool = False,
               device: str = "cpu") -> nn.Module:
    """Load a model from `path` into evaluation mode.

    Args:
        path: Path to saved `state_dict`.
        num_classes: Ensure classifier shape matches saved weights.
        pretrained_backbone: If True, initialize backbone with ImageNet weights
                             before loading the checkpoint (useful if checkpoint
                             contains only classifier weights).
        device: Device to map the model to.
    """
    model = models.densenet121(pretrained=pretrained_backbone)
    num_features = model.classifier.in_features
    model.classifier = nn.Linear(num_features, num_classes)

    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    return model


if __name__ == "__main__":
    # Quick sanity check (does not run training) — useful when developing.
    m = build_model(num_classes=2, pretrained=False, freeze_backbone=False)
    x = torch.randn(1, 3, 224, 224)
    y = m(x)
    print("Sanity check output shape:", y.shape)
import torch.nn as nn
import torchvision.models as models

def get_model(num_classes=2, pretrained=True):
    """Return a ResNet18 with a classifier adapted to `num_classes`."""
    model = models.resnet18(pretrained=pretrained)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model
