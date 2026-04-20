"""src.dataset
Utilities to build PyTorch dataloaders for Chest X-ray classification.

This module prepares ImageNet-normalized transforms and returns
train/test dataloaders using ``torchvision.datasets.ImageFolder``.

Key design points (academic style):
- Image size is configurable (default 224) to match DenseNet121 input.
- ImageNet normalization is applied for transfer learning consistency.
- Data augmentation for training is minimal but appropriate for X-rays
  (random horizontal flip and small color/jitter to increase robustness).
"""

import os
from typing import Tuple, List

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_dataloaders(data_dir: str,
                    batch_size: int = 8,
                    img_size: int = 224,
                    num_workers: int = 0,
                    pin_memory: bool = False) -> Tuple[DataLoader, DataLoader, List[str]]:
    """Create train and test dataloaders.

    Args:
        data_dir: Root directory containing `train/` and `val/` (or `test/`) folders.
        batch_size: Batch size for loaders.
        img_size: Shorter side will be resized to this value (square crop applied).
        num_workers: Number of loader worker processes. Use 0 on Windows CPU.
        pin_memory: Whether to pin memory in DataLoader.

    Returns:
        train_loader, test_loader, class_names

    Directory layout expected:
    data_dir/
        train/ (ImageFolder structure: class subfolders)
        val/   (ImageFolder structure)  # or `test/` for older layouts
    """

    # ImageNet normalization (required for transfer learning consistency)
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    # Training transforms: modest augmentation for medical images
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.05, contrast=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    # Test transforms: deterministic
    test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    train_dir = os.path.join(data_dir, "train")
    # Prefer `val/` but fall back to `test/` for compatibility
    val_dir_candidate = os.path.join(data_dir, "val")
    test_dir = os.path.join(data_dir, "test")
    val_dir = val_dir_candidate if os.path.exists(val_dir_candidate) else test_dir

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=test_transform)

    # On Windows and CPU-only environments, keep num_workers small (0 or 2)
    train_loader = DataLoader(train_dataset,
                              batch_size=batch_size,
                              shuffle=True,
                              num_workers=num_workers,
                              pin_memory=pin_memory)

    val_loader = DataLoader(val_dataset,
                            batch_size=batch_size,
                            shuffle=False,
                            num_workers=num_workers,
                            pin_memory=pin_memory)

    class_names = train_dataset.classes
    return train_loader, val_loader, class_names
