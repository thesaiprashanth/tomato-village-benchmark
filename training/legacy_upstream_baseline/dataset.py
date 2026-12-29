"""
Dataset loader and data augmentation pipeline for the Tomato-Village dataset.

Handles loading image data from structured directory splits (train, val, test),
applying domain-specific augmentations (RandomResizedCrop, RandomHorizontalFlip,
RandomRotation, ColorJitter, RandomErasing), and constructing PyTorch DataLoaders.
"""

import os
from typing import Dict, List, Tuple
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# Standard ImageNet normalization constants
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Canonical 8 class names for Tomato-Village dataset
CANONICAL_CLASSES: List[str] = [
    "Early_blight",
    "Healthy",
    "Late_blight",
    "Leaf Miner",
    "Magnesium Deficiency",
    "Nitrogen Deficiency",
    "Potassium Deficiency",
    "Spotted Wilt Virus"
]


def get_transforms(img_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Constructs training and validation/test image transformation pipelines.

    Args:
        img_size (int): Target square dimension for input images. Defaults to 224.

    Returns:
        Tuple[transforms.Compose, transforms.Compose]: (train_transform, val_test_transform)
    """
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.2), value="random")
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    return train_transform, val_test_transform


def get_data_loaders(
    data_dir: str = "dataset",
    batch_size: int = 32,
    num_workers: int = 0,
    img_size: int = 224
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str], Dict[int, str]]:
    """
    Creates DataLoaders for train, validation, and test datasets.

    Args:
        data_dir (str): Root path to the dataset folder containing train/, val/, test/.
        batch_size (int): Batch size for training and evaluation.
        num_workers (int): Number of subprocesses for data loading.
        img_size (int): Image size in pixels.

    Returns:
        Tuple containing:
            - train_loader (DataLoader)
            - val_loader (DataLoader)
            - test_loader (DataLoader)
            - class_names (List[str])
            - idx_to_class (Dict[int, str])
    """
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    test_dir = os.path.join(data_dir, "test")

    if not all(os.path.exists(d) for d in [train_dir, val_dir, test_dir]):
        raise FileNotFoundError(
            f"Dataset splits not found under '{data_dir}'. Ensure 'train', 'val', and 'test' subdirectories exist."
        )

    train_transform, val_test_transform = get_transforms(img_size=img_size)

    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(root=val_dir, transform=val_test_transform)
    test_dataset = datasets.ImageFolder(root=test_dir, transform=val_test_transform)

    # Normalize class names (handle potential folder typos like 'Pottassium Deficiency')
    raw_classes = train_dataset.classes
    class_names = [cls.replace("Pottassium", "Potassium") for cls in raw_classes]
    idx_to_class = {i: class_names[i] for i in range(len(class_names))}

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, test_loader, class_names, idx_to_class


if __name__ == "__main__":
    print("Testing dataset loader...")
    try:
        tr_ld, val_ld, tst_ld, classes, idx2cls = get_data_loaders(num_workers=0)
        print(f"Classes found ({len(classes)}): {classes}")
        images, labels = next(iter(tr_ld))
        print(f"Batch images shape: {images.shape}, labels shape: {labels.shape}")
        print("Dataset module test successful!")
    except Exception as e:
        print(f"Dataset loader test error: {e}")
