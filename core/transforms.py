from __future__ import annotations

from typing import Tuple

from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_normalize_transform():
    return transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)


def get_train_transforms(image_size: int) -> transforms.Compose:
    """
    Training-time transforms, shared across clients.
    Matches the paper plan: resize, normalization, and basic augmentations.
    """
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            get_normalize_transform(),
        ]
    )


def get_eval_transforms(image_size: int) -> transforms.Compose:
    """
    Evaluation-time transforms (no augmentation).
    """
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            get_normalize_transform(),
        ]
    )


