from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

from torch.utils.data import DataLoader

from .datasets import (
    IDRID_ROOT_DEFAULT,
    IDRID_TRAIN_IMAGES_REL,
    IDRID_TEST_IMAGES_REL,
    IDRID_TRAIN_LABELS_REL,
    IDRID_TEST_LABELS_REL,
    IDRiDDataset,
    DATAEU_ROOT_DEFAULT,
    DATAEU_IMAGES_REL,
    DataEuDataset,
    load_dataeu_annotation,
    split_train_test_dataframe,
)
from .transforms import get_train_transforms, get_eval_transforms
import pandas as pd


@dataclass
class ClientLoaders:
    train: DataLoader
    test: DataLoader


def build_idrid_client_loaders(
    data_root: Path | None,
    batch_size: int,
    num_workers: int,
    image_size: int,
) -> ClientLoaders:
    """
    Build DataLoaders for the Indian IDRiD client using the official
    training/testing split. The testing CSV is used only for evaluation.
    """
    root = Path(data_root) if data_root is not None else IDRID_ROOT_DEFAULT
    train_images_path = root / IDRID_TRAIN_IMAGES_REL
    test_images_path = root / IDRID_TEST_IMAGES_REL
    train_csv = root / IDRID_TRAIN_LABELS_REL
    test_csv = root / IDRID_TEST_LABELS_REL

    if not train_csv.exists() or not test_csv.exists():
        raise FileNotFoundError(
            f"IDRiD CSVs not found. Expected:\n  {train_csv}\n  {test_csv}"
        )
    if not train_images_path.exists() or not test_images_path.exists():
        raise FileNotFoundError(
            f"IDRiD image folders not found. "
            f"Train: {train_images_path}\nTest: {test_images_path}"
        )

    train_df = pd.read_csv(train_csv)[["Image name", "Retinopathy grade"]].dropna(subset=["Retinopathy grade"])
    test_df = pd.read_csv(test_csv)[["Image name", "Retinopathy grade"]].dropna(subset=["Retinopathy grade"])

    train_tf = get_train_transforms(image_size)
    eval_tf = get_eval_transforms(image_size)

    train_ds = IDRiDDataset(train_images_path, train_df, transform=train_tf)
    test_ds = IDRiDDataset(test_images_path, test_df, transform=eval_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return ClientLoaders(train=train_loader, test=test_loader)


def build_dataeu_client_loaders(
    data_root: Path | None,
    batch_size: int,
    num_workers: int,
    image_size: int,
    test_ratio: float = 0.2,
    random_state: int = 42,
) -> ClientLoaders:
    """
    Build DataLoaders for the European DATAEU client using a random
    train/test split from a single annotation file.
    """
    root = Path(data_root) if data_root is not None else DATAEU_ROOT_DEFAULT
    images_dir = root / DATAEU_IMAGES_REL
    if not images_dir.exists():
        raise FileNotFoundError(f"DATAEU images folder not found: {images_dir}")

    annotation_df = load_dataeu_annotation(root)
    train_df, test_df = split_train_test_dataframe(annotation_df, test_ratio=test_ratio, random_state=random_state)

    train_tf = get_train_transforms(image_size)
    eval_tf = get_eval_transforms(image_size)

    train_ds = DataEuDataset(images_dir, train_df, transform=train_tf)
    test_ds = DataEuDataset(images_dir, test_df, transform=eval_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return ClientLoaders(train=train_loader, test=test_loader)


