#!/usr/bin/env python3
"""
Train a ResNet model on the IDRiD (B. Disease Grading) dataset.
Task: 4-class Retinopathy grade classification (0-3) after collapsing grade 4 into 3.
"""

import argparse
from pathlib import Path

import pandas as pd
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from core.datasets import (
    IDRID_ROOT_DEFAULT,
    IDRID_TRAIN_IMAGES_REL,
    IDRID_TEST_IMAGES_REL,
    IDRID_TRAIN_LABELS_REL,
    IDRID_TEST_LABELS_REL,
    IDRiDDataset,
)
from core.models import build_resnet18
from core.train_eval import train_epoch, evaluate
from core.transforms import get_train_transforms, get_eval_transforms


# ---------------------------------------------------------------------------
# Paths (relative to project root or --data_root)
# ---------------------------------------------------------------------------
DEFAULT_DATA_ROOT = IDRID_ROOT_DEFAULT


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train ResNet18 on IDRiD Disease Grading")
    parser.add_argument("--data_root", type=str, default=str(DEFAULT_DATA_ROOT),
                        help="Path to 'B. Disease Grading' folder")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--save", type=str, default="checkpoints",
                        help="Directory to save best model")
    parser.add_argument("--no_pretrained", action="store_true", help="Do not use ImageNet pretrained weights")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    train_images_path = data_root / IDRID_TRAIN_IMAGES_REL
    test_images_path = data_root / IDRID_TEST_IMAGES_REL
    train_csv = data_root / IDRID_TRAIN_LABELS_REL
    test_csv = data_root / IDRID_TEST_LABELS_REL

    if not train_csv.exists() or not test_csv.exists():
        raise FileNotFoundError(
            f"Label CSVs not found. Expected:\n  {train_csv}\n  {test_csv}"
        )
    if not train_images_path.exists():
        raise FileNotFoundError(
            f"Training images folder not found: {train_images_path}\n"
            "Please place IDRiD images in '1. Original Images/a. Training Set' (e.g. IDRiD_001.jpg)."
        )
    if not test_images_path.exists():
        raise FileNotFoundError(
            f"Testing images folder not found: {test_images_path}"
        )

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    # Use only columns we need and drop rows with missing label
    train_df = train_df[["Image name", "Retinopathy grade"]].dropna(subset=["Retinopathy grade"])
    test_df = test_df[["Image name", "Retinopathy grade"]].dropna(subset=["Retinopathy grade"])

    train_tf = get_train_transforms(args.image_size)
    eval_tf = get_eval_transforms(args.image_size)

    train_ds = IDRiDDataset(train_images_path, train_df, transform=train_tf)
    test_ds = IDRiDDataset(test_images_path, test_df, transform=eval_tf)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_resnet18(pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    os.makedirs(args.save, exist_ok=True)
    best_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()
        print(f"Epoch {epoch:3d}  train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            out_path = Path(args.save) / "best_resnet18_idrid.pt"
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "val_acc": val_acc}, out_path)
            print(f"  -> saved best model to {out_path}")

    print(f"Done. Best validation accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()
