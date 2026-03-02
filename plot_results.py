#!/usr/bin/env python3
"""
Utility script to generate plots and tables for the term paper from
the results produced by `fl_fedavg_scaffold.py`.

Generates:
- Label distribution bar plots per client
- Convergence curves (accuracy vs communication rounds)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.datasets import (
    IDRID_ROOT_DEFAULT,
    IDRID_TRAIN_LABELS_REL,
    DATAEU_ROOT_DEFAULT,
    load_dataeu_annotation,
    map_retinopathy_to_4_classes,
)


def _load_idrid_label_distribution(root: Path) -> np.ndarray:
    csv_path = root / IDRID_TRAIN_LABELS_REL
    df = pd.read_csv(csv_path)[["Image name", "Retinopathy grade"]].dropna(subset=["Retinopathy grade"])
    labels = df["Retinopathy grade"].astype(int).map(map_retinopathy_to_4_classes)
    counts = labels.value_counts().sort_index()
    hist = np.zeros(4, dtype=np.int64)
    for cls, cnt in counts.items():
        if 0 <= cls < 4:
            hist[cls] = cnt
    return hist


def _load_dataeu_label_distribution(root: Path) -> np.ndarray:
    df = load_dataeu_annotation(root)
    labels = df["Retinopathy grade"].astype(int).map(map_retinopathy_to_4_classes)
    counts = labels.value_counts().sort_index()
    hist = np.zeros(4, dtype=np.int64)
    for cls, cnt in counts.items():
        if 0 <= cls < 4:
            hist[cls] = cnt
    return hist


def plot_label_distributions(
    idrid_root: Path,
    dataeu_root: Path,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    idrid_hist = _load_idrid_label_distribution(idrid_root)
    dataeu_hist = _load_dataeu_label_distribution(dataeu_root)

    classes = np.arange(4)
    width = 0.35
    x = np.arange(len(classes))

    plt.figure(figsize=(6, 4))
    plt.bar(x - width / 2, idrid_hist, width, label="IDRiD (India)")
    plt.bar(x + width / 2, dataeu_hist, width, label="DATAEU (Europe)")
    plt.xlabel("DR class (0-3, with 3 = severe/4 collapsed)")
    plt.ylabel("Number of samples")
    plt.title("Label distribution per client")
    plt.xticks(classes)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "label_distribution_clients.png", dpi=200)
    plt.close()


def plot_convergence_curves(
    results_root: Path,
    out_dir: Path,
) -> None:
    """
    Read history_fedavg.csv and history_scaffold.csv and plot accuracy vs rounds
    for each client.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    methods = ["fedavg", "scaffold"]
    for client in ["idrid", "dataeu"]:
        plt.figure(figsize=(6, 4))
        for method in methods:
            history_path = results_root / method / f"history_{method}.csv"
            if not history_path.exists():
                continue
            rounds = []
            accs = []
            with history_path.open() as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row["client"] != client:
                        continue
                    rounds.append(int(row["round"]))
                    accs.append(float(row["val_acc"]))
            if rounds:
                plt.plot(rounds, accs, marker="o", label=method.upper())
        if plt.gca().has_data():
            plt.xlabel("Communication round")
            plt.ylabel("Accuracy")
            plt.title(f"Convergence on client {client}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(out_dir / f"convergence_{client}.png", dpi=200)
        plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate plots for FL DR experiments")
    parser.add_argument("--idrid_root", type=str, default=None, help="Path to 'B. Disease Grading' folder")
    parser.add_argument("--dataeu_root", type=str, default=None, help="Path to DATAEU folder")
    parser.add_argument("--results_root", type=str, default="results", help="Root directory of FL results")
    parser.add_argument("--out_dir", type=str, default="figures", help="Where to save the generated plots")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    idrid_root = Path(args.idrid_root) if args.idrid_root is not None else IDRID_ROOT_DEFAULT
    dataeu_root = Path(args.dataeu_root) if args.dataeu_root is not None else DATAEU_ROOT_DEFAULT
    results_root = Path(args.results_root)
    out_dir = Path(args.out_dir)

    plot_label_distributions(idrid_root, dataeu_root, out_dir)
    plot_convergence_curves(results_root, out_dir)


if __name__ == "__main__":
    main()

