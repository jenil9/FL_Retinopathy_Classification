from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
import torch.nn as nn


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """
    Compute a confusion matrix of shape [num_classes, num_classes].
    Rows = true labels, columns = predicted labels.
    """
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def _precision_recall_f1_from_cm(cm: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    num_classes = cm.shape[0]
    precision = np.zeros(num_classes, dtype=np.float64)
    recall = np.zeros(num_classes, dtype=np.float64)
    f1 = np.zeros(num_classes, dtype=np.float64)

    for i in range(num_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp

        prec_i = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec_i = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_i = (2 * prec_i * rec_i / (prec_i + rec_i)) if (prec_i + rec_i) > 0 else 0.0

        precision[i] = prec_i
        recall[i] = rec_i
        f1[i] = f1_i

    return precision, recall, f1


def classification_metrics_from_confusion(
    cm: np.ndarray,
) -> Dict[str, float]:
    """
    Compute accuracy, macro and weighted precision/recall/F1 from a confusion matrix.
    """
    num_classes = cm.shape[0]
    support = cm.sum(axis=1).astype(np.float64)
    total = support.sum()
    correct = np.trace(cm).astype(np.float64)
    accuracy = correct / total if total > 0 else 0.0

    precision, recall, f1 = _precision_recall_f1_from_cm(cm)

    macro_precision = precision.mean() if num_classes > 0 else 0.0
    macro_recall = recall.mean() if num_classes > 0 else 0.0
    macro_f1 = f1.mean() if num_classes > 0 else 0.0

    # Weighted by class support
    weights = support / total if total > 0 else np.zeros_like(support)
    weighted_precision = float((precision * weights).sum())
    weighted_recall = float((recall * weights).sum())
    weighted_f1 = float((f1 * weights).sum())

    return {
        "accuracy": float(accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
    }


def evaluate_with_metrics(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    criterion: nn.Module | None = None,
) -> Tuple[Dict[str, float], np.ndarray, float]:
    """
    Run inference on `loader` and compute classification metrics and confusion matrix.

    Returns: (metrics_dict, confusion_matrix, avg_loss)
    """
    model.eval()
    all_true = []
    all_pred = []
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1)

            all_true.append(labels.cpu().numpy())
            all_pred.append(preds.cpu().numpy())

            if criterion is not None:
                loss = criterion(logits, labels)
                total_loss += loss.item()
                n_batches += 1

    if all_true:
        y_true = np.concatenate(all_true, axis=0)
        y_pred = np.concatenate(all_pred, axis=0)
    else:
        y_true = np.array([], dtype=np.int64)
        y_pred = np.array([], dtype=np.int64)

    cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes)
    metrics = classification_metrics_from_confusion(cm)
    avg_loss = total_loss / n_batches if n_batches > 0 else 0.0
    metrics["loss"] = float(avg_loss)
    return metrics, cm, avg_loss


