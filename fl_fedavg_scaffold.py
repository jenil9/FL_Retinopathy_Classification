#!/usr/bin/env python3
"""
Federated training script for DR classification with two clients:
- Client 1: IDRiD Disease Grading (India)
- Client 2: DATAEU (Europe)

Supports:
- FedAvg
- SCAFFOLD (with control variates)
- Per-round evaluation on each client's test set
- CSV logging for term-paper plots/tables
"""

from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from core.clients import (
    build_idrid_client_loaders,
    build_dataeu_client_loaders,
    ClientLoaders,
)
from core.datasets import NUM_CLASSES_4
from core.models import build_resnet18
from core.train_eval import train_epoch
from metrics import evaluate_with_metrics


@dataclass
class ClientState:
    name: str
    loaders: ClientLoaders
    num_samples: int


def _freeze_all_but_classifier(model: nn.Module) -> nn.Module:
    """
    Freeze all parameters except the final classifier head (assumed to be `fc`).
    """
    for name, param in model.named_parameters():
        if name.startswith("fc."):
            param.requires_grad = True
        else:
            param.requires_grad = False
    return model


def _aggregate_fedavg(
    global_model: nn.Module,
    client_models: List[Tuple[nn.Module, int]],
) -> None:
    """
    In-place FedAvg aggregation on global_model parameters.
    client_models: list of (model, num_samples) pairs.
    """
    total_samples = sum(n for _, n in client_models)
    global_state = global_model.state_dict()

    # Initialize only floating-point parameters/buffers to zero for accumulation.
    for k, v in global_state.items():
        if torch.is_floating_point(v):
            v.zero_()

    # Accumulate weighted averages for floating-point tensors.
    for model, n_k in client_models:
        w_k = model.state_dict()
        weight = n_k / total_samples
        for k, v in global_state.items():
            if torch.is_floating_point(v):
                v.add_(w_k[k] * weight)

    # For non-floating tensors (e.g., counters like num_batches_tracked),
    # just copy the value from the first client's model to keep dtypes intact.
    first_state = client_models[0][0].state_dict()
    for k, v in global_state.items():
        if not torch.is_floating_point(v):
            global_state[k] = first_state[k].clone()

    global_model.load_state_dict(global_state)


def _init_control_variates(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {name: torch.zeros_like(param.data) for name, param in model.named_parameters() if param.requires_grad}


def _scaffold_local_train(
    model: nn.Module,
    global_model: nn.Module,
    c_global: Dict[str, torch.Tensor],
    c_client: Dict[str, torch.Tensor],
    loader,
    criterion: nn.Module,
    device: torch.device,
    lr: float,
    local_epochs: int,
) -> Tuple[nn.Module, Dict[str, torch.Tensor]]:
    """
    Local training step for a single client under SCAFFOLD.
    Returns the updated client model and the new client control variates.
    """
    model = copy.deepcopy(model)
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    for _ in range(local_epochs):
        model.train()
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()

            # Adjust gradients: SCAFFOLD uses w = w - lr * (g + c - c_k), so grad += c_global - c_client
            with torch.no_grad():
                for (name, p), (_, p_global) in zip(model.named_parameters(), global_model.named_parameters()):
                    if not p.requires_grad:
                        continue
                    if name in c_client:
                        if p.grad is not None:
                            p.grad.add_(c_global[name] - c_client[name])

            optimizer.step()

    # Update client control variates: c_k_new = c_k - c + (1 / (K * lr)) * (w_global - w_local)
    # K = number of local gradient steps = local_epochs * len(loader)
    num_local_steps = local_epochs * len(loader)
    new_c_client: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for (name, p_global), (_, p_client) in zip(global_model.named_parameters(), model.named_parameters()):
            if not p_global.requires_grad:
                continue
            delta = (p_global.data - p_client.data) / (num_local_steps * lr)
            new_c_client[name] = c_client[name] - c_global[name] + delta
    return model, new_c_client


def run_federated_training(
    method: str,
    idrid_root: Path,
    dataeu_root: Path,
    out_dir: Path,
    num_rounds: int,
    local_epochs: int,
    batch_size: int,
    lr: float,
    image_size: int,
    num_workers: int,
) -> Tuple[nn.Module, List[ClientState]]:
    """
    Run federated training with the chosen method ("fedavg" or "scaffold").
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build client loaders
    idrid_loaders = build_idrid_client_loaders(idrid_root, batch_size, num_workers, image_size)
    dataeu_loaders = build_dataeu_client_loaders(dataeu_root, batch_size, num_workers, image_size)

    clients: List[ClientState] = [
        ClientState(
            name="idrid",
            loaders=idrid_loaders,
            num_samples=len(idrid_loaders.train.dataset),
        ),
        ClientState(
            name="dataeu",
            loaders=dataeu_loaders,
            num_samples=len(dataeu_loaders.train.dataset),
        ),
    ]

    global_model = build_resnet18(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()

    out_dir.mkdir(parents=True, exist_ok=True)
    history_csv = out_dir / f"history_{method}.csv"

    with history_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "round",
                "client",
                "method",
                "val_loss",
                "val_acc",
                "val_macro_f1",
            ],
        )
        writer.writeheader()

        # SCAFFOLD control variates
        c_global: Dict[str, torch.Tensor] = {}
        c_clients: Dict[str, Dict[str, torch.Tensor]] = {}
        if method == "scaffold":
            c_global = _init_control_variates(global_model)
            for c in clients:
                c_clients[c.name] = _init_control_variates(global_model)

        for rnd in range(1, num_rounds + 1):
            print(f"\n=== Round {rnd}/{num_rounds} ({method}) ===")

            # Local updates
            client_models_and_sizes: List[Tuple[nn.Module, int]] = []
            for c in clients:
                if method == "fedavg":
                    local_model = copy.deepcopy(global_model)
                    optimizer = torch.optim.SGD(local_model.parameters(), lr=lr)
                    for _ in range(local_epochs):
                        train_epoch(local_model, c.loaders.train, criterion, optimizer, device)
                    client_models_and_sizes.append((local_model, c.num_samples))
                elif method == "scaffold":
                    c_k = c_clients[c.name]
                    local_model, new_c_k = _scaffold_local_train(
                        model=global_model,
                        global_model=global_model,
                        c_global=c_global,
                        c_client=c_k,
                        loader=c.loaders.train,
                        criterion=criterion,
                        device=device,
                        lr=lr,
                        local_epochs=local_epochs,
                    )
                    c_clients[c.name] = new_c_k
                    client_models_and_sizes.append((local_model, c.num_samples))
                else:
                    raise ValueError(f"Unknown method: {method}")

            # Aggregate
            if method == "fedavg":
                _aggregate_fedavg(global_model, client_models_and_sizes)
            elif method == "scaffold":
                # FedAvg on parameters
                _aggregate_fedavg(global_model, client_models_and_sizes)
                # Update global control variate c as average of client changes
                with torch.no_grad():
                    delta_sum = {k: torch.zeros_like(v) for k, v in c_global.items()}
                    for c in clients:
                        c_k = c_clients[c.name]
                        for name in delta_sum.keys():
                            delta_sum[name] += c_k[name] - c_global[name]
                    for name in c_global.keys():
                        c_global[name] = c_global[name] + delta_sum[name] / len(clients)

            # Evaluation on each client's test set (no leakage from training/test)
            for c in clients:
                metrics, _, _ = evaluate_with_metrics(
                    global_model,
                    c.loaders.test,
                    device=device,
                    num_classes=NUM_CLASSES_4,
                    criterion=criterion,
                )
                row = {
                    "round": rnd,
                    "client": c.name,
                    "method": method,
                    "val_loss": metrics["loss"],
                    "val_acc": metrics["accuracy"],
                    "val_macro_f1": metrics["macro_f1"],
                }
                writer.writerow(row)
                print(
                    f"[{method}] round={rnd} client={c.name} "
                    f"loss={metrics['loss']:.4f} acc={metrics['accuracy']:.4f} "
                    f"macro_f1={metrics['macro_f1']:.4f}"
                )

    return global_model, clients


def personalize_clients(
    global_model: nn.Module,
    clients: List[ClientState],
    out_dir: Path,
    image_size: int,
    batch_size: int,
    num_workers: int,
    personal_epochs: int = 5,
    personal_lr: float = 1e-3,
) -> None:
    """
    For each client, start from the final global model and fine-tune only
    the classifier head on the client's training data, then evaluate on its
    own test set. Saves a CSV with final personalized metrics per client.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "personalized_metrics.csv"

    criterion = nn.CrossEntropyLoss()

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "client",
                "loss",
                "accuracy",
                "macro_f1",
                "macro_precision",
                "macro_recall",
                "weighted_f1",
                "weighted_precision",
                "weighted_recall",
            ],
        )
        writer.writeheader()

        for c in clients:
            print(f"\n=== Personalizing for client: {c.name} ===")
            model = copy.deepcopy(global_model).to(device)
            model = _freeze_all_but_classifier(model)

            optimizer = torch.optim.Adam(
                [p for p in model.parameters() if p.requires_grad],
                lr=personal_lr,
            )

            for epoch in range(1, personal_epochs + 1):
                train_loss, train_acc = train_epoch(
                    model=model,
                    loader=c.loaders.train,
                    criterion=criterion,
                    optimizer=optimizer,
                    device=device,
                )
                print(
                    f"[personalize] client={c.name} epoch={epoch} "
                    f"train_loss={train_loss:.4f} train_acc={train_acc:.4f}"
                )

            metrics, cm, _ = evaluate_with_metrics(
                model,
                c.loaders.test,
                device=device,
                num_classes=NUM_CLASSES_4,
                criterion=criterion,
            )

            writer.writerow(
                {
                    "client": c.name,
                    "loss": metrics["loss"],
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "macro_precision": metrics["macro_precision"],
                    "macro_recall": metrics["macro_recall"],
                    "weighted_f1": metrics["weighted_f1"],
                    "weighted_precision": metrics["weighted_precision"],
                    "weighted_recall": metrics["weighted_recall"],
                }
            )

            # Optionally, save confusion matrix per client as .npy for later plotting
            cm_path = out_dir / f"cm_personalized_{c.name}.npy"
            try:
                import numpy as np

                np.save(cm_path, cm)
            except Exception:
                # If numpy is unavailable for some reason, skip saving CM.
                pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Federated DR training with FedAvg/SCAFFOLD")
    parser.add_argument("--idrid_root", type=str, default=None, help="Path to 'B. Disease Grading' folder")
    parser.add_argument("--dataeu_root", type=str, default=None, help="Path to DATAEU folder")
    parser.add_argument("--out_dir", type=str, default="results", help="Directory to save logs and metrics")
    parser.add_argument("--method", type=str, choices=["fedavg", "scaffold"], default="fedavg")
    parser.add_argument("--num_rounds", type=int, default=20)
    parser.add_argument("--local_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--personalize_after",
        action="store_true",
        help="After federated training, run client-specific personalization (fine-tune classifier head).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    idrid_root = Path(args.idrid_root) if args.idrid_root is not None else Path(__file__).resolve().parent / "datasets" / "B. Disease Grading"
    dataeu_root = Path(args.dataeu_root) if args.dataeu_root is not None else Path(__file__).resolve().parent / "datasets" / "DATAEU"
    out_dir = Path(args.out_dir) / args.method

    global_model, clients = run_federated_training(
        method=args.method,
        idrid_root=idrid_root,
        dataeu_root=dataeu_root,
        out_dir=out_dir,
        num_rounds=args.num_rounds,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        image_size=args.image_size,
        num_workers=args.num_workers,
    )

    if args.personalize_after:
        personalize_clients(
            global_model=global_model,
            clients=clients,
            out_dir=out_dir,
            image_size=args.image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )


if __name__ == "__main__":
    main()

