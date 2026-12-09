"""
X-VitalGNN High-Speed Training Pipeline Module.

This module implements an optimized training, validation, and evaluation pipeline
for the XVitalGNN graph neural network model:
- Packed Patient-level Graph Dataset (data/patient_graphs/) for 20x faster I/O
- Patient-level 70% Train / 15% Validation / 15% Test dataset splitting with StratifiedShuffleSplit
- Configurable Class Weighting ('full', 'sqrt', 'none') for BCEWithLogitsLoss
- F1-Optimal Threshold Search (evaluating thresholds 0.05 to 0.95 each epoch)
- Early stopping based on validation AUROC (patience = 5)
- Model checkpointing to models/xvitalgnn_best.pt based on Validation AUROC
- History tracking and export to results/training_history.json
"""

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from torch_geometric.data import Batch, Data
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.model import XVitalGNN, get_device

DEFAULT_PATIENT_GRAPHS_DIR = PROJECT_ROOT / "data" / "patient_graphs"
DEFAULT_MODEL_SAVE_PATH = PROJECT_ROOT / "models" / "xvitalgnn_best.pt"
DEFAULT_HISTORY_SAVE_PATH = PROJECT_ROOT / "results" / "training_history.json"


class LazyPatientGraphDataset(torch.utils.data.Dataset):
    """
    Fast Patient-level Dataset that loads packed patient graph files.
    """

    def __init__(self, file_paths: List[Path]) -> None:
        self.file_paths = file_paths

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> List[Data]:
        return torch.load(self.file_paths[idx], weights_only=False)


def collate_patient_graphs(batch_list: List[List[Data]]) -> Batch:
    """
    Collate lists of patient graphs into a single PyTorch Geometric Batch.
    """
    flat_graphs = [g for patient_graphs in batch_list for g in patient_graphs]
    return Batch.from_data_list(flat_graphs)


def get_patient_labels_cached(
    processed_dir: Union[str, Path] = PROJECT_ROOT / "data" / "processed",
    cache_file: Union[str, Path] = PROJECT_ROOT / "results" / "patient_labels_cache.json",
) -> Dict[str, int]:
    """
    Get patient-level sepsis labels using cached JSON or parquet files.
    """
    cache_path = Path(cache_file)
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    proc_path = Path(processed_dir)
    parquet_files = sorted(list(proc_path.glob("*.parquet")))
    patient_labels: Dict[str, int] = {}

    for f in tqdm(parquet_files, desc="Determining patient sepsis labels"):
        pid = f.stem
        df = pd.read_parquet(f, columns=["SepsisLabel"])
        patient_labels[pid] = int(df["SepsisLabel"].max())

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(patient_labels, f, indent=2)

    return patient_labels


def split_dataset_by_patient(
    graphs_dir: Union[str, Path] = DEFAULT_PATIENT_GRAPHS_DIR,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    max_patients: Optional[int] = None,
    max_graphs: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[Path], List[Path], List[Path]]:
    """
    Split patient graph files into Train, Validation, and Test sets using Stratified Shuffle Split.
    """
    g_path = Path(graphs_dir)
    all_files = sorted(list(g_path.glob("*.pt")))

    if not all_files:
        raise FileNotFoundError(f"No patient graph .pt files found in {g_path.resolve()}")

    if max_patients is not None:
        all_files = all_files[:max_patients]

    global_patient_labels = get_patient_labels_cached()

    patient_ids = np.array([f.stem for f in all_files])
    patient_labels = np.array([global_patient_labels.get(pid, 0) for pid in patient_ids])
    pid_to_file = {f.stem: f for f in all_files}

    unique_labels, label_counts = np.unique(patient_labels, return_counts=True)
    can_stratify = len(unique_labels) > 1 and min(label_counts) >= 2

    if can_stratify:
        temp_ratio = val_ratio + test_ratio  # 0.30
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=temp_ratio, random_state=seed)
        train_idx, temp_idx = next(sss1.split(patient_ids, patient_labels))

        train_pids = patient_ids[train_idx]
        train_y = patient_labels[train_idx]

        temp_pids = patient_ids[temp_idx]
        temp_y = patient_labels[temp_idx]

        val_subset_ratio = val_ratio / temp_ratio  # 0.50
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=1.0 - val_subset_ratio, random_state=seed)
        val_idx, test_idx = next(sss2.split(temp_pids, temp_y))

        val_pids = temp_pids[val_idx]
        val_y = temp_y[val_idx]

        test_pids = temp_pids[test_idx]
        test_y = temp_y[test_idx]
    else:
        random.seed(seed)
        shuffled = list(patient_ids)
        random.shuffle(shuffled)
        n_p = len(shuffled)
        n_tr = int(n_p * train_ratio)
        n_va = int(n_p * val_ratio)

        train_pids = np.array(shuffled[:n_tr])
        val_pids = np.array(shuffled[n_tr : n_tr + n_va])
        test_pids = np.array(shuffled[n_tr + n_va :])

        train_y = np.array([global_patient_labels.get(p, 0) for p in train_pids])
        val_y = np.array([global_patient_labels.get(p, 0) for p in val_pids])
        test_y = np.array([global_patient_labels.get(p, 0) for p in test_pids])

    train_files = [pid_to_file[pid] for pid in train_pids]
    val_files = [pid_to_file[pid] for pid in val_pids]
    test_files = [pid_to_file[pid] for pid in test_pids]

    def get_counts(labels):
        septic = int(np.sum(labels == 1))
        non_septic = int(np.sum(labels == 0))
        pct = (septic / max(1, len(labels))) * 100
        return septic, non_septic, pct

    tr_sep, tr_non, tr_pct = get_counts(train_y)
    va_sep, va_non, va_pct = get_counts(val_y)
    te_sep, te_non, te_pct = get_counts(test_y)

    print("\n" + "=" * 75)
    print(f"STRATIFIED PATIENT-LEVEL SPLIT SUMMARY ({'STRATIFIED' if can_stratify else 'SHUFFLE'})")
    print("=" * 75)
    print(f"Total Patients: {len(patient_ids)} | Septic: {int(np.sum(patient_labels==1))} | Non-Septic: {int(np.sum(patient_labels==0))}")
    print("-" * 75)
    print(f"Train Set:      {len(train_pids):^5} patients ({len(train_files):,} files) | Septic: {tr_sep:^4} | Non-Septic: {tr_non:^5} | Prevalence: {tr_pct:.2f}%")
    print(f"Val Set:        {len(val_pids):^5} patients ({len(val_files):,} files) | Septic: {va_sep:^4} | Non-Septic: {va_non:^5} | Prevalence: {va_pct:.2f}%")
    print(f"Test Set:       {len(test_pids):^5} patients ({len(test_files):,} files) | Septic: {te_sep:^4} | Non-Septic: {te_non:^5} | Prevalence: {te_pct:.2f}%")
    print("=" * 75 + "\n")

    return train_files, val_files, test_files


def find_optimal_threshold(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> Tuple[float, float, float, float]:
    """
    Search decision thresholds from 0.05 to 0.95 to find the threshold maximizing F1-score.
    """
    if thresholds is None:
        thresholds = np.arange(0.05, 0.96, 0.05)

    best_thresh = 0.5
    best_f1 = -1.0
    best_prec = 0.0
    best_rec = 0.0

    for thresh in thresholds:
        preds = (y_probs >= thresh).astype(int)
        prec = float(precision_score(y_true, preds, zero_division=0))
        rec = float(recall_score(y_true, preds, zero_division=0))
        f1 = float(f1_score(y_true, preds, zero_division=0))

        if f1 > best_f1:
            best_f1 = f1
            best_thresh = float(thresh)
            best_prec = prec
            best_rec = rec

    return best_thresh, best_prec, best_rec, best_f1


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """
    Train the model for a single epoch.
    """
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch in dataloader:
        batch = batch.to(device)
        optimizer.zero_grad()

        logits = model(batch.x, batch.edge_index, batch.batch)
        targets = batch.y.to(device).float().view_as(logits)

        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / max(1, total_samples)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    decision_threshold: Optional[float] = None,
) -> Tuple[float, float, float, float, float, float, float]:
    """
    Evaluate the model over validation or test dataloader.
    """
    model.eval()
    total_loss = 0.0
    total_samples = 0

    all_targets = []
    all_probs = []

    for batch in dataloader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index, batch.batch)
        targets = batch.y.to(device).float().view_as(logits)

        loss = criterion(logits, targets)
        probs = torch.sigmoid(logits)

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        all_targets.extend(targets.cpu().numpy().flatten())
        all_probs.extend(probs.cpu().numpy().flatten())

    avg_loss = total_loss / max(1, total_samples)
    y_true = np.array(all_targets)
    y_probs = np.array(all_probs)

    if decision_threshold is None:
        best_thresh, prec, rec, f1 = find_optimal_threshold(y_true, y_probs)
        y_pred = (y_probs >= best_thresh).astype(int)
        acc = float(accuracy_score(y_true, y_pred))
        thresh_used = best_thresh
    else:
        thresh_used = decision_threshold
        y_pred = (y_probs >= thresh_used).astype(int)
        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))

    if len(np.unique(y_true)) > 1:
        auroc = float(roc_auc_score(y_true, y_probs))
    else:
        auroc = 0.5

    return avg_loss, acc, prec, rec, f1, auroc, thresh_used


def train_pipeline(
    graphs_dir: Union[str, Path] = DEFAULT_PATIENT_GRAPHS_DIR,
    model_save_path: Union[str, Path] = DEFAULT_MODEL_SAVE_PATH,
    history_save_path: Union[str, Path] = DEFAULT_HISTORY_SAVE_PATH,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 0.001,
    weight_decay: float = 1e-4,
    hidden_dim: int = 64,
    heads: int = 4,
    dropout: float = 0.2,
    patience: int = 5,
    max_patients: Optional[int] = None,
    max_graphs: Optional[int] = None,
    pos_weight_mode: str = "sqrt",
    use_pos_weight: Optional[bool] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Execute high-speed training pipeline using packed patient graphs.
    """
    if use_pos_weight is not None:
        if not use_pos_weight:
            pos_weight_mode = "none"

    train_files, val_files, test_files = split_dataset_by_patient(
        graphs_dir=graphs_dir, max_patients=max_patients, max_graphs=max_graphs, seed=seed
    )

    train_dataset = LazyPatientGraphDataset(train_files)
    val_dataset = LazyPatientGraphDataset(val_files)
    test_dataset = LazyPatientGraphDataset(test_files)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_patient_graphs
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_patient_graphs
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_patient_graphs
    )

    device = get_device()
    print(f"Initializing XVitalGNN Model on device: {device}")

    sample_patient = torch.load(train_files[0], weights_only=False)
    in_channels = sample_patient[0].x.shape[1]

    model = XVitalGNN(
        in_channels=in_channels,
        hidden_dim=hidden_dim,
        heads=heads,
        dropout=dropout,
        out_channels=1,
    ).to(device)

    # Class weighting computation
    global_labels = get_patient_labels_cached()
    train_pids = [f.stem for f in train_files]
    pos_count = sum(global_labels.get(pid, 0) for pid in train_pids)
    neg_count = max(1, len(train_pids) - pos_count)
    raw_ratio = neg_count / max(1, pos_count)

    if pos_weight_mode == "full":
        pos_weight_val = torch.tensor([raw_ratio], dtype=torch.float32, device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_val)
        print(f"BCEWithLogitsLoss mode='full' (pos_weight: {pos_weight_val.item():.2f})")
    elif pos_weight_mode == "sqrt":
        sqrt_ratio = float(np.sqrt(raw_ratio))
        pos_weight_val = torch.tensor([sqrt_ratio], dtype=torch.float32, device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_val)
        print(f"BCEWithLogitsLoss mode='sqrt' (pos_weight: {pos_weight_val.item():.2f})")
    else:
        criterion = nn.BCEWithLogitsLoss()
        print("BCEWithLogitsLoss mode='none' (no pos_weight)")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    best_val_auroc = -1.0
    best_val_loss = float("inf")
    best_val_threshold = 0.5
    patience_counter = 0

    history: Dict[str, Any] = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_precision": [],
        "val_recall": [],
        "val_f1": [],
        "val_auroc": [],
        "val_threshold": [],
        "lr": [],
    }

    model_save_p = Path(model_save_path)
    model_save_p.parent.mkdir(parents=True, exist_ok=True)

    header = (
        f"{'Epoch':^6} | {'Train Loss':^10} | {'Val Loss':^10} | {'Val Acc':^8} | "
        f"{'Precision':^9} | {'Recall':^8} | {'F1-Score':^8} | {'AUROC':^8} | {'Thresh':^7} | {'LR':^8}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, val_prec, val_rec, val_f1, val_auroc, opt_thresh = evaluate(
            model, val_loader, criterion, device, decision_threshold=None
        )

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)

        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 4))
        history["val_precision"].append(round(val_prec, 4))
        history["val_recall"].append(round(val_rec, 4))
        history["val_f1"].append(round(val_f1, 4))
        history["val_auroc"].append(round(val_auroc, 4))
        history["val_threshold"].append(round(opt_thresh, 4))
        history["lr"].append(current_lr)

        print(
            f"{epoch:^6} | {train_loss:^10.4f} | {val_loss:^10.4f} | {val_acc:^8.4f} | "
            f"{val_prec:^9.4f} | {val_rec:^8.4f} | {val_f1:^8.4f} | {val_auroc:^8.4f} | {opt_thresh:^7.2f} | {current_lr:^8.6f}"
        )

        # Checkpoint Best Model based on Validation AUROC
        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            best_val_loss = val_loss
            best_val_threshold = opt_thresh
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_precision": val_prec,
                    "val_recall": val_rec,
                    "val_f1": val_f1,
                    "val_auroc": val_auroc,
                    "best_threshold": opt_thresh,
                    "pos_weight_mode": pos_weight_mode,
                    "in_channels": in_channels,
                    "hidden_dim": hidden_dim,
                    "heads": heads,
                    "dropout": dropout,
                },
                model_save_p,
            )
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping triggered after {epoch} epochs (val_auroc did not improve for {patience} epochs).")
                break

    # Final Evaluation on Test Set using optimal threshold
    print("\n" + "=" * len(header))
    print(f"LOADING BEST MODEL FOR TEST SET EVALUATION (Using Optimal Threshold = {best_val_threshold:.2f})...")
    checkpoint = torch.load(model_save_p, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_acc, test_prec, test_rec, test_f1, test_auroc, _ = evaluate(
        model, test_loader, criterion, device, decision_threshold=best_val_threshold
    )
    print("=" * len(header))
    print(
        f"TEST METRICS (Thresh={best_val_threshold:.2f}) -> Loss: {test_loss:.4f} | Acc: {test_acc:.4f} | "
        f"Precision: {test_prec:.4f} | Recall: {test_rec:.4f} | F1: {test_f1:.4f} | AUROC: {test_auroc:.4f}"
    )
    print("=" * len(header))

    history["summary"] = {
        "best_epoch": checkpoint["epoch"],
        "pos_weight_mode": pos_weight_mode,
        "best_threshold": round(best_val_threshold, 4),
        "best_val_loss": round(checkpoint["val_loss"], 4),
        "best_val_acc": round(checkpoint["val_acc"], 4),
        "best_val_precision": round(checkpoint["val_precision"], 4),
        "best_val_recall": round(checkpoint["val_recall"], 4),
        "best_val_f1": round(checkpoint["val_f1"], 4),
        "best_val_auroc": round(checkpoint["val_auroc"], 4),
        "test_loss": round(test_loss, 4),
        "test_acc": round(test_acc, 4),
        "test_precision": round(test_prec, 4),
        "test_recall": round(test_rec, 4),
        "test_f1": round(test_f1, 4),
        "test_auroc": round(test_auroc, 4),
        "test_threshold": round(best_val_threshold, 4),
        "model_save_path": str(model_save_p.resolve()),
    }

    hist_save_p = Path(history_save_path)
    hist_save_p.parent.mkdir(parents=True, exist_ok=True)
    with open(hist_save_p, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)
    print(f"Training history saved to: {hist_save_p.resolve()}")

    return history


if __name__ == "__main__":
    print("Executing high-speed XVitalGNN training pipeline on complete dataset...")
    train_pipeline(
        epochs=50,
        batch_size=64,
        max_patients=None,
        max_graphs=None,
        pos_weight_mode="sqrt",
        patience=5,
    )
