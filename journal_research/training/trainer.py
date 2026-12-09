"""PyTorch training loop with early stopping on val_auprc, checkpoint resume, and validation tuning."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader as TorchDataLoader
from torch.utils.data import TensorDataset
from torch_geometric.loader import DataLoader as PyGDataLoader


def set_reproducible_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(device_pref: str = "auto") -> torch.device:
    pref = device_pref.lower()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if pref == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(pref)


class PyTorchTrainer:
    """Unified trainer for Graph (RGCN) and Sequence (GRU/LSTM) models."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        is_graph_model: bool = True,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        grad_clip_norm: float = 2.0,
        early_stopping_patience: int = 10,
        device: torch.device | str = "auto",
        checkpoint_dir: Optional[Path | str] = None,
        run_name: str = "model",
    ):
        self.device = resolve_device(str(device)) if not isinstance(device, torch.device) else device
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)
        self.is_graph_model = is_graph_model
        self.grad_clip_norm = float(grad_clip_norm)
        self.patience = int(early_stopping_patience)
        self.run_name = run_name

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="max", factor=0.5, patience=max(2, self.patience // 3)
        )

        self.ckpt_dir = Path(checkpoint_dir) if checkpoint_dir else None
        if self.ckpt_dir:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.best_val_auprc = -1.0
        self.best_epoch = 0
        self.start_epoch = 1
        self.history: List[Dict[str, Any]] = []

    def make_loaders(
        self,
        train_x: Any,
        train_y: Optional[np.ndarray],
        val_x: Any,
        val_y: Optional[np.ndarray],
        batch_size: int = 256,
        eval_batch_size: int = 512,
        seed: int = 42,
    ) -> Tuple[Any, Any]:
        pin = self.device.type == "cuda"
        gen = torch.Generator().manual_seed(seed)
        if self.is_graph_model:
            train_loader = PyGDataLoader(list(train_x), batch_size=batch_size, shuffle=True, pin_memory=pin)
            val_loader = PyGDataLoader(list(val_x), batch_size=eval_batch_size, shuffle=False, pin_memory=pin)
        else:
            tx = torch.tensor(train_x, dtype=torch.float32)
            ty = torch.tensor(train_y, dtype=torch.float32)
            vx = torch.tensor(val_x, dtype=torch.float32)
            vy = torch.tensor(val_y, dtype=torch.float32)
            train_loader = TorchDataLoader(
                TensorDataset(tx, ty), batch_size=batch_size, shuffle=True, generator=gen, pin_memory=pin
            )
            val_loader = TorchDataLoader(
                TensorDataset(vx, vy), batch_size=eval_batch_size, shuffle=False, pin_memory=pin
            )
        return train_loader, val_loader

    def _step_batch(self, batch: Any, train_mode: bool) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
        if self.is_graph_model:
            batch = batch.to(self.device)
            logits, _ = self.model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
            targets = batch.y.float()
        else:
            bx, by = batch
            bx = bx.to(self.device)
            targets = by.to(self.device).float()
            logits, _ = self.model(bx)
        loss = self.criterion(logits, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training/val loss detected: {loss.item()}")
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        ys = targets.detach().cpu().numpy().astype(int)
        return loss, probs, ys

    @torch.no_grad()
    def predict_loader(self, loader: Any) -> Tuple[float, np.ndarray, np.ndarray]:
        self.model.eval()
        total_loss = 0.0
        n_total = 0
        all_probs = []
        all_ys = []
        for batch in loader:
            loss, probs, ys = self._step_batch(batch, train_mode=False)
            n = len(ys)
            total_loss += float(loss.item()) * n
            n_total += n
            all_probs.append(probs)
            all_ys.append(ys)
        avg_loss = total_loss / max(1, n_total)
        return avg_loss, np.concatenate(all_probs), np.concatenate(all_ys)

    @torch.no_grad()
    def predict_inputs(self, inputs: Any, labels: Optional[np.ndarray] = None, batch_size: int = 512) -> np.ndarray:
        self.model.eval()
        if self.is_graph_model:
            loader = PyGDataLoader(list(inputs), batch_size=batch_size, shuffle=False)
        else:
            tx = torch.tensor(inputs, dtype=torch.float32)
            ty = torch.zeros(len(tx), dtype=torch.float32) if labels is None else torch.tensor(labels, dtype=torch.float32)
            loader = TorchDataLoader(TensorDataset(tx, ty), batch_size=batch_size, shuffle=False)
        _, probs, _ = self.predict_loader(loader)
        return probs

    def save_checkpoint(self, path: Path | str, epoch: int, config: Optional[Dict[str, Any]] = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "run_name": self.run_name,
                "epoch": epoch,
                "best_epoch": self.best_epoch,
                "best_val_auprc": self.best_val_auprc,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "history": self.history,
                "config": config or {},
            },
            p,
        )
        return p

    def resume_from_checkpoint(self, path: Path | str) -> Dict[str, Any]:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.best_val_auprc = float(ckpt.get("best_val_auprc", -1.0))
        self.best_epoch = int(ckpt.get("best_epoch", 0))
        self.start_epoch = int(ckpt.get("epoch", 0)) + 1
        self.history = list(ckpt.get("history", []))
        return ckpt

    def fit(
        self,
        train_loader: Any,
        val_loader: Any,
        epochs: int = 40,
        config: Optional[Dict[str, Any]] = None,
        log_path: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        no_improve = 0
        best_path = (self.ckpt_dir / f"{self.run_name}_best.pt") if self.ckpt_dir else None
        latest_path = (self.ckpt_dir / f"{self.run_name}_latest.pt") if self.ckpt_dir else None
        best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

        for epoch in range(self.start_epoch, epochs + 1):
            t0 = time.perf_counter()
            self.model.train()
            train_loss_sum = 0.0
            train_n = 0

            for batch in train_loader:
                self.optimizer.zero_grad()
                loss, _, ys = self._step_batch(batch, train_mode=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                self.optimizer.step()
                n = len(ys)
                train_loss_sum += float(loss.item()) * n
                train_n += n

            train_loss = train_loss_sum / max(1, train_n)
            val_loss, val_probs, val_ys = self.predict_loader(val_loader)
            has_both = len(np.unique(val_ys)) == 2
            val_auroc = float(roc_auc_score(val_ys, val_probs)) if has_both else 0.5
            val_auprc = float(average_precision_score(val_ys, val_probs)) if has_both else 0.0

            self.scheduler.step(val_auprc)
            current_lr = float(self.optimizer.param_groups[0]["lr"])
            elapsed = time.perf_counter() - t0

            row = {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_auroc": round(val_auroc, 6),
                "val_auprc": round(val_auprc, 6),
                "lr": current_lr,
                "elapsed_s": round(elapsed, 3),
            }
            self.history.append(row)

            if val_auprc > self.best_val_auprc:
                self.best_val_auprc = val_auprc
                self.best_epoch = epoch
                no_improve = 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                if best_path is not None:
                    self.save_checkpoint(best_path, epoch=epoch, config=config)
            else:
                no_improve += 1

            if latest_path is not None:
                self.save_checkpoint(latest_path, epoch=epoch, config=config)

            if no_improve >= self.patience:
                break

        # Restore best validation weights
        self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})

        if log_path is not None:
            lp = Path(log_path)
            lp.parent.mkdir(parents=True, exist_ok=True)
            with lp.open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "run_name": self.run_name,
                        "best_epoch": self.best_epoch,
                        "best_val_auprc": round(self.best_val_auprc, 6),
                        "history": self.history,
                    },
                    f,
                    indent=2,
                )

        return {
            "best_epoch": self.best_epoch,
            "best_val_auprc": round(self.best_val_auprc, 6),
            "epochs_ran": len(self.history),
            "best_checkpoint": str(best_path) if best_path else None,
            "latest_checkpoint": str(latest_path) if latest_path else None,
            "history": self.history,
        }


def select_best_by_val_auprc(
    candidates: Sequence[Dict[str, Any]],
    eval_fn: Callable[[Dict[str, Any]], Tuple[float, Any]],
) -> Tuple[Dict[str, Any], float, Any]:
    """Validation-only hyperparameter selection maximizing val_auprc."""
    best_cfg: Optional[Dict[str, Any]] = None
    best_score = -1.0
    best_artifact: Any = None
    for cfg in candidates:
        score, artifact = eval_fn(cfg)
        if score > best_score:
            best_score = score
            best_cfg = cfg
            best_artifact = artifact
    if best_cfg is None:
        raise ValueError("Candidate list is empty")
    return best_cfg, best_score, best_artifact
