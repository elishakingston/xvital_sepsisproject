"""Hybrid RGCN + GBDT (XGBoost / LightGBM) classifier using strictly leak-free features."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import joblib
import numpy as np
import torch
from torch_geometric.loader import DataLoader

from .tabular_baselines import StandaloneLightGBMBaseline, StandaloneXGBoostBaseline


@torch.no_grad()
def extract_rgcn_embeddings(
    model: torch.nn.Module,
    graphs: Sequence[Any],
    device: torch.device | str = "cpu",
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract fixed 128-d graph embeddings [N, 128] and labels [N] from a trained RGCN."""
    if not graphs:
        raise ValueError("Cannot extract embeddings from empty graph list")
    dev = torch.device(device)
    model.eval()
    loader = DataLoader(list(graphs), batch_size=batch_size, shuffle=False)
    embs = []
    ys = []
    for batch in loader:
        batch = batch.to(dev)
        _, g_emb = model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
        embs.append(g_emb.cpu().numpy())
        ys.append(batch.y.cpu().numpy())
    return np.vstack(embs).astype(np.float32), np.concatenate(ys).astype(int)


class HybridRGCNGBDT:
    """Combines 128-d frozen RGCN embeddings with leak-free clinical & summary features."""

    def __init__(
        self,
        gbdt_type: str = "xgboost",
        random_state: int = 42,
        gbdt_params: Optional[Dict[str, Any]] = None,
    ):
        self.gbdt_type = gbdt_type.lower()
        self.random_state = random_state
        params = dict(gbdt_params or {})
        params["random_state"] = random_state
        if self.gbdt_type == "xgboost":
            self.clf: Any = StandaloneXGBoostBaseline(**params)
        elif self.gbdt_type == "lightgbm":
            self.clf = StandaloneLightGBMBaseline(**params)
        else:
            raise ValueError(f"Unsupported gbdt_type={gbdt_type}; expected 'xgboost' or 'lightgbm'")
        self.feature_names: list[str] = []

    def fit(
        self,
        emb_train: np.ndarray,
        clin_train: Optional[np.ndarray],
        y_train: np.ndarray,
        emb_val: Optional[np.ndarray] = None,
        clin_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        clin_feature_names: Optional[Sequence[str]] = None,
    ) -> "HybridRGCNGBDT":
        X_train = np.hstack([emb_train, clin_train]) if clin_train is not None else emb_train
        emb_names = [f"rgcn_emb_{i}" for i in range(emb_train.shape[1])]
        c_names = list(clin_feature_names) if clin_feature_names else (
            [f"clin_{i}" for i in range(clin_train.shape[1])] if clin_train is not None else []
        )
        self.feature_names = emb_names + c_names

        X_val = None
        if emb_val is not None and y_val is not None:
            X_val = np.hstack([emb_val, clin_val]) if clin_val is not None else emb_val

        self.clf.fit(X_train, y_train, X_val=X_val, y_val=y_val, feature_names=self.feature_names)
        return self

    def predict_proba(self, emb: np.ndarray, clin: Optional[np.ndarray] = None) -> np.ndarray:
        X = np.hstack([emb, clin]) if clin is not None else emb
        return self.clf.predict_proba(X)

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, p)
        return p

    @classmethod
    def load(cls, path: Path | str) -> "HybridRGCNGBDT":
        return joblib.load(path)
