"""Patient-level stratified cluster bootstrap for confidence intervals."""

from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)


def patient_bootstrap_ci(
    patient_ids: Sequence[int],
    y_true: Sequence[int],
    y_prob: Sequence[float],
    threshold: float = 0.50,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Compute stratified patient-level cluster bootstrap confidence intervals.

    Resamples septic and non-septic patient clusters separately with replacement so
    correlation within patient trajectories is respected and every replicate contains
    both classes (assuming >= 1 septic and >= 1 non-septic patient in input).
    """
    pids = np.asarray(patient_ids, dtype=int)
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=np.float64)

    # Group window indices by patient
    pt_indices: Dict[int, np.ndarray] = {}
    pt_is_pos: Dict[int, int] = {}
    unique_pids = np.unique(pids)
    for pid in unique_pids:
        idx = np.flatnonzero(pids == pid)
        pt_indices[int(pid)] = idx
        pt_is_pos[int(pid)] = int(y[idx].max() > 0)

    pos_pids = np.array([pid for pid in unique_pids if pt_is_pos[int(pid)] == 1], dtype=int)
    neg_pids = np.array([pid for pid in unique_pids if pt_is_pos[int(pid)] == 0], dtype=int)

    if len(pos_pids) == 0 or len(neg_pids) == 0:
        raise ValueError("Bootstrap requires both positive and negative patients")

    rng = np.random.default_rng(seed)
    metrics_buf: Dict[str, list] = {
        "auroc": [],
        "auprc": [],
        "f1_score": [],
        "accuracy": [],
        "brier_score": [],
    }

    for _ in range(n_boot):
        s_pos = rng.choice(pos_pids, size=len(pos_pids), replace=True)
        s_neg = rng.choice(neg_pids, size=len(neg_pids), replace=True)
        boot_idx = np.concatenate([pt_indices[int(pid)] for pid in np.concatenate([s_pos, s_neg])])
        yb = y[boot_idx]
        pb = p[boot_idx]
        if len(np.unique(yb)) < 2:
            continue
        preds = (pb >= threshold).astype(int)
        metrics_buf["auroc"].append(float(roc_auc_score(yb, pb)))
        metrics_buf["auprc"].append(float(average_precision_score(yb, pb)))
        metrics_buf["f1_score"].append(float(f1_score(yb, preds, zero_division=0)))
        metrics_buf["accuracy"].append(float(accuracy_score(yb, preds)))
        metrics_buf["brier_score"].append(float(brier_score_loss(yb, np.clip(pb, 1e-7, 1.0 - 1e-7))))

    preds_all = (p >= threshold).astype(int)
    point = {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "f1_score": float(f1_score(y, preds_all, zero_division=0)),
        "accuracy": float(accuracy_score(y, preds_all)),
        "brier_score": float(brier_score_loss(y, np.clip(p, 1e-7, 1.0 - 1e-7))),
    }

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    out: Dict[str, Dict[str, Any]] = {}
    for name, vals in metrics_buf.items():
        if vals:
            arr = np.asarray(vals, dtype=float)
            out[name] = {
                "point": round(point[name], 6),
                "ci_low": round(float(np.percentile(arr, lo_q)), 6),
                "ci_high": round(float(np.percentile(arr, hi_q)), 6),
                "n_valid_boot": len(vals),
            }
        else:
            out[name] = {"point": round(point[name], 6), "ci_low": None, "ci_high": None, "n_valid_boot": 0}
    return out
