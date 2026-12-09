"""Strictly causal preprocessing fitted exclusively on training data.

Fixes the backward-fill (.bfill()) temporal leakage present in src/temporal_features.py:
- Forward-fill ONLY within each historical window (.ffill()).
- Remaining leading unmeasured hours fall back to training-split medians.
- Z-score normalization uses training-split means and standard deviations computed
  from Train observations only (never Val or Test rows).
- Missingness-aware velocity deltas use consecutive observed measurements (t-1 -> t)
  so future observations never influence earlier timesteps.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Iterable, Sequence

import numpy as np
import pandas as pd

from .config import FORBIDDEN_FEATURE_COLS, NUM_VITALS, VITAL_SIGNS


def fit_causal_training_stats(
    train_df: pd.DataFrame,
    train_pids: Sequence[int] | Iterable[int],
    vital_cols: Sequence[str] = VITAL_SIGNS,
) -> Dict[str, Any]:
    """Compute vital-sign imputation medians and Z-score statistics on Train patients only.

    Accepts the full DataFrame and explicitly filters to `train_pids` before computing
    medians, means, and stds. Raises ValueError if any forbidden column is requested.
    """
    for forbidden in FORBIDDEN_FEATURE_COLS:
        if forbidden in vital_cols:
            raise ValueError(f"Forbidden column cannot be included in stats: {forbidden}")

    train_pid_set = set(int(p) for p in train_pids)
    sub = train_df[train_df["Patient_ID"].isin(train_pid_set)]
    if sub.empty:
        raise ValueError("Training subset is empty; cannot fit normalization statistics")

    # Verify zero contamination from outside train_pid_set
    observed_pids = set(sub["Patient_ID"].astype(int).unique())
    if not observed_pids.issubset(train_pid_set):
        raise RuntimeError("Non-training patient detected inside fit_causal_training_stats")

    medians = []
    means = []
    stds = []
    observed_counts = []

    for col in vital_cols:
        vals = sub[col].to_numpy(dtype=np.float64)
        valid = vals[~np.isnan(vals)]
        if len(valid) == 0:
            raise ValueError(f"Column {col} has zero observed values in training split")
        med = float(np.median(valid))
        mean = float(np.mean(valid))
        std = float(np.std(valid))
        if std < 1e-6:
            std = 1.0
        medians.append(med)
        means.append(mean)
        stds.append(std)
        observed_counts.append(int(len(valid)))

    stats = {
        "vital_cols": list(vital_cols),
        "n_train_patients": len(observed_pids),
        "n_train_rows": int(len(sub)),
        "medians": np.asarray(medians, dtype=np.float32),
        "means": np.asarray(means, dtype=np.float32),
        "stds": np.asarray(stds, dtype=np.float32),
        "observed_counts": observed_counts,
    }
    stats["stats_sha256"] = _hash_stats(stats)
    return stats


def _hash_stats(stats: Dict[str, Any]) -> str:
    serial = {
        "vital_cols": stats["vital_cols"],
        "n_train_patients": stats["n_train_patients"],
        "n_train_rows": stats["n_train_rows"],
        "medians": [round(float(x), 8) for x in stats["medians"]],
        "means": [round(float(x), 8) for x in stats["means"]],
        "stds": [round(float(x), 8) for x in stats["stds"]],
    }
    return hashlib.sha256(json.dumps(serial, sort_keys=True).encode("utf-8")).hexdigest()


def compute_missingness_aware_deltas(
    normalized_matrix: np.ndarray,
    mask_matrix: np.ndarray,
) -> np.ndarray:
    """Compute causal hour-to-hour velocity deltas normalized[t, v] - normalized[t-1, v].

    Strictly backward-looking: delta[t, v] depends only on (t-1, t).
    """
    lookback_hours, n_vitals = normalized_matrix.shape
    deltas = np.zeros_like(normalized_matrix, dtype=np.float32)
    for t in range(1, lookback_hours):
        both_obs = (mask_matrix[t] == 1.0) & (mask_matrix[t - 1] == 1.0)
        deltas[t, both_obs] = normalized_matrix[t, both_obs] - normalized_matrix[t - 1, both_obs]
    return deltas


def preprocess_window_causal(
    raw_matrix: np.ndarray,
    train_stats: Dict[str, Any],
    lookback_hours: int,
) -> Dict[str, np.ndarray]:
    """Preprocess a (W, V) vital-sign matrix with strictly causal forward imputation.

    1. Observation mask recorded prior to imputation (`1.0` observed, `0.0` missing).
    2. Forward-fill ONLY (`.ffill()`, NO `.bfill()`).
    3. Leading NaNs before a vital's first measurement in the window are filled with
       `train_stats['medians']` computed exclusively from the training partition.
    4. Z-score normalize using training means & stds, then compute causal velocity deltas.
    """
    raw = np.asarray(raw_matrix, dtype=np.float32)
    n_vitals = len(train_stats["vital_cols"])
    if raw.shape != (lookback_hours, n_vitals):
        raise ValueError(f"Expected raw_matrix shape {(lookback_hours, n_vitals)}, got {raw.shape}")

    mask_matrix = (~np.isnan(raw)).astype(np.float32)

    df_w = pd.DataFrame(raw, columns=train_stats["vital_cols"]).ffill()
    for v_idx, v_name in enumerate(train_stats["vital_cols"]):
        df_w[v_name] = df_w[v_name].fillna(float(train_stats["medians"][v_idx]))

    imputed = df_w.to_numpy(dtype=np.float32)
    if np.isnan(imputed).any() or np.isinf(imputed).any():
        raise ValueError("Imputed matrix contains NaN or Inf")

    normalized = ((imputed - train_stats["means"]) / train_stats["stds"]).astype(np.float32)
    deltas = compute_missingness_aware_deltas(normalized, mask_matrix)

    return {
        "mask": mask_matrix,
        "imputed": imputed,
        "normalized": normalized,
        "delta": deltas,
    }


def verify_causal_prefix_invariance(
    raw_window: np.ndarray,
    train_stats: Dict[str, Any],
    prefix_len: int,
) -> Dict[str, Any]:
    """Verify that preprocessing a truncated prefix [0..prefix_len-1] matches the first
    `prefix_len` rows of preprocessing the full window [0..W-1] identically.
    Under `.bfill()`, future observations alter earlier leading NaNs and break invariance.
    """
    full_w = raw_window.shape[0]
    if not (1 <= prefix_len <= full_w):
        raise ValueError(f"prefix_len must be in [1, {full_w}], got {prefix_len}")

    out_full = preprocess_window_causal(raw_window, train_stats, lookback_hours=full_w)
    out_pref = preprocess_window_causal(raw_window[:prefix_len], train_stats, lookback_hours=prefix_len)

    max_norm_diff = float(np.max(np.abs(out_full["normalized"][:prefix_len] - out_pref["normalized"])))
    max_delta_diff = float(np.max(np.abs(out_full["delta"][:prefix_len] - out_pref["delta"])))
    max_imp_diff = float(np.max(np.abs(out_full["imputed"][:prefix_len] - out_pref["imputed"])))

    return {
        "prefix_len": prefix_len,
        "full_len": full_w,
        "max_imputed_diff": max_imp_diff,
        "max_normalized_diff": max_norm_diff,
        "max_delta_diff": max_delta_diff,
        "strictly_causal": bool(max_imp_diff == 0.0 and max_norm_diff == 0.0 and max_delta_diff == 0.0),
    }


def extract_causal_clinical_snapshot(
    patient_df: pd.DataFrame,
    pred_idx: int,
    clinical_cols: Sequence[str],
    train_medians: Dict[str, float] | None = None,
) -> Dict[str, float]:
    """Extract non-temporal clinical/lab/demographic features strictly up to pred_idx.

    Never reads rows > pred_idx and forbids leakage columns (ICULOS, Hour, SepsisLabel, etc.).
    Uses causal forward-fill over df.iloc[: pred_idx + 1] with training median fallback.
    """
    for col in clinical_cols:
        if col in FORBIDDEN_FEATURE_COLS:
            raise ValueError(f"Forbidden column requested in clinical snapshot: {col}")

    prefix_df = patient_df.iloc[: pred_idx + 1]
    snapshot: Dict[str, float] = {}
    for col in clinical_cols:
        series = prefix_df[col].dropna()
        if not series.empty:
            snapshot[col] = float(series.iloc[-1])
        elif train_medians is not None and col in train_medians:
            snapshot[col] = float(train_medians[col])
        else:
            snapshot[col] = float("nan")
    return snapshot
