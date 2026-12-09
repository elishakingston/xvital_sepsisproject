"""Control-window sampling and comparable 6h/12h historical window extraction.

Addresses two flaws in the original conference sampling protocol:
1. Double-shifting: In PhysioNet 2019, SepsisLabel == 1 begins at (t_sepsis - 6h).
   Anchoring positive cases at T_pred == first_pos_idx targets (t_sepsis - 6h) cleanly
   without subtracting an extra 6 hours.
2. ICULOS length/grid artifact: Stride-W sampling from Hour=0 over all rows coupled
   with 99.96% control truncation at len <= 59 allowed ICULOS alone to yield AUROC 0.9433.
   Exact-hour risk-set matching within common support t in [11..58] yields AUROC(t)=0.50
   and paired, identical-(Patient_ID, T_pred) evaluation across 6h and 12h lookbacks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import (
    COMMON_SUPPORT_RANGE,
    FORBIDDEN_FEATURE_COLS,
    LOOKBACK_OPTIONS,
    MAX_LOOKBACK_HOURS,
    RANDOM_SEED,
    RISK_SET_RATIO,
    VITAL_SIGNS,
)


@dataclass(frozen=True)
class SampleCoordinate:
    """Identifies a prediction timestamp within a patient stay."""

    patient_id: int
    pred_idx: int
    label: int
    iculos: float
    cohort_regime: str  # "risk_set_matched" or "causal_rolling"


def compute_prediction_targets(
    df: pd.DataFrame,
    pids: Optional[Set[int]] = None,
) -> Dict[int, Optional[int]]:
    """Return mapping patient_id -> first SepsisLabel==1 0-based index (None for controls).

    Because PhysioNet SepsisLabel already incorporates the 6-hour early warning shift,
    first_pos_idx corresponds directly to (t_sepsis - 6 hours).
    """
    sub = df if pids is None else df[df["Patient_ID"].isin(pids)]
    targets: Dict[int, Optional[int]] = {}
    for pid, grp in sub.groupby("Patient_ID", sort=True):
        labels = grp["SepsisLabel"].to_numpy()
        pos = np.flatnonzero(labels == 1)
        targets[int(pid)] = int(pos[0]) if len(pos) > 0 else None
    return targets


def _prepare_patient_index(
    df: pd.DataFrame,
    pids: Set[int],
) -> Tuple[Dict[int, int], Dict[int, Optional[int]], Dict[int, np.ndarray], Dict[int, List[int]]]:
    sub = df[df["Patient_ID"].isin(pids)].copy()
    stay_len: Dict[int, int] = {}
    first_pos: Dict[int, Optional[int]] = {}
    iculos_by_pt: Dict[int, np.ndarray] = {}
    ctrls_by_hour: Dict[int, List[int]] = {}

    for pid, grp in sub.groupby("Patient_ID", sort=True):
        pid_int = int(pid)
        labels = grp["SepsisLabel"].to_numpy()
        n = int(len(labels))
        stay_len[pid_int] = n
        pos = np.flatnonzero(labels == 1)
        fpos = int(pos[0]) if len(pos) > 0 else None
        first_pos[pid_int] = fpos
        iculos_by_pt[pid_int] = grp["ICULOS"].to_numpy(dtype=float)

        if fpos is None:
            for t in range(n):
                ctrls_by_hour.setdefault(t, []).append(pid_int)

    return stay_len, first_pos, iculos_by_pt, ctrls_by_hour


def sample_risk_set_matched_coordinates(
    df: pd.DataFrame,
    pids: Set[int],
    k_controls: int = RISK_SET_RATIO,
    min_pred_idx: int = COMMON_SUPPORT_RANGE[0],
    max_pred_idx: int = COMMON_SUPPORT_RANGE[1],
    seed: int = RANDOM_SEED,
    allow_replacement_fallback: bool = True,
) -> Tuple[List[SampleCoordinate], Dict[str, Any]]:
    """Sample exact-hour risk-set matched coordinates within common support [11..58].

    For each septic patient whose PhysioNet onset index T_pred = first_pos_idx lies in
    [min_pred_idx, max_pred_idx] (guaranteeing unpadded 12h AND 6h lookbacks):
      - Add positive coordinate (pid, T_pred, y=1).
      - Sample K distinct non-septic patients from the risk set R(T_pred) of controls
        still observed at index T_pred (preferring unused control patients first so
        control-patient diversity stays high).
    """
    if min_pred_idx < MAX_LOOKBACK_HOURS - 1:
        raise ValueError(
            f"min_pred_idx={min_pred_idx} cannot support {MAX_LOOKBACK_HOURS}h unpadded lookback"
        )

    rng = np.random.default_rng(seed)
    stay_len, first_pos, iculos_by_pt, ctrls_by_hour = _prepare_patient_index(df, pids)

    septic_cases = sorted(
        (pid, fpos)
        for pid, fpos in first_pos.items()
        if fpos is not None and min_pred_idx <= fpos <= max_pred_idx
    )

    coords: List[SampleCoordinate] = []
    used_ctrl_global: Set[int] = set()
    shortfalls = 0

    for pid, t_pred in septic_cases:
        coords.append(
            SampleCoordinate(
                patient_id=pid,
                pred_idx=t_pred,
                label=1,
                iculos=float(iculos_by_pt[pid][t_pred]),
                cohort_regime="risk_set_matched",
            )
        )

        pool = [c for c in ctrls_by_hour.get(t_pred, []) if stay_len[c] > t_pred]
        fresh = [c for c in pool if c not in used_ctrl_global]
        if len(fresh) >= k_controls:
            chosen = rng.choice(fresh, size=k_controls, replace=False)
        elif len(pool) >= k_controls:
            shortfalls += 1
            chosen = rng.choice(pool, size=k_controls, replace=False)
        elif allow_replacement_fallback and len(pool) > 0:
            shortfalls += 1
            chosen = rng.choice(pool, size=k_controls, replace=True)
        else:
            shortfalls += 1
            chosen = np.array(pool, dtype=int)

        for cpid in chosen:
            cpid_int = int(cpid)
            used_ctrl_global.add(cpid_int)
            coords.append(
                SampleCoordinate(
                    patient_id=cpid_int,
                    pred_idx=t_pred,
                    label=0,
                    iculos=float(iculos_by_pt[cpid_int][t_pred]),
                    cohort_regime="risk_set_matched",
                )
            )

    diagnostics = _compute_sampling_diagnostics(coords, shortfalls=shortfalls, total_septic_in_split=sum(v is not None for v in first_pos.values()))
    return coords, diagnostics


def sample_causal_rolling_coordinates(
    df: pd.DataFrame,
    pids: Set[int],
    min_pred_idx: int = COMMON_SUPPORT_RANGE[0],
    max_pred_idx: Optional[int] = COMMON_SUPPORT_RANGE[1],
) -> Tuple[List[SampleCoordinate], Dict[str, Any]]:
    """Sample dense hourly causal rolling coordinates (stride = 1h).

    For each patient:
      - Septic stays contribute negative pre-onset windows for t in [min_pred_idx, min(first_pos_idx-1, max_pred_idx)]
        and positive target window at t == first_pos_idx (when inside [min_pred_idx, max_pred_idx]).
        Rows AFTER first_pos_idx are excluded so model predictions target onset rather than post-alert hours.
      - Non-septic stays contribute negative windows for t in [min_pred_idx, min(stay_len-1, max_pred_idx)].
    """
    if min_pred_idx < MAX_LOOKBACK_HOURS - 1:
        raise ValueError(
            f"min_pred_idx={min_pred_idx} cannot support {MAX_LOOKBACK_HOURS}h unpadded lookback"
        )

    stay_len, first_pos, iculos_by_pt, _ = _prepare_patient_index(df, pids)
    coords: List[SampleCoordinate] = []
    regime = "causal_rolling_cs" if max_pred_idx is not None else "causal_rolling_full"

    for pid in sorted(pids):
        if pid not in stay_len:
            continue
        n = stay_len[pid]
        fpos = first_pos[pid]
        iculos_arr = iculos_by_pt[pid]
        upper = (n - 1) if fpos is None else fpos
        if max_pred_idx is not None:
            upper = min(upper, max_pred_idx)
        for t in range(min_pred_idx, upper + 1):
            y = 1 if (fpos is not None and t == fpos) else 0
            coords.append(
                SampleCoordinate(
                    patient_id=pid,
                    pred_idx=t,
                    label=y,
                    iculos=float(iculos_arr[t]),
                    cohort_regime=regime,
                )
            )

    diagnostics = _compute_sampling_diagnostics(coords, shortfalls=0, total_septic_in_split=sum(v is not None for v in first_pos.values()))
    return coords, diagnostics


def _compute_sampling_diagnostics(
    coords: Sequence[SampleCoordinate],
    shortfalls: int,
    total_septic_in_split: int,
) -> Dict[str, Any]:
    if not coords:
        return {
            "total_windows": 0,
            "positive_windows": 0,
            "negative_windows": 0,
            "prevalence": 0.0,
            "unique_patients": 0,
            "unique_control_patients": 0,
            "shortfalls": shortfalls,
            "total_septic_in_split": total_septic_in_split,
            "auroc_pred_idx": None,
            "auroc_iculos": None,
            "auprc_iculos": None,
        }

    labels = np.array([c.label for c in coords], dtype=int)
    t_vals = np.array([c.pred_idx for c in coords], dtype=float)
    ic_vals = np.array([c.iculos for c in coords], dtype=float)
    pos_count = int(labels.sum())
    neg_count = int(len(labels) - pos_count)

    auroc_t = float(roc_auc_score(labels, t_vals)) if 0 < pos_count < len(labels) else None
    auroc_ic = float(roc_auc_score(labels, ic_vals)) if 0 < pos_count < len(labels) else None
    auprc_ic = float(average_precision_score(labels, ic_vals)) if 0 < pos_count < len(labels) else None

    return {
        "total_windows": int(len(coords)),
        "positive_windows": pos_count,
        "negative_windows": neg_count,
        "prevalence": round(float(pos_count / len(labels)), 6),
        "unique_patients": int(len({c.patient_id for c in coords})),
        "unique_control_patients": int(len({c.patient_id for c in coords if c.label == 0})),
        "shortfalls": int(shortfalls),
        "total_septic_in_split": int(total_septic_in_split),
        "auroc_pred_idx": round(auroc_t, 6) if auroc_t is not None else None,
        "auroc_iculos": round(auroc_ic, 6) if auroc_ic is not None else None,
        "auprc_iculos": round(auprc_ic, 6) if auprc_ic is not None else None,
    }


def extract_comparable_raw_windows(
    patient_df: pd.DataFrame,
    pred_idx: int,
    lookbacks: Tuple[int, ...] = LOOKBACK_OPTIONS,
    vital_cols: Sequence[str] = VITAL_SIGNS,
) -> Dict[int, Dict[str, Any]]:
    """Extract raw historical vital matrices strictly <= pred_idx for all lookback horizons.

    Because every horizon W ends at identical timestamp T_pred = pred_idx,
    slices cover [pred_idx - W + 1 .. pred_idx] inclusive (zero future rows).
    """
    for col in vital_cols:
        if col not in patient_df.columns:
            raise KeyError(f"Missing required vital column: {col}")
    for forbidden in FORBIDDEN_FEATURE_COLS:
        if forbidden in vital_cols:
            raise ValueError(f"Forbidden column leaked into vital_cols: {forbidden}")

    n_rows = len(patient_df)
    if pred_idx < 0 or pred_idx >= n_rows:
        raise IndexError(f"pred_idx={pred_idx} out of bounds for stay length {n_rows}")

    out: Dict[int, Dict[str, Any]] = {}
    vital_mat = patient_df[list(vital_cols)].to_numpy(dtype=np.float32)

    for w in lookbacks:
        start_idx = pred_idx - w + 1
        if start_idx < 0:
            raise ValueError(
                f"Lookback W={w} at pred_idx={pred_idx} requires start_idx >= 0 (got {start_idx})"
            )
        window_vals = vital_mat[start_idx : pred_idx + 1].copy()
        assert window_vals.shape == (w, len(vital_cols))
        out[w] = {
            "raw": window_vals,
            "start_idx": start_idx,
            "end_idx": pred_idx,
            "window_hours": w,
            "max_observed_hour": int(patient_df["Hour"].iloc[pred_idx]),
        }
    return out
