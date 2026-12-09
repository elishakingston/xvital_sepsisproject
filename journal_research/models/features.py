"""Causal, leak-free tabular & sequence feature extractors + shortcut control modes.

Supports all required leakage and shortcut controls:
- `missingness_only`: Vital observation rates only (detects measurement frequency shortcuts).
- `time_only`: Explicit negative-control detector using pred_idx & ICULOS ONLY.
- `vital_values_only`: Normalized vital summary statistics + causal deltas (no masks, no demographics).
- `clinical_summary_only`: Causal demographics + 5 vital summaries (no ICULOS) + causal labs.
- `tabular_all`: Full leak-free tabular vector (vitals + masks + causal clinical summary).
- `hybrid_clinical_9d`: 9-d leak-free clinical vector matching conference hybrid minus demo_iculos_norm.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from ..config import CORE_LAB_COLS, DEMOGRAPHIC_COLS, VITAL_SIGNS
from ..preprocessing import extract_causal_clinical_snapshot, preprocess_window_causal
from ..sampling import SampleCoordinate, extract_comparable_raw_windows

SHORTCUT_LABS = CORE_LAB_COLS[:7]  # Lactate, WBC, Creatinine, Platelets, Bilirubin_total, BUN, Glucose

ALL_FEATURE_MODES = (
    "tabular_all",
    "missingness_only",
    "time_only",
    "vital_values_only",
    "clinical_summary_only",
    "hybrid_clinical_9d",
)


def fit_clinical_summary_stats(
    df: pd.DataFrame,
    train_pids: Sequence[int] | set[int],
) -> Dict[str, Any]:
    """Compute Train-only medians for demographics and tracked lab columns."""
    pid_set = set(int(p) for p in train_pids)
    sub = df[df["Patient_ID"].isin(pid_set)]
    if sub.empty:
        raise ValueError("Training subset empty in fit_clinical_summary_stats")

    lab_medians: Dict[str, float] = {}
    for col in SHORTCUT_LABS:
        vals = sub[col].dropna() if col in sub.columns else pd.Series(dtype=float)
        lab_medians[col] = float(vals.median()) if len(vals) > 0 else 0.0

    age_vals = sub["Age"].dropna() if "Age" in sub.columns else pd.Series(dtype=float)
    gender_vals = sub["Gender"].dropna() if "Gender" in sub.columns else pd.Series(dtype=float)

    return {
        "age_median": float(age_vals.median()) if len(age_vals) > 0 else 60.0,
        "gender_mode": float(gender_vals.mode().iloc[0]) if len(gender_vals) > 0 else 0.0,
        "lab_medians": lab_medians,
    }


def _extract_9d_hybrid_clinical(
    p_df: pd.DataFrame,
    pred_idx: int,
    raw_window: np.ndarray,
    vital_train_stats: Dict[str, Any],
    clin_stats: Dict[str, Any],
) -> Tuple[List[float], List[str]]:
    """9-d leak-free clinical & summary vector (excludes ICULOS completely)."""
    snap = extract_causal_clinical_snapshot(
        p_df,
        pred_idx,
        DEMOGRAPHIC_COLS,
        train_medians={
            "Age": clin_stats["age_median"],
            "Gender": clin_stats["gender_mode"],
            "Unit1": 0.0,
            "Unit2": 0.0,
        },
    )
    meds = vital_train_stats["medians"]
    # VITAL_SIGNS index order: HR=0, O2Sat=1, Temp=2, SBP=3, MAP=4, DBP=5, Resp=6
    hr_col = raw_window[:, 0]
    o2_col = raw_window[:, 1]
    temp_col = raw_window[:, 2]
    map_col = raw_window[:, 4]
    resp_col = raw_window[:, 6]

    hr_max = float(np.nanmax(hr_col)) if not np.all(np.isnan(hr_col)) else float(meds[0])
    o2_min = float(np.nanmin(o2_col)) if not np.all(np.isnan(o2_col)) else float(meds[1])
    temp_max = float(np.nanmax(temp_col)) if not np.all(np.isnan(temp_col)) else float(meds[2])
    map_min = float(np.nanmin(map_col)) if not np.all(np.isnan(map_col)) else float(meds[4])
    resp_max = float(np.nanmax(resp_col)) if not np.all(np.isnan(resp_col)) else float(meds[6])

    vec = [
        snap["Age"] / 100.0,
        snap["Gender"],
        snap["Unit1"],
        snap["Unit2"],
        hr_max / 150.0,
        map_min / 120.0,
        (temp_max - 35.0) / 5.0,
        resp_max / 40.0,
        o2_min / 100.0,
    ]
    names = [
        "demo_age_norm",
        "demo_gender",
        "demo_unit1_micu",
        "demo_unit2_sicu",
        "stat_hr_max",
        "stat_map_min",
        "stat_temp_max",
        "stat_resp_max",
        "stat_o2_min",
    ]
    return vec, names


def build_feature_matrix_and_names(
    grp_by_pid: Dict[int, pd.DataFrame],
    coords: Sequence[SampleCoordinate],
    vital_train_stats: Dict[str, Any],
    clin_stats: Dict[str, Any],
    lookback_hours: int,
    feature_mode: str = "tabular_all",
) -> Tuple[np.ndarray, List[str]]:
    """Build deterministic causal tabular features for a coordinate list."""
    if feature_mode not in ALL_FEATURE_MODES:
        raise ValueError(f"Unsupported feature_mode={feature_mode}. Choose from {ALL_FEATURE_MODES}")

    rows: List[List[float]] = []
    feature_names: List[str] = []

    for coord in coords:
        p_df = grp_by_pid[coord.patient_id]
        if feature_mode == "time_only":
            # Explicit negative-control shortcut detector (NEVER used in genuine predictive models)
            rows.append([float(coord.pred_idx), float(coord.iculos)])
            if not feature_names:
                feature_names = ["shortcut_pred_idx", "shortcut_iculos"]
            continue

        raw_w = extract_comparable_raw_windows(p_df, coord.pred_idx, (lookback_hours,), VITAL_SIGNS)[lookback_hours]["raw"]
        prep = preprocess_window_causal(raw_w, vital_train_stats, lookback_hours=lookback_hours)
        norm_m = prep["normalized"]  # (W, 7)
        mask_m = prep["mask"]        # (W, 7)
        delta_m = prep["delta"]      # (W, 7)

        feat_vec: List[float] = []
        names: List[str] = []

        if feature_mode in ("vital_values_only", "tabular_all"):
            for v_idx, v_name in enumerate(VITAL_SIGNS):
                col = norm_m[:, v_idx]
                dcol = delta_m[:, v_idx]
                feat_vec.extend([
                    float(col[-1]),
                    float(np.mean(col)),
                    float(np.std(col)),
                    float(np.min(col)),
                    float(np.max(col)),
                    float(np.mean(np.abs(dcol))),
                ])
                if not feature_names:
                    names.extend([
                        f"{v_name}_norm_last",
                        f"{v_name}_norm_mean",
                        f"{v_name}_norm_std",
                        f"{v_name}_norm_min",
                        f"{v_name}_norm_max",
                        f"{v_name}_abs_delta_mean",
                    ])

        if feature_mode in ("missingness_only", "tabular_all"):
            obs_rates = mask_m.mean(axis=0)
            for v_idx, v_name in enumerate(VITAL_SIGNS):
                feat_vec.append(float(obs_rates[v_idx]))
                if not feature_names:
                    names.append(f"{v_name}_obs_rate")
            feat_vec.append(float(mask_m.mean()))
            if not feature_names:
                names.append("vitals_overall_obs_rate")

        if feature_mode == "hybrid_clinical_9d":
            c9, c9_names = _extract_9d_hybrid_clinical(p_df, coord.pred_idx, raw_w, vital_train_stats, clin_stats)
            feat_vec.extend(c9)
            if not feature_names:
                names.extend(c9_names)

        if feature_mode in ("clinical_summary_only", "tabular_all"):
            c9, c9_names = _extract_9d_hybrid_clinical(p_df, coord.pred_idx, raw_w, vital_train_stats, clin_stats)
            feat_vec.extend(c9)
            if not feature_names:
                names.extend(c9_names)

            lab_raw = extract_causal_clinical_snapshot(
                p_df, coord.pred_idx, SHORTCUT_LABS, train_medians=None
            )
            for lab_name in SHORTCUT_LABS:
                val = lab_raw[lab_name]
                is_obs = 0.0 if np.isnan(val) else 1.0
                filled = clin_stats["lab_medians"][lab_name] if np.isnan(val) else float(val)
                feat_vec.extend([filled, is_obs])
                if not feature_names:
                    names.extend([f"lab_{lab_name}", f"lab_{lab_name}_measured"])

        if not feature_names:
            feature_names = names
        rows.append(feat_vec)

    arr = np.asarray(rows, dtype=np.float32)
    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValueError(f"Non-finite values generated in feature_mode={feature_mode}")
    return arr, feature_names


def build_rnn_sequence_tensor(
    grp_by_pid: Dict[int, pd.DataFrame],
    coords: Sequence[SampleCoordinate],
    vital_train_stats: Dict[str, Any],
    lookback_hours: int,
) -> np.ndarray:
    """Build [N, W, 21] causal vital sequence tensors: [norm(7), mask(7), delta(7)]."""
    seqs = np.zeros((len(coords), lookback_hours, len(VITAL_SIGNS) * 3), dtype=np.float32)
    for i, coord in enumerate(coords):
        p_df = grp_by_pid[coord.patient_id]
        raw_w = extract_comparable_raw_windows(p_df, coord.pred_idx, (lookback_hours,), VITAL_SIGNS)[lookback_hours]["raw"]
        prep = preprocess_window_causal(raw_w, vital_train_stats, lookback_hours=lookback_hours)
        seqs[i] = np.concatenate([prep["normalized"], prep["mask"], prep["delta"]], axis=1)
    if np.isnan(seqs).any() or np.isinf(seqs).any():
        raise ValueError("RNN sequence tensor contains NaN or Inf")
    return seqs
