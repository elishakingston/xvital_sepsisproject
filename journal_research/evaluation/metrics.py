"""Comprehensive discrimination, calibration, clinical operational, and PhysioNet utility metrics."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
    regime: str = "risk_set_matched",
) -> Dict[str, Any]:
    """Compute Brier score and Expected Calibration Error (ECE).

    Explicitly warns when `regime` uses artificial case-control matching prevalence
    (e.g., 10:1), as probabilities trained/calibrated on matched prevalence must NOT
    be interpreted as unadjusted real-world ICU incidence probabilities.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)

    brier = float(brier_score_loss(y, p)) if len(y) > 0 else float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for b_idx in range(n_bins):
        lo, hi = bins[b_idx], bins[b_idx + 1]
        if b_idx == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(p[mask].mean())
            avg_acc = float(y[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)

    is_matched = "matched" in regime.lower()
    note = (
        "Prevalence is artificially matched (K:1); do NOT interpret calibrated probabilities as real-world ICU incidence."
        if is_matched
        else "Evaluated under longitudinal/rolling cohort prevalence."
    )
    return {
        "brier_score": round(brier, 6),
        "ece": round(float(ece), 6),
        "ece_bins": n_bins,
        "regime": regime,
        "prevalence": round(float(y.mean()), 6) if len(y) > 0 else 0.0,
        "calibration_interpretation_warning": is_matched,
        "calibration_note": note,
    }


def select_optimal_threshold_on_val(
    y_val: np.ndarray,
    p_val: np.ndarray,
    metric: str = "f1",
    min_sensitivity: float = 0.70,
) -> float:
    """Select decision threshold strictly on validation set probabilities."""
    y = np.asarray(y_val, dtype=int)
    p = np.asarray(p_val, dtype=float)
    candidates = np.linspace(0.05, 0.95, 91)

    best_t = 0.50
    best_score = -1.0
    for t in candidates:
        preds = (p >= t).astype(int)
        if metric == "f1":
            score = float(f1_score(y, preds, zero_division=0))
        elif metric == "balanced_accuracy":
            score = float(balanced_accuracy_score(y, preds))
        elif metric == "youden":
            cm = confusion_matrix(y, preds, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            sens = tp / max(1, tp + fn)
            spec = tn / max(1, tn + fp)
            score = sens + spec - 1.0
        elif metric == "high_sensitivity":
            cm = confusion_matrix(y, preds, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            sens = tp / max(1, tp + fn)
            spec = tn / max(1, tn + fp)
            score = spec if sens >= min_sensitivity else (sens - 1.0)
        else:
            raise ValueError(f"Unsupported threshold metric: {metric}")

        if score > best_score:
            best_score = score
            best_t = float(t)
    return round(best_t, 4)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    regime: str = "risk_set_matched",
    ece_bins: int = 10,
) -> Dict[str, Any]:
    """Compute window-level discrimination, classification, and calibration metrics."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=np.float64)
    preds = (p >= threshold).astype(int)

    cm = confusion_matrix(y, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    has_both = len(np.unique(y)) == 2
    auroc = float(roc_auc_score(y, p)) if has_both else float("nan")
    auprc = float(average_precision_score(y, p)) if has_both else float("nan")

    acc = float(accuracy_score(y, preds))
    bal_acc = float(balanced_accuracy_score(y, preds)) if has_both else acc
    prec = float(precision_score(y, preds, zero_division=0))
    sens = float(recall_score(y, preds, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = float(f1_score(y, preds, zero_division=0))

    cal = compute_calibration_metrics(y, p, n_bins=ece_bins, regime=regime)
    return {
        "regime": regime,
        "n_samples": int(len(y)),
        "n_positive": int(y.sum()),
        "n_negative": int((y == 0).sum()),
        "threshold": float(threshold),
        "auroc": round(auroc, 6) if not np.isnan(auroc) else None,
        "auprc": round(auprc, 6) if not np.isnan(auprc) else None,
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "precision": round(prec, 6),
        "sensitivity": round(sens, 6),
        "specificity": round(spec, 6),
        "f1_score": round(f1, 6),
        "brier_score": cal["brier_score"],
        "ece": cal["ece"],
        "calibration_interpretation_warning": cal["calibration_interpretation_warning"],
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _single_step_physionet_utility(
    dt: float,
    pred: int,
    dt_early: float = -12.0,
    dt_optimal: float = -6.0,
    dt_late: float = 3.0,
    max_u_tp: float = 1.0,
    min_u_fn: float = -2.0,
    u_fp: float = -0.05,
    u_tn: float = 0.0,
) -> float:
    """Official PhysioNet 2019 per-hour utility U(t) where dt = t - t_sepsis."""
    if np.isnan(dt):  # Non-septic patient
        return float(u_fp if pred == 1 else u_tn)

    # Septic patient
    if pred == 1:
        if dt < dt_early:
            return float(u_fp)
        if dt <= dt_optimal:
            # Linear ramp from u_fp at dt_early to max_u_tp at dt_optimal
            slope = (max_u_tp - u_fp) / (dt_optimal - dt_early)
            return float(u_fp + slope * (dt - dt_early))
        if dt <= dt_late:
            # Linear decay from max_u_tp at dt_optimal to 0.0 at dt_late
            slope = (0.0 - max_u_tp) / (dt_late - dt_optimal)
            return float(max_u_tp + slope * (dt - dt_optimal))
        return 0.0
    else:
        if dt < dt_optimal:
            return 0.0
        if dt <= dt_late:
            # Linear penalty growth from 0.0 at dt_optimal to min_u_fn at dt_late
            slope = min_u_fn / (dt_late - dt_optimal)
            return float(slope * (dt - dt_optimal))
        return float(min_u_fn)


def compute_physionet_utility_score(
    patient_ids: Sequence[int],
    pred_indices: Sequence[int],
    y_prob: Sequence[float],
    first_pos_idx_by_patient: Dict[int, Optional[int]],
    threshold: float = 0.50,
    dt_early: float = -12.0,
    dt_optimal: float = -6.0,
    dt_late: float = 3.0,
    max_u_tp: float = 1.0,
    min_u_fn: float = -2.0,
    u_fp: float = -0.05,
    u_tn: float = 0.0,
) -> Optional[float]:
    """Compute PhysioNet / CinC Challenge 2019 normalized clinical utility score.

    Per official PhysioNet convention, because `first_pos_idx` marks `(t_sepsis - 6h)`,
    we define clinical sepsis onset as `t_sepsis = first_pos_idx + 6.0` (so `dt = t - t_sepsis`
    equals `-6.0` at `first_pos_idx`). Normalized against all-zero baseline and oracle optimal policy.
    """
    pids = np.asarray(patient_ids, dtype=int)
    ts = np.asarray(pred_indices, dtype=float)
    preds = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    if len(pids) == 0:
        return None

    observed_u = 0.0
    inaction_u = 0.0
    optimal_u = 0.0

    for pid, t, p in zip(pids, ts, preds):
        fpos = first_pos_idx_by_patient.get(int(pid), None)
        dt = (t - (float(fpos) + 6.0)) if fpos is not None else float("nan")

        observed_u += _single_step_physionet_utility(
            dt, int(p), dt_early, dt_optimal, dt_late, max_u_tp, min_u_fn, u_fp, u_tn
        )
        inaction_u += _single_step_physionet_utility(
            dt, 0, dt_early, dt_optimal, dt_late, max_u_tp, min_u_fn, u_fp, u_tn
        )
        u_best_0 = _single_step_physionet_utility(
            dt, 0, dt_early, dt_optimal, dt_late, max_u_tp, min_u_fn, u_fp, u_tn
        )
        u_best_1 = _single_step_physionet_utility(
            dt, 1, dt_early, dt_optimal, dt_late, max_u_tp, min_u_fn, u_fp, u_tn
        )
        optimal_u += max(u_best_0, u_best_1)

    denom = optimal_u - inaction_u
    if abs(denom) < 1e-12:
        return None
    return round(float((observed_u - inaction_u) / denom), 6)


def compute_patient_level_operational_metrics(
    patient_ids: Sequence[int],
    pred_indices: Sequence[int],
    y_true: Sequence[int],
    y_prob: Sequence[float],
    first_pos_idx_by_patient: Dict[int, Optional[int]],
    threshold: float = 0.50,
    regime: str = "causal_rolling",
) -> Dict[str, Any]:
    """Compute patient-level clinical deployment metrics:
    - Patient-level detection sensitivity (septic patients alerted at least once in [fpos-12, fpos])
    - False alarms per patient-day (across non-septic patient-hours, scaled by 24h)
    - Median & mean advance warning time before clinical onset t_sepsis (= first_pos_idx + 6h)
      and before first_pos_idx
    - Official PhysioNet normalized utility score
    """
    pids = np.asarray(patient_ids, dtype=int)
    ts = np.asarray(pred_indices, dtype=int)
    probs = np.asarray(y_prob, dtype=float)
    preds = (probs >= threshold).astype(int)

    by_pt: Dict[int, list] = {}
    for pid, t, pr in zip(pids, ts, preds):
        by_pt.setdefault(int(pid), []).append((int(t), int(pr)))

    septic_detected = 0
    septic_total = 0
    warning_before_t_sepsis = []
    warning_before_first_pos = []

    fp_hours = 0
    non_septic_hours = 0

    for pid, seq in by_pt.items():
        seq.sort(key=lambda x: x[0])
        fpos = first_pos_idx_by_patient.get(pid, None)
        if fpos is not None:
            septic_total += 1
            # Earliest alarm inside clinical prediction window <= fpos (and >= fpos - 12 if causal rolling)
            alarms = [t for t, pr in seq if pr == 1 and t <= fpos and t >= fpos - 12]
            if alarms:
                septic_detected += 1
                earliest = min(alarms)
                warning_before_first_pos.append(float(fpos - earliest))
                warning_before_t_sepsis.append(float((fpos + 6) - earliest))
        else:
            for _, pr in seq:
                non_septic_hours += 1
                if pr == 1:
                    fp_hours += 1

    pt_sens = (septic_detected / septic_total) if septic_total > 0 else None
    fa_per_patient_day = (fp_hours / non_septic_hours * 24.0) if non_septic_hours > 0 else None
    physionet_util = compute_physionet_utility_score(
        pids, ts, probs, first_pos_idx_by_patient, threshold=threshold
    )

    return {
        "regime": regime,
        "threshold": float(threshold),
        "septic_patients_evaluated": septic_total,
        "septic_patients_detected": septic_detected,
        "patient_level_sensitivity": round(pt_sens, 6) if pt_sens is not None else None,
        "non_septic_hours_evaluated": non_septic_hours,
        "false_positive_hours": fp_hours,
        "false_alarms_per_patient_day": round(fa_per_patient_day, 6) if fa_per_patient_day is not None else None,
        "mean_warning_hours_before_t_sepsis": (
            round(float(np.mean(warning_before_t_sepsis)), 4) if warning_before_t_sepsis else None
        ),
        "median_warning_hours_before_t_sepsis": (
            round(float(np.median(warning_before_t_sepsis)), 4) if warning_before_t_sepsis else None
        ),
        "mean_warning_hours_before_first_pos": (
            round(float(np.mean(warning_before_first_pos)), 4) if warning_before_first_pos else None
        ),
        "physionet_normalized_utility": physionet_util,
    }
