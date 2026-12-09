"""Dataset schema validation and PhysioNet 2019 label semantics verification."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from .config import (
    COMMON_SUPPORT_RANGE,
    CORE_LAB_COLS,
    DEFAULT_DATASET_PATH,
    DEMOGRAPHIC_COLS,
    VITAL_SIGNS,
)

EXPECTED_COLUMNS = [
    "Unnamed: 0", "Hour", "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp",
    "EtCO2", "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST",
    "BUN", "Alkalinephos", "Calcium", "Chloride", "Creatinine",
    "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate",
    "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets", "Age", "Gender", "Unit1", "Unit2",
    "HospAdmTime", "ICULOS", "SepsisLabel", "Patient_ID",
]


def load_and_validate_dataset(
    csv_path: Path | str = DEFAULT_DATASET_PATH,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load Dataset.csv, strip exact trailing all-NaN artifact if present, and audit properties.

    Returns the validated DataFrame sorted by (Patient_ID, Hour) alongside aggregate
    audit statistics (never returning patient-level IDs or clinical row payloads).
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    raw_df = pd.read_csv(path)
    raw_shape = list(raw_df.shape)
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in raw_df.columns]
    extra_cols = [c for c in raw_df.columns if c not in EXPECTED_COLUMNS]

    missing_key_mask = raw_df[["Patient_ID", "Hour", "SepsisLabel"]].isna().any(axis=1)
    truncated_rows = int(missing_key_mask.sum())
    df = raw_df.loc[~missing_key_mask].copy()

    # Enforce deterministic integer keys and contiguous within-patient order
    df["Patient_ID"] = df["Patient_ID"].astype(int)
    df["Hour"] = df["Hour"].astype(int)
    df["SepsisLabel"] = df["SepsisLabel"].astype(int)
    df = df.sort_values(["Patient_ID", "Hour"], kind="mergesort").reset_index(drop=True)

    # Structural integrity checks
    dup_hour = int(df.duplicated(subset=["Patient_ID", "Hour"]).sum())
    dup_iculos = int(df.duplicated(subset=["Patient_ID", "ICULOS"]).sum())
    unnamed_eq_hour = bool((df["Unnamed: 0"].astype(int) == df["Hour"]).all())
    first_hours = df.groupby("Patient_ID", sort=False)["Hour"].first()
    first_hour_gt0 = int((first_hours > 0).sum())
    first_iculos = df.groupby("Patient_ID", sort=False)["ICULOS"].first()
    first_iculos_gt1 = int((first_iculos > 1).sum())

    # Hour step contiguity within stays
    hour_diffs = df.groupby("Patient_ID", sort=False)["Hour"].diff().dropna()
    non_unit_hour_jumps = int((hour_diffs != 1).sum())
    iculos_diffs = df.groupby("Patient_ID", sort=False)["ICULOS"].diff().dropna()
    non_unit_iculos_jumps = int((iculos_diffs != 1).sum())

    # Patient-level counts, unit distribution, stay lengths, and PhysioNet label patterns
    grp = df.groupby("Patient_ID", sort=False)
    stay_lens = grp.size()
    pt_sepsis = grp["SepsisLabel"].max()
    septic_pids = pt_sepsis[pt_sepsis == 1].index
    ctrl_pids = pt_sepsis[pt_sepsis == 0].index

    # Verify SepsisLabel contiguity to stay end & exact run lengths
    pos_runs: Dict[int, int] = {}
    first_pos_indices = []
    non_contiguous_count = 0
    for pid in septic_pids:
        labels = grp.get_group(pid)["SepsisLabel"].to_numpy()
        pos_idx = np.flatnonzero(labels == 1)
        f_idx = int(pos_idx[0])
        first_pos_indices.append(f_idx)
        expected_tail = np.ones(len(labels) - f_idx, dtype=int)
        if not np.array_equal(labels[f_idx:], expected_tail):
            non_contiguous_count += 1
        rlen = int(len(labels) - f_idx)
        pos_runs[rlen] = pos_runs.get(rlen, 0) + 1

    fpos_arr = np.asarray(first_pos_indices, dtype=int)
    min_cs, max_cs = COMMON_SUPPORT_RANGE
    ctrl_lens = stay_lens.loc[ctrl_pids]

    # ICU unit breakdown
    unit1 = grp["Unit1"].first()
    unit2 = grp["Unit2"].first()
    is_micu = unit1 == 1
    is_sicu = unit2 == 1
    is_hosp_b = unit1.isna() & unit2.isna()

    unit_breakdown = {
        "MICU": {
            "patients": int(is_micu.sum()),
            "septic": int((is_micu & (pt_sepsis == 1)).sum()),
        },
        "SICU": {
            "patients": int(is_sicu.sum()),
            "septic": int((is_sicu & (pt_sepsis == 1)).sum()),
        },
        "Both": {
            "patients": int((is_micu & is_sicu).sum()),
            "septic": int((is_micu & is_sicu & (pt_sepsis == 1)).sum()),
        },
        "HospitalB_Unattributed": {
            "patients": int(is_hosp_b.sum()),
            "septic": int((is_hosp_b & (pt_sepsis == 1)).sum()),
        },
    }

    # Missingness rates across vitals, core labs, demographics
    vital_missing = {c: round(float(df[c].isna().mean()), 6) for c in VITAL_SIGNS}
    lab_missing = {c: round(float(df[c].isna().mean()), 6) for c in CORE_LAB_COLS if c in df.columns}
    demo_missing = {c: round(float(df[c].isna().mean()), 6) for c in DEMOGRAPHIC_COLS if c in df.columns}

    audit: Dict[str, Any] = {
        "raw_shape": raw_shape,
        "clean_shape": list(df.shape),
        "trailing_all_nan_rows_removed": truncated_rows,
        "truncated_missing_key_rows_removed": truncated_rows,
        "missing_expected_columns": missing_cols,
        "extra_columns": extra_cols,
        "duplicate_patient_hour_rows": dup_hour,
        "duplicate_patient_iculos_rows": dup_iculos,
        "unnamed0_equals_hour_all_rows": unnamed_eq_hour,
        "first_hour_gt_0_patients": first_hour_gt0,
        "first_iculos_gt_1_patients": first_iculos_gt1,
        "non_unit_hour_jumps": non_unit_hour_jumps,
        "non_unit_iculos_jumps": non_unit_iculos_jumps,
        "total_patients": int(stay_lens.shape[0]),
        "septic_patients": int(len(septic_pids)),
        "non_septic_patients": int(len(ctrl_pids)),
        "patient_sepsis_prevalence": round(float(len(septic_pids) / stay_lens.shape[0]), 6),
        "positive_rows": int((df["SepsisLabel"] == 1).sum()),
        "row_sepsis_prevalence": round(float((df["SepsisLabel"] == 1).mean()), 6),
        "sepsis_label_non_contiguous_stays": non_contiguous_count,
        "sepsis_positive_run_length_histogram": dict(sorted(pos_runs.items())),
        "septic_first_pos_idx_eq_0": int((fpos_arr == 0).sum()),
        "septic_first_pos_idx_lt_6": int((fpos_arr < 6).sum()),
        "septic_first_pos_idx_lt_11": int((fpos_arr < min_cs).sum()),
        "septic_first_pos_idx_lt_12": int((fpos_arr < 12).sum()),
        "septic_first_pos_idx_lt_17": int((fpos_arr < 17).sum()),
        "septic_first_pos_idx_in_common_support": int(((fpos_arr >= min_cs) & (fpos_arr <= max_cs)).sum()),
        "septic_first_pos_idx_gt_common_support": int((fpos_arr > max_cs).sum()),
        "non_septic_len_lt_12": int((ctrl_lens < 12).sum()),
        "non_septic_len_in_12_59": int(((ctrl_lens >= 12) & (ctrl_lens <= 59)).sum()),
        "non_septic_len_gt_58": int((ctrl_lens > 58).sum()),
        "non_septic_len_gt_59": int((ctrl_lens > 59).sum()),
        "stay_length_summary": {
            "all_min": int(stay_lens.min()),
            "all_median": float(stay_lens.median()),
            "all_max": int(stay_lens.max()),
            "septic_median": float(stay_lens.loc[septic_pids].median()),
            "septic_mean": round(float(stay_lens.loc[septic_pids].mean()), 4),
            "non_septic_median": float(ctrl_lens.median()),
            "non_septic_mean": round(float(ctrl_lens.mean()), 4),
        },
        "unit_breakdown": unit_breakdown,
        "missingness_rates": {
            "vitals": vital_missing,
            "core_labs": lab_missing,
            "demographics": demo_missing,
        },
    }

    return df, audit
