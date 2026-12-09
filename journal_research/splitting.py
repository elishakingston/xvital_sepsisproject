"""Unified patient-level stratified Train/Val/Test partitioning with zero overlap."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import COMMON_SUPPORT_RANGE, RANDOM_SEED, SPLIT_RATIOS


@dataclass(frozen=True)
class PatientSplits:
    """In-memory patient ID partitions with SHA-256 verification digests.

    Note: Patient IDs remain strictly in-memory during pipeline execution and are
    never serialized to Git-tracked artifacts; only aggregate sizes and digests are exported.
    """

    train_pids: Set[int]
    val_pids: Set[int]
    test_pids: Set[int]
    strat_counts: Dict[str, int]
    split_hashes: Dict[str, str]

    def verify_disjointness(self) -> Dict[str, bool]:
        tv = len(self.train_pids & self.val_pids) == 0
        tt = len(self.train_pids & self.test_pids) == 0
        vt = len(self.val_pids & self.test_pids) == 0
        return {
            "train_val_disjoint": tv,
            "train_test_disjoint": tt,
            "val_test_disjoint": vt,
            "all_pairwise_disjoint": tv and tt and vt,
        }


def _digest_pids(pids: Set[int]) -> str:
    payload = ",".join(str(p) for p in sorted(pids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def create_unified_patient_splits(
    df: pd.DataFrame,
    seed: int = RANDOM_SEED,
    ratios: Tuple[float, float, float] = SPLIT_RATIOS,
) -> PatientSplits:
    """Create a deterministic 70/15/15 patient-level partition stratified by
    (septic status, ICU unit, and control tail > common_support_max).
    """
    train_r, val_r, test_r = ratios
    if not np.isclose(train_r + val_r + test_r, 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    grp = df.groupby("Patient_ID", sort=True)
    pids = np.array(list(grp.groups.keys()), dtype=int)
    sepsis = grp["SepsisLabel"].max().reindex(pids).to_numpy(dtype=int)
    stay_len = grp.size().reindex(pids).to_numpy(dtype=int)
    u1 = grp["Unit1"].first().reindex(pids).fillna(0).to_numpy(dtype=int)
    u2 = grp["Unit2"].first().reindex(pids).fillna(0).to_numpy(dtype=int)

    _, max_cs = COMMON_SUPPORT_RANGE
    strata = []
    for s, length, a1, a2 in zip(sepsis, stay_len, u1, u2):
        if a1 == 1 and a2 == 0:
            unit = "MICU"
        elif a2 == 1 and a1 == 0:
            unit = "SICU"
        else:
            unit = "HospB"
        long_ctrl = int(s == 0 and length > max_cs)
        strata.append(f"{s}_{unit}_{long_ctrl}")

    strata_arr = np.array(strata, dtype=object)
    unique_strata, counts = np.unique(strata_arr, return_counts=True)
    strat_counts = {str(k): int(v) for k, v in zip(unique_strata, counts)}

    # Fall back gracefully on tiny synthetic unit-test cohorts where a bucket has < 8 patients
    # (ensuring both train and residual val+test splits preserve >= 2 samples per stratum)
    can_stratify = bool(np.all(counts >= 8))
    strat_param = strata_arr if can_stratify else (sepsis if np.all(np.bincount(sepsis) >= 8) else None)

    train_pids_arr, temp_pids_arr, _, temp_strat = train_test_split(
        pids,
        strat_param if strat_param is not None else sepsis,
        test_size=(val_r + test_r),
        stratify=strat_param,
        random_state=seed,
    )

    rel_test = test_r / (val_r + test_r)
    _, temp_counts = np.unique(temp_strat, return_counts=True)
    val_strat_param = temp_strat if np.all(temp_counts >= 2) else None
    val_pids_arr, test_pids_arr = train_test_split(
        temp_pids_arr,
        test_size=rel_test,
        stratify=val_strat_param,
        random_state=seed,
    )

    train_set = set(int(x) for x in train_pids_arr)
    val_set = set(int(x) for x in val_pids_arr)
    test_set = set(int(x) for x in test_pids_arr)

    splits = PatientSplits(
        train_pids=train_set,
        val_pids=val_set,
        test_pids=test_set,
        strat_counts=strat_counts,
        split_hashes={
            "train": _digest_pids(train_set),
            "val": _digest_pids(val_set),
            "test": _digest_pids(test_set),
        },
    )

    checks = splits.verify_disjointness()
    if not checks["all_pairwise_disjoint"]:
        raise RuntimeError(f"Patient overlap detected across splits: {checks}")
    if len(train_set) + len(val_set) + len(test_set) != len(pids):
        raise RuntimeError("Split union does not equal total patient count")

    return splits
