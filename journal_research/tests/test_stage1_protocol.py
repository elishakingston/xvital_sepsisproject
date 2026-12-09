"""Lightweight automated validation tests for Stage 1 X-VitalGNN journal protocol.

Tests verify:
1. Zero patient overlap across Train / Val / Test splits and split determinism.
2. Strict temporal causality (forward-fill only; truncated prefix invariance holds
   whereas backward-fill would violate causality).
3. Training-only normalization & imputation isolation (Val/Test perturbations cannot
   change Train statistics).
4. PhysioNet SepsisLabel target alignment (first_pos_idx == t_sepsis - 6h; zero double-shifting).
5. Comparable 6h (42 nodes, 322 directed edges) and 12h (84 nodes, 658 directed edges)
   graph dimensions and 11-d node feature construction.
6. Forbidden-column guards (Patient_ID, SepsisLabel, ICULOS, Hour, HospAdmTime blocked).
7. Exact-hour risk-set control matching eliminating the ICULOS / timestamp leak (AUROC_t == 0.50).
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from journal_research.config import (
    COMMON_SUPPORT_RANGE,
    DEFAULT_DATASET_PATH,
    FORBIDDEN_FEATURE_COLS,
    LOOKBACK_OPTIONS,
    PHYSIONET_SHIFT_HOURS,
    RANDOM_SEED,
    TARGET_ADDITIONAL_SHIFT,
    VITAL_SIGNS,
)
from journal_research.data_validation import load_and_validate_dataset
from journal_research.graph_builder import (
    NODE_FEATURE_DIM,
    build_comparable_graph,
    build_spatiotemporal_topology,
    expected_edge_counts,
)
from journal_research.preprocessing import (
    extract_causal_clinical_snapshot,
    fit_causal_training_stats,
    preprocess_window_causal,
    verify_causal_prefix_invariance,
)
from journal_research.sampling import (
    compute_prediction_targets,
    extract_comparable_raw_windows,
    sample_causal_rolling_coordinates,
    sample_risk_set_matched_coordinates,
)
from journal_research.splitting import create_unified_patient_splits


def _make_synthetic_cohort(n_septic: int = 8, n_ctrl: int = 40, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    pid_counter = 1000

    for idx in range(n_septic + n_ctrl):
        pid_counter += 1
        is_septic = idx < n_septic
        stay_len = 50 if not is_septic else 45
        fpos = 30 if is_septic else None
        unit1 = 1.0 if idx % 2 == 0 else np.nan
        unit2 = np.nan if idx % 2 == 0 else 1.0
        for h in range(stay_len):
            label = 1 if (fpos is not None and fpos <= h < fpos + 10) else 0
            hr = 80.0 + float(rng.normal(0, 5)) if h % 3 != 0 else np.nan
            o2 = 97.0 + float(rng.normal(0, 1)) if h >= 2 else np.nan  # leading NaNs at h=0,1
            rows.append({
                "Unnamed: 0": h,
                "Hour": h,
                "HR": hr,
                "O2Sat": o2,
                "Temp": 36.8,
                "SBP": 120.0,
                "MAP": 85.0,
                "DBP": 70.0,
                "Resp": 18.0,
                "Lactate": 2.4 if h == 35 else 1.1 if h == 10 else np.nan,
                "Age": 62.0,
                "Gender": 1.0,
                "Unit1": unit1,
                "Unit2": unit2,
                "HospAdmTime": -5.0,
                "ICULOS": float(h + 1),
                "SepsisLabel": label,
                "Patient_ID": pid_counter,
            })
    return pd.DataFrame(rows)


class TestStage1SyntheticProtocol(unittest.TestCase):
    def setUp(self) -> None:
        self.df = _make_synthetic_cohort()
        self.splits = create_unified_patient_splits(self.df, seed=RANDOM_SEED)
        self.train_stats = fit_causal_training_stats(self.df, self.splits.train_pids, VITAL_SIGNS)

    def test_patient_isolation_and_determinism(self) -> None:
        checks = self.splits.verify_disjointness()
        self.assertTrue(checks["all_pairwise_disjoint"])
        total = len(self.splits.train_pids) + len(self.splits.val_pids) + len(self.splits.test_pids)
        self.assertEqual(total, self.df["Patient_ID"].nunique())

        splits_repeat = create_unified_patient_splits(self.df, seed=RANDOM_SEED)
        self.assertEqual(self.splits.split_hashes, splits_repeat.split_hashes)

    def test_causal_prefix_invariance_no_bfill(self) -> None:
        # Leading NaNs followed by a sudden measurement at t=4: under causal ffill(),
        # hours 0..3 depend only on train medians, NOT on what gets measured at t=4.
        raw = np.full((12, len(VITAL_SIGNS)), np.nan, dtype=np.float32)
        raw[0, 0] = 92.0  # only HR measured at t=0
        raw[4, 1] = 88.0  # future drop in O2Sat at t=4
        raw[5, :] = 100.0

        inv = verify_causal_prefix_invariance(raw, self.train_stats, prefix_len=4)
        self.assertTrue(inv["strictly_causal"])
        self.assertEqual(inv["max_imputed_diff"], 0.0)
        self.assertEqual(inv["max_normalized_diff"], 0.0)
        self.assertEqual(inv["max_delta_diff"], 0.0)

        # Explicitly verify future lab value at h=35 never leaks into clinical snapshot at h=20
        septic_pid = sorted(self.splits.train_pids)[0]
        p_df = self.df[self.df["Patient_ID"] == septic_pid].reset_index(drop=True)
        snap_20 = extract_causal_clinical_snapshot(p_df, pred_idx=20, clinical_cols=["Lactate"])
        self.assertAlmostEqual(snap_20["Lactate"], 1.1, places=5)
        snap_36 = extract_causal_clinical_snapshot(p_df, pred_idx=36, clinical_cols=["Lactate"])
        self.assertAlmostEqual(snap_36["Lactate"], 2.4, places=5)

    def test_training_stats_isolation_from_val_test(self) -> None:
        df_corrupt = self.df.copy()
        non_train = ~df_corrupt["Patient_ID"].isin(self.splits.train_pids)
        df_corrupt.loc[non_train, VITAL_SIGNS] = 99999.0
        stats_corrupt = fit_causal_training_stats(df_corrupt, self.splits.train_pids, VITAL_SIGNS)
        self.assertEqual(self.train_stats["stats_sha256"], stats_corrupt["stats_sha256"])

    def test_label_target_no_double_shifting(self) -> None:
        self.assertEqual(PHYSIONET_SHIFT_HOURS, 6)
        self.assertEqual(TARGET_ADDITIONAL_SHIFT, 0)
        targets = compute_prediction_targets(self.df)
        septic_targets = {pid: t for pid, t in targets.items() if t is not None}
        self.assertGreater(len(septic_targets), 0)
        for pid, fpos in septic_targets.items():
            # Synthetic onset was placed at hour 30; target must equal 30, not 24 (double-shifted)
            self.assertEqual(fpos, 30)

        # Comparable 6h & 12h windows end at identical T_pred and exclude rows > T_pred
        sample_pid = next(iter(septic_targets))
        p_df = self.df[self.df["Patient_ID"] == sample_pid].reset_index(drop=True)
        windows = extract_comparable_raw_windows(p_df, pred_idx=30, lookbacks=LOOKBACK_OPTIONS)
        self.assertEqual(windows[6]["end_idx"], 30)
        self.assertEqual(windows[12]["end_idx"], 30)
        self.assertEqual(windows[6]["start_idx"], 25)
        self.assertEqual(windows[12]["start_idx"], 19)

    def test_graph_dimensions_6h_and_12h(self) -> None:
        c6 = expected_edge_counts(6)
        self.assertEqual(c6["num_nodes"], 42)
        self.assertEqual(c6["total_undirected"], 161)
        self.assertEqual(c6["total_directed"], 322)

        c12 = expected_edge_counts(12)
        self.assertEqual(c12["num_nodes"], 84)
        self.assertEqual(c12["total_undirected"], 329)
        self.assertEqual(c12["total_directed"], 658)

        ei6, et6 = build_spatiotemporal_topology(6)
        ei12, et12 = build_spatiotemporal_topology(12)
        self.assertEqual(tuple(ei6.shape), (2, 322))
        self.assertEqual(int((et6 == 0).sum().item()), 70)
        self.assertEqual(int((et6 == 1).sum().item()), 252)
        self.assertEqual(tuple(ei12.shape), (2, 658))
        self.assertEqual(int((et12 == 0).sum().item()), 154)
        self.assertEqual(int((et12 == 1).sum().item()), 504)

        sample_pid = sorted(self.splits.test_pids)[0]
        p_df = self.df[self.df["Patient_ID"] == sample_pid].reset_index(drop=True)
        pair = extract_comparable_raw_windows(p_df, pred_idx=25, lookbacks=(6, 12))
        for w, expected_nodes, expected_edges in [(6, 42, 322), (12, 84, 658)]:
            prep = preprocess_window_causal(pair[w]["raw"], self.train_stats, lookback_hours=w)
            g = build_comparable_graph(prep, lookback_hours=w, label=0)
            self.assertEqual(tuple(g.x.shape), (expected_nodes, NODE_FEATURE_DIM))
            self.assertEqual(tuple(g.edge_index.shape), (2, expected_edges))
            self.assertFalse(bool(np.isnan(g.x.numpy()).any()))

    def test_forbidden_columns_blocked(self) -> None:
        for col in FORBIDDEN_FEATURE_COLS:
            with self.assertRaises(ValueError):
                fit_causal_training_stats(self.df, self.splits.train_pids, vital_cols=[col])
            p_df = self.df[self.df["Patient_ID"] == sorted(self.splits.train_pids)[0]]
            with self.assertRaises(ValueError):
                extract_causal_clinical_snapshot(p_df, pred_idx=15, clinical_cols=[col])
            with self.assertRaises(ValueError):
                extract_comparable_raw_windows(p_df, pred_idx=15, vital_cols=[col])

    def test_risk_set_matched_iculos_balance(self) -> None:
        all_pids = set(int(p) for p in self.df["Patient_ID"].unique())
        coords, diag = sample_risk_set_matched_coordinates(
            self.df,
            all_pids,
            k_controls=4,
            min_pred_idx=COMMON_SUPPORT_RANGE[0],
            max_pred_idx=COMMON_SUPPORT_RANGE[1],
            seed=RANDOM_SEED,
        )
        self.assertEqual(diag["auroc_pred_idx"], 0.5)
        self.assertEqual(diag["auroc_iculos"], 0.5)
        self.assertGreater(len(coords), 0)

        # Rolling evaluation includes pre-onset negatives and target hour, never post-onset hours
        roll_coords, _ = sample_causal_rolling_coordinates(
            self.df,
            all_pids,
            min_pred_idx=COMMON_SUPPORT_RANGE[0],
            max_pred_idx=COMMON_SUPPORT_RANGE[1],
        )
        septic_pids = {c.patient_id for c in coords if c.label == 1}
        for c in roll_coords:
            if c.patient_id in septic_pids:
                self.assertLessEqual(c.pred_idx, 30)


@unittest.skipUnless(DEFAULT_DATASET_PATH.exists(), "Dataset.csv not present in workspace")
class TestStage1RealDatasetIntegration(unittest.TestCase):
    """Lightweight verification against Dataset.csv (~2-4 seconds)."""

    def test_real_dataset_validation_and_leakage_guards(self) -> None:
        df, audit = load_and_validate_dataset(DEFAULT_DATASET_PATH)
        self.assertEqual(audit["total_patients"], 14057)
        self.assertEqual(audit["septic_patients"], 1239)
        self.assertEqual(audit["non_septic_patients"], 12818)
        self.assertEqual(audit["sepsis_label_non_contiguous_stays"], 0)
        self.assertEqual(audit["duplicate_patient_hour_rows"], 0)

        splits = create_unified_patient_splits(df, seed=RANDOM_SEED)
        self.assertTrue(splits.verify_disjointness()["all_pairwise_disjoint"])
        self.assertEqual(len(splits.train_pids), 9839)
        self.assertEqual(len(splits.val_pids), 2109)
        self.assertEqual(len(splits.test_pids), 2109)

        _, test_diag = sample_risk_set_matched_coordinates(df, splits.test_pids)
        self.assertEqual(test_diag["shortfalls"], 0)
        self.assertEqual(test_diag["auroc_pred_idx"], 0.5)
        self.assertAlmostEqual(test_diag["auroc_iculos"], 0.5, delta=0.05)


if __name__ == "__main__":
    unittest.main()
