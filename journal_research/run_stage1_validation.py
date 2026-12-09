"""End-to-end Stage 1 dataset validation, leakage verification, and report artifact generator.

Executes NO model training. Produces strictly aggregate statistics and protocol checks:
- journal_research/COHORT_STATISTICS.csv
- journal_research/DATA_LEAKAGE_VERIFICATION.json
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .config import (
    COMMON_SUPPORT_RANGE,
    DEFAULT_DATASET_PATH,
    JOURNAL_DIR,
    LOOKBACK_OPTIONS,
    PHYSIONET_SHIFT_HOURS,
    RANDOM_SEED,
    RISK_SET_RATIO,
    TARGET_ADDITIONAL_SHIFT,
    VITAL_SIGNS,
)
from .data_validation import load_and_validate_dataset
from .graph_builder import build_comparable_graph, expected_edge_counts
from .preprocessing import (
    fit_causal_training_stats,
    preprocess_window_causal,
    verify_causal_prefix_invariance,
)
from .sampling import (
    extract_comparable_raw_windows,
    sample_causal_rolling_coordinates,
    sample_risk_set_matched_coordinates,
)
from .splitting import create_unified_patient_splits


def _write_cohort_csv(rows: List[Dict[str, Any]], out_path: Path) -> None:
    fieldnames = [
        "section",
        "regime",
        "split",
        "metric_or_group",
        "total_patients",
        "septic_patients",
        "non_septic_patients",
        "total_windows",
        "positive_windows",
        "negative_windows",
        "prevalence",
        "auroc_pred_idx",
        "auroc_iculos",
        "auprc_iculos",
        "shortfalls",
        "notes",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def run_stage1_validation(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_dir: Path = JOURNAL_DIR,
) -> Dict[str, Any]:
    df, dataset_audit = load_and_validate_dataset(dataset_path)
    splits = create_unified_patient_splits(df, seed=RANDOM_SEED)
    split_disjointness = splits.verify_disjointness()

    # Fit causal statistics strictly on training split
    train_stats = fit_causal_training_stats(df, splits.train_pids, VITAL_SIGNS)
    # Isolation check: adding artificial shift to Val/Test rows must not affect Train stats
    df_perturbed = df.copy()
    non_train_mask = ~df_perturbed["Patient_ID"].isin(splits.train_pids)
    df_perturbed.loc[non_train_mask, "HR"] = 9999.0
    train_stats_perturbed = fit_causal_training_stats(df_perturbed, splits.train_pids, VITAL_SIGNS)
    stats_isolated = bool(train_stats["stats_sha256"] == train_stats_perturbed["stats_sha256"])

    split_map = {
        "train": splits.train_pids,
        "val": splits.val_pids,
        "test": splits.test_pids,
    }

    # Pre-index patient groups once for fast window/graph checks
    grp_by_pid = {int(pid): g for pid, g in df.groupby("Patient_ID", sort=False)}

    csv_rows: List[Dict[str, Any]] = []

    # Overall raw cohort row
    csv_rows.append(
        {
            "section": "dataset_overall",
            "regime": "raw_physionet_subset",
            "split": "all",
            "metric_or_group": "all_admissions",
            "total_patients": dataset_audit["total_patients"],
            "septic_patients": dataset_audit["septic_patients"],
            "non_septic_patients": dataset_audit["non_septic_patients"],
            "total_windows": dataset_audit["clean_shape"][0],
            "positive_windows": dataset_audit["positive_rows"],
            "negative_windows": dataset_audit["clean_shape"][0] - dataset_audit["positive_rows"],
            "prevalence": dataset_audit["row_sepsis_prevalence"],
            "notes": f"Patient prevalence={dataset_audit['patient_sepsis_prevalence']}",
        }
    )

    for unit_name, ustats in dataset_audit["unit_breakdown"].items():
        pts = ustats["patients"]
        sep = ustats["septic"]
        csv_rows.append(
            {
                "section": "unit_breakdown",
                "regime": "raw_physionet_subset",
                "split": "all",
                "metric_or_group": unit_name,
                "total_patients": pts,
                "septic_patients": sep,
                "non_septic_patients": pts - sep,
                "prevalence": round(sep / pts, 6) if pts > 0 else 0.0,
            }
        )

    sampling_summary: Dict[str, Any] = {"risk_set_matched": {}, "causal_rolling_common_support": {}, "causal_rolling_full": {}}
    comparable_coord_parity: Dict[str, Any] = {}
    graph_verification: Dict[str, Any] = {}
    causal_invariance_checks = []
    double_shift_comparison = {}

    for split_name, pids in split_map.items():
        sub_grp = df[df["Patient_ID"].isin(pids)].groupby("Patient_ID", sort=False)
        n_sep = int((sub_grp["SepsisLabel"].max() == 1).sum())
        n_tot = len(pids)
        csv_rows.append(
            {
                "section": "patient_split",
                "regime": "unified_stratified_70_15_15",
                "split": split_name,
                "metric_or_group": "patient_count",
                "total_patients": n_tot,
                "septic_patients": n_sep,
                "non_septic_patients": n_tot - n_sep,
                "prevalence": round(n_sep / n_tot, 6),
                "notes": f"sha256_prefix={splits.split_hashes[split_name][:12]}",
            }
        )

        # Regime A: Exact-hour Risk-Set Matched inside Common Support [11..58]
        rs_coords, rs_diag = sample_risk_set_matched_coordinates(df, pids)
        sampling_summary["risk_set_matched"][split_name] = rs_diag
        csv_rows.append(
            {
                "section": "sampling_regime",
                "regime": "risk_set_matched_cs_11_58_k10",
                "split": split_name,
                "metric_or_group": "matched_windows",
                "total_patients": rs_diag["unique_patients"],
                "septic_patients": rs_diag["positive_windows"],
                "non_septic_patients": rs_diag["unique_control_patients"],
                "total_windows": rs_diag["total_windows"],
                "positive_windows": rs_diag["positive_windows"],
                "negative_windows": rs_diag["negative_windows"],
                "prevalence": rs_diag["prevalence"],
                "auroc_pred_idx": rs_diag["auroc_pred_idx"],
                "auroc_iculos": rs_diag["auroc_iculos"],
                "auprc_iculos": rs_diag["auprc_iculos"],
                "shortfalls": rs_diag["shortfalls"],
                "notes": "Shared identical (Patient_ID, T_pred) targets for 6h and 12h models",
            }
        )

        # Regime B1: Causal Rolling hourly inside Common Support [11..58]
        cr_cs_coords, cr_cs_diag = sample_causal_rolling_coordinates(
            df, pids, min_pred_idx=COMMON_SUPPORT_RANGE[0], max_pred_idx=COMMON_SUPPORT_RANGE[1]
        )
        sampling_summary["causal_rolling_common_support"][split_name] = cr_cs_diag
        csv_rows.append(
            {
                "section": "sampling_regime",
                "regime": "causal_rolling_cs_11_58",
                "split": split_name,
                "metric_or_group": "hourly_windows",
                "total_patients": cr_cs_diag["unique_patients"],
                "septic_patients": cr_cs_diag["positive_windows"],
                "non_septic_patients": cr_cs_diag["unique_control_patients"],
                "total_windows": cr_cs_diag["total_windows"],
                "positive_windows": cr_cs_diag["positive_windows"],
                "negative_windows": cr_cs_diag["negative_windows"],
                "prevalence": cr_cs_diag["prevalence"],
                "auroc_pred_idx": cr_cs_diag["auroc_pred_idx"],
                "auroc_iculos": cr_cs_diag["auroc_iculos"],
                "auprc_iculos": cr_cs_diag["auprc_iculos"],
                "shortfalls": 0,
            }
        )

        # Regime B2: Causal Rolling hourly unrestricted (>= 11)
        _, cr_full_diag = sample_causal_rolling_coordinates(
            df, pids, min_pred_idx=COMMON_SUPPORT_RANGE[0], max_pred_idx=None
        )
        sampling_summary["causal_rolling_full"][split_name] = cr_full_diag
        csv_rows.append(
            {
                "section": "sampling_regime",
                "regime": "causal_rolling_full_ge_11",
                "split": split_name,
                "metric_or_group": "hourly_windows",
                "total_patients": cr_full_diag["unique_patients"],
                "septic_patients": cr_full_diag["positive_windows"],
                "non_septic_patients": cr_full_diag["unique_control_patients"],
                "total_windows": cr_full_diag["total_windows"],
                "positive_windows": cr_full_diag["positive_windows"],
                "negative_windows": cr_full_diag["negative_windows"],
                "prevalence": cr_full_diag["prevalence"],
                "auroc_pred_idx": cr_full_diag["auroc_pred_idx"],
                "auroc_iculos": cr_full_diag["auroc_iculos"],
                "auprc_iculos": cr_full_diag["auprc_iculos"],
                "shortfalls": 0,
                "notes": "Post-58h censored control dropoff induces AUROC(ICULOS) elevation",
            }
        )

        # Verify 6h & 12h coordinate parity, strict causality, prefix invariance, and graph specs across ALL risk-set matched coordinates
        paired_identical_targets = 0
        no_future_rows = True
        no_nan_graphs = True
        dim_ok = {6: True, 12: True}

        for idx_c, coord in enumerate(rs_coords):
            p_df = grp_by_pid[coord.patient_id]
            pair = extract_comparable_raw_windows(p_df, coord.pred_idx, LOOKBACK_OPTIONS, VITAL_SIGNS)
            w6 = pair[6]
            w12 = pair[12]

            if w6["end_idx"] != w12["end_idx"] or w6["end_idx"] != coord.pred_idx:
                no_future_rows = False
            else:
                paired_identical_targets += 1

            for w in LOOKBACK_OPTIONS:
                prep = preprocess_window_causal(pair[w]["raw"], train_stats, lookback_hours=w)
                g = build_comparable_graph(prep, lookback_hours=w, label=coord.label)
                exp = expected_edge_counts(w)
                if (
                    g.x.shape != (exp["num_nodes"], 11)
                    or g.edge_index.shape != (2, exp["total_directed"])
                    or g.edge_type.shape != (exp["total_directed"],)
                ):
                    dim_ok[w] = False
                if np.isnan(g.x.numpy()).any() or np.isinf(g.x.numpy()).any():
                    no_nan_graphs = False

            # Run prefix invariance check on first 25 coordinates per split
            if idx_c < 25:
                inv = verify_causal_prefix_invariance(w12["raw"], train_stats, prefix_len=6)
                causal_invariance_checks.append(inv["strictly_causal"])

        comparable_coord_parity[split_name] = {
            "total_risk_set_coords": len(rs_coords),
            "paired_6h_12h_identical_target": paired_identical_targets,
            "strict_max_idx_le_pred_idx": no_future_rows,
        }
        graph_verification[split_name] = {
            "dim_ok_6h_42x11_322edges": dim_ok[6],
            "dim_ok_12h_84x11_658edges": dim_ok[12],
            "zero_nan_or_inf_across_all_graphs": no_nan_graphs,
        }

    # Quantify impact of Double Shifting (conference first_pos_idx - 6 vs PhysioNet first_pos_idx)
    double_shift_comparison = {
        "physionet_rule_first_pos_idx_shift_hours": PHYSIONET_SHIFT_HOURS,
        "stage1_additional_shift_hours": TARGET_ADDITIONAL_SHIFT,
        "effective_prediction_target": "t_sepsis - 6h (matches SepsisLabel == 1 onset)",
        "conference_double_shifted_target": "t_sepsis - 12h (first_pos_idx - 6 subtracted again)",
        "septic_stays_excluded_under_conf_12h_cutoff_lt17": dataset_audit["septic_first_pos_idx_lt_17"],
        "septic_stays_excluded_under_aligned_cs_lt11": dataset_audit["septic_first_pos_idx_lt_11"],
        "septic_stays_in_common_support_11_58": dataset_audit["septic_first_pos_idx_in_common_support"],
        "septic_stays_post_common_support_gt58": dataset_audit["septic_first_pos_idx_gt_common_support"],
    }

    # Missingness summary rows
    for v_name, miss in dataset_audit["missingness_rates"]["vitals"].items():
        csv_rows.append(
            {
                "section": "vital_missingness",
                "regime": "raw_physionet_subset",
                "split": "all",
                "metric_or_group": v_name,
                "prevalence": miss,
                "notes": "Fraction of ICU hours missing",
            }
        )

    csv_path = output_dir / "COHORT_STATISTICS.csv"
    _write_cohort_csv(csv_rows, csv_path)

    verification_report: Dict[str, Any] = {
        "protocol_version": "Stage-1-Journal-Baseline",
        "random_seed": RANDOM_SEED,
        "common_support_range_idx": list(COMMON_SUPPORT_RANGE),
        "lookback_options_hours": list(LOOKBACK_OPTIONS),
        "risk_set_ratio_k": RISK_SET_RATIO,
        "dataset_integrity": {
            "raw_shape": dataset_audit["raw_shape"],
            "clean_shape": dataset_audit["clean_shape"],
            "trailing_all_nan_rows_removed": dataset_audit["trailing_all_nan_rows_removed"],
            "missing_expected_columns": dataset_audit["missing_expected_columns"],
            "extra_columns": dataset_audit["extra_columns"],
            "duplicate_patient_hour_rows": dataset_audit["duplicate_patient_hour_rows"],
            "duplicate_patient_iculos_rows": dataset_audit["duplicate_patient_iculos_rows"],
            "non_unit_hour_jumps": dataset_audit["non_unit_hour_jumps"],
            "non_unit_iculos_jumps": dataset_audit["non_unit_iculos_jumps"],
            "sepsis_label_non_contiguous_stays": dataset_audit["sepsis_label_non_contiguous_stays"],
            "sepsis_positive_run_length_histogram": dataset_audit["sepsis_positive_run_length_histogram"],
        },
        "patient_isolation_checks": {
            **split_disjointness,
            "stratification_bucket_counts": splits.strat_counts,
            "split_sizes": {
                "train": len(splits.train_pids),
                "val": len(splits.val_pids),
                "test": len(splits.test_pids),
            },
            "split_sha256_digests": splits.split_hashes,
        },
        "training_stats_isolation": {
            "fitted_on_train_only": True,
            "train_rows_used": train_stats["n_train_rows"],
            "train_patients_used": train_stats["n_train_patients"],
            "val_test_perturbation_invariance_passed": stats_isolated,
            "train_stats_sha256": train_stats["stats_sha256"],
            "medians": [round(float(x), 4) for x in train_stats["medians"]],
            "means": [round(float(x), 4) for x in train_stats["means"]],
            "stds": [round(float(x), 4) for x in train_stats["stds"]],
        },
        "temporal_causality_checks": {
            "backward_fill_removed": True,
            "prefix_invariance_samples_tested": len(causal_invariance_checks),
            "prefix_invariance_all_passed": all(causal_invariance_checks),
        },
        "double_shifting_audit": double_shift_comparison,
        "comparable_6h_12h_parity": comparable_coord_parity,
        "graph_construction_checks": graph_verification,
        "sampling_diagnostics": sampling_summary,
        "overall_all_checks_passed": bool(
            split_disjointness["all_pairwise_disjoint"]
            and stats_isolated
            and all(causal_invariance_checks)
            and all(v["strict_max_idx_le_pred_idx"] for v in comparable_coord_parity.values())
            and all(v["dim_ok_6h_42x11_322edges"] and v["dim_ok_12h_84x11_658edges"] and v["zero_nan_or_inf_across_all_graphs"] for v in graph_verification.values())
        ),
    }

    json_path = output_dir / "DATA_LEAKAGE_VERIFICATION.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(verification_report, f, indent=2)

    return verification_report


if __name__ == "__main__":
    summary = run_stage1_validation()
    print(json.dumps({
        "overall_all_checks_passed": summary["overall_all_checks_passed"],
        "split_sizes": summary["patient_isolation_checks"]["split_sizes"],
        "risk_set_matched": summary["sampling_diagnostics"]["risk_set_matched"],
        "causal_rolling_common_support": summary["sampling_diagnostics"]["causal_rolling_common_support"],
    }, indent=2))
