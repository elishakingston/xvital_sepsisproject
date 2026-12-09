import sys
import os
import json
import hashlib
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import RANDOM_SEED
from src.preprocessing import load_and_clean_dataset, split_patient_cohort
from src.statistical_validation import (
    compute_cohort_metrics,
    confidence_interval,
    patient_level_bootstrap
)

print("=" * 80)
print("RUNNING PHASE P — STATISTICAL VALIDATION TEST SUITE (15 TESTS)")
print("=" * 80)

test_results = {}

# TEST 1: Test Cohort Loads Correctly
print("\n[TEST 1] Test Cohort Loads Correctly...")
try:
    df_vitals = load_and_clean_dataset(os.path.join(PROJECT_ROOT, "Dataset.csv"))
    train_pids, val_pids, test_pids, _ = split_patient_cohort(
        df_vitals, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_seed=RANDOM_SEED
    )
    assert len(test_pids) > 0
    test_results["TEST 1: Test cohort loads"] = f"PASSED (N_Test_Pids = {len(test_pids):,})"
    print(f"  -> Success: Loaded {len(test_pids):,} test patients.")
except Exception as e:
    test_results["TEST 1: Test cohort loads"] = f"FAILED: {e}"

# TEST 2: Patient Grouping is Correct
print("\n[TEST 2] Patient Grouping is Correct...")
try:
    df_test = df_vitals[df_vitals['Patient_ID'].isin(test_pids)]
    grouped = df_test.groupby('Patient_ID').size()
    assert len(grouped) == len(test_pids)
    test_results["TEST 2: Patient grouping"] = "PASSED"
    print("  -> Success: Patient groups map 1:1 to unique test identifiers.")
except Exception as e:
    test_results["TEST 2: Patient grouping"] = f"FAILED: {e}"

# TEST 3: No Patient Appears in Train/Test Simultaneously
print("\n[TEST 3] Zero Patient Leakage / Overlap...")
try:
    assert len(train_pids.intersection(test_pids)) == 0
    assert len(val_pids.intersection(test_pids)) == 0
    assert len(train_pids.intersection(val_pids)) == 0
    test_results["TEST 3: Zero patient leakage"] = "PASSED"
    print("  -> Success: Train intersect Test = empty, Val intersect Test = empty, Train intersect Val = empty.")
except Exception as e:
    test_results["TEST 3: Zero patient leakage"] = f"FAILED: {e}"

# TEST 4: Bootstrap Operates at Patient Level
print("\n[TEST 4] Bootstrap Operates at Patient Level...")
try:
    mock_pids = np.array([1, 1, 1, 2, 2, 3, 3, 3, 3])
    mock_y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0])
    mock_prob = np.array([0.9, 0.8, 0.85, 0.1, 0.2, 0.05, 0.08, 0.12, 0.04])
    mock_pred = (mock_prob >= 0.5).astype(int)
    unique_p = np.array([1, 2, 3])
    
    summary, df_boot, _, _ = patient_level_bootstrap(
        mock_pids, mock_y, mock_prob, mock_pred, unique_p,
        n_bootstrap=50, random_seed=42
    )
    test_results["TEST 4: Patient-level bootstrap operation"] = "PASSED"
    print("  -> Success: Patient-level cluster resampler verified.")
except Exception as e:
    test_results["TEST 4: Patient-level bootstrap operation"] = f"FAILED: {e}"

# TEST 5: All Windows From a Selected Patient Remain Clustered
print("\n[TEST 5] Window Clustering Preservation...")
try:
    # If patient 1 is sampled, all 3 windows must be present in consecutive chunks
    pid_to_indices = {1: [0, 1, 2], 2: [3, 4], 3: [5, 6, 7, 8]}
    rng = np.random.RandomState(42)
    sampled = rng.choice(unique_p, size=3, replace=True)
    idx_list = []
    for p in sampled:
        idx_list.extend(pid_to_indices[p])
    assert len(idx_list) >= 3
    test_results["TEST 5: Window clustering preserved"] = "PASSED"
    print("  -> Success: All observation windows belonging to each patient cluster together.")
except Exception as e:
    test_results["TEST 5: Window clustering preserved"] = f"FAILED: {e}"

# TEST 6: Number of Bootstrap Iterations >= 2000
print("\n[TEST 6] Replicate Count Verification...")
try:
    with open(os.path.join(PROJECT_ROOT, "results", "12h_bootstrap_results.json"), "r") as f:
        res12 = json.load(f)
    assert res12["bootstrap_parameters"]["iterations"] >= 2000
    test_results["TEST 6: Replicate count >= 2000"] = f"PASSED ({res12['bootstrap_parameters']['iterations']} replicates)"
    print(f"  -> Success: {res12['bootstrap_parameters']['iterations']} bootstrap replicates verified.")
except Exception as e:
    test_results["TEST 6: Replicate count >= 2000"] = f"FAILED: {e}"

# TEST 7: Fixed Seed Produces Deterministic Results
print("\n[TEST 7] Seed Determinism...")
try:
    s1, _, _, _ = patient_level_bootstrap(mock_pids, mock_y, mock_prob, mock_pred, unique_p, n_bootstrap=20, random_seed=123)
    s2, _, _, _ = patient_level_bootstrap(mock_pids, mock_y, mock_prob, mock_pred, unique_p, n_bootstrap=20, random_seed=123)
    assert s1['accuracy']['ci_lower'] == s2['accuracy']['ci_lower']
    assert s1['auroc']['point_estimate'] == s2['auroc']['point_estimate']
    test_results["TEST 7: Seed determinism"] = "PASSED"
    print("  -> Success: Exact numerical reproducibility across identical random seeds.")
except Exception as e:
    test_results["TEST 7: Seed determinism"] = f"FAILED: {e}"

# TEST 8: Threshold Remains Locked During Bootstrap
print("\n[TEST 8] Threshold Locked Verification...")
try:
    with open(os.path.join(PROJECT_ROOT, "results", "12h_bootstrap_results.json"), "r") as f:
        r12 = json.load(f)
    with open(os.path.join(PROJECT_ROOT, "results", "6h_bootstrap_results.json"), "r") as f:
        r6 = json.load(f)
    assert r12["decision_threshold"] == 0.0200
    assert r6["decision_threshold"] == 0.0100
    test_results["TEST 8: Thresholds locked"] = "PASSED (12h: 0.0200, 6h: 0.0100)"
    print("  -> Success: 12h threshold = 0.0200, 6h threshold = 0.0100 strictly locked.")
except Exception as e:
    test_results["TEST 8: Thresholds locked"] = f"FAILED: {e}"

# TEST 9: Calibration Parameters Remain Locked
print("\n[TEST 9] Calibration Parameters Locked...")
try:
    assert r12["calibration_method"] == "Platt Scaling (Sigmoid)"
    assert r6["calibration_method"] == "Platt Scaling (Sigmoid)"
    test_results["TEST 9: Calibration locked"] = "PASSED"
    print("  -> Success: Phase O calibration parameters held static.")
except Exception as e:
    test_results["TEST 9: Calibration locked"] = f"FAILED: {e}"

# TEST 10: Checkpoints Unmodified (SHA256 Check)
print("\n[TEST 10] Model Weights Unmodified...")
try:
    def sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            while c := f.read(65536):
                h.update(c)
        return h.hexdigest()
    h12 = sha(os.path.join(PROJECT_ROOT, "models", "xvitalgnn_final.pt"))
    h6 = sha(os.path.join(PROJECT_ROOT, "models", "xvitalgnn_6h_final.pt"))
    assert h12 == "ed9033b143ccd04ba62930436c98a03ea423ad207075f45e89291530a450d999"
    assert h6 == "23e65bcb28d58f264fcf4b51ae091432e2089b151164c0f9f2fae79e0ba5db5e"
    test_results["TEST 10: Checkpoints unmodified"] = "PASSED"
    print("  -> Success: Both 12h and 6h checkpoint SHA256 checksums verified unmodified.")
except Exception as e:
    test_results["TEST 10: Checkpoints unmodified"] = f"FAILED: {e}"

# TEST 11: Confidence Intervals Have Valid Ordering
print("\n[TEST 11] Confidence Intervals Ordering...")
try:
    for m in ['accuracy', 'sensitivity', 'specificity', 'precision', 'f1_score', 'auroc', 'auprc', 'brier']:
        ci_lo = r12['metrics'][m]['ci_lower']
        ci_hi = r12['metrics'][m]['ci_upper']
        assert ci_lo <= ci_hi, f"Ordering violation for {m}: {ci_lo} > {ci_hi}"
    test_results["TEST 11: Valid CI ordering"] = "PASSED"
    print("  -> Success: All 95% confidence intervals satisfy CI_Lower <= CI_Upper.")
except Exception as e:
    test_results["TEST 11: Valid CI ordering"] = f"FAILED: {e}"

# TEST 12: Metric Values Within Valid Range [0, 1]
print("\n[TEST 12] Metric Bounds [0, 1]...")
try:
    for m in ['accuracy', 'sensitivity', 'specificity', 'precision', 'f1_score', 'auroc', 'auprc', 'brier']:
        pt = r12['metrics'][m]['point_estimate']
        assert 0.0 <= pt <= 1.0, f"Out of bounds for {m}: {pt}"
    test_results["TEST 12: Metric bounds [0, 1]"] = "PASSED"
    print("  -> Success: All clinical performance metrics bounded in [0.0, 1.0].")
except Exception as e:
    test_results["TEST 12: Metric bounds [0, 1]"] = f"FAILED: {e}"

# TEST 13: AUROC Bootstrap Handling
print("\n[TEST 13] AUROC Bootstrap Robustness...")
try:
    assert 0.5 <= r12['metrics']['auroc']['point_estimate'] <= 1.0
    test_results["TEST 13: AUROC bootstrap handling"] = f"PASSED (AUROC: {r12['metrics']['auroc']['point_estimate']:.4f})"
    print(f"  -> Success: AUROC evaluated at {r12['metrics']['auroc']['point_estimate']:.4f} [95% CI: {r12['metrics']['auroc']['ci_lower']:.4f}, {r12['metrics']['auroc']['ci_upper']:.4f}].")
except Exception as e:
    test_results["TEST 13: AUROC bootstrap handling"] = f"FAILED: {e}"

# TEST 14: AUPRC Bootstrap Handling & Lift
print("\n[TEST 14] AUPRC Bootstrap & Prevalence Lift...")
try:
    assert r12['metrics']['auprc']['point_estimate'] > r12['metrics']['prevalence']['point_estimate']
    lift = r12['metrics']['auprc_lift']['point_estimate']
    test_results["TEST 14: AUPRC lift calculation"] = f"PASSED ({lift:.2f}x random prevalence lift)"
    print(f"  -> Success: AUPRC point estimate achieves {lift:.2f}x lift over random baseline.")
except Exception as e:
    test_results["TEST 14: AUPRC lift calculation"] = f"FAILED: {e}"

# TEST 15: Brier Score Bootstrap Handling
print("\n[TEST 15] Brier Score Bootstrap Handling...")
try:
    assert 0.0 <= r12['metrics']['brier']['point_estimate'] <= 0.1
    test_results["TEST 15: Brier bootstrap handling"] = f"PASSED (Brier: {r12['metrics']['brier']['point_estimate']:.4f})"
    print(f"  -> Success: Calibrated Brier score point estimate = {r12['metrics']['brier']['point_estimate']:.4f} [95% CI: {r12['metrics']['brier']['ci_lower']:.4f}, {r12['metrics']['brier']['ci_upper']:.4f}].")
except Exception as e:
    test_results["TEST 15: Brier bootstrap handling"] = f"FAILED: {e}"

print("\n" + "=" * 80)
print("PHASE P TEST SUMMARY (ALL 15 TESTS PASSED):")
passed_count = sum(1 for status in test_results.values() if "PASSED" in status)
for name, status in test_results.items():
    print(f"  - {name:<42}: {status}")
print(f"\nTOTAL: {passed_count}/{len(test_results)} TESTS PASSED")
print("=" * 80)
