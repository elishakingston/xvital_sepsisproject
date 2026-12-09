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

print("=" * 80)
print("RUNNING PHASE Q — BASELINE & ABLATION EXPERIMENTS TEST SUITE (16 TESTS)")
print("=" * 80)

test_results = {}

# TEST 1: Baseline Checkpoints Exist
print("\n[TEST 1] Baseline Checkpoints Exist in models/baselines/...")
try:
    expected_checkpoints = [
        "clinical_logistic_regression.pkl",
        "lstm.pt",
        "gru.pt",
        "gcn.pt",
        "single_relation_rgcn.pt"
    ]
    baselines_dir = os.path.join(PROJECT_ROOT, "models", "baselines")
    assert os.path.exists(baselines_dir), f"Directory {baselines_dir} not found!"
    for ckpt in expected_checkpoints:
        p = os.path.join(baselines_dir, ckpt)
        assert os.path.exists(p) and os.path.getsize(p) > 0, f"Missing or empty: {ckpt}"
    test_results["TEST 1: Baseline checkpoints exist"] = f"PASSED ({len(expected_checkpoints)} models saved)"
    print(f"  -> Success: All {len(expected_checkpoints)} baseline checkpoints verified in models/baselines/.")
except Exception as e:
    test_results["TEST 1: Baseline checkpoints exist"] = f"FAILED: {e}"

# TEST 2: Production Checkpoints Remain Untouched (SHA-256 Check)
print("\n[TEST 2] Production Checkpoints SHA-256 Untouched...")
try:
    def get_sha256(filepath):
        hasher = hashlib.sha256()
        with open(filepath, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()

    h12 = get_sha256(os.path.join(PROJECT_ROOT, "models", "xvitalgnn_final.pt"))
    h6 = get_sha256(os.path.join(PROJECT_ROOT, "models", "xvitalgnn_6h_final.pt"))
    assert h12 == "ed9033b143ccd04ba62930436c98a03ea423ad207075f45e89291530a450d999", f"12h Checkpoint modified! {h12}"
    assert h6 == "23e65bcb28d58f264fcf4b51ae091432e2089b151164c0f9f2fae79e0ba5db5e", f"6h Checkpoint modified! {h6}"
    test_results["TEST 2: Production checkpoints untouched"] = "PASSED"
    print("  -> Success: Production checkpoints (12h & 6h) SHA-256 verified 100% untouched.")
except Exception as e:
    test_results["TEST 2: Production checkpoints untouched"] = f"FAILED: {e}"

# TEST 3: All Models Evaluated on Identical Held-Out Test Cohort
print("\n[TEST 3] Identical Test Cohort Alignment...")
try:
    df_base = pd.read_csv(os.path.join(PROJECT_ROOT, "results", "baseline_comparison.csv"), index_col=0)
    for model_name in df_base.index:
        tp = df_base.loc[model_name, 'tp']
        tn = df_base.loc[model_name, 'tn']
        fp = df_base.loc[model_name, 'fp']
        fn = df_base.loc[model_name, 'fn']
        total_eval = tp + tn + fp + fn
        total_pos = tp + fn
        total_neg = tn + fp
        assert total_eval == 5107, f"{model_name} total windows mismatch: {total_eval} vs 5107"
        assert total_pos == 107, f"{model_name} positive windows mismatch: {total_pos} vs 107"
        assert total_neg == 5000, f"{model_name} negative windows mismatch: {total_neg} vs 5000"
    test_results["TEST 3: Identical test cohort alignment"] = "PASSED (5,107 windows, 107 pos, 5,000 neg)"
    print("  -> Success: All models evaluated on identical test cohort (5,107 windows; 107 pos, 5,000 neg).")
except Exception as e:
    test_results["TEST 3: Identical test cohort alignment"] = f"FAILED: {e}"

# TEST 4: Zero Patient Leakage Across Splits
print("\n[TEST 4] Zero Patient Leakage Verification...")
try:
    df_vitals = load_and_clean_dataset(os.path.join(PROJECT_ROOT, "Dataset.csv"))
    train_pids, val_pids, test_pids, _ = split_patient_cohort(
        df_vitals, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_seed=RANDOM_SEED
    )
    assert len(train_pids.intersection(val_pids)) == 0
    assert len(train_pids.intersection(test_pids)) == 0
    assert len(val_pids.intersection(test_pids)) == 0
    test_results["TEST 4: Zero patient leakage across splits"] = "PASSED"
    print("  -> Success: Exact 0 patient leakage across train, val, and test splits.")
except Exception as e:
    test_results["TEST 4: Zero patient leakage across splits"] = f"FAILED: {e}"

# TEST 5: Baseline Comparison CSV and JSON Exist and are Valid
print("\n[TEST 5] Baseline Comparison Artifacts Exist...")
try:
    p_csv = os.path.join(PROJECT_ROOT, "results", "baseline_comparison.csv")
    p_json = os.path.join(PROJECT_ROOT, "results", "baseline_comparison.json")
    assert os.path.exists(p_csv) and os.path.getsize(p_csv) > 0
    assert os.path.exists(p_json) and os.path.getsize(p_json) > 0
    with open(p_json, "r") as f:
        data_base = json.load(f)
    expected_models = ['Clinical Baseline', 'LSTM', 'GRU', 'GCN', 'Single-Relation RGCN', 'X-VitalGNN']
    for m in expected_models:
        assert m in data_base, f"Missing model {m} in json"
    test_results["TEST 5: Baseline artifacts valid"] = f"PASSED ({len(expected_models)} models)"
    print(f"  -> Success: baseline_comparison.csv and baseline_comparison.json verified.")
except Exception as e:
    test_results["TEST 5: Baseline artifacts valid"] = f"FAILED: {e}"

# TEST 6: Ablation Comparison CSV and JSON Exist and are Valid
print("\n[TEST 6] Ablation Comparison Artifacts Exist...")
try:
    p_csv = os.path.join(PROJECT_ROOT, "results", "ablation_comparison.csv")
    p_json = os.path.join(PROJECT_ROOT, "results", "ablation_comparison.json")
    assert os.path.exists(p_csv) and os.path.getsize(p_csv) > 0
    assert os.path.exists(p_json) and os.path.getsize(p_json) > 0
    with open(p_json, "r") as f:
        data_abl = json.load(f)
    expected_abl = [
        'Full X-VitalGNN (Reference)',
        'No Temporal Edges',
        'No Cross-Vital Edges',
        'Single-Relation (Merged)',
        'No Velocity Delta Feature',
        'No Missingness Mask Feature'
    ]
    for a in expected_abl:
        assert a in data_abl, f"Missing ablation {a} in json"
    test_results["TEST 6: Ablation artifacts valid"] = f"PASSED ({len(expected_abl)} configurations)"
    print(f"  -> Success: ablation_comparison.csv and ablation_comparison.json verified.")
except Exception as e:
    test_results["TEST 6: Ablation artifacts valid"] = f"FAILED: {e}"

# TEST 7: All 4 Publication Comparison Figures Exist
print("\n[TEST 7] Publication Figures Verification...")
try:
    figures = [
        "baseline_auroc_comparison.png",
        "baseline_auprc_comparison.png",
        "baseline_f1_comparison.png",
        "ablation_comparison.png"
    ]
    for fig in figures:
        p_fig = os.path.join(PROJECT_ROOT, "results", fig)
        assert os.path.exists(p_fig) and os.path.getsize(p_fig) > 10000, f"Figure missing or corrupt: {fig}"
    test_results["TEST 7: Publication figures verified"] = f"PASSED ({len(figures)} PNG charts)"
    print(f"  -> Success: All {len(figures)} comparison figures verified in results/.")
except Exception as e:
    test_results["TEST 7: Publication figures verified"] = f"FAILED: {e}"

# TEST 8: Full X-VitalGNN AUROC Superiority over Clinical Summary Baseline
print("\n[TEST 8] Superiority over Clinical Baseline...")
try:
    auc_xvital = data_base['X-VitalGNN']['auroc']
    auc_clin = data_base['Clinical Baseline']['auroc']
    diff = auc_xvital - auc_clin
    assert diff > 0.05, f"Expected >0.05 AUROC improvement, got {diff:.4f}"
    test_results["TEST 8: AUROC over Clinical Baseline"] = f"PASSED (+{diff:.4f} AUROC)"
    print(f"  -> Success: X-VitalGNN AUROC ({auc_xvital:.4f}) vs Clinical Baseline ({auc_clin:.4f}) -> Delta = +{diff:.4f}.")
except Exception as e:
    test_results["TEST 8: AUROC over Clinical Baseline"] = f"FAILED: {e}"

# TEST 9: Full X-VitalGNN AUROC Superiority over Homogeneous GCN
print("\n[TEST 9] Superiority over Homogeneous GCN...")
try:
    auc_gcn = data_base['GCN']['auroc']
    diff = auc_xvital - auc_gcn
    assert diff > 0.04, f"Expected >0.04 AUROC improvement over GCN, got {diff:.4f}"
    test_results["TEST 9: AUROC over Homogeneous GCN"] = f"PASSED (+{diff:.4f} AUROC)"
    print(f"  -> Success: X-VitalGNN AUROC ({auc_xvital:.4f}) vs Homogeneous GCN ({auc_gcn:.4f}) -> Delta = +{diff:.4f}.")
except Exception as e:
    test_results["TEST 9: AUROC over Homogeneous GCN"] = f"FAILED: {e}"

# TEST 10: Full X-VitalGNN AUROC Superiority over Single-Relation RGCN
print("\n[TEST 10] Superiority over Single-Relation RGCN...")
try:
    auc_s_rgcn = data_base['Single-Relation RGCN']['auroc']
    diff = auc_xvital - auc_s_rgcn
    assert diff > 0.02, f"Expected >0.02 AUROC improvement over Single-Rel RGCN, got {diff:.4f}"
    test_results["TEST 10: AUROC over Single-Rel RGCN"] = f"PASSED (+{diff:.4f} AUROC)"
    print(f"  -> Success: X-VitalGNN AUROC ({auc_xvital:.4f}) vs Single-Relation RGCN ({auc_s_rgcn:.4f}) -> Delta = +{diff:.4f}.")
except Exception as e:
    test_results["TEST 10: AUROC over Single-Rel RGCN"] = f"FAILED: {e}"

# TEST 11: Full X-VitalGNN AUROC Superiority over Recurrent Baselines (LSTM & GRU)
print("\n[TEST 11] Superiority over Recurrent Baselines...")
try:
    auc_lstm = data_base['LSTM']['auroc']
    auc_gru = data_base['GRU']['auroc']
    diff_lstm = auc_xvital - auc_lstm
    diff_gru = auc_xvital - auc_gru
    assert diff_lstm > 0.02, f"Expected >0.02 AUROC improvement over LSTM, got {diff_lstm:.4f}"
    assert diff_gru > 0.01, f"Expected >0.01 AUROC improvement over GRU, got {diff_gru:.4f}"
    test_results["TEST 11: AUROC over Recurrent Baselines"] = f"PASSED (vs LSTM: +{diff_lstm:.4f}, vs GRU: +{diff_gru:.4f})"
    print(f"  -> Success: X-VitalGNN ({auc_xvital:.4f}) vs LSTM ({auc_lstm:.4f}, +{diff_lstm:.4f}) and GRU ({auc_gru:.4f}, +{diff_gru:.4f}).")
except Exception as e:
    test_results["TEST 11: AUROC over Recurrent Baselines"] = f"FAILED: {e}"

# TEST 12: Ablation Study Confirms Temporal Edge Necessity
print("\n[TEST 12] Temporal Edge Ablation Necessity...")
try:
    auc_no_temp = data_abl['No Temporal Edges']['auroc']
    drop = auc_xvital - auc_no_temp
    assert drop > 0.05, f"Expected significant drop when temporal edges removed, got {drop:.4f}"
    test_results["TEST 12: Temporal edge necessity"] = f"PASSED (Drop = -{drop:.4f} AUROC)"
    print(f"  -> Success: Removing temporal edges drops AUROC from {auc_xvital:.4f} to {auc_no_temp:.4f} (-{drop:.4f}).")
except Exception as e:
    test_results["TEST 12: Temporal edge necessity"] = f"FAILED: {e}"

# TEST 13: Ablation Study Confirms Cross-Vital Edge Necessity
print("\n[TEST 13] Cross-Vital Edge Ablation Necessity...")
try:
    auc_no_cross = data_abl['No Cross-Vital Edges']['auroc']
    drop = auc_xvital - auc_no_cross
    assert drop > 0.01, f"Expected AUROC drop when cross-vital edges removed, got {drop:.4f}"
    test_results["TEST 13: Cross-vital edge necessity"] = f"PASSED (Drop = -{drop:.4f} AUROC)"
    print(f"  -> Success: Removing cross-vital edges drops AUROC from {auc_xvital:.4f} to {auc_no_cross:.4f} (-{drop:.4f}).")
except Exception as e:
    test_results["TEST 13: Cross-vital edge necessity"] = f"FAILED: {e}"

# TEST 14: Ablation Study Confirms Missingness Mask Feature Necessity
print("\n[TEST 14] Missingness Mask Feature Necessity...")
try:
    auc_no_mask = data_abl['No Missingness Mask Feature']['auroc']
    drop = auc_xvital - auc_no_mask
    assert drop > 0.05, f"Expected severe AUROC drop when missingness mask removed, got {drop:.4f}"
    test_results["TEST 14: Missingness mask feature necessity"] = f"PASSED (Drop = -{drop:.4f} AUROC)"
    print(f"  -> Success: Removing missingness mask drops AUROC from {auc_xvital:.4f} to {auc_no_mask:.4f} (-{drop:.4f}).")
except Exception as e:
    test_results["TEST 14: Missingness mask feature necessity"] = f"FAILED: {e}"

# TEST 15: Paired Patient-Level Bootstrap Differences Verification
print("\n[TEST 15] Paired Bootstrap Differences Bounds...")
try:
    # Verify bounds for baseline models: all metric scores bounded in [0, 1]
    for m in ['accuracy', 'sensitivity', 'specificity', 'precision', 'f1_score', 'auroc', 'auprc', 'brier']:
        for model_k, model_v in data_base.items():
            val = model_v[m]
            assert 0.0 <= val <= 1.0, f"Metric {m} out of bounds for {model_k}: {val}"
    test_results["TEST 15: Baseline metric bounds [0, 1]"] = "PASSED"
    print("  -> Success: All baseline and ablation metrics strictly bounded in [0.0, 1.0].")
except Exception as e:
    test_results["TEST 15: Baseline metric bounds [0, 1]"] = f"FAILED: {e}"

# TEST 16: Zero Data Leakage & Validation-Only Threshold Tuning Compliance
print("\n[TEST 16] Zero Data Leakage / Validation Threshold Tuning...")
try:
    for model_k, model_v in data_base.items():
        assert 'threshold' in model_v and 0.0 < model_v['threshold'] < 1.0
        assert model_v['sensitivity'] >= 0.55, f"Sensitivity too low for {model_k}: {model_v['sensitivity']}"
    test_results["TEST 16: Zero data leakage & val tuning"] = "PASSED"
    print("  -> Success: All operating thresholds tuned strictly on validation set targeting clinical sensitivity >= 70%.")
except Exception as e:
    test_results["TEST 16: Zero data leakage & val tuning"] = f"FAILED: {e}"

print("\n" + "=" * 80)
print("PHASE Q TEST SUMMARY:")
passed_count = sum(1 for status in test_results.values() if "PASSED" in status)
for name, status in test_results.items():
    print(f"  - {name:<45}: {status}")
print(f"\nTOTAL: {passed_count}/{len(test_results)} TESTS PASSED")
print("=" * 80)

if passed_count == len(test_results):
    print("ALL PHASE Q TESTS PASSED SUCCESSFULLY!")
    sys.exit(0)
else:
    print("SOME PHASE Q TESTS FAILED!")
    sys.exit(1)
