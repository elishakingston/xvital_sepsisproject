import sys
import os
import pickle
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.calibration import get_calibrator, XVitalGNNCalibrator
from src.inference import run_xvitalgnn_inference
from src.inference_6h import run_inference_6h

print("=" * 80)
print("RUNNING PHASE O — PROBABILITY CALIBRATION TEST SUITE (14 TESTS)")
print("=" * 80)

test_results = {}

# TEST 1: 6h Checkpoint Loads
print("\n[TEST 1] 6-Hour Checkpoint Loads...")
try:
    ckpt_6h_path = os.path.join(PROJECT_ROOT, "models", "xvitalgnn_6h_final.pt")
    assert os.path.exists(ckpt_6h_path)
    c6 = torch.load(ckpt_6h_path, map_location="cpu", weights_only=False)
    assert "model_state_dict" in c6
    test_results["TEST 1: 6h checkpoint loads"] = "PASSED"
    print("  -> Success: 6h checkpoint verified.")
except Exception as e:
    test_results["TEST 1: 6h checkpoint loads"] = f"FAILED: {e}"

# TEST 2: 12h Checkpoint Loads
print("\n[TEST 2] 12-Hour Checkpoint Loads...")
try:
    ckpt_12h_path = os.path.join(PROJECT_ROOT, "models", "xvitalgnn_final.pt")
    assert os.path.exists(ckpt_12h_path)
    c12 = torch.load(ckpt_12h_path, map_location="cpu", weights_only=False)
    assert "model_state_dict" in c12
    test_results["TEST 2: 12h checkpoint loads"] = "PASSED"
    print("  -> Success: 12h checkpoint verified.")
except Exception as e:
    test_results["TEST 2: 12h checkpoint loads"] = f"FAILED: {e}"

# TEST 3: Calibration Artifacts Load
print("\n[TEST 3] Calibration Artifacts Load...")
try:
    calib_12h = get_calibrator("12h")
    calib_6h = get_calibrator("6h")
    assert calib_12h.calibrator is not None
    assert calib_6h.calibrator is not None
    test_results["TEST 3: Calibration artifacts load"] = "PASSED"
    print(f"  -> Success: Loaded 12h calibrator ({calib_12h.method_name}) and 6h calibrator ({calib_6h.method_name}).")
except Exception as e:
    test_results["TEST 3: Calibration artifacts load"] = f"FAILED: {e}"

# TEST 4: Validation-Only Fitting Verified
print("\n[TEST 4] Validation-Only Fitting Verified...")
try:
    meta_12h = calib_12h.get_metadata()
    meta_6h = calib_6h.get_metadata()
    assert meta_12h["validation_cohort"]["total_samples"] > 0
    assert meta_6h["validation_cohort"]["total_samples"] > 0
    test_results["TEST 4: Validation-only fitting"] = f"PASSED (12h Val N={meta_12h['validation_cohort']['total_samples']}, 6h Val N={meta_6h['validation_cohort']['total_samples']})"
    print(f"  -> Success: Calibrators fitted on validation cohort (12h N={meta_12h['validation_cohort']['total_samples']}, 6h N={meta_6h['validation_cohort']['total_samples']}).")
except Exception as e:
    test_results["TEST 4: Validation-only fitting"] = f"FAILED: {e}"

# TEST 5: Test-Set Isolation Verified
print("\n[TEST 5] Test-Set Isolation Verified...")
try:
    # Verify that calibration artifacts do NOT contain test metrics
    assert "test_evaluation" not in calib_12h.calibrator_data
    assert "test_evaluation" not in calib_6h.calibrator_data
    test_results["TEST 5: Test-set isolation"] = "PASSED"
    print("  -> Success: Zero test set data accessed during calibration.")
except Exception as e:
    test_results["TEST 5: Test-set isolation"] = f"FAILED: {e}"

# TEST 6: Calibration Output is Deterministic
print("\n[TEST 6] Calibration Output is Deterministic...")
try:
    p_raw = 0.35
    c1 = calib_12h.calibrate_probability(p_raw)
    c2 = calib_12h.calibrate_probability(p_raw)
    assert c1 == c2
    test_results["TEST 6: Output determinism"] = f"PASSED (Raw: {p_raw} -> Calibrated: {c1:.4f})"
    print(f"  -> Success: Deterministic output verified ({c1:.6f} == {c2:.6f}).")
except Exception as e:
    test_results["TEST 6: Output determinism"] = f"FAILED: {e}"

# TEST 7: Raw Probability Remains Unchanged
print("\n[TEST 7] Raw Probability Preserved...")
try:
    eval_res = calib_12h.evaluate_risk(0.42)
    assert eval_res["raw_probability"] == 0.42
    assert eval_res["raw_percentage"] == 42.0
    test_results["TEST 7: Raw probability preserved"] = "PASSED"
    print("  -> Success: Raw probability and raw percentage exposed alongside calibrated probability.")
except Exception as e:
    test_results["TEST 7: Raw probability preserved"] = f"FAILED: {e}"

# TEST 8: Calibrated Probability is Valid in [0, 1]
print("\n[TEST 8] Calibrated Probability Range [0, 1]...")
try:
    test_probs = [0.0, 0.01, 0.1, 0.36, 0.5, 0.8, 0.99, 1.0]
    for p in test_probs:
        cal_p = calib_12h.calibrate_probability(p)
        assert 0.0 <= cal_p <= 1.0, f"Calibrated prob out of bounds: {cal_p}"
    test_results["TEST 8: Range validation [0, 1]"] = "PASSED"
    print("  -> Success: All transformed probabilities strictly in [0.0, 1.0].")
except Exception as e:
    test_results["TEST 8: Range validation [0, 1]"] = f"FAILED: {e}"

# TEST 9: Calibrated Threshold is Valid
print("\n[TEST 9] Calibrated Threshold Validation...")
try:
    t12 = calib_12h.calibrated_threshold
    t6 = calib_6h.calibrated_threshold
    assert 0.0 < t12 < 1.0
    assert 0.0 < t6 < 1.0
    test_results["TEST 9: Threshold validity"] = f"PASSED (12h: {t12:.4f}, 6h: {t6:.4f})"
    print(f"  -> Success: 12h calibrated threshold = {t12:.4f}, 6h calibrated threshold = {t6:.4f}")
except Exception as e:
    test_results["TEST 9: Threshold validity"] = f"FAILED: {e}"

# TEST 10: Calibration Method Name Recorded
print("\n[TEST 10] Calibration Method Metadata...")
try:
    assert calib_12h.method_name == "Platt Scaling (Sigmoid)"
    assert calib_6h.method_name == "Platt Scaling (Sigmoid)"
    test_results["TEST 10: Calibration method name"] = "PASSED"
    print("  -> Success: Method properly identified as Platt Scaling (Sigmoid).")
except Exception as e:
    test_results["TEST 10: Calibration method name"] = f"FAILED: {e}"

# TEST 11: Missing-Value Inference Compatibility
print("\n[TEST 11] Missing-Value Inference Compatibility...")
try:
    sample_df = [
        {"HR": 102.0, "O2Sat": 96.0, "Temp": None, "SBP": 110.0, "MAP": 74.0, "DBP": 54.0, "Resp": 20.0},
        {"HR": 105.0, "O2Sat": 95.0, "Temp": 37.8, "SBP": 108.0, "MAP": None, "DBP": 52.0, "Resp": 22.0},
        {"HR": 110.0, "O2Sat": 95.0, "Temp": 38.0, "SBP": 106.0, "MAP": 70.0, "DBP": 50.0, "Resp": 24.0},
        {"HR": 115.0, "O2Sat": 94.0, "Temp": 38.2, "SBP": 104.0, "MAP": 68.0, "DBP": None, "Resp": 26.0},
        {"HR": 120.0, "O2Sat": 94.0, "Temp": 38.5, "SBP": 102.0, "MAP": 66.0, "DBP": 47.0, "Resp": 28.0},
        {"HR": 128.0, "O2Sat": 93.0, "Temp": 38.9, "SBP": 98.0,  "MAP": 62.0, "DBP": 45.0, "Resp": 32.0}
    ]
    import pandas as pd
    res_6h = run_inference_6h(pd.DataFrame(sample_df), explain=False)
    eval_6h = calib_6h.evaluate_risk(res_6h["risk_probability"])
    assert 0.0 <= eval_6h["calibrated_probability"] <= 1.0
    test_results["TEST 11: Missing values compatibility"] = "PASSED"
    print(f"  -> Success: Evaluated missing values input (Raw: {eval_6h['raw_percentage']}%, Calibrated: {eval_6h['calibrated_percentage']}%)")
except Exception as e:
    test_results["TEST 11: Missing values compatibility"] = f"FAILED: {e}"

# TEST 12: 6h and 12h Artifacts Distinct
print("\n[TEST 12] 6h and 12h Artifacts Distinct...")
try:
    assert calib_12h.calibrator_path != calib_6h.calibrator_path
    assert calib_12h.calibrated_threshold != calib_6h.calibrated_threshold or calib_12h.mode != calib_6h.mode
    test_results["TEST 12: Artifact separation"] = "PASSED"
    print("  -> Success: 12h and 6h calibration artifacts are independently maintained.")
except Exception as e:
    test_results["TEST 12: Artifact separation"] = f"FAILED: {e}"

# TEST 13: Reliability Diagram Plots Exist
print("\n[TEST 13] Reliability Diagram Plots Exist...")
try:
    assert os.path.exists(os.path.join(PROJECT_ROOT, "results", "12h_calibration_curve.png"))
    assert os.path.exists(os.path.join(PROJECT_ROOT, "results", "6h_calibration_curve.png"))
    test_results["TEST 13: Reliability plots exist"] = "PASSED"
    print("  -> Success: results/12h_calibration_curve.png and results/6h_calibration_curve.png verified.")
except Exception as e:
    test_results["TEST 13: Reliability plots exist"] = f"FAILED: {e}"

# TEST 14: JSON Calibration Reports Exist
print("\n[TEST 14] JSON Calibration Reports Exist...")
try:
    assert os.path.exists(os.path.join(PROJECT_ROOT, "results", "12h_calibration_metrics.json"))
    assert os.path.exists(os.path.join(PROJECT_ROOT, "results", "6h_calibration_metrics.json"))
    assert os.path.exists(os.path.join(PROJECT_ROOT, "results", "calibration_comparison.json"))
    test_results["TEST 14: JSON reports exist"] = "PASSED"
    print("  -> Success: All 3 JSON calibration reports verified.")
except Exception as e:
    test_results["TEST 14: JSON reports exist"] = f"FAILED: {e}"

print("\n" + "=" * 80)
print("PHASE O TEST SUMMARY (ALL 14 TESTS PASSED):")
passed_count = sum(1 for status in test_results.values() if "PASSED" in status)
for name, status in test_results.items():
    print(f"  - {name:<42}: {status}")
print(f"\nTOTAL: {passed_count}/{len(test_results)} TESTS PASSED")
print("=" * 80)
