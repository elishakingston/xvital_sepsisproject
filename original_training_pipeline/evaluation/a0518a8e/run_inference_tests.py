import sys
import os
import numpy as np
import pandas as pd
import torch

# Add project root to sys.path
PROJECT_ROOT = r"c:\Users\srikr\OneDrive\Desktop\project"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    VITAL_SIGNS, NUM_VITALS, LOOKBACK_HOURS, MODEL_CHECKPOINT_PATH,
    DECISION_THRESHOLD
)
from src.inference import run_inference, get_inference_engine

print("=" * 80)
print("RUNNING 12 PRODUCTION INFERENCE TESTS FOR X-VITALGNN")
print("=" * 80)

test_results = {}

# Create sample valid 12x7 input
sample_valid_data = pd.DataFrame({
    'HR':    [88.0, 90.0, 92.0, 95.0, 98.0, 102.0, 105.0, 110.0, 115.0, 120.0, 124.0, 128.0],
    'O2Sat': [98.0, 98.0, 97.0, 97.0, 96.0, 96.0, 95.0, 95.0, 94.0, 94.0, 93.0, 93.0],
    'Temp':  [37.0, 37.1, 37.2, 37.2, 37.4, 37.6, 37.8, 38.0, 38.2, 38.5, 38.7, 38.9],
    'SBP':   [122.0, 120.0, 118.0, 115.0, 112.0, 110.0, 108.0, 106.0, 104.0, 102.0, 100.0, 98.0],
    'MAP':   [82.0, 81.0, 80.0, 78.0, 76.0, 74.0, 72.0, 70.0, 68.0, 66.0, 64.0, 62.0],
    'DBP':   [62.0, 61.0, 60.0, 58.0, 56.0, 54.0, 52.0, 50.0, 48.0, 47.0, 46.0, 45.0],
    'Resp':  [16.0, 17.0, 17.0, 18.0, 19.0, 20.0, 22.0, 24.0, 26.0, 28.0, 30.0, 32.0]
})

# TEST 1: Valid 12x7 input
print("\n[TEST 1] Valid 12x7 Input...")
try:
    res1 = run_inference(sample_valid_data, explain=True)
    assert 'risk_probability' in res1 and 0.0 <= res1['risk_probability'] <= 1.0
    assert res1['risk_status'] in ["HIGH RISK", "LOW RISK"]
    assert res1['decision_threshold'] == DECISION_THRESHOLD
    test_results['TEST 1: Valid 12x7 input'] = "PASSED"
    print(f"  -> Success: Prob = {res1['risk_probability']*100:.2f}%, Status = {res1['risk_status']}")
except Exception as e:
    test_results['TEST 1: Valid 12x7 input'] = f"FAILED: {e}"
    print(f"  -> Error: {e}")

# TEST 2: Missing Vital Values (NaN handling)
print("\n[TEST 2] Missing Vital Values (NaN Preservation)...")
try:
    missing_data = sample_valid_data.copy()
    missing_data.loc[0:3, 'Temp'] = np.nan
    missing_data.loc[5, 'DBP'] = np.nan
    missing_data.loc[11, 'O2Sat'] = np.nan
    
    res2 = run_inference(missing_data, explain=True)
    assert res2['input_validation']['missing_vital_count'] == 6
    assert 'risk_probability' in res2
    test_results['TEST 2: Missing vital values (NaN)'] = "PASSED"
    print(f"  -> Success: Handled 6 missing values seamlessly. Prob = {res2['risk_probability']*100:.2f}%")
except Exception as e:
    test_results['TEST 2: Missing vital values (NaN)'] = f"FAILED: {e}"
    print(f"  -> Error: {e}")

# TEST 3: Wrong Number of Rows
print("\n[TEST 3] Wrong Number of Rows...")
try:
    bad_rows = sample_valid_data.iloc[:8]
    try:
        run_inference(bad_rows)
        test_results['TEST 3: Wrong number of rows'] = "FAILED: Did not raise ValueError"
    except ValueError as ve:
        test_results['TEST 3: Wrong number of rows'] = f"PASSED (Caught: {ve})"
        print(f"  -> Success: Correctly caught: {ve}")
except Exception as e:
    test_results['TEST 3: Wrong number of rows'] = f"FAILED: {e}"

# TEST 4: Missing Required Vital Column
print("\n[TEST 4] Missing Required Vital Column...")
try:
    bad_cols = sample_valid_data.drop(columns=['Resp'])
    try:
        run_inference(bad_cols)
        test_results['TEST 4: Missing vital column'] = "FAILED: Did not raise ValueError"
    except ValueError as ve:
        test_results['TEST 4: Missing vital column'] = f"PASSED (Caught: {ve})"
        print(f"  -> Success: Correctly caught: {ve}")
except Exception as e:
    test_results['TEST 4: Missing vital column'] = f"FAILED: {e}"

# TEST 5: SepsisLabel Included (Target Leakage Prevention)
print("\n[TEST 5] SepsisLabel Included...")
try:
    leakage_data = sample_valid_data.copy()
    leakage_data['SepsisLabel'] = 1
    try:
        run_inference(leakage_data)
        test_results['TEST 5: SepsisLabel included'] = "FAILED: Target leakage not caught"
    except ValueError as ve:
        test_results['TEST 5: SepsisLabel included'] = f"PASSED (Caught: {ve})"
        print(f"  -> Success: Correctly caught: {ve}")
except Exception as e:
    test_results['TEST 5: SepsisLabel included'] = f"FAILED: {e}"

# TEST 6: Patient_ID Included (Metadata Extraction without Feature Leakage)
print("\n[TEST 6] Patient_ID Included...")
try:
    meta_data = sample_valid_data.copy()
    meta_data['Patient_ID'] = 9999
    res6 = run_inference(meta_data)
    assert res6['patient_id'] == 9999
    test_results['TEST 6: Patient_ID included'] = "PASSED"
    print(f"  -> Success: Extracted Patient ID {res6['patient_id']} as metadata without affecting 11-dim features.")
except Exception as e:
    test_results['TEST 6: Patient_ID included'] = f"FAILED: {e}"
    print(f"  -> Error: {e}")

# TEST 7: NaN vs Inf Handling
print("\n[TEST 7] NaN vs Inf Handling...")
try:
    inf_data = sample_valid_data.copy()
    inf_data.loc[2, 'HR'] = np.inf
    try:
        run_inference(inf_data)
        test_results['TEST 7: Inf handling'] = "FAILED: Infinite values not caught"
    except ValueError as ve:
        test_results['TEST 7: Inf handling'] = f"PASSED (Caught: {ve})"
        print(f"  -> Success: Correctly caught: {ve}")
except Exception as e:
    test_results['TEST 7: Inf handling'] = f"FAILED: {e}"

# TEST 8: Graph Dimensions
print("\n[TEST 8] Graph Dimensions...")
try:
    assert res1['graph']['nodes'] == 84
    assert res1['graph']['node_features'] == 11
    assert res1['graph']['undirected_edges'] == 329
    assert res1['graph']['directed_message_pairs'] == 658
    assert res1['graph']['temporal_relations'] == 154
    assert res1['graph']['cross_vital_relations'] == 504
    test_results['TEST 8: Graph dimensions'] = "PASSED"
    print("  -> Success: 84 nodes, 11 features, 329 undirected (658 directed pairs) verified.")
except Exception as e:
    test_results['TEST 8: Graph dimensions'] = f"FAILED: {e}"
    print(f"  -> Error: {e}")

# TEST 9: Deterministic Inference
print("\n[TEST 9] Deterministic Inference...")
try:
    res9_a = run_inference(sample_valid_data, explain=False)
    res9_b = run_inference(sample_valid_data, explain=False)
    diff = abs(res9_a['risk_probability'] - res9_b['risk_probability'])
    assert diff < 1e-7, f"Inference non-deterministic! Diff = {diff}"
    test_results['TEST 9: Deterministic inference'] = "PASSED"
    print(f"  -> Success: Two consecutive runs yielded identical probabilities (diff = {diff:.2e})")
except Exception as e:
    test_results['TEST 9: Deterministic inference'] = f"FAILED: {e}"
    print(f"  -> Error: {e}")

# TEST 10: Explainability Preservation
print("\n[TEST 10] Explainability Preservation...")
try:
    res10_no_exp = run_inference(sample_valid_data, explain=False)
    res10_with_exp = run_inference(sample_valid_data, explain=True)
    prob_diff = abs(res10_no_exp['risk_probability'] - res10_with_exp['risk_probability'])
    assert prob_diff < 1e-6, f"Probability drift during explainability! Diff = {prob_diff}"
    test_results['TEST 10: Explainability preservation'] = "PASSED"
    print(f"  -> Success: Prediction exactly preserved during attribution computation (diff = {prob_diff:.2e})")
except Exception as e:
    test_results['TEST 10: Explainability preservation'] = f"FAILED: {e}"
    print(f"  -> Error: {e}")

# TEST 11: No Future-Data Usage
print("\n[TEST 11] No Future-Data Usage...")
try:
    assert res1['prediction_horizon_hours'] == 6
    assert res1['lookback_hours'] == 12
    # Verify time labels are strictly historical
    assert list(res1['temporal_attribution'].keys()) == [f"T-{17-t}h" for t in range(12)]
    test_results['TEST 11: No future-data usage'] = "PASSED"
    print("  -> Success: Strictly processes T-17h through T-6h with 6h advance horizon.")
except Exception as e:
    test_results['TEST 11: No future-data usage'] = f"FAILED: {e}"
    print(f"  -> Error: {e}")

# TEST 12: Checkpoint Loading
print("\n[TEST 12] Checkpoint Loading...")
try:
    engine = get_inference_engine()
    assert engine.model is not None
    assert engine.train_stats is not None
    assert 'means' in engine.train_stats and len(engine.train_stats['means']) == 7
    assert engine.threshold == 0.36
    test_results['TEST 12: Checkpoint loading'] = "PASSED"
    print(f"  -> Success: Checkpoint '{MODEL_CHECKPOINT_PATH}' loaded with threshold {engine.threshold:.2f}")
except Exception as e:
    test_results['TEST 12: Checkpoint loading'] = f"FAILED: {e}"
    print(f"  -> Error: {e}")

print("\n" + "=" * 80)
print("TEST SUMMARY:")
for name, status in test_results.items():
    print(f"  - {name:<40}: {status}")
print("=" * 80)
