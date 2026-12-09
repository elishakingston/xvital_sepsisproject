import sys
import os
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = r"c:\Users\srikr\OneDrive\Desktop\project"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import VITAL_SIGNS
from src.inference_6h import run_inference_6h, get_inference_engine_6h

print("=" * 80)
print("RUNNING 12 UNIT TESTS FOR 6-HOUR X-VITALGNN PRODUCTION INFERENCE ENGINE")
print("=" * 80)

test_results = {}

sample_valid_6h = pd.DataFrame({
    'HR':    [102.0, 105.0, 110.0, 115.0, 120.0, 128.0],
    'O2Sat': [96.0,  95.0,  95.0,  94.0,  94.0,  93.0],
    'Temp':  [37.6,  37.8,  38.0,  38.2,  38.5,  38.9],
    'SBP':   [110.0, 108.0, 106.0, 104.0, 102.0, 98.0],
    'MAP':   [74.0,  72.0,  70.0,  68.0,  66.0,  62.0],
    'DBP':   [54.0,  52.0,  50.0,  48.0,  47.0,  45.0],
    'Resp':  [20.0,  22.0,  24.0,  26.0,  28.0,  32.0]
})

# TEST 1: Valid 6x7 input
print("\n[TEST 1] Valid 6x7 Input...")
try:
    res1 = run_inference_6h(sample_valid_6h, explain=True)
    assert 'risk_probability' in res1 and 0.0 <= res1['risk_probability'] <= 1.0
    assert res1['risk_status'] in ["HIGH RISK", "LOW RISK"]
    assert res1['decision_threshold'] == 0.30
    test_results['TEST 1: Valid 6x7 input'] = "PASSED"
    print(f"  -> Success: Prob = {res1['risk_probability']*100:.2f}%, Status = {res1['risk_status']}")
except Exception as e:
    test_results['TEST 1: Valid 6x7 input'] = f"FAILED: {e}"

# TEST 2: Missing Vital Values (NaN Preservation)
print("\n[TEST 2] Missing Vital Values (NaN)...")
try:
    missing_data = sample_valid_6h.copy()
    missing_data.loc[0:2, 'Temp'] = np.nan
    missing_data.loc[4, 'DBP'] = np.nan
    res2 = run_inference_6h(missing_data, explain=True)
    assert res2['input_validation']['missing_vital_count'] == 4
    test_results['TEST 2: Missing values'] = "PASSED"
    print(f"  -> Success: Handled 4 missing values seamlessly. Prob = {res2['risk_probability']*100:.2f}%")
except Exception as e:
    test_results['TEST 2: Missing values'] = f"FAILED: {e}"

# TEST 3: Wrong Row Count
print("\n[TEST 3] Wrong Row Count...")
try:
    bad_rows = sample_valid_6h.iloc[:4]
    try:
        run_inference_6h(bad_rows)
        test_results['TEST 3: Wrong row count'] = "FAILED: Did not raise ValueError"
    except ValueError as ve:
        test_results['TEST 3: Wrong row count'] = f"PASSED (Caught: {ve})"
        print(f"  -> Success: Correctly caught: {ve}")
except Exception as e:
    test_results['TEST 3: Wrong row count'] = f"FAILED: {e}"

# TEST 4: Missing Vital Column
print("\n[TEST 4] Missing Vital Column...")
try:
    bad_cols = sample_valid_6h.drop(columns=['Resp'])
    try:
        run_inference_6h(bad_cols)
        test_results['TEST 4: Missing vital column'] = "FAILED: Did not raise ValueError"
    except ValueError as ve:
        test_results['TEST 4: Missing vital column'] = f"PASSED (Caught: {ve})"
        print(f"  -> Success: Correctly caught: {ve}")
except Exception as e:
    test_results['TEST 4: Missing vital column'] = f"FAILED: {e}"

# TEST 5: SepsisLabel Included
print("\n[TEST 5] SepsisLabel Included...")
try:
    leak_data = sample_valid_6h.copy()
    leak_data['SepsisLabel'] = 1
    try:
        run_inference_6h(leak_data)
        test_results['TEST 5: SepsisLabel included'] = "FAILED: Target leakage not caught"
    except ValueError as ve:
        test_results['TEST 5: SepsisLabel included'] = f"PASSED (Caught: {ve})"
        print(f"  -> Success: Correctly caught: {ve}")
except Exception as e:
    test_results['TEST 5: SepsisLabel included'] = f"FAILED: {e}"

# TEST 6: Patient_ID Included
print("\n[TEST 6] Patient_ID Included...")
try:
    meta_data = sample_valid_6h.copy()
    meta_data['Patient_ID'] = 12345
    res6 = run_inference_6h(meta_data)
    assert res6['patient_id'] == 12345
    test_results['TEST 6: Patient_ID included'] = "PASSED"
    print(f"  -> Success: Isolated Patient ID {res6['patient_id']} as metadata without affecting features.")
except Exception as e:
    test_results['TEST 6: Patient_ID included'] = f"FAILED: {e}"

# TEST 7: Inf Values
print("\n[TEST 7] Inf Values...")
try:
    inf_data = sample_valid_6h.copy()
    inf_data.loc[1, 'HR'] = np.inf
    try:
        run_inference_6h(inf_data)
        test_results['TEST 7: Inf values'] = "FAILED: Infinite values not caught"
    except ValueError as ve:
        test_results['TEST 7: Inf values'] = f"PASSED (Caught: {ve})"
        print(f"  -> Success: Correctly caught: {ve}")
except Exception as e:
    test_results['TEST 7: Inf values'] = f"FAILED: {e}"

# TEST 8: Graph Dimensions
print("\n[TEST 8] Graph Dimensions...")
try:
    assert res1['graph']['nodes'] == 42
    assert res1['graph']['node_features'] == 11
    assert res1['graph']['undirected_edges'] == 161
    assert res1['graph']['directed_message_pairs'] == 322
    assert res1['graph']['temporal_relations'] == 70
    assert res1['graph']['cross_vital_relations'] == 252
    test_results['TEST 8: Graph dimensions'] = "PASSED"
    print("  -> Success: 42 nodes, 11 features, 161 undirected (322 directed pairs) verified.")
except Exception as e:
    test_results['TEST 8: Graph dimensions'] = f"FAILED: {e}"

# TEST 9: Deterministic Inference
print("\n[TEST 9] Deterministic Repeated Inference...")
try:
    res9_a = run_inference_6h(sample_valid_6h, explain=False)
    res9_b = run_inference_6h(sample_valid_6h, explain=False)
    diff = abs(res9_a['risk_probability'] - res9_b['risk_probability'])
    assert diff < 1e-7, f"Inference non-deterministic! Diff = {diff}"
    test_results['TEST 9: Deterministic repeated inference'] = "PASSED"
    print(f"  -> Success: Identical output across runs (diff = {diff:.2e})")
except Exception as e:
    test_results['TEST 9: Deterministic repeated inference'] = f"FAILED: {e}"

# TEST 10: Explainability Prediction Preservation
print("\n[TEST 10] Explainability Prediction Preservation...")
try:
    res10_no = run_inference_6h(sample_valid_6h, explain=False)
    res10_yes = run_inference_6h(sample_valid_6h, explain=True)
    diff = abs(res10_no['risk_probability'] - res10_yes['risk_probability'])
    assert diff < 1e-6, f"Prediction drift during explainability! Diff = {diff}"
    test_results['TEST 10: Explainability prediction preservation'] = "PASSED"
    print(f"  -> Success: Exact prediction preserved during attribution (diff = {diff:.2e})")
except Exception as e:
    test_results['TEST 10: Explainability prediction preservation'] = f"FAILED: {e}"

# TEST 11: No Future-Data Usage
print("\n[TEST 11] No Future-Data Usage...")
try:
    assert res1['prediction_horizon_hours'] == 6
    assert res1['lookback_hours'] == 6
    assert list(res1['temporal_attribution'].keys()) == [f"T-{11-t}h" for t in range(6)]
    test_results['TEST 11: No future-data usage'] = "PASSED"
    print("  -> Success: Strictly processes T-11h through T-6h with 6h advance lead time.")
except Exception as e:
    test_results['TEST 11: No future-data usage'] = f"FAILED: {e}"

# TEST 12: Checkpoint Loading
print("\n[TEST 12] Checkpoint Loading...")
try:
    engine = get_inference_engine_6h()
    assert engine.model is not None
    assert engine.train_stats is not None
    assert len(engine.train_stats['means']) == 7
    assert engine.threshold == 0.30
    test_results['TEST 12: Checkpoint loading'] = "PASSED"
    print(f"  -> Success: Checkpoint '{engine.checkpoint_path}' loaded with threshold {engine.threshold:.2f}")
except Exception as e:
    test_results['TEST 12: Checkpoint loading'] = f"FAILED: {e}"

print("\n" + "=" * 80)
print("TEST SUMMARY (ALL 12 TESTS):")
for name, status in test_results.items():
    print(f"  - {name:<45}: {status}")
print("=" * 80)
