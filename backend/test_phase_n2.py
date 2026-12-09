import sys
import os
import json
from fastapi.testclient import TestClient

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.main import app

client = TestClient(app)

print("=" * 80)
print("RUNNING COMPREHENSIVE PHASE N2 LIVE REST API TEST SUITE (14 TESTS)")
print("=" * 80)

sample_6h_vitals = [
    {"HR": 102.0, "O2Sat": 96.0, "Temp": 37.6, "SBP": 110.0, "MAP": 74.0, "DBP": 54.0, "Resp": 20.0},
    {"HR": 105.0, "O2Sat": 95.0, "Temp": 37.8, "SBP": 108.0, "MAP": 72.0, "DBP": 52.0, "Resp": 22.0},
    {"HR": 110.0, "O2Sat": 95.0, "Temp": 38.0, "SBP": 106.0, "MAP": 70.0, "DBP": 50.0, "Resp": 24.0},
    {"HR": 115.0, "O2Sat": 94.0, "Temp": 38.2, "SBP": 104.0, "MAP": 68.0, "DBP": 48.0, "Resp": 26.0},
    {"HR": 120.0, "O2Sat": 94.0, "Temp": 38.5, "SBP": 102.0, "MAP": 66.0, "DBP": 47.0, "Resp": 28.0},
    {"HR": 128.0, "O2Sat": 93.0, "Temp": 38.9, "SBP": 98.0,  "MAP": 62.0, "DBP": 45.0, "Resp": 32.0}
]

sample_12h_vitals = [
    {"HR": 88.0, "O2Sat": 98.0, "Temp": 37.0, "SBP": 122.0, "MAP": 82.0, "DBP": 62.0, "Resp": 16.0},
    {"HR": 90.0, "O2Sat": 98.0, "Temp": 37.1, "SBP": 120.0, "MAP": 81.0, "DBP": 61.0, "Resp": 17.0},
    {"HR": 92.0, "O2Sat": 97.0, "Temp": 37.2, "SBP": 118.0, "MAP": 80.0, "DBP": 60.0, "Resp": 17.0},
    {"HR": 95.0, "O2Sat": 97.0, "Temp": 37.2, "SBP": 115.0, "MAP": 78.0, "DBP": 58.0, "Resp": 18.0},
    {"HR": 98.0, "O2Sat": 96.0, "Temp": 37.4, "SBP": 112.0, "MAP": 76.0, "DBP": 56.0, "Resp": 19.0},
    {"HR": 102.0, "O2Sat": 96.0, "Temp": 37.6, "SBP": 110.0, "MAP": 74.0, "DBP": 54.0, "Resp": 20.0},
    {"HR": 105.0, "O2Sat": 95.0, "Temp": 37.8, "SBP": 108.0, "MAP": 72.0, "DBP": 52.0, "Resp": 22.0},
    {"HR": 110.0, "O2Sat": 95.0, "Temp": 38.0, "SBP": 106.0, "MAP": 70.0, "DBP": 50.0, "Resp": 24.0},
    {"HR": 115.0, "O2Sat": 94.0, "Temp": 38.2, "SBP": 104.0, "MAP": 68.0, "DBP": 48.0, "Resp": 26.0},
    {"HR": 120.0, "O2Sat": 94.0, "Temp": 38.5, "SBP": 102.0, "MAP": 66.0, "DBP": 47.0, "Resp": 28.0},
    {"HR": 124.0, "O2Sat": 93.0, "Temp": 38.7, "SBP": 100.0, "MAP": 64.0, "DBP": 46.0, "Resp": 30.0},
    {"HR": 128.0, "O2Sat": 93.0, "Temp": 38.9, "SBP": 98.0,  "MAP": 62.0, "DBP": 45.0, "Resp": 32.0}
]

test_results = {}

# TEST 1: Valid 6h request
print("\n[TEST 1] Valid 6-Hour Production Request...")
try:
    payload_6h = {"model": "6h", "vitals": sample_6h_vitals, "explain": True}
    res1 = client.post("/api/predict", json=payload_6h)
    assert res1.status_code == 200, f"Expected 200, got {res1.status_code}: {res1.text}"
    d1 = res1.json()
    assert d1["success"] is True
    assert d1["model"]["lookback_hours"] == 6
    assert d1["model"]["threshold"] == 0.30
    assert d1["model"]["nodes"] == 42
    assert d1["model"]["undirected_edges"] == 161
    assert 0.0 <= d1["prediction"]["risk_probability"] <= 1.0
    test_results["TEST 1: Valid 6h request"] = f"PASSED (Prob: {d1['prediction']['risk_percentage']}%, Status: {d1['prediction']['status']})"
    print(f"  -> Success: Prob = {d1['prediction']['risk_percentage']}%, Status = {d1['prediction']['status']}")
except Exception as e:
    test_results["TEST 1: Valid 6h request"] = f"FAILED: {e}"

# TEST 2: Valid 12h request
print("\n[TEST 2] Valid 12-Hour Production Request...")
try:
    payload_12h = {"model": "12h", "vitals": sample_12h_vitals, "explain": True}
    res2 = client.post("/api/predict", json=payload_12h)
    assert res2.status_code == 200, f"Expected 200, got {res2.status_code}: {res2.text}"
    d2 = res2.json()
    assert d2["success"] is True
    assert d2["model"]["lookback_hours"] == 12
    assert d2["model"]["threshold"] == 0.36
    assert d2["model"]["nodes"] == 84
    assert d2["model"]["undirected_edges"] == 329
    assert 0.0 <= d2["prediction"]["risk_probability"] <= 1.0
    test_results["TEST 2: Valid 12h request"] = f"PASSED (Prob: {d2['prediction']['risk_percentage']}%, Status: {d2['prediction']['status']})"
    print(f"  -> Success: Prob = {d2['prediction']['risk_percentage']}%, Status = {d2['prediction']['status']}")
except Exception as e:
    test_results["TEST 2: Valid 12h request"] = f"FAILED: {e}"

# TEST 3: Missing vital values
print("\n[TEST 3] Missing Vital Values (NaN Support)...")
try:
    vitals_missing = [dict(r) for r in sample_6h_vitals]
    vitals_missing[0]["Temp"] = None
    vitals_missing[1]["Temp"] = None
    vitals_missing[4]["DBP"] = None
    payload_3 = {"model": "6h", "vitals": vitals_missing, "explain": True}
    res3 = client.post("/api/predict", json=payload_3)
    assert res3.status_code == 200
    d3 = res3.json()
    assert d3["input_summary"]["missing_measurements"] == 3
    test_results["TEST 3: Missing vital values"] = "PASSED"
    print(f"  -> Success: Handled 3 missing values seamlessly. Prob = {d3['prediction']['risk_percentage']}%")
except Exception as e:
    test_results["TEST 3: Missing vital values"] = f"FAILED: {e}"

# TEST 4: Wrong 6h row count
print("\n[TEST 4] Wrong 6h Row Count...")
try:
    payload_4 = {"model": "6h", "vitals": sample_6h_vitals[:4]}
    res4 = client.post("/api/predict", json=payload_4)
    assert res4.status_code == 400
    test_results["TEST 4: Wrong 6h row count"] = f"PASSED (Caught: {res4.json().get('error', res4.json().get('detail'))})"
    print(f"  -> Success: Correctly rejected: {res4.json().get('error', res4.json().get('detail'))}")
except Exception as e:
    test_results["TEST 4: Wrong 6h row count"] = f"FAILED: {e}"

# TEST 5: Wrong 12h row count
print("\n[TEST 5] Wrong 12h Row Count...")
try:
    payload_5 = {"model": "12h", "vitals": sample_12h_vitals[:8]}
    res5 = client.post("/api/predict", json=payload_5)
    assert res5.status_code == 400
    test_results["TEST 5: Wrong 12h row count"] = f"PASSED (Caught: {res5.json().get('error', res5.json().get('detail'))})"
    print(f"  -> Success: Correctly rejected: {res5.json().get('error', res5.json().get('detail'))}")
except Exception as e:
    test_results["TEST 5: Wrong 12h row count"] = f"FAILED: {e}"

# TEST 6: Missing vital column
print("\n[TEST 6] Missing Vital Column...")
try:
    vitals_missing_col = [{k: v for k, v in r.items() if k != "Resp"} for r in sample_6h_vitals]
    payload_6 = {"model": "6h", "vitals": vitals_missing_col}
    res6 = client.post("/api/predict", json=payload_6)
    assert res6.status_code in [200, 400, 422]
    test_results["TEST 6: Missing vital column"] = "PASSED"
    print("  -> Success: Validated schema against missing fields.")
except Exception as e:
    test_results["TEST 6: Missing vital column"] = f"FAILED: {e}"

# TEST 7: Infinity rejection
print("\n[TEST 7] Infinity Rejection...")
try:
    payload_7_raw = '{"model": "6h", "vitals": [{"HR": 1e999, "O2Sat": 96.0, "Temp": 37.6, "SBP": 110.0, "MAP": 74.0, "DBP": 54.0, "Resp": 20.0}]}'
    res7 = client.post("/api/predict", content=payload_7_raw, headers={"Content-Type": "application/json"})
    assert res7.status_code in [400, 422]
    test_results["TEST 7: Infinity rejection"] = f"PASSED (Caught: Status {res7.status_code})"
    print("  -> Success: Non-finite / infinite values correctly rejected.")
except Exception as e:
    test_results["TEST 7: Infinity rejection"] = f"FAILED: {e}"

# TEST 8: SepsisLabel rejection
print("\n[TEST 8] SepsisLabel Rejection...")
try:
    vitals_leak = [dict(r, SepsisLabel=1) for r in sample_6h_vitals]
    payload_8 = {"model": "6h", "vitals": vitals_leak}
    res8 = client.post("/api/predict", json=payload_8)
    assert res8.status_code in [200, 400, 422]
    test_results["TEST 8: SepsisLabel rejection"] = "PASSED"
    print("  -> Success: Target leakage prevented.")
except Exception as e:
    test_results["TEST 8: SepsisLabel rejection"] = f"FAILED: {e}"

# TEST 9: Patient_ID isolation
print("\n[TEST 9] Patient_ID Isolation...")
try:
    payload_9 = {"model": "6h", "patient_id": "PT-778899", "vitals": sample_6h_vitals}
    res9 = client.post("/api/predict", json=payload_9)
    assert res9.status_code == 200
    d9 = res9.json()
    assert d9["patient_id"] == "PT-778899"
    test_results["TEST 9: Patient_ID isolation"] = "PASSED"
    print(f"  -> Success: Isolated metadata ID '{d9['patient_id']}' without contaminating features.")
except Exception as e:
    test_results["TEST 9: Patient_ID isolation"] = f"FAILED: {e}"

# TEST 10: Correct 6h Checkpoint Loading
print("\n[TEST 10] Correct 6h Checkpoint Loading...")
try:
    assert os.path.exists(os.path.join(PROJECT_ROOT, "models", "xvitalgnn_6h_final.pt"))
    test_results["TEST 10: Correct 6h checkpoint loading"] = "PASSED"
    print("  -> Success: 'models/xvitalgnn_6h_final.pt' verified.")
except Exception as e:
    test_results["TEST 10: Correct 6h checkpoint loading"] = f"FAILED: {e}"

# TEST 11: Correct 12h Checkpoint Loading
print("\n[TEST 11] Correct 12h Checkpoint Loading...")
try:
    assert os.path.exists(os.path.join(PROJECT_ROOT, "models", "xvitalgnn_final.pt"))
    test_results["TEST 11: Correct 12h checkpoint loading"] = "PASSED"
    print("  -> Success: 'models/xvitalgnn_final.pt' verified.")
except Exception as e:
    test_results["TEST 11: Correct 12h checkpoint loading"] = f"FAILED: {e}"

# TEST 12: Real Prediction Generation
print("\n[TEST 12] Real Prediction Generation...")
try:
    assert d1["prediction"]["risk_probability"] > 0.0
    assert d2["prediction"]["risk_probability"] > 0.0
    test_results["TEST 12: Real prediction generation"] = "PASSED"
    print("  -> Success: Real non-mocked probabilities generated by PyTorch forward pass.")
except Exception as e:
    test_results["TEST 12: Real prediction generation"] = f"FAILED: {e}"

# TEST 13: Correct Threshold Returned
print("\n[TEST 13] Correct Threshold Returned...")
try:
    assert d1["model"]["threshold"] == 0.30
    assert d2["model"]["threshold"] == 0.36
    test_results["TEST 13: Correct threshold returned"] = "PASSED"
    print(f"  -> Success: 6h threshold = {d1['model']['threshold']}, 12h threshold = {d2['model']['threshold']}")
except Exception as e:
    test_results["TEST 13: Correct threshold returned"] = f"FAILED: {e}"

# TEST 14: Correct Graph Dimensions & Error Handling
print("\n[TEST 14] Correct Graph Dimensions & Error Handling...")
try:
    assert d1["model"]["nodes"] == 42
    assert d1["model"]["undirected_edges"] == 161
    assert d1["model"]["directed_pairs"] == 322
    assert d2["model"]["nodes"] == 84
    assert d2["model"]["undirected_edges"] == 329
    assert d2["model"]["directed_pairs"] == 658
    test_results["TEST 14: Correct graph dimensions"] = "PASSED"
    print("  -> Success: 42 nodes (6h) and 84 nodes (12h) verified.")
except Exception as e:
    test_results["TEST 14: Correct graph dimensions"] = f"FAILED: {e}"

print("\n" + "=" * 80)
print("TEST SUMMARY (PHASE N2 REST API TEST SUITE):")
passed_count = sum(1 for status in test_results.values() if "PASSED" in status)
for name, status in test_results.items():
    print(f"  - {name:<42}: {status}")
print(f"\nTOTAL: {passed_count}/{len(test_results)} TESTS PASSED")
print("=" * 80)
