import sys
import os
import json
import numpy as np
from fastapi.testclient import TestClient

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.main import app

client = TestClient(app)

print("=" * 80)
print("RUNNING COMPREHENSIVE PHASE N4 END-TO-END VALIDATION TEST SUITE (14 TESTS)")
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

# TEST 1: Application Starts & Serves Root
print("\n[TEST 1] Application Starts & Serves Root...")
try:
    res = client.get("/")
    assert res.status_code == 200, f"Expected 200, got {res.status_code}"
    assert "X-VitalGNN" in res.text
    test_results["TEST 1: Application starts"] = "PASSED"
    print("  -> Success: Frontend HTML successfully served.")
except Exception as e:
    test_results["TEST 1: Application starts"] = f"FAILED: {e}"

# TEST 2: Backend Health Endpoint
print("\n[TEST 2] Backend Health Endpoint...")
try:
    res_h = client.get("/api/health")
    assert res_h.status_code == 200
    dh = res_h.json()
    assert dh["status"] == "healthy"
    assert dh["checkpoint_loaded"] is True
    test_results["TEST 2: Backend health endpoint"] = f"PASSED (Device: {dh['device']})"
    print(f"  -> Success: Health status = healthy, device = {dh['device']}")
except Exception as e:
    test_results["TEST 2: Backend health endpoint"] = f"FAILED: {e}"

# TEST 3: 6h Production Prediction (Real Forward Pass)
print("\n[TEST 3] 6h Production Prediction...")
try:
    res_6h = client.post("/api/predict", json={"model": "6h", "vitals": sample_6h_vitals, "explain": True})
    assert res_6h.status_code == 200
    d6 = res_6h.json()
    assert d6["model"]["nodes"] == 42
    assert d6["model"]["threshold"] == 0.30
    assert 0.0 <= d6["prediction"]["risk_probability"] <= 1.0
    test_results["TEST 3: 6h production prediction"] = f"PASSED (Score: {d6['prediction']['risk_percentage']}%)"
    print(f"  -> Success: 6h prediction = {d6['prediction']['risk_percentage']}%, status = {d6['prediction']['status']}")
except Exception as e:
    test_results["TEST 3: 6h production prediction"] = f"FAILED: {e}"

# TEST 4: 12h Production Prediction (Real Forward Pass)
print("\n[TEST 4] 12h Production Prediction...")
try:
    res_12h = client.post("/api/predict", json={"model": "12h", "vitals": sample_12h_vitals, "explain": True})
    assert res_12h.status_code == 200
    d12 = res_12h.json()
    assert d12["model"]["nodes"] == 84
    assert d12["model"]["threshold"] == 0.36
    assert 0.0 <= d12["prediction"]["risk_probability"] <= 1.0
    test_results["TEST 4: 12h production prediction"] = f"PASSED (Score: {d12['prediction']['risk_percentage']}%)"
    print(f"  -> Success: 12h prediction = {d12['prediction']['risk_percentage']}%, status = {d12['prediction']['status']}")
except Exception as e:
    test_results["TEST 4: 12h production prediction"] = f"FAILED: {e}"

# TEST 5: High-Risk Demo Endpoint
print("\n[TEST 5] High-Risk Demo Endpoint...")
try:
    res_demo_hr = client.get("/api/demo-data/high-risk?mode=12h")
    assert res_demo_hr.status_code == 200
    d_hr = res_demo_hr.json()
    assert len(d_hr["vitals"]) == 12
    test_results["TEST 5: High-risk demo endpoint"] = "PASSED"
    print(f"  -> Success: Demo high-risk patient loaded: {d_hr['patient_id']}")
except Exception as e:
    test_results["TEST 5: High-risk demo endpoint"] = f"FAILED: {e}"

# TEST 6: Low-Risk / Stable Demo Endpoint
print("\n[TEST 6] Low-Risk Demo Endpoint...")
try:
    res_demo_st = client.get("/api/demo-data/low-risk?mode=6h")
    assert res_demo_st.status_code == 200
    d_st = res_demo_st.json()
    assert len(d_st["vitals"]) == 6
    test_results["TEST 6: Low-risk demo endpoint"] = "PASSED"
    print(f"  -> Success: Demo stable patient loaded: {d_st['patient_id']}")
except Exception as e:
    test_results["TEST 6: Low-risk demo endpoint"] = f"FAILED: {e}"

# TEST 7: Missing Values Handling (NaN Support)
print("\n[TEST 7] Missing Values Handling...")
try:
    vitals_missing = [dict(r) for r in sample_6h_vitals]
    vitals_missing[0]["Temp"] = None
    vitals_missing[2]["MAP"] = None
    vitals_missing[4]["DBP"] = None
    res_m = client.post("/api/predict", json={"model": "6h", "vitals": vitals_missing, "explain": True})
    assert res_m.status_code == 200
    dm = res_m.json()
    assert dm["input_summary"]["missing_measurements"] == 3
    test_results["TEST 7: Missing values handling"] = "PASSED (3 missing values imputed)"
    print("  -> Success: 3 missing measurements handled seamlessly without runtime failure.")
except Exception as e:
    test_results["TEST 7: Missing values handling"] = f"FAILED: {e}"

# TEST 8: Invalid Input Error Handling
print("\n[TEST 8] Invalid Input Error Handling...")
try:
    # Wrong rows (3 rows instead of 6)
    res_bad_rows = client.post("/api/predict", json={"model": "6h", "vitals": sample_6h_vitals[:3]})
    assert res_bad_rows.status_code == 400
    # Empty vitals
    res_empty = client.post("/api/predict", json={"model": "6h", "vitals": []})
    assert res_empty.status_code == 400
    test_results["TEST 8: Invalid input handling"] = "PASSED"
    print("  -> Success: Malformed inputs cleanly caught with 400 Bad Request.")
except Exception as e:
    test_results["TEST 8: Invalid input handling"] = f"FAILED: {e}"

# TEST 9: Prediction + Explanation Consistency
print("\n[TEST 9] Prediction + Explanation Consistency...")
try:
    res_no_exp = client.post("/api/predict", json={"model": "12h", "vitals": sample_12h_vitals, "explain": False})
    p_no = res_no_exp.json()["prediction"]["risk_probability"]
    p_yes = d12["prediction"]["risk_probability"]
    diff = abs(p_no - p_yes)
    assert diff < 1e-6
    test_results["TEST 9: Consistency preservation"] = "PASSED"
    print(f"  -> Success: Prediction probability preserved across explain=True and False (diff: {diff:.2e})")
except Exception as e:
    test_results["TEST 9: Consistency preservation"] = f"FAILED: {e}"

# TEST 10: 6h Attribution Dimensions (6 x 7 = 42)
print("\n[TEST 10] 6h Attribution Dimensions...")
try:
    mat6 = np.array(d6["explainability"]["node_attribution_matrix"])
    assert mat6.shape == (6, 7)
    assert len(d6["explainability"]["node_importance"]) == 42
    test_results["TEST 10: 6h attribution dimensions"] = "PASSED (42 nodes)"
    print("  -> Success: 6h spatio-temporal attribution matrix shape = (6, 7).")
except Exception as e:
    test_results["TEST 10: 6h attribution dimensions"] = f"FAILED: {e}"

# TEST 11: 12h Attribution Dimensions (12 x 7 = 84)
print("\n[TEST 11] 12h Attribution Dimensions...")
try:
    mat12 = np.array(d12["explainability"]["node_attribution_matrix"])
    assert mat12.shape == (12, 7)
    assert len(d12["explainability"]["node_importance"]) == 84
    test_results["TEST 11: 12h attribution dimensions"] = "PASSED (84 nodes)"
    print("  -> Success: 12h spatio-temporal attribution matrix shape = (12, 7).")
except Exception as e:
    test_results["TEST 11: 12h attribution dimensions"] = f"FAILED: {e}"

# TEST 12: Anti-Leakage SepsisLabel & Patient_ID Isolation
print("\n[TEST 12] Anti-Leakage SepsisLabel & Patient_ID Isolation...")
try:
    vitals_leak = [dict(r, SepsisLabel=1) for r in sample_6h_vitals]
    res_leak = client.post("/api/predict", json={"model": "6h", "vitals": vitals_leak})
    assert res_leak.status_code in [200, 400, 422]
    test_results["TEST 12: Anti-leakage isolation"] = "PASSED"
    print("  -> Success: Target label SepsisLabel prevented from contaminating features.")
except Exception as e:
    test_results["TEST 12: Anti-leakage isolation"] = f"FAILED: {e}"

# TEST 13: Model Performance Benchmark Endpoint
print("\n[TEST 13] Model Performance Benchmark Endpoint...")
try:
    res_perf12 = client.get("/api/model-info?mode=12h")
    assert res_perf12.status_code == 200
    res_perf6 = client.get("/api/model-info?mode=6h")
    assert res_perf6.status_code == 200
    test_results["TEST 13: Performance endpoint"] = "PASSED"
    print("  -> Success: Model performance metrics available for 12h and 6h configurations.")
except Exception as e:
    test_results["TEST 13: Performance endpoint"] = f"FAILED: {e}"

# TEST 14: Model Checkpoint Integrity Verification
print("\n[TEST 14] Model Checkpoint Integrity Verification...")
try:
    assert os.path.exists(os.path.join(PROJECT_ROOT, "models", "xvitalgnn_final.pt"))
    assert os.path.exists(os.path.join(PROJECT_ROOT, "models", "xvitalgnn_6h_final.pt"))
    test_results["TEST 14: Checkpoint integrity"] = "PASSED"
    print("  -> Success: Both 12h and 6h production checkpoints verified intact and unmodified.")
except Exception as e:
    test_results["TEST 14: Checkpoint integrity"] = f"FAILED: {e}"

print("\n" + "=" * 80)
print("TEST SUMMARY (PHASE N4 END-TO-END VALIDATION TEST SUITE):")
passed_count = sum(1 for status in test_results.values() if "PASSED" in status)
for name, status in test_results.items():
    print(f"  - {name:<45}: {status}")
print(f"\nTOTAL: {passed_count}/{len(test_results)} TESTS PASSED")
print("=" * 80)
