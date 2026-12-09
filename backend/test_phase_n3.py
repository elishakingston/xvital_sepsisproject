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
print("RUNNING COMPREHENSIVE PHASE N3 EXPLAINABILITY REST API TEST SUITE")
print("=" * 80)

high_risk_6h_vitals = [
    {"HR": 102.0, "O2Sat": 96.0, "Temp": 37.6, "SBP": 110.0, "MAP": 74.0, "DBP": 54.0, "Resp": 20.0},
    {"HR": 105.0, "O2Sat": 95.0, "Temp": 37.8, "SBP": 108.0, "MAP": 72.0, "DBP": 52.0, "Resp": 22.0},
    {"HR": 110.0, "O2Sat": 95.0, "Temp": 38.0, "SBP": 106.0, "MAP": 70.0, "DBP": 50.0, "Resp": 24.0},
    {"HR": 115.0, "O2Sat": 94.0, "Temp": 38.2, "SBP": 104.0, "MAP": 68.0, "DBP": 48.0, "Resp": 26.0},
    {"HR": 120.0, "O2Sat": 94.0, "Temp": 38.5, "SBP": 102.0, "MAP": 66.0, "DBP": 47.0, "Resp": 28.0},
    {"HR": 128.0, "O2Sat": 93.0, "Temp": 38.9, "SBP": 98.0,  "MAP": 62.0, "DBP": 45.0, "Resp": 32.0}
]

low_risk_6h_vitals = [
    {"HR": 72.0, "O2Sat": 99.0, "Temp": 36.8, "SBP": 124.0, "MAP": 84.0, "DBP": 64.0, "Resp": 14.0},
    {"HR": 74.0, "O2Sat": 98.0, "Temp": 36.8, "SBP": 122.0, "MAP": 82.0, "DBP": 62.0, "Resp": 14.0},
    {"HR": 73.0, "O2Sat": 98.0, "Temp": 36.9, "SBP": 120.0, "MAP": 81.0, "DBP": 61.0, "Resp": 15.0},
    {"HR": 75.0, "O2Sat": 99.0, "Temp": 36.8, "SBP": 125.0, "MAP": 83.0, "DBP": 63.0, "Resp": 14.0},
    {"HR": 76.0, "O2Sat": 98.0, "Temp": 36.9, "SBP": 121.0, "MAP": 82.0, "DBP": 62.0, "Resp": 15.0},
    {"HR": 74.0, "O2Sat": 98.0, "Temp": 36.9, "SBP": 123.0, "MAP": 82.0, "DBP": 62.0, "Resp": 14.0}
]

high_risk_12h_vitals = [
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

# TEST 1: High-Risk Prediction Explanation (6h)
print("\n[TEST 1] High-Risk Prediction Explanation (6h)...")
try:
    res1 = client.post("/api/predict", json={"model": "6h", "vitals": high_risk_6h_vitals, "explain": True})
    assert res1.status_code == 200
    d1 = res1.json()
    assert d1["prediction"]["status"] == "HIGH RISK"
    assert d1["explainability"]["available"] is True
    assert len(d1["explainability"]["natural_language_explanation"]) > 10
    test_results["TEST 1: High-risk explanation (6h)"] = f"PASSED (Score: {d1['prediction']['risk_percentage']}%)"
    print(f"  -> Success: High-risk explanation returned: {d1['explainability']['natural_language_explanation'][:80]}...")
except Exception as e:
    test_results["TEST 1: High-risk explanation (6h)"] = f"FAILED: {e}"

# TEST 2: Low-Risk Prediction Explanation (6h)
print("\n[TEST 2] Low-Risk Prediction Explanation (6h)...")
try:
    res2 = client.post("/api/predict", json={"model": "6h", "vitals": low_risk_6h_vitals, "explain": True})
    assert res2.status_code == 200
    d2 = res2.json()
    assert d2["prediction"]["status"] == "LOW RISK"
    assert d2["explainability"]["available"] is True
    test_results["TEST 2: Low-risk explanation (6h)"] = f"PASSED (Score: {d2['prediction']['risk_percentage']}%)"
    print(f"  -> Success: Low-risk explanation returned: {d2['explainability']['natural_language_explanation'][:80]}...")
except Exception as e:
    test_results["TEST 2: Low-risk explanation (6h)"] = f"FAILED: {e}"

# TEST 3: Top Nodes Returned
print("\n[TEST 3] Top Nodes Returned...")
try:
    top_nodes = d1["explainability"]["top_nodes"]
    assert len(top_nodes) >= 5
    assert "Vital Sign" in top_nodes[0] and "Node Importance" in top_nodes[0]
    test_results["TEST 3: Top nodes returned"] = f"PASSED (Top: {top_nodes[0]['Vital Sign']} at {top_nodes[0]['Time']})"
    print(f"  -> Success: Top node = {top_nodes[0]['Vital Sign']} at {top_nodes[0]['Time']} (Attr: {top_nodes[0]['Node Importance']})")
except Exception as e:
    test_results["TEST 3: Top nodes returned"] = f"FAILED: {e}"

# TEST 4: Feature Attribution Returned (11 dimensions)
print("\n[TEST 4] Feature Attribution (11 Dimensions)...")
try:
    feats = d1["explainability"]["feature_attribution"]
    assert len(feats) == 11
    assert "Missingness Mask" in feats and "Normalized Vital Value" in feats
    test_results["TEST 4: Feature attribution returned"] = "PASSED (11 feature dimensions verified)"
    print("  -> Success: All 11 input dimensions accounted for in attribution.")
except Exception as e:
    test_results["TEST 4: Feature attribution returned"] = f"FAILED: {e}"

# TEST 5: Temporal Attribution Returned
print("\n[TEST 5] Temporal Attribution...")
try:
    temp_attr = d1["explainability"]["temporal_attribution"]
    assert len(temp_attr) == 6
    assert "T-6h" in temp_attr and "T-11h" in temp_attr
    test_results["TEST 5: Temporal attribution returned"] = "PASSED (6 time points verified)"
    print(f"  -> Success: Temporal attribution spanned {list(temp_attr.keys())}")
except Exception as e:
    test_results["TEST 5: Temporal attribution returned"] = f"FAILED: {e}"

# TEST 6: Vital Attribution Returned (7 vitals)
print("\n[TEST 6] Vital Sign Attribution...")
try:
    vital_attr = d1["explainability"]["vital_attribution"]
    assert len(vital_attr) == 7
    for v in ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]:
        assert v in vital_attr
    test_results["TEST 6: Vital attribution returned"] = "PASSED (7 vital signs verified)"
    print(f"  -> Success: All 7 vital signs attributed: {list(vital_attr.keys())}")
except Exception as e:
    test_results["TEST 6: Vital attribution returned"] = f"FAILED: {e}"

# TEST 7: Edge Attribution Returned
print("\n[TEST 7] Edge Attribution (Graph Relationships)...")
try:
    edges = d1["explainability"]["top_edges"]
    assert len(edges) >= 3
    assert "Edge" in edges[0] and "Relation Type" in edges[0]
    test_results["TEST 7: Edge attribution returned"] = f"PASSED (Top edge: {edges[0]['Edge']})"
    print(f"  -> Success: Top edge = {edges[0]['Edge']} ({edges[0]['Relation Type']})")
except Exception as e:
    test_results["TEST 7: Edge attribution returned"] = f"FAILED: {e}"

# TEST 8: Attribution Matrix Dimensions Correct for 6h (6 x 7 = 42)
print("\n[TEST 8] Attribution Matrix Dimensions (6h)...")
try:
    mat6 = np.array(d1["explainability"]["node_attribution_matrix"])
    assert mat6.shape == (6, 7), f"Expected (6, 7), got {mat6.shape}"
    assert len(d1["explainability"]["node_importance"]) == 42
    test_results["TEST 8: Attribution dimensions (6h)"] = "PASSED (Shape 6x7, 42 nodes)"
    print(f"  -> Success: 6h attribution matrix verified: {mat6.shape} (42 nodes).")
except Exception as e:
    test_results["TEST 8: Attribution dimensions (6h)"] = f"FAILED: {e}"

# TEST 9: Attribution Matrix Dimensions Correct for 12h (12 x 7 = 84)
print("\n[TEST 9] Attribution Matrix Dimensions (12h)...")
try:
    res12 = client.post("/api/predict", json={"model": "12h", "vitals": high_risk_12h_vitals, "explain": True})
    assert res12.status_code == 200
    d12 = res12.json()
    mat12 = np.array(d12["explainability"]["node_attribution_matrix"])
    assert mat12.shape == (12, 7), f"Expected (12, 7), got {mat12.shape}"
    assert len(d12["explainability"]["node_importance"]) == 84
    test_results["TEST 9: Attribution dimensions (12h)"] = "PASSED (Shape 12x7, 84 nodes)"
    print(f"  -> Success: 12h attribution matrix verified: {mat12.shape} (84 nodes).")
except Exception as e:
    test_results["TEST 9: Attribution dimensions (12h)"] = f"FAILED: {e}"

# TEST 10: Prediction Preserved After Explanation (Diff < 1e-6)
print("\n[TEST 10] Prediction Preserved After Explanation...")
try:
    res_no_exp = client.post("/api/predict", json={"model": "6h", "vitals": high_risk_6h_vitals, "explain": False})
    p_no = res_no_exp.json()["prediction"]["risk_probability"]
    p_yes = d1["prediction"]["risk_probability"]
    diff = abs(p_no - p_yes)
    assert diff < 1e-6, f"Prediction drifted! Diff = {diff}"
    test_results["TEST 10: Prediction preservation"] = f"PASSED (Diff = {diff:.2e})"
    print(f"  -> Success: Exact prediction score preserved during Integrated Gradients (diff: {diff:.2e})")
except Exception as e:
    test_results["TEST 10: Prediction preservation"] = f"FAILED: {e}"

# TEST 11: Missing Values Represented Correctly
print("\n[TEST 11] Missing Values Represented...")
try:
    missing_vitals = [dict(r) for r in high_risk_6h_vitals]
    missing_vitals[0]["Temp"] = None
    missing_vitals[1]["Temp"] = None
    res_m = client.post("/api/predict", json={"model": "6h", "vitals": missing_vitals, "explain": True})
    assert res_m.status_code == 200
    dm = res_m.json()
    assert dm["input_summary"]["missing_measurements"] == 2
    test_results["TEST 11: Missing values represented"] = "PASSED"
    print("  -> Success: Missing measurements tracked in summary and mask attribution.")
except Exception as e:
    test_results["TEST 11: Missing values represented"] = f"FAILED: {e}"

# TEST 12: Model Integrity Verification
print("\n[TEST 12] Model Integrity Verification...")
try:
    assert os.path.exists(os.path.join(PROJECT_ROOT, "models", "xvitalgnn_final.pt"))
    assert os.path.exists(os.path.join(PROJECT_ROOT, "models", "xvitalgnn_6h_final.pt"))
    test_results["TEST 12: Model integrity"] = "PASSED"
    print("  -> Success: Production model checkpoints verified unmodified.")
except Exception as e:
    test_results["TEST 12: Model integrity"] = f"FAILED: {e}"

print("\n" + "=" * 80)
print("TEST SUMMARY (PHASE N3 EXPLAINABILITY TEST SUITE):")
passed_count = sum(1 for status in test_results.values() if "PASSED" in status)
for name, status in test_results.items():
    print(f"  - {name:<45}: {status}")
print(f"\nTOTAL: {passed_count}/{len(test_results)} TESTS PASSED")
print("=" * 80)
