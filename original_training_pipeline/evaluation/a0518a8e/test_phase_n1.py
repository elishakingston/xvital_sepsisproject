import sys
import os
import json
from fastapi.testclient import TestClient

PROJECT_ROOT = r"c:\Users\srikr\OneDrive\Desktop\project"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.main import app

print("=" * 80)
print("RUNNING PHASE N1 UI FOUNDATION AND BACKEND INTEGRATION TEST SUITE")
print("=" * 80)

client = TestClient(app)

# 1. Health check
print("\n[1] Testing GET /api/health...")
res = client.get("/api/health")
assert res.status_code == 200
data = res.json()
print("  -> Health Response:", data)
assert data["decision_threshold_12h"] == 0.36
assert data["decision_threshold_6h"] == 0.30

# 2. Model info for 12h and 6h
print("\n[2] Testing GET /api/model-info for 12h & 6h...")
res_12h = client.get("/api/model-info?mode=12h")
assert res_12h.status_code == 200
info_12h = res_12h.json()
assert info_12h["graph_nodes"] == 84
assert info_12h["decision_threshold"] == 0.36
print("  -> 12h Model Info: 84 nodes, threshold 0.36 verified.")

res_6h = client.get("/api/model-info?mode=6h")
assert res_6h.status_code == 200
info_6h = res_6h.json()
assert info_6h["graph_nodes"] == 42
assert info_6h["decision_threshold"] == 0.30
print("  -> 6h Model Info: 42 nodes, threshold 0.30 verified.")

# 3. Predict on 12-hour data
print("\n[3] Testing POST /api/predict (12-Hour Input)...")
res_demo = client.get("/api/demo-data/high-risk")
demo_12h = res_demo.json()["observations"]
payload_12h = {
    "patient_id": 10842,
    "observations": demo_12h,
    "explain": False
}
res_p12 = client.post("/api/predict", json=payload_12h)
assert res_p12.status_code == 200
pred_12 = res_p12.json()
print(f"  -> 12h Prediction: Prob = {pred_12['risk_probability']*100:.2f}%, Status = {pred_12['risk_status']}, Nodes = {pred_12['graph']['nodes']}")
assert pred_12['graph']['nodes'] == 84

# 4. Predict on 6-hour data
print("\n[4] Testing POST /api/predict (6-Hour Input)...")
demo_6h = demo_12h[-6:]
payload_6h = {
    "patient_id": 10842,
    "observations": demo_6h,
    "explain": False
}
res_p6 = client.post("/api/predict", json=payload_6h)
assert res_p6.status_code == 200
pred_6 = res_p6.json()
print(f"  -> 6h Prediction:  Prob = {pred_6['risk_probability']*100:.2f}%, Status = {pred_6['risk_status']}, Nodes = {pred_6['graph']['nodes']}")
assert pred_6['graph']['nodes'] == 42

# 5. Frontend HTML & CSS Verification
print("\n[5] Testing Frontend UI Foundation Delivery...")
res_index = client.get("/")
assert res_index.status_code == 200
html = res_index.text
assert "X-VitalGNN" in html
assert "btn-mode-12h" in html
assert "btn-mode-6h" in html
assert "prediction-placeholder" in html
assert "No Prediction Yet" in html
assert "Research & Decision-Support Prototype" in html
print("  -> UI Foundation HTML served with all required Phase N1 components.")

print("\n" + "=" * 80)
print("PHASE N1 FOUNDATION TEST SUITE: ALL TESTS PASSED")
print("=" * 80)
