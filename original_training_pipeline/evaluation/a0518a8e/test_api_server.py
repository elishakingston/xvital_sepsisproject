import sys
import os
import time
import json
import urllib.request
import urllib.parse
import urllib.error

# Start the uvicorn server in a subprocess or test FastAPI directly via TestClient
from fastapi.testclient import TestClient

PROJECT_ROOT = r"c:\Users\srikr\OneDrive\Desktop\project"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.main import app

print("=" * 80)
print("TESTING FASTAPI BACKEND AND REST ENDPOINTS FOR X-VITALGNN UI")
print("=" * 80)

client = TestClient(app)

# 1. Test GET /api/health
print("\n[1] Testing GET /api/health...")
res = client.get("/api/health")
assert res.status_code == 200, f"Health check failed: {res.status_code}"
health_data = res.json()
print("  -> Health Response:", health_data)
assert health_data["status"] == "healthy"
assert health_data["checkpoint_loaded"] is True

# 2. Test GET /api/model-info
print("\n[2] Testing GET /api/model-info...")
res = client.get("/api/model-info")
assert res.status_code == 200, f"Model info failed: {res.status_code}"
info_data = res.json()
print(f"  -> Model Name: {info_data['model_name']} | Threshold: {info_data['decision_threshold']}")
assert info_data["graph_nodes"] == 84
assert info_data["node_features"] == 11

# 3. Test GET /api/demo-data/high-risk and low-risk
print("\n[3] Testing GET /api/demo-data/high-risk and low-risk...")
res_high = client.get("/api/demo-data/high-risk")
assert res_high.status_code == 200
high_data = res_high.json()
assert len(high_data["observations"]) == 12
print(f"  -> High-risk demo loaded ({len(high_data['observations'])} rows). Patient ID: {high_data['patient_id']}")

res_low = client.get("/api/demo-data/low-risk")
assert res_low.status_code == 200
low_data = res_low.json()
assert len(low_data["observations"]) == 12
print(f"  -> Low-risk demo loaded ({len(low_data['observations'])} rows). Patient ID: {low_data['patient_id']}")

# 4. Test POST /api/predict (High Risk Demo)
print("\n[4] Testing POST /api/predict on High-Risk Demo Data...")
payload_high = {
    "patient_id": high_data["patient_id"],
    "observations": high_data["observations"],
    "explain": True
}
res_pred_high = client.post("/api/predict", json=payload_high)
assert res_pred_high.status_code == 200, f"Predict failed: {res_pred_high.text}"
pred_high = res_pred_high.json()
print(f"  -> Sepsis Risk Probability: {pred_high['risk_probability']*100:.2f}%")
print(f"  -> Risk Status:            {pred_high['risk_status']}")
print(f"  -> Risk Category:          {pred_high['risk_category']}")
print(f"  -> Top Influential Node:   {pred_high['top_nodes'][0]}")
assert pred_high["risk_status"] == "HIGH RISK"
assert "explainability" in pred_high

# 5. Test POST /api/predict (Low Risk Demo)
print("\n[5] Testing POST /api/predict on Low-Risk Demo Data...")
payload_low = {
    "patient_id": low_data["patient_id"],
    "observations": low_data["observations"],
    "explain": True
}
res_pred_low = client.post("/api/predict", json=payload_low)
assert res_pred_low.status_code == 200, f"Predict failed: {res_pred_low.text}"
pred_low = res_pred_low.json()
print(f"  -> Sepsis Risk Probability: {pred_low['risk_probability']*100:.2f}%")
print(f"  -> Risk Status:            {pred_low['risk_status']}")
print(f"  -> Risk Category:          {pred_low['risk_category']}")
assert pred_low["risk_status"] == "LOW RISK"

# 6. Test Input Validation Rejections
print("\n[6] Testing Validation Error Handling...")
# Test 6A: Wrong row count (8 rows)
bad_payload_rows = {
    "observations": high_data["observations"][:8],
    "explain": False
}
res_bad_rows = client.post("/api/predict", json=bad_payload_rows)
assert res_bad_rows.status_code == 422 or res_bad_rows.status_code == 400
print(f"  -> Correctly rejected 8 rows with status code {res_bad_rows.status_code}")

# 7. Test GET / (Serve Frontend HTML)
print("\n[7] Testing GET / (Frontend Delivery)...")
res_html = client.get("/")
assert res_html.status_code == 200
assert "X-VitalGNN" in res_html.text
print("  -> Frontend HTML served successfully.")

print("\n" + "=" * 80)
print("ALL BACKEND & API TESTS PASSED SUCCESSFULLY (100% OPERATIONAL)")
print("=" * 80)
