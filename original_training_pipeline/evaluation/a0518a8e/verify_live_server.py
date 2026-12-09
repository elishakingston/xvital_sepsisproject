import urllib.request
import urllib.parse
import json
import time

print("=" * 80)
print("VERIFYING LIVE RUNNING FASTAPI HTTP SERVER ON http://127.0.0.1:8000")
print("=" * 80)

# 1. Health check
req = urllib.request.Request("http://127.0.0.1:8000/api/health")
with urllib.request.urlopen(req) as response:
    health = json.loads(response.read().decode('utf-8'))
    print("[1] Live Health Endpoint: PASSED ->", health)

# 2. Get High-Risk Demo Data
req = urllib.request.Request("http://127.0.0.1:8000/api/demo-data/high-risk")
with urllib.request.urlopen(req) as response:
    demo_high = json.loads(response.read().decode('utf-8'))
    print(f"[2] Live Demo Data Endpoint: PASSED -> Loaded {len(demo_high['observations'])} rows for Patient ID {demo_high['patient_id']}")

# 3. Predict Endpoint
post_data = json.dumps({
    "patient_id": demo_high["patient_id"],
    "observations": demo_high["observations"],
    "explain": True
}).encode('utf-8')

req = urllib.request.Request("http://127.0.0.1:8000/api/predict", data=post_data, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req) as response:
    pred_res = json.loads(response.read().decode('utf-8'))
    print(f"[3] Live Predict Endpoint: PASSED -> Sepsis Risk = {pred_res['risk_probability']*100:.2f}%, Status = {pred_res['risk_status']}")
    print(f"    Top Contributing Node: {pred_res['top_nodes'][0]}")

# 4. Check Frontend HTML & Static Assets
req = urllib.request.Request("http://127.0.0.1:8000/")
with urllib.request.urlopen(req) as response:
    html_content = response.read().decode('utf-8')
    assert "X-VitalGNN" in html_content
    print("[4] Live Index HTML Delivery: PASSED (Length:", len(html_content), "bytes)")

req = urllib.request.Request("http://127.0.0.1:8000/static/style.css")
with urllib.request.urlopen(req) as response:
    css_content = response.read().decode('utf-8')
    assert "--bg-primary" in css_content
    print("[5] Live CSS Delivery: PASSED (Length:", len(css_content), "bytes)")

req = urllib.request.Request("http://127.0.0.1:8000/static/app.js")
with urllib.request.urlopen(req) as response:
    js_content = response.read().decode('utf-8')
    assert "render84NodeLattice" in js_content
    print("[6] Live JavaScript Delivery: PASSED (Length:", len(js_content), "bytes)")

print("\n" + "=" * 80)
print("LIVE HTTP SERVER FULLY VERIFIED AND OPERATIONAL")
print("=" * 80)
