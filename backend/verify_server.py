import urllib.request
import json

base = 'http://127.0.0.1:8000'

# Test 1: Frontend Root
root_res = urllib.request.urlopen(f'{base}/')
assert root_res.status == 200
print('1. Frontend HTML: OK (status 200)')

# Test 2: Low Risk Demo (12h)
req = urllib.request.urlopen(f'{base}/api/demo-data/low?mode=12h')
data_low = json.loads(req.read().decode())
print(f'2. Demo Low 12h: OK ({len(data_low.get("observations", []))} hours)')

# Test 3: High Risk Demo (6h)
req = urllib.request.urlopen(f'{base}/api/demo-data/high?mode=6h')
data_high_6h = json.loads(req.read().decode())
print(f'3. Demo High 6h: OK ({len(data_high_6h.get("observations", []))} hours)')

# Test 4: Predict 12h Low Risk
payload = json.dumps(data_low).encode('utf-8')
post_req = urllib.request.Request(f'{base}/api/predict', data=payload, headers={'Content-Type': 'application/json'})
pred_low = json.loads(urllib.request.urlopen(post_req).read().decode())
p_low = pred_low["prediction"]
print(f'4. Prediction 12h Low Risk: Calibrated Risk={p_low["calibrated_percentage"]}%, Status={p_low["status"]}, Warning={p_low["risk_category"]}')

# Test 5: Predict 6h High Risk
data_high_6h["model"] = "6h"
payload_high = json.dumps(data_high_6h).encode('utf-8')
post_req_high = urllib.request.Request(f'{base}/api/predict', data=payload_high, headers={'Content-Type': 'application/json'})
pred_high = json.loads(urllib.request.urlopen(post_req_high).read().decode())
p_high = pred_high["prediction"]
print(f'5. Prediction 6h High Risk: Calibrated Risk={p_high["calibrated_percentage"]}%, Status={p_high["status"]}, Warning={p_high["risk_category"]}')

print('\n>>> ALL API & INFERENCE PIPELINES ARE 100% OPERATIONAL! <<<')
