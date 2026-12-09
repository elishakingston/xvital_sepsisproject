import sys
import os
import pandas as pd
import numpy as np

PROJECT_ROOT = r"c:\Users\srikr\OneDrive\Desktop\project"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.inference import run_inference_6h

sample_6h = pd.DataFrame({
    'HR':    [102.0, 105.0, 110.0, 115.0, 120.0, 128.0],
    'O2Sat': [96.0,  95.0,  95.0,  94.0,  94.0,  93.0],
    'Temp':  [37.6,  37.8,  38.0,  38.2,  38.5,  38.9],
    'SBP':   [110.0, 108.0, 106.0, 104.0, 102.0, 98.0],
    'MAP':   [74.0,  72.0,  70.0,  68.0,  66.0,  62.0],
    'DBP':   [54.0,  52.0,  50.0,  48.0,  47.0,  45.0],
    'Resp':  [20.0,  22.0,  24.0,  26.0,  28.0,  32.0]
})

res = run_inference_6h(sample_6h, explain=True)
print("6-Hour Inference Test Result:")
print(f"  Risk Probability: {res['risk_probability']*100:.2f}%")
print(f"  Risk Status:      {res['risk_status']}")
print(f"  Threshold:        {res['decision_threshold']}")
print(f"  Graph Nodes:      {res['graph']['nodes']}")
print(f"  Top Node:         {res['top_nodes'][0]}")
print("SUCCESS: 6-Hour Inference Engine Operational!")
