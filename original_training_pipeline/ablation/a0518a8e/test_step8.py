import os
import sys
import copy
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import RGCNConv, global_mean_pool, global_max_pool

# Set seeds
np.random.seed(42)
torch.manual_seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

VITAL_SIGNS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
LOOKBACK_HOURS = 6
PREDICTION_HORIZON = 6
TIME_LABELS = ["T-11h", "T-10h", "T-9h", "T-8h", "T-7h", "T-6h"]
NUM_VITALS = len(VITAL_SIGNS)
NUM_NODES = LOOKBACK_HOURS * NUM_VITALS

# Graph topology builder
def build_graph_topology():
    edge_list = []
    edge_types = []
    for v in range(NUM_VITALS):
        for t in range(LOOKBACK_HOURS - 1):
            u = t * NUM_VITALS + v
            w = (t + 1) * NUM_VITALS + v
            edge_list.extend([[u, w], [w, u]])
            edge_types.extend([0, 0])
    for t in range(LOOKBACK_HOURS):
        for v1 in range(NUM_VITALS):
            for v2 in range(v1 + 1, NUM_VITALS):
                u = t * NUM_VITALS + v1
                w = t * NUM_VITALS + v2
                edge_list.extend([[u, w], [w, u]])
                edge_types.extend([1, 1])
    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    edge_type = torch.tensor(edge_types, dtype=torch.long)
    return edge_index, edge_type

STATIC_EDGE_INDEX, STATIC_EDGE_TYPE = build_graph_topology()

# Synthetic demonstration inputs
# Example A: High-Risk Deterioration (Tachycardia, Hypotension, Tachypnea)
demo_high_risk = pd.DataFrame({
    'HR':    [88.0, 95.0, 102.0, 110.0, 118.0, 126.0],
    'O2Sat': [98.0, 97.0, 96.0,  94.0,  93.0,  92.0],
    'Temp':  [37.0, 37.3, 37.8,  38.4,  38.9,  39.2],
    'SBP':   [125.0, 118.0, 110.0, 102.0, 95.0, 88.0],
    'MAP':   [85.0, 80.0, 74.0, 68.0, 62.0, 56.0],
    'DBP':   [65.0, 60.0, 56.0, 52.0, 48.0, 42.0],
    'Resp':  [16.0, 18.0, 22.0, 25.0, 28.0, 32.0]
}, index=TIME_LABELS)

# Example B: Low-Risk Stable Control
demo_low_risk = pd.DataFrame({
    'HR':    [72.0, 74.0, 70.0, 75.0, 71.0, 73.0],
    'O2Sat': [99.0, 98.0, 99.0, 98.0, 99.0, 98.0],
    'Temp':  [36.8, 36.9, 36.7, 36.8, 36.9, 36.8],
    'SBP':   [120.0, 122.0, 118.0, 121.0, 119.0, 120.0],
    'MAP':   [82.0, 84.0, 80.0, 83.0, 81.0, 82.0],
    'DBP':   [62.0, 64.0, 60.0, 63.0, 61.0, 62.0],
    'Resp':  [14.0, 15.0, 14.0, 15.0, 14.0, 15.0]
}, index=TIME_LABELS)

print("Demo Dataframes defined successfully.")
print("\nDemo High-Risk:")
print(demo_high_risk)
print("\nDemo Low-Risk:")
print(demo_low_risk)
