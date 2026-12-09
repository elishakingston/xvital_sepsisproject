import sys
import os
import numpy as np
import pandas as pd
import torch
import networkx as nx
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx

# Add project root to sys.path
PROJECT_ROOT = r"c:\Users\srikr\OneDrive\Desktop\project"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    DATASET_FILENAME, VITAL_SIGNS, NUM_VITALS, LOOKBACK_HOURS,
    PREDICTION_HORIZON, NUM_NODES, NODE_FEATURE_DIM, RANDOM_SEED,
    TOTAL_UNDIRECTED_EDGES, TOTAL_DIRECTED_EDGES
)
from src.preprocessing import (
    load_and_clean_dataset, fit_training_statistics
)
from src.temporal_features import (
    extract_temporal_sample_windows, preprocess_window
)
from src.graph_builder import (
    build_84node_graph_topology, build_graph_from_preprocessed_window,
    STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N
)

# Set seeds
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# 1. Load dataset & extract windows
df_vitals = load_and_clean_dataset()
raw_samples = extract_temporal_sample_windows(df_vitals, lookback_hours=LOOKBACK_HOURS, horizon_hours=PREDICTION_HORIZON)

# 2. Patient-Stratified Splitting
patient_status = {}
for s in raw_samples:
    patient_status[s['patient_id']] = max(patient_status.get(s['patient_id'], 0), s['label'])

from sklearn.model_selection import train_test_split
pids = np.array(list(patient_status.keys()))
labels = np.array([patient_status[pid] for pid in pids])

train_pids, temp_pids, _, temp_labels = train_test_split(
    pids, labels, test_size=0.30, random_state=RANDOM_SEED, stratify=labels
)
val_pids, test_pids, _, _ = train_test_split(
    temp_pids, temp_labels, test_size=0.50, random_state=RANDOM_SEED, stratify=temp_labels
)

train_pid_set = set(train_pids)
val_pid_set = set(val_pids)
test_pid_set = set(test_pids)

train_samples = [s for s in raw_samples if s['patient_id'] in train_pid_set]
val_samples = [s for s in raw_samples if s['patient_id'] in val_pid_set]
test_samples = [s for s in raw_samples if s['patient_id'] in test_pid_set]

# 3. Fit statistics on training cohort ONLY
train_stats = fit_training_statistics([s['vitals_raw'] for s in train_samples])

# 4. Construct 84-node graphs
train_graphs = []
val_graphs = []
test_graphs = []

all_passed = True
nan_found = False
inf_found = False
connectivity_passed = True

# Verify base static topology
edge_index, edge_type = build_84node_graph_topology(LOOKBACK_HOURS)
assert edge_index.shape == (2, 658), f"Topology edge_index shape: {edge_index.shape}"
assert edge_type.shape == (658,), f"Topology edge_type shape: {edge_type.shape}"
assert (edge_type == 0).sum().item() == 154, "Temporal relation edge count mismatch"
assert (edge_type == 1).sum().item() == 504, "Cross-vital relation edge count mismatch"

# Check connectivity of static topology using NetworkX
nx_g = nx.Graph()
for idx in range(edge_index.shape[1]):
    u, v = edge_index[0, idx].item(), edge_index[1, idx].item()
    nx_g.add_edge(u, v)

assert nx_g.number_of_nodes() == 84, f"Node count in nx graph: {nx_g.number_of_nodes()}"
assert nx_g.number_of_edges() == 329, f"Undirected edge count: {nx_g.number_of_edges()}"
assert nx.is_connected(nx_g), "Graph is not connected!"

for s in raw_samples:
    prep = preprocess_window(s['vitals_raw'], train_stats, LOOKBACK_HOURS)
    pid = s['patient_id']
    split_name = 'train' if pid in train_pid_set else ('val' if pid in val_pid_set else 'test')
    
    meta = {
        'patient_id': pid,
        'prediction_hour': s['prediction_hour'],
        'onset_hour': s['onset_hour'],
        'label': s['label'],
        'split': split_name
    }
    g = build_graph_from_preprocessed_window(prep, meta)
    
    # Assertions
    if g.x.shape != (84, 11):
        all_passed = False
    if g.edge_index.shape != (2, 658):
        all_passed = False
    if g.edge_type.shape != (658,):
        all_passed = False
    if torch.isnan(g.x).any():
        nan_found = True
        all_passed = False
    if torch.isinf(g.x).any():
        inf_found = True
        all_passed = False
        
    if split_name == 'train':
        train_graphs.append(g)
    elif split_name == 'val':
        val_graphs.append(g)
    else:
        test_graphs.append(g)

# Patient leakage check
train_pids_in_g = set(g.patient_id for g in train_graphs)
val_pids_in_g = set(g.patient_id for g in val_graphs)
test_pids_in_g = set(g.patient_id for g in test_graphs)

leakage_free = (
    len(train_pids_in_g.intersection(val_pids_in_g)) == 0 and
    len(train_pids_in_g.intersection(test_pids_in_g)) == 0 and
    len(val_pids_in_g.intersection(test_pids_in_g)) == 0
)

if not leakage_free:
    all_passed = False

print("\n==================================================")
print("PHASE D — GRAPH CONSTRUCTION COMPLETE")
print("==================================================")
print(f"Total graphs:                  {len(train_graphs) + len(val_graphs) + len(test_graphs):,}")
print(f"Train graphs:                  {len(train_graphs):,}")
print(f"Validation graphs:             {len(val_graphs):,}")
print(f"Test graphs:                   {len(test_graphs):,}")
print("")
print(f"Nodes per graph:               {NUM_NODES}")
print(f"Features per node:             {NODE_FEATURE_DIM}")
print(f"Undirected edges:              {TOTAL_UNDIRECTED_EDGES}")
print(f"Directed message-passing pairs:{TOTAL_DIRECTED_EDGES}")
print("")
print(f"Temporal relation pairs:       154 directed (77 undirected)")
print(f"Cross-vital relation pairs:    504 directed (252 undirected)")
print("")
print(f"NaN check:                     {'PASSED (0 NaNs)' if not nan_found else 'FAILED'}")
print(f"Inf check:                     {'PASSED (0 Infs)' if not inf_found else 'FAILED'}")
print(f"Connectivity check:            {'PASSED (Single connected component)' if connectivity_passed else 'FAILED'}")
print(f"Patient leakage check:         {'PASSED (Zero patient overlap)' if leakage_free else 'FAILED'}")
print("")
print(f"ALL GRAPH ASSERTIONS PASSED:   {'YES' if all_passed else 'NO'}")
print("==================================================")
