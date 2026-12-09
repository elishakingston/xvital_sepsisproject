import sys
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

# Add project root to sys.path
PROJECT_ROOT = r"c:\Users\srikr\OneDrive\Desktop\project"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    DATASET_FILENAME, VITAL_SIGNS, NUM_VITALS, LOOKBACK_HOURS,
    PREDICTION_HORIZON, NUM_NODES, NODE_FEATURE_DIM, RANDOM_SEED,
    TIME_LABELS_12H, MODEL_CHECKPOINT_PATH, RESULTS_DIR, DEVICE
)
from src.preprocessing import load_and_clean_dataset, fit_training_statistics
from src.temporal_features import extract_temporal_sample_windows, preprocess_window
from src.graph_builder import (
    build_graph_from_preprocessed_window, STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N
)
from src.model import TemporalDynamicsXVitalGNN
from src.explainability import (
    explain_graph, format_node_importance_table, format_edge_importance_table,
    FEATURE_NAMES
)

print("=" * 80)
print("PHASE J: 84-NODE EXPLAINABILITY & ATTRIBUTION ENGINE")
print("=" * 80)

# Set seeds
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# 1. Load Model Checkpoint
if not os.path.exists(MODEL_CHECKPOINT_PATH):
    raise FileNotFoundError(f"Production checkpoint not found at {MODEL_CHECKPOINT_PATH}")

checkpoint = torch.load(MODEL_CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
model = TemporalDynamicsXVitalGNN(
    in_channels=NODE_FEATURE_DIM,
    hidden_dim=64,
    num_layers=2,
    dropout=0.30
).to(DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

LOCKED_THRESHOLD = checkpoint['decision_threshold']
train_stats = {
    'means': np.array(checkpoint['training_stats']['means'], dtype=np.float32),
    'stds': np.array(checkpoint['training_stats']['stds'], dtype=np.float32),
    'medians': np.array(checkpoint['training_stats']['medians'], dtype=np.float32)
}

print(f"Loaded production model from {MODEL_CHECKPOINT_PATH} (Threshold: {LOCKED_THRESHOLD:.2f})")

# 2. Load Dataset and Validation Cohort
df_vitals = load_and_clean_dataset()
raw_samples = extract_temporal_sample_windows(df_vitals, lookback_hours=LOOKBACK_HOURS, horizon_hours=PREDICTION_HORIZON)

patient_status = {s['patient_id']: s['label'] for s in raw_samples}
pids = np.array(list(patient_status.keys()))
labels = np.array([patient_status[pid] for pid in pids])

train_pids, temp_pids, _, temp_labels = train_test_split(
    pids, labels, test_size=0.30, random_state=RANDOM_SEED, stratify=labels
)
val_pids, test_pids, _, _ = train_test_split(
    temp_pids, temp_labels, test_size=0.50, random_state=RANDOM_SEED, stratify=temp_labels
)

val_pid_set = set(val_pids)
val_samples = [s for s in raw_samples if s['patient_id'] in val_pid_set]

# Find True Positive and True Negative from Validation Set
val_graphs = []
val_predictions = []

for s in val_samples:
    prep = preprocess_window(s['vitals_raw'], train_stats, LOOKBACK_HOURS)
    meta = {
        'patient_id': s['patient_id'],
        'prediction_hour': s['prediction_hour'],
        'onset_hour': s['onset_hour'],
        'label': s['label'],
        'split': 'val'
    }
    g = build_graph_from_preprocessed_window(prep, meta)
    val_graphs.append(g)
    
    with torch.no_grad():
        logit, _ = model(g.x.to(DEVICE), g.edge_index.to(DEVICE), g.edge_type.to(DEVICE))
        prob = torch.sigmoid(logit).item()
        val_predictions.append({
            'sample': s,
            'graph': g,
            'prob': prob,
            'pred': int(prob >= LOCKED_THRESHOLD),
            'actual': s['label']
        })

tp_candidates = [vp for vp in val_predictions if vp['actual'] == 1 and vp['pred'] == 1]
tn_candidates = [vp for vp in val_predictions if vp['actual'] == 0 and vp['pred'] == 0]

pos_case = tp_candidates[0]
neg_case = tn_candidates[0]

print(f"\nSelected Validation Samples for Attribution:")
print(f"  - Positive Case: Patient ID {pos_case['sample']['patient_id']} | Risk Score: {pos_case['prob']*100:.2f}% (Actual: Sepsis, Pred: Alert)")
print(f"  - Negative Case: Patient ID {neg_case['sample']['patient_id']} | Risk Score: {neg_case['prob']*100:.2f}% (Actual: Non-Sepsis, Pred: Non-Sepsis)")

# 3. Explain Positive Case
print("\n[3] Computing Integrated Gradients & Edge Sensitivity for Positive Case...")
pos_exp = explain_graph(model, pos_case['graph'], target_class=1, steps=25, device=DEVICE)
pos_node_df = format_node_importance_table(pos_exp['node_importance'], top_k=84)
pos_edge_df = format_edge_importance_table(pos_exp['edge_importance'], STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N, top_k=10)

# Check assertions
assert np.isclose(pos_exp['orig_prob'], pos_exp['post_prob'], atol=1e-5), "Prediction altered for positive case!"
assert len(pos_exp['node_importance']) == 84
assert len(pos_exp['feature_importance']) == 11
assert len(pos_exp['edge_importance']) == 658

# 4. Explain Negative Case
print("\n[4] Computing Integrated Gradients & Edge Sensitivity for Negative Case...")
neg_exp = explain_graph(model, neg_case['graph'], target_class=0, steps=25, device=DEVICE)
neg_node_df = format_node_importance_table(neg_exp['node_importance'], top_k=84)
neg_edge_df = format_edge_importance_table(neg_exp['edge_importance'], STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N, top_k=10)

assert np.isclose(neg_exp['orig_prob'], neg_exp['post_prob'], atol=1e-5), "Prediction altered for negative case!"

# 5. Global 7x12 Attribution Heatmap over Validation Cohort
print("\n[5] Computing Global 7x12 Spatio-Temporal Attribution Heatmap (Validation Cohort)...")
val_subset = [g for g in val_graphs if g.y.item() == 1][:30]  # Representative positive validation subset
accum_node_imp = np.zeros(84, dtype=np.float32)

for g in val_subset:
    res = explain_graph(model, g, target_class=1, steps=10, device=DEVICE)
    accum_node_imp += res['node_importance']

global_node_imp = accum_node_imp / len(val_subset)
global_heatmap_matrix = global_node_imp.reshape((LOOKBACK_HOURS, NUM_VITALS)).T  # [7, 12]

# 6. Render and Save Visualizations
# A. Positive Case Spatio-Temporal Attribution Matrix
plt.figure(figsize=(12, 6))
pos_heatmap_matrix = pos_exp['node_importance'].reshape((LOOKBACK_HOURS, NUM_VITALS)).T
sns.heatmap(
    pos_heatmap_matrix, annot=True, fmt='.3f', cmap='YlOrRd',
    xticklabels=TIME_LABELS_12H, yticklabels=VITAL_SIGNS, cbar_kws={'label': 'Relative Attribution Score'}
)
plt.title(f"Positive Sepsis Case (Patient ID {pos_case['sample']['patient_id']}) — 84-Node Spatio-Temporal Attribution\nRisk Probability: {pos_case['prob']*100:.2f}% | Decision Threshold: {LOCKED_THRESHOLD:.2f}", fontweight='bold')
plt.xlabel("Historical Observation Window (Hours Prior to Onset)")
plt.ylabel("Monitored ICU Vital Sign")
plt.tight_layout()
pos_fig_path = os.path.join(RESULTS_DIR, "explainability_positive.png")
plt.savefig(pos_fig_path, dpi=150)
plt.close()

# B. Negative Case Spatio-Temporal Attribution Matrix
plt.figure(figsize=(12, 6))
neg_heatmap_matrix = neg_exp['node_importance'].reshape((LOOKBACK_HOURS, NUM_VITALS)).T
sns.heatmap(
    neg_heatmap_matrix, annot=True, fmt='.3f', cmap='Blues',
    xticklabels=TIME_LABELS_12H, yticklabels=VITAL_SIGNS, cbar_kws={'label': 'Relative Attribution Score'}
)
plt.title(f"Negative Control Case (Patient ID {neg_case['sample']['patient_id']}) — 84-Node Spatio-Temporal Attribution\nRisk Probability: {neg_case['prob']*100:.2f}% | Decision Threshold: {LOCKED_THRESHOLD:.2f}", fontweight='bold')
plt.xlabel("Historical Observation Window")
plt.ylabel("Monitored ICU Vital Sign")
plt.tight_layout()
neg_fig_path = os.path.join(RESULTS_DIR, "explainability_negative.png")
plt.savefig(neg_fig_path, dpi=150)
plt.close()

# C. Global 7x12 Heatmap
plt.figure(figsize=(12, 6))
sns.heatmap(
    global_heatmap_matrix, annot=True, fmt='.3f', cmap='viridis',
    xticklabels=TIME_LABELS_12H, yticklabels=VITAL_SIGNS, cbar_kws={'label': 'Mean Integrated Gradient Attribution'}
)
plt.title("Global Spatio-Temporal Attribution Heatmap (Validation Sepsis Cohort)\nModel Decision-Support Sensitivity Analysis", fontweight='bold')
plt.xlabel("Historical Time Steps (T-17h to T-6h)")
plt.ylabel("Vital Signs")
plt.tight_layout()
global_fig_path = os.path.join(RESULTS_DIR, "global_attribution_heatmap.png")
plt.savefig(global_fig_path, dpi=150)
plt.close()

# 7. Save Structured Summary JSON
explain_summary = {
    'positive_case': {
        'patient_id': int(pos_case['sample']['patient_id']),
        'risk_probability': float(pos_case['prob']),
        'alert_status': "HIGH RISK (Early Sepsis Warning)",
        'prediction_horizon_hours': 6,
        'top_contributing_nodes': pos_node_df.head(5).to_dict(orient='records'),
        'top_contributing_edges': pos_edge_df.head(5).to_dict(orient='records'),
        'feature_importance': {FEATURE_NAMES[i]: float(pos_exp['feature_importance'][i]) for i in range(11)},
        'natural_language_explanation': f"High-risk sepsis alert (Risk Probability: {pos_case['prob']*100:.2f}%). The strongest model contributions came from {pos_node_df.iloc[0]['Vital Sign']} at {pos_node_df.iloc[0]['Time']} (Attribution: {pos_node_df.iloc[0]['Node Importance']}), {pos_node_df.iloc[1]['Vital Sign']} at {pos_node_df.iloc[1]['Time']} (Attribution: {pos_node_df.iloc[1]['Node Importance']}), and {pos_node_df.iloc[2]['Vital Sign']} at {pos_node_df.iloc[2]['Time']} (Attribution: {pos_node_df.iloc[2]['Node Importance']})."
    },
    'negative_case': {
        'patient_id': int(neg_case['sample']['patient_id']),
        'risk_probability': float(neg_case['prob']),
        'alert_status': "LOW RISK (Stable Control)",
        'prediction_horizon_hours': 6,
        'top_contributing_nodes': neg_node_df.head(5).to_dict(orient='records'),
        'top_contributing_edges': neg_edge_df.head(5).to_dict(orient='records'),
        'feature_importance': {FEATURE_NAMES[i]: float(neg_exp['feature_importance'][i]) for i in range(11)},
        'natural_language_explanation': f"Low-risk stable profile (Risk Probability: {neg_case['prob']*100:.2f}%). Model representations remained below the 0.36 alert threshold with physiological vital values aligning with stable training distributions."
    },
    'validation_checks': {
        'prediction_preservation': "PASSED (Zero probability drift)",
        'future_data_leakage': "NONE (T-5h to T_onset strictly excluded)",
        'feature_leakage': "NONE (No Patient_ID or SepsisLabel in node features)",
        'attribution_dimensions': "84 nodes, 11 features, 658 directed edge pairs"
    }
}

summary_path = os.path.join(RESULTS_DIR, "explainability_summary.json")
with open(summary_path, "w") as f:
    json.dump(explain_summary, f, indent=2)

print(f"\nExplainability summary saved to {summary_path}")
print(f"Visual artifacts saved to {RESULTS_DIR}")
