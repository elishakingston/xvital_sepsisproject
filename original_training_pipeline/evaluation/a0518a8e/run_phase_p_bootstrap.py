import sys
import os
import time
import json
import hashlib
import pickle
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import (
    brier_score_loss, roc_auc_score, average_precision_score,
    accuracy_score, confusion_matrix
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if not os.path.exists(os.path.join(PROJECT_ROOT, "Dataset.csv")):
    PROJECT_ROOT = r"c:\Users\srikr\OneDrive\Desktop\project"

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import RANDOM_SEED, VITAL_SIGNS, NUM_VITALS
from src.preprocessing import load_and_clean_dataset, split_patient_cohort
from src.temporal_features import extract_temporal_sample_windows, preprocess_window
from src.graph_builder import build_84node_graph_topology, build_graph_from_preprocessed_window, STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N
from src.model import TemporalDynamicsXVitalGNN
from src.inference_6h import (
    TemporalDynamicsXVitalGNN_6H,
    STATIC_EDGE_INDEX_42N,
    STATIC_EDGE_TYPE_42N
)
from src.calibration import get_calibrator

def compute_file_sha256(filepath):
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            sha.update(chunk)
    return sha.hexdigest()

print("=" * 80)
print("PHASE P: PATIENT-LEVEL STATISTICAL VALIDATION & 95% CONFIDENCE INTERVALS")
print("=" * 80)

# Checkpoint paths & initial hashes
ckpt_12h_path = os.path.join(PROJECT_ROOT, "models", "xvitalgnn_final.pt")
ckpt_6h_path = os.path.join(PROJECT_ROOT, "models", "xvitalgnn_6h_final.pt")

hash_12h_initial = compute_file_sha256(ckpt_12h_path)
hash_6h_initial = compute_file_sha256(ckpt_6h_path)

# Load Dataset & Patient Splits
print("\n[STEP 1] Loading Dataset & Patient-Level Split...")
df_vitals = load_and_clean_dataset(os.path.join(PROJECT_ROOT, "Dataset.csv"))
train_pids, val_pids, test_pids, _ = split_patient_cohort(
    df_vitals, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_seed=RANDOM_SEED
)

test_pid_list = np.array(sorted(list(test_pids)))
print(f"  - Total Test Patients: {len(test_pid_list):,}")

# Extract Test Windows
df_test_patients = df_vitals[df_vitals['Patient_ID'].isin(test_pids)].copy().reset_index(drop=True)

# 12-Hour Test Windows
test_samples_12h = extract_temporal_sample_windows(df_test_patients, lookback_hours=12, horizon_hours=6)
test_labels_12h = np.array([s['label'] for s in test_samples_12h])
test_pids_12h = np.array([s['patient_id'] for s in test_samples_12h])
print(f"  - 12h Test Windows:    {len(test_samples_12h):,} (Pos: {test_labels_12h.sum():,}, Neg: {(1-test_labels_12h).sum():,})")

# 6-Hour Test Windows
patient_groups_test = {pid: grp.reset_index(drop=True) for pid, grp in df_test_patients.groupby('Patient_ID', sort=False)}
test_samples_6h = []
for pid, grp in patient_groups_test.items():
    iculos = grp['ICULOS'].values
    labels = grp['SepsisLabel'].values
    vitals_matrix = grp[VITAL_SIGNS].values
    N = len(grp)
    pos_indices = np.where(labels == 1)[0]
    if len(pos_indices) > 0:
        first_onset_idx = pos_indices[0]
        onset_hour = float(iculos[first_onset_idx])
        pred_idx = first_onset_idx - 6
        start_idx = pred_idx - 6 + 1
        if start_idx >= 0:
            hist_ts = iculos[start_idx : pred_idx + 1].tolist()
            pred_hour = float(iculos[pred_idx])
            test_samples_6h.append({
                'patient_id': int(pid),
                'prediction_hour': pred_hour,
                'onset_hour': onset_hour,
                'label': 1,
                'historical_timestamps': hist_ts,
                'vitals_raw': vitals_matrix[start_idx : pred_idx + 1].copy()
            })
    else:
        for start_idx in range(0, N - 6 + 1, 6):
            pred_idx = start_idx + 6 - 1
            hist_ts = iculos[start_idx : pred_idx + 1].tolist()
            pred_hour = float(iculos[pred_idx])
            test_samples_6h.append({
                'patient_id': int(pid),
                'prediction_hour': pred_hour,
                'onset_hour': np.nan,
                'label': 0,
                'historical_timestamps': hist_ts,
                'vitals_raw': vitals_matrix[start_idx : pred_idx + 1].copy()
            })

test_labels_6h = np.array([s['label'] for s in test_samples_6h])
test_pids_6h = np.array([s['patient_id'] for s in test_samples_6h])
print(f"  - 6h Test Windows:     {len(test_samples_6h):,} (Pos: {test_labels_6h.sum():,}, Neg: {(1-test_labels_6h).sum():,})")

# Run Locked Test Inference & Calibration
print("\n[STEP 2] Running Single-Pass Locked Test Forward Inference...")
device = torch.device('cpu')

# 12-Hour Model Predictions
ckpt_12h = torch.load(ckpt_12h_path, map_location=device, weights_only=False)
model_12h = TemporalDynamicsXVitalGNN(in_channels=11, hidden_dim=64, num_layers=2, num_relations=2, dropout=0.30)
model_12h.load_state_dict(ckpt_12h['model_state_dict'])
model_12h.eval()
stats_12h = {
    'means': np.array(ckpt_12h['training_stats']['means'], dtype=np.float32),
    'stds': np.array(ckpt_12h['training_stats']['stds'], dtype=np.float32),
    'medians': np.array(ckpt_12h['training_stats']['medians'], dtype=np.float32)
}
calibrator_12h = get_calibrator("12h")
tau_12h = calibrator_12h.calibrated_threshold  # 0.0200

raw_probs_12h = []
raw_logits_12h = []
with torch.no_grad():
    for s in test_samples_12h:
        prep = preprocess_window(s['vitals_raw'], stats_12h, lookback_hours=12)
        g_data = build_graph_from_preprocessed_window(prep)
        l, _ = model_12h(g_data.x, g_data.edge_index, g_data.edge_type)
        logit_val = l.item()
        prob_val = torch.sigmoid(l).item()
        raw_logits_12h.append(logit_val)
        raw_probs_12h.append(prob_val)

raw_probs_12h = np.array(raw_probs_12h, dtype=np.float64)
raw_logits_12h = np.array(raw_logits_12h, dtype=np.float64)
cal_probs_12h = np.array([calibrator_12h.calibrate_probability(p, raw_logits_12h[i]) for i, p in enumerate(raw_probs_12h)])
preds_12h = (cal_probs_12h >= tau_12h).astype(int)

# 6-Hour Model Predictions
ckpt_6h = torch.load(ckpt_6h_path, map_location=device, weights_only=False)
model_6h = TemporalDynamicsXVitalGNN_6H(in_channels=11, hidden_dim=64, num_layers=2, dropout=0.30)
model_6h.load_state_dict(ckpt_6h['model_state_dict'])
model_6h.eval()
stats_6h = {
    'means': np.array(ckpt_6h['training_stats']['means'], dtype=np.float32),
    'stds': np.array(ckpt_6h['training_stats']['stds'], dtype=np.float32),
    'medians': np.array(ckpt_6h['training_stats']['medians'], dtype=np.float32)
}
calibrator_6h = get_calibrator("6h")
tau_6h = calibrator_6h.calibrated_threshold  # 0.0100

raw_probs_6h = []
raw_logits_6h = []
with torch.no_grad():
    for s in test_samples_6h:
        prep = preprocess_window(s['vitals_raw'], stats_6h, lookback_hours=6)
        node_features = []
        for t in range(6):
            time_norm = t / 5.0
            for v in range(7):
                val = prep['normalized'][t, v]
                m = prep['mask'][t, v]
                d = prep['delta'][t, v]
                one_hot = np.zeros(7, dtype=np.float32)
                one_hot[v] = 1.0
                feat = np.concatenate([[val], [m], [time_norm], [d], one_hot]).astype(np.float32)
                node_features.append(feat)
        x_t = torch.tensor(np.array(node_features), dtype=torch.float32)
        batch_t = torch.zeros(42, dtype=torch.long)
        l, _ = model_6h(x_t, STATIC_EDGE_INDEX_42N, STATIC_EDGE_TYPE_42N, batch_t)
        logit_val = l.item()
        prob_val = torch.sigmoid(l).item()
        raw_logits_6h.append(logit_val)
        raw_probs_6h.append(prob_val)

raw_probs_6h = np.array(raw_probs_6h, dtype=np.float64)
raw_logits_6h = np.array(raw_logits_6h, dtype=np.float64)
cal_probs_6h = np.array([calibrator_6h.calibrate_probability(p, raw_logits_6h[i]) for i, p in enumerate(raw_probs_6h)])
preds_6h = (cal_probs_6h >= tau_6h).astype(int)

# Patient-Level Bootstrap Engine
def compute_cohort_metrics(y_true, y_prob, y_pred):
    """
    Computes all standard clinical performance metrics for a cohort.
    """
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2 * prec * sens) / (prec + sens) if (prec + sens) > 0 else 0.0
    acc = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0
    brier = float(np.mean((y_prob - y_true) ** 2))
    
    # Check if both classes are present for AUROC and AUPRC
    if len(np.unique(y_true)) > 1:
        auroc = float(roc_auc_score(y_true, y_prob))
        auprc = float(average_precision_score(y_true, y_prob))
    else:
        auroc = np.nan
        auprc = np.nan
        
    prev = float(np.mean(y_true))
    auprc_lift = auprc / prev if (prev > 0 and not np.isnan(auprc)) else np.nan
    
    return {
        'accuracy': acc,
        'sensitivity': sens,
        'specificity': spec,
        'precision': prec,
        'f1_score': f1,
        'auroc': auroc,
        'auprc': auprc,
        'brier': brier,
        'prevalence': prev,
        'auprc_lift': auprc_lift,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn
    }

def run_patient_level_bootstrap(
    pids_all, y_true_all, y_prob_all, y_pred_all, unique_pids,
    n_bootstrap=2000, random_seed=42
):
    """
    Executes patient-level bootstrapping with replacement (N_BOOTSTRAP = 2000).
    All windows belonging to the same sampled patient are kept together.
    """
    rng = np.random.RandomState(random_seed)
    n_patients = len(unique_pids)
    
    # Build fast patient-to-indices lookup table
    pid_to_indices = {}
    for idx, pid in enumerate(pids_all):
        if pid not in pid_to_indices:
            pid_to_indices[pid] = []
        pid_to_indices[pid].append(idx)
        
    bootstrap_records = []
    invalid_replicates = 0
    
    for b in range(n_bootstrap):
        sampled_pids = rng.choice(unique_pids, size=n_patients, replace=True)
        sampled_indices = []
        for pid in sampled_pids:
            if pid in pid_to_indices:
                sampled_indices.extend(pid_to_indices[pid])
                
        if len(sampled_indices) == 0:
            invalid_replicates += 1
            continue
            
        b_y_true = y_true_all[sampled_indices]
        b_y_prob = y_prob_all[sampled_indices]
        b_y_pred = y_pred_all[sampled_indices]
        
        # Check if both classes are present
        if len(np.unique(b_y_true)) < 2 or np.sum(b_y_true == 1) == 0:
            invalid_replicates += 1
            continue
            
        m = compute_cohort_metrics(b_y_true, b_y_prob, b_y_pred)
        if not np.isnan(m['auroc']) and not np.isnan(m['auprc']):
            bootstrap_records.append(m)
        else:
            invalid_replicates += 1
            
    df_boot = pd.DataFrame(bootstrap_records)
    
    # Calculate point estimates on original full test set
    point_est = compute_cohort_metrics(y_true_all, y_prob_all, y_pred_all)
    
    # Calculate 95% Percentile Confidence Intervals
    summary = {}
    metric_keys = ['accuracy', 'sensitivity', 'specificity', 'precision', 'f1_score', 'auroc', 'auprc', 'brier', 'prevalence', 'auprc_lift']
    
    for k in metric_keys:
        vals = df_boot[k].values
        summary[k] = {
            'point_estimate': float(point_est[k]),
            'ci_lower': float(np.percentile(vals, 2.5)),
            'ci_upper': float(np.percentile(vals, 97.5)),
            'std_error': float(np.std(vals)),
            'bootstrap_mean': float(np.mean(vals)),
            'bootstrap_median': float(np.median(vals))
        }
        
    return summary, df_boot, point_est, invalid_replicates

print("\n[STEP 3] Executing Patient-Level Bootstrap (N = 2,000 Replicates)...")
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 42

t0 = time.time()
summary_12h, df_boot_12h, point_12h, inv_12h = run_patient_level_bootstrap(
    test_pids_12h, test_labels_12h, cal_probs_12h, preds_12h, test_pid_list,
    n_bootstrap=N_BOOTSTRAP, random_seed=BOOTSTRAP_SEED
)
elapsed_12h = time.time() - t0
print(f"  - 12h Bootstrap Complete in {elapsed_12h:.2f}s (Invalid Replicates: {inv_12h})")

t0 = time.time()
summary_6h, df_boot_6h, point_6h, inv_6h = run_patient_level_bootstrap(
    test_pids_6h, test_labels_6h, cal_probs_6h, preds_6h, test_pid_list,
    n_bootstrap=N_BOOTSTRAP, random_seed=BOOTSTRAP_SEED
)
elapsed_6h = time.time() - t0
print(f"  - 6h  Bootstrap Complete in {elapsed_6h:.2f}s (Invalid Replicates: {inv_6h})")

# Print Summary Results
print("\n" + "=" * 80)
print(f"HELD-OUT TEST PATIENT-LEVEL BOOTSTRAP RESULTS ({N_BOOTSTRAP} REPLICATES, SEED={BOOTSTRAP_SEED})")
print("=" * 80)
print(f"{'Metric':<18} | {'12h Point Est':<13} | {'12h 95% CI':<22} | {'6h Point Est':<13} | {'6h 95% CI':<22}")
print("-" * 95)

display_keys = [
    ('Accuracy', 'accuracy', '%'),
    ('Sensitivity', 'sensitivity', '%'),
    ('Specificity', 'specificity', '%'),
    ('Precision', 'precision', '%'),
    ('F1-Score', 'f1_score', 'val'),
    ('AUROC', 'auroc', 'val'),
    ('AUPRC', 'auprc', 'val'),
    ('Brier Score', 'brier', 'val')
]

for name, k, fmt in display_keys:
    if fmt == '%':
        p12 = f"{summary_12h[k]['point_estimate']*100:.2f}%"
        ci12 = f"[{summary_12h[k]['ci_lower']*100:.2f}%, {summary_12h[k]['ci_upper']*100:.2f}%]"
        p6 = f"{summary_6h[k]['point_estimate']*100:.2f}%"
        ci6 = f"[{summary_6h[k]['ci_lower']*100:.2f}%, {summary_6h[k]['ci_upper']*100:.2f}%]"
    else:
        p12 = f"{summary_12h[k]['point_estimate']:.4f}"
        ci12 = f"[{summary_12h[k]['ci_lower']:.4f}, {summary_12h[k]['ci_upper']:.4f}]"
        p6 = f"{summary_6h[k]['point_estimate']:.4f}"
        ci6 = f"[{summary_6h[k]['ci_lower']:.4f}, {summary_6h[k]['ci_upper']:.4f}]"
    print(f"{name:<18} | {p12:<13} | {ci12:<22} | {p6:<13} | {ci6:<22}")

print("=" * 95)

# Step 4: Publication-Quality Bootstrap Figures
print("\n[STEP 4] Generating Publication-Quality Bootstrap Distributions & Comparison Plots...")
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

# 1. 12-Hour Bootstrap Distributions Figure
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.suptitle(f"12-Hour X-VitalGNN Patient-Level Bootstrap Distributions (N = {N_BOOTSTRAP} Replicates)", fontsize=14, fontweight='bold')

plot_metrics_12 = [
    ('auroc', 'AUROC', '#3b82f6'),
    ('auprc', 'AUPRC', '#06b6d4'),
    ('sensitivity', 'Sensitivity', '#10b981'),
    ('specificity', 'Specificity', '#8b5cf6'),
    ('precision', 'Precision (PPV)', '#f59e0b'),
    ('f1_score', 'F1-Score', '#ec4899')
]

for idx, (k, label, col) in enumerate(plot_metrics_12):
    ax = axes[idx // 3, idx % 3]
    vals = df_boot_12h[k].values
    pt = summary_12h[k]['point_estimate']
    lo = summary_12h[k]['ci_lower']
    hi = summary_12h[k]['ci_upper']
    
    ax.hist(vals, bins=35, color=col, alpha=0.65, edgecolor='black', density=True)
    ax.axvline(pt, color='red', linestyle='-', linewidth=2, label=f'Point Est: {pt:.3f}')
    ax.axvline(lo, color='black', linestyle='--', linewidth=1.5, label=f'95% CI: [{lo:.3f}, {hi:.3f}]')
    ax.axvline(hi, color='black', linestyle='--', linewidth=1.5)
    ax.set_title(f"{label}", fontsize=11, fontweight='bold')
    ax.legend(fontsize=8, loc='upper right')

plt.tight_layout()
fig_12h_path = os.path.join(PROJECT_ROOT, "results", "12h_bootstrap_metrics.png")
plt.savefig(fig_12h_path, dpi=300)
plt.close()
print(f"  - Saved 12h Bootstrap Figure: {fig_12h_path}")

# 2. 6-Hour Bootstrap Distributions Figure
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.suptitle(f"6-Hour X-VitalGNN Patient-Level Bootstrap Distributions (N = {N_BOOTSTRAP} Replicates)", fontsize=14, fontweight='bold')

plot_metrics_6 = [
    ('auroc', 'AUROC', '#3b82f6'),
    ('auprc', 'AUPRC', '#06b6d4'),
    ('sensitivity', 'Sensitivity', '#10b981'),
    ('specificity', 'Specificity', '#8b5cf6'),
    ('precision', 'Precision (PPV)', '#f59e0b'),
    ('f1_score', 'F1-Score', '#ec4899')
]

for idx, (k, label, col) in enumerate(plot_metrics_6):
    ax = axes[idx // 3, idx % 3]
    vals = df_boot_6h[k].values
    pt = summary_6h[k]['point_estimate']
    lo = summary_6h[k]['ci_lower']
    hi = summary_6h[k]['ci_upper']
    
    ax.hist(vals, bins=35, color=col, alpha=0.65, edgecolor='black', density=True)
    ax.axvline(pt, color='red', linestyle='-', linewidth=2, label=f'Point Est: {pt:.3f}')
    ax.axvline(lo, color='black', linestyle='--', linewidth=1.5, label=f'95% CI: [{lo:.3f}, {hi:.3f}]')
    ax.axvline(hi, color='black', linestyle='--', linewidth=1.5)
    ax.set_title(f"{label}", fontsize=11, fontweight='bold')
    ax.legend(fontsize=8, loc='upper right')

plt.tight_layout()
fig_6h_path = os.path.join(PROJECT_ROOT, "results", "6h_bootstrap_metrics.png")
plt.savefig(fig_6h_path, dpi=300)
plt.close()
print(f"  - Saved 6h Bootstrap Figure:  {fig_6h_path}")

# 3. Model Comparison Figure with Error Bars (95% CI)
fig, ax = plt.subplots(figsize=(11, 6))

comp_metrics = ['auroc', 'auprc', 'sensitivity', 'specificity', 'f1_score']
comp_labels = ['AUROC', 'AUPRC', 'Sensitivity', 'Specificity', 'F1-Score']
x = np.arange(len(comp_metrics))
width = 0.35

pt_12 = [summary_12h[m]['point_estimate'] for m in comp_metrics]
err_12_lo = [summary_12h[m]['point_estimate'] - summary_12h[m]['ci_lower'] for m in comp_metrics]
err_12_hi = [summary_12h[m]['ci_upper'] - summary_12h[m]['point_estimate'] for m in comp_metrics]

pt_6 = [summary_6h[m]['point_estimate'] for m in comp_metrics]
err_6_lo = [summary_6h[m]['point_estimate'] - summary_6h[m]['ci_lower'] for m in comp_metrics]
err_6_hi = [summary_6h[m]['ci_upper'] - summary_6h[m]['point_estimate'] for m in comp_metrics]

ax.bar(x - width/2, pt_12, width, yerr=[err_12_lo, err_12_hi], capsize=5, label='12-Hour Model (Recommended)', color='#3b82f6', alpha=0.85, edgecolor='black')
ax.bar(x + width/2, pt_6, width, yerr=[err_6_lo, err_6_hi], capsize=5, label='6-Hour Model (Comparison)', color='#10b981', alpha=0.85, edgecolor='black')

ax.set_title('12-Hour vs. 6-Hour X-VitalGNN Performance with 95% Patient-Level Bootstrap CIs', fontsize=13, fontweight='bold')
ax.set_ylabel('Metric Score', fontsize=11)
ax.set_xticks(x)
ax.set_xticklabels(comp_labels, fontsize=11, fontweight='600')
ax.legend(fontsize=10, loc='upper right', frameon=True)
ax.set_ylim([0.0, 1.0])

for i in range(len(comp_metrics)):
    ax.text(x[i] - width/2, pt_12[i] + err_12_hi[i] + 0.02, f"{pt_12[i]:.3f}", ha='center', fontsize=9, fontweight='bold', color='#1d4ed8')
    ax.text(x[i] + width/2, pt_6[i] + err_6_hi[i] + 0.02, f"{pt_6[i]:.3f}", ha='center', fontsize=9, fontweight='bold', color='#047857')

plt.tight_layout()
comp_fig_path = os.path.join(PROJECT_ROOT, "results", "bootstrap_model_comparison.png")
plt.savefig(comp_fig_path, dpi=300)
plt.close()
print(f"  - Saved Comparison Figure:    {comp_fig_path}")

# Step 5: Export JSON Machine-Readable Results
print("\n[STEP 5] Exporting JSON Bootstrap Summary Files...")

results_12h_json = {
    'model': 'Temporal-Dynamics X-VitalGNN (12-Hour)',
    'lookback_hours': 12,
    'prediction_horizon_hours': 6,
    'test_cohort': {
        'unique_patients': len(test_pid_list),
        'total_windows': len(test_samples_12h),
        'positive_windows': int(test_labels_12h.sum()),
        'negative_windows': int((1 - test_labels_12h).sum()),
        'prevalence': float(test_labels_12h.mean())
    },
    'bootstrap_parameters': {
        'unit': 'patient',
        'iterations': N_BOOTSTRAP,
        'random_seed': BOOTSTRAP_SEED,
        'invalid_replicates': inv_12h,
        'ci_method': 'percentile_bootstrap_95'
    },
    'decision_threshold': tau_12h,
    'calibration_method': 'Platt Scaling (Sigmoid)',
    'metrics': summary_12h,
    'confusion_matrix': {
        'tp': point_12h['tp'],
        'tn': point_12h['tn'],
        'fp': point_12h['fp'],
        'fn': point_12h['fn']
    }
}

with open(os.path.join(PROJECT_ROOT, "results", "12h_bootstrap_results.json"), 'w') as f:
    json.dump(results_12h_json, f, indent=2)
print("  - Saved 12h_bootstrap_results.json")

results_6h_json = {
    'model': 'Temporal-Dynamics X-VitalGNN (6-Hour)',
    'lookback_hours': 6,
    'prediction_horizon_hours': 6,
    'test_cohort': {
        'unique_patients': len(test_pid_list),
        'total_windows': len(test_samples_6h),
        'positive_windows': int(test_labels_6h.sum()),
        'negative_windows': int((1 - test_labels_6h).sum()),
        'prevalence': float(test_labels_6h.mean())
    },
    'bootstrap_parameters': {
        'unit': 'patient',
        'iterations': N_BOOTSTRAP,
        'random_seed': BOOTSTRAP_SEED,
        'invalid_replicates': inv_6h,
        'ci_method': 'percentile_bootstrap_95'
    },
    'decision_threshold': tau_6h,
    'calibration_method': 'Platt Scaling (Sigmoid)',
    'metrics': summary_6h,
    'confusion_matrix': {
        'tp': point_6h['tp'],
        'tn': point_6h['tn'],
        'fp': point_6h['fp'],
        'fn': point_6h['fn']
    }
}

with open(os.path.join(PROJECT_ROOT, "results", "6h_bootstrap_results.json"), 'w') as f:
    json.dump(results_6h_json, f, indent=2)
print("  - Saved 6h_bootstrap_results.json")

comp_json = {
    'phase': 'Phase P - Patient-Level Statistical Validation',
    'bootstrap_parameters': {
        'iterations': N_BOOTSTRAP,
        'random_seed': BOOTSTRAP_SEED,
        'ci_method': 'percentile_bootstrap_95'
    },
    'models': {
        '12h_model': results_12h_json,
        '6h_model': results_6h_json
    },
    'comparison_table': {
        k: {
            '12h_point': summary_12h[k]['point_estimate'],
            '12h_ci': [summary_12h[k]['ci_lower'], summary_12h[k]['ci_upper']],
            '6h_point': summary_6h[k]['point_estimate'],
            '6h_ci': [summary_6h[k]['ci_lower'], summary_6h[k]['ci_upper']],
            'delta_point': summary_12h[k]['point_estimate'] - summary_6h[k]['point_estimate']
        }
        for k in ['accuracy', 'sensitivity', 'specificity', 'precision', 'f1_score', 'auroc', 'auprc', 'brier']
    }
}

with open(os.path.join(PROJECT_ROOT, "results", "bootstrap_comparison.json"), 'w') as f:
    json.dump(comp_json, f, indent=2)
print("  - Saved bootstrap_comparison.json")

# Verify Checkpoints have NOT been modified
hash_12h_final = compute_file_sha256(ckpt_12h_path)
hash_6h_final = compute_file_sha256(ckpt_6h_path)
assert hash_12h_final == hash_12h_initial, "FATAL: 12h Checkpoint was modified!"
assert hash_6h_final == hash_6h_initial, "FATAL: 6h Checkpoint was modified!"
print("\n[VERIFICATION] Checkpoints Verified Intact & Unmodified:")
print(f"  - 12h Hash: {hash_12h_final}")
print(f"  - 6h Hash:  {hash_6h_final}")

print("\n" + "=" * 80)
print("PHASE P STATISTICAL VALIDATION COMPLETE")
print("=" * 80)
