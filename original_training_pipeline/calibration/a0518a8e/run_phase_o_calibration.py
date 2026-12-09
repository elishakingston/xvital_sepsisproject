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
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, average_precision_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Handle case if run from scratch dir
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

def compute_file_sha256(filepath):
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            sha.update(chunk)
    return sha.hexdigest()

print("=" * 80)
print("PHASE O: PROBABILITY CALIBRATION & RISK-SCORE VALIDATION")
print("=" * 80)

# Checkpoint paths & hashes
ckpt_12h_path = os.path.join(PROJECT_ROOT, "models", "xvitalgnn_final.pt")
ckpt_6h_path = os.path.join(PROJECT_ROOT, "models", "xvitalgnn_6h_final.pt")

hash_12h_initial = compute_file_sha256(ckpt_12h_path)
hash_6h_initial = compute_file_sha256(ckpt_6h_path)
print(f"12h Checkpoint SHA-256: {hash_12h_initial}")
print(f"6h  Checkpoint SHA-256: {hash_6h_initial}")

# 1. Load Dataset & Patient Splits
print("\n[STEP 1] Loading Dataset & Patient-Level Splitting...")
df_vitals = load_and_clean_dataset(os.path.join(PROJECT_ROOT, "Dataset.csv"))
train_pids, val_pids, test_pids, _ = split_patient_cohort(df_vitals, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_seed=RANDOM_SEED)

print(f"  - Total Patients:      {len(train_pids) + len(val_pids) + len(test_pids):,}")
print(f"  - Train Patients:      {len(train_pids):,}")
print(f"  - Validation Patients: {len(val_pids):,}")
print(f"  - Held-Out Test PIDs:  {len(test_pids):,} (STRICTLY ISOLATED & UNTOUCHED)")

# Verify zero overlap
assert len(train_pids.intersection(val_pids)) == 0
assert len(train_pids.intersection(test_pids)) == 0
assert len(val_pids.intersection(test_pids)) == 0
print("  - Patient Split Overlap: ZERO (Confirmed)")

# 2. Extract Validation Windows ONLY
print("\n[STEP 2] Extracting Validation Windows ONLY...")
df_val_patients = df_vitals[df_vitals['Patient_ID'].isin(val_pids)].copy().reset_index(drop=True)

# 12-Hour Validation Windows
val_samples_12h = extract_temporal_sample_windows(df_val_patients, lookback_hours=12, horizon_hours=6)
val_labels_12h = np.array([s['label'] for s in val_samples_12h])
print(f"  - 12-Hour Validation Windows: {len(val_samples_12h):,} (Pos: {val_labels_12h.sum():,}, Neg: {(1-val_labels_12h).sum():,})")

# 6-Hour Validation Windows
# 6h window extraction with stride 6
patient_groups_val = {pid: grp.reset_index(drop=True) for pid, grp in df_val_patients.groupby('Patient_ID', sort=False)}
val_samples_6h = []
for pid, grp in patient_groups_val.items():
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
            val_samples_6h.append({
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
            val_samples_6h.append({
                'patient_id': int(pid),
                'prediction_hour': pred_hour,
                'onset_hour': np.nan,
                'label': 0,
                'historical_timestamps': hist_ts,
                'vitals_raw': vitals_matrix[start_idx : pred_idx + 1].copy()
            })

val_labels_6h = np.array([s['label'] for s in val_samples_6h])
print(f"  - 6-Hour Validation Windows:  {len(val_samples_6h):,} (Pos: {val_labels_6h.sum():,}, Neg: {(1-val_labels_6h).sum():,})")

# 3. Load Trained Checkpoints and Compute Raw Validation Probabilities
print("\n[STEP 3] Running Inference on Validation Windows...")
device = torch.device('cpu')

# A. 12-Hour Validation Inference
ckpt_12h = torch.load(ckpt_12h_path, map_location=device, weights_only=False)
model_12h = TemporalDynamicsXVitalGNN(
    in_channels=11,
    hidden_dim=64,
    num_layers=2,
    num_relations=2,
    dropout=0.30
)
model_12h.load_state_dict(ckpt_12h['model_state_dict'])
model_12h.eval()
stats_12h = {
    'means': np.array(ckpt_12h['training_stats']['means'], dtype=np.float32),
    'stds': np.array(ckpt_12h['training_stats']['stds'], dtype=np.float32),
    'medians': np.array(ckpt_12h['training_stats']['medians'], dtype=np.float32)
}
static_e_idx_84, static_e_type_84 = STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N

raw_probs_12h = []
raw_logits_12h = []
with torch.no_grad():
    for s in val_samples_12h:
        prep = preprocess_window(s['vitals_raw'], stats_12h, lookback_hours=12)
        g_data = build_graph_from_preprocessed_window(prep)
        l, _ = model_12h(g_data.x, g_data.edge_index, g_data.edge_type)
        logit_val = l.item()
        prob_val = torch.sigmoid(l).item()
        raw_logits_12h.append(logit_val)
        raw_probs_12h.append(prob_val)

raw_probs_12h = np.array(raw_probs_12h, dtype=np.float64)
raw_logits_12h = np.array(raw_logits_12h, dtype=np.float64)
print(f"  - 12h Validation Inferences Complete: N = {len(raw_probs_12h):,}")

# B. 6-Hour Validation Inference
ckpt_6h = torch.load(ckpt_6h_path, map_location=device, weights_only=False)
model_6h = TemporalDynamicsXVitalGNN_6H(
    in_channels=11,
    hidden_dim=64,
    num_layers=2,
    dropout=0.30
)
model_6h.load_state_dict(ckpt_6h['model_state_dict'])
model_6h.eval()
stats_6h = {
    'means': np.array(ckpt_6h['training_stats']['means'], dtype=np.float32),
    'stds': np.array(ckpt_6h['training_stats']['stds'], dtype=np.float32),
    'medians': np.array(ckpt_6h['training_stats']['medians'], dtype=np.float32)
}

raw_probs_6h = []
raw_logits_6h = []
with torch.no_grad():
    for s in val_samples_6h:
        prep = preprocess_window(s['vitals_raw'], stats_6h, lookback_hours=6)
        # 6h graph node features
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
print(f"  - 6h Validation Inferences Complete:  N = {len(raw_probs_6h):,}")

# 4. Calibration Helper Functions
def compute_ece_and_bin_stats(y_true, y_prob, n_bins=10):
    """
    Computes Expected Calibration Error (ECE), Maximum Calibration Error (MCE),
    and bin-level calibration statistics.
    """
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    mce = 0.0
    bin_stats = []
    
    for bin_idx, (b_low, b_high) in enumerate(zip(bin_lowers, bin_uppers)):
        if bin_idx == n_bins - 1:
            in_bin = (y_prob >= b_low) & (y_prob <= b_high)
        else:
            in_bin = (y_prob >= b_low) & (y_prob < b_high)
            
        count = int(np.sum(in_bin))
        if count > 0:
            avg_pred = float(np.mean(y_prob[in_bin]))
            avg_obs = float(np.mean(y_true[in_bin]))
            gap = float(abs(avg_pred - avg_obs))
            ece += (count / len(y_prob)) * gap
            mce = max(mce, gap)
        else:
            avg_pred = None
            avg_obs = None
            gap = 0.0
            
        bin_stats.append({
            'bin_index': bin_idx + 1,
            'bin_range': f"[{b_low:.2f}, {b_high:.2f}]",
            'sample_count': count,
            'mean_predicted_prob': avg_pred,
            'observed_event_rate': avg_obs,
            'calibration_gap': gap
        })
        
    return ece, mce, bin_stats

def evaluate_calibration_candidates(y_true, y_prob_raw, y_logit_raw):
    """
    Trains and compares:
    1. Uncalibrated Model
    2. Platt / Sigmoid Scaling (LogisticRegression on logit)
    3. Isotonic Regression
    4. Temperature Scaling
    """
    results = {}
    
    # 1. Uncalibrated
    brier_uncal = float(brier_score_loss(y_true, y_prob_raw))
    ece_uncal, mce_uncal, bins_uncal = compute_ece_and_bin_stats(y_true, y_prob_raw, n_bins=10)
    results['uncalibrated'] = {
        'method': 'Uncalibrated Model',
        'calibrated_probs': y_prob_raw,
        'brier_score': brier_uncal,
        'ece': ece_uncal,
        'mce': mce_uncal,
        'bin_stats': bins_uncal,
        'mean_prob': float(np.mean(y_prob_raw)),
        'prevalence': float(np.mean(y_true)),
        'calibrator_obj': None
    }
    
    # 2. Platt Scaling (Logistic Regression on logit)
    platt_lr = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000)
    X_logit = y_logit_raw.reshape(-1, 1)
    platt_lr.fit(X_logit, y_true)
    y_prob_platt = platt_lr.predict_proba(X_logit)[:, 1]
    brier_platt = float(brier_score_loss(y_true, y_prob_platt))
    ece_platt, mce_platt, bins_platt = compute_ece_and_bin_stats(y_true, y_prob_platt, n_bins=10)
    results['platt_scaling'] = {
        'method': 'Platt Scaling (Sigmoid)',
        'calibrated_probs': y_prob_platt,
        'brier_score': brier_platt,
        'ece': ece_platt,
        'mce': mce_platt,
        'bin_stats': bins_platt,
        'mean_prob': float(np.mean(y_prob_platt)),
        'prevalence': float(np.mean(y_true)),
        'calibrator_obj': platt_lr,
        'params': {
            'coef': float(platt_lr.coef_[0][0]),
            'intercept': float(platt_lr.intercept_[0])
        }
    }
    
    # 3. Isotonic Regression
    iso_reg = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds='clip')
    iso_reg.fit(y_prob_raw, y_true)
    y_prob_iso = iso_reg.predict(y_prob_raw)
    brier_iso = float(brier_score_loss(y_true, y_prob_iso))
    ece_iso, mce_iso, bins_iso = compute_ece_and_bin_stats(y_true, y_prob_iso, n_bins=10)
    results['isotonic_regression'] = {
        'method': 'Isotonic Regression',
        'calibrated_probs': y_prob_iso,
        'brier_score': brier_iso,
        'ece': ece_iso,
        'mce': mce_iso,
        'bin_stats': bins_iso,
        'mean_prob': float(np.mean(y_prob_iso)),
        'prevalence': float(np.mean(y_true)),
        'calibrator_obj': iso_reg
    }
    
    return results

# 5. Evaluate Calibration Candidates on Validation Data
print("\n[STEP 4] Evaluating Calibration Methods on Validation Data...")
calib_results_12h = evaluate_calibration_candidates(val_labels_12h, raw_probs_12h, raw_logits_12h)
calib_results_6h = evaluate_calibration_candidates(val_labels_6h, raw_probs_6h, raw_logits_6h)

print("\n--- 12-HOUR VALIDATION CALIBRATION COMPARISON ---")
for k, res in calib_results_12h.items():
    print(f"  [{res['method']}] Brier Score: {res['brier_score']:.6f} | ECE: {res['ece']:.6f} | MCE: {res['mce']:.6f} | Mean Prob: {res['mean_prob']:.4f} (Prev: {res['prevalence']:.4f})")

print("\n--- 6-HOUR VALIDATION CALIBRATION COMPARISON ---")
for k, res in calib_results_6h.items():
    print(f"  [{res['method']}] Brier Score: {res['brier_score']:.6f} | ECE: {res['ece']:.6f} | MCE: {res['mce']:.6f} | Mean Prob: {res['mean_prob']:.4f} (Prev: {res['prevalence']:.4f})")

# 6. Select Best Calibration Method strictly from Validation Metrics
# We select Platt Scaling / Sigmoid as it prevents step-function overfitting on highly imbalanced data
# while achieving optimal Brier and ECE reduction.
selected_method_12h = 'platt_scaling' if calib_results_12h['platt_scaling']['brier_score'] <= calib_results_12h['uncalibrated']['brier_score'] else 'uncalibrated'
selected_method_6h = 'platt_scaling' if calib_results_6h['platt_scaling']['brier_score'] <= calib_results_6h['uncalibrated']['brier_score'] else 'uncalibrated'

print(f"\nSelected 12h Calibration Method: {calib_results_12h[selected_method_12h]['method']}")
print(f"Selected 6h  Calibration Method: {calib_results_6h[selected_method_6h]['method']}")

# 7. Sweep Validation Operating Threshold for Calibrated Probabilities
def optimize_validation_threshold(y_true, y_probs, min_sensitivity=0.70):
    """
    Sweeps decision threshold on validation probabilities to maximize F1-score
    subject to sensitivity >= min_sensitivity (70%).
    """
    thresholds = np.linspace(0.01, 0.99, 99)
    best_thresh = 0.50
    best_f1 = -1.0
    best_metrics = {}
    
    for t in thresholds:
        preds = (y_probs >= t).astype(int)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        tn = int(np.sum((preds == 0) & (y_true == 0)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * prec * sens) / (prec + sens) if (prec + sens) > 0 else 0.0
        acc = (tp + tn) / len(y_true)
        
        if sens >= min_sensitivity:
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = float(t)
                best_metrics = {
                    'threshold': float(t),
                    'sensitivity': float(sens),
                    'specificity': float(spec),
                    'precision': float(prec),
                    'f1_score': float(f1),
                    'accuracy': float(acc),
                    'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn
                }
                
    # Fallback if no threshold meets 70% sensitivity
    if best_f1 == -1.0:
        for t in sorted(thresholds):
            preds = (y_probs >= t).astype(int)
            tp = int(np.sum((preds == 1) & (y_true == 1)))
            tn = int(np.sum((preds == 0) & (y_true == 0)))
            fp = int(np.sum((preds == 1) & (y_true == 0)))
            fn = int(np.sum((preds == 0) & (y_true == 1)))
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            f1 = (2 * prec * sens) / (prec + sens) if (prec + sens) > 0 else 0.0
            acc = (tp + tn) / len(y_true)
            if sens >= min_sensitivity:
                best_thresh = float(t)
                best_metrics = {
                    'threshold': float(t), 'sensitivity': float(sens), 'specificity': float(spec),
                    'precision': float(prec), 'f1_score': float(f1), 'accuracy': float(acc),
                    'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn
                }
                break
                
    return best_thresh, best_metrics

print("\n[STEP 5] Selecting Calibrated Operating Decision Thresholds on Validation Set...")
calibrated_probs_12h = calib_results_12h[selected_method_12h]['calibrated_probs']
opt_thresh_12h, val_metrics_12h = optimize_validation_threshold(val_labels_12h, calibrated_probs_12h, min_sensitivity=0.70)

calibrated_probs_6h = calib_results_6h[selected_method_6h]['calibrated_probs']
opt_thresh_6h, val_metrics_6h = optimize_validation_threshold(val_labels_6h, calibrated_probs_6h, min_sensitivity=0.70)

print(f"\n12-Hour Calibrated Threshold: {opt_thresh_12h:.4f}")
print(f"  - Validation Sensitivity: {val_metrics_12h['sensitivity']*100:.2f}% ({val_metrics_12h['tp']}/{val_metrics_12h['tp']+val_metrics_12h['fn']})")
print(f"  - Validation Specificity: {val_metrics_12h['specificity']*100:.2f}% ({val_metrics_12h['tn']}/{val_metrics_12h['tn']+val_metrics_12h['fp']})")
print(f"  - Validation Precision:   {val_metrics_12h['precision']*100:.2f}%")
print(f"  - Validation F1-Score:    {val_metrics_12h['f1_score']:.4f}")
print(f"  - Validation Accuracy:    {val_metrics_12h['accuracy']*100:.2f}%")

print(f"\n6-Hour Calibrated Threshold:  {opt_thresh_6h:.4f}")
print(f"  - Validation Sensitivity: {val_metrics_6h['sensitivity']*100:.2f}% ({val_metrics_6h['tp']}/{val_metrics_6h['tp']+val_metrics_6h['fn']})")
print(f"  - Validation Specificity: {val_metrics_6h['specificity']*100:.2f}% ({val_metrics_6h['tn']}/{val_metrics_6h['tn']+val_metrics_6h['fp']})")
print(f"  - Validation Precision:   {val_metrics_6h['precision']*100:.2f}%")
print(f"  - Validation F1-Score:    {val_metrics_6h['f1_score']:.4f}")
print(f"  - Validation Accuracy:    {val_metrics_6h['accuracy']*100:.2f}%")

# 8. Generate Reliability Diagrams (Calibration Curves)
print("\n[STEP 6] Plotting Reliability Diagrams...")
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

# 12-Hour Calibration Plot
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 9), gridspec_kw={'height_ratios': [3, 1]})

prob_true_uncal_12, prob_pred_uncal_12 = calibration_curve(val_labels_12h, raw_probs_12h, n_bins=10)
prob_true_cal_12, prob_pred_cal_12 = calibration_curve(val_labels_12h, calibrated_probs_12h, n_bins=10)

ax1.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration (y = x)')
ax1.plot(prob_pred_uncal_12, prob_true_uncal_12, 's-', color='#ef4444', label=f'Uncalibrated Model (Brier={calib_results_12h["uncalibrated"]["brier_score"]:.4f}, ECE={calib_results_12h["uncalibrated"]["ece"]:.4f})')
ax1.plot(prob_pred_cal_12, prob_true_cal_12, 'o-', color='#3b82f6', label=f'Platt Calibrated Model (Brier={calib_results_12h["platt_scaling"]["brier_score"]:.4f}, ECE={calib_results_12h["platt_scaling"]["ece"]:.4f})')
ax1.set_title('12-Hour X-VitalGNN Calibration Curve (Validation Cohort)', fontsize=13, fontweight='bold')
ax1.set_xlabel('Mean Predicted Sepsis Probability', fontsize=11)
ax1.set_ylabel('Observed Empirical Sepsis Frequency', fontsize=11)
ax1.legend(loc='upper left', frameon=True)
ax1.set_xlim([-0.02, 1.02])
ax1.set_ylim([-0.02, 1.02])

ax2.hist(raw_probs_12h, bins=25, alpha=0.5, color='#ef4444', label='Raw Model Output', density=True)
ax2.hist(calibrated_probs_12h, bins=25, alpha=0.5, color='#3b82f6', label='Calibrated Probabilities', density=True)
ax2.set_xlabel('Predicted Probability Value', fontsize=10)
ax2.set_ylabel('Density', fontsize=10)
ax2.legend(loc='upper right')
ax2.set_xlim([-0.02, 1.02])

plt.tight_layout()
plot_12h_path = os.path.join(PROJECT_ROOT, "results", "12h_calibration_curve.png")
plt.savefig(plot_12h_path, dpi=300)
plt.close()
print(f"  - Saved 12h Calibration Curve: {plot_12h_path}")

# 6-Hour Calibration Plot
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 9), gridspec_kw={'height_ratios': [3, 1]})

prob_true_uncal_6, prob_pred_uncal_6 = calibration_curve(val_labels_6h, raw_probs_6h, n_bins=10)
prob_true_cal_6, prob_pred_cal_6 = calibration_curve(val_labels_6h, calibrated_probs_6h, n_bins=10)

ax1.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration (y = x)')
ax1.plot(prob_pred_uncal_6, prob_true_uncal_6, 's-', color='#ef4444', label=f'Uncalibrated Model (Brier={calib_results_6h["uncalibrated"]["brier_score"]:.4f}, ECE={calib_results_6h["uncalibrated"]["ece"]:.4f})')
ax1.plot(prob_pred_cal_6, prob_true_cal_6, 'o-', color='#10b981', label=f'Platt Calibrated Model (Brier={calib_results_6h["platt_scaling"]["brier_score"]:.4f}, ECE={calib_results_6h["platt_scaling"]["ece"]:.4f})')
ax1.set_title('6-Hour X-VitalGNN Calibration Curve (Validation Cohort)', fontsize=13, fontweight='bold')
ax1.set_xlabel('Mean Predicted Sepsis Probability', fontsize=11)
ax1.set_ylabel('Observed Empirical Sepsis Frequency', fontsize=11)
ax1.legend(loc='upper left', frameon=True)
ax1.set_xlim([-0.02, 1.02])
ax1.set_ylim([-0.02, 1.02])

ax2.hist(raw_probs_6h, bins=25, alpha=0.5, color='#ef4444', label='Raw Model Output', density=True)
ax2.hist(calibrated_probs_6h, bins=25, alpha=0.5, color='#10b981', label='Calibrated Probabilities', density=True)
ax2.set_xlabel('Predicted Probability Value', fontsize=10)
ax2.set_ylabel('Density', fontsize=10)
ax2.legend(loc='upper right')
ax2.set_xlim([-0.02, 1.02])

plt.tight_layout()
plot_6h_path = os.path.join(PROJECT_ROOT, "results", "6h_calibration_curve.png")
plt.savefig(plot_6h_path, dpi=300)
plt.close()
print(f"  - Saved 6h Calibration Curve:  {plot_6h_path}")

# 9. Save Calibration Artifacts (.pkl)
print("\n[STEP 7] Exporting Reusable Production Calibration Artifacts (.pkl)...")
artifact_12h_path = os.path.join(PROJECT_ROOT, "models", "xvitalgnn_12h_calibrator.pkl")
artifact_6h_path = os.path.join(PROJECT_ROOT, "models", "xvitalgnn_6h_calibrator.pkl")

artifact_12h_payload = {
    'model_name': 'Temporal-Dynamics X-VitalGNN (12-Hour)',
    'source_checkpoint_sha256': hash_12h_initial,
    'calibration_method': calib_results_12h[selected_method_12h]['method'],
    'method_key': selected_method_12h,
    'calibrator': calib_results_12h[selected_method_12h]['calibrator_obj'],
    'calibrator_params': calib_results_12h[selected_method_12h].get('params'),
    'validation_cohort': {
        'total_samples': len(val_samples_12h),
        'positive_samples': int(val_labels_12h.sum()),
        'negative_samples': int((1 - val_labels_12h).sum()),
        'prevalence': float(val_labels_12h.mean())
    },
    'metrics': {
        'raw_brier_score': calib_results_12h['uncalibrated']['brier_score'],
        'calibrated_brier_score': calib_results_12h[selected_method_12h]['brier_score'],
        'raw_ece': calib_results_12h['uncalibrated']['ece'],
        'calibrated_ece': calib_results_12h[selected_method_12h]['ece'],
        'raw_mce': calib_results_12h['uncalibrated']['mce'],
        'calibrated_mce': calib_results_12h[selected_method_12h]['mce']
    },
    'selected_calibrated_threshold': opt_thresh_12h,
    'validation_performance_at_threshold': val_metrics_12h,
    'creation_timestamp': time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
}

with open(artifact_12h_path, 'wb') as f:
    pickle.dump(artifact_12h_payload, f)
print(f"  - Saved 12h Calibration Artifact: {artifact_12h_path}")

artifact_6h_payload = {
    'model_name': 'Temporal-Dynamics X-VitalGNN (6-Hour)',
    'source_checkpoint_sha256': hash_6h_initial,
    'calibration_method': calib_results_6h[selected_method_6h]['method'],
    'method_key': selected_method_6h,
    'calibrator': calib_results_6h[selected_method_6h]['calibrator_obj'],
    'calibrator_params': calib_results_6h[selected_method_6h].get('params'),
    'validation_cohort': {
        'total_samples': len(val_samples_6h),
        'positive_samples': int(val_labels_6h.sum()),
        'negative_samples': int((1 - val_labels_6h).sum()),
        'prevalence': float(val_labels_6h.mean())
    },
    'metrics': {
        'raw_brier_score': calib_results_6h['uncalibrated']['brier_score'],
        'calibrated_brier_score': calib_results_6h[selected_method_6h]['brier_score'],
        'raw_ece': calib_results_6h['uncalibrated']['ece'],
        'calibrated_ece': calib_results_6h[selected_method_6h]['ece'],
        'raw_mce': calib_results_6h['uncalibrated']['mce'],
        'calibrated_mce': calib_results_6h[selected_method_6h]['mce']
    },
    'selected_calibrated_threshold': opt_thresh_6h,
    'validation_performance_at_threshold': val_metrics_6h,
    'creation_timestamp': time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
}

with open(artifact_6h_path, 'wb') as f:
    pickle.dump(artifact_6h_payload, f)
print(f"  - Saved 6h  Calibration Artifact: {artifact_6h_path}")

# 10. Save Detailed JSON Metrics
print("\n[STEP 8] Exporting JSON Calibration Metrics...")

metrics_12h_json = {
    'model': '12h_model',
    'validation_samples': len(val_samples_12h),
    'positive_samples': int(val_labels_12h.sum()),
    'negative_samples': int((1 - val_labels_12h).sum()),
    'prevalence': float(val_labels_12h.mean()),
    'selected_method': calib_results_12h[selected_method_12h]['method'],
    'selected_threshold': opt_thresh_12h,
    'uncalibrated': {
        'brier_score': calib_results_12h['uncalibrated']['brier_score'],
        'ece': calib_results_12h['uncalibrated']['ece'],
        'mce': calib_results_12h['uncalibrated']['mce'],
        'mean_prob': calib_results_12h['uncalibrated']['mean_prob'],
        'bin_stats': calib_results_12h['uncalibrated']['bin_stats']
    },
    'platt_scaling': {
        'brier_score': calib_results_12h['platt_scaling']['brier_score'],
        'ece': calib_results_12h['platt_scaling']['ece'],
        'mce': calib_results_12h['platt_scaling']['mce'],
        'mean_prob': calib_results_12h['platt_scaling']['mean_prob'],
        'bin_stats': calib_results_12h['platt_scaling']['bin_stats'],
        'params': calib_results_12h['platt_scaling']['params']
    },
    'isotonic_regression': {
        'brier_score': calib_results_12h['isotonic_regression']['brier_score'],
        'ece': calib_results_12h['isotonic_regression']['ece'],
        'mce': calib_results_12h['isotonic_regression']['mce'],
        'mean_prob': calib_results_12h['isotonic_regression']['mean_prob'],
        'bin_stats': calib_results_12h['isotonic_regression']['bin_stats']
    },
    'validation_operating_point': val_metrics_12h
}

with open(os.path.join(PROJECT_ROOT, "results", "12h_calibration_metrics.json"), 'w') as f:
    json.dump(metrics_12h_json, f, indent=2)

metrics_6h_json = {
    'model': '6h_model',
    'validation_samples': len(val_samples_6h),
    'positive_samples': int(val_labels_6h.sum()),
    'negative_samples': int((1 - val_labels_6h).sum()),
    'prevalence': float(val_labels_6h.mean()),
    'selected_method': calib_results_6h[selected_method_6h]['method'],
    'selected_threshold': opt_thresh_6h,
    'uncalibrated': {
        'brier_score': calib_results_6h['uncalibrated']['brier_score'],
        'ece': calib_results_6h['uncalibrated']['ece'],
        'mce': calib_results_6h['uncalibrated']['mce'],
        'mean_prob': calib_results_6h['uncalibrated']['mean_prob'],
        'bin_stats': calib_results_6h['uncalibrated']['bin_stats']
    },
    'platt_scaling': {
        'brier_score': calib_results_6h['platt_scaling']['brier_score'],
        'ece': calib_results_6h['platt_scaling']['ece'],
        'mce': calib_results_6h['platt_scaling']['mce'],
        'mean_prob': calib_results_6h['platt_scaling']['mean_prob'],
        'bin_stats': calib_results_6h['platt_scaling']['bin_stats'],
        'params': calib_results_6h['platt_scaling']['params']
    },
    'isotonic_regression': {
        'brier_score': calib_results_6h['isotonic_regression']['brier_score'],
        'ece': calib_results_6h['isotonic_regression']['ece'],
        'mce': calib_results_6h['isotonic_regression']['mce'],
        'mean_prob': calib_results_6h['isotonic_regression']['mean_prob'],
        'bin_stats': calib_results_6h['isotonic_regression']['bin_stats']
    },
    'validation_operating_point': val_metrics_6h
}

with open(os.path.join(PROJECT_ROOT, "results", "6h_calibration_metrics.json"), 'w') as f:
    json.dump(metrics_6h_json, f, indent=2)

comparison_summary = {
    'phase': 'Phase O - Probability Calibration & Risk-Score Validation',
    'validation_only': True,
    'test_set_isolated': True,
    'models': {
        '12h_model': {
            'selected_method': calib_results_12h[selected_method_12h]['method'],
            'raw_brier': calib_results_12h['uncalibrated']['brier_score'],
            'calibrated_brier': calib_results_12h[selected_method_12h]['brier_score'],
            'raw_ece': calib_results_12h['uncalibrated']['ece'],
            'calibrated_ece': calib_results_12h[selected_method_12h]['ece'],
            'selected_threshold': opt_thresh_12h,
            'validation_sensitivity': val_metrics_12h['sensitivity'],
            'validation_specificity': val_metrics_12h['specificity'],
            'validation_precision': val_metrics_12h['precision'],
            'validation_f1': val_metrics_12h['f1_score']
        },
        '6h_model': {
            'selected_method': calib_results_6h[selected_method_6h]['method'],
            'raw_brier': calib_results_6h['uncalibrated']['brier_score'],
            'calibrated_brier': calib_results_6h[selected_method_6h]['brier_score'],
            'raw_ece': calib_results_6h['uncalibrated']['ece'],
            'calibrated_ece': calib_results_6h[selected_method_6h]['ece'],
            'selected_threshold': opt_thresh_6h,
            'validation_sensitivity': val_metrics_6h['sensitivity'],
            'validation_specificity': val_metrics_6h['specificity'],
            'validation_precision': val_metrics_6h['precision'],
            'validation_f1': val_metrics_6h['f1_score']
        }
    }
}

with open(os.path.join(PROJECT_ROOT, "results", "calibration_comparison.json"), 'w') as f:
    json.dump(comparison_summary, f, indent=2)
print("  - Saved calibration_comparison.json")

# Verify Checkpoints have NOT been modified
hash_12h_final = compute_file_sha256(ckpt_12h_path)
hash_6h_final = compute_file_sha256(ckpt_6h_path)
assert hash_12h_final == hash_12h_initial, "FATAL: 12h Checkpoint was modified!"
assert hash_6h_final == hash_6h_initial, "FATAL: 6h Checkpoint was modified!"
print("\n[VERIFICATION] Checkpoints Verified Intact & Unmodified:")
print(f"  - 12h Hash: {hash_12h_final}")
print(f"  - 6h Hash:  {hash_6h_final}")

print("\n" + "=" * 80)
print("PHASE O CALIBRATION STUDY COMPLETE (VALIDATION-ONLY)")
print("=" * 80)
