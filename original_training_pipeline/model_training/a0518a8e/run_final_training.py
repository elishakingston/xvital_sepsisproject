import sys
import os
import time
import json
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve
)
from torch_geometric.loader import DataLoader

# Add project root to sys.path
PROJECT_ROOT = r"c:\Users\srikr\OneDrive\Desktop\project"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    DATASET_FILENAME, VITAL_SIGNS, NUM_VITALS, LOOKBACK_HOURS,
    PREDICTION_HORIZON, NUM_NODES, NODE_FEATURE_DIM, RANDOM_SEED,
    TOTAL_UNDIRECTED_EDGES, TOTAL_DIRECTED_EDGES, HIDDEN_DIM,
    NUM_RGCN_LAYERS, DROPOUT, LEARNING_RATE, WEIGHT_DECAY,
    BATCH_SIZE, MAX_EPOCHS, EARLY_STOPPING_PATIENCE, FOCAL_GAMMA,
    FOCAL_ALPHA, MODEL_CHECKPOINT_PATH, RESULTS_DIR, DEVICE
)
from src.preprocessing import (
    load_and_clean_dataset, fit_training_statistics
)
from src.temporal_features import (
    extract_temporal_sample_windows, preprocess_window
)
from src.graph_builder import (
    build_graph_from_preprocessed_window, STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N
)
from src.model import TemporalDynamicsXVitalGNN
from src.losses import FocalLoss
from src.evaluation import evaluate_loader

# Ensure reproducibility
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

os.makedirs(os.path.dirname(MODEL_CHECKPOINT_PATH), exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

print("=" * 80)
print(f"STARTING FINAL X-VITALGNN TRAINING ON DEVICE: {DEVICE}")
print("=" * 80)

# 1. Load Dataset & Extract 12h Windows
df_vitals = load_and_clean_dataset()
raw_samples = extract_temporal_sample_windows(df_vitals, lookback_hours=LOOKBACK_HOURS, horizon_hours=PREDICTION_HORIZON)

# 2. Patient Stratification (70% Train, 15% Val, 15% Test)
patient_status = {}
for s in raw_samples:
    patient_status[s['patient_id']] = max(patient_status.get(s['patient_id'], 0), s['label'])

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

# 3. Fit Statistics ONLY on Training Samples
train_stats = fit_training_statistics([s['vitals_raw'] for s in train_samples])

# 4. Build Graphs
train_graphs = []
val_graphs = []
test_graphs = []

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
    if split_name == 'train':
        train_graphs.append(g)
    elif split_name == 'val':
        val_graphs.append(g)
    else:
        test_graphs.append(g)

train_loader = DataLoader(train_graphs, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_graphs, batch_size=512, shuffle=False)
test_loader = DataLoader(test_graphs, batch_size=512, shuffle=False)

print(f"Graphs Prepared: Train={len(train_graphs):,}, Val={len(val_graphs):,}, Test={len(test_graphs):,}")

# 5. Initialize Model, Loss, Optimizer
model = TemporalDynamicsXVitalGNN(
    in_channels=NODE_FEATURE_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_RGCN_LAYERS,
    num_relations=2,
    dropout=DROPOUT
).to(DEVICE)

num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model Initialized: {num_params:,} trainable parameters.")

criterion = FocalLoss(alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA)
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# 6. Training Loop with Validation Early Stopping
best_val_auprc = 0.0
best_val_auroc = 0.0
best_epoch = 0
best_model_state = None
epochs_no_improve = 0

history = {
    'epoch': [], 'train_loss': [], 'train_auroc': [], 'train_auprc': [],
    'val_loss': [], 'val_auroc': [], 'val_auprc': [],
    'val_acc': [], 'val_sens': [], 'val_spec': [], 'val_prec': [], 'val_f1': []
}

start_time = time.time()

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    total_loss = 0.0
    all_train_probs = []
    all_train_labels = []
    
    for batch in train_loader:
        batch = batch.to(DEVICE)
        optimizer.zero_grad()
        logits, _ = model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
        loss = criterion(logits, batch.y.float())
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * batch.num_graphs
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        all_train_probs.extend(probs)
        all_train_labels.extend(batch.y.cpu().numpy())
        
    avg_train_loss = total_loss / len(train_graphs)
    train_auroc = roc_auc_score(all_train_labels, all_train_probs)
    train_auprc = average_precision_score(all_train_labels, all_train_probs)
    
    # Evaluate Validation Set
    val_res = evaluate_loader(model, val_loader, criterion=criterion, threshold=0.36, device=DEVICE)
    
    history['epoch'].append(epoch)
    history['train_loss'].append(avg_train_loss)
    history['train_auroc'].append(train_auroc)
    history['train_auprc'].append(train_auprc)
    history['val_loss'].append(val_res['loss'])
    history['val_auroc'].append(val_res['auroc'])
    history['val_auprc'].append(val_res['auprc'])
    history['val_acc'].append(val_res['acc'])
    history['val_sens'].append(val_res['rec'])
    history['val_spec'].append(val_res['spec'])
    history['val_prec'].append(val_res['prec'])
    history['val_f1'].append(val_res['f1'])
    
    print(f"Epoch {epoch:02d}/{MAX_EPOCHS} | Train Loss: {avg_train_loss:.4f}, AUROC: {train_auroc:.4f}, AUPRC: {train_auprc:.4f} | "
          f"Val Loss: {val_res['loss']:.4f}, Val AUROC: {val_res['auroc']:.4f}, Val AUPRC: {val_res['auprc']:.4f}")
    
    # Primary: Val AUPRC, Secondary: Val AUROC
    is_better = (val_res['auprc'] > best_val_auprc) or (np.isclose(val_res['auprc'], best_val_auprc, atol=1e-4) and val_res['auroc'] > best_val_auroc)
    
    if is_better:
        best_val_auprc = val_res['auprc']
        best_val_auroc = val_res['auroc']
        best_epoch = epoch
        best_model_state = copy.deepcopy(model.state_dict())
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1
        
    if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
        print(f"\nEarly stopping triggered at Epoch {epoch}. Restoring weights from Best Epoch {best_epoch}.")
        break

training_time = time.time() - start_time
print(f"\nTraining Completed in {training_time:.2f} seconds. Best Epoch: {best_epoch}")

# Load Best Validation Model
model.load_state_dict(best_model_state)
model.eval()

# 7. Validation Threshold Calibration (0.20 to 0.50)
print("\n" + "=" * 80)
print("RUNNING VALIDATION THRESHOLD CALIBRATION (STRICTLY ON VALIDATION SET)")
print("=" * 80)

val_probs = []
val_labels = []
with torch.no_grad():
    for batch in val_loader:
        batch = batch.to(DEVICE)
        logits, _ = model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
        val_probs.extend(torch.sigmoid(logits).cpu().numpy())
        val_labels.extend(batch.y.cpu().numpy())

val_probs = np.array(val_probs)
val_labels = np.array(val_labels)

calib_thresholds = np.arange(0.20, 0.52, 0.02)
calib_results = []

for th in calib_thresholds:
    th = round(float(th), 2)
    preds = (val_probs >= th).astype(int)
    acc = accuracy_score(val_labels, preds)
    prec = precision_score(val_labels, preds, zero_division=0)
    sens = recall_score(val_labels, preds, zero_division=0)
    cm = confusion_matrix(val_labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = f1_score(val_labels, preds, zero_division=0)
    
    calib_results.append({
        'Threshold': th,
        'Accuracy': acc,
        'Precision': prec,
        'Sensitivity': sens,
        'Specificity': spec,
        'F1-Score': f1,
        'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn
    })

df_calib = pd.DataFrame(calib_results)
print(df_calib[['Threshold', 'Accuracy', 'Precision', 'Sensitivity', 'Specificity', 'F1-Score', 'TP', 'FP', 'TN', 'FN']].to_string(index=False))

# Select threshold: Maximize F1 subject to Sensitivity >= 70%
eligible = [r for r in calib_results if r['Sensitivity'] >= 0.70]
if eligible:
    best_th_row = max(eligible, key=lambda r: (r['F1-Score'], r['Specificity']))
else:
    best_th_row = max(calib_results, key=lambda r: (r['Sensitivity'], r['F1-Score']))

LOCKED_THRESHOLD = best_th_row['Threshold']
print(f"\n>>> LOCKED VALIDATION THRESHOLD = {LOCKED_THRESHOLD:.2f} <<<")
print(f"Validation Metrics at Locked Threshold:")
print(f"  - Accuracy:    {best_th_row['Accuracy']*100:.2f}%")
print(f"  - Sensitivity: {best_th_row['Sensitivity']*100:.2f}%")
print(f"  - Specificity: {best_th_row['Specificity']*100:.2f}%")
print(f"  - Precision:   {best_th_row['Precision']*100:.2f}%")
print(f"  - F1-Score:    {best_th_row['F1-Score']:.4f}")

# 8. Save Comprehensive Checkpoint to models/xvitalgnn_final.pt
checkpoint_data = {
    'model_state_dict': model.state_dict(),
    'model_config': {
        'in_channels': NODE_FEATURE_DIM,
        'hidden_dim': HIDDEN_DIM,
        'num_layers': NUM_RGCN_LAYERS,
        'num_relations': 2,
        'dropout': DROPOUT
    },
    'graph_config': {
        'lookback_hours': LOOKBACK_HOURS,
        'prediction_horizon_hours': PREDICTION_HORIZON,
        'num_nodes': NUM_NODES,
        'num_undirected_edges': TOTAL_UNDIRECTED_EDGES,
        'num_directed_edges': TOTAL_DIRECTED_EDGES,
        'vital_signs': VITAL_SIGNS
    },
    'training_stats': {
        'means': train_stats['means'].tolist(),
        'stds': train_stats['stds'].tolist(),
        'medians': train_stats['medians'].tolist()
    },
    'decision_threshold': LOCKED_THRESHOLD,
    'validation_performance': {
        'best_epoch': best_epoch,
        'val_auroc': best_val_auroc,
        'val_auprc': best_val_auprc,
        'val_f1': best_th_row['F1-Score'],
        'val_sens': best_th_row['Sensitivity'],
        'val_spec': best_th_row['Specificity']
    },
    'metadata': {
        'random_seed': RANDOM_SEED,
        'training_time_seconds': training_time,
        'trainable_parameters': num_params,
        'device': str(DEVICE)
    }
}

torch.save(checkpoint_data, MODEL_CHECKPOINT_PATH)
print(f"\nCheckpoint successfully saved to {MODEL_CHECKPOINT_PATH}")

# 9. FINAL HELD-OUT TEST EVALUATION (EXACTLY ONCE)
print("\n" + "=" * 80)
print("FINAL HELD-OUT TEST EVALUATION (EXACTLY ONCE)")
print("=" * 80)

test_probs = []
test_labels = []
with torch.no_grad():
    for batch in test_loader:
        batch = batch.to(DEVICE)
        logits, _ = model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
        test_probs.extend(torch.sigmoid(logits).cpu().numpy())
        test_labels.extend(batch.y.cpu().numpy())

test_probs = np.array(test_probs)
test_labels = np.array(test_labels)

test_preds = (test_probs >= LOCKED_THRESHOLD).astype(int)

test_acc = accuracy_score(test_labels, test_preds)
test_prec = precision_score(test_labels, test_preds, zero_division=0)
test_sens = recall_score(test_labels, test_preds, zero_division=0)
test_f1 = f1_score(test_labels, test_preds, zero_division=0)
test_cm = confusion_matrix(test_labels, test_preds, labels=[0, 1])
tn, fp, fn, tp = test_cm.ravel()
test_spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
test_auroc = roc_auc_score(test_labels, test_probs)
test_auprc = average_precision_score(test_labels, test_probs)
pos_prevalence = test_labels.mean()

print(f"Test Accuracy:    {test_acc*100:.2f}%")
print(f"Test Sensitivity: {test_sens*100:.2f}% ({tp}/{tp+fn})")
print(f"Test Specificity: {test_spec*100:.2f}% ({tn}/{tn+fp})")
print(f"Test Precision:   {test_prec*100:.2f}% ({tp}/{tp+fp})")
print(f"Test F1-Score:    {test_f1:.4f}")
print(f"Test AUROC:       {test_auroc:.4f}")
print(f"Test AUPRC:       {test_auprc:.4f} (Random Baseline: {pos_prevalence:.4f})")
print(f"Confusion Matrix: TP={tp}, TN={tn}, FP={fp}, FN={fn}")

# 10. Generate and Save Visualizations
# A. Training Curves
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.plot(history['epoch'], history['train_loss'], label='Train Loss', color='blue')
plt.plot(history['epoch'], history['val_loss'], label='Val Loss', color='orange')
plt.title('Training & Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Focal Loss')
plt.legend()

plt.subplot(1, 3, 2)
plt.plot(history['epoch'], history['train_auroc'], label='Train AUROC', color='blue')
plt.plot(history['epoch'], history['val_auroc'], label='Val AUROC', color='green')
plt.title('AUROC Trajectory')
plt.xlabel('Epoch')
plt.ylabel('AUROC')
plt.legend()

plt.subplot(1, 3, 3)
plt.plot(history['epoch'], history['train_auprc'], label='Train AUPRC', color='blue')
plt.plot(history['epoch'], history['val_auprc'], label='Val AUPRC', color='red')
plt.title('AUPRC Trajectory')
plt.xlabel('Epoch')
plt.ylabel('AUPRC')
plt.legend()

plt.tight_layout()
train_curve_path = os.path.join(RESULTS_DIR, "training_curves.png")
plt.savefig(train_curve_path, dpi=150)
plt.close()

# B. Confusion Matrix
plt.figure(figsize=(6, 5))
sns.heatmap(
    test_cm, annot=True, fmt='d', cmap='Blues', cbar=False,
    xticklabels=['Pred Non-Sepsis', 'Pred Sepsis'],
    yticklabels=['Actual Non-Sepsis', 'Actual Sepsis'],
    annot_kws={'size': 14, 'weight': 'bold'}
)
plt.title(f'Final Test Confusion Matrix (Threshold = {LOCKED_THRESHOLD:.2f})', fontweight='bold')
cm_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
plt.close()

# C. ROC Curve
fpr, tpr, _ = roc_curve(test_labels, test_probs)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color='#1f77b4', linewidth=2.5, label=f'X-VitalGNN (AUROC = {test_auroc:.4f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--', label='Random Chance (0.50)')
plt.plot([1 - test_spec], [test_sens], marker='o', markersize=9, color='red', label=f'Operating Point (Th={LOCKED_THRESHOLD:.2f})')
plt.title('Test Receiver Operating Characteristic (ROC)', fontweight='bold')
plt.xlabel('False Positive Rate (1 - Specificity)')
plt.ylabel('True Positive Rate (Sensitivity)')
plt.legend(loc='lower right')
roc_path = os.path.join(RESULTS_DIR, "roc_curve.png")
plt.savefig(roc_path, dpi=150)
plt.close()

# D. Precision-Recall Curve
prec_curve, rec_curve, _ = precision_recall_curve(test_labels, test_probs)
plt.figure(figsize=(6, 5))
plt.plot(rec_curve, prec_curve, color='#d62728', linewidth=2.5, label=f'X-VitalGNN (AUPRC = {test_auprc:.4f})')
plt.plot([0, 1], [pos_prevalence, pos_prevalence], color='gray', linestyle='--', label=f'Prevalence ({pos_prevalence:.4f})')
plt.plot([test_sens], [test_prec], marker='o', markersize=9, color='blue', label=f'Operating Point (Th={LOCKED_THRESHOLD:.2f})')
plt.title('Test Precision-Recall Curve (PRC)', fontweight='bold')
plt.xlabel('Recall (Sensitivity)')
plt.ylabel('Precision')
plt.legend(loc='upper right')
pr_path = os.path.join(RESULTS_DIR, "pr_curve.png")
plt.savefig(pr_path, dpi=150)
plt.close()

# 11. Save Final Metrics JSON
final_metrics_data = {
    'training': {
        'best_epoch': int(best_epoch),
        'training_time_seconds': float(training_time),
        'device': str(DEVICE),
        'trainable_parameters': int(num_params),
        'val_auroc': float(best_val_auroc),
        'val_auprc': float(best_val_auprc),
        'locked_threshold': float(LOCKED_THRESHOLD),
        'val_sensitivity': float(best_th_row['Sensitivity']),
        'val_specificity': float(best_th_row['Specificity']),
        'val_precision': float(best_th_row['Precision']),
        'val_f1': float(best_th_row['F1-Score'])
    },
    'test_evaluation': {
        'accuracy': float(test_acc),
        'sensitivity': float(test_sens),
        'specificity': float(test_spec),
        'precision': float(test_prec),
        'f1_score': float(test_f1),
        'auroc': float(test_auroc),
        'auprc': float(test_auprc),
        'prevalence': float(pos_prevalence),
        'confusion_matrix': {
            'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn)
        }
    },
    'benchmarks': {
        'baseline_6h': {
            'accuracy': 0.6211, 'sensitivity': 0.7344, 'specificity': 0.6198,
            'precision': 0.0220, 'f1': 0.0427, 'auroc': 0.7170, 'auprc': 0.0365
        },
        'previous_12h': {
            'accuracy': 0.6534, 'sensitivity': 0.6949, 'specificity': 0.6525,
            'precision': 0.0451, 'f1': 0.0847, 'auroc': 0.7454, 'auprc': 0.0768
        },
        'current_final_12h': {
            'accuracy': float(test_acc), 'sensitivity': float(test_sens), 'specificity': float(test_spec),
            'precision': float(test_prec), 'f1': float(test_f1), 'auroc': float(test_auroc), 'auprc': float(test_auprc)
        }
    }
}

metrics_json_path = os.path.join(RESULTS_DIR, "final_metrics.json")
with open(metrics_json_path, "w") as f:
    json.dump(final_metrics_data, f, indent=2)

print(f"\nFinal metrics JSON saved to {metrics_json_path}")
