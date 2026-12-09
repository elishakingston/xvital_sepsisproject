"""
Model Evaluation and Clinical Performance Metrics for X-VitalGNN.
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve
)
from src.config import DEVICE, DECISION_THRESHOLD

def evaluate_loader(model, loader, criterion=None, threshold=DECISION_THRESHOLD, device=DEVICE):
    """
    Evaluates model on a PyG DataLoader and computes all clinical metrics.
    """
    model.eval()
    all_probs = []
    all_labels = []
    total_loss = 0.0
    total_graphs = 0
    
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits, _ = model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
            if criterion is not None:
                loss = criterion(logits, batch.y.float())
                total_loss += loss.item() * batch.num_graphs
            total_graphs += batch.num_graphs
            
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(batch.y.cpu().numpy())
            
    avg_loss = total_loss / total_graphs if total_graphs > 0 else 0.0
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    all_preds = (all_probs >= threshold).astype(int)
    
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    try:
        auroc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auroc = 0.50
        
    try:
        auprc = average_precision_score(all_labels, all_probs)
    except ValueError:
        auprc = 0.0
        
    return {
        'loss': avg_loss, 'acc': acc, 'prec': prec, 'rec': rec,
        'spec': spec, 'f1': f1, 'auroc': auroc, 'auprc': auprc,
        'probs': all_probs, 'labels': all_labels, 'preds': all_preds,
        'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn),
        'cm': cm
    }
