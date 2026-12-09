"""
Training Engine with Early Stopping and Checkpointing for X-VitalGNN.
"""

import copy
import torch
from src.evaluation import evaluate_loader
from src.config import DEVICE, LEARNING_RATE, WEIGHT_DECAY, MAX_EPOCHS, EARLY_STOPPING_PATIENCE, DECISION_THRESHOLD

def train_xvitalgnn(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer=None,
    max_epochs=MAX_EPOCHS,
    patience=EARLY_STOPPING_PATIENCE,
    val_threshold=DECISION_THRESHOLD,
    device=DEVICE
):
    """
    Executes visible epoch-by-epoch training with early stopping on validation AUROC/AUPRC.
    """
    if optimizer is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        
    best_val_auroc = 0.0
    best_val_auprc = 0.0
    best_epoch = 0
    best_state = None
    best_val_metrics = None
    epochs_no_imp = 0
    
    history = {
        'train_loss': [], 'val_loss': [], 'val_auroc': [],
        'val_auprc': [], 'val_f1': [], 'val_sens': [], 'val_spec': []
    }
    
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_train_loss = 0.0
        total_train_graphs = 0
        
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits, _ = model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
            loss = criterion(logits, batch.y.float())
            loss.backward()
            optimizer.step()
            
            total_train_loss += loss.item() * batch.num_graphs
            total_train_graphs += batch.num_graphs
            
        avg_train_loss = total_train_loss / total_train_graphs
        val_metrics = evaluate_loader(model, val_loader, criterion, threshold=val_threshold, device=device)
        
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(val_metrics['loss'])
        history['val_auroc'].append(val_metrics['auroc'])
        history['val_auprc'].append(val_metrics['auprc'])
        history['val_f1'].append(val_metrics['f1'])
        history['val_sens'].append(val_metrics['rec'])
        history['val_spec'].append(val_metrics['spec'])
        
        print(f"Epoch {epoch:02d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f} | Val AUROC: {val_metrics['auroc']:.4f} | Val AUPRC: {val_metrics['auprc']:.4f} | Val Sens: {val_metrics['rec']*100:.2f}% | Val Spec: {val_metrics['spec']*100:.2f}% | Val F1: {val_metrics['f1']:.4f}")
        
        # Primary: AUROC / AUPRC
        if val_metrics['auroc'] > best_val_auroc:
            best_val_auroc = val_metrics['auroc']
            best_val_auprc = val_metrics['auprc']
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_val_metrics = val_metrics
            epochs_no_imp = 0
        else:
            epochs_no_imp += 1
            
        if epochs_no_imp >= patience:
            print(f"\nEarly stopping triggered at epoch {epoch}. Restoring weights from Epoch {best_epoch}.")
            break
            
    model.load_state_dict(best_state)
    return model, best_val_metrics, best_epoch, history
