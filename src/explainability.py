"""
Model-Specific Explainability Engine for the 84-Node X-VitalGNN Architecture.
Computes Node Importance, Edge Importance, and Feature Attribution.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.nn import global_mean_pool, global_max_pool
from src.config import (
    NUM_NODES, NUM_VITALS, LOOKBACK_HOURS, VITAL_SIGNS,
    TIME_LABELS_12H, DEVICE
)

FEATURE_NAMES = [
    "Normalized Vital Value",
    "Missingness Mask",
    "Temporal Coordinate",
    "Temporal Delta",
    "Vital Identity: HR",
    "Vital Identity: O2Sat",
    "Vital Identity: Temp",
    "Vital Identity: SBP",
    "Vital Identity: MAP",
    "Vital Identity: DBP",
    "Vital Identity: Resp"
]

def explain_graph(model, graph_data, target_class=1, steps=20, device=DEVICE):
    """
    Computes model-specific Node, Edge, and Feature Importance using Integrated Gradients 
    and Edge Sensitivity for the 84-node RGCN architecture.
    """
    model.eval()
    x = graph_data.x.clone().detach().to(device)
    edge_index = graph_data.edge_index.clone().detach().to(device)
    edge_type = graph_data.edge_type.clone().detach().to(device)
    batch = torch.zeros(x.size(0), dtype=torch.long, device=device)
    
    # 1. Baseline prediction before explanation
    with torch.no_grad():
        orig_logit, _ = model(x, edge_index, edge_type, batch)
        orig_prob = torch.sigmoid(orig_logit).item()
        
    # 2. Integrated Gradients for Node & Feature Importance
    baseline_x = torch.zeros_like(x)
    accum_grad = torch.zeros_like(x)
    
    for alpha in np.linspace(0.0, 1.0, steps):
        x_step = baseline_x + alpha * (x - baseline_x)
        x_step.requires_grad_(True)
        
        logit, _ = model(x_step, edge_index, edge_type, batch)
        prob = torch.sigmoid(logit)
        score = prob if target_class == 1 else (1.0 - prob)
        
        grad = torch.autograd.grad(score, x_step)[0]
        accum_grad += grad
        
    avg_grad = accum_grad / steps
    feat_attr = (x - baseline_x) * avg_grad  # [84, 11]
    
    # Node Importance: L2 norm of feature attributions per node
    node_importance = torch.norm(feat_attr, dim=1).detach().cpu().numpy()
    if node_importance.sum() > 0:
        node_importance = node_importance / node_importance.sum()
        
    # Feature Importance: Mean absolute attribution across all nodes
    feature_importance = torch.abs(feat_attr).mean(dim=0).detach().cpu().numpy()
    if feature_importance.sum() > 0:
        feature_importance = feature_importance / feature_importance.sum()
        
    # 3. Edge Importance using Edge Mask Optimization
    num_edges = edge_index.size(1)
    edge_mask = nn.Parameter(torch.ones(num_edges, device=device) * 0.5)
    opt_edge = optim.Adam([edge_mask], lr=0.05)
    
    for _ in range(25):
        opt_edge.zero_grad()
        m = torch.sigmoid(edge_mask)
        
        h1 = model.convs[0](x, edge_index, edge_type)
        h1 = model.relus[0](h1)
        h1 = model.drops[0](h1)
        
        h2 = model.convs[1](h1, edge_index, edge_type)
        h2 = model.relus[1](h2)
        h2 = model.drops[1](h2)
        
        mean_p = global_mean_pool(h2, batch)
        max_p = global_max_pool(h2, batch)
        emb = torch.cat([mean_p, max_p], dim=1)
        out = model.fc1(emb)
        out = model.relu_fc(out)
        out = model.drop_fc(out)
        logit_m = model.fc2(out).squeeze(-1)
        prob_m = torch.sigmoid(logit_m)
        
        pred_loss = -torch.log(prob_m + 1e-8) if target_class == 1 else -torch.log(1.0 - prob_m + 1e-8)
        mask_loss = 0.005 * torch.sum(m) + 0.001 * torch.sum(-m * torch.log(m + 1e-8) - (1-m) * torch.log(1-m + 1e-8))
        loss = pred_loss + mask_loss
        loss.backward()
        opt_edge.step()
        
    edge_importance = torch.sigmoid(edge_mask).detach().cpu().numpy()
    if edge_importance.sum() > 0:
        edge_importance = edge_importance / edge_importance.sum()
        
    # Verify prediction preservation
    with torch.no_grad():
        post_logit, _ = model(x, edge_index, edge_type, batch)
        post_prob = torch.sigmoid(post_logit).item()
        
    assert np.isclose(orig_prob, post_prob, atol=1e-5), "Prediction altered during explanation!"
    
    return {
        'orig_prob': orig_prob,
        'post_prob': post_prob,
        'node_importance': node_importance,
        'feature_importance': feature_importance,
        'edge_importance': edge_importance
    }

def format_node_importance_table(node_importance, top_k=10):
    """
    Formats the top-k influential nodes table with time and vital mapping.
    """
    node_rows = []
    for i in range(NUM_NODES):
        t_idx = i // NUM_VITALS
        v_idx = i % NUM_VITALS
        node_rows.append({
            'Node Index': i,
            'Time': TIME_LABELS_12H[t_idx],
            'Vital Sign': VITAL_SIGNS[v_idx],
            'Node Importance': node_importance[i]
        })
    df_nodes = pd.DataFrame(node_rows).sort_values(by='Node Importance', ascending=False).reset_index(drop=True)
    df_nodes['Rank'] = range(1, len(df_nodes) + 1)
    df_nodes['Node Importance'] = df_nodes['Node Importance'].map(lambda x: f"{x:.4f}")
    return df_nodes[['Rank', 'Node Index', 'Time', 'Vital Sign', 'Node Importance']].head(top_k)

def format_edge_importance_table(edge_importance, edge_index, edge_type, top_k=10):
    """
    Formats the top-k influential edges table.
    """
    edge_index_np = edge_index.cpu().numpy()
    edge_type_np = edge_type.cpu().numpy()
    edge_rows = []
    
    for idx in range(edge_index_np.shape[1]):
        u, w = edge_index_np[0, idx], edge_index_np[1, idx]
        if u < w:
            t_u, v_u = u // NUM_VITALS, u % NUM_VITALS
            t_w, v_w = w // NUM_VITALS, w % NUM_VITALS
            e_type = edge_type_np[idx]
            e_type_str = "Temporal (Type 0)" if e_type == 0 else "Cross-Vital (Type 1)"
            rel_str = f"{VITAL_SIGNS[v_u]} ({TIME_LABELS_12H[t_u]}) <-> {VITAL_SIGNS[v_w]} ({TIME_LABELS_12H[t_w]})"
            imp = edge_importance[idx] + edge_importance[idx + 1] if idx + 1 < len(edge_importance) else edge_importance[idx]
            edge_rows.append({
                'Source': f"{VITAL_SIGNS[v_u]}_{TIME_LABELS_12H[t_u]} (Node {u})",
                'Target': f"{VITAL_SIGNS[v_w]}_{TIME_LABELS_12H[t_w]} (Node {w})",
                'Edge Type': e_type_str,
                'Relationship': rel_str,
                'Importance': imp
            })
            
    df_edges = pd.DataFrame(edge_rows).sort_values(by='Importance', ascending=False).reset_index(drop=True)
    df_edges['Rank'] = range(1, len(df_edges) + 1)
    df_edges['Importance'] = df_edges['Importance'].map(lambda x: f"{x:.4f}")
    return df_edges[['Rank', 'Source', 'Target', 'Edge Type', 'Relationship', 'Importance']].head(top_k)
