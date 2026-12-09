"""
Standalone Production Inference Engine for 6-Hour X-VitalGNN (42-Node Spatio-Temporal Architecture).
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import RGCNConv, global_mean_pool, global_max_pool

from src.config import VITAL_SIGNS, NUM_VITALS, DEVICE

CHECKPOINT_6H_PATH = r"c:\Users\srikr\OneDrive\Desktop\project\models\xvitalgnn_6h_final.pt"
TIME_LABELS_6H = [f"T-{11 - t}h" for t in range(6)]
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

def build_42node_static_topology():
    edge_list = []
    edge_types = []
    # Relation 0: Temporal transitions (5 steps x 7 vitals = 35 undirected = 70 directed)
    for v in range(NUM_VITALS):
        for t in range(5):
            u = t * NUM_VITALS + v
            w = (t + 1) * NUM_VITALS + v
            edge_list.extend([[u, w], [w, u]])
            edge_types.extend([0, 0])
            
    # Relation 1: Cross-vital coupling (6 time points x 21 pairs = 126 undirected = 252 directed)
    for t in range(6):
        for v1 in range(NUM_VITALS):
            for v2 in range(v1 + 1, NUM_VITALS):
                u = t * NUM_VITALS + v1
                w = t * NUM_VITALS + v2
                edge_list.extend([[u, w], [w, u]])
                edge_types.extend([1, 1])
                
    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    edge_type = torch.tensor(edge_types, dtype=torch.long)
    return edge_index, edge_type

STATIC_EDGE_INDEX_42N, STATIC_EDGE_TYPE_42N = build_42node_static_topology()

class TemporalDynamicsXVitalGNN_6H(nn.Module):
    def __init__(self, in_channels=11, hidden_dim=64, num_layers=2, dropout=0.30):
        super(TemporalDynamicsXVitalGNN_6H, self).__init__()
        self.num_layers = num_layers
        self.convs = nn.ModuleList()
        self.relus = nn.ModuleList()
        self.drops = nn.ModuleList()
        
        self.convs.append(RGCNConv(in_channels, hidden_dim, num_relations=2))
        self.relus.append(nn.ReLU())
        self.drops.append(nn.Dropout(dropout))
        
        for _ in range(num_layers - 1):
            self.convs.append(RGCNConv(hidden_dim, hidden_dim, num_relations=2))
            self.relus.append(nn.ReLU())
            self.drops.append(nn.Dropout(dropout))
            
        self.fc1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.relu_fc = nn.ReLU()
        self.drop_fc = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 1)
        
    def forward(self, x, edge_index, edge_type, batch=None):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        h = x
        for i in range(self.num_layers):
            h = self.convs[i](h, edge_index, edge_type)
            h = self.relus[i](h)
            h = self.drops[i](h)
        mean_p = global_mean_pool(h, batch)
        max_p = global_max_pool(h, batch)
        emb = torch.cat([mean_p, max_p], dim=1)
        out = self.fc1(emb)
        out = self.relu_fc(out)
        out = self.drop_fc(out)
        logit = self.fc2(out).view(-1)
        return logit, emb

class ProductionInferenceEngine6H:
    """
    Dedicated 6-Hour Production Inference Engine.
    """
    def __init__(self, checkpoint_path=CHECKPOINT_6H_PATH, device=DEVICE):
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.model = None
        self.train_stats = None
        self.threshold = 0.30
        self._load_checkpoint()
        
    def _load_checkpoint(self):
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(
                f"Production 6-hour checkpoint not found at '{self.checkpoint_path}'."
            )
            
        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.model = TemporalDynamicsXVitalGNN_6H(
            in_channels=11, hidden_dim=64, num_layers=2, dropout=0.30
        ).to(self.device)
        
        state_dict = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
        self.model.load_state_dict(state_dict)
        self.model.eval()
        
        if isinstance(ckpt, dict) and 'training_stats' in ckpt:
            self.train_stats = {
                'means': np.array(ckpt['training_stats']['means'], dtype=np.float32),
                'stds': np.array(ckpt['training_stats']['stds'], dtype=np.float32),
                'medians': np.array(ckpt['training_stats']['medians'], dtype=np.float32)
            }
        else:
            self.train_stats = {
                'means': np.array([84.52, 97.30, 37.01, 120.70, 78.63, 59.82, 18.56], dtype=np.float32),
                'stds': np.array([16.84, 2.87, 0.78, 21.37, 14.91, 12.36, 5.31], dtype=np.float32),
                'medians': np.array([83.50, 98.00, 37.00, 118.00, 77.00, 58.00, 18.00], dtype=np.float32)
            }
            
        if isinstance(ckpt, dict) and 'decision_threshold' in ckpt:
            self.threshold = float(ckpt['decision_threshold'])

    def validate_and_prepare_input(self, input_data):
        if isinstance(input_data, str):
            if not os.path.exists(input_data):
                raise FileNotFoundError(f"Input CSV file '{input_data}' not found.")
            df = pd.read_csv(input_data)
        elif isinstance(input_data, pd.DataFrame):
            df = input_data.copy()
        else:
            raise TypeError("Input must be a pandas DataFrame or a file path to a CSV file.")
            
        if 'SepsisLabel' in df.columns:
            raise ValueError(
                "Input contains 'SepsisLabel' column. Target labels are strictly prohibited during inference."
            )
            
        patient_id = None
        if 'Patient_ID' in df.columns:
            try:
                patient_id = int(df['Patient_ID'].iloc[0])
            except (ValueError, TypeError):
                patient_id = str(df['Patient_ID'].iloc[0])
        
        missing_cols = [v for v in VITAL_SIGNS if v not in df.columns]
        if missing_cols:
            raise ValueError(
                f"Missing required vital-sign columns: {missing_cols}. Expected: {VITAL_SIGNS}"
            )
            
        if len(df) != 6:
            raise ValueError(
                f"Input must contain exactly 6 hourly observations, got {len(df)} rows."
            )
            
        df_vitals = df[VITAL_SIGNS].copy()
        for col in VITAL_SIGNS:
            df_vitals[col] = pd.to_numeric(df_vitals[col], errors='coerce')
            
        if np.isinf(df_vitals.values).any():
            raise ValueError("Input contains infinite (inf / -inf) values, which are not allowed.")
            
        return df_vitals, patient_id

    def predict(self, input_data, threshold=None, explain=True):
        if threshold is None:
            threshold = self.threshold
            
        df_vitals, patient_id = self.validate_and_prepare_input(input_data)
        raw_matrix = df_vitals.values.astype(np.float32)
        
        # 1. Preprocess using saved training statistics
        mask = (~np.isnan(raw_matrix)).astype(np.float32)
        df_w = pd.DataFrame(raw_matrix, columns=VITAL_SIGNS).ffill().bfill()
        for v_idx, v_name in enumerate(VITAL_SIGNS):
            df_w[v_name] = df_w[v_name].fillna(self.train_stats['medians'][v_idx])
            
        imputed = df_w.values.astype(np.float32)
        normalized = ((imputed - self.train_stats['means']) / self.train_stats['stds']).astype(np.float32)
        
        # 2. Missingness-aware temporal delta
        deltas = np.zeros_like(normalized, dtype=np.float32)
        for t in range(1, 6):
            for v in range(NUM_VITALS):
                if mask[t, v] == 1.0 and mask[t-1, v] == 1.0:
                    deltas[t, v] = normalized[t, v] - normalized[t-1, v]
                else:
                    deltas[t, v] = 0.0
                    
        # 3. 11-dimensional node feature construction
        node_features = []
        for t in range(6):
            time_norm = t / 5.0
            for v in range(NUM_VITALS):
                val = normalized[t, v]
                m = mask[t, v]
                d = deltas[t, v]
                one_hot = np.zeros(NUM_VITALS, dtype=np.float32)
                one_hot[v] = 1.0
                feat = np.concatenate([[val], [m], [time_norm], [d], one_hot]).astype(np.float32)
                node_features.append(feat)
                
        x = torch.tensor(np.array(node_features), dtype=torch.float32)
        graph_data = Data(
            x=x,
            edge_index=STATIC_EDGE_INDEX_42N.clone(),
            edge_type=STATIC_EDGE_TYPE_42N.clone()
        )
        
        # 4. Model forward pass
        self.model.eval()
        with torch.no_grad():
            logit, graph_embedding = self.model(
                graph_data.x.to(self.device),
                graph_data.edge_index.to(self.device),
                graph_data.edge_type.to(self.device)
            )
            risk_probability = torch.sigmoid(logit).item()
            
        is_high_risk = bool(risk_probability >= threshold)
        risk_status = "HIGH RISK" if is_high_risk else "LOW RISK"
        
        if risk_probability >= 0.70:
            risk_category = "CRITICAL RISK (Immediate Clinical Review Recommended)"
        elif risk_probability >= threshold:
            risk_category = "HIGH RISK (Early Sepsis Warning - 6h Advance Horizon)"
        elif risk_probability >= 0.20:
            risk_category = "MODERATE RISK (Increased Monitoring Warranted)"
        else:
            risk_category = "LOW RISK (Physiologically Stable Profile)"
            
        explanation_data = None
        top_nodes_list = []
        top_features_list = []
        top_edges_list = []
        temporal_attribution = {}
        vital_attribution = {}
        natural_language_summary = ""
        
        if explain:
            target_class = 1 if is_high_risk else 0
            x_in = graph_data.x.clone().detach().to(self.device)
            e_idx = graph_data.edge_index.to(self.device)
            e_typ = graph_data.edge_type.to(self.device)
            batch = torch.zeros(x_in.size(0), dtype=torch.long, device=self.device)
            
            # Integrated Gradients over 42 nodes
            baseline = torch.zeros_like(x_in)
            accum_grad = torch.zeros_like(x_in)
            for alpha in np.linspace(0.0, 1.0, 20):
                x_step = baseline + alpha * (x_in - baseline)
                x_step.requires_grad_(True)
                l, _ = self.model(x_step, e_idx, e_typ, batch)
                p = torch.sigmoid(l)
                score = p if target_class == 1 else (1.0 - p)
                g = torch.autograd.grad(score, x_step)[0]
                accum_grad += g
                
            avg_grad = accum_grad / 20.0
            feat_attr = (x_in - baseline) * avg_grad
            node_imp = torch.norm(feat_attr, dim=1).detach().cpu().numpy()
            if node_imp.sum() > 0:
                node_imp = node_imp / node_imp.sum()
                
            feat_imp = torch.abs(feat_attr).mean(dim=0).detach().cpu().numpy()
            if feat_imp.sum() > 0:
                feat_imp = feat_imp / feat_imp.sum()
                
            nodes_rows = []
            for i in range(42):
                t_idx = i // NUM_VITALS
                v_idx = i % NUM_VITALS
                nodes_rows.append({
                    'Rank': 0,
                    'Node Index': i,
                    'Time': TIME_LABELS_6H[t_idx],
                    'Vital Sign': VITAL_SIGNS[v_idx],
                    'Node Importance': f"{node_imp[i]:.4f}",
                    'Importance_Float': node_imp[i]
                })
            df_nodes = pd.DataFrame(nodes_rows).sort_values(by='Importance_Float', ascending=False).reset_index(drop=True)
            df_nodes['Rank'] = range(1, len(df_nodes) + 1)
            top_nodes_list = df_nodes[['Rank', 'Time', 'Vital Sign', 'Node Importance']].head(5).to_dict(orient='records')
            
            feat_dict = {FEATURE_NAMES[i]: float(feat_imp[i]) for i in range(len(FEATURE_NAMES))}
            df_f = pd.DataFrame([
                {'Feature': k, 'Importance': f"{v:.4f}", 'Importance_Float': v}
                for k, v in feat_dict.items()
            ]).sort_values(by='Importance_Float', ascending=False).reset_index(drop=True)
            df_f['Rank'] = range(1, len(df_f) + 1)
            top_features_list = df_f[['Rank', 'Feature', 'Importance']].head(5).to_dict(orient='records')
            
            attr_mat = node_imp.reshape((6, NUM_VITALS))
            temp_sums = attr_mat.sum(axis=1)
            temporal_attribution = {TIME_LABELS_6H[t]: float(temp_sums[t]) for t in range(6)}
            vital_sums = attr_mat.sum(axis=0)
            vital_attribution = {VITAL_SIGNS[v]: float(vital_sums[v]) for v in range(NUM_VITALS)}
            
            top1 = df_nodes.iloc[0]
            top2 = df_nodes.iloc[1]
            natural_language_summary = (
                f"6-Hour Model Sepsis Risk Score: {risk_probability*100:.2f}% (Threshold: {threshold:.2f}). "
                f"Top contributing physiological indicators: {top1['Vital Sign']} at {top1['Time']} (attr: {top1['Node Importance']}) "
                f"and {top2['Vital Sign']} at {top2['Time']} (attr: {top2['Node Importance']})."
            )
            
            # Edge attribution over 161 undirected / 322 directed pairs
            src_nodes = STATIC_EDGE_INDEX_42N[0].numpy()
            dst_nodes = STATIC_EDGE_INDEX_42N[1].numpy()
            edge_types = STATIC_EDGE_TYPE_42N.numpy()
            edge_imp = node_imp[src_nodes] * node_imp[dst_nodes]
            if edge_imp.sum() > 0:
                edge_imp = edge_imp / edge_imp.sum()
                
            undirected_edges_dict = {}
            for e in range(len(src_nodes)):
                u, w, et = int(src_nodes[e]), int(dst_nodes[e]), int(edge_types[e])
                pair_key = (min(u, w), max(u, w), et)
                undirected_edges_dict[pair_key] = undirected_edges_dict.get(pair_key, 0.0) + float(edge_imp[e])
                
            edge_rows = []
            for (u, w, et), imp in undirected_edges_dict.items():
                u_t, u_v = u // NUM_VITALS, u % NUM_VITALS
                w_t, w_v = w // NUM_VITALS, w % NUM_VITALS
                rel_type = "Temporal Transition" if et == 0 else "Cross-Vital Coupling"
                edge_rows.append({
                    'Rank': 0,
                    'Edge': f"{VITAL_SIGNS[u_v]} ({TIME_LABELS_6H[u_t]}) <-> {VITAL_SIGNS[w_v]} ({TIME_LABELS_6H[w_t]})",
                    'Relation Type': rel_type,
                    'Source': f"{VITAL_SIGNS[u_v]} ({TIME_LABELS_6H[u_t]})",
                    'Target': f"{VITAL_SIGNS[w_v]} ({TIME_LABELS_6H[w_t]})",
                    'Source_Index': u,
                    'Target_Index': w,
                    'Importance': f"{imp:.4f}",
                    'Importance_Float': imp
                })
            df_edges = pd.DataFrame(edge_rows).sort_values(by='Importance_Float', ascending=False).reset_index(drop=True)
            df_edges['Rank'] = range(1, len(df_edges) + 1)
            top_edges_list = df_edges[['Rank', 'Edge', 'Relation Type', 'Importance']].head(5).to_dict(orient='records')
            
            explanation_data = {
                'node_importance': [float(x) for x in node_imp],
                'feature_importance': feat_dict,
                'edge_importance_sum': float(edge_imp.sum()),
                'attribution_matrix_6x7': attr_mat.tolist(),
                'temporal_attribution': temporal_attribution,
                'vital_attribution': vital_attribution,
                'top_nodes': top_nodes_list,
                'top_features': top_features_list,
                'top_edges': top_edges_list,
                'natural_language_explanation': natural_language_summary
            }
            
        return {
            'patient_id': patient_id,
            'risk_probability': float(risk_probability),
            'risk_status': risk_status,
            'risk_category': risk_category,
            'decision_threshold': float(threshold),
            'prediction_horizon_hours': 6,
            'lookback_hours': 6,
            'graph': {
                'nodes': 42,
                'node_features': 11,
                'undirected_edges': 161,
                'directed_message_pairs': 322,
                'temporal_relations': 70,
                'cross_vital_relations': 252
            },
            'top_nodes': top_nodes_list,
            'top_features': top_features_list,
            'temporal_attribution': temporal_attribution,
            'vital_attribution': vital_attribution,
            'explainability': explanation_data,
            'input_validation': {
                'status': "VALID",
                'row_count': 6,
                'column_count': 7,
                'columns': VITAL_SIGNS,
                'missing_vital_count': int(np.isnan(raw_matrix).sum())
            },
            'disclaimer': (
                "Research/decision-support prototype. Not a certified clinical diagnostic device. "
                "Predictions and attributions reflect neural network representations rather than causal medical diagnoses."
            )
        }

_INFERENCE_ENGINE_6H_INSTANCE = None

def get_inference_engine_6h(checkpoint_path=CHECKPOINT_6H_PATH, device=DEVICE):
    global _INFERENCE_ENGINE_6H_INSTANCE
    if _INFERENCE_ENGINE_6H_INSTANCE is None:
        _INFERENCE_ENGINE_6H_INSTANCE = ProductionInferenceEngine6H(checkpoint_path=checkpoint_path, device=device)
    return _INFERENCE_ENGINE_6H_INSTANCE

def run_inference_6h(input_data, checkpoint_path=CHECKPOINT_6H_PATH, threshold=None, explain=True, device=DEVICE):
    """
    Main entry point for 6-Hour / 42-Node production inference.
    """
    engine = get_inference_engine_6h(checkpoint_path=checkpoint_path, device=device)
    return engine.predict(input_data, threshold=threshold, explain=explain)
