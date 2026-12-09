"""
Production Inference Engine for X-VitalGNN (12-Hour / 84-Node and 6-Hour / 42-Node Architectures).
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import RGCNConv, global_mean_pool, global_max_pool

from src.config import (
    VITAL_SIGNS, NUM_VITALS, LOOKBACK_HOURS, PREDICTION_HORIZON,
    NUM_NODES, NODE_FEATURE_DIM, TOTAL_UNDIRECTED_EDGES, TOTAL_DIRECTED_EDGES,
    DECISION_THRESHOLD, MODEL_CHECKPOINT_PATH, TIME_LABELS_12H, DEVICE
)
from src.temporal_features import preprocess_window
from src.graph_builder import (
    build_graph_from_preprocessed_window, STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N
)
from src.model import TemporalDynamicsXVitalGNN
from src.explainability import (
    explain_graph, format_node_importance_table, format_edge_importance_table,
    FEATURE_NAMES
)

CHECKPOINT_6H_PATH = os.path.join(os.path.dirname(MODEL_CHECKPOINT_PATH), "xvitalgnn_6h_final.pt")
TIME_LABELS_6H = [f"T-{11 - t}h" for t in range(6)]

# =========================================================================
# 12-HOUR / 84-NODE PRODUCTION INFERENCE ENGINE
# =========================================================================

class ProductionInferenceEngine:
    """
    Production Inference Engine encapsulating 12-hour model weights, training normalization
    parameters, and explainability for X-VitalGNN.
    """
    def __init__(self, checkpoint_path=MODEL_CHECKPOINT_PATH, device=DEVICE):
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.model = None
        self.train_stats = None
        self.threshold = DECISION_THRESHOLD
        self._load_checkpoint()
        
    def _load_checkpoint(self):
        """
        Loads the model weights and training statistics from the production checkpoint.
        """
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(
                f"Production checkpoint not found at '{self.checkpoint_path}'. "
                "Ensure models/xvitalgnn_final.pt exists before running inference."
            )
            
        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        
        # Initialize architecture
        model_cfg = ckpt.get('model_config', {})
        in_channels = model_cfg.get('in_channels', NODE_FEATURE_DIM)
        hidden_dim = model_cfg.get('hidden_dim', 64)
        num_layers = model_cfg.get('num_layers', 2)
        dropout = model_cfg.get('dropout', 0.30)
        
        self.model = TemporalDynamicsXVitalGNN(
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout
        ).to(self.device)
        
        state_dict = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
        self.model.load_state_dict(state_dict)
        self.model.eval()
        
        # Extract training statistics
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
                f"Missing required vital-sign columns: {missing_cols}. "
                f"Required 7 vitals: {VITAL_SIGNS}"
            )
            
        if len(df) != LOOKBACK_HOURS:
            raise ValueError(
                f"Input must contain exactly {LOOKBACK_HOURS} hourly observations, got {len(df)} rows."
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
        
        preprocessed = preprocess_window(raw_matrix, self.train_stats, LOOKBACK_HOURS)
        graph_data = build_graph_from_preprocessed_window(preprocessed, {'patient_id': patient_id or -1})
        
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
        attribution_matrix_12x7 = None
        natural_language_summary = ""
        
        if explain:
            target_class = 1 if is_high_risk else 0
            exp_res = explain_graph(self.model, graph_data, target_class=target_class, device=self.device)
            
            node_imp = exp_res['node_importance']
            feat_imp = exp_res['feature_importance']
            edge_imp = exp_res['edge_importance']
            
            df_top_nodes = format_node_importance_table(node_imp, top_k=10)
            top_nodes_list = df_top_nodes.to_dict(orient='records')
            
            df_top_edges = format_edge_importance_table(
                edge_imp, STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N, top_k=10
            )
            top_edges_list = df_top_edges.to_dict(orient='records')
            
            feat_dict = {FEATURE_NAMES[i]: float(feat_imp[i]) for i in range(len(FEATURE_NAMES))}
            df_top_feats = pd.DataFrame([
                {'Feature': k, 'Importance': f"{v:.4f}", 'Importance_Float': v}
                for k, v in feat_dict.items()
            ]).sort_values(by='Importance_Float', ascending=False).reset_index(drop=True)
            df_top_feats['Rank'] = range(1, len(df_top_feats) + 1)
            top_features_list = df_top_feats[['Rank', 'Feature', 'Importance']].to_dict(orient='records')
            
            attr_mat = node_imp.reshape((LOOKBACK_HOURS, NUM_VITALS))
            attribution_matrix_12x7 = {
                'matrix': attr_mat.tolist(),
                'time_labels': TIME_LABELS_12H,
                'vital_labels': VITAL_SIGNS
            }
            
            temp_attr_sums = attr_mat.sum(axis=1)
            temporal_attribution = {TIME_LABELS_12H[t]: float(temp_attr_sums[t]) for t in range(LOOKBACK_HOURS)}
            
            vital_attr_sums = attr_mat.sum(axis=0)
            vital_attribution = {VITAL_SIGNS[v]: float(vital_attr_sums[v]) for v in range(NUM_VITALS)}
            
            top1 = df_top_nodes.iloc[0]
            top2 = df_top_nodes.iloc[1]
            top3 = df_top_nodes.iloc[2]
            
            if is_high_risk:
                natural_language_summary = (
                    f"High-risk sepsis warning (Model Sepsis Risk Score: {risk_probability*100:.2f}%, threshold: {threshold:.2f}). "
                    f"The strongest contributions to this prediction arose from {top1['Vital Sign']} at {top1['Time']} "
                    f"(relative attribution: {top1['Node Importance']}), {top2['Vital Sign']} at {top2['Time']} "
                    f"(relative attribution: {top2['Node Importance']}), and {top3['Vital Sign']} at {top3['Time']} "
                    f"(relative attribution: {top3['Node Importance']}). "
                    "Attribution indicates model representation sensitivity, not confirmed physiological causality."
                )
            else:
                natural_language_summary = (
                    f"Low-risk stable trajectory (Model Sepsis Risk Score: {risk_probability*100:.2f}%, threshold: {threshold:.2f}). "
                    f"Physiological vitals remained within baseline patterns across the 12-hour observation window. "
                    f"Leading reference nodes: {top1['Vital Sign']} at {top1['Time']} and {top2['Vital Sign']} at {top2['Time']}."
                )
                
            explanation_data = {
                'node_importance': [float(x) for x in node_imp],
                'feature_importance': feat_dict,
                'edge_importance_sum': float(edge_imp.sum()),
                'attribution_matrix_12x7': attribution_matrix_12x7,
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
            'prediction_horizon_hours': int(PREDICTION_HORIZON),
            'lookback_hours': int(LOOKBACK_HOURS),
            'graph': {
                'nodes': int(NUM_NODES),
                'node_features': int(NODE_FEATURE_DIM),
                'undirected_edges': int(TOTAL_UNDIRECTED_EDGES),
                'directed_message_pairs': int(TOTAL_DIRECTED_EDGES),
                'temporal_relations': 154,
                'cross_vital_relations': 504
            },
            'top_nodes': top_nodes_list[:5],
            'top_features': top_features_list[:5],
            'top_edges': top_edges_list[:5],
            'temporal_attribution': temporal_attribution,
            'vital_attribution': vital_attribution,
            'explainability': explanation_data,
            'input_validation': {
                'status': "VALID",
                'row_count': 12,
                'column_count': 7,
                'columns': VITAL_SIGNS,
                'missing_vital_count': int(np.isnan(raw_matrix).sum())
            },
            'disclaimer': (
                "Research/decision-support prototype. Not a certified clinical diagnostic device. "
                "Predictions and attributions reflect neural network representations rather than causal medical diagnoses."
            )
        }

# =========================================================================
# 6-HOUR / 42-NODE PRODUCTION INFERENCE ENGINE
# =========================================================================

def build_42node_static_topology():
    edge_list = []
    edge_types = []
    # Temporal
    for v in range(NUM_VITALS):
        for t in range(5):
            u = t * NUM_VITALS + v
            w = (t + 1) * NUM_VITALS + v
            edge_list.extend([[u, w], [w, u]])
            edge_types.extend([0, 0])
    # Cross-vital
    for t in range(6):
        for v1 in range(NUM_VITALS):
            for v2 in range(v1 + 1, NUM_VITALS):
                u = t * NUM_VITALS + v1
                w = t * NUM_VITALS + v2
                edge_list.extend([[u, w], [w, u]])
                edge_types.extend([1, 1])
    e_idx = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    e_typ = torch.tensor(edge_types, dtype=torch.long)
    return e_idx, e_typ

STATIC_EDGE_INDEX_42N, STATIC_EDGE_TYPE_42N = build_42node_static_topology()

class ProductionInferenceEngine6H:
    """
    Dedicated Production Inference Engine for 6-Hour / 42-Node X-VitalGNN.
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
            raise FileNotFoundError(f"6-hour checkpoint not found at '{self.checkpoint_path}'.")
            
        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.model = TemporalDynamicsXVitalGNN(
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
            raise ValueError("Input contains 'SepsisLabel' column. Target labels are prohibited during inference.")
            
        patient_id = None
        if 'Patient_ID' in df.columns:
            try:
                patient_id = int(df['Patient_ID'].iloc[0])
            except (ValueError, TypeError):
                patient_id = str(df['Patient_ID'].iloc[0])
        missing_cols = [v for v in VITAL_SIGNS if v not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required vital-sign columns: {missing_cols}. Expected: {VITAL_SIGNS}")
            
        if len(df) != 6:
            raise ValueError(f"Input must contain exactly 6 hourly observations, got {len(df)} rows.")
            
        df_vitals = df[VITAL_SIGNS].copy()
        for col in VITAL_SIGNS:
            df_vitals[col] = pd.to_numeric(df_vitals[col], errors='coerce')
        if np.isinf(df_vitals.values).any():
            raise ValueError("Input contains infinite values.")
            
        return df_vitals, patient_id

    def predict(self, input_data, threshold=None, explain=True):
        if threshold is None:
            threshold = self.threshold
            
        df_vitals, patient_id = self.validate_and_prepare_input(input_data)
        raw_matrix = df_vitals.values.astype(np.float32)
        
        # Preprocessing 6h
        mask = (~np.isnan(raw_matrix)).astype(np.float32)
        df_w = pd.DataFrame(raw_matrix, columns=VITAL_SIGNS).ffill().bfill()
        for v_idx, v_name in enumerate(VITAL_SIGNS):
            df_w[v_name] = df_w[v_name].fillna(self.train_stats['medians'][v_idx])
            
        imputed = df_w.values.astype(np.float32)
        normalized = ((imputed - self.train_stats['means']) / self.train_stats['stds']).astype(np.float32)
        
        deltas = np.zeros_like(normalized, dtype=np.float32)
        for t in range(1, 6):
            for v in range(NUM_VITALS):
                if mask[t, v] == 1.0 and mask[t-1, v] == 1.0:
                    deltas[t, v] = normalized[t, v] - normalized[t-1, v]
                else:
                    deltas[t, v] = 0.0
                    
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
        
        self.model.eval()
        with torch.no_grad():
            logit, _ = self.model(
                graph_data.x.to(self.device),
                graph_data.edge_index.to(self.device),
                graph_data.edge_type.to(self.device)
            )
            risk_probability = torch.sigmoid(logit).item()
            
        is_high_risk = bool(risk_probability >= threshold)
        risk_status = "HIGH RISK" if is_high_risk else "LOW RISK"
        risk_category = "HIGH RISK (Early Sepsis Warning - 6h Advance Horizon)" if is_high_risk else "LOW RISK (Stable Profile)"
        
        explanation_data = None
        top_nodes_list = []
        top_features_list = []
        temporal_attribution = {}
        vital_attribution = {}
        
        if explain:
            # Integrated Gradients 6h
            target_class = 1 if is_high_risk else 0
            x_in = graph_data.x.clone().detach().to(self.device)
            e_idx = graph_data.edge_index.to(self.device)
            e_typ = graph_data.edge_type.to(self.device)
            batch = torch.zeros(x_in.size(0), dtype=torch.long, device=self.device)
            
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
                f"Top contributing nodes: {top1['Vital Sign']} at {top1['Time']} (attr: {top1['Node Importance']}) "
                f"and {top2['Vital Sign']} at {top2['Time']} (attr: {top2['Node Importance']})."
            )
            
            explanation_data = {
                'node_importance': [float(x) for x in node_imp],
                'feature_importance': feat_dict,
                'attribution_matrix_6x7': attr_mat.tolist(),
                'temporal_attribution': temporal_attribution,
                'vital_attribution': vital_attribution,
                'top_nodes': top_nodes_list,
                'top_features': top_features_list,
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
                'directed_message_pairs': 322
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
            'disclaimer': "Research prototype for decision support. Not a certified clinical diagnostic device."
        }

# Global Singleton Instances
_INFERENCE_ENGINE_INSTANCE_12H = None
_INFERENCE_ENGINE_INSTANCE_6H = None

def get_inference_engine(checkpoint_path=MODEL_CHECKPOINT_PATH, device=DEVICE):
    global _INFERENCE_ENGINE_INSTANCE_12H
    if _INFERENCE_ENGINE_INSTANCE_12H is None:
        _INFERENCE_ENGINE_INSTANCE_12H = ProductionInferenceEngine(checkpoint_path=checkpoint_path, device=device)
    return _INFERENCE_ENGINE_INSTANCE_12H

def get_inference_engine_6h(checkpoint_path=CHECKPOINT_6H_PATH, device=DEVICE):
    global _INFERENCE_ENGINE_INSTANCE_6H
    if _INFERENCE_ENGINE_INSTANCE_6H is None:
        _INFERENCE_ENGINE_INSTANCE_6H = ProductionInferenceEngine6H(checkpoint_path=checkpoint_path, device=device)
    return _INFERENCE_ENGINE_INSTANCE_6H

def run_inference(input_data, checkpoint_path=MODEL_CHECKPOINT_PATH, threshold=None, explain=True, device=DEVICE):
    engine = get_inference_engine(checkpoint_path=checkpoint_path, device=device)
    return engine.predict(input_data, threshold=threshold, explain=explain)

def run_inference_6h(input_data, checkpoint_path=CHECKPOINT_6H_PATH, threshold=None, explain=True, device=DEVICE):
    engine = get_inference_engine_6h(checkpoint_path=checkpoint_path, device=device)
    return engine.predict(input_data, threshold=threshold, explain=explain)

run_xvitalgnn_inference = run_inference
