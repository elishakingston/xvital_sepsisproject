import sys
import os
import torch
import numpy as np
import pandas as pd
import yaml

# Add project root to sys.path
PROJECT_ROOT = r"c:\Users\srikr\OneDrive\Desktop\project"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

print("=" * 70)
print("STATIC CONSISTENCY AUDIT FOR X-VITALGNN MODULES")
print("=" * 70)

audit_results = {}

# 1. Audit src.config
print("\n[1] Auditing src.config...")
try:
    from src import config
    assert config.LOOKBACK_HOURS == 12, f"LOOKBACK_HOURS mismatch: {config.LOOKBACK_HOURS}"
    assert config.PREDICTION_HORIZON == 6, f"PREDICTION_HORIZON mismatch: {config.PREDICTION_HORIZON}"
    assert config.NUM_VITALS == 7, f"NUM_VITALS mismatch: {config.NUM_VITALS}"
    assert config.NUM_NODES == 84, f"NUM_NODES mismatch: {config.NUM_NODES}"
    assert config.NODE_FEATURE_DIM == 11, f"NODE_FEATURE_DIM mismatch: {config.NODE_FEATURE_DIM}"
    assert config.NUM_RELATIONS == 2, f"NUM_RELATIONS mismatch: {config.NUM_RELATIONS}"
    assert config.TOTAL_UNDIRECTED_EDGES == 329, f"TOTAL_UNDIRECTED_EDGES mismatch: {config.TOTAL_UNDIRECTED_EDGES}"
    assert config.TOTAL_DIRECTED_EDGES == 658, f"TOTAL_DIRECTED_EDGES mismatch: {config.TOTAL_DIRECTED_EDGES}"
    assert config.HIDDEN_DIM == 64, f"HIDDEN_DIM mismatch: {config.HIDDEN_DIM}"
    assert config.NUM_RGCN_LAYERS == 2, f"NUM_RGCN_LAYERS mismatch: {config.NUM_RGCN_LAYERS}"
    assert config.DROPOUT == 0.30, f"DROPOUT mismatch: {config.DROPOUT}"
    assert config.LEARNING_RATE == 0.001, f"LEARNING_RATE mismatch: {config.LEARNING_RATE}"
    assert config.WEIGHT_DECAY == 1e-4, f"WEIGHT_DECAY mismatch: {config.WEIGHT_DECAY}"
    assert config.FOCAL_GAMMA == 1.0, f"FOCAL_GAMMA mismatch: {config.FOCAL_GAMMA}"
    assert config.FOCAL_ALPHA == 0.90, f"FOCAL_ALPHA mismatch: {config.FOCAL_ALPHA}"
    assert config.DECISION_THRESHOLD == 0.36, f"DECISION_THRESHOLD mismatch: {config.DECISION_THRESHOLD}"
    audit_results['config'] = "PASSED"
    print("  -> src.config constants verified.")
except Exception as e:
    audit_results['config'] = f"FAILED: {e}"
    print(f"  -> src.config error: {e}")

# 2. Audit configs/model_config.yaml
print("\n[2] Auditing configs/model_config.yaml...")
try:
    with open(config.CONFIG_YAML_PATH, "r") as f:
        yaml_cfg = yaml.safe_load(f)
    assert yaml_cfg['model']['in_channels'] == 11
    assert yaml_cfg['model']['hidden_dim'] == 64
    assert yaml_cfg['model']['num_layers'] == 2
    assert yaml_cfg['model']['dropout'] == 0.30
    assert yaml_cfg['dataset']['lookback_hours'] == 12
    assert yaml_cfg['dataset']['prediction_horizon_hours'] == 6
    assert yaml_cfg['graph']['num_nodes'] == 84
    assert yaml_cfg['graph']['temporal_undirected_edges'] == 77
    assert yaml_cfg['graph']['cross_vital_undirected_edges'] == 252
    assert yaml_cfg['graph']['total_undirected_edges'] == 329
    assert yaml_cfg['graph']['total_directed_edges'] == 658
    assert yaml_cfg['training']['learning_rate'] == 0.001
    assert yaml_cfg['training']['focal_gamma'] == 1.0
    assert yaml_cfg['training']['focal_alpha'] == 0.90
    assert yaml_cfg['inference']['decision_threshold'] == 0.36
    audit_results['yaml_config'] = "PASSED"
    print("  -> configs/model_config.yaml matches Python configuration.")
except Exception as e:
    audit_results['yaml_config'] = f"FAILED: {e}"
    print(f"  -> yaml_config error: {e}")

# 3. Audit src.graph_builder
print("\n[3] Auditing src.graph_builder...")
try:
    from src.graph_builder import build_84node_graph_topology, build_graph_from_preprocessed_window, STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N
    edge_index, edge_type = build_84node_graph_topology(12)
    assert edge_index.shape == (2, 658), f"Edge index shape: {edge_index.shape}"
    assert edge_type.shape == (658,), f"Edge type shape: {edge_type.shape}"
    assert (edge_type == 0).sum().item() == 154, f"Temporal directed edges: {(edge_type == 0).sum().item()}"
    assert (edge_type == 1).sum().item() == 504, f"Cross-vital directed edges: {(edge_type == 1).sum().item()}"
    
    # Test building a dummy graph
    dummy_preprocessed = {
        'normalized': np.zeros((12, 7), dtype=np.float32),
        'mask': np.ones((12, 7), dtype=np.float32),
        'delta': np.zeros((12, 7), dtype=np.float32)
    }
    dummy_graph = build_graph_from_preprocessed_window(dummy_preprocessed, {'label': 1, 'patient_id': 100})
    assert dummy_graph.x.shape == (84, 11), f"Dummy graph node feature shape: {dummy_graph.x.shape}"
    assert dummy_graph.edge_index.shape == (2, 658)
    assert dummy_graph.edge_type.shape == (658,)
    assert len(dummy_graph.node_metadata) == 84
    audit_results['graph_builder'] = "PASSED"
    print("  -> src.graph_builder topology and data builder verified.")
except Exception as e:
    audit_results['graph_builder'] = f"FAILED: {e}"
    print(f"  -> src.graph_builder error: {e}")

# 4. Audit src.model
print("\n[4] Auditing src.model...")
try:
    from src.model import TemporalDynamicsXVitalGNN
    model = TemporalDynamicsXVitalGNN(in_channels=11, hidden_dim=64, num_layers=2, dropout=0.30)
    
    # Test forward pass with dummy graph
    x = torch.randn(84, 11)
    edge_index = STATIC_EDGE_INDEX_84N
    edge_type = STATIC_EDGE_TYPE_84N
    
    logit, emb = model(x, edge_index, edge_type)
    assert logit.shape == (1,), f"Single graph logit shape: {logit.shape}"
    assert emb.shape == (1, 128), f"Graph embedding shape: {emb.shape}"
    
    # Test batch forward pass
    batch_x = torch.randn(84 * 3, 11)
    batch_edge_index = torch.cat([edge_index, edge_index + 84, edge_index + 168], dim=1)
    batch_edge_type = torch.cat([edge_type, edge_type, edge_type])
    batch_vec = torch.tensor([0]*84 + [1]*84 + [2]*84, dtype=torch.long)
    
    batch_logit, batch_emb = model(batch_x, batch_edge_index, batch_edge_type, batch_vec)
    assert batch_logit.shape == (3,), f"Batch logit shape: {batch_logit.shape}"
    assert batch_emb.shape == (3, 128), f"Batch embedding shape: {batch_emb.shape}"
    
    # Test return_representations
    rep_dict = model(x, edge_index, edge_type, return_representations=True)
    assert 'logit' in rep_dict and 'prob' in rep_dict and 'graph_embedding' in rep_dict and 'node_representations' in rep_dict
    assert rep_dict['node_representations'].shape == (84, 64)
    
    audit_results['model'] = "PASSED"
    print("  -> src.model architecture and representations hook verified.")
except Exception as e:
    audit_results['model'] = f"FAILED: {e}"
    print(f"  -> src.model error: {e}")

# 5. Audit src.losses
print("\n[5] Auditing src.losses...")
try:
    from src.losses import FocalLoss
    crit = FocalLoss(alpha=0.90, gamma=1.0)
    dummy_logits = torch.tensor([0.5, -1.2, 2.0], requires_grad=True)
    dummy_targets = torch.tensor([1.0, 0.0, 1.0])
    loss = crit(dummy_logits, dummy_targets)
    assert loss.dim() == 0, f"Loss dimension: {loss.dim()}"
    loss.backward()
    assert dummy_logits.grad is not None
    audit_results['losses'] = "PASSED"
    print("  -> src.losses FocalLoss verified.")
except Exception as e:
    audit_results['losses'] = f"FAILED: {e}"
    print(f"  -> src.losses error: {e}")

# 6. Audit src.temporal_features
print("\n[6] Auditing src.temporal_features...")
try:
    from src.temporal_features import compute_missingness_aware_deltas, preprocess_window
    
    dummy_norm = np.array([[1.0]*7, [2.0]*7, [3.0]*7] + [[4.0]*7]*9, dtype=np.float32)
    dummy_mask = np.ones((12, 7), dtype=np.float32)
    dummy_mask[1, 0] = 0.0  # missing at t=1, v=0
    
    deltas = compute_missingness_aware_deltas(dummy_norm, dummy_mask, 12)
    assert deltas.shape == (12, 7)
    assert deltas[0, :].sum() == 0.0, "Delta at t=0 must be 0"
    assert deltas[1, 0] == 0.0, "Delta when current is missing must be 0"
    assert deltas[2, 0] == 0.0, "Delta when previous is missing must be 0"
    assert deltas[2, 1] == 1.0, "Delta when both observed must be 3.0 - 2.0 = 1.0"
    
    audit_results['temporal_features'] = "PASSED"
    print("  -> src.temporal_features delta logic verified.")
except Exception as e:
    audit_results['temporal_features'] = f"FAILED: {e}"
    print(f"  -> src.temporal_features error: {e}")

# 7. Audit src.explainability
print("\n[7] Auditing src.explainability...")
try:
    from src.explainability import explain_graph, format_node_importance_table, format_edge_importance_table
    
    # Test on dummy graph
    exp_res = explain_graph(model, dummy_graph, target_class=1, steps=5)
    assert 'node_importance' in exp_res and len(exp_res['node_importance']) == 84
    assert 'edge_importance' in exp_res and len(exp_res['edge_importance']) == 658
    assert 'feature_importance' in exp_res and len(exp_res['feature_importance']) == 11
    assert np.isclose(exp_res['node_importance'].sum(), 1.0)
    
    df_nodes = format_node_importance_table(exp_res['node_importance'], top_k=5)
    assert len(df_nodes) == 5
    assert list(df_nodes.columns) == ['Rank', 'Node Index', 'Time', 'Vital Sign', 'Node Importance']
    
    df_edges = format_edge_importance_table(exp_res['edge_importance'], STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N, top_k=5)
    assert len(df_edges) == 5
    assert list(df_edges.columns) == ['Rank', 'Source', 'Target', 'Edge Type', 'Relationship', 'Importance']
    
    audit_results['explainability'] = "PASSED"
    print("  -> src.explainability 84-node attribution engine verified.")
except Exception as e:
    audit_results['explainability'] = f"FAILED: {e}"
    print(f"  -> src.explainability error: {e}")

# 8. Audit src.inference
print("\n[8] Auditing src.inference...")
try:
    from src.inference import run_xvitalgnn_inference
    
    demo_df = pd.DataFrame({
        'HR':    [80.0]*12,
        'O2Sat': [98.0]*12,
        'Temp':  [37.0]*12,
        'SBP':   [120.0]*12,
        'MAP':   [80.0]*12,
        'DBP':   [60.0]*12,
        'Resp':  [16.0]*12
    })
    
    inf_res = run_xvitalgnn_inference(demo_df, model=model, threshold=0.36, explain=True)
    assert 'risk_probability' in inf_res and 0.0 <= inf_res['risk_probability'] <= 1.0
    assert 'prediction' in inf_res
    assert 'risk_category' in inf_res
    assert inf_res['decision_threshold'] == 0.36
    assert inf_res['prediction_horizon_hours'] == 6
    assert inf_res['lookback_window_hours'] == 12
    assert 'explanation' in inf_res
    assert len(inf_res['explanation']['node_importance']) == 84
    
    # Test invalid inputs
    try:
        run_xvitalgnn_inference(demo_df.iloc[:6], model=model)
        raise AssertionError("Failed to catch invalid row count")
    except ValueError:
        pass
        
    try:
        bad_df = demo_df.copy()
        bad_df['Patient_ID'] = 123
        run_xvitalgnn_inference(bad_df, model=model)
        raise AssertionError("Failed to catch invalid column")
    except ValueError:
        pass
        
    audit_results['inference'] = "PASSED"
    print("  -> src.inference end-to-end interface verified.")
except Exception as e:
    audit_results['inference'] = f"FAILED: {e}"
    print(f"  -> src.inference error: {e}")

print("\n" + "=" * 70)
print("AUDIT SUMMARY:")
for mod, res in audit_results.items():
    print(f"  - {mod:<20}: {res}")
print("=" * 70)
