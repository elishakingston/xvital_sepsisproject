"""
X-VitalGNN Graph Builder Module.

This module constructs Vital-Sign Graph representations from preprocessed patient data (.parquet files) for PyTorch Geometric GNN models:
- Each node represents a physiological or clinical variable.
- Node features represent normalized temporal values over a 6-hour window along with summary statistics (mean, std, min, max, slope).
- Edges represent clinical physiological relationships (with self-loops).
- Target label y is the SepsisLabel over the 6-hour window.
- Validates graph structural integrity before saving to data/graphs/.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_GRAPHS_DIR = PROJECT_ROOT / "data" / "graphs"
DEFAULT_GRAPH_SUMMARY_PATH = PROJECT_ROOT / "results" / "graph_summary.json"

# Known clinical & physiological relationships between vital signs and lab tests
CLINICAL_PAIRS = [
    # Cardiorespiratory & Oxygenation
    ("HR", "Resp"),
    ("HR", "O2Sat"),
    ("Resp", "O2Sat"),
    ("Resp", "PaCO2"),
    ("O2Sat", "SaO2"),
    ("PaCO2", "SaO2"),
    ("FiO2", "O2Sat"),
    ("EtCO2", "PaCO2"),
    # Hemodynamics & Blood Pressure
    ("SBP", "DBP"),
    ("SBP", "MAP"),
    ("DBP", "MAP"),
    ("HR", "SBP"),
    ("HR", "MAP"),
    ("HR", "TroponinI"),
    # Inflammatory & Infection Response
    ("Temp", "WBC"),
    ("Temp", "HR"),
    ("WBC", "Platelets"),
    ("WBC", "Fibrinogen"),
    # Renal & Electrolyte Function
    ("Creatinine", "BUN"),
    ("Potassium", "Chloride"),
    ("Calcium", "Phosphate"),
    ("Magnesium", "Potassium"),
    ("BUN", "Glucose"),
    ("Creatinine", "Lactate"),
    # Acid-Base & Metabolic Function
    ("pH", "BaseExcess"),
    ("pH", "HCO3"),
    ("pH", "PaCO2"),
    ("BaseExcess", "HCO3"),
    ("Lactate", "pH"),
    ("Lactate", "BaseExcess"),
    ("Glucose", "Lactate"),
    # Hepatic & Coagulation Function
    ("AST", "Alkalinephos"),
    ("AST", "Bilirubin_total"),
    ("Bilirubin_direct", "Bilirubin_total"),
    ("Hct", "Hgb"),
    ("PTT", "Fibrinogen"),
    ("Platelets", "PTT"),
    # Demographics & Administrative Context
    ("Age", "HospAdmTime"),
    ("ICULOS", "HospAdmTime"),
    ("Unit1", "Unit2"),
]


def build_physiological_edge_index(
    feature_cols: List[str],
    add_self_loops: bool = True,
    edge_mode: str = "physiological",
) -> torch.Tensor:
    """
    Build edge index tensor connecting physiological nodes.

    Args:
        feature_cols: Ordered list of feature column names.
        add_self_loops: Whether to add self-loops (i, i) for all nodes.
        edge_mode: Adjacency strategy ('physiological', 'fully_connected').

    Returns:
        torch.Tensor of shape [2, num_edges] with dtype torch.long.
    """
    col_to_idx = {col: i for i, col in enumerate(feature_cols)}
    num_nodes = len(feature_cols)
    edge_set = set()

    if edge_mode == "physiological":
        for u, v in CLINICAL_PAIRS:
            if u in col_to_idx and v in col_to_idx:
                idx_u, idx_v = col_to_idx[u], col_to_idx[v]
                edge_set.add((idx_u, idx_v))
                edge_set.add((idx_v, idx_u))
    elif edge_mode == "fully_connected":
        for i in range(num_nodes):
            for j in range(num_nodes):
                if i != j:
                    edge_set.add((i, j))

    if add_self_loops:
        for i in range(num_nodes):
            edge_set.add((i, i))

    edges = sorted(list(edge_set))
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return edge_index


def extract_node_features(
    window_df: pd.DataFrame, feature_cols: List[str]
) -> torch.Tensor:
    """
    Extract node feature matrix for a 6-hour patient window.

    For each physiological node, features include:
    - 6 normalized values across the 6-hour window [t1, t2, t3, t4, t5, t6]
    - Summary statistics: mean, std, min, max, slope (linear trend)

    Total feature dimension per node = window_size + 5 = 11 features.

    Args:
        window_df: 6-row DataFrame representing the sliding window.
        feature_cols: Ordered list of node feature column names.

    Returns:
        torch.Tensor of shape [num_nodes, 11] with dtype torch.float32.
    """
    window_len = len(window_df)
    t_steps = np.arange(window_len, dtype=float)
    node_features_list = []

    for col in feature_cols:
        vals = window_df[col].values.astype(np.float32)

        # Calculate summary statistics
        mean_val = float(np.mean(vals))
        std_val = float(np.std(vals))
        min_val = float(np.min(vals))
        max_val = float(np.max(vals))

        # Linear trend (slope)
        if window_len > 1:
            slope = float((vals[-1] - vals[0]) / (window_len - 1))
        else:
            slope = 0.0

        feat_vector = np.concatenate([vals, [mean_val, std_val, min_val, max_val, slope]])
        node_features_list.append(feat_vector)

    x_tensor = torch.tensor(np.array(node_features_list), dtype=torch.float32)
    return x_tensor


def validate_graph(graph_data: Data, expected_num_nodes: int = 41) -> bool:
    """
    Validate graph data structural integrity prior to saving.

    Args:
        graph_data: PyTorch Geometric Data object.
        expected_num_nodes: Expected node count per graph.

    Returns:
        True if graph satisfies all structural & value validity checks.

    Raises:
        ValueError: If graph contains NaNs, Infs, or invalid dimensions.
    """
    if torch.isnan(graph_data.x).any():
        raise ValueError(f"Graph {graph_data.patient_id} win {graph_data.window_idx} contains NaN features.")

    if torch.isinf(graph_data.x).any():
        raise ValueError(f"Graph {graph_data.patient_id} win {graph_data.window_idx} contains Inf features.")

    if graph_data.x.shape[0] != expected_num_nodes:
        raise ValueError(
            f"Expected {expected_num_nodes} nodes, found {graph_data.x.shape[0]} in graph."
        )

    if graph_data.edge_index.ndim != 2 or graph_data.edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, num_edges].")

    if graph_data.y.item() not in (0, 1):
        raise ValueError(f"Graph target y must be 0 or 1, got {graph_data.y.item()}.")

    return True


def construct_patient_graphs(
    df: pd.DataFrame,
    patient_id: str,
    edge_index: torch.Tensor,
    feature_cols: List[str],
    target_col: str = "SepsisLabel",
    window_size: int = 6,
    stride: int = 1,
) -> List[Data]:
    """
    Construct PyTorch Geometric Data objects for a single patient using a sliding window.

    Args:
        df: Processed patient DataFrame.
        patient_id: Patient ID string.
        edge_index: Precomputed edge index tensor.
        feature_cols: List of node feature column names.
        target_col: Target label column name.
        window_size: Length of sliding window in hours (default 6).
        stride: Window step size in hours (default 1).

    Returns:
        List of PyTorch Geometric Data graph objects for this patient.
    """
    num_rows = len(df)
    graphs: List[Data] = []

    # If patient stay is shorter than window_size, pad with first/last row
    if num_rows < window_size:
        pad_count = window_size - num_rows
        last_row = df.iloc[[-1]]
        pad_df = pd.concat([last_row] * pad_count, ignore_index=True)
        df_work = pd.concat([df, pad_df], ignore_index=True)
    else:
        df_work = df.copy()

    num_windows = (len(df_work) - window_size) // stride + 1

    for win_idx in range(num_windows):
        start_idx = win_idx * stride
        end_idx = start_idx + window_size
        win_df = df_work.iloc[start_idx:end_idx]

        # Extract node features [num_nodes, window_size + 5]
        x_tensor = extract_node_features(win_df, feature_cols)

        # Graph label: max SepsisLabel in the 6-hour window
        y_val = int(win_df[target_col].max())
        y_tensor = torch.tensor([y_val], dtype=torch.long)

        # PyG Data object
        data = Data(
            x=x_tensor,
            edge_index=edge_index,
            y=y_tensor,
            patient_id=patient_id,
            window_idx=win_idx,
            num_nodes=len(feature_cols),
        )

        validate_graph(data, expected_num_nodes=len(feature_cols))
        graphs.append(data)

    return graphs


DEFAULT_PATIENT_GRAPHS_DIR = PROJECT_ROOT / "data" / "patient_graphs"


def build_all_graphs(
    processed_dir: Union[str, Path] = DEFAULT_PROCESSED_DIR,
    output_dir: Union[str, Path] = DEFAULT_PATIENT_GRAPHS_DIR,
    max_patients: Optional[int] = None,
    window_size: int = 6,
    stride: int = 1,
    save_mode: str = "patient",
    progress_bar: bool = True,
) -> Tuple[List[Path], Dict[str, Any]]:
    """
    Process all preprocessed patient .parquet files into Vital-Sign Graph objects and save to output_dir.

    Args:
        processed_dir: Directory containing processed patient .parquet files.
        output_dir: Directory to save constructed .pt graph objects.
        max_patients: Optional limit on patient count.
        window_size: Sliding window size in hours.
        stride: Sliding window stride.
        save_mode: 'patient' (pack graphs per patient into 1 file) or 'individual'.
        progress_bar: Whether to display progress bar.

    Returns:
        Tuple containing:
            - List of Path objects to saved .pt graph files.
            - Graph construction summary statistics dictionary.
    """
    proc_path = Path(processed_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    parquet_files = sorted(list(proc_path.glob("*.parquet")))
    if max_patients is not None:
        parquet_files = parquet_files[:max_patients]

    if not parquet_files:
        raise FileNotFoundError(f"No processed .parquet files found in {proc_path.resolve()}")

    sample_df = pd.read_parquet(parquet_files[0])
    target_col = "SepsisLabel"
    feature_cols = [c for c in sample_df.columns if c != target_col]

    # Build physiological edge index
    edge_index = build_physiological_edge_index(feature_cols, add_self_loops=True)

    saved_graph_paths: List[Path] = []
    total_graphs = 0
    total_positive_graphs = 0
    total_negative_graphs = 0

    pbar = tqdm(parquet_files, desc="Building Vital-Sign Graphs", disable=not progress_bar)

    for p_file in pbar:
        pid = p_file.stem
        df = pd.read_parquet(p_file)

        patient_graphs = construct_patient_graphs(
            df=df,
            patient_id=pid,
            edge_index=edge_index,
            feature_cols=feature_cols,
            target_col=target_col,
            window_size=window_size,
            stride=stride,
        )

        if save_mode == "patient":
            save_file = out_path / f"{pid}.pt"
            torch.save(patient_graphs, save_file)
            saved_graph_paths.append(save_file)
        else:
            for graph in patient_graphs:
                graph_filename = f"graph_{pid}_win_{graph.window_idx}.pt"
                save_file = out_path / graph_filename
                torch.save(graph, save_file)
                saved_graph_paths.append(save_file)

        for graph in patient_graphs:
            total_graphs += 1
            if graph.y.item() == 1:
                total_positive_graphs += 1
            else:
                total_negative_graphs += 1

    num_nodes = len(feature_cols)
    num_edges = edge_index.shape[1]
    node_feat_dim = window_size + 5

    summary = {
        "total_graphs_generated": len(saved_graph_paths),
        "total_patients_processed": len(parquet_files),
        "positive_sepsis_graphs": total_positive_graphs,
        "negative_sepsis_graphs": total_negative_graphs,
        "positive_graph_ratio_pct": round(
            (total_positive_graphs / max(1, len(saved_graph_paths))) * 100, 2
        ),
        "nodes_per_graph": num_nodes,
        "edges_per_graph": num_edges,
        "node_feature_dimension": node_feat_dim,
        "feature_matrix_shape": [num_nodes, node_feat_dim],
        "sliding_window_hours": window_size,
        "window_stride_hours": stride,
        "feature_columns": feature_cols,
    }

    return saved_graph_paths, summary


def save_graph_summary_json(
    summary: Dict[str, Any],
    output_path: Union[str, Path] = DEFAULT_GRAPH_SUMMARY_PATH,
) -> Path:
    """
    Save graph construction summary dictionary to a JSON file.

    Args:
        summary: Summary statistics dictionary.
        output_path: Output file path.

    Returns:
        Path object to saved JSON summary.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)
    print(f"Graph construction summary saved to: {path.resolve()}")
    return path


if __name__ == "__main__":
    print("Executing Vital-Sign Graph construction pipeline...")
    saved_paths, summary_dict = build_all_graphs(progress_bar=True)
    save_graph_summary_json(summary_dict)

    print("\n" + "=" * 60)
    print("VITAL-SIGN GRAPH CONSTRUCTION COMPLETE")
    print("=" * 60)
    print(f"Total Graphs Generated: {summary_dict['total_graphs_generated']}")
    print(f"Patients Processed:     {summary_dict['total_patients_processed']}")
    print(f"Nodes per Graph:        {summary_dict['nodes_per_graph']}")
    print(f"Edges per Graph:        {summary_dict['edges_per_graph']}")
    print(f"Node Feature Dimension: {summary_dict['node_feature_dimension']}")
    print(f"Sepsis Graphs (y=1):    {summary_dict['positive_sepsis_graphs']} ({summary_dict['positive_graph_ratio_pct']}%)")
    print("=" * 60)
