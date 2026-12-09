import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import torch
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
from src.graph_builder import (
    DEFAULT_PROCESSED_DIR,
    DEFAULT_PATIENT_GRAPHS_DIR,
    build_physiological_edge_index,
    construct_patient_graphs,
)

feature_cols = [
    'HR', 'O2Sat', 'Temp', 'SBP', 'MAP', 'DBP', 'Resp', 'EtCO2', 'BaseExcess', 'HCO3', 
    'FiO2', 'pH', 'PaCO2', 'SaO2', 'AST', 'BUN', 'Alkalinephos', 'Calcium', 'Chloride', 'Creatinine', 
    'Bilirubin_direct', 'Glucose', 'Lactate', 'Magnesium', 'Phosphate', 'Potassium', 'Bilirubin_total', 'TroponinI', 'Hct', 'Hgb', 
    'PTT', 'WBC', 'Fibrinogen', 'Platelets', 'Age', 'Gender', 'Unit1', 'Unit2', 'HospAdmTime', 'ICULOS'
]

edge_index = build_physiological_edge_index(feature_cols, add_self_loops=True)
out_path = DEFAULT_PATIENT_GRAPHS_DIR
out_path.mkdir(parents=True, exist_ok=True)


def process_one_parquet(p_file: Path) -> None:
    pid = p_file.stem
    save_file = out_path / f"{pid}.pt"
    if save_file.exists():
        return
    df = pd.read_parquet(p_file)
    graphs = construct_patient_graphs(
        df=df,
        patient_id=pid,
        edge_index=edge_index,
        feature_cols=feature_cols,
        target_col="SepsisLabel",
        window_size=6,
        stride=1,
    )
    torch.save(graphs, save_file)


if __name__ == "__main__":
    parquet_files = sorted(list(DEFAULT_PROCESSED_DIR.glob("*.parquet")))
    print(f"Parallel building packed patient graphs for {len(parquet_files):,} patients across CPU cores...")
    with ProcessPoolExecutor(max_workers=8) as executor:
        list(tqdm(executor.map(process_one_parquet, parquet_files, chunksize=100), total=len(parquet_files)))
    print("All packed patient graphs built successfully!")
