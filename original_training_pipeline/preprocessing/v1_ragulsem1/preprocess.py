"""
X-VitalGNN Data Preprocessing Module.

This module implements a complete preprocessing pipeline for the PhysioNet 2019
Sepsis dataset:
1. Duplicate removal
2. Forward fill per patient
3. Backward fill per patient
4. Global median imputation for remaining NaNs
5. IQR-based outlier clipping
6. Feature normalization with StandardScaler
7. Parquet serialization to data/processed/
8. Preprocessing summary metrics export to results/preprocessing_summary.json
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.dataset import DEFAULT_RAW_DIR, load_all_patients

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_SUMMARY_PATH = PROJECT_ROOT / "results" / "preprocessing_summary.json"


def analyze_missingness(df: pd.DataFrame) -> Dict[str, int]:
    """
    Calculate the total number of missing values per column in a DataFrame.

    Args:
        df: Input pandas DataFrame.

    Returns:
        Dictionary mapping column names to missing value counts.
    """
    return df.isnull().sum().to_dict()


def remove_duplicate_rows(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Remove duplicate rows from a patient DataFrame.

    Args:
        df: Input DataFrame.

    Returns:
        Tuple containing:
            - Deduplicated DataFrame.
            - Count of duplicate rows removed.
    """
    initial_count = len(df)
    df_dedup = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = initial_count - len(df_dedup)
    return df_dedup, duplicates_removed


def forward_fill_patient(df: pd.DataFrame) -> pd.DataFrame:
    """
    Forward-fill missing values along time series within a single patient's data.

    Args:
        df: Input patient DataFrame.

    Returns:
        DataFrame with forward-filled features.
    """
    return df.ffill()


def backward_fill_patient(df: pd.DataFrame) -> pd.DataFrame:
    """
    Backward-fill missing values along time series within a single patient's data.

    Args:
        df: Input patient DataFrame.

    Returns:
        DataFrame with backward-filled features.
    """
    return df.bfill()


def median_impute_remaining(df: pd.DataFrame, medians: pd.Series) -> pd.DataFrame:
    """
    Impute any remaining NaNs using precomputed dataset-wide medians.

    Args:
        df: Input patient DataFrame.
        medians: pd.Series containing median values per column.

    Returns:
        DataFrame with remaining NaNs filled by global column medians.
    """
    df_imputed = df.copy()
    for col in medians.index:
        if col in df_imputed.columns and df_imputed[col].isnull().any():
            df_imputed[col] = df_imputed[col].fillna(medians[col])
    return df_imputed


def compute_iqr_bounds(
    df: pd.DataFrame, feature_cols: List[str]
) -> Dict[str, Tuple[float, float]]:
    """
    Compute lower and upper IQR bounds [Q1 - 1.5*IQR, Q3 + 1.5*IQR] for feature columns.

    Args:
        df: Combined dataset DataFrame.
        feature_cols: List of numerical feature column names.

    Returns:
        Dictionary mapping feature names to (lower_bound, upper_bound) tuples.
    """
    bounds: Dict[str, Tuple[float, float]] = {}
    for col in feature_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        bounds[col] = (float(lower_bound), float(upper_bound))
    return bounds


def clip_outliers_iqr(
    df: pd.DataFrame,
    feature_cols: List[str],
    iqr_bounds: Dict[str, Tuple[float, float]],
) -> Tuple[pd.DataFrame, int, Dict[str, int]]:
    """
    Clip numerical feature values outside precomputed IQR bounds.

    Args:
        df: Input patient DataFrame.
        feature_cols: List of feature column names.
        iqr_bounds: Dictionary mapping column names to (lower_bound, upper_bound).

    Returns:
        Tuple containing:
            - Clipped DataFrame.
            - Total number of individual cell values clipped.
            - Dictionary mapping feature names to clip counts.
    """
    df_clipped = df.copy()
    total_clipped = 0
    clipped_per_feature: Dict[str, int] = {}

    for col in feature_cols:
        if col in iqr_bounds and col in df_clipped.columns:
            lower, upper = iqr_bounds[col]
            series = df_clipped[col]
            outliers_mask = (series < lower) | (series > upper)
            clipped_count = int(outliers_mask.sum())

            if clipped_count > 0:
                df_clipped[col] = series.clip(lower=lower, upper=upper)

            total_clipped += clipped_count
            clipped_per_feature[col] = clipped_count

    return df_clipped, total_clipped, clipped_per_feature


def normalize_features(
    df: pd.DataFrame,
    feature_cols: List[str],
    scaler: StandardScaler,
) -> pd.DataFrame:
    """
    Normalize numerical features using a pre-fitted StandardScaler.

    Args:
        df: Input patient DataFrame.
        feature_cols: List of feature column names to scale.
        scaler: Pre-fitted StandardScaler object.

    Returns:
        DataFrame with normalized numerical features and untouched SepsisLabel.
    """
    df_scaled = df.copy()
    if feature_cols:
        scaled_values = scaler.transform(df_scaled[feature_cols])
        df_scaled[feature_cols] = scaled_values
    return df_scaled


def preprocess_patient(
    df: pd.DataFrame,
    feature_cols: List[str],
    global_medians: pd.Series,
    iqr_bounds: Dict[str, Tuple[float, float]],
    scaler: StandardScaler,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Preprocess a single patient's DataFrame through the complete pipeline.

    Pipeline Steps:
    1. Remove duplicate rows
    2. Forward fill missing values
    3. Backward fill remaining missing values
    4. Global median imputation for remaining NaNs
    5. IQR outlier clipping
    6. StandardScaler feature normalization
    7. Retain SepsisLabel untouched

    Args:
        df: Patient raw DataFrame.
        feature_cols: Feature column names.
        global_medians: Precalculated global column medians.
        iqr_bounds: Precalculated IQR lower/upper bounds.
        scaler: Pre-fitted StandardScaler.

    Returns:
        Tuple containing:
            - Fully preprocessed patient DataFrame.
            - Dictionary of per-patient statistics.
    """
    # 1. Remove duplicate rows
    df_step1, duplicates_removed = remove_duplicate_rows(df)

    # 2. Forward fill
    df_step2 = forward_fill_patient(df_step1)

    # 3. Backward fill
    df_step3 = backward_fill_patient(df_step2)

    # 4. Global median imputation
    df_step4 = median_impute_remaining(df_step3, global_medians)

    # 5. Outlier clipping
    df_step5, clipped_count, clipped_per_feat = clip_outliers_iqr(
        df_step4, feature_cols, iqr_bounds
    )

    # 6. Normalize features
    df_final = normalize_features(df_step5, feature_cols, scaler)

    stats = {
        "duplicates_removed": duplicates_removed,
        "outliers_clipped": clipped_count,
        "outliers_clipped_per_feature": clipped_per_feat,
    }

    return df_final, stats


def preprocess_all_patients(
    patients: Dict[str, pd.DataFrame],
    progress_bar: bool = True,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    """
    Preprocess all loaded patient DataFrames across the dataset.

    Computes global statistics (medians, IQR bounds, StandardScaler fit)
    on the combined dataset before transforming individual patients.

    Args:
        patients: Dictionary mapping patient IDs to raw DataFrames.
        progress_bar: Whether to display a tqdm progress bar.

    Returns:
        Tuple containing:
            - Dictionary mapping patient IDs to preprocessed DataFrames.
            - Global preprocessing summary dictionary.
    """
    if not patients:
        raise ValueError("No patients provided for preprocessing.")

    first_df = next(iter(patients.values()))
    target_col = "SepsisLabel"
    feature_cols = [c for c in first_df.columns if c != target_col]

    # Calculate initial missing values before preprocessing
    initial_total_missing = 0
    initial_rows = 0
    all_raw_dfs = []

    for df in patients.values():
        initial_total_missing += int(df.isnull().sum().sum())
        initial_rows += len(df)
        all_raw_dfs.append(df)

    # Combine for global statistics computation
    combined_raw = pd.concat(all_raw_dfs, ignore_index=True)

    # Pass 1: Deduplicate & fill for global reference fitting
    combined_clean = combined_raw.drop_duplicates()
    combined_filled = combined_clean.bfill().ffill()

    # Calculate global medians for imputation fallback (e.g. 0.0 if column completely empty)
    global_medians = combined_filled[feature_cols].median().fillna(0.0)

    # Impute any remaining NaNs in combined reference data
    for col in feature_cols:
        combined_filled[col] = combined_filled[col].fillna(global_medians[col])

    # Compute global IQR bounds
    iqr_bounds = compute_iqr_bounds(combined_filled, feature_cols)

    # Clip outliers in reference data to fit StandardScaler cleanly
    combined_clipped = combined_filled.copy()
    for col in feature_cols:
        lower, upper = iqr_bounds[col]
        combined_clipped[col] = combined_clipped[col].clip(lower=lower, upper=upper)

    # Fit StandardScaler globally on feature columns
    scaler = StandardScaler()
    scaler.fit(combined_clipped[feature_cols])

    # Transform each patient
    processed_patients: Dict[str, pd.DataFrame] = {}
    total_duplicates_removed = 0
    total_outliers_clipped = 0
    overall_clipped_per_feature: Dict[str, int] = {col: 0 for col in feature_cols}
    final_total_missing = 0

    pbar = tqdm(
        patients.items(),
        desc="Preprocessing patient data",
        disable=not progress_bar,
    )

    for pid, df in pbar:
        processed_df, stats = preprocess_patient(
            df=df,
            feature_cols=feature_cols,
            global_medians=global_medians,
            iqr_bounds=iqr_bounds,
            scaler=scaler,
        )
        processed_patients[pid] = processed_df
        total_duplicates_removed += stats["duplicates_removed"]
        total_outliers_clipped += stats["outliers_clipped"]
        final_total_missing += int(processed_df.isnull().sum().sum())

        for col, count in stats["outliers_clipped_per_feature"].items():
            overall_clipped_per_feature[col] += count

    summary = {
        "num_processed_patients": len(processed_patients),
        "initial_total_rows": initial_rows,
        "duplicate_rows_removed": total_duplicates_removed,
        "final_total_rows": initial_rows - total_duplicates_removed,
        "missing_values_before": initial_total_missing,
        "missing_values_after": final_total_missing,
        "total_outliers_clipped": total_outliers_clipped,
        "outliers_clipped_per_feature": overall_clipped_per_feature,
        "feature_columns": feature_cols,
        "target_column": target_col,
    }

    return processed_patients, summary


def save_processed_patients(
    processed_patients: Dict[str, pd.DataFrame],
    output_dir: Union[str, Path] = DEFAULT_PROCESSED_DIR,
    progress_bar: bool = True,
) -> List[Path]:
    """
    Save each processed patient DataFrame as a .parquet file inside output_dir.

    Args:
        processed_patients: Dictionary mapping patient IDs to processed DataFrames.
        output_dir: Output directory path.
        progress_bar: Whether to show progress bar.

    Returns:
        List of Path objects for all created .parquet files.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    saved_paths: List[Path] = []
    pbar = tqdm(
        processed_patients.items(),
        desc="Saving parquet files",
        disable=not progress_bar,
    )

    for pid, df in pbar:
        file_path = out_path / f"{pid}.parquet"
        df.to_parquet(file_path, index=False)
        saved_paths.append(file_path)

    return saved_paths


def save_summary_json(
    summary: Dict[str, Any],
    output_path: Union[str, Path] = DEFAULT_SUMMARY_PATH,
) -> Path:
    """
    Save preprocessing summary dictionary to a JSON file.

    Args:
        summary: Preprocessing summary dictionary.
        output_path: Output JSON file path.

    Returns:
        Path object to created JSON file.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)
    print(f"Preprocessing summary saved to: {path.resolve()}")
    return path


if __name__ == "__main__":
    print("Executing preprocessing pipeline...")
    raw_patients = load_all_patients(progress_bar=True)
    processed_dict, summary_dict = preprocess_all_patients(
        raw_patients, progress_bar=True
    )

    save_processed_patients(processed_dict, progress_bar=True)
    save_summary_json(summary_dict)

    print("\n" + "=" * 60)
    print("PREPROCESSING PIPELINE COMPLETE")
    print("=" * 60)
    print(f"Processed Patients: {summary_dict['num_processed_patients']}")
    print(f"Duplicates Removed: {summary_dict['duplicate_rows_removed']}")
    print(f"Missing Values Before: {summary_dict['missing_values_before']}")
    print(f"Missing Values After:  {summary_dict['missing_values_after']}")
    print(f"Total Outliers Clipped: {summary_dict['total_outliers_clipped']}")
    print("=" * 60)
