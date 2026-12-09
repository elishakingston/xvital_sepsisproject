"""
X-VitalGNN Dataset Loading Module.

This module provides reusable functions to locate, load, and summarize
the PhysioNet Challenge 2019 Sepsis dataset (.psv files) using pathlib and pandas.
"""

from pathlib import Path
from typing import Dict, List, Optional, Union
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"


def get_patient_files(raw_dir: Union[str, Path] = DEFAULT_RAW_DIR) -> List[Path]:
    """
    Recursively find all .psv files inside the specified raw data directory.

    Args:
        raw_dir: Directory path containing raw PhysioNet data files.

    Returns:
        List of Path objects pointing to all discovered .psv files.

    Raises:
        FileNotFoundError: If raw_dir does not exist.
    """
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw data directory not found at: {raw_path.resolve()}")
    return sorted(list(raw_path.rglob("*.psv")))


def load_patient(file_path: Union[str, Path]) -> pd.DataFrame:
    """
    Load a single patient's .psv file into a pandas DataFrame.

    Args:
        file_path: Path to the .psv file.

    Returns:
        DataFrame containing patient vital signs, lab values, and sepsis label.
    """
    path = Path(file_path)
    return pd.read_csv(path, sep="|")


def load_all_patients(
    raw_dir: Union[str, Path] = DEFAULT_RAW_DIR,
    max_patients: Optional[int] = None,
    progress_bar: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Load patient files into a dictionary mapping patient IDs to DataFrames.

    Args:
        raw_dir: Directory containing raw data files.
        max_patients: Optional limit on the number of patients to load.
        progress_bar: Whether to display a tqdm progress bar during loading.

    Returns:
        Dictionary where key is patient ID (file stem) and value is the DataFrame.
    """
    file_paths = get_patient_files(raw_dir)
    if max_patients is not None:
        file_paths = file_paths[:max_patients]

    patients: Dict[str, pd.DataFrame] = {}
    for path in tqdm(file_paths, desc="Loading patient data", disable=not progress_bar):
        patient_id = path.stem
        patients[patient_id] = load_patient(path)

    return patients


def dataset_summary(patients: Dict[str, pd.DataFrame]) -> None:
    """
    Print summary statistics for the loaded patient dataset.

    Prints:
    - Number of patient files
    - Shape of the first patient DataFrame
    - Column names
    - Number of missing values per column across all loaded patients
    - Distribution of SepsisLabel across all hourly records

    Args:
        patients: Dictionary mapping patient IDs to DataFrames.
    """
    if not patients:
        print("No patient data loaded to summarize.")
        return

    num_files = len(patients)
    first_patient_id = next(iter(patients))
    first_df = patients[first_patient_id]
    columns = list(first_df.columns)

    print("=" * 60)
    print("X-VitalGNN DATASET SUMMARY")
    print("=" * 60)
    print(f"Number of patient files: {num_files}")
    print(f"Shape of first patient ({first_patient_id}): {first_df.shape}")
    print(f"\nColumn names ({len(columns)} columns):")
    print(columns)

    # Combine all patient dataframes for overall metrics
    all_dfs = list(patients.values())
    combined_df = pd.concat(all_dfs, ignore_index=True)

    print("\n" + "-" * 60)
    print("Number of missing values per column:")
    print("-" * 60)
    missing_counts = combined_df.isnull().sum()
    missing_pct = (combined_df.isnull().mean() * 100).round(2)
    missing_df = pd.DataFrame(
        {"Missing Count": missing_counts, "Missing (%)": missing_pct}
    )
    print(missing_df.to_string())

    print("\n" + "-" * 60)
    print("Distribution of SepsisLabel (Hourly Records):")
    print("-" * 60)
    sepsis_counts = combined_df["SepsisLabel"].value_counts(dropna=False)
    sepsis_pct = (
        combined_df["SepsisLabel"].value_counts(normalize=True, dropna=False) * 100
    ).round(2)
    sepsis_df = pd.DataFrame({"Count": sepsis_counts, "Percentage (%)": sepsis_pct})
    print(sepsis_df.to_string())

    print("\n" + "-" * 60)
    print("Distribution of Patient-Level Sepsis (Ever Sepsis):")
    print("-" * 60)
    patient_sepsis = pd.Series(
        {pid: df["SepsisLabel"].max() for pid, df in patients.items()}
    )
    patient_sepsis_counts = patient_sepsis.value_counts(dropna=False)
    patient_sepsis_pct = (
        patient_sepsis.value_counts(normalize=True, dropna=False) * 100
    ).round(2)
    patient_summary_df = pd.DataFrame(
        {"Count": patient_sepsis_counts, "Percentage (%)": patient_sepsis_pct}
    )
    print(patient_summary_df.to_string())
    print("=" * 60)


if __name__ == "__main__":
    print("Executing dataset loading module...")
    loaded_patients = load_all_patients()
    dataset_summary(loaded_patients)
