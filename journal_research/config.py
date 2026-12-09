"""Configuration constants for the Stage 1 journal experimental protocol."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "Dataset.csv"
JOURNAL_DIR = Path(__file__).resolve().parent

RANDOM_SEED = 42

# Core vital signs used as spatiotemporal graph nodes
VITAL_SIGNS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
NUM_VITALS = len(VITAL_SIGNS)

# Comparable observation horizons anchored at identical prediction timestamps T_pred
LOOKBACK_OPTIONS = (6, 12)
MAX_LOOKBACK_HOURS = max(LOOKBACK_OPTIONS)

# PhysioNet / CinC Challenge 2019 label semantics:
# SepsisLabel == 1 already starts at (t_sepsis - 6 hours).
# Adding any further shift results in double shifting to (t_sepsis - 12 hours).
PHYSIONET_SHIFT_HOURS = 6
TARGET_ADDITIONAL_SHIFT = 0

# Common-support risk-set matching window (0-based row indices [11..58])
# Ensures every patient contributes 12h lookback [T_pred-11 .. T_pred] without padding
# and stays inside the pre-truncation control support (99.96% of controls have len <= 59).
COMMON_SUPPORT_RANGE = (11, 58)
RISK_SET_RATIO = 10

# Patient split fractions (Train / Val / Test)
SPLIT_RATIOS = (0.70, 0.15, 0.15)

# Columns that must NEVER enter predictive node or tabular feature tensors
FORBIDDEN_FEATURE_COLS = (
    "Patient_ID",
    "SepsisLabel",
    "ICULOS",
    "Hour",
    "HospAdmTime",
    "Unnamed: 0",
)

# Supplemental laboratory/clinical columns tracked during dataset audit
CORE_LAB_COLS = [
    "Lactate",
    "WBC",
    "Creatinine",
    "Platelets",
    "Bilirubin_total",
    "BUN",
    "Glucose",
    "Potassium",
    "Hgb",
    "pH",
    "FiO2",
]
DEMOGRAPHIC_COLS = ["Age", "Gender", "Unit1", "Unit2"]
