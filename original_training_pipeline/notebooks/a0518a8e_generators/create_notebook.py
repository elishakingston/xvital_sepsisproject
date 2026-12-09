import json
import os

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# **X-VitalGNN**\n",
                "## **Explainable Graph Neural Networks for Early Sepsis Prediction Using ICU Vital Sign Graphs**\n",
                "---\n",
                "**Project Architecture:** End-to-end Explainable Spatio-Temporal Graph Neural Network for early ICU sepsis risk prediction."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### **Section 1 & 2: Project Overview & Objectives**\n",
                "\n",
                "**Clinical Context & Goal:**\n",
                "Sepsis is a life-threatening organ dysfunction caused by a dysregulated host response to infection. Early detection in Intensive Care Units (ICUs) is paramount, as every hour of delayed intervention significantly increases patient mortality.\n",
                "\n",
                "**Key System Objectives:**\n",
                "1. **ICU Time-Series Vital Signs**: Utilize multivariate, continuous and episodic ICU vital signs (`HR`, `O2Sat`, `Temp`, `SBP`, `MAP`, `DBP`, `Resp`).\n",
                "2. **Temporal Vital Sign Graphs**: Construct dynamic patient-specific vital sign graphs capturing non-linear inter-vital correlations and temporal trajectory dynamics.\n",
                "3. **Graph Neural Network (GNN)**: Deploy a GNN architecture for learning topological and temporal representations for early sepsis classification.\n",
                "4. **Model Explainability (XAI)**: Provide faithful post-hoc explanations for predictions by identifying critical vital nodes and relational edges influencing risk scores.\n",
                "5. **6-Hour Early Warning**: Target a **6-hour advance warning horizon** ($H = 6$) prior to clinical onset to ensure actionable clinical lead time.\n",
                "6. **Comprehensive Evaluation**: Evaluate model performance rigorously using **Accuracy, Precision, Recall/Sensitivity, Specificity, F1-Score, AUROC, and AUPRC**."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### **Section 3: Environment Setup & Library Imports**\n",
                "Import essential data manipulation, visualization, scientific computing, and PyTorch deep learning libraries."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Environment & Core Library Imports\n",
                "import os\n",
                "import sys\n",
                "import numpy as np\n",
                "import pandas as pd\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "import networkx as nx\n",
                "import sklearn\n",
                "from sklearn.metrics import (\n",
                "    accuracy_score, precision_score, recall_score, f1_score,\n",
                "    roc_auc_score, average_precision_score, confusion_matrix\n",
                ")\n",
                "import torch\n",
                "import torch.nn as nn\n",
                "import torch.optim as optim\n",
                "\n",
                "# Matplotlib & Visualization Configuration\n",
                "%matplotlib inline\n",
                "plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')\n",
                "plt.rcParams['figure.figsize'] = (10, 6)\n",
                "plt.rcParams['font.size'] = 11\n",
                "\n",
                "print(f\"Python Version: {sys.version.split()[0]}\")\n",
                "print(f\"Pandas Version: {pd.__version__}\")\n",
                "print(f\"NumPy Version: {np.__version__}\")\n",
                "print(f\"PyTorch Version: {torch.__version__}\")\n",
                "print(f\"CUDA Acceleration Available: {torch.cuda.is_available()}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### **Section 4: Dataset Configuration (Google Colab & Local Compatibility)**\n",
                "Define an environment-agnostic path resolver that locates `Dataset.csv` across Google Colab, local directories, or provides a file upload prompt if running in Colab."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Dataset Path Resolution\n",
                "DATASET_FILENAME = \"Dataset.csv\"\n",
                "\n",
                "def resolve_dataset_path(filename=DATASET_FILENAME):\n",
                "    possible_paths = [\n",
                "        filename,                            # Current working directory / local root\n",
                "        os.path.join(\".\", filename),         # Relative path\n",
                "        os.path.join(\"/content\", filename),  # Google Colab default content root\n",
                "    ]\n",
                "    for p in possible_paths:\n",
                "        if os.path.exists(p):\n",
                "            return p\n",
                "    return None\n",
                "\n",
                "DATASET_PATH = resolve_dataset_path()\n",
                "\n",
                "if DATASET_PATH is None:\n",
                "    print(f\"'{DATASET_FILENAME}' not found in default paths.\")\n",
                "    try:\n",
                "        from google.colab import files\n",
                "        print(\"Running in Google Colab. Please upload 'Dataset.csv':\")\n",
                "        uploaded = files.upload()\n",
                "        DATASET_PATH = resolve_dataset_path()\n",
                "    except ImportError:\n",
                "        raise FileNotFoundError(\n",
                "            f\"Please place '{DATASET_FILENAME}' in the working directory.\"\n",
                "        )\n",
                "\n",
                "print(f\"Dataset path resolved: {DATASET_PATH}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### **Section 5: Dataset Loading & Initial Inspection**\n",
                "Load `Dataset.csv` into memory and inspect dataset dimensions, initial records, column schema, unique patient count, and class distribution."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Load Dataset into in-memory pandas DataFrame\n",
                "df_raw = pd.read_csv(DATASET_PATH)\n",
                "\n",
                "print(f\"Dataset Dimensions: {df_raw.shape[0]:,} observations, {df_raw.shape[1]} columns\")\n",
                "print(f\"\\nColumns ({len(df_raw.columns)} total):\\n{list(df_raw.columns)}\\n\")\n",
                "\n",
                "print(\"--- First 5 Rows ---\")\n",
                "display(df_raw.head())\n",
                "\n",
                "# Patient Count and Class Distribution\n",
                "raw_patients = df_raw['Patient_ID'].nunique(dropna=True)\n",
                "raw_label_dist = df_raw['SepsisLabel'].value_counts(dropna=False)\n",
                "\n",
                "print(f\"\\nTotal Unique Patients (non-null): {raw_patients:,}\")\n",
                "print(\"Observation-Level SepsisLabel Distribution:\")\n",
                "print(raw_label_dist)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### **Section 6: Basic Validation & Vital Signs Specification**\n",
                "Validate that mandatory identifiers, temporal variables, target labels, and the 7 required ICU vital signs (`HR`, `O2Sat`, `Temp`, `SBP`, `MAP`, `DBP`, `Resp`) are present in the dataset schema."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Define Target ICU Vital Signs & Required Metadata\n",
                "# Note: EtCO2 is excluded due to 100% missingness; laboratory tests are reserved for multimodal extension\n",
                "REQUIRED_VITALS = ['HR', 'O2Sat', 'Temp', 'SBP', 'MAP', 'DBP', 'Resp']\n",
                "REQUIRED_METADATA = ['Patient_ID', 'ICULOS', 'SepsisLabel']\n",
                "\n",
                "all_required_cols = REQUIRED_METADATA + REQUIRED_VITALS\n",
                "missing_cols = [c for c in all_required_cols if c not in df_raw.columns]\n",
                "\n",
                "if missing_cols:\n",
                "    raise ValueError(f\"Schema validation failed. Missing expected columns: {missing_cols}\")\n",
                "\n",
                "print(\"Schema Validation Passed:\")\n",
                "print(f\"  - Identifier & Temporal Metadata: {REQUIRED_METADATA}\")\n",
                "print(f\"  - ICU Vital Signs ({len(REQUIRED_VITALS)} features): {REQUIRED_VITALS}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### **Section 7: Data Cleaning (Boundary Row Handling)**\n",
                "Filter the in-memory DataFrame by removing strictly the single incomplete trailing boundary row where `Patient_ID`, `ICULOS`, `Age`, `Gender`, and `SepsisLabel` are all missing. The source `Dataset.csv` file remains completely unmodified."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Identify and remove only the unindexed boundary row\n",
                "incomplete_boundary_mask = (\n",
                "    df_raw['Patient_ID'].isna() &\n",
                "    df_raw['ICULOS'].isna() &\n",
                "    df_raw['Age'].isna() &\n",
                "    df_raw['Gender'].isna() &\n",
                "    df_raw['SepsisLabel'].isna()\n",
                ")\n",
                "\n",
                "num_incomplete = incomplete_boundary_mask.sum()\n",
                "print(f\"Incomplete trailing boundary rows detected: {num_incomplete}\")\n",
                "\n",
                "# Construct clean in-memory dataframe\n",
                "df_clean = df_raw[~incomplete_boundary_mask].copy()\n",
                "\n",
                "# Cast ID and Label to exact integer types\n",
                "df_clean['Patient_ID'] = df_clean['Patient_ID'].astype(int)\n",
                "df_clean['SepsisLabel'] = df_clean['SepsisLabel'].astype(int)\n",
                "\n",
                "print(f\"Cleaned In-Memory Dataset Shape: {df_clean.shape[0]:,} rows, {df_clean.shape[1]} columns\")\n",
                "print(f\"Validated Patient Count: {df_clean['Patient_ID'].nunique():,}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### **Section 8: Temporal Ordering & Trajectory Consistency**\n",
                "Sort all observations chronologically by `Patient_ID` and `ICULOS`, and verify temporal monotonicity."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Sort chronologically by Patient_ID and ICULOS\n",
                "df_sorted = df_clean.sort_values(by=['Patient_ID', 'ICULOS']).reset_index(drop=True)\n",
                "\n",
                "# Validate strict temporal monotonicity across all patient trajectories\n",
                "patients_with_gaps = 0\n",
                "for pid, group in df_sorted.groupby('Patient_ID', sort=False):\n",
                "    diffs = np.diff(group['ICULOS'].values)\n",
                "    if not np.allclose(diffs, 1.0):\n",
                "        patients_with_gaps += 1\n",
                "\n",
                "print(\"Temporal Trajectory Verification:\")\n",
                "print(f\"  - Total Patient Cohort: {df_sorted['Patient_ID'].nunique():,} patients\")\n",
                "print(f\"  - Trajectories with Gaps: {patients_with_gaps}\")\n",
                "print(f\"  - Trajectory Monotonicity: {'100% VERIFIED CONTINUOUS' if patients_with_gaps == 0 else 'GAPS DETECTED'}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### **Section 9 & 10: Prediction Task Definition & Temporal Window Parameters**\n",
                "\n",
                "**Early Warning Prediction Formulation:**\n",
                "- **Prediction Goal**: Predict whether a patient will develop sepsis at least **$H$ hours** before clinical onset (`SepsisLabel = 1`).\n",
                "- **Historical Observation Window ($W$)**: Extract vital signs from a historical lookback window of length $W$ hours strictly preceding the prediction horizon.\n",
                "- **Data Leakage Prevention**: All observations within the lead-time buffer and post-onset timesteps are excluded from model input."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# ========================================================\n",
                "# Temporal Window & Prediction Horizon Configuration\n",
                "# ========================================================\n",
                "LOOKBACK_HOURS = 6       # Historical lookback window (W): 6 hours (configurable to 12 hours)\n",
                "PREDICTION_HORIZON = 6   # Early warning lead-time horizon (H): 6 hours before onset\n",
                "\n",
                "print(\"X-VitalGNN Temporal Window Parameters:\")\n",
                "print(f\"  - Historical Lookback Window (W): {LOOKBACK_HOURS} hours\")\n",
                "print(f\"  - Prediction Lead-Time Horizon (H): {PREDICTION_HORIZON} hours\")\n",
                "print(f\"  - Input Features: {REQUIRED_VITALS}\")\n",
                "print(f\"  - Prediction Formulation: Early onset risk classification with {PREDICTION_HORIZON}h advance warning.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### **Section 11: Skeleton Initialization Status**\n",
                "Initialization confirmed. Model architecture, graph construction, and training loops will follow in subsequent project modules."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "print(\"=\" * 60)\n",
                "print(\"X-VitalGNN NOTEBOOK SKELETON CREATED\")\n",
                "print(\"=\" * 60)"
            ]
        }
    ],
    "metadata": {
        "language_info": {
            "name": "python",
            "version": "3.10"
        },
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

target_path = r"c:\Users\srikr\OneDrive\Desktop\project\X-VitalGNN.ipynb"
with open(target_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print(f"Created {target_path} successfully. Size: {os.path.getsize(target_path):,} bytes")
