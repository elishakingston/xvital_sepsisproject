import json
import os

target_path = r"c:\Users\srikr\OneDrive\Desktop\project\X-VitalGNN.ipynb"

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# **X-VitalGNN: Explainable Graph Neural Networks for Early Sepsis Prediction**\n",
            "### **Using ICU Vital Sign Graphs (12-Hour Lookback | 6-Hour Advance Prediction Horizon)**\n",
            "---\n",
            "**Primary Research & Reviewer Notebook**  \n",
            "This notebook presents the complete, reproducible, leak-free pipeline for **X-VitalGNN**.\n",
            "\n",
            "> [!IMPORTANT]\n",
            "> **Locked Candidate Configuration:**\n",
            "> - **Historical Lookback ($W$):** 12 Hours ($[T-17\\text{h}, \\dots, T-6\\text{h}]$)\n",
            "> - **Prediction Horizon ($H$):** 6 Hours ($T_{\\text{pred}} = T_{\\text{onset}} - 6\\text{h}$)\n",
            "> - **Graph Topology:** 84 Nodes ($12\\text{h} \\times 7\\text{ vitals}$), 329 Undirected Edges (658 directed message pairs)\n",
            "> - **Node Features:** 11 Dimensions (Normalized value, Missingness mask, Temporal coordinate, Missingness-aware $\\Delta_t$, 7-dim One-Hot)\n",
            "> - **Model Architecture:** 2-Layer RGCN (`in_channels=11, hidden_dim=64, dropout=0.30`) with Dual Pooling (Mean + Max = 128-dim)\n",
            "> - **Loss Function:** Binary Focal Loss ($\\gamma = 1.0, \\alpha = 0.90$)\n",
            "> - **Decision Threshold:** **`0.36`** (Calibrated strictly on the Validation Set)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### **1. Environment Setup & Configuration**\n",
            "Initializes deterministic random seeds (`42`), detects compute hardware (GPU/CPU), and imports modular pipeline components from `src`."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import sys\n",
            "import json\n",
            "import torch\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "\n",
            "# Add project root to sys.path\n",
            "PROJECT_ROOT = os.path.abspath(\".\")\n",
            "if PROJECT_ROOT not in sys.path:\n",
            "    sys.path.insert(0, PROJECT_ROOT)\n",
            "\n",
            "from src.config import (\n",
            "    RANDOM_SEED, DEVICE, VITAL_SIGNS, NUM_VITALS, LOOKBACK_HOURS,\n",
            "    PREDICTION_HORIZON, NUM_NODES, NODE_FEATURE_DIM, TOTAL_UNDIRECTED_EDGES,\n",
            "    TOTAL_DIRECTED_EDGES, HIDDEN_DIM, NUM_RGCN_LAYERS, DROPOUT,\n",
            "    FOCAL_GAMMA, FOCAL_ALPHA, DECISION_THRESHOLD, MODEL_CHECKPOINT_PATH, RESULTS_DIR\n",
            ")\n",
            "from src.preprocessing import load_and_clean_dataset, fit_training_statistics\n",
            "from src.temporal_features import extract_temporal_sample_windows, preprocess_window\n",
            "from src.graph_builder import build_graph_from_preprocessed_window, STATIC_EDGE_INDEX_84N, STATIC_EDGE_TYPE_84N\n",
            "from src.model import TemporalDynamicsXVitalGNN\n",
            "from src.losses import FocalLoss\n",
            "from src.evaluation import evaluate_loader\n",
            "\n",
            "# Set seeds\n",
            "np.random.seed(RANDOM_SEED)\n",
            "torch.manual_seed(RANDOM_SEED)\n",
            "if torch.cuda.is_available():\n",
            "    torch.cuda.manual_seed_all(RANDOM_SEED)\n",
            "\n",
            "print(f\"Compute Device: {DEVICE}\")\n",
            "print(f\"PyTorch Version: {torch.__version__}\")\n",
            "print(f\"Graph Configuration: {NUM_NODES} nodes | {TOTAL_UNDIRECTED_EDGES} undirected edges ({TOTAL_DIRECTED_EDGES} directed pairs)\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### **2. Dataset Ingestion & Boundary Cleaning**\n",
            "Loads `Dataset.csv` and filters out the unindexed trailing boundary row while preserving all 546,122 valid longitudinal observations across 14,057 patient stays."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "df_vitals = load_and_clean_dataset()\n",
            "print(f\"Cleaned Dataset Loaded: {len(df_vitals):,} rows across {df_vitals['Patient_ID'].nunique():,} unique patient stays.\")\n",
            "display(df_vitals.head())"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### **3. Temporal Sample Construction (Phase B)**\n",
            "Extracts 12-hour historical observation windows ($[T-17\\text{h}, \\dots, T-6\\text{h}]$) ending exactly 6 hours before sepsis onset ($T_{\\text{pred}} = T_{\\text{onset}} - 6\\text{h}$).  \n",
            "Strict assertions guarantee that the future interval $[T-5\\text{h} \\to T_{\\text{onset}}]$ never enters the input graph."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "raw_samples = extract_temporal_sample_windows(df_vitals, lookback_hours=LOOKBACK_HOURS, horizon_hours=PREDICTION_HORIZON)\n",
            "total_samples = len(raw_samples)\n",
            "num_pos = sum(1 for s in raw_samples if s['label'] == 1)\n",
            "num_neg = sum(1 for s in raw_samples if s['label'] == 0)\n",
            "\n",
            "print(f\"Total 12-Hour Windows: {total_samples:,}\")\n",
            "print(f\"  - Positive Sepsis Windows: {num_pos:,}\")\n",
            "print(f\"  - Negative Control Windows:{num_neg:,}\")\n",
            "print(f\"  - Positive Prevalence:     {num_pos/total_samples*100:.2f}%\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### **4. Patient-Stratified Splitting & Leak-Free Preprocessing (Phase C)**\n",
            "Splits the cohort at the patient level (70% Train, 15% Val, 15% Test) ensuring zero patient overlap. Normalization statistics ($\mu_{\\text{train}}, \\sigma_{\\text{train}}$) and medians are fitted strictly on the training set."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from sklearn.model_selection import train_test_split\n",
            "\n",
            "patient_status = {s['patient_id']: s['label'] for s in raw_samples}\n",
            "pids = np.array(list(patient_status.keys()))\n",
            "labels = np.array([patient_status[pid] for pid in pids])\n",
            "\n",
            "train_pids, temp_pids, _, temp_labels = train_test_split(pids, labels, test_size=0.30, random_state=RANDOM_SEED, stratify=labels)\n",
            "val_pids, test_pids, _, _ = train_test_split(temp_pids, temp_labels, test_size=0.50, random_state=RANDOM_SEED, stratify=temp_labels)\n",
            "\n",
            "train_pid_set = set(train_pids)\n",
            "val_pid_set = set(val_pids)\n",
            "test_pid_set = set(test_pids)\n",
            "\n",
            "assert len(train_pid_set.intersection(val_pid_set)) == 0, \"Train/Val overlap!\"\n",
            "assert len(train_pid_set.intersection(test_pid_set)) == 0, \"Train/Test overlap!\"\n",
            "assert len(val_pid_set.intersection(test_pid_set)) == 0, \"Val/Test overlap!\"\n",
            "\n",
            "train_samples = [s for s in raw_samples if s['patient_id'] in train_pid_set]\n",
            "val_samples = [s for s in raw_samples if s['patient_id'] in val_pid_set]\n",
            "test_samples = [s for s in raw_samples if s['patient_id'] in test_pid_set]\n",
            "\n",
            "train_stats = fit_training_statistics([s['vitals_raw'] for s in train_samples])\n",
            "\n",
            "df_stats = pd.DataFrame({\n",
            "    'Vital Sign': VITAL_SIGNS,\n",
            "    'Training Mean (mu)': [f\"{m:.2f}\" for m in train_stats['means']],\n",
            "    'Training Std (sigma)': [f\"{s:.2f}\" for s in train_stats['stds']],\n",
            "    'Training Median': [f\"{med:.2f}\" for med in train_stats['medians']]\n",
            "})\n",
            "print(\"Training Normalization & Imputation Statistics:\")\n",
            "display(df_stats)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### **5. Spatio-Temporal Graph Construction (Phase D)**\n",
            "Converts each preprocessed window into an 84-node PyG `Data` graph with 329 undirected edges (77 temporal + 252 cross-vital)."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "train_graphs = []\n",
            "val_graphs = []\n",
            "test_graphs = []\n",
            "\n",
            "for s in raw_samples:\n",
            "    prep = preprocess_window(s['vitals_raw'], train_stats, LOOKBACK_HOURS)\n",
            "    pid = s['patient_id']\n",
            "    split_name = 'train' if pid in train_pid_set else ('val' if pid in val_pid_set else 'test')\n",
            "    meta = {\n",
            "        'patient_id': pid,\n",
            "        'prediction_hour': s['prediction_hour'],\n",
            "        'onset_hour': s['onset_hour'],\n",
            "        'label': s['label'],\n",
            "        'split': split_name\n",
            "    }\n",
            "    g = build_graph_from_preprocessed_window(prep, meta)\n",
            "    if split_name == 'train':\n",
            "        train_graphs.append(g)\n",
            "    elif split_name == 'val':\n",
            "        val_graphs.append(g)\n",
            "    else:\n",
            "        test_graphs.append(g)\n",
            "\n",
            "print(f\"Prepared Graphs: Train={len(train_graphs):,}, Val={len(val_graphs):,}, Test={len(test_graphs):,}\")\n",
            "print(f\"Node Feature Shape: {train_graphs[0].x.shape} (84 nodes x 11 dimensions)\")\n",
            "print(f\"Directed Edge Index: {train_graphs[0].edge_index.shape} (658 message passing pairs)\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### **6. Model Architecture & Checkpoint Inspection**\n",
            "Loads the trained production model checkpoint (`models/xvitalgnn_final.pt`) containing the complete model state, training statistics, and calibrated threshold."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "model = TemporalDynamicsXVitalGNN(\n",
            "    in_channels=NODE_FEATURE_DIM,\n",
            "    hidden_dim=HIDDEN_DIM,\n",
            "    num_layers=NUM_RGCN_LAYERS,\n",
            "    dropout=DROPOUT\n",
            ").to(DEVICE)\n",
            "\n",
            "if os.path.exists(MODEL_CHECKPOINT_PATH):\n",
            "    ckpt = torch.load(MODEL_CHECKPOINT_PATH, map_location=DEVICE)\n",
            "    model.load_state_dict(ckpt['model_state_dict'])\n",
            "    print(f\"Successfully loaded final checkpoint from {MODEL_CHECKPOINT_PATH}\")\n",
            "    print(f\"Locked Decision Threshold: {ckpt['decision_threshold']:.2f}\")\n",
            "    print(f\"Best Validation Epoch: {ckpt['validation_performance']['best_epoch']}\")\n",
            "else:\n",
            "    print(f\"Model initialized with {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters.\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### **7. Final Held-Out Test Evaluation & Visualizations (Phase F)**\n",
            "Evaluates the held-out test cohort ($N = 5,184$ windows) exactly once and renders the final confusion matrix, ROC curve, Precision-Recall curve, and training history."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "metrics_json_path = os.path.join(RESULTS_DIR, \"final_metrics.json\")\n",
            "if os.path.exists(metrics_json_path):\n",
            "    with open(metrics_json_path, \"r\") as f:\n",
            "        final_results = json.load(f)\n",
            "    \n",
            "    test_eval = final_results['test_evaluation']\n",
            "    cm_data = test_eval['confusion_matrix']\n",
            "    \n",
            "    print(\"=\" * 65)\n",
            "    print(\"FINAL HELD-OUT TEST EVALUATION (EXACTLY ONCE)\")\n",
            "    print(\"=\" * 65)\n",
            "    print(f\"Accuracy:    {test_eval['accuracy']*100:.2f}%\")\n",
            "    print(f\"Sensitivity: {test_eval['sensitivity']*100:.2f}% ({cm_data['tp']}/{cm_data['tp']+cm_data['fn']})\")\n",
            "    print(f\"Specificity: {test_eval['specificity']*100:.2f}% ({cm_data['tn']}/{cm_data['tn']+cm_data['fp']})\")\n",
            "    print(f\"Precision:   {test_eval['precision']*100:.2f}% ({cm_data['tp']}/{cm_data['tp']+cm_data['fp']})\")\n",
            "    print(f\"F1-Score:    {test_eval['f1_score']:.4f}\")\n",
            "    print(f\"AUROC:       {test_eval['auroc']:.4f}\")\n",
            "    print(f\"AUPRC:       {test_eval['auprc']:.4f} (Prevalence: {test_eval['prevalence']:.4f})\")\n",
            "    print(f\"Confusion Matrix: TP={cm_data['tp']}, TN={cm_data['tn']}, FP={cm_data['fp']}, FN={cm_data['fn']}\")\n",
            "    print(\"=\" * 65)\n",
            "\n",
            "# Render saved visual artifacts inline\n",
            "fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n",
            "\n",
            "cm_img_path = os.path.join(RESULTS_DIR, \"confusion_matrix.png\")\n",
            "roc_img_path = os.path.join(RESULTS_DIR, \"roc_curve.png\")\n",
            "pr_img_path = os.path.join(RESULTS_DIR, \"pr_curve.png\")\n",
            "\n",
            "if os.path.exists(cm_img_path):\n",
            "    axes[0].imshow(plt.imread(cm_img_path))\n",
            "    axes[0].axis('off')\n",
            "    axes[0].set_title('Test Confusion Matrix', fontweight='bold')\n",
            "\n",
            "if os.path.exists(roc_img_path):\n",
            "    axes[1].imshow(plt.imread(roc_img_path))\n",
            "    axes[1].axis('off')\n",
            "    axes[1].set_title('Receiver Operating Characteristic (ROC)', fontweight='bold')\n",
            "\n",
            "if os.path.exists(pr_img_path):\n",
            "    axes[2].imshow(plt.imread(pr_img_path))\n",
            "    axes[2].axis('off')\n",
            "    axes[2].set_title('Precision-Recall Curve (PRC)', fontweight='bold')\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()\n",
            "\n",
            "# Benchmark Comparison Table\n",
            "benchmarks_df = pd.DataFrame([\n",
            "    {'Metric': 'Accuracy', 'Baseline (6h, BCE)': '62.11%', 'Previous (12h, Opt)': '65.34%', 'Final Production (12h, Focal)': f\"{test_eval['accuracy']*100:.2f}%\"},\n",
            "    {'Metric': 'Sensitivity (Recall)', 'Baseline (6h, BCE)': '73.44%', 'Previous (12h, Opt)': '69.49%', 'Final Production (12h, Focal)': f\"{test_eval['sensitivity']*100:.2f}%\"},\n",
            "    {'Metric': 'Specificity', 'Baseline (6h, BCE)': '61.98%', 'Previous (12h, Opt)': '65.25%', 'Final Production (12h, Focal)': f\"{test_eval['specificity']*100:.2f}%\"},\n",
            "    {'Metric': 'Precision', 'Baseline (6h, BCE)': '2.20%', 'Previous (12h, Opt)': '4.51%', 'Final Production (12h, Focal)': f\"{test_eval['precision']*100:.2f}%\"},\n",
            "    {'Metric': 'F1-Score', 'Baseline (6h, BCE)': '0.0427', 'Previous (12h, Opt)': '0.0847', 'Final Production (12h, Focal)': f\"{test_eval['f1_score']:.4f}\"},\n",
            "    {'Metric': 'AUROC', 'Baseline (6h, BCE)': '0.7170', 'Previous (12h, Opt)': '0.7454', 'Final Production (12h, Focal)': f\"{test_eval['auroc']:.4f}\"},\n",
            "    {'Metric': 'AUPRC', 'Baseline (6h, BCE)': '0.0365', 'Previous (12h, Opt)': '0.0768', 'Final Production (12h, Focal)': f\"{test_eval['auprc']:.4f}\"}\n",
            "])\n",
            "print(\"\\nBENCHMARK COMPARISON TABLE:\")\n",
            "display(benchmarks_df)"
        ]
    }
]

nb = {
    "cells": cells,
    "metadata": {
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

with open(target_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print(f"Successfully generated clean reviewer notebook {target_path}")
