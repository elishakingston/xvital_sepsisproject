"""
X-VitalGNN Project Configuration and Hyperparameters.
Locked candidate configuration for the 12-hour / 84-node model.
"""

import os
import torch

# Random Seed for Reproducibility
RANDOM_SEED = 42

# Device Configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Dataset & Physiological Configuration
DATASET_FILENAME = "Dataset.csv"
VITAL_SIGNS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
NUM_VITALS = len(VITAL_SIGNS)

# Temporal Windowing Formulation
LOOKBACK_HOURS = 12           # W = 12 consecutive hours (T-17h to T-6h)
PREDICTION_HORIZON = 6       # H = 6 hours advance lead time (T_pred = T_onset - 6h)
TIME_LABELS_12H = [f"T-{17 - t}h" for t in range(LOOKBACK_HOURS)]

# Graph Topology Specifications (12h Lookback)
NUM_NODES = LOOKBACK_HOURS * NUM_VITALS  # 84 nodes
NODE_FEATURE_DIM = 11                    # 11-dimensional node feature vector
NUM_RELATIONS = 2                        # Type 0: Temporal (77 edges), Type 1: Cross-vital (252 edges)
TOTAL_UNDIRECTED_EDGES = 329             # 329 undirected edges
TOTAL_DIRECTED_EDGES = 658               # 658 message-passing directed pairs

# Model Architecture Specifications
HIDDEN_DIM = 64
NUM_RGCN_LAYERS = 2
DROPOUT = 0.30
GRAPH_EMBEDDING_DIM = 128  # Global Mean Pool (64) + Global Max Pool (64)

# Training Hyperparameters
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 256
MAX_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 10

# Loss Function (Focal Loss)
FOCAL_GAMMA = 1.0
FOCAL_ALPHA = 0.90

# Decision Threshold (Selected strictly on Validation Set)
DECISION_THRESHOLD = 0.36

# Directory Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
CONFIGS_DIR = os.path.join(PROJECT_ROOT, "configs")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
MODEL_CHECKPOINT_PATH = os.path.join(MODELS_DIR, "xvitalgnn_final.pt")
CONFIG_YAML_PATH = os.path.join(CONFIGS_DIR, "model_config.yaml")
