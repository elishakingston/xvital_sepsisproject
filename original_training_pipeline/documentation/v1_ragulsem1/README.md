# X-VitalGNN: Explainable Vital Graph Neural Networks for Sepsis Prediction

## 📌 Project Overview
**X-VitalGNN** is a research project designed to model clinical time-series and vital signs data as dynamic or relational graphs using Graph Neural Networks (GNNs) for early sepsis detection and prediction. By leveraging GNN architectures alongside explainability methods (XAI), the goal is to produce accurate, interpretable risk predictions for ICU patients.

## 📊 Dataset
This project uses the **PhysioNet/Computing in Cardiology Challenge 2019** dataset for early prediction of sepsis in intensive care unit (ICU) patients.
- **Raw Data**: Located in `data/raw/` containing `training_setA` and `training_setB`.
- **Features**: Includes hourly vital signs, lab values, and patient demographics.

## 📁 Repository Structure
```
X-VitalGNN/
├── data/
│   ├── raw/          # Raw PhysioNet 2019 Challenge data (training_setA, training_setB)
│   ├── processed/    # Preprocessed data matrices and cleaned features
│   └── graphs/       # Constructed graph datasets (PyTorch Geometric data structures)
├── notebooks/        # Jupyter notebooks for exploratory data analysis (EDA) and prototyping
├── src/              # Source code modules (preprocessing, graph construction, evaluation)
├── models/           # Saved model checkpoints and architecture definitions
├── results/          # Evaluation metrics, figures, plots, and interpretation outputs
├── paper/            # Manuscripts, latex source files, and research notes
├── README.md         # Project documentation
├── requirements.txt  # Python package dependencies
└── .gitignore        # Git ignore rules
```

## 🛠️ Setup & Installation
1. Ensure Python 3.8+ is installed.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Next Steps
- Exploratory Data Analysis (EDA) on vital signs and missingness patterns.
- Data preprocessing & feature engineering.
- Graph construction (patient-level graph representation / temporal dynamic graphs).
- GNN model design and interpretability integration.
