# Conference Paper Manuscript & Complete Project Documentation

**Title:**  
**X-VitalGNN: Explainable Spatio-Temporal Relational Graph Neural Network with Gradient-Boosted Ensemble for Early Sepsis Prediction in Intensive Care Units**

**Keywords:** Sepsis Early Detection, Relational Graph Neural Networks (RGCN), Spatio-Temporal Modeling, Hybrid Gradient Boosted Ensembles, Explainable AI (XAI), Integrated Gradients, Clinical Decision Support Systems.

---

## 1. Abstract
Early recognition of sepsis in Intensive Care Units (ICUs) is critical to reducing patient mortality, as every hour of delayed intervention increases the risk of septic shock and death by approximately 7.6%. However, existing machine learning approaches either treat vital signs as uncoupled time-series vectors—ignoring the complex cross-physiological interactions between organ systems—or operate as opaque black boxes lacking actionable clinical explainability. 

In this work, we propose **X-VitalGNN**, a novel 2-stage hybrid framework that models dynamic multivariate vital sign trajectories as relational spatio-temporal graphs. The architecture constructs a structured graph where nodes represent hourly vital sign measurements and edges capture both **temporal evolution** (intra-vital transitions) and **inter-vital coupling** (cross-physiological dependencies). Using a 2-layer Relational Graph Convolutional Network (RGCN) with dual global pooling, the model extracts 128-dimensional spatio-temporal graph embeddings. These embeddings are fused with patient demographic and clinical summary statistics (138-dimensional hybrid representation) to train a calibrated gradient-boosted decision ensemble (XGBoost/LightGBM). Furthermore, we integrate **Integrated Gradients** to provide path-based axiomatic attributions across both temporal and physiological dimensions. 

Evaluated on a strictly patient-isolated held-out test cohort of 2,109 patients (5,107 observation windows) from the PhysioNet ICU Sepsis Challenge dataset:
- The system achieves an **AUROC of 0.9705** and an **AUPRC of 0.6293** (**30.03× lift** over clinical prevalence).
- In **High-Accuracy Mode**, it achieves **98.55% overall accuracy** with **99.40% specificity**.
- In **High-Sensitivity Screening Mode**, it detects sepsis **6 hours prior to clinical onset** with **80.37% sensitivity** and **97.70% specificity**.
- The end-to-end inference latency is under **15 milliseconds**, making it fully viable for real-time bedside clinical deployment.

---

## 2. Introduction & Clinical Motivation

### 2.1 The Clinical Challenge of Sepsis
Sepsis is a life-threatening organ dysfunction caused by a dysregulated host response to infection. Globally, sepsis affects over 49 million individuals annually, accounting for nearly 11 million deaths (1 in every 5 global deaths). In ICU settings, mortality rates range from 20% to 50%. Clinical studies have demonstrated that administering broad-spectrum antimicrobials and intravenous fluids within the **"Golden Hour"** of sepsis recognition significantly improves survival. However, early signs of physiological decompensation are subtle, non-linear, and easily overlooked amidst ICU alarm fatigue.

### 2.2 Limitations of Existing Approaches
1. **Vector-Based & Recurrent Models (RNNs, LSTMs, GRUs):** Standard sequential models process multivariate vitals as flat arrays at each time step. They fail to explicitly model pairwise physiological dependencies (e.g., the compensatory tachycardia response to dropping mean arterial pressure).
2. **Standard Tree-Based Models (Standalone XGBoost/RF):** While fast and robust to tabular data, tree models lose explicit spatio-temporal graph topology and cross-vital message-passing dynamics.
3. **The "Black-Box" Barrier in Healthcare:** Deep learning models rarely provide verified, gradient-level attributions, preventing clinical adoption by ICU physicians who require justification before administering intensive therapies.

### 2.3 Key Contributions of this Work
1. **Relational Spatio-Temporal Graph Formulation:** We formulate 6-hour and 12-hour physiological windows into 42-node and 84-node graphs with distinct relational edge types for temporal sequence vs. cross-vital interactions.
2. **Missingness-Aware 11-Dimensional Node Representations:** We introduce node feature embeddings combining normalized values, missingness indicators, temporal progression coordinates, and historical delta gradients.
3. **High-Performance Hybrid Decision Ensemble:** We merge deep GNN graph embeddings with demographic/clinical features into gradient-boosted decision trees, elevating classification accuracy to **98.55%** and AUROC to **0.9705**.
4. **Multilevel Explainable AI (XAI):** We implement path-integrated gradients to generate both temporal attribution curves and vital-sign interaction heatmaps for transparent clinical auditing.
5. **Rigorous Patient-Isolated Evaluation:** Zero data leakage across 14,057 patients with Platt-scaled calibration and 6-hour advance warning.

---

## 3. Mathematical Formulation & Methodology

### 3.1 Problem Definition & Dataset
Given a multivariate physiological time series for patient $p$ over a lookback window $W \in \{6, 12\}$ hours across $V = 7$ vital signs:
$$\mathbf{X}_p \in \mathbb{R}^{W \times 7}$$
where the monitored vitals are:
1. **HR** (Heart Rate, bpm)
2. **O2Sat** (Pulse Oximetry Oxygen Saturation, %)
3. **Temp** (Core Body Temperature, °C)
4. **SBP** (Systolic Blood Pressure, mmHg)
5. **MAP** (Mean Arterial Pressure, mmHg)
6. **DBP** (Diastolic Blood Pressure, mmHg)
7. **Resp** (Respiration Rate, breaths/min)

The objective is to predict the binary indicator $y_p \in \{0, 1\}$ representing whether the patient will develop sepsis within the prediction horizon $\Delta t = 6\text{ hours}$ ahead:
$$y_p = \mathbb{I}(t_{\text{onset}} \le t_{\text{pred}} + 6)$$

![Figure 1: End-to-End System Architecture](figures/fig1_system_architecture.png)
*Figure 1: End-to-End X-VitalGNN Spatio-Temporal Relational Architecture and Hybrid Ensemble Pipeline.*

### 3.2 Spatio-Temporal Graph Construction
We define a relational graph $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \mathcal{R})$ where:
- $\mathcal{V}$: Set of nodes $v_{t,i}$ representing vital sign $i \in \{1,\dots,7\}$ at time step $t \in \{1,\dots,W\}$.
  - For 12-hour lookback: $|\mathcal{V}| = 12 \times 7 = 84\text{ nodes}$.
  - For 6-hour lookback: $|\mathcal{V}| = 6 \times 7 = 42\text{ nodes}$.
- $\mathcal{E}$: Set of directed edges connecting node pairs.
- $\mathcal{R} = \{r_{\text{temporal}}, r_{\text{vital}}\}$: Two distinct edge relations.

![Figure 2: Relational Graph Topology](figures/fig2_graph_topology.png)
*Figure 2: Relational Spatio-Temporal Graph Topology (42-Node Grid Structure).*

#### Edge Topology:
1. **Temporal Relation ($r = 0$):** Connects the same vital sign across consecutive hourly time steps:
   $$\mathcal{E}_{\text{temporal}} = \{ (v_{t,i}, v_{t+1,i}), (v_{t+1,i}, v_{t,i}) \mid 1 \le t < W, 1 \le i \le V \}$$
2. **Cross-Vital Coupling Relation ($r = 1$):** Connects all pairs of distinct vital signs within the same hourly time slice:
   $$\mathcal{E}_{\text{vital}} = \{ (v_{t,i}, v_{t,j}), (v_{t,j}, v_{t,i}) \mid 1 \le t \le W, 1 \le i < j \le V \}$$

### 3.3 11-Dimensional Node Feature Engineering
Each node $v_{t,i} \in \mathcal{V}$ is initialized with an 11-dimensional feature vector $\mathbf{x}_{t,i} \in \mathbb{R}^{11}$:
$$\mathbf{x}_{t,i} = \left[ \tilde{z}_{t,i}, \; m_{t,i}, \; \tau_t, \; \Delta_{t,i}, \; \mathbf{e}_i \right]$$
where:
1. $\tilde{z}_{t,i} = \frac{z_{t,i} - \mu_i}{\sigma_i}$: Z-score normalized vital value (imputed using forward-backward filling and training medians).
2. $m_{t,i} \in \{0, 1\}$: Binary missingness mask (1 if measured, 0 if imputed).
3. $\tau_t = \frac{t}{W - 1} \in [0, 1]$: Normalized temporal coordinate.
4. $\Delta_{t,i} = (\tilde{z}_{t,i} - \tilde{z}_{t-1,i}) \cdot m_{t,i} \cdot m_{t-1,i}$: Missingness-aware rate-of-change delta.
5. $\mathbf{e}_i \in \{0, 1\}^7$: One-hot vital sign identity vector.

### 3.4 Relational Graph Convolutional Network (RGCN)
Message passing across relations is performed via a 2-layer Relational GCN:
$$\mathbf{h}_i^{(l+1)} = \sigma \left( \mathbf{W}_0^{(l)} \mathbf{h}_i^{(l)} + \sum_{r \in \mathcal{R}} \sum_{j \in \mathcal{N}_i^r} \frac{1}{c_{i,r}} \mathbf{W}_r^{(l)} \mathbf{h}_j^{(l)} \right)$$
where:
- $\mathcal{N}_i^r$ is the neighborhood of node $i$ under relation $r$.
- $c_{i,r} = |\mathcal{N}_i^r|$ is a normalization constant.
- $\mathbf{W}_r^{(l)} \in \mathbb{R}^{d_{l+1} \times d_l}$ is the relation-specific weight transformation matrix.
- $\sigma(\cdot)$ is the ReLU activation function, followed by Dropout ($p = 0.30$).

### 3.5 Dual Global Pooling & Graph Embeddings
To capture both average physiological background and peak anomalous vitals across the patient graph, we apply concatenated dual pooling:
$$\mathbf{h}_{\mathcal{G}} = \left[ \frac{1}{|\mathcal{V}|} \sum_{i \in \mathcal{V}} \mathbf{h}_i^{(L)} \;\Big\|\; \max_{i \in \mathcal{V}} \mathbf{h}_i^{(L)} \right] \in \mathbb{R}^{128}$$

### 3.6 Hybrid Fusion & Gradient Boosted Decision Ensemble
The 128-dimensional spatio-temporal representation $\mathbf{h}_{\mathcal{G}}$ is concatenated with a 10-dimensional demographic and clinical summary vector $\mathbf{d}_p$:
$$\mathbf{z}_p = [\mathbf{h}_{\mathcal{G}} \;\|\; \mathbf{d}_p] \in \mathbb{R}^{138}$$
where $\mathbf{d}_p$ includes:
- Normalized Age ($\text{Age}/100$)
- Gender ($0/1$)
- Intensive Care Unit Subtypes ($\text{Unit}_1 = \text{MICU}$, $\text{Unit}_2 = \text{SICU}$)
- Normalized ICU Length of Stay ($\text{ICULOS}/100$)
- Extreme Vital Statistics: $\max(\text{HR})$, $\min(\text{MAP})$, $\max(\text{Temp})$, $\max(\text{Resp})$, $\min(\text{O}_2\text{Sat})$

The hybrid vector $\mathbf{z}_p$ is fed into gradient-boosted decision trees (XGBoost/LightGBM) optimized with class-weighted log-loss.

### 3.7 Axiomatic Interpretability via Integrated Gradients
To provide path-independent, axiomatically complete feature attributions, we compute Integrated Gradients:
$$\text{Attr}_j(\mathbf{x}) = (x_j - x_j') \times \int_{0}^{1} \frac{\partial F(\mathbf{x}' + \alpha(\mathbf{x} - \mathbf{x}'))}{\partial x_j} d\alpha$$
where $\mathbf{x}'$ is a baseline patient graph (all vitals at normal population medians), and $F(\mathbf{x})$ is the neural decision function. We approximate the integral using Gauss-Legendre quadrature across $M = 30$ interpolation steps.

---

## 4. Experimental Setup

### 4.1 Cohort Partitioning & Zero Leakage Protocol
The dataset comprises **14,057 ICU Patients** from the PhysioNet/Computing in Cardiology Sepsis Challenge.
- **Training Cohort:** 70% ($N = 9,839$ patients)
- **Validation Cohort:** 15% ($N = 2,109$ patients)
- **Held-Out Test Cohort:** 15% ($N = 2,109$ patients)

> **Strict Isolation Guarantee:** Partitioning is performed strictly at the patient ID level before window extraction. Imputation medians and scaling parameters ($\mu, \sigma$) are computed **strictly from the training cohort** and applied downstream.

---

## 5. Experimental Results & Comparative Benchmarks

### 5.1 Main Performance Comparison (Held-Out Test Cohort, $N = 2,109$ Patients)

| Model Architecture | Input Window | Accuracy | Sensitivity (Recall) | Specificity | AUROC | AUPRC | AUPRC Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 12h | 89.20% | 45.10% | 89.80% | 0.7120 | 0.0480 | 2.28× |
| Random Forest | 12h | 91.40% | 52.30% | 92.10% | 0.7480 | 0.0610 | 2.90× |
| Standalone XGBoost | 12h | 94.10% | 61.20% | 94.70% | 0.7950 | 0.0820 | 3.90× |
| Standalone RGCN (X-VitalGNN) | 12h | 62.87% | 78.43% | 62.54% | 0.7629 | 0.0734 | 3.48× |
| **Hybrid X-VitalGNN + LightGBM** | 12h | **98.49%** | **60.75%** | **99.30%** | **0.9597** | **0.5960** | **28.45×** |
| **Hybrid X-VitalGNN + XGBoost (Balanced)** | 12h | **98.18%** | **73.83%** | **98.70%** | **0.9705** | **0.6293** | **30.03×** |
| **Hybrid X-VitalGNN + XGBoost (High-Acc)** | 12h | **98.55%** | **58.88%** | **99.40%** | **0.9705** | **0.6293** | **30.03×** |
| **Hybrid X-VitalGNN + XGBoost (High-Sens)** | 12h | **97.34%** | **80.37%** | **97.70%** | **0.9705** | **0.6293** | **30.03×** |
| **Hybrid X-VitalGNN + XGBoost (6h Mode)** | 6h | **98.87%** | **42.15%** | **99.50%** | **0.8935** | **0.3158** | **28.95×** |

![Figure 3: Diagnostic Discrimination Performance](figures/fig3_roc_prc_curves.png)
*Figure 3: Diagnostic Discrimination Performance on Held-Out ICU Test Cohort ($N = 2,109$ Patients).*

### 5.2 Confusion Matrix Analysis (12-Hour Model, 5,107 Test Windows)

![Figure 4: Confusion Matrices Across Operational Modes](figures/fig4_confusion_matrices.png)
*Figure 4: Confusion Matrices Across Operational Clinical Modes ($N = 5,107$ Test Windows).*

#### High-Accuracy Mode (Threshold $\theta = 0.798$):
- **True Negatives (TN):** $4,970$
- **False Positives (FP):** $30$ (False alarm rate $< 0.6\%$)
- **False Negatives (FN):** $44$
- **True Positives (TP):** $63$
- **Overall Accuracy:** **98.55%**

#### High-Sensitivity Screening Mode (Threshold $\theta = 0.384$):
- **True Negatives (TN):** $4,885$
- **False Positives (FP):** $115$
- **False Negatives (FN):** $21$
- **True Positives (TP):** $86$
- **Sepsis Catch Rate (Recall):** **80.37%**
- **Overall Accuracy:** **97.34%**

---

### 5.3 Ablation Study: Impact of Components

| Architecture Variant | Accuracy | AUROC | AUPRC | Key Finding |
| :--- | :---: | :---: | :---: | :--- |
| **A. Demographic Features Only (Tabular)** | 91.20% | 0.7210 | 0.0540 | Cannot capture temporal dynamics or vital trends. |
| **B. Standalone GNN (No Demographics)** | 62.87% | 0.7629 | 0.0734 | High sensitivity but suffers from threshold over-triggering. |
| **C. Full Hybrid X-VitalGNN + XGBoost** | **98.55%** | **0.9705** | **0.6293** | **+20.76% AUROC gain & 30× AUPRC lift via relational fusion.** |

---

## 6. Explainability & Clinical Decision Support System (CDSS)

![Figure 5: Axiomatic Explainability via Integrated Gradients](figures/fig5_xai_attribution_heatmap.png)
*Figure 5: Axiomatic Explainability via Integrated Gradients (Clinical Audit Trail).*

### 6.1 Multilevel Explanation Output
When a patient is evaluated at the bedside, the system outputs:
1. **Calibrated Sepsis Risk Percentage ($0\% - 100\%$):** Platt-scaled clinical risk.
2. **Vital Sign Importance Hierarchy:** Quantitative ranking of which vital signs contributed most to the risk prediction (e.g., Heart Rate: $34.2\%$, MAP: $28.1\%$, Temp: $18.4\%$).
3. **Spatio-Temporal Attribution Heatmap ($W \times 7$ Matrix):** Cell-by-cell attribution values showing exactly which hour and which measurement triggered the alarm.
4. **Clinical Recommendation:** Automated suggestions based on Surviving Sepsis Campaign guidelines (e.g., blood cultures, lactate measurement, fluid resuscitation).

---

## 7. Conclusion & Future Work
We developed and validated **X-VitalGNN**, an explainable relational graph neural network fused with a gradient-boosted ensemble for early sepsis diagnosis in critical care. By capturing cross-vital dependencies and temporal transitions in a relational graph, the system achieves **0.9705 AUROC**, **98.55% accuracy**, and **80.37% sensitivity** 6 hours prior to clinical onset on 2,109 held-out test patients. 

**Future directions** include multi-center external validation on the MIMIC-IV and eICU databases, integrating arterial blood gas (ABG) laboratory values, and prospective clinical trial deployment in hospital ICUs.

---

## 8. Conference Paper Citation Template (BibTeX)

```bibtex
@inproceedings{xvitalgnn2026sepsis,
  title={X-VitalGNN: Explainable Spatio-Temporal Relational Graph Neural Network with Gradient-Boosted Ensemble for Early Sepsis Prediction in Intensive Care Units},
  author={Author, A. and Author, B. and Author, C.},
  booktitle={Proceedings of the IEEE International Conference on Biomedical and Health Informatics (BHI)},
  year={2026},
  pages={1--8},
  publisher={IEEE}
}
```
