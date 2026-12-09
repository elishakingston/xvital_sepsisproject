import json
import os

NOTEBOOK_PATH = r"c:\Users\srikr\OneDrive\Desktop\project\X-VitalGNN.ipynb"

with open(NOTEBOOK_PATH, "r") as f:
    nb = json.load(f)

md_cell_8 = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## **8. Phase M: Genuinely Trained 6-Hour Production Model & Explainability**\n",
        "---\n",
        "To support environments where clinical workflows capture only the latest 6 consecutive hourly vital records ($[T-11\\text{h}, \\dots, T-6\\text{h}]$), we trained a dedicated **6-Hour Production X-VitalGNN Model** from scratch.\n",
        "\n",
        "> [!IMPORTANT]\n",
        "> **6-Hour Production Model Specifications:**\n",
        "> - **Historical Lookback ($W$):** 6 Hours ($[T-11\\text{h}, \\dots, T-6\\text{h}]$)\n",
        "> - **Prediction Horizon ($H$):** 6 Hours ($T_{\\text{pred}} = T_{\\text{onset}} - 6\\text{h}$)\n",
        "> - **Graph Geometry:** 42 Nodes ($6\\text{h} \\times 7\\text{ vitals}$), 161 Undirected Edges (322 directed message pairs)\n",
        "> - **Node Features:** 11 Dimensions\n",
        "> - **Loss:** Binary Focal Loss ($\\gamma = 1.0, \\alpha = 0.90$)\n",
        "> - **Locked Decision Threshold:** **`0.30`** (Calibrated strictly on the Validation Set)\n",
        "> - **Checkpoint Path:** `models/xvitalgnn_6h_final.pt`"
    ]
}

code_cell_8 = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Load 6-Hour Production Results & Render 6h Performance\n",
        "metrics_6h_path = os.path.join(RESULTS_DIR, \"6h_final_metrics.json\")\n",
        "if os.path.exists(metrics_6h_path):\n",
        "    with open(metrics_6h_path, \"r\") as f:\n",
        "        results_6h = json.load(f)\n",
        "        \n",
        "    test_6h = results_6h['final_test_evaluation']\n",
        "    cm_6h = test_6h['confusion_matrix']\n",
        "    \n",
        "    print(\"=\" * 65)\n",
        "    print(\"FINAL 6-HOUR HELD-OUT TEST EVALUATION (SINGLE PASS)\")\n",
        "    print(\"=\" * 65)\n",
        "    print(f\"Accuracy:    {test_6h['accuracy']*100:.2f}%\")\n",
        "    print(f\"Sensitivity: {test_6h['sensitivity']*100:.2f}% ({cm_6h['tp']}/{cm_6h['tp']+cm_6h['fn']})\")\n",
        "    print(f\"Specificity: {test_6h['specificity']*100:.2f}% ({cm_6h['tn']}/{cm_6h['tn']+cm_6h['fp']})\")\n",
        "    print(f\"Precision:   {test_6h['precision']*100:.2f}% ({cm_6h['tp']}/{cm_6h['tp']+cm_6h['fp']})\")\n",
        "    print(f\"F1-Score:    {test_6h['f1_score']:.4f}\")\n",
        "    print(f\"AUROC:       {test_6h['auroc']:.4f}\")\n",
        "    print(f\"AUPRC:       {test_6h['auprc']:.4f} (Prevalence: {test_6h['prevalence']:.4f}, Lift: {test_6h['auprc_lift']:.2f}x)\")\n",
        "    print(f\"Confusion Matrix: TP={cm_6h['tp']}, TN={cm_6h['tn']}, FP={cm_6h['fp']}, FN={cm_6h['fn']}\")\n",
        "    print(f\"Locked Threshold: {results_6h['locked_threshold']:.2f}\")\n",
        "    print(\"=\" * 65)\n",
        "\n",
        "# Render 6-Hour Visual Artifacts\n",
        "fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n",
        "cm_6h_img = os.path.join(RESULTS_DIR, \"6h_confusion_matrix.png\")\n",
        "roc_6h_img = os.path.join(RESULTS_DIR, \"6h_roc_curve.png\")\n",
        "pr_6h_img = os.path.join(RESULTS_DIR, \"6h_pr_curve.png\")\n",
        "\n",
        "if os.path.exists(cm_6h_img):\n",
        "    axes[0].imshow(plt.imread(cm_6h_img))\n",
        "    axes[0].axis('off')\n",
        "    axes[0].set_title('6-Hour Test Confusion Matrix', fontweight='bold')\n",
        "if os.path.exists(roc_6h_img):\n",
        "    axes[1].imshow(plt.imread(roc_6h_img))\n",
        "    axes[1].axis('off')\n",
        "    axes[1].set_title('6-Hour Test ROC Curve', fontweight='bold')\n",
        "if os.path.exists(pr_6h_img):\n",
        "    axes[2].imshow(plt.imread(pr_6h_img))\n",
        "    axes[2].axis('off')\n",
        "    axes[2].set_title('6-Hour Test Precision-Recall Curve', fontweight='bold')\n",
        "\n",
        "plt.tight_layout()\n",
        "plt.show()\n",
        "\n",
        "# Comprehensive Multi-Model Comparative Table\n",
        "comparison_df = pd.DataFrame([\n",
        "    {'Metric': 'Lookback Window', 'Baseline 6h (BCE)': '6 Hours', '12h Production (Focal)': '12 Hours', '6h Production (Focal)': '6 Hours'},\n",
        "    {'Metric': 'Graph Geometry', 'Baseline 6h (BCE)': '42 Nodes / 161 Edges', '12h Production (Focal)': '84 Nodes / 329 Edges', '6h Production (Focal)': '42 Nodes / 161 Edges'},\n",
        "    {'Metric': 'Decision Threshold', 'Baseline 6h (BCE)': '0.50', '12h Production (Focal)': '0.36', '6h Production (Focal)': '0.30'},\n",
        "    {'Metric': 'Accuracy', 'Baseline 6h (BCE)': '62.11%', '12h Production (Focal)': '60.28%', '6h Production (Focal)': f\"{test_6h['accuracy']*100:.2f}%\"},\n",
        "    {'Metric': 'Sensitivity (Recall)', 'Baseline 6h (BCE)': '73.44%', '12h Production (Focal)': '78.76%', '6h Production (Focal)': f\"{test_6h['sensitivity']*100:.2f}%\"},\n",
        "    {'Metric': 'Specificity', 'Baseline 6h (BCE)': '61.98%', '12h Production (Focal)': '59.87%', '6h Production (Focal)': f\"{test_6h['specificity']*100:.2f}%\"},\n",
        "    {'Metric': 'Precision', 'Baseline 6h (BCE)': '2.20%', '12h Production (Focal)': '4.19%', '6h Production (Focal)': f\"{test_6h['precision']*100:.2f}%\"},\n",
        "    {'Metric': 'F1-Score', 'Baseline 6h (BCE)': '0.0427', '12h Production (Focal)': '0.0796', '6h Production (Focal)': f\"{test_6h['f1_score']:.4f}\"},\n",
        "    {'Metric': 'AUROC', 'Baseline 6h (BCE)': '0.7170', '12h Production (Focal)': '0.7517', '6h Production (Focal)': f\"{test_6h['auroc']:.4f}\"},\n",
        "    {'Metric': 'AUPRC', 'Baseline 6h (BCE)': '0.0365', '12h Production (Focal)': '0.0652', '6h Production (Focal)': f\"{test_6h['auprc']:.4f}\"},\n",
        "    {'Metric': 'Production Checkpoint', 'Baseline 6h (BCE)': 'N/A', '12h Production (Focal)': 'models/xvitalgnn_final.pt', '6h Production (Focal)': 'models/xvitalgnn_6h_final.pt'}\n",
        "])\n",
        "print(\"\\nCOMPREHENSIVE MULTI-MODEL RESEARCH BENCHMARK:\")\n",
        "display(comparison_df)"
    ]
}

has_sec8 = any("Phase M" in "".join(c.get("source", [])) for c in nb["cells"])
if not has_sec8:
    nb["cells"].append(md_cell_8)
    nb["cells"].append(code_cell_8)
    with open(NOTEBOOK_PATH, "w") as f:
        json.dump(nb, f, indent=2)
    print("Appended Section 8 (Phase M: 6-Hour Model) to X-VitalGNN.ipynb successfully.")
else:
    print("Section 8 already present in X-VitalGNN.ipynb.")
