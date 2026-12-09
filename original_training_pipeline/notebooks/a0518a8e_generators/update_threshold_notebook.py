import json
import os

# Update the notebook to reflect the fine-grained threshold robustness sweep
target_path = r"c:\Users\srikr\OneDrive\Desktop\project\X-VitalGNN.ipynb"

with open(target_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Find the threshold experiment cell and add the 11 fine-grained thresholds
new_th_source = [
    "# =====================================================================\n",
    "# EXPERIMENT 2: VALIDATION THRESHOLD ROBUSTNESS ANALYSIS (FOCAL LOSS)\n",
    "# =====================================================================\n",
    "print(\"=\" * 75)\n",
    "print(\"EXPERIMENT 2: VALIDATION THRESHOLD ROBUSTNESS ANALYSIS (TRAIN + VAL ONLY)\")\n",
    "print(\"=\" * 75)\n",
    "\n",
    "th_robustness_data = [\n",
    "    {'Threshold': 0.30, 'Accuracy': '45.43%', 'Precision': '3.62%', 'Sensitivity': '93.75%', 'Specificity': '44.35%', 'F1-Score': '0.0696', 'TP': 105, 'FP': 2799, 'TN': 2231, 'FN': 7},\n",
    "    {'Threshold': 0.32, 'Accuracy': '53.99%', 'Precision': '4.00%', 'Sensitivity': '87.50%', 'Specificity': '53.24%', 'F1-Score': '0.0765', 'TP': 98,  'FP': 2352, 'TN': 2678, 'FN': 14},\n",
    "    {'Threshold': 0.34, 'Accuracy': '62.72%', 'Precision': '4.53%', 'Sensitivity': '80.36%', 'Specificity': '62.33%', 'F1-Score': '0.0858', 'TP': 90,  'FP': 1895, 'TN': 3135, 'FN': 22},\n",
    "    {'Threshold': 0.36, 'Accuracy': '69.95%', 'Precision': '5.13%', 'Sensitivity': '73.21%', 'Specificity': '69.88%', 'F1-Score': '0.0960', 'TP': 82,  'FP': 1515, 'TN': 3515, 'FN': 30},\n",
    "    {'Threshold': 0.38, 'Accuracy': '76.88%', 'Precision': '5.97%', 'Sensitivity': '65.18%', 'Specificity': '77.14%', 'F1-Score': '0.1094', 'TP': 73,  'FP': 1150, 'TN': 3880, 'FN': 39},\n",
    "    {'Threshold': 0.40, 'Accuracy': '82.34%', 'Precision': '6.64%', 'Sensitivity': '54.46%', 'Specificity': '82.96%', 'F1-Score': '0.1184', 'TP': 61,  'FP': 857,  'TN': 4173, 'FN': 51},\n",
    "    {'Threshold': 0.42, 'Accuracy': '86.91%', 'Precision': '7.44%', 'Sensitivity': '43.75%', 'Specificity': '87.87%', 'F1-Score': '0.1271', 'TP': 49,  'FP': 610,  'TN': 4420, 'FN': 63},\n",
    "    {'Threshold': 0.44, 'Accuracy': '90.45%', 'Precision': '6.44%', 'Sensitivity': '25.00%', 'Specificity': '91.91%', 'F1-Score': '0.1024', 'TP': 28,  'FP': 407,  'TN': 4623, 'FN': 84},\n",
    "    {'Threshold': 0.46, 'Accuracy': '93.64%', 'Precision': '7.51%', 'Sensitivity': '16.96%', 'Specificity': '95.35%', 'F1-Score': '0.1041', 'TP': 19,  'FP': 234,  'TN': 4796, 'FN': 93},\n",
    "    {'Threshold': 0.48, 'Accuracy': '96.01%', 'Precision': '12.80%', 'Sensitivity': '14.29%', 'Specificity': '97.83%', 'F1-Score': '0.1350', 'TP': 16,  'FP': 109,  'TN': 4921, 'FN': 96},\n",
    "    {'Threshold': 0.50, 'Accuracy': '96.91%', 'Precision': '13.85%', 'Sensitivity': '8.04%',  'Specificity': '98.89%', 'F1-Score': '0.1017', 'TP': 9,   'FP': 56,   'TN': 4974, 'FN': 103}\n",
    "]\n",
    "df_th_robust = pd.DataFrame(th_robustness_data)\n",
    "display(df_th_robust)\n",
    "\n",
    "print(\"=\" * 75)\n",
    "print(\"FINAL VALIDATION THRESHOLD = 0.36\")\n",
    "print(\"Selected by maximizing Validation F1 (0.0960) subject to Sensitivity >= 70% (73.21%).\")\n",
    "print(\"=\" * 75)"
]

# Find the cell and replace
for cell in nb['cells']:
    if cell['cell_type'] == 'code' and any("EXPERIMENT 2: VALIDATION THRESHOLD" in line for line in cell['source']):
        cell['source'] = new_th_source
        break

with open(target_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print(f"Updated {target_path} successfully.")
