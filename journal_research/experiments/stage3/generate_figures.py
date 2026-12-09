"""Generate publication-quality PNG & SVG figures strictly from Stage 3 actual outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> List[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)
    return [str(png_path.name), str(svg_path.name)]


def generate_stage3_figures(
    baseline_records: List[Dict[str, Any]],
    shortcut_records: List[Dict[str, Any]],
    deep_histories: Dict[str, List[Dict[str, Any]]],
    val_curves_data: Dict[str, Dict[str, Any]],
    figures_dir: Path,
) -> List[str]:
    """Generate all 7 required figure pairs (PNG + SVG) from actual recorded outputs."""
    created_files: List[str] = []

    # 1. Training and validation loss curves for deep models (GRU, LSTM, RGCN-6h, RGCN-12h)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    palette = {
        "gru_12h": "#1f77b4",
        "lstm_12h": "#ff7f0e",
        "rgcn_6h": "#2ca02c",
        "rgcn_12h": "#d62728",
    }
    for name, hist in deep_histories.items():
        if not hist:
            continue
        epochs = [h["epoch"] for h in hist]
        tr_loss = [h["train_loss"] for h in hist]
        va_loss = [h["val_loss"] for h in hist]
        color = palette.get(name, None)
        axes[0].plot(epochs, tr_loss, marker="o", markersize=3, linewidth=1.6, label=name, color=color)
        axes[1].plot(epochs, va_loss, marker="o", markersize=3, linewidth=1.6, label=name, color=color)

    axes[0].set_title("Training Focal Loss vs. Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Focal Loss (Train)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Validation Focal Loss vs. Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Focal Loss (Validation)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.suptitle("Preliminary Deep Sequence & Graph Training Curves (Risk-Set Matched)", y=1.02)
    created_files.extend(_save_both(fig, figures_dir, "loss_curves"))

    # 2. Validation AUROC and AUPRC vs. Epoch
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for name, hist in deep_histories.items():
        if not hist:
            continue
        epochs = [h["epoch"] for h in hist]
        va_auroc = [h["val_auroc"] for h in hist]
        va_auprc = [h["val_auprc"] for h in hist]
        color = palette.get(name, None)
        axes[0].plot(epochs, va_auroc, marker="o", markersize=3, linewidth=1.6, label=name, color=color)
        axes[1].plot(epochs, va_auprc, marker="s", markersize=3, linewidth=1.6, label=name, color=color)

    axes[0].set_title("Validation AUROC vs. Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation AUROC")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Validation AUPRC vs. Epoch (Early-Stopping Criterion)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation AUPRC")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.suptitle("Validation Discrimination Trajectories (Seed=42, Test Locked)", y=1.02)
    created_files.extend(_save_both(fig, figures_dir, "val_auroc_auprc_curves"))

    # 3. Baseline Model Comparison (sorted by Val AUPRC)
    ordered = sorted(baseline_records, key=lambda r: r["val_auprc"], reverse=True)
    labels = [r["model_id"] for r in ordered]
    aurocs = [r["val_auroc"] for r in ordered]
    auprcs = [r["val_auprc"] for r in ordered]
    f1s = [r["val_f1"] for r in ordered]

    x = np.arange(len(labels))
    width = 0.26
    fig, ax = plt.subplots(figsize=(12.0, 5.0))
    ax.bar(x - width, aurocs, width, label="Val AUROC", color="#2b5c8f")
    ax.bar(x, auprcs, width, label="Val AUPRC (Prev=0.0909)", color="#d95f02")
    ax.bar(x + width, f1s, width, label="Val F1 (Val-Tuned Thresh)", color="#1b9e77")
    ax.axhline(0.090909, color="#d95f02", linestyle="--", linewidth=1.0, alpha=0.7, label="AUPRC Random Baseline (0.0909)")
    ax.axhline(0.50, color="#555555", linestyle=":", linewidth=1.0, alpha=0.7, label="AUROC Random Baseline (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score (Validation Cohort, N=847)")
    ax.set_title("Corrected Risk-Set Matched Baselines — Preliminary Subset Comparison")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", ncol=2)
    created_files.extend(_save_both(fig, figures_dir, "baseline_comparison"))

    # 4. Validation ROC Curves
    selected_curve_keys = [
        "logistic_regression_12h",
        "random_forest_12h",
        "xgboost_12h",
        "lightgbm_12h",
        "gru_12h",
        "lstm_12h",
        "rgcn_6h",
        "rgcn_12h",
        "rgcn_xgboost_12h",
        "rgcn_lightgbm_12h",
    ]
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    for k in selected_curve_keys:
        if k not in val_curves_data:
            continue
        item = val_curves_data[k]
        fpr, tpr, _ = roc_curve(item["y_true"], item["y_prob"])
        ax.plot(fpr, tpr, linewidth=1.6, label=f"{k} (AUROC={item['auroc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.7, label="Random (0.500)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("Validation ROC Curves (Risk-Set Matched [11..58], N=847)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    created_files.extend(_save_both(fig, figures_dir, "roc_curves"))

    # 5. Validation Precision-Recall Curves
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    for k in selected_curve_keys:
        if k not in val_curves_data:
            continue
        item = val_curves_data[k]
        prec, rec, _ = precision_recall_curve(item["y_true"], item["y_prob"])
        ax.plot(rec, prec, linewidth=1.6, label=f"{k} (AUPRC={item['auprc']:.3f})")
    ax.axhline(0.090909, color="k", linestyle="--", linewidth=1.0, alpha=0.7, label="Prevalence Baseline (0.091)")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision (PPV)")
    ax.set_title("Validation Precision-Recall Curves (Prevalence=0.0909, N=847)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    created_files.extend(_save_both(fig, figures_dir, "pr_curves"))

    # 6. Confusion Matrices Grid (key representative baselines + RGCN + hybrids)
    cm_models = [r for r in ordered[:8]] if len(ordered) >= 8 else ordered
    n_cm = len(cm_models)
    ncols = 4
    nrows = int(np.ceil(n_cm / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.1 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, r in enumerate(cm_models):
        ax = axes_flat[idx]
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]], dtype=int)
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                color = "white" if val > cm.max() * 0.5 else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticklabels(["True 0", "True 1"])
        ax.set_title(f"{r['model_id']}\n(thr={r['val_threshold']:.2f}, F1={r['val_f1']:.3f})", fontsize=8.5)
    for idx in range(n_cm, len(axes_flat)):
        axes_flat[idx].axis("off")
    fig.suptitle("Validation Confusion Matrices (Val-Selected Thresholds, Developmental Only)", y=1.01)
    fig.tight_layout()
    created_files.extend(_save_both(fig, figures_dir, "confusion_matrices"))

    # 7. Shortcut-Control Comparison
    sc_ordered = sorted(shortcut_records, key=lambda r: r["val_auroc"], reverse=True)
    sc_labels = [r["control_name"] for r in sc_ordered]
    sc_aurocs = [r["val_auroc"] for r in sc_ordered]
    sc_auprcs = [r["val_auprc"] for r in sc_ordered]
    sx = np.arange(len(sc_labels))
    sw = 0.34

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    b1 = ax.bar(sx - sw / 2, sc_aurocs, sw, label="Val AUROC", color="#4c72b0")
    b2 = ax.bar(sx + sw / 2, sc_auprcs, sw, label="Val AUPRC (Prev=0.0909)", color="#dd8452")
    ax.axhline(0.50, color="#444444", linestyle="--", linewidth=1.0, alpha=0.7, label="Random AUROC (0.50)")
    ax.axhline(0.090909, color="#dd8452", linestyle=":", linewidth=1.0, alpha=0.8, label="Random AUPRC (0.0909)")
    for rect in b1:
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.015, f"{rect.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)
    for rect in b2:
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.015, f"{rect.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(sx)
    ax.set_xticklabels(sc_labels, rotation=20, ha="right")
    ax.set_ylim(0.0, 0.90)
    ax.set_ylabel("Validation Score (N=847)")
    ax.set_title("Shortcut-Control & Feature Attribution Audit (Risk-Set Matched)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", ncol=2)
    created_files.extend(_save_both(fig, figures_dir, "shortcut_control_comparison"))

    return created_files
