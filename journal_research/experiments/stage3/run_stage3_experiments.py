"""Stage 3 Sequential Baseline & Shortcut Experimental Runner.

Executes real preliminary training on the existing 14,057-patient Dataset.csv
under the corrected, leak-free Stage 1/Stage 2 risk_set_matched protocol:
- Keeps final Test set LOCKED (strictly evaluates on Validation N=847).
- Reuses cached preprocessing & graph tensors across runs.
- Trains RGCN-12h ONCE from fresh initialization and reuses its frozen encoder
  to construct hybrid RGCN+XGBoost and RGCN+LightGBM models + RGCN-emb-only ablation.
- Exports aggregate metrics, provenance, training histories, and PNG/SVG figures.
  Zero patient-level predictions or identifiers are written to Git-tracked outputs.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from journal_research.configs import load_baseline_config
from journal_research.evaluation import (
    compute_classification_metrics,
    select_optimal_threshold_on_val,
)
from journal_research.models import (
    HybridRGCNGBDT,
    JournalXVitalRGCN,
    LogisticRegressionBaseline,
    RandomForestBaseline,
    StandaloneLightGBMBaseline,
    StandaloneXGBoostBaseline,
    VitalTemporalRNN,
    build_loss_fn,
)
from journal_research.models.hybrid import extract_rgcn_embeddings
from journal_research.training.dataset_cache import prepare_stage2_datasets
from journal_research.training.trainer import PyTorchTrainer, resolve_device, set_reproducible_seed
from journal_research.experiments.stage3.generate_figures import generate_stage3_figures

STAGE3_DIR = Path(__file__).resolve().parent
FIGURES_DIR = STAGE3_DIR / "figures"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _count_torch_params(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _measure_inference_latency(
    predict_fn,
    n_samples: int,
    warmup: int = 2,
    repeats: int = 5,
) -> Dict[str, float]:
    """Time repeated full Validation-split inference on local hardware."""
    for _ in range(warmup):
        _ = predict_fn()
    durations_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = predict_fn()
        durations_ms.append((time.perf_counter() - t0) * 1000.0)
    median_ms = float(np.median(durations_ms))
    return {
        "val_batch_total_ms": round(median_ms, 4),
        "ms_per_sample": round(median_ms / max(1, n_samples), 6),
        "repeats": repeats,
        "warmup": warmup,
    }


def _extract_selected_iter(estimator: Any, model_kind: str) -> str:
    if model_kind in ("xgboost", "rgcn_xgboost", "rgcn_xgboost_12h") or model_kind.startswith("shortcut_"):
        est = estimator.estimator if hasattr(estimator, "estimator") else estimator.clf.estimator
        best_it = getattr(est, "best_iteration", None)
        return str(int(best_it) + 1) if best_it is not None else str(est.n_estimators)
    if model_kind in ("lightgbm", "rgcn_lightgbm", "rgcn_lightgbm_12h"):
        est = estimator.estimator if hasattr(estimator, "estimator") else estimator.clf.estimator
        best_it = getattr(est, "best_iteration_", None)
        return str(int(best_it)) if best_it else str(est.n_estimators)
    return "N/A"


def _count_sklearn_or_gbdt_params(estimator: Any, model_kind: str) -> str:
    if model_kind == "logistic_regression":
        lr = estimator.estimator.named_steps["clf"]
        return str(int(lr.coef_.size + lr.intercept_.size))
    if model_kind == "random_forest":
        rf = estimator.estimator
        nodes = sum(int(t.tree_.node_count) for t in rf.estimators_)
        return f"{len(rf.estimators_)} trees ({nodes} nodes)"
    if model_kind in ("xgboost", "rgcn_xgboost", "rgcn_xgboost_12h") or model_kind.startswith("shortcut_"):
        est = estimator.estimator if hasattr(estimator, "estimator") else estimator.clf.estimator
        booster = est.get_booster()
        return f"{booster.num_boosted_rounds()} trees"
    if model_kind in ("lightgbm", "rgcn_lightgbm", "rgcn_lightgbm_12h"):
        est = estimator.estimator if hasattr(estimator, "estimator") else estimator.clf.estimator
        return f"{est.booster_.num_trees()} trees"
    return "N/A"


def _record_metrics(
    model_id: str,
    family: str,
    horizon: int,
    feature_desc: str,
    y_val: np.ndarray,
    val_probs: np.ndarray,
    opt_thresh: float,
    train_s: float,
    selected_epoch: str,
    param_count: str,
    latency: Dict[str, float],
    ece_bins: int,
) -> Dict[str, Any]:
    m = compute_classification_metrics(
        y_val, val_probs, threshold=opt_thresh, regime="risk_set_matched", ece_bins=ece_bins
    )
    cm = m["confusion_matrix"]
    return {
        "model_id": model_id,
        "model_family": family,
        "lookback_hours": horizon,
        "feature_set": feature_desc,
        "val_n": m["n_samples"],
        "val_pos": m["n_positive"],
        "val_prevalence": round(m["n_positive"] / m["n_samples"], 6),
        "val_threshold": m["threshold"],
        "val_auroc": m["auroc"],
        "val_auprc": m["auprc"],
        "val_accuracy": m["accuracy"],
        "val_balanced_accuracy": m["balanced_accuracy"],
        "val_precision": m["precision"],
        "val_sensitivity": m["sensitivity"],
        "val_specificity": m["specificity"],
        "val_f1": m["f1_score"],
        "val_brier": m["brier_score"],
        "val_ece": m["ece"],
        "tn": cm["tn"],
        "fp": cm["fp"],
        "fn": cm["fn"],
        "tp": cm["tp"],
        "train_duration_s": round(train_s, 3),
        "selected_epoch_or_iter": selected_epoch,
        "param_count": param_count,
        "val_latency_total_ms": latency["val_batch_total_ms"],
        "val_latency_ms_per_sample": latency["ms_per_sample"],
        "calibration_warning": m["calibration_interpretation_warning"],
    }


def _write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _get_peak_rss_mb() -> float:
    """Read current/peak OS process memory in MB with zero Python runtime overhead."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return round(float(pmc.PeakWorkingSetSize) / (1024 * 1024), 2)
        import resource
        return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)
    except Exception:
        return -1.0


def run_stage3() -> Dict[str, Any]:
    run_start_utc = datetime.now(timezone.utc).isoformat()
    cfg = load_baseline_config()
    seed = int(cfg["experiment"]["random_seed"])
    set_reproducible_seed(seed)
    device = resolve_device(cfg["experiment"]["default_device"])

    cache_dir = Path(cfg["experiment"]["cache_dir"])
    ckpt_dir = Path(cfg["experiment"]["checkpoint_dir"]) / "stage3"
    log_dir = Path(cfg["experiment"]["log_dir"]) / "stage3"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    hardware_info = {
        "os": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_cores": os.cpu_count(),
        "torch_version": torch.__version__,
        "device_used": str(device),
        "cuda_available": torch.cuda.is_available(),
    }

    print("[Stage 3] Loading/building cached 12h risk_set_matched bundle (Test LOCKED)...", flush=True)
    t0_cache = time.perf_counter()
    bundle_12h = prepare_stage2_datasets(
        lookback_hours=12,
        regime="risk_set_matched",
        seed=seed,
        include_tabular_all=True,
        include_shortcuts=True,
        allow_locked_test=False,
        cache_dir=cache_dir,
    )
    print(f"[Stage 3] 12h bundle ready in {time.perf_counter() - t0_cache:.1f}s (Train={len(bundle_12h.train.labels)}, Val={len(bundle_12h.val.labels)})", flush=True)
    t0_6h = time.perf_counter()
    bundle_6h = prepare_stage2_datasets(
        lookback_hours=6,
        regime="risk_set_matched",
        seed=seed,
        include_tabular_all=False,
        include_shortcuts=False,
        allow_locked_test=False,
        cache_dir=cache_dir,
    )
    print(f"[Stage 3] 6h bundle ready in {time.perf_counter() - t0_6h:.1f}s (Train={len(bundle_6h.train.labels)}, Val={len(bundle_6h.val.labels)})", flush=True)
    assert bundle_12h.test_locked and bundle_12h.test is None
    assert bundle_6h.test_locked and bundle_6h.test is None
    cache_prep_s = round(time.perf_counter() - t0_cache, 3)

    tr12, va12 = bundle_12h.train, bundle_12h.val
    tr6, va6 = bundle_6h.train, bundle_6h.val
    ece_bins = int(cfg["evaluation"]["ece_bins"])
    thresh_metric = cfg["evaluation"]["optimize_threshold_on_val_metric"]

    baseline_rows: List[Dict[str, Any]] = []
    shortcut_rows: List[Dict[str, Any]] = []
    deep_histories: Dict[str, List[Dict[str, Any]]] = {}
    val_curves_data: Dict[str, Dict[str, Any]] = {}
    model_artifacts: Dict[str, Any] = {}

    def _finalize_baseline(model_id, family, horizon, feat_desc, probs, tr_s, sel_ep, p_cnt, lat_fn, n_val, y_val, store_key=None):
        thr = select_optimal_threshold_on_val(y_val, probs, metric=thresh_metric)
        lat = _measure_inference_latency(lat_fn, n_samples=n_val)
        rec = _record_metrics(
            model_id, family, horizon, feat_desc, y_val, probs, thr, tr_s, sel_ep, p_cnt, lat, ece_bins
        )
        baseline_rows.append(rec)
        key = store_key or model_id
        val_curves_data[key] = {
            "y_true": y_val.copy(),
            "y_prob": probs.copy(),
            "auroc": rec["val_auroc"],
            "auprc": rec["val_auprc"],
        }
        print(f"  -> {model_id}: AUROC={rec['val_auroc']:.4f} | AUPRC={rec['val_auprc']:.4f} | F1={rec['val_f1']:.4f} | t={tr_s:.2f}s")
        return rec

    # =========================================================================
    # PART A: TABULAR BASELINES (12h)
    # =========================================================================
    tabular_specs = [
        ("logistic_regression_12h", "logistic_regression", "Linear", LogisticRegressionBaseline(**cfg["tabular_and_hybrid"]["logistic_regression"], random_state=seed)),
        ("random_forest_12h", "random_forest", "Tree Ensemble", RandomForestBaseline(**cfg["tabular_and_hybrid"]["random_forest"], random_state=seed)),
        ("xgboost_12h", "xgboost", "GBDT", StandaloneXGBoostBaseline(**cfg["tabular_and_hybrid"]["xgboost"], random_state=seed)),
        ("lightgbm_12h", "lightgbm", "GBDT", StandaloneLightGBMBaseline(**cfg["tabular_and_hybrid"]["lightgbm"], random_state=seed)),
    ]
    for model_id, kind, fam, clf in tabular_specs:
        set_reproducible_seed(seed)
        t0 = time.perf_counter()
        clf.fit(tr12.tabular_all, tr12.labels, X_val=va12.tabular_all, y_val=va12.labels, feature_names=tr12.tabular_all_names)
        tr_s = time.perf_counter() - t0
        probs = clf.predict_proba(va12.tabular_all)
        ckpt_p = clf.save(ckpt_dir / f"{model_id}.joblib")
        sel_ep = _extract_selected_iter(clf, kind)
        p_cnt = _count_sklearn_or_gbdt_params(clf, kind)
        _finalize_baseline(
            model_id, fam, 12, f"tabular_all ({tr12.tabular_all.shape[1]}d)",
            probs, tr_s, sel_ep, p_cnt, lambda c=clf: c.predict_proba(va12.tabular_all), len(va12.labels), va12.labels,
        )
        model_artifacts[model_id] = {"checkpoint": str(ckpt_p), "n_features": int(tr12.tabular_all.shape[1])}

    # =========================================================================
    # PART B: DEEP TEMPORAL BASELINES (GRU & LSTM, 12h)
    # =========================================================================
    rcfg = cfg["deep_models"]["rnn"]
    tcfg = cfg["training"]
    crit = build_loss_fn(tcfg["loss"], focal_alpha=tcfg["focal_alpha"], focal_gamma=tcfg["focal_gamma"])

    for rnn_type in ("gru", "lstm"):
        model_id = f"{rnn_type}_12h"
        set_reproducible_seed(seed)
        net = VitalTemporalRNN(
            in_channels=rcfg["in_channels"], hidden_dim=rcfg["hidden_dim"],
            num_layers=rcfg["num_layers"], dropout=rcfg["dropout"], rnn_type=rnn_type,
        )
        trainer = PyTorchTrainer(
            net, crit, is_graph_model=False, lr=tcfg["learning_rate"],
            weight_decay=tcfg["weight_decay"], grad_clip_norm=tcfg["grad_clip_norm"],
            early_stopping_patience=tcfg["early_stopping_patience"], device=device,
            checkpoint_dir=ckpt_dir, run_name=model_id,
        )
        tr_l, va_l = trainer.make_loaders(
            tr12.rnn_sequences, tr12.labels, va12.rnn_sequences, va12.labels,
            batch_size=tcfg["batch_size"], eval_batch_size=tcfg["eval_batch_size"], seed=seed,
        )
        t0 = time.perf_counter()
        fit_res = trainer.fit(tr_l, va_l, epochs=tcfg["epochs"], config=cfg, log_path=log_dir / f"{model_id}_history.json")
        tr_s = time.perf_counter() - t0
        deep_histories[model_id] = fit_res["history"]

        probs = trainer.predict_inputs(va12.rnn_sequences, va12.labels, batch_size=tcfg["eval_batch_size"])
        _finalize_baseline(
            model_id, "Deep RNN", 12, f"rnn_seq (12x{rcfg['in_channels']})",
            probs, tr_s, str(fit_res["best_epoch"]), str(_count_torch_params(trainer.model)),
            lambda trn=trainer: trn.predict_inputs(va12.rnn_sequences, va12.labels, batch_size=tcfg["eval_batch_size"]),
            len(va12.labels), va12.labels,
        )
        model_artifacts[model_id] = {
            "checkpoint": fit_res["best_checkpoint"],
            "checkpoint_sha256": _sha256_file(Path(fit_res["best_checkpoint"])),
            "epochs_ran": fit_res["epochs_ran"],
        }
        del trainer, net
        gc.collect()

    # =========================================================================
    # PART C: RGCN MODELS (6h and 12h, Physiological Only)
    # =========================================================================
    gcfg = cfg["deep_models"]["rgcn"]
    rgcn_12h_trainer = None
    rgcn_12h_ckpt = None

    for horizon, tr_b, va_b in [(6, tr6, va6), (12, tr12, va12)]:
        model_id = f"rgcn_{horizon}h"
        set_reproducible_seed(seed)
        net = JournalXVitalRGCN(
            in_channels=gcfg["in_channels"], hidden_dim=gcfg["hidden_dim"],
            num_layers=gcfg["num_layers"], num_relations=gcfg["num_relations"],
            dropout=gcfg["dropout"], demo_dim=0,
        )
        trainer = PyTorchTrainer(
            net, crit, is_graph_model=True, lr=tcfg["learning_rate"],
            weight_decay=tcfg["weight_decay"], grad_clip_norm=tcfg["grad_clip_norm"],
            early_stopping_patience=tcfg["early_stopping_patience"], device=device,
            checkpoint_dir=ckpt_dir, run_name=model_id,
        )
        tr_l, va_l = trainer.make_loaders(
            tr_b.graphs, None, va_b.graphs, None,
            batch_size=tcfg["batch_size"], eval_batch_size=tcfg["eval_batch_size"], seed=seed,
        )
        t0 = time.perf_counter()
        fit_res = trainer.fit(tr_l, va_l, epochs=tcfg["epochs"], config=cfg, log_path=log_dir / f"{model_id}_history.json")
        tr_s = time.perf_counter() - t0
        deep_histories[model_id] = fit_res["history"]

        probs = trainer.predict_inputs(va_b.graphs, batch_size=tcfg["eval_batch_size"])
        _finalize_baseline(
            model_id, "Spatio-Temporal GNN", horizon, f"phys_graph_{horizon * 7}x11",
            probs, tr_s, str(fit_res["best_epoch"]), str(_count_torch_params(trainer.model)),
            lambda trn=trainer, gs=va_b.graphs: trn.predict_inputs(gs, batch_size=tcfg["eval_batch_size"]),
            len(va_b.labels), va_b.labels,
        )
        ckpt_sha = _sha256_file(Path(fit_res["best_checkpoint"]))
        model_artifacts[model_id] = {
            "checkpoint": fit_res["best_checkpoint"],
            "checkpoint_sha256": ckpt_sha,
            "epochs_ran": fit_res["epochs_ran"],
        }
        if horizon == 12:
            rgcn_12h_trainer = trainer
            rgcn_12h_ckpt = {"path": fit_res["best_checkpoint"], "sha256": ckpt_sha, "best_epoch": fit_res["best_epoch"], "train_s": tr_s}
        else:
            del trainer, net
            gc.collect()

    # =========================================================================
    # PART D: HYBRID MODELS REUSING FROZEN RGCN-12H ENCODER
    # =========================================================================
    assert rgcn_12h_trainer is not None
    t0_emb = time.perf_counter()
    emb_tr, y_tr_emb = extract_rgcn_embeddings(rgcn_12h_trainer.model, tr12.graphs, device=device, batch_size=tcfg["eval_batch_size"])
    emb_va, y_va_emb = extract_rgcn_embeddings(rgcn_12h_trainer.model, va12.graphs, device=device, batch_size=tcfg["eval_batch_size"])
    emb_extract_s = time.perf_counter() - t0_emb

    # Save RGCN torch inference latency for realistic end-to-end hybrid latency note
    rgcn_emb_val_lat = _measure_inference_latency(
        lambda: extract_rgcn_embeddings(rgcn_12h_trainer.model, va12.graphs, device=device, batch_size=tcfg["eval_batch_size"]),
        n_samples=len(va12.labels),
    )

    for gbdt_type in ("xgboost", "lightgbm"):
        model_id = f"rgcn_{gbdt_type}_12h"
        set_reproducible_seed(seed)
        hyb = HybridRGCNGBDT(
            gbdt_type=gbdt_type, random_state=seed, gbdt_params=cfg["tabular_and_hybrid"][gbdt_type]
        )
        t0 = time.perf_counter()
        hyb.fit(
            emb_tr, tr12.clinical_9d, y_tr_emb,
            emb_val=emb_va, clin_val=va12.clinical_9d, y_val=y_va_emb,
            clin_feature_names=tr12.clinical_9d_names,
        )
        fit_s = time.perf_counter() - t0
        probs = hyb.predict_proba(emb_va, va12.clinical_9d)
        ckpt_p = hyb.save(ckpt_dir / f"{model_id}.joblib")

        # Measure full end-to-end Val inference: RGCN encoder pass + GBDT head pass
        def _e2e_hyb_infer(h_clf=hyb):
            ev, _ = extract_rgcn_embeddings(rgcn_12h_trainer.model, va12.graphs, device=device, batch_size=tcfg["eval_batch_size"])
            return h_clf.predict_proba(ev, va12.clinical_9d)

        _finalize_baseline(
            model_id, f"Hybrid RGCN+{gbdt_type.upper()}", 12, "rgcn_emb_128d + clin_9d (137d)",
            probs, fit_s + emb_extract_s, _extract_selected_iter(hyb, model_id), _count_sklearn_or_gbdt_params(hyb, model_id),
            _e2e_hyb_infer, len(va12.labels), va12.labels,
        )
        model_artifacts[model_id] = {
            "checkpoint": str(ckpt_p),
            "encoder_reused": "rgcn_12h",
            "encoder_checkpoint": rgcn_12h_ckpt["path"],
            "encoder_sha256": rgcn_12h_ckpt["sha256"],
            "gbdt_fit_only_s": round(fit_s, 3),
            "embedding_extraction_s": round(emb_extract_s, 3),
            "rgcn_encoder_val_ms": rgcn_emb_val_lat["val_batch_total_ms"],
        }

    # =========================================================================
    # PART E: SHORTCUT & FEATURE ATTRIBUTION CONTROLS
    # =========================================================================
    shortcut_specs = [
        ("missingness_only", "1. Missingness-Only (XGB)"),
        ("time_only", "2. Time-Only Shortcut (XGB)"),
        ("vital_values_only", "3. Vital-Values-Only (XGB)"),
        ("clinical_summary_only", "4. Clinical-Summary-Only (XGB)"),
    ]
    for mode, label_name in shortcut_specs:
        X_tr_s, fnames_s = tr12.shortcut_features[mode]
        X_va_s, _ = va12.shortcut_features[mode]
        set_reproducible_seed(seed)
        clf_s = StandaloneXGBoostBaseline(**cfg["tabular_and_hybrid"]["xgboost"], random_state=seed)
        t0 = time.perf_counter()
        clf_s.fit(X_tr_s, tr12.labels, X_val=X_va_s, y_val=va12.labels, feature_names=fnames_s)
        tr_s = time.perf_counter() - t0
        probs_s = clf_s.predict_proba(X_va_s)
        thr_s = select_optimal_threshold_on_val(va12.labels, probs_s, metric=thresh_metric)
        lat_s = _measure_inference_latency(lambda c=clf_s, xv=X_va_s: c.predict_proba(xv), len(va12.labels))
        rec_s = _record_metrics(
            f"shortcut_{mode}", "Shortcut Control", 12, f"{mode} ({X_tr_s.shape[1]}d)",
            va12.labels, probs_s, thr_s, tr_s, _extract_selected_iter(clf_s, f"shortcut_{mode}"),
            _count_sklearn_or_gbdt_params(clf_s, f"shortcut_{mode}"), lat_s, ece_bins,
        )
        rec_s["control_name"] = label_name
        shortcut_rows.append(rec_s)
        print(f"  [Control] {label_name}: AUROC={rec_s['val_auroc']:.4f} | AUPRC={rec_s['val_auprc']:.4f}")

    # Control 5: Physiological-only RGCN-12h (already evaluated above)
    rgcn12_rec = next(r for r in baseline_rows if r["model_id"] == "rgcn_12h")
    shortcut_rows.append({**rgcn12_rec, "control_name": "5. Physiological RGCN-12h Only"})

    # Control 5b: RGCN-12h Embeddings Only (no clinical 9d fusion) via XGBoost
    set_reproducible_seed(seed)
    hyb_emb_only = HybridRGCNGBDT(
        gbdt_type="xgboost", random_state=seed, gbdt_params=cfg["tabular_and_hybrid"]["xgboost"]
    )
    t0 = time.perf_counter()
    hyb_emb_only.fit(emb_tr, None, y_tr_emb, emb_val=emb_va, clin_val=None, y_val=y_va_emb)
    fit_e_only_s = time.perf_counter() - t0
    probs_eo = hyb_emb_only.predict_proba(emb_va, None)
    thr_eo = select_optimal_threshold_on_val(va12.labels, probs_eo, metric=thresh_metric)
    lat_eo = _measure_inference_latency(lambda: hyb_emb_only.predict_proba(emb_va, None), len(va12.labels))
    rec_eo = _record_metrics(
        "rgcn_emb_only_xgb_12h", "Control Ablation", 12, "rgcn_emb_128d_only",
        va12.labels, probs_eo, thr_eo, fit_e_only_s + emb_extract_s,
        _extract_selected_iter(hyb_emb_only, "rgcn_xgboost"),
        _count_sklearn_or_gbdt_params(hyb_emb_only, "rgcn_xgboost"), lat_eo, ece_bins,
    )
    rec_eo["control_name"] = "6. RGCN Emb Only (XGB, 128d)"
    shortcut_rows.append(rec_eo)

    # Control 6: Graph Embedding + Clinical Feature Fusion (rgcn_xgboost_12h already evaluated)
    hyb12_rec = next(r for r in baseline_rows if r["model_id"] == "rgcn_xgboost_12h")
    shortcut_rows.append({**hyb12_rec, "control_name": "7. RGCN Emb + Clinical Fusion (XGB, 137d)"})

    del rgcn_12h_trainer
    gc.collect()

    # =========================================================================
    # EXPORT CSVs, JSONs, AND FIGURES
    # =========================================================================
    _write_csv(baseline_rows, STAGE3_DIR / "BASELINE_EXPERIMENT_RESULTS.csv")
    _write_csv(shortcut_rows, STAGE3_DIR / "SHORTCUT_CONTROL_RESULTS.csv")

    fig_files = generate_stage3_figures(
        baseline_rows, shortcut_rows, deep_histories, val_curves_data, FIGURES_DIR
    )

    peak_rss_mb = _get_peak_rss_mb()

    training_summary = {
        "stage": "Stage 3 — Preliminary Corrected Baseline Execution",
        "timestamp_utc": run_start_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_scope": "Dataset.csv preliminary subset (14,057 patients; common support [11..58])",
        "regime": "risk_set_matched",
        "test_locked": True,
        "val_positive_prevalence": round(float(va12.labels.mean()), 6),
        "cache_preparation_s": cache_prep_s,
        "peak_process_rss_mb": peak_rss_mb,
        "hardware": hardware_info,
        "baseline_results": baseline_rows,
        "shortcut_control_results": shortcut_rows,
        "deep_training_histories": deep_histories,
        "generated_figures": sorted(fig_files),
    }
    with (STAGE3_DIR / "TRAINING_SUMMARY.json").open("w", encoding="utf-8") as f:
        json.dump(training_summary, f, indent=2)

    provenance = {
        "stage": "Stage 3 Experiment Provenance",
        "git_branch": "journal-development",
        "random_seed": seed,
        "dataset_file": "Dataset.csv (local gitignored preliminary subset)",
        "dataset_verified_patients": 14057,
        "common_support_range_idx": list(cfg["protocol"]["common_support_range"]),
        "physionet_shift_hours": int(cfg["protocol"]["physionet_shift_hours"]),
        "additional_target_shift_hours": int(cfg["protocol"]["additional_target_shift_hours"]),
        "risk_set_ratio_k": int(cfg["protocol"]["risk_set_ratio_k"]),
        "split_sizes": {
            "train_windows_12h": len(tr12.labels),
            "val_windows_12h": len(va12.labels),
            "train_windows_6h": len(tr6.labels),
            "val_windows_6h": len(va6.labels),
            "test_status": "LOCKED (excluded from all Stage 3 runs)",
        },
        "split_sha256_digests": bundle_12h.split_hashes,
        "rgcn_12h_encoder_provenance": {
            "trained_from_fresh_init": True,
            "conference_checkpoint_reused": False,
            "best_epoch": rgcn_12h_ckpt["best_epoch"],
            "checkpoint_path": rgcn_12h_ckpt["path"],
            "checkpoint_sha256": rgcn_12h_ckpt["sha256"],
            "reused_by": ["rgcn_xgboost_12h", "rgcn_lightgbm_12h", "rgcn_emb_only_xgb_12h"],
        },
        "model_artifacts": model_artifacts,
        "full_official_dataset_status": {
            "sets_a_and_b_present_locally": False,
            "reason": "Only preliminary Dataset.csv (14,057 patients) present locally; acquisition protocol documented in FULL_DATASET_READINESS.md",
        },
    }
    with (STAGE3_DIR / "EXPERIMENT_PROVENANCE.json").open("w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)

    return training_summary


if __name__ == "__main__":
    summary = run_stage3()
    print("\n[Stage 3 Complete] Top 5 Baselines by Val AUPRC:")
    for r in sorted(summary["baseline_results"], key=lambda x: x["val_auprc"], reverse=True)[:5]:
        print(f"  {r['model_id']:24s} | AUROC={r['val_auroc']:.4f} | AUPRC={r['val_auprc']:.4f} | F1={r['val_f1']:.4f}")
