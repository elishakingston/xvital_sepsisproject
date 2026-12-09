"""Unified CLI entry point for Stage 2 reproducible baseline & shortcut training.

By default keeps the Test partition LOCKED (evaluates strictly on Validation).
Supports all 7 required baseline models + 5 leakage & shortcut control baselines.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from ..configs import load_baseline_config
from ..evaluation import (
    compute_classification_metrics,
    compute_patient_level_operational_metrics,
    patient_bootstrap_ci,
    select_optimal_threshold_on_val,
)
from ..models import (
    HybridRGCNGBDT,
    JournalXVitalRGCN,
    LogisticRegressionBaseline,
    RandomForestBaseline,
    StandaloneLightGBMBaseline,
    StandaloneXGBoostBaseline,
    VitalTemporalRNN,
    build_loss_fn,
)
from ..models.hybrid import extract_rgcn_embeddings
from .dataset_cache import prepare_stage2_datasets
from .trainer import PyTorchTrainer, resolve_device, set_reproducible_seed

SUPPORTED_MODELS = (
    "logistic_regression",
    "random_forest",
    "xgboost",
    "lightgbm",
    "gru",
    "lstm",
    "rgcn",
    "rgcn_xgboost",
    "rgcn_lightgbm",
    "shortcut_missingness",
    "shortcut_time_only",
    "shortcut_vital_values",
    "shortcut_clinical_summary",
)


def run_single_experiment(
    model_name: str,
    horizon: int = 12,
    regime: str = "risk_set_matched",
    config_path: Optional[str] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    seed: Optional[int] = None,
    device: Optional[str] = None,
    resume_checkpoint: Optional[str] = None,
    cache_dir: Optional[str] = None,
    checkpoint_dir: Optional[str] = None,
    log_dir: Optional[str] = None,
    eval_locked_test: bool = False,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model={model_name}; choose from {SUPPORTED_MODELS}")

    cfg = load_baseline_config(config_path) if config_path else load_baseline_config()
    eff_seed = int(seed if seed is not None else cfg["experiment"]["random_seed"])
    set_reproducible_seed(eff_seed)

    eff_device = resolve_device(device or cfg["experiment"]["default_device"])
    eff_epochs = int(epochs if epochs is not None else (3 if smoke_test else cfg["training"]["epochs"]))
    eff_bs = int(batch_size if batch_size is not None else (64 if smoke_test else cfg["training"]["batch_size"]))
    eff_lr = float(lr if lr is not None else cfg["training"]["learning_rate"])

    eff_cache = Path(cache_dir or cfg["experiment"]["cache_dir"]) if not smoke_test else None
    eff_ckpt_dir = Path(checkpoint_dir or cfg["experiment"]["checkpoint_dir"])
    eff_log_dir = Path(log_dir or cfg["experiment"]["log_dir"])
    eff_ckpt_dir.mkdir(parents=True, exist_ok=True)
    eff_log_dir.mkdir(parents=True, exist_ok=True)

    is_shortcut = model_name.startswith("shortcut_")
    bundle = prepare_stage2_datasets(
        lookback_hours=horizon,
        regime=regime,
        seed=eff_seed,
        include_tabular_all=(model_name in ("logistic_regression", "random_forest", "xgboost", "lightgbm")),
        include_shortcuts=is_shortcut,
        allow_locked_test=(eval_locked_test and not smoke_test),
        max_train_windows=240 if smoke_test else None,
        max_val_windows=80 if smoke_test else None,
        cache_dir=eff_cache,
    )

    run_id = f"{model_name}_w{horizon}_{regime}_seed{eff_seed}"
    train_summary: Dict[str, Any] = {}
    val_probs = None
    test_probs = None

    # 1. Tabular baselines & shortcut controls (XGBoost / LogisticRegression / RandomForest / LightGBM)
    if model_name in ("logistic_regression", "random_forest", "xgboost", "lightgbm") or is_shortcut:
        if is_shortcut:
            mode_map = {
                "shortcut_missingness": "missingness_only",
                "shortcut_time_only": "time_only",
                "shortcut_vital_values": "vital_values_only",
                "shortcut_clinical_summary": "clinical_summary_only",
            }
            feat_mode = mode_map[model_name]
            X_tr, feat_names = bundle.train.shortcut_features[feat_mode]
            X_va, _ = bundle.val.shortcut_features[feat_mode]
            X_te = bundle.test.shortcut_features[feat_mode][0] if bundle.test is not None else None
            clf = StandaloneXGBoostBaseline(**cfg["tabular_and_hybrid"]["xgboost"], random_state=eff_seed)
        else:
            X_tr, feat_names = bundle.train.tabular_all, bundle.train.tabular_all_names
            X_va = bundle.val.tabular_all
            X_te = bundle.test.tabular_all if bundle.test is not None else None
            if model_name == "logistic_regression":
                clf = LogisticRegressionBaseline(**cfg["tabular_and_hybrid"]["logistic_regression"], random_state=eff_seed)
            elif model_name == "random_forest":
                clf = RandomForestBaseline(**cfg["tabular_and_hybrid"]["random_forest"], random_state=eff_seed)
            elif model_name == "xgboost":
                clf = StandaloneXGBoostBaseline(**cfg["tabular_and_hybrid"]["xgboost"], random_state=eff_seed)
            else:
                clf = StandaloneLightGBMBaseline(**cfg["tabular_and_hybrid"]["lightgbm"], random_state=eff_seed)

        clf.fit(X_tr, bundle.train.labels, X_val=X_va, y_val=bundle.val.labels, feature_names=feat_names)
        val_probs = clf.predict_proba(X_va)
        if bundle.test is not None and X_te is not None:
            test_probs = clf.predict_proba(X_te)
        ckpt_path = clf.save(eff_ckpt_dir / f"{run_id}.joblib")
        train_summary = {"checkpoint": str(ckpt_path), "n_features": int(X_tr.shape[1])}

    # 2. Temporal RNN (GRU / LSTM)
    elif model_name in ("gru", "lstm"):
        rcfg = cfg["deep_models"]["rnn"]
        net = VitalTemporalRNN(
            in_channels=rcfg["in_channels"],
            hidden_dim=rcfg["hidden_dim"],
            num_layers=rcfg["num_layers"],
            dropout=rcfg["dropout"],
            rnn_type=model_name,
        )
        crit = build_loss_fn(
            cfg["training"]["loss"],
            focal_alpha=cfg["training"]["focal_alpha"],
            focal_gamma=cfg["training"]["focal_gamma"],
        )
        trainer = PyTorchTrainer(
            net, crit, is_graph_model=False, lr=eff_lr,
            weight_decay=cfg["training"]["weight_decay"],
            grad_clip_norm=cfg["training"]["grad_clip_norm"],
            early_stopping_patience=cfg["training"]["early_stopping_patience"],
            device=eff_device, checkpoint_dir=eff_ckpt_dir, run_name=run_id,
        )
        if resume_checkpoint:
            trainer.resume_from_checkpoint(resume_checkpoint)
        tr_loader, va_loader = trainer.make_loaders(
            bundle.train.rnn_sequences, bundle.train.labels,
            bundle.val.rnn_sequences, bundle.val.labels,
            batch_size=eff_bs, eval_batch_size=cfg["training"]["eval_batch_size"], seed=eff_seed,
        )
        train_summary = trainer.fit(tr_loader, va_loader, epochs=eff_epochs, config=cfg, log_path=eff_log_dir / f"{run_id}_history.json")
        val_probs = trainer.predict_inputs(bundle.val.rnn_sequences, bundle.val.labels)
        if bundle.test is not None:
            test_probs = trainer.predict_inputs(bundle.test.rnn_sequences, bundle.test.labels)

    # 3. RGCN & Hybrid (RGCN + XGBoost / LightGBM)
    elif model_name in ("rgcn", "rgcn_xgboost", "rgcn_lightgbm"):
        gcfg = cfg["deep_models"]["rgcn"]
        net = JournalXVitalRGCN(
            in_channels=gcfg["in_channels"],
            hidden_dim=gcfg["hidden_dim"],
            num_layers=gcfg["num_layers"],
            num_relations=gcfg["num_relations"],
            dropout=gcfg["dropout"],
            demo_dim=0,
        )
        crit = build_loss_fn(
            cfg["training"]["loss"],
            focal_alpha=cfg["training"]["focal_alpha"],
            focal_gamma=cfg["training"]["focal_gamma"],
        )
        rgcn_run_id = f"rgcn_w{horizon}_{regime}_seed{eff_seed}"
        trainer = PyTorchTrainer(
            net, crit, is_graph_model=True, lr=eff_lr,
            weight_decay=cfg["training"]["weight_decay"],
            grad_clip_norm=cfg["training"]["grad_clip_norm"],
            early_stopping_patience=cfg["training"]["early_stopping_patience"],
            device=eff_device, checkpoint_dir=eff_ckpt_dir, run_name=rgcn_run_id,
        )
        if resume_checkpoint:
            trainer.resume_from_checkpoint(resume_checkpoint)
        tr_loader, va_loader = trainer.make_loaders(
            bundle.train.graphs, None, bundle.val.graphs, None,
            batch_size=eff_bs, eval_batch_size=cfg["training"]["eval_batch_size"], seed=eff_seed,
        )
        train_summary = trainer.fit(tr_loader, va_loader, epochs=eff_epochs, config=cfg, log_path=eff_log_dir / f"{rgcn_run_id}_history.json")

        if model_name == "rgcn":
            val_probs = trainer.predict_inputs(bundle.val.graphs)
            if bundle.test is not None:
                test_probs = trainer.predict_inputs(bundle.test.graphs)
        else:
            gbdt_type = "xgboost" if model_name == "rgcn_xgboost" else "lightgbm"
            emb_tr, y_tr = extract_rgcn_embeddings(trainer.model, bundle.train.graphs, device=eff_device, batch_size=eff_bs)
            emb_va, y_va = extract_rgcn_embeddings(trainer.model, bundle.val.graphs, device=eff_device, batch_size=eff_bs)
            hybrid = HybridRGCNGBDT(
                gbdt_type=gbdt_type, random_state=eff_seed, gbdt_params=cfg["tabular_and_hybrid"][gbdt_type]
            )
            hybrid.fit(
                emb_tr, bundle.train.clinical_9d, y_tr,
                emb_val=emb_va, clin_val=bundle.val.clinical_9d, y_val=y_va,
                clin_feature_names=bundle.train.clinical_9d_names,
            )
            val_probs = hybrid.predict_proba(emb_va, bundle.val.clinical_9d)
            if bundle.test is not None:
                emb_te, _ = extract_rgcn_embeddings(trainer.model, bundle.test.graphs, device=eff_device, batch_size=eff_bs)
                test_probs = hybrid.predict_proba(emb_te, bundle.test.clinical_9d)
            hyb_path = hybrid.save(eff_ckpt_dir / f"{run_id}.joblib")
            train_summary["hybrid_checkpoint"] = str(hyb_path)

    # Select threshold strictly on validation set
    opt_thresh = select_optimal_threshold_on_val(
        bundle.val.labels, val_probs, metric=cfg["evaluation"]["optimize_threshold_on_val_metric"]
    )
    val_metrics = compute_classification_metrics(
        bundle.val.labels, val_probs, threshold=opt_thresh, regime=regime, ece_bins=cfg["evaluation"]["ece_bins"]
    )
    val_ops = compute_patient_level_operational_metrics(
        bundle.val.patient_ids, bundle.val.pred_indices, bundle.val.labels, val_probs,
        bundle.first_pos_idx_by_patient, threshold=opt_thresh, regime=regime,
    )

    n_boot = 50 if smoke_test else int(cfg["evaluation"]["bootstrap_iterations"])
    val_ci = patient_bootstrap_ci(
        bundle.val.patient_ids, bundle.val.labels, val_probs, threshold=opt_thresh, n_boot=n_boot, seed=eff_seed
    )

    result: Dict[str, Any] = {
        "run_id": run_id,
        "model": model_name,
        "lookback_hours": horizon,
        "regime": regime,
        "device": str(eff_device),
        "smoke_test": smoke_test,
        "test_locked": bundle.test_locked,
        "selected_val_threshold": opt_thresh,
        "training_summary": train_summary,
        "validation_metrics": val_metrics,
        "validation_operational": val_ops,
        "validation_bootstrap_ci": val_ci,
    }

    if bundle.test is not None and test_probs is not None:
        result["test_metrics"] = compute_classification_metrics(
            bundle.test.labels, test_probs, threshold=opt_thresh, regime=regime, ece_bins=cfg["evaluation"]["ece_bins"]
        )
        result["test_operational"] = compute_patient_level_operational_metrics(
            bundle.test.patient_ids, bundle.test.pred_indices, bundle.test.labels, test_probs,
            bundle.first_pos_idx_by_patient, threshold=opt_thresh, regime=regime,
        )
        result["test_bootstrap_ci"] = patient_bootstrap_ci(
            bundle.test.patient_ids, bundle.test.labels, test_probs, threshold=opt_thresh, n_boot=n_boot, seed=eff_seed
        )

    out_json = eff_log_dir / f"{run_id}_results.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 2 X-VitalGNN baseline or shortcut control.")
    parser.add_argument("--model", required=True, choices=SUPPORTED_MODELS)
    parser.add_argument("--horizon", type=int, default=12, choices=(6, 12))
    parser.add_argument("--regime", default="risk_set_matched", choices=("risk_set_matched", "causal_rolling", "causal_rolling_full"))
    parser.add_argument("--config", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--eval-locked-test", action="store_true", help="Unlock final test evaluation (only after dev freezes)")
    parser.add_argument("--smoke-test", action="store_true", help="Fast subsampled smoke pass (Train/Val only)")
    args = parser.parse_args()

    res = run_single_experiment(
        model_name=args.model,
        horizon=args.horizon,
        regime=args.regime,
        config_path=args.config,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        resume_checkpoint=args.resume,
        cache_dir=args.cache_dir,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        eval_locked_test=args.eval_locked_test,
        smoke_test=args.smoke_test,
    )
    print(json.dumps({
        "run_id": res["run_id"],
        "test_locked": res["test_locked"],
        "val_auroc": res["validation_metrics"]["auroc"],
        "val_auprc": res["validation_metrics"]["auprc"],
        "val_f1": res["validation_metrics"]["f1_score"],
    }, indent=2))


if __name__ == "__main__":
    main()
