"""Lightweight smoke verification tests for Stage 2 models, training, and evaluation.

Uses strictly synthetic cohorts (or small subsampled checks) without conducting full
training or touching locked Test data during model development.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from journal_research.configs import load_baseline_config
from journal_research.evaluation import (
    compute_calibration_metrics,
    compute_classification_metrics,
    compute_patient_level_operational_metrics,
    compute_physionet_utility_score,
    patient_bootstrap_ci,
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
from journal_research.training.trainer import (
    PyTorchTrainer,
    resolve_device,
    select_best_by_val_auprc,
    set_reproducible_seed,
)


def _make_stage2_synthetic_df(n_septic: int = 18, n_ctrl: int = 100, seed: int = 77) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    pid = 5000
    for idx in range(n_septic + n_ctrl):
        pid += 1
        is_sep = idx < n_septic
        fpos = int(rng.integers(18, 46)) if is_sep else None
        stay_len = (fpos + 9) if is_sep else int(rng.integers(28, 56))
        unit1 = 1.0 if idx % 2 == 0 else np.nan
        unit2 = np.nan if idx % 2 == 0 else 1.0

        # Weak realistic shift in septic HR & Lactate near fpos so loss decreases meaningfully
        for h in range(stay_len):
            label = 1 if (fpos is not None and h >= fpos) else 0
            hr_base = 96.0 if (fpos is not None and h >= fpos - 4) else 78.0
            o2_base = 93.0 if (fpos is not None and h >= fpos - 3) else 97.5
            rows.append({
                "Unnamed: 0": h,
                "Hour": h,
                "HR": hr_base + float(rng.normal(0, 4)),
                "O2Sat": o2_base + float(rng.normal(0, 1)),
                "Temp": 37.8 if (fpos is not None and h >= fpos - 2) else 36.8,
                "SBP": 105.0 if (fpos is not None and h >= fpos - 2) else 122.0,
                "MAP": 70.0 if (fpos is not None and h >= fpos - 2) else 85.0,
                "DBP": 68.0,
                "Resp": 22.0 if (fpos is not None and h >= fpos - 2) else 16.0,
                "Lactate": 2.8 if (fpos is not None and h >= fpos - 2) else 1.1,
                "WBC": 14.0 if is_sep else 7.5,
                "Creatinine": 1.3,
                "Platelets": 180.0,
                "Bilirubin_total": 0.9,
                "BUN": 18.0,
                "Glucose": 110.0,
                "Age": 65.0 if is_sep else 58.0,
                "Gender": float(idx % 2),
                "Unit1": unit1,
                "Unit2": unit2,
                "HospAdmTime": -4.0,
                "ICULOS": float(h + 1),
                "SepsisLabel": label,
                "Patient_ID": pid,
            })
    return pd.DataFrame(rows)


class TestStage2BaselinesAndInfra(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_baseline_config()
        cls.df = _make_stage2_synthetic_df()
        set_reproducible_seed(42)

        with tempfile.TemporaryDirectory() as cache_tmp:
            cls.bundle_12h = prepare_stage2_datasets(
                df=cls.df,
                lookback_hours=12,
                regime="risk_set_matched",
                seed=42,
                include_tabular_all=True,
                include_shortcuts=True,
                allow_locked_test=False,
                cache_dir=cache_tmp,
            )
            # Verify disk cache reload succeeds cleanly
            cls.bundle_12h_reloaded = prepare_stage2_datasets(
                df=cls.df,
                lookback_hours=12,
                regime="risk_set_matched",
                seed=42,
                include_tabular_all=True,
                include_shortcuts=True,
                allow_locked_test=False,
                cache_dir=cache_tmp,
            )

        cls.bundle_6h = prepare_stage2_datasets(
            df=cls.df,
            lookback_hours=6,
            regime="risk_set_matched",
            seed=42,
            include_tabular_all=False,
            include_shortcuts=False,
            allow_locked_test=False,
        )

    def test_config_test_lock_and_cache_parity(self) -> None:
        self.assertTrue(self.cfg["protocol"]["lock_test_during_dev"])
        self.assertTrue(self.bundle_12h.test_locked)
        self.assertIsNone(self.bundle_12h.test)
        self.assertEqual(self.bundle_12h.split_hashes, self.bundle_12h_reloaded.split_hashes)
        self.assertEqual(len(self.bundle_12h.train.graphs), len(self.bundle_12h_reloaded.train.graphs))
        self.assertEqual(self.bundle_6h.train.graphs[0].x.shape, (42, 11))
        self.assertEqual(self.bundle_12h.train.graphs[0].x.shape, (84, 11))

        # Verify strict patient isolation between Train & Val bundles
        train_pids = set(self.bundle_12h.train.patient_ids.tolist())
        val_pids = set(self.bundle_12h.val.patient_ids.tolist())
        self.assertEqual(len(train_pids & val_pids), 0)

    def test_device_resolution_and_reproducibility(self) -> None:
        dev = resolve_device("auto")
        self.assertIn(dev.type, ("cpu", "cuda"))
        self.assertEqual(resolve_device("cpu").type, "cpu")

    def test_tabular_and_shortcut_baselines_smoke(self) -> None:
        tr = self.bundle_12h.train
        va = self.bundle_12h.val

        models = [
            LogisticRegressionBaseline(random_state=42),
            RandomForestBaseline(n_estimators=20, max_depth=6, random_state=42),
            StandaloneXGBoostBaseline(n_estimators=20, max_depth=3, early_stopping_rounds=5, random_state=42),
            StandaloneLightGBMBaseline(n_estimators=20, max_depth=3, early_stopping_rounds=5, random_state=42),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            for m in models:
                m.fit(tr.tabular_all, tr.labels, X_val=va.tabular_all, y_val=va.labels, feature_names=tr.tabular_all_names)
                probs = m.predict_proba(va.tabular_all)
                self.assertEqual(probs.shape, va.labels.shape)
                self.assertTrue(np.all(np.isfinite(probs)))
                ckpt = m.save(Path(tmpdir) / f"{m.model_name}.joblib")
                reloaded = type(m).load(ckpt)
                np.testing.assert_allclose(probs, reloaded.predict_proba(va.tabular_all), rtol=1e-6, atol=1e-6)

        # Verify all shortcut control feature sets extract & run cleanly
        for mode in ("missingness_only", "time_only", "vital_values_only", "clinical_summary_only"):
            X_tr, _ = tr.shortcut_features[mode]
            X_va, _ = va.shortcut_features[mode]
            clf = StandaloneXGBoostBaseline(n_estimators=15, max_depth=3, early_stopping_rounds=5, random_state=42)
            clf.fit(X_tr, tr.labels, X_val=X_va, y_val=va.labels)
            sp = clf.predict_proba(X_va)
            self.assertEqual(sp.shape, va.labels.shape)

        # In risk_set_matched regime, time_only AUROC must remain near random (~0.5)
        X_time_tr, _ = tr.shortcut_features["time_only"]
        X_time_va, _ = va.shortcut_features["time_only"]
        t_clf = LogisticRegressionBaseline(random_state=42).fit(X_time_tr, tr.labels)
        t_metrics = compute_classification_metrics(va.labels, t_clf.predict_proba(X_time_va), regime="risk_set_matched")
        self.assertLessEqual(t_metrics["auroc"], 0.65)

    def test_rnn_and_rgcn_training_checkpoint_resume_and_hybrid(self) -> None:
        tr = self.bundle_12h.train
        va = self.bundle_12h.val
        crit = build_loss_fn("focal", focal_alpha=0.75, focal_gamma=2.0)

        # 1. GRU & LSTM smoke checks (forward, backward, finite loss)
        for rnn_type in ("gru", "lstm"):
            set_reproducible_seed(42)
            rnn = VitalTemporalRNN(in_channels=21, hidden_dim=16, num_layers=2, dropout=0.1, rnn_type=rnn_type)
            trainer = PyTorchTrainer(rnn, crit, is_graph_model=False, lr=1e-3, early_stopping_patience=5, device="cpu")
            tr_l, va_l = trainer.make_loaders(tr.rnn_sequences, tr.labels, va.rnn_sequences, va.labels, batch_size=32, seed=42)
            hist = trainer.fit(tr_l, va_l, epochs=3)
            self.assertTrue(all(np.isfinite(r["train_loss"]) for r in hist["history"]))

        # 2. RGCN 6h & 12h + checkpoint save/resume + validation grid search + hybrid GBDT
        with tempfile.TemporaryDirectory() as tmpdir:
            # 6h forward/backward check
            set_reproducible_seed(42)
            rgcn_6h = JournalXVitalRGCN(in_channels=11, hidden_dim=32, num_layers=2, num_relations=2, dropout=0.2)
            tr6 = PyTorchTrainer(rgcn_6h, crit, is_graph_model=True, device="cpu")
            l6_tr, l6_va = tr6.make_loaders(self.bundle_6h.train.graphs, None, self.bundle_6h.val.graphs, None, batch_size=32)
            res6 = tr6.fit(l6_tr, l6_va, epochs=2)
            self.assertEqual(res6["epochs_ran"], 2)

            # 12h RGCN training & resume-from-checkpoint verification
            set_reproducible_seed(42)
            rgcn_12h = JournalXVitalRGCN(in_channels=11, hidden_dim=64, num_layers=2, num_relations=2, dropout=0.3)
            tr12 = PyTorchTrainer(
                rgcn_12h, crit, is_graph_model=True, lr=1e-3, checkpoint_dir=tmpdir, run_name="smoke_rgcn_12h", device="cpu"
            )
            l12_tr, l12_va = tr12.make_loaders(tr.graphs, None, va.graphs, None, batch_size=32, seed=42)
            res_p1 = tr12.fit(l12_tr, l12_va, epochs=2, log_path=Path(tmpdir) / "hist.json")
            self.assertTrue(Path(res_p1["best_checkpoint"]).exists())
            self.assertTrue(Path(res_p1["latest_checkpoint"]).exists())

            # Resume from epoch 2 to epoch 4
            rgcn_resumed = JournalXVitalRGCN(in_channels=11, hidden_dim=64, num_layers=2, num_relations=2, dropout=0.3)
            tr_res = PyTorchTrainer(
                rgcn_resumed, crit, is_graph_model=True, lr=1e-3, checkpoint_dir=tmpdir, run_name="smoke_rgcn_12h", device="cpu"
            )
            tr_res.resume_from_checkpoint(res_p1["latest_checkpoint"])
            self.assertEqual(tr_res.start_epoch, 3)
            res_p2 = tr_res.fit(l12_tr, l12_va, epochs=4)
            self.assertEqual(len(res_p2["history"]), 4)

            # Hybrid RGCN + XGBoost and RGCN + LightGBM
            emb_tr, y_tr = extract_rgcn_embeddings(tr_res.model, tr.graphs, device="cpu", batch_size=64)
            emb_va, y_va = extract_rgcn_embeddings(tr_res.model, va.graphs, device="cpu", batch_size=64)
            self.assertEqual(emb_tr.shape[1], 128)
            self.assertEqual(tr.clinical_9d.shape[1], 9)

            for gbdt_kind in ("xgboost", "lightgbm"):
                hyb = HybridRGCNGBDT(gbdt_type=gbdt_kind, random_state=42, gbdt_params={"n_estimators": 20, "max_depth": 3, "early_stopping_rounds": 5})
                hyb.fit(emb_tr, tr.clinical_9d, y_tr, emb_val=emb_va, clin_val=va.clinical_9d, y_val=y_va, clin_feature_names=tr.clinical_9d_names)
                hp = hyb.predict_proba(emb_va, va.clinical_9d)
                self.assertEqual(hp.shape, y_va.shape)
                self.assertEqual(len(hyb.feature_names), 137)  # 128 emb + 9 leak-free clinical features

        # Reproducibility check under identical seed
        set_reproducible_seed(99)
        m_a = JournalXVitalRGCN(in_channels=11, hidden_dim=16)
        p_a = PyTorchTrainer(m_a, crit, is_graph_model=True, device="cpu").predict_inputs(va.graphs[:10])
        set_reproducible_seed(99)
        m_b = JournalXVitalRGCN(in_channels=11, hidden_dim=16)
        p_b = PyTorchTrainer(m_b, crit, is_graph_model=True, device="cpu").predict_inputs(va.graphs[:10])
        np.testing.assert_allclose(p_a, p_b, rtol=1e-6, atol=1e-6)

        # Validation-only HP selection helper
        best_cfg, best_s, _ = select_best_by_val_auprc([{"lr": 1e-2}, {"lr": 1e-3}], lambda c: (0.42 if c["lr"] == 1e-3 else 0.31, c))
        self.assertEqual(best_cfg["lr"], 1e-3)
        self.assertEqual(best_s, 0.42)

    def test_evaluation_calibration_bootstrap_and_physionet_utility(self) -> None:
        va = self.bundle_12h.val
        rng = np.random.default_rng(7)
        probs = np.clip(va.labels * 0.65 + rng.uniform(0.05, 0.45, size=len(va.labels)), 0.01, 0.99)

        t_opt = select_optimal_threshold_on_val(va.labels, probs, metric="f1")
        cls_m = compute_classification_metrics(va.labels, probs, threshold=t_opt, regime="risk_set_matched")
        for key in ("auroc", "auprc", "accuracy", "balanced_accuracy", "precision", "sensitivity", "specificity", "f1_score", "brier_score", "ece"):
            self.assertIn(key, cls_m)
        self.assertTrue(cls_m["calibration_interpretation_warning"])

        roll_cal = compute_calibration_metrics(va.labels, probs, regime="causal_rolling")
        self.assertFalse(roll_cal["calibration_interpretation_warning"])

        # Oracle predictions at exact first_pos_idx yield higher utility than all-zero baseline (> 0)
        oracle_probs = va.labels.astype(float)
        u_oracle = compute_physionet_utility_score(
            va.patient_ids, va.pred_indices, oracle_probs, self.bundle_12h.first_pos_idx_by_patient, threshold=0.5
        )
        self.assertEqual(u_oracle, 1.0)

        ops = compute_patient_level_operational_metrics(
            va.patient_ids, va.pred_indices, va.labels, probs, self.bundle_12h.first_pos_idx_by_patient, threshold=t_opt, regime="risk_set_matched"
        )
        self.assertIsNotNone(ops["patient_level_sensitivity"])
        self.assertIsNotNone(ops["physionet_normalized_utility"])

        boot = patient_bootstrap_ci(va.patient_ids, va.labels, probs, threshold=t_opt, n_boot=40, seed=42)
        for m in ("auroc", "auprc", "f1_score", "accuracy", "brier_score"):
            self.assertLessEqual(boot[m]["ci_low"], boot[m]["ci_high"])


if __name__ == "__main__":
    unittest.main()
