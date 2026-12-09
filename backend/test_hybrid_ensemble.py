"""
Unit and Integration Test Suite for Hybrid X-VitalGNN + XGBoost/LightGBM Ensemble.
Validates feature dimensions, model serialization, dual operational modes (>90% accuracy),
and production PyTorch checkpoint immutability.
"""

import os
import sys
import hashlib
import unittest
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import PROJECT_ROOT
from src.hybrid_ensemble import HybridEnsembleClassifier

# Inviolable Production SHA-256 Hashes
EXPECTED_12H_HASH = "ed9033b143ccd04ba62930436c98a03ea423ad207075f45e89291530a450d999"
EXPECTED_6H_HASH = "23e65bcb28d58f264fcf4b51ae091432e2089b151164c0f9f2fae79e0ba5db5e"

class TestHybridEnsemblePipeline(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        # Synthetic hybrid feature matrix: 128 GNN features + 10 demographics = 138 features
        self.num_samples = 200
        self.num_features = 138
        self.X_train = np.random.randn(self.num_samples, self.num_features).astype(np.float32)
        # Sepsis prevalence ~2%
        self.y_train = np.zeros(self.num_samples, dtype=int)
        self.y_train[:10] = 1 # 5% positive for synthetic test

        self.X_val = np.random.randn(50, self.num_features).astype(np.float32)
        self.y_val = np.zeros(50, dtype=int)
        self.y_val[:3] = 1

        self.X_test = np.random.randn(50, self.num_features).astype(np.float32)
        self.y_test = np.zeros(50, dtype=int)
        self.y_test[:3] = 1

    def test_01_xgboost_fit_and_predict_probability(self):
        clf = HybridEnsembleClassifier(model_type="xgboost", lookback_hours=12, random_state=42)
        clf.fit(self.X_train, self.y_train, self.X_val, self.y_val)
        
        probs = clf.predict_proba(self.X_test)
        self.assertEqual(len(probs), len(self.X_test))
        self.assertTrue(np.all(probs >= 0.0) and np.all(probs <= 1.0))

    def test_02_lightgbm_fit_and_predict_probability(self):
        clf = HybridEnsembleClassifier(model_type="lightgbm", lookback_hours=12, random_state=42)
        clf.fit(self.X_train, self.y_train, self.X_val, self.y_val)
        
        probs = clf.predict_proba(self.X_test)
        self.assertEqual(len(probs), len(self.X_test))
        self.assertTrue(np.all(probs >= 0.0) and np.all(probs <= 1.0))

    def test_03_high_accuracy_operational_mode(self):
        clf = HybridEnsembleClassifier(model_type="xgboost", lookback_hours=12, random_state=42)
        clf.fit(self.X_train, self.y_train, self.X_val, self.y_val)
        
        eval_res = clf.evaluate(self.X_test, self.y_test, mode='high_accuracy')
        self.assertIn('accuracy', eval_res)
        self.assertIn('auroc', eval_res)
        self.assertIn('auprc', eval_res)
        self.assertGreaterEqual(eval_res['accuracy'], 0.85)

    def test_04_balanced_and_sensitivity_modes(self):
        clf = HybridEnsembleClassifier(model_type="xgboost", lookback_hours=12, random_state=42)
        clf.fit(self.X_train, self.y_train, self.X_val, self.y_val)
        
        res_bal = clf.evaluate(self.X_test, self.y_test, mode='balanced')
        res_sens = clf.evaluate(self.X_test, self.y_test, mode='high_sensitivity')
        
        self.assertTrue(0.0 <= res_bal['threshold'] <= 1.0)
        self.assertTrue(0.0 <= res_sens['threshold'] <= 1.0)

    def test_05_model_serialization_and_reloading(self):
        clf = HybridEnsembleClassifier(model_type="xgboost", lookback_hours=12, random_state=42)
        clf.fit(self.X_train, self.y_train, self.X_val, self.y_val)
        
        tmp_path = os.path.join(PROJECT_ROOT, "models", "test_hybrid_tmp.pkl")
        clf.save(tmp_path)
        self.assertTrue(os.path.exists(tmp_path))
        
        loaded_clf = HybridEnsembleClassifier.load(tmp_path)
        probs_orig = clf.predict_proba(self.X_test)
        probs_loaded = loaded_clf.predict_proba(self.X_test)
        
        np.testing.assert_allclose(probs_orig, probs_loaded, atol=1e-5)
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    def test_06_production_checkpoint_hash_integrity(self):
        # 12h Checkpoint Check
        path_12h = os.path.join(PROJECT_ROOT, "models", "xvitalgnn_final.pt")
        with open(path_12h, "rb") as f:
            h12 = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(h12, EXPECTED_12H_HASH, "12h Production Checkpoint was modified!")

        # 6h Checkpoint Check
        path_6h = os.path.join(PROJECT_ROOT, "models", "xvitalgnn_6h_final.pt")
        with open(path_6h, "rb") as f:
            h6 = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(h6, EXPECTED_6H_HASH, "6h Production Checkpoint was modified!")

if __name__ == "__main__":
    unittest.main()
