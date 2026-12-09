"""
X-VitalGNN Probability Calibration Layer (Phase O)
Modular, deterministic probability calibration using validation-fitted Platt scaling.
"""

import os
import pickle
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALIBRATOR_12H_PATH = os.path.join(PROJECT_ROOT, "models", "xvitalgnn_12h_calibrator.pkl")
CALIBRATOR_6H_PATH = os.path.join(PROJECT_ROOT, "models", "xvitalgnn_6h_calibrator.pkl")

class XVitalGNNCalibrator:
    """
    Production probability calibration layer for X-VitalGNN models.
    Maps raw uncalibrated network probabilities/logits to empirically calibrated probabilities.
    """
    def __init__(self, mode="12h", calibrator_path=None):
        self.mode = mode.lower()
        if calibrator_path is None:
            self.calibrator_path = CALIBRATOR_12H_PATH if self.mode == "12h" else CALIBRATOR_6H_PATH
        else:
            self.calibrator_path = calibrator_path

        self.calibrator_data = None
        self.calibrator = None
        self.calibrated_threshold = None
        self.raw_threshold = 0.36 if self.mode == "12h" else 0.30
        self.method_name = "Platt Scaling (Sigmoid)"
        
        self.load_calibrator()

    def load_calibrator(self):
        if not os.path.exists(self.calibrator_path):
            raise FileNotFoundError(f"Calibration artifact not found at '{self.calibrator_path}'.")
            
        with open(self.calibrator_path, "rb") as f:
            self.calibrator_data = pickle.load(f)
            
        self.calibrator = self.calibrator_data.get("calibrator")
        self.calibrated_threshold = float(self.calibrator_data.get("selected_calibrated_threshold", 0.02 if self.mode == "12h" else 0.01))
        self.method_name = self.calibrator_data.get("calibration_method", "Platt Scaling (Sigmoid)")

    def calibrate_probability(self, raw_prob, raw_logit=None):
        """
        Transforms a raw probability (or logit) into a calibrated posterior probability.
        """
        if self.calibrator is None:
            return float(raw_prob)

        # If calibrator is a LogisticRegression fitted on logit
        if raw_logit is not None and hasattr(self.calibrator, "predict_proba"):
            X = np.array([[float(raw_logit)]])
            cal_prob = float(self.calibrator.predict_proba(X)[0, 1])
        elif hasattr(self.calibrator, "predict_proba"):
            # Compute logit from raw_prob
            p = np.clip(float(raw_prob), 1e-7, 1.0 - 1e-7)
            logit = np.log(p / (1.0 - p))
            X = np.array([[logit]])
            cal_prob = float(self.calibrator.predict_proba(X)[0, 1])
        elif hasattr(self.calibrator, "predict"):
            # Isotonic regression
            X = np.array([float(raw_prob)])
            cal_prob = float(self.calibrator.predict(X)[0])
        else:
            cal_prob = float(raw_prob)

        # Ensure valid probability range [0, 1]
        return float(np.clip(cal_prob, 0.0, 1.0))

    def evaluate_risk(self, raw_prob, raw_logit=None):
        """
        Evaluates risk status and returns a comprehensive calibrated risk profile.
        """
        raw_p = float(raw_prob)
        cal_p = self.calibrate_probability(raw_p, raw_logit=raw_logit)
        
        is_high_risk = bool(cal_p >= self.calibrated_threshold)
        status = "HIGH RISK" if is_high_risk else "LOW RISK"
        category = "Early Sepsis Warning" if is_high_risk else "Physiologically Stable"
        
        return {
            "model_mode": self.mode,
            "raw_probability": raw_p,
            "raw_percentage": round(raw_p * 100.0, 2),
            "raw_threshold": self.raw_threshold,
            "calibrated_probability": cal_p,
            "calibrated_percentage": round(cal_p * 100.0, 2),
            "calibrated_threshold": self.calibrated_threshold,
            "status": status,
            "risk_category": category,
            "calibration_method": self.method_name,
            "brier_score_calibrated": self.calibrator_data.get("metrics", {}).get("calibrated_brier_score"),
            "ece_calibrated": self.calibrator_data.get("metrics", {}).get("calibrated_ece")
        }

    def get_metadata(self):
        return {
            "model_mode": self.mode,
            "calibrator_path": self.calibrator_path,
            "method": self.method_name,
            "calibrated_threshold": self.calibrated_threshold,
            "raw_threshold": self.raw_threshold,
            "metrics": self.calibrator_data.get("metrics", {}),
            "validation_cohort": self.calibrator_data.get("validation_cohort", {})
        }

_CALIBRATOR_12H_INSTANCE = None
_CALIBRATOR_6H_INSTANCE = None

def get_calibrator(mode="12h"):
    global _CALIBRATOR_12H_INSTANCE, _CALIBRATOR_6H_INSTANCE
    mode = mode.lower()
    if mode == "12h":
        if _CALIBRATOR_12H_INSTANCE is None:
            _CALIBRATOR_12H_INSTANCE = XVitalGNNCalibrator(mode="12h")
        return _CALIBRATOR_12H_INSTANCE
    else:
        if _CALIBRATOR_6H_INSTANCE is None:
            _CALIBRATOR_6H_INSTANCE = XVitalGNNCalibrator(mode="6h")
        return _CALIBRATOR_6H_INSTANCE
