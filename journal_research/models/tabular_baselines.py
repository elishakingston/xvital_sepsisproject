"""Tabular ML baseline wrappers: Logistic Regression, Random Forest, XGBoost, LightGBM."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import joblib
import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class _BaseTabularBaseline:
    model_name: str = "base_tabular"

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.feature_names: list[str] = []
        self.estimator: Any = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        feature_names: Optional[Sequence[str]] = None,
    ) -> "_BaseTabularBaseline":
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError(f"{self.model_name} has not been fitted")
        probs = self.estimator.predict_proba(X)
        return np.asarray(probs[:, 1], dtype=np.float64)

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, p)
        return p

    @classmethod
    def load(cls, path: Path | str) -> "_BaseTabularBaseline":
        return joblib.load(path)


class LogisticRegressionBaseline(_BaseTabularBaseline):
    model_name = "logistic_regression"

    def __init__(self, C: float = 1.0, max_iter: int = 1000, class_weight: str | None = "balanced", random_state: int = 42):
        super().__init__(random_state=random_state)
        self.C = C
        self.max_iter = max_iter
        self.class_weight = class_weight

    def fit(self, X_train, y_train, X_val=None, y_val=None, feature_names=None):
        self.feature_names = list(feature_names) if feature_names else [f"f_{i}" for i in range(X_train.shape[1])]
        self.estimator = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=self.C, max_iter=self.max_iter, class_weight=self.class_weight, random_state=self.random_state)),
        ])
        self.estimator.fit(X_train, y_train)
        return self


class RandomForestBaseline(_BaseTabularBaseline):
    model_name = "random_forest"

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: Optional[int] = 12,
        min_samples_leaf: int = 5,
        class_weight: str | None = "balanced_subsample",
        random_state: int = 42,
    ):
        super().__init__(random_state=random_state)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.class_weight = class_weight

    def fit(self, X_train, y_train, X_val=None, y_val=None, feature_names=None):
        self.feature_names = list(feature_names) if feature_names else [f"f_{i}" for i in range(X_train.shape[1])]
        self.estimator = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            class_weight=self.class_weight,
            random_state=self.random_state,
            n_jobs=1,
        )
        self.estimator.fit(X_train, y_train)
        return self


class StandaloneXGBoostBaseline(_BaseTabularBaseline):
    model_name = "xgboost"

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        reg_lambda: float = 1.0,
        early_stopping_rounds: int = 30,
        random_state: int = 42,
    ):
        super().__init__(random_state=random_state)
        self.params: Dict[str, Any] = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "reg_lambda": reg_lambda,
            "early_stopping_rounds": early_stopping_rounds,
        }

    def fit(self, X_train, y_train, X_val=None, y_val=None, feature_names=None):
        self.feature_names = list(feature_names) if feature_names else [f"f_{i}" for i in range(X_train.shape[1])]
        n_pos = int((y_train == 1).sum())
        n_neg = int((y_train == 0).sum())
        spw = float(n_neg / max(1, n_pos))

        use_val = X_val is not None and y_val is not None and len(np.unique(y_val)) == 2
        kwargs = {
            "n_estimators": self.params["n_estimators"],
            "max_depth": self.params["max_depth"],
            "learning_rate": self.params["learning_rate"],
            "subsample": self.params["subsample"],
            "colsample_bytree": self.params["colsample_bytree"],
            "reg_lambda": self.params["reg_lambda"],
            "scale_pos_weight": spw,
            "eval_metric": "aucpr",
            "random_state": self.random_state,
            "n_jobs": 1,
        }
        if use_val:
            kwargs["early_stopping_rounds"] = self.params["early_stopping_rounds"]
        self.estimator = xgb.XGBClassifier(**kwargs)
        if use_val:
            self.estimator.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        else:
            self.estimator.fit(X_train, y_train, verbose=False)
        return self


class StandaloneLightGBMBaseline(_BaseTabularBaseline):
    model_name = "lightgbm"

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 5,
        num_leaves: int = 31,
        learning_rate: float = 0.05,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        reg_lambda: float = 1.0,
        early_stopping_rounds: int = 30,
        random_state: int = 42,
    ):
        super().__init__(random_state=random_state)
        self.params: Dict[str, Any] = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "num_leaves": num_leaves,
            "learning_rate": learning_rate,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "reg_lambda": reg_lambda,
            "early_stopping_rounds": early_stopping_rounds,
        }

    def fit(self, X_train, y_train, X_val=None, y_val=None, feature_names=None):
        self.feature_names = list(feature_names) if feature_names else [f"f_{i}" for i in range(X_train.shape[1])]
        n_pos = int((y_train == 1).sum())
        n_neg = int((y_train == 0).sum())
        spw = float(n_neg / max(1, n_pos))

        self.estimator = lgb.LGBMClassifier(
            n_estimators=self.params["n_estimators"],
            max_depth=self.params["max_depth"],
            num_leaves=self.params["num_leaves"],
            learning_rate=self.params["learning_rate"],
            subsample=self.params["subsample"],
            colsample_bytree=self.params["colsample_bytree"],
            reg_lambda=self.params["reg_lambda"],
            scale_pos_weight=spw,
            random_state=self.random_state,
            n_jobs=1,
            verbose=-1,
        )
        use_val = X_val is not None and y_val is not None and len(np.unique(y_val)) == 2
        if use_val:
            self.estimator.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                eval_metric="average_precision",
                callbacks=[lgb.early_stopping(self.params["early_stopping_rounds"], verbose=False)],
            )
        else:
            self.estimator.fit(X_train, y_train)
        return self
