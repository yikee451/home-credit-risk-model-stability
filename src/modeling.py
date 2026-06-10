"""Model training utilities.

This file keeps the modeling layer separate from feature engineering so the
notebook reads like a project report instead of a long Kaggle scratchpad.
"""

from __future__ import annotations

import gc
from typing import Iterable

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


class VotingModel(BaseEstimator, ClassifierMixin):
    """Average predicted probabilities from a list of fitted estimators."""

    def __init__(self, estimators: list[BaseEstimator]):
        self.estimators = estimators

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        probabilities = [estimator.predict_proba(X) for estimator in self.estimators]
        return np.mean(probabilities, axis=0)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


def get_lgbm_params(device: str = "cpu", n_estimators: int = 2000) -> list[dict]:
    """Return two LightGBM parameter sets used for model diversity."""
    common = {
        "boosting_type": "gbdt",
        "colsample_bynode": 0.8,
        "colsample_bytree": 0.8,
        "device": device,
        "extra_trees": True,
        "l1_regularization": 0.1,
        "l2_regularization": 10,
        "metric": "auc",
        "n_estimators": n_estimators,
        "objective": "binary",
        "random_state": 42,
        "verbose": -1,
    }
    return [
        {**common, "learning_rate": 0.05, "max_depth": 20, "num_leaves": 64},
        {**common, "learning_rate": 0.03, "max_depth": 16, "num_leaves": 54},
    ]


def get_catboost_params(task_type: str = "CPU", iterations: int = 2000) -> dict:
    """Return CatBoost parameters for tabular binary classification."""
    return {
        "iterations": iterations,
        "learning_rate": 0.03,
        "depth": 8,
        "l2_leaf_reg": 10,
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "random_seed": 42,
        "task_type": task_type,
        "verbose": False,
        "allow_writing_files": False,
    }


def train_cv_ensemble(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    cat_cols: list[str],
    device: str = "cpu",
    n_splits: int = 5,
    dry_run: bool = False,
) -> tuple[VotingModel, pd.DataFrame]:
    """Train LightGBM and CatBoost models using StratifiedGroupKFold.

    Returns a VotingModel and a fold-level score table.
    """
    lgb_estimators = 600 if dry_run else 2000
    cat_iterations = 600 if dry_run else 2000
    lgb_params = get_lgbm_params(device=device, n_estimators=lgb_estimators)
    cat_params = get_catboost_params(task_type="GPU" if device == "gpu" else "CPU", iterations=cat_iterations)

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=False)
    fitted_models: list[BaseEstimator] = []
    rows = []

    for fold, (idx_train, idx_valid) in enumerate(cv.split(X, y, groups=groups), start=1):
        X_train, y_train = X.iloc[idx_train], y.iloc[idx_train]
        X_valid, y_valid = X.iloc[idx_valid], y.iloc[idx_valid]

        for i, params in enumerate(lgb_params, start=1):
            model = lgb.LGBMClassifier(**params)
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_valid, y_valid)],
                callbacks=[lgb.log_evaluation(200), lgb.early_stopping(100)],
            )
            pred = model.predict_proba(X_valid)[:, 1]
            rows.append({"fold": fold, "model": f"LightGBM_{i}", "auc": roc_auc_score(y_valid, pred)})
            fitted_models.append(model)

        train_pool = Pool(X_train, y_train, cat_features=cat_cols)
        valid_pool = Pool(X_valid, y_valid, cat_features=cat_cols)
        cat_model = CatBoostClassifier(**cat_params)
        cat_model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
        pred = cat_model.predict_proba(X_valid)[:, 1]
        rows.append({"fold": fold, "model": "CatBoost", "auc": roc_auc_score(y_valid, pred)})
        fitted_models.append(cat_model)

        del X_train, y_train, X_valid, y_valid
        gc.collect()

    return VotingModel(fitted_models), pd.DataFrame(rows)
