"""Evaluation helpers for credit risk modeling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


@dataclass
class CVResult:
    """Cross-validation score summary."""

    model_name: str
    fold_scores: list[float]

    @property
    def mean_auc(self) -> float:
        return float(np.mean(self.fold_scores))

    @property
    def std_auc(self) -> float:
        return float(np.std(self.fold_scores))

    @property
    def gini(self) -> float:
        """Gini coefficient computed from AUC: Gini = 2 * AUC - 1."""
        return 2 * self.mean_auc - 1


def summarize_cv(results: Iterable[CVResult]) -> pd.DataFrame:
    """Return a tidy table with AUC, Gini, and fold stability."""
    rows = []
    for result in results:
        rows.append(
            {
                "model": result.model_name,
                "mean_auc": result.mean_auc,
                "std_auc": result.std_auc,
                "gini": result.gini,
                "fold_scores": result.fold_scores,
            }
        )
    return pd.DataFrame(rows).sort_values("mean_auc", ascending=False)


def auc_from_predictions(y_true, y_score) -> float:
    """Calculate AUC with a thin wrapper for consistent naming."""
    return float(roc_auc_score(y_true, y_score))
