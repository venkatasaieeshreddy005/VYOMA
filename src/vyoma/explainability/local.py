"""Model-agnostic explanations grounded in the model's own input features.

* ``permutation_importance``: increase in loss when a feature is shuffled (global; on held-out data).
* ``occlusion_explain``: change in prediction when one feature is replaced by its training median (local).
These explain MODEL BEHAVIOUR, not causation (spec 7.2). SHAP can be added when installed (see docs).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def permutation_importance(predict: Callable[[pd.DataFrame], np.ndarray], X: pd.DataFrame, y: np.ndarray, loss: Callable, repeats: int = 5, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    base = loss(y, predict(X))
    rows = []
    for c in X.columns:
        deltas = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[c] = rng.permutation(Xp[c].values)
            deltas.append(loss(y, predict(Xp)) - base)
        rows.append({"feature": c, "importance": float(np.mean(deltas)), "std": float(np.std(deltas))})
    return sorted(rows, key=lambda r: -r["importance"])


def occlusion_explain(predict: Callable[[pd.DataFrame], np.ndarray], row: pd.DataFrame, medians: dict[str, float], top: int = 5) -> list[dict]:
    base = float(predict(row)[0])
    out = []
    for c in row.columns:
        r2 = row.copy()
        r2[c] = medians[c]
        out.append({"feature": c, "value": float(row[c].iloc[0]), "reference_median": float(medians[c]), "effect": base - float(predict(r2)[0])})
    return sorted(out, key=lambda e: -abs(e["effect"]))[:top]
