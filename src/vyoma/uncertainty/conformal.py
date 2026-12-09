"""Split-conformal intervals (spec 7.1). Finite-sample corrected quantile; coverage is verified on untouched data."""
from __future__ import annotations

import math

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n < 20:
        raise ValueError("need at least 20 calibration points")
    k = min(n, math.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(scores)[k - 1])


class SplitConformal:
    """Absolute-residual split conformal around a point prediction."""

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha, self.q = alpha, None

    def fit(self, y_cal, pred_cal) -> "SplitConformal":
        self.q = conformal_quantile(np.abs(np.asarray(y_cal) - np.asarray(pred_cal)), self.alpha)
        return self

    def interval(self, pred) -> tuple[np.ndarray, np.ndarray]:
        pred = np.asarray(pred, float)
        return pred - self.q, pred + self.q


class CQR:
    """Conformalised quantile regression (Romano et al. 2019): adaptive width, finite-sample coverage."""

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha, self.q = alpha, None

    def fit(self, y_cal, lo_cal, hi_cal) -> "CQR":
        y, lo, hi = map(lambda a: np.asarray(a, float), (y_cal, lo_cal, hi_cal))
        self.q = conformal_quantile(np.maximum(lo - y, y - hi), self.alpha)
        return self

    def interval(self, lo, hi) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        lo2, hi2 = lo - self.q, hi + self.q
        return np.minimum(lo2, hi2), np.maximum(lo2, hi2)
