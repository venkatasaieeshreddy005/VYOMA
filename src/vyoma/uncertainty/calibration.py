"""Probability calibration fitted on a held-out calibration split (never on training data)."""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from vyoma.models.metrics import brier


class ProbCalibrator:
    def __init__(self, method: str = "isotonic") -> None:
        if method not in ("isotonic", "platt", "none"):
            raise ValueError("method must be isotonic, platt or none")
        self.method, self._m = method, None

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, p_raw, y) -> "ProbCalibrator":
        y = np.asarray(y)
        if self.method == "isotonic":
            self._m = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(np.asarray(p_raw, float), y)
        elif self.method == "platt":
            self._m = LogisticRegression(C=1e6, max_iter=1000).fit(self._logit(p_raw), y)
        return self

    def transform(self, p_raw) -> np.ndarray:
        if self.method == "none" or self._m is None:
            return np.asarray(p_raw, float)
        if self.method == "isotonic":
            return np.asarray(self._m.predict(np.asarray(p_raw, float)))
        return self._m.predict_proba(self._logit(p_raw))[:, 1]


def choose_calibrator(p_raw_cal, y_cal, p_raw_val, y_val) -> ProbCalibrator:
    """Fit candidates on the calibration split and keep the one with the best validation Brier score."""
    best, best_b = ProbCalibrator("none"), brier(y_val, p_raw_val)
    for m in ("platt", "isotonic"):
        c = ProbCalibrator(m).fit(p_raw_cal, y_cal)
        b = brier(y_val, c.transform(p_raw_val))
        if b < best_b - 1e-6:
            best, best_b = c, b
    return best
