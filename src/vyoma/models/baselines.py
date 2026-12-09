"""Picklable baseline predictors (naive, statistical, rule). Each has fit(X, y) and predict(X)."""
from __future__ import annotations

import numpy as np


class Constant:
    """Median (regression) or prevalence (classification) of the training target."""
    def __init__(self, stat: str = "median") -> None: self.stat, self.v = stat, 0.0
    def fit(self, X, y): self.v = float(np.median(y) if self.stat == "median" else np.mean(y)); return self
    def predict(self, X): return np.full(len(X), self.v)


class NaiveColumn:
    """Predict an existing column (seasonal naive lag, moving average, routing baseline minutes)."""
    def __init__(self, col: str) -> None: self.col = col
    def fit(self, X, y): return self
    def predict(self, X): return X[self.col].to_numpy(float)


class ScaledColumn:
    """col x median(y / col) fitted on train: a domain 'routing minutes x typical congestion' baseline."""
    def __init__(self, col: str) -> None: self.col, self.k = col, 1.0
    def fit(self, X, y): self.k = float(np.median(np.asarray(y) / np.maximum(X[self.col].to_numpy(float), 1e-9))); return self
    def predict(self, X): return X[self.col].to_numpy(float) * self.k


class GroupMean:
    """Mean target per group of columns (e.g. zone x weekday profile); unseen groups fall back to the global mean."""
    def __init__(self, cols: list[str], clip: int | None = None) -> None: self.cols, self.clip, self.m, self.g = cols, clip, {}, 0.0
    def _key(self, X):
        k = X[self.cols].copy()
        if self.clip is not None:
            k = k.clip(upper=self.clip)
        return list(map(tuple, k.to_numpy()))
    def fit(self, X, y):
        sums: dict = {}
        for k, v in zip(self._key(X), np.asarray(y, float)):
            a = sums.setdefault(k, [0.0, 0])
            a[0] += v; a[1] += 1
        self.m, self.g = {k: a[0] / a[1] for k, a in sums.items()}, float(np.mean(y))
        return self
    def predict(self, X): return np.array([self.m.get(k, self.g) for k in self._key(X)])


class RuleLinear:
    """Hand-written domain rule: a + b * col (e.g. service minutes = 5 + 1.0 * units, the legacy SIE assumption)."""
    def __init__(self, col: str, a: float, b: float) -> None: self.col, self.a, self.b = col, a, b
    def fit(self, X, y): return self
    def predict(self, X): return self.a + self.b * X[self.col].to_numpy(float)


class RuleScore:
    """Transparent additive risk score squashed to (0,1). Used as a ranking baseline (not calibrated)."""
    def __init__(self, weights: dict[str, float], bias: float = -2.5) -> None: self.w, self.b = weights, bias
    def fit(self, X, y): return self
    def predict(self, X):
        z = self.b + sum(w * X[c].to_numpy(float) for c, w in self.w.items())
        return 1 / (1 + np.exp(-z))
