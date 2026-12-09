"""Out-of-distribution and abstention checks: per-feature range box + Mahalanobis distance fitted on training data."""
from __future__ import annotations

import numpy as np
import pandas as pd


class OODDetector:
    def __init__(self, margin: float = 0.10, quantile: float = 0.995) -> None:
        self.margin, self.quantile = margin, quantile
        self.cols: list[str] = []

    def fit(self, X: pd.DataFrame) -> "OODDetector":
        self.cols = list(X.columns)
        A = X.to_numpy(float)
        self.lo, self.hi = np.nanpercentile(A, 0.5, axis=0), np.nanpercentile(A, 99.5, axis=0)
        span = np.maximum(self.hi - self.lo, 1e-9)
        self.lo, self.hi = self.lo - self.margin * span, self.hi + self.margin * span
        self.mu = np.nanmean(A, axis=0)
        sd = np.nanstd(A, axis=0)
        self.sd = np.where(sd < 1e-9, 1.0, sd)
        Z = (A - self.mu) / self.sd
        cov = np.cov(Z, rowvar=False) if Z.shape[1] > 1 else np.array([[1.0]])
        self.prec = np.linalg.pinv(np.atleast_2d(cov))
        self.thr = float(np.quantile(self._md(Z), self.quantile)) * 1.25
        return self

    def _md(self, Z: np.ndarray) -> np.ndarray:
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", Z, self.prec, Z), 0))

    def check(self, X: pd.DataFrame) -> list[dict]:
        A = X[self.cols].to_numpy(float)
        Z = (A - self.mu) / self.sd
        md = self._md(np.nan_to_num(Z))
        out = []
        for r in range(len(A)):
            reasons = [f"{c} outside training range" for c, v, lo, hi in zip(self.cols, A[r], self.lo, self.hi) if not (lo <= v <= hi)]
            if np.isnan(A[r]).any():
                reasons.append("missing values")
            if md[r] > self.thr:
                reasons.append("multivariate distance above training threshold")
            out.append({"ood": bool(reasons), "reasons": reasons[:4], "distance": float(md[r])})
        return out
