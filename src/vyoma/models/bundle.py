"""Deployable model bundle: estimator + preprocessing contract + uncertainty + OOD + metadata.

Loading goes through ``vyoma.registry.store`` which verifies SHA-256 and an HMAC-signed manifest first.
Never ``joblib.load`` a file that did not come from a verified registry entry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from vyoma.core.errors import VyomaError


@dataclass
class ModelBundle:
    task_id: str
    capability: str
    kind: str  # regression | classification | anomaly
    features: list[str]
    estimator: Any
    model_name: str
    is_baseline: bool = False
    base_col: str | None = None  # ratio-target models: prediction = estimator(X) * X[base_col]
    non_negative: bool = True
    lo_model: Any = None
    hi_model: Any = None
    cqr: Any = None
    nominal_coverage: float = 0.9
    calibrator: Any = None
    risk_bands: tuple[float, float] | None = None
    ood: Any = None
    medians: dict[str, float] = field(default_factory=dict)
    unit: str = ""
    limitations: list[str] = field(default_factory=list)
    data_origin: str = "UNKNOWN"
    empirical_coverage: float | None = None  # measured on the held-out test partition

    def _frame(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.features if c not in X.columns]
        if missing:
            raise VyomaError("INVALID_SCHEMA", "feature schema mismatch", {"missing_features": missing})
        return X[self.features]

    def _scale(self, X: pd.DataFrame, raw: np.ndarray) -> np.ndarray:
        out = raw * X[self.base_col].to_numpy(float) if self.base_col else raw
        return np.maximum(out, 0.0) if self.non_negative else out

    def predict(self, X: pd.DataFrame) -> dict[str, Any]:
        F = self._frame(X)
        if F.isna().any().any():
            raise VyomaError("INVALID_INPUT", "missing feature values; refusing to guess", {"columns": [c for c in F.columns if F[c].isna().any()]})
        ood = self.ood.check(F) if self.ood is not None else [{"ood": False, "reasons": []}] * len(F)
        if self.kind == "regression":
            pred = self._scale(X, np.asarray(self.estimator.predict(F), float))
            out: dict[str, Any] = {"prediction": pred, "ood": ood, "fallback_used": self.is_baseline}
            if self.cqr is not None and self.lo_model is not None:
                lo = self._scale(X, np.asarray(self.lo_model.predict(F), float))
                hi = self._scale(X, np.asarray(self.hi_model.predict(F), float))
                lo, hi = self.cqr.interval(np.minimum(lo, hi), np.maximum(lo, hi))
                if self.non_negative:
                    lo = np.maximum(lo, 0.0)
                out.update(lower=lo, upper=np.maximum(hi, pred), nominal_coverage=self.nominal_coverage)
            return out
        if self.kind == "classification":
            raw = np.asarray(self.estimator.predict_proba(F)[:, 1] if hasattr(self.estimator, "predict_proba") else self.estimator.predict(F), float)
            p = self.calibrator.transform(raw) if self.calibrator is not None else raw
            band = ["UNKNOWN"] * len(p)
            if self.risk_bands:
                lo_t, hi_t = self.risk_bands
                band = ["LOW" if v < lo_t else "HIGH" if v >= hi_t else "MEDIUM" for v in p]
            band = ["INSUFFICIENT_EVIDENCE" if o["ood"] else b for b, o in zip(band, ood)]
            return {"prediction": p, "risk_band": band, "ood": ood, "fallback_used": self.is_baseline}
        raise VyomaError("INTERNAL_ERROR", "unsupported bundle kind for predict()")

    def predict_fn(self):
        return lambda X: self.predict(X)["prediction"]
