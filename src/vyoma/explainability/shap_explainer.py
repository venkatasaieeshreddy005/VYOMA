"""SHAP local explainability across all VYOMA model families (Tree, Linear, Baseline, Anomaly)."""
from __future__ import annotations
import warnings
warnings.filterwarnings('ignore', message='LightGBM binary classifier')

from typing import Any
import numpy as np
import pandas as pd
import shap

FEATURE_LABELS: dict[str, str] = {
    "distance_km": "Delivery distance (km)",
    "bearing_deg": "Route compass bearing",
    "accept_min_of_day": "Dispatch time of day",
    "day_of_week": "Day of week",
    "is_weekend": "Weekend operation",
    "courier_wave_size": "Courier dispatch wave size",
    "courier_wave_aois": "Distinct areas in courier wave",
    "aoi_wave_density": "Zone dispatch congestion",
    "pkg_count": "Packages at stop",
    "total_volume_cm3": "Total parcel volume",
    "max_pkg_volume_cm3": "Largest parcel volume",
    "max_dim_cm": "Max parcel dimension",
    "avg_pkg_volume_cm3": "Average parcel volume",
    "has_time_window": "Strict delivery time window",
    "min_tw_hours": "Shortest time-window slack (hrs)",
    "dist_from_route_centroid_km": "Distance from route centroid",
    "grid_stops_in_route": "Stops in same micro-grid",
    "grid_pkgs_in_route": "Packages in same micro-grid",
    "route_stop_count": "Total stops on route",
    "route_pkg_count": "Total packages on route",
    "avg_pkgs_per_stop_route": "Route avg packages/stop",
    "hist_grid_svc_per_pkg": "Historical block dwell time/pkg",
    "hist_zone_svc_per_pkg": "Historical zone dwell time/pkg",
    "hist_grid_fail_rate": "Historical block failure rate",
    "hist_zone_fail_rate": "Historical zone failure rate",
    "lag_1d_orders": "Yesterday zone-slot orders",
    "lag_7d_orders": "Last-week zone-slot orders",
    "rolling_7d_mean": "7-day rolling volume mean",
    "ewm_7d_mean": "Exponentially weighted volume trend",
    "lag_1d_pickups": "Yesterday pickup/return volume",
    "lag_7d_pickups": "Last-week pickup/return volume",
    "zone_revisit_rate": "Zone backtracking rate",
    "zone_switch_per_stop": "Zone switches per stop",
    "detour_spread_ratio": "Path detour-to-spread ratio",
    "km_per_stop": "Kilometers per stop",
    "max_hop_km": "Longest single hop (km)",
    "hop_spike_ratio": "Abnormal hop spike ratio",
    "p95_hop_km": "95th-percentile hop distance",
    "svc_min_per_stop": "Service minutes per stop",
    "capacity_util": "Vehicle volume utilization",
    "tw_stop_ratio": "Fraction of time-window stops",
    "pkgs_per_stop": "Packages per stop",
}


def build_feature_frame(bundle: Any, inputs: dict[str, float]) -> pd.DataFrame:
    """Build a single-row DataFrame matching bundle.features with safe training-median defaults."""
    medians = getattr(bundle, "medians", None) or {}
    row = {}
    for col in bundle.features:
        val = inputs.get(col, medians.get(col, 0.0))
        row[col] = 0.0 if val is None or (isinstance(val, float) and np.isnan(val)) else float(val)
    return pd.DataFrame([row], columns=bundle.features)


class VyomaShapExplainer:
    """Computes local SHAP feature attributions for any trained VYOMA ModelBundle."""

    def __init__(self, bundle: Any) -> None:
        self.bundle = bundle
        self.features = list(bundle.features)
        self.estimator = bundle.estimator
        self.kind = getattr(bundle, "kind", "regression")
        self._tree_explainer: Any | None = None
        self._mode = self._detect_mode()

    def _detect_mode(self) -> str:
        cls_name = type(self.estimator).__name__
        if hasattr(self.estimator, "named_steps") and "ridge" in self.estimator.named_steps:
            return "linear_pipeline"
        if cls_name == "NaiveColumn":
            return "naive_baseline"
        if cls_name == "IForestScorer":
            return "anomaly_perturbation"
        if any(k in cls_name for k in ("LGBM", "XGB", "HistGradientBoosting", "RandomForest", "GradientBoosting")):
            try:
                self._tree_explainer = shap.TreeExplainer(self.estimator)
                return "tree_shap"
            except Exception:
                return "perturbation"
        return "perturbation"

    def _extract_1d_shap(self, vals: Any) -> np.ndarray:
        if isinstance(vals, list):
            arr = np.asarray(vals[-1], dtype=float)
        else:
            arr = np.asarray(vals, dtype=float)
        if arr.ndim == 3:
            return arr[0, :, -1]
        if arr.ndim == 2:
            return arr[0]
        return arr.reshape(-1)

    def _raw_score(self, X: pd.DataFrame) -> float:
        if self.kind == "anomaly" and hasattr(self.estimator, "score"):
            return float(self.estimator.score(X)[0])
        if self.kind == "classification" and hasattr(self.estimator, "predict_proba"):
            return float(self.estimator.predict_proba(X)[0, 1])
        return float(self.estimator.predict(X)[0])

    def explain(self, inputs: dict[str, float], top_k: int = 4) -> dict[str, Any]:
        X = build_feature_frame(self.bundle, inputs)
        medians = getattr(self.bundle, "medians", None) or {}
        base_value = 0.0

        if self._mode == "tree_shap" and self._tree_explainer is not None:
            raw_vals = self._tree_explainer.shap_values(X)
            phi = self._extract_1d_shap(raw_vals)
            ev = self._tree_explainer.expected_value
            if isinstance(ev, (list, np.ndarray)):
                base_value = float(np.asarray(ev).reshape(-1)[-1])
            else:
                base_value = float(ev)
            method = "shap.TreeExplainer"

        elif self._mode == "linear_pipeline":
            scaler = self.estimator.named_steps["standardscaler"]
            ridge = self.estimator.named_steps["ridge"]
            z = scaler.transform(X)[0]
            phi = ridge.coef_.reshape(-1) * z
            base_value = float(ridge.intercept_)
            method = "exact_linear_shap"

        elif self._mode == "naive_baseline":
            pred = self._raw_score(X)
            ref_X = build_feature_frame(self.bundle, {})
            base_value = self._raw_score(ref_X)
            phi = np.zeros(len(self.features), dtype=float)
            naive_col = getattr(self.estimator, "col", None) or getattr(self.bundle, "base_col", None)
            if naive_col in self.features:
                phi[self.features.index(naive_col)] = pred - base_value
            else:
                # Identify active baseline feature by single-feature perturbation
                for i, col in enumerate(self.features):
                    Xp = X.copy()
                    Xp.loc[0, col] = float(medians.get(col, 0.0))
                    phi[i] = pred - self._raw_score(Xp)
            method = "baseline_exact_attribution"

        else:
            # Exact leave-one-out vs training median (fast for single-row anomaly/fallback models)
            pred = self._raw_score(X)
            ref_X = build_feature_frame(self.bundle, {})
            base_value = self._raw_score(ref_X)
            phi = np.zeros(len(self.features), dtype=float)
            for i, col in enumerate(self.features):
                Xp = X.copy()
                Xp.loc[0, col] = float(medians.get(col, 0.0))
                phi[i] = pred - self._raw_score(Xp)
            method = "median_baseline_shap_approx"

        order = np.argsort(-np.abs(phi))[:top_k]
        reasons = []
        for idx in order:
            feat = self.features[int(idx)]
            impact = float(phi[int(idx)])
            val = float(X.iloc[0, int(idx)])
            label = FEATURE_LABELS.get(feat, feat.replace("_", " ").title())
            direction = "increases" if impact >= 0 else "decreases"
            reasons.append({
                "feature": feat,
                "label": label,
                "value": round(val, 4),
                "shap_value": round(impact, 4),
                "direction": direction,
                "summary": f"{label} ({val:.2f}) {direction} score by {abs(impact):.3f}",
            })

        return {
            "method": method,
            "base_value": round(base_value, 4),
            "top_reasons": reasons,
        }

