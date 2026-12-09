"""VYOMA Unified Operational Risk Engine (Phase 2) + 7-Model Real-World Registry Loader."""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any

import sys, warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
try:
    import sklearn._loss._loss as _sk_loss
    sys.modules.setdefault("_loss", _sk_loss)
except Exception:
    pass
import joblib
import numpy as np

from vyoma.explainability.shap_explainer import VyomaShapExplainer, build_feature_frame

DEFAULT_MODEL_MAP: dict[str, str] = {
    "demand": "lade_demand_5cities/lade_demand_5cities/model.joblib",
    "service_time": "amazon_service_time_v2/amazon_service_time_v2/model.joblib",
    "travel_time": "lade_travel_time_v2_yantai/lade_travel_time_v2/model.joblib",
    "returns": "lade_returns_5cities/lade_returns_5cities/model.joblib",
    "sla_risk": "lade_sla_risk_yantai/lade_sla_risk_yantai/model.joblib",
    "delivery_failure": "amazon_delivery_failure/amazon_delivery_failure/model.joblib",
    "anomaly": "amazon_anomaly/amazon_anomaly_v3/bundle.joblib",
}

RISK_WEIGHTS: dict[str, float] = {
    "sla_risk": 0.28,
    "delivery_failure": 0.22,
    "anomaly": 0.18,
    "travel_time": 0.14,
    "load_pressure": 0.10,
    "service_time": 0.08,
}


def _apply_calibrator(calibrator: Any, raw_prob: float) -> float:
    if calibrator is None:
        return float(np.clip(raw_prob, 0.0, 1.0))
    arr = np.array([raw_prob], dtype=float)
    for meth in ("transform", "calibrate", "predict"):
        if hasattr(calibrator, meth):
            try:
                out = getattr(calibrator, meth)(arr)
                return float(np.clip(np.asarray(out).reshape(-1)[0], 0.0, 1.0))
            except Exception:
                pass
    if callable(calibrator):
        try:
            out = calibrator(arr)
            return float(np.clip(np.asarray(out).reshape(-1)[0], 0.0, 1.0))
        except Exception:
            pass
    return float(np.clip(raw_prob, 0.0, 1.0))


def _check_ood(bundle: Any, X: Any) -> bool:
    ood = getattr(bundle, "ood", None)
    if ood is None:
        return False
    if hasattr(ood, "check"):
        try:
            res = ood.check(X)
            if isinstance(res, list) and res and isinstance(res[0], dict):
                return bool(res[0].get("ood", False))
            if isinstance(res, dict):
                return bool(res.get("ood", False))
        except Exception:
            pass
    return False


def _percentile_score_0_100(raw_score: float, pcts: dict[str, float]) -> float:
    p50 = pcts.get("p50", 0.42)
    p75 = pcts.get("p75", 0.46)
    p90 = pcts.get("p90", 0.50)
    p95 = pcts.get("p95", 0.54)
    p99 = pcts.get("p99", 0.60)
    xs = [p50 - (p75 - p50), p50, p75, p90, p95, p99]
    ys = [5.0, 20.0, 45.0, 70.0, 85.0, 98.0]
    return float(np.clip(np.interp(raw_score, xs, ys), 0.0, 100.0))


class VyomaRiskEngine:
    """Combines all 7 real-world VYOMA champions into a 0-100 Operational Risk Score with SHAP explanations."""

    def __init__(self, jobs_root: str | pathlib.Path) -> None:
        self.jobs_root = pathlib.Path(jobs_root)
        self.bundles: dict[str, Any] = {}
        self.reports: dict[str, dict[str, Any]] = {}
        self.explainers: dict[str, VyomaShapExplainer] = {}
        self._load_all()

    def _load_all(self) -> None:
        for name, rel_path in DEFAULT_MODEL_MAP.items():
            bpath = self.jobs_root / rel_path
            if not bpath.exists():
                continue
            bundle = joblib.load(bpath)
            self.bundles[name] = bundle
            self.explainers[name] = VyomaShapExplainer(bundle)
            rpath = bpath.parent / "report.json"
            if rpath.exists():
                self.reports[name] = json.loads(rpath.read_text())

    def predict_model(self, model_name: str, features: dict[str, float], explain: bool = True, top_k: int = 3) -> dict[str, Any]:
        if model_name not in self.bundles:
            raise KeyError(f"Model {model_name!r} not loaded from {self.jobs_root}")
        bundle = self.bundles[model_name]
        X = build_feature_frame(bundle, features)
        kind = getattr(bundle, "kind", "regression")
        ood_flag = _check_ood(bundle, X)

        result: dict[str, Any] = {
            "model": model_name,
            "served_estimator": getattr(bundle, "model_name", type(bundle.estimator).__name__),
            "data_origin": getattr(bundle, "data_origin", "REAL"),
            "ood_flag": ood_flag,
        }

        if kind == "anomaly":
            raw = float(bundle.estimator.score(X)[0])
            pcts = self.reports.get(model_name, {}).get("score_percentiles", {})
            norm = _percentile_score_0_100(raw, pcts)
            result.update({
                "anomaly_score": round(raw, 4),
                "anomaly_percentile_risk": round(norm, 1),
                "is_anomalous_p95": raw >= pcts.get("p95", 0.5419),
            })
        elif kind == "classification":
            raw_p = float(bundle.estimator.predict_proba(X)[0, 1])
            cal_p = _apply_calibrator(getattr(bundle, "calibrator", None), raw_p)
            result.update({
                "probability": round(cal_p, 5),
                "raw_probability": round(raw_p, 5),
            })
        else:
            pred = float(bundle.estimator.predict(X)[0])
            if getattr(bundle, "non_negative", True):
                pred = max(0.0, pred)
            lo_val = hi_val = None
            lo_m = getattr(bundle, "lo_model", None)
            hi_m = getattr(bundle, "hi_model", None)
            cqr = getattr(bundle, "cqr", None)
            if lo_m is not None and hi_m is not None:
                lo_raw = float(lo_m.predict(X)[0])
                hi_raw = float(hi_m.predict(X)[0])
                q = float(getattr(cqr, "q", 0.0) or 0.0)
                lo_val = max(0.0, min(lo_raw, pred) - q)
                hi_val = max(hi_raw, pred) + q
            result.update({
                "prediction": round(pred, 3),
                "ci90_low": round(lo_val, 3) if lo_val is not None else None,
                "ci90_high": round(hi_val, 3) if hi_val is not None else None,
            })

        if explain:
            result["explanation"] = self.explainers[model_name].explain(features, top_k=top_k)
        return result

    def assess_operational_risk(
        self,
        order_features: dict[str, float] | None = None,
        stop_features: dict[str, float] | None = None,
        route_features: dict[str, float] | None = None,
        zone_demand_features: dict[str, float] | None = None,
        zone_returns_features: dict[str, float] | None = None,
        sla_budget_min: float = 240.0,
        available_slot_capacity: float = 120.0,
    ) -> dict[str, Any]:
        order_f = order_features or {}
        stop_f = stop_features or {}
        route_f = route_features or {}
        demand_f = zone_demand_features or {}
        returns_f = zone_returns_features or {}

        preds = {
            "travel_time": self.predict_model("travel_time", order_f, explain=True, top_k=3),
            "sla_risk": self.predict_model("sla_risk", order_f, explain=True, top_k=3),
            "service_time": self.predict_model("service_time", stop_f, explain=True, top_k=2),
            "delivery_failure": self.predict_model("delivery_failure", stop_f, explain=True, top_k=3),
            "anomaly": self.predict_model("anomaly", route_f, explain=True, top_k=3),
            "demand": self.predict_model("demand", demand_f, explain=True, top_k=2),
            "returns": self.predict_model("returns", returns_f, explain=True, top_k=2),
        }

        # Normalize each model output onto an interpretable 0-100 operational risk scale
        sla_sub = min(100.0, preds["sla_risk"]["probability"] * 100.0)

        # Delivery failure base rate on Amazon is 0.92%; exponential scaling maps 1%->22, 3%->53, 8%->86
        fail_p = preds["delivery_failure"]["probability"]
        fail_sub = 100.0 * (1.0 - math.exp(-fail_p / 0.04))

        anom_sub = float(preds["anomaly"]["anomaly_percentile_risk"])

        tt_min = preds["travel_time"]["prediction"]
        tt_hi = preds["travel_time"]["ci90_high"] or tt_min
        tt_sub = min(100.0, (tt_min / max(sla_budget_min, 30.0)) * 75.0 + max(0.0, (tt_hi - sla_budget_min) / max(sla_budget_min, 30.0)) * 35.0)

        svc_min = preds["service_time"]["prediction"]
        svc_sub = min(100.0, (svc_min / 6.0) * 100.0)

        total_load = preds["demand"]["prediction"] + preds["returns"]["prediction"]
        util_ratio = total_load / max(available_slot_capacity, 1.0)
        load_sub = min(100.0, max(0.0, (util_ratio - 0.35) / 0.85) * 100.0)

        component_scores = {
            "sla_risk": round(sla_sub, 1),
            "delivery_failure": round(fail_sub, 1),
            "anomaly": round(anom_sub, 1),
            "travel_time": round(tt_sub, 1),
            "load_pressure": round(load_sub, 1),
            "service_time": round(svc_sub, 1),
        }

        risk_score = sum(component_scores[k] * RISK_WEIGHTS[k] for k in RISK_WEIGHTS)
        risk_score = round(float(np.clip(risk_score, 0.0, 100.0)), 1)

        if risk_score >= 75.0:
            tier = "CRITICAL"
        elif risk_score >= 55.0:
            tier = "HIGH"
        elif risk_score >= 30.0:
            tier = "MEDIUM"
        else:
            tier = "LOW"

        # Aggregate top positive risk-increasing SHAP reasons across models
        top_drivers = []
        for mname in ("sla_risk", "delivery_failure", "anomaly", "travel_time", "demand", "returns"):
            for r in preds[mname]["explanation"]["top_reasons"]:
                if r["shap_value"] > 0:
                    top_drivers.append({
                        "model": mname,
                        "feature": r["feature"],
                        "reason": r["summary"],
                        "component_risk": component_scores.get(mname, component_scores["load_pressure"]),
                    })
        top_drivers.sort(key=lambda x: x["component_risk"], reverse=True)

        ood_warnings = [m for m, p in preds.items() if p.get("ood_flag")]

        actions = []
        if component_scores["sla_risk"] >= 50 or component_scores["travel_time"] >= 60:
            actions.append("Reassign order to an earlier dispatch wave or closer courier depot.")
        if component_scores["delivery_failure"] >= 45:
            actions.append("Trigger pre-delivery customer SMS/OTP confirmation for high-risk stop.")
        if component_scores["anomaly"] >= 70:
            actions.append("Re-optimize stop sequence to remove zone backtracking and long hops.")
        if component_scores["load_pressure"] >= 60:
            actions.append("Throttle new slot bookings or activate flex couriers for this zone-slot.")
        if ood_warnings:
            actions.append(f"OOD alert on {ood_warnings}: widen operational SLA buffers and review manually.")
        if not actions:
            actions.append("Normal operating regime: proceed with standard automated dispatch.")

        return {
            "risk_score": risk_score,
            "risk_tier": tier,
            "component_scores": component_scores,
            "weights": RISK_WEIGHTS,
            "top_reasons": [d["reason"] for d in top_drivers[:5]],
            "ood_warnings": ood_warnings,
            "recommended_actions": actions,
            "models": preds,
        }

