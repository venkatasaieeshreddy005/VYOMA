"""Leakage-safe training/evaluation pipeline (spec 6.2-6.6, 7.4).

Order of operations (each partition is used only for its stated purpose):
  chronological split -> train | valid (model selection) | calib (conformal / probability calibration) | test (reported once)
  1. evaluate naive / statistical / rule baselines
  2. fit candidates on train, select on valid by the task's primary metric
  3. performance gate: candidate must beat the best baseline by a predeclared margin, otherwise the BASELINE is served
  4. fit quantile models (train) + conformal (calib) or probability calibrator (calib)
  5. headline numbers on test only, paired bootstrap vs best baseline, subgroup slices, feature-group ablation
"""
from __future__ import annotations

import copy
import importlib
import platform
import time
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, PoissonRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vyoma.core.errors import VyomaError
from vyoma.data.splits import audit_split, chronological_split, split_manifest
from vyoma.explainability.local import permutation_importance
from vyoma.models import metrics as M
from vyoma.models.bundle import ModelBundle
from vyoma.models.tasks import TaskSpec
from vyoma.uncertainty.calibration import choose_calibrator
from vyoma.uncertainty.conformal import CQR
from vyoma.uncertainty.ood import OODDetector


def _importable(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except ImportError:
        return False


def _lightgbm_available() -> bool:
    return _importable("lightgbm")


def optional_boosters() -> dict[str, bool]:
    """Which optional GBDT libraries were found (they are auto-added as extra candidates; NOT executed in the build sandbox)."""
    return {"lightgbm": _importable("lightgbm"), "xgboost": _importable("xgboost"), "catboost": _importable("catboost")}


def reg_candidates(spec: TaskSpec, seed: int) -> dict[str, Any]:
    c: dict[str, Any] = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "hgb": HistGradientBoostingRegressor(max_iter=250, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0, early_stopping=False, random_state=seed),
    }
    if spec.count_target:
        c["poisson_glm"] = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-3, max_iter=500))
        c["hgb_poisson"] = HistGradientBoostingRegressor(loss="poisson", max_iter=250, learning_rate=0.06, max_leaf_nodes=15, early_stopping=False, random_state=seed)
    if _lightgbm_available():
        from lightgbm import LGBMRegressor
        c["lightgbm"] = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, random_state=seed, verbose=-1, n_jobs=1)
    if _importable("xgboost"):
        from xgboost import XGBRegressor
        c["xgboost"] = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=seed, n_jobs=1, tree_method="hist",
                                    objective="count:poisson" if spec.count_target else "reg:squarederror")
    if _importable("catboost"):
        from catboost import CatBoostRegressor
        c["catboost"] = CatBoostRegressor(iterations=300, depth=6, learning_rate=0.05, random_seed=seed, verbose=0, thread_count=1, allow_writing_files=False,
                                          loss_function="Poisson" if spec.count_target else "RMSE")
    return c


def clf_candidates(seed: int) -> dict[str, Any]:
    c: dict[str, Any] = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "hgb": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=8, l2_regularization=1.0, early_stopping=False, random_state=seed),
    }
    if _lightgbm_available():
        from lightgbm import LGBMClassifier
        c["lightgbm"] = LGBMClassifier(n_estimators=250, learning_rate=0.04, num_leaves=8, subsample=0.8, subsample_freq=1, random_state=seed, verbose=-1, n_jobs=1)
    if _importable("xgboost"):
        from xgboost import XGBClassifier
        c["xgboost"] = XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed, n_jobs=1, tree_method="hist", eval_metric="logloss")
    if _importable("catboost"):
        from catboost import CatBoostClassifier
        c["catboost"] = CatBoostClassifier(iterations=250, depth=5, learning_rate=0.05, random_seed=seed, verbose=0, thread_count=1, allow_writing_files=False)
    return c


def _fit(est, X, y):
    e = clone(est) if hasattr(est, "get_params") else copy.deepcopy(est)
    e.fit(X, y)
    return e


def _metric(spec: TaskSpec, y, p) -> float:
    return {"mae": M.mae, "wape": M.wape, "pr_auc": M.pr_auc}[spec.primary](y, p)


def _lower_better(spec: TaskSpec) -> bool:
    return spec.primary != "pr_auc"


def _precheck(spec: TaskSpec, df: pd.DataFrame) -> None:
    """Data gate (spec 6.6): schema present, no all-null feature, enough rows, a learnable target."""
    need = spec.features + [spec.target, spec.time_col, spec.id_col]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise VyomaError("INVALID_SCHEMA", "dataset is missing required columns", {"missing": missing})
    allnull = [c for c in spec.features if df[c].isna().all()]
    if allnull:
        raise VyomaError("INVALID_SCHEMA", "feature column is entirely null", {"features": allnull})
    if len(df) < 200:
        raise VyomaError("INVALID_INPUT", f"at least 200 usable rows are required to train (have {len(df)})")
    if df[spec.target].isna().any():
        raise VyomaError("INVALID_INPUT", "target contains null labels; remove or label them first")
    if spec.kind == "classification":
        pos = int(df[spec.target].sum())
        if df[spec.target].nunique() < 2 or pos < 20 or len(df) - pos < 20:
            raise VyomaError("INVALID_INPUT", "target needs at least 20 examples of each class (one-class or extremely imbalanced data)")
    elif df[spec.target].nunique() < 2:
        raise VyomaError("INVALID_INPUT", "target is constant")


def _split(spec: TaskSpec, raw: pd.DataFrame, seed: int):
    df = spec.prepare(raw)
    _precheck(spec, df)
    parts = chronological_split(df, spec.time_col)
    audit = audit_split(parts, time_col=spec.time_col, order=("train", "valid", "calib", "test"))
    parts = {k: v.reset_index(drop=True) for k, v in parts.items()}
    return df, parts, audit, split_manifest(parts, spec.id_col, seed, "chronological(by whole days)")


def _target(spec: TaskSpec, d: pd.DataFrame) -> np.ndarray:
    y = d[spec.target].to_numpy(float)
    return y / np.maximum(d[spec.base_col].to_numpy(float), 1e-9) if spec.base_col else y


def _times(fn, X, reps: int = 3) -> float:
    t0 = time.perf_counter()
    for _ in range(reps):
        fn(X)
    return (time.perf_counter() - t0) / reps


def train_task(spec: TaskSpec, raw: pd.DataFrame, seed: int = 2026, alpha: float = 0.10, candidate_names: list[str] | None = None) -> tuple[ModelBundle, dict[str, Any]]:
    if spec.kind == "regression":
        return _train_regression(spec, raw, seed, alpha, candidate_names)
    return _train_classification(spec, raw, seed, candidate_names)


def _common_report(spec, raw, df, parts, audit, manifest, seed) -> dict[str, Any]:
    t = pd.to_datetime(df[spec.time_col])
    return {"task": spec.task_id, "capability": spec.capability, "primary_metric": spec.primary,
            "dataset": {"rows_raw": int(len(raw)), "rows_used": int(len(df)), "origin": str(raw["data_origin"].iloc[0]) if "data_origin" in raw else "UNKNOWN",
                        "time_range": [str(t.min().date()), str(t.max().date())]},
            "split": {"strategy": "chronological, whole days, train<valid<calib<test", "sizes": audit["sizes"], "leakage_audit": audit, "manifest": manifest},
            "seed": seed, "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "optional_boosters": optional_boosters()},
            "evidence_class": "SYNTHETIC_CONTROLLED_EXPERIMENT" if "data_origin" in raw and raw["data_origin"].iloc[0] == "SYNTHETIC" else "REAL_OR_PROXY_DATA",
            "limitations": list(spec.limitations)}


def _train_regression(spec: TaskSpec, raw: pd.DataFrame, seed: int, alpha: float, names: list[str] | None):
    df, parts, audit, manifest = _split(spec, raw, seed)
    tr, va, ca, te = (parts[k] for k in ("train", "valid", "calib", "test"))
    F = spec.features
    ytr, yva = _target(spec, tr), _target(spec, va)
    report = _common_report(spec, raw, df, parts, audit, manifest, seed)

    def to_minutes(d, p):  # model output (maybe a ratio to base_col) -> original units
        out = p * d[spec.base_col].to_numpy(float) if spec.base_col else p
        return np.maximum(out, 0.0)

    # baselines are defined directly in ORIGINAL units for every task; they are fitted on the raw target
    base_fit = {n: _fit(b, tr[F], tr[spec.target].to_numpy(float)) for n, b in spec.baselines().items()}
    base_val = {n: _metric(spec, va[spec.target], np.maximum(b.predict(va[F]), 0)) for n, b in base_fit.items()}
    base_test = {n: _metric(spec, te[spec.target], np.maximum(b.predict(te[F]), 0)) for n, b in base_fit.items()}
    best_base = min(base_val, key=base_val.get)
    report["baselines"] = {"valid": base_val, "test": base_test, "best_on_valid": best_base}

    cands = {k: v for k, v in reg_candidates(spec, seed).items() if not names or k in names}
    fitted, cand_val, fit_s = {}, {}, {}
    for n, est in cands.items():
        t0 = time.perf_counter()
        fitted[n] = _fit(est, tr[F], ytr)
        fit_s[n] = round(time.perf_counter() - t0, 3)
        cand_val[n] = _metric(spec, va[spec.target], to_minutes(va, fitted[n].predict(va[F])))
    champion = min(cand_val, key=cand_val.get)
    improvement = (base_val[best_base] - cand_val[champion]) / base_val[best_base] if base_val[best_base] else 0.0
    gate_pass = improvement >= spec.min_improvement
    report["candidates"] = {"valid": cand_val, "fit_seconds": fit_s, "champion_on_valid": champion}
    report["performance_gate"] = {"rule": f"candidate must beat best baseline by >= {spec.min_improvement:.0%} on valid", "relative_improvement": round(improvement, 4), "passed": bool(gate_pass)}

    serving = fitted[champion] if gate_pass else base_fit[best_base]
    serving_name = champion if gate_pass else best_base
    base_col = spec.base_col if gate_pass else None
    # uncertainty: quantile models on train + CQR on calib
    lo_m = _fit(HistGradientBoostingRegressor(loss="quantile", quantile=alpha / 2, max_iter=150, learning_rate=0.06, max_leaf_nodes=15, early_stopping=False, random_state=seed), tr[F], ytr)
    hi_m = _fit(HistGradientBoostingRegressor(loss="quantile", quantile=1 - alpha / 2, max_iter=150, learning_rate=0.06, max_leaf_nodes=15, early_stopping=False, random_state=seed), tr[F], ytr)
    if gate_pass:
        lo_use, hi_use = lo_m, hi_m
        bundle_base = spec.base_col
    else:
        lo_use = hi_use = serving  # symmetric split-conformal around the baseline prediction
        bundle_base = None
    bundle = ModelBundle(spec.task_id, spec.capability, "regression", F, serving, serving_name, is_baseline=not gate_pass, base_col=bundle_base,
                         non_negative=True, lo_model=lo_use, hi_model=hi_use, nominal_coverage=1 - alpha, unit=spec.unit, limitations=list(spec.limitations),
                         data_origin=report["dataset"]["origin"], medians={c: float(tr[c].median()) for c in F})
    lo_c, hi_c = bundle._scale(ca, np.asarray(lo_use.predict(ca[F]), float)), bundle._scale(ca, np.asarray(hi_use.predict(ca[F]), float))
    bundle.cqr = CQR(alpha).fit(ca[spec.target], np.minimum(lo_c, hi_c), np.maximum(lo_c, hi_c))
    bundle.ood = OODDetector().fit(tr[F])

    out = bundle.predict(te[F])
    yte, pte = te[spec.target].to_numpy(float), out["prediction"]
    best_base_pred = np.maximum(base_fit[best_base].predict(te[F]), 0)
    iv = M.interval_stats(yte, out["lower"], out["upper"])
    bundle.empirical_coverage = iv["coverage"]
    report["test"] = {"headline": {spec.primary: _metric(spec, yte, pte), "mae": M.mae(yte, pte), "rmse": M.rmse(yte, pte), "medae": M.medae(yte, pte), "wape": M.wape(yte, pte)},
                      "best_baseline": {"name": best_base, spec.primary: _metric(spec, yte, best_base_pred), "mae": M.mae(yte, best_base_pred)},
                      "served_model": serving_name, "served_is_baseline": not gate_pass,
                      "paired_bootstrap_abs_error_vs_best_baseline": M.paired_bootstrap_diff(np.abs(yte - pte), np.abs(yte - best_base_pred), 600, seed),
                      "intervals": {"nominal": 1 - alpha, "empirical_coverage": iv["coverage"], "mean_width": iv["mean_width"], "conformal_q": bundle.cqr.q},
                      "ood_rate_on_test": float(np.mean([o["ood"] for o in out["ood"]]))}
    # bootstrap CI of the headline metric
    rng = np.random.default_rng(seed)
    boots = [_metric(spec, yte[i], pte[i]) for i in (rng.integers(0, len(yte), len(yte)) for _ in range(200))]
    report["test"]["headline_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    # subgroup slices (error and interval coverage)
    sub: dict[str, Any] = {}
    for g in spec.subgroup_cols:
        sub[g] = {}
        for val, idx in te.groupby(g).groups.items():
            pos = te.index.get_indexer(idx)
            if len(pos) >= 30:
                sub[g][str(val)] = {"n": int(len(pos)), "mae": M.mae(yte[pos], pte[pos]), "coverage": M.interval_stats(yte[pos], out["lower"][pos], out["upper"][pos])["coverage"]}
    report["subgroups"] = sub
    # ablation (retrain the selected model family without each feature group)
    abl = {}
    base_est = cands.get(serving_name) if gate_pass else None
    if base_est is not None:
        for gname, cols in spec.groups.items():
            keep = [c for c in F if c not in cols]
            if not keep:
                continue
            m = _fit(base_est, tr[keep], ytr)
            p = to_minutes(te, m.predict(te[keep]))
            abl[f"without_{gname}"] = {"features_removed": cols, spec.primary: _metric(spec, yte, p), "delta_vs_full": _metric(spec, yte, p) - _metric(spec, yte, pte)}
    report["ablation"] = abl
    report["feature_importance_permutation_test"] = permutation_importance(bundle.predict_fn(), te[F], yte, M.mae, repeats=3, seed=seed)
    report["performance"] = {"inference_ms_per_1000_rows": round(_times(bundle.predict, pd.concat([te[F]] * max(1, 1000 // len(te) + 1)).head(1000)) * 1000, 2)}
    return bundle, report


def _train_classification(spec: TaskSpec, raw: pd.DataFrame, seed: int, names: list[str] | None):
    df, parts, audit, manifest = _split(spec, raw, seed)
    tr, va, ca, te = (parts[k] for k in ("train", "valid", "calib", "test"))
    F = spec.features
    ytr, yva, yca, yte = (p[spec.target].to_numpy(int) for p in (tr, va, ca, te))
    report = _common_report(spec, raw, df, parts, audit, manifest, seed)
    prevalence = float(ytr.mean())
    floor = min(0.95, spec.precision_floor_mult * prevalence)
    base_fit = {n: _fit(b, tr[F], ytr) for n, b in spec.baselines().items()}
    base_val = {n: M.pr_auc(yva, b.predict(va[F])) for n, b in base_fit.items()}
    base_test = {n: M.pr_auc(yte, b.predict(te[F])) for n, b in base_fit.items()}
    best_base = max(base_val, key=lambda n: (np.nan_to_num(base_val[n], nan=-1), n != "prevalence"))
    report["baselines"] = {"valid_pr_auc": base_val, "test_pr_auc": base_test, "best_on_valid": best_base, "train_prevalence": prevalence}
    cands = {k: v for k, v in clf_candidates(seed).items() if not names or k in names}
    fitted, cand_val, fit_s = {}, {}, {}
    for n, est in cands.items():
        t0 = time.perf_counter()
        fitted[n] = _fit(est, tr[F], ytr)
        fit_s[n] = round(time.perf_counter() - t0, 3)
        cand_val[n] = M.pr_auc(yva, fitted[n].predict_proba(va[F])[:, 1])
    champion = max(cand_val, key=cand_val.get)
    improvement = (cand_val[champion] - base_val[best_base]) / max(base_val[best_base], 1e-9)
    gate_pass = improvement >= spec.min_improvement
    report["candidates"] = {"valid_pr_auc": cand_val, "fit_seconds": fit_s, "champion_on_valid": champion}
    report["performance_gate"] = {"rule": f"candidate PR-AUC must exceed best baseline by >= {spec.min_improvement:.0%} (relative) on valid", "relative_improvement": round(float(improvement), 4), "passed": bool(gate_pass)}
    serving = fitted[champion] if gate_pass else base_fit[best_base]
    serving_name = champion if gate_pass else best_base
    raw_fn = (lambda X: serving.predict_proba(X)[:, 1]) if gate_pass else (lambda X: serving.predict(X))
    calibrator = choose_calibrator(raw_fn(ca[F]), yca, raw_fn(va[F]), yva)
    p_cal = calibrator.transform(raw_fn(ca[F]))
    bundle = ModelBundle(spec.task_id, spec.capability, "classification", F, serving, serving_name, is_baseline=not gate_pass, calibrator=calibrator,
                         risk_bands=(float(np.quantile(p_cal, 0.60)), float(np.quantile(p_cal, 0.90))), unit="probability", limitations=list(spec.limitations),
                         data_origin=report["dataset"]["origin"], medians={c: float(tr[c].median()) for c in F})
    bundle.ood = OODDetector().fit(tr[F])
    out = bundle.predict(te[F])
    p = out["prediction"]
    praw = raw_fn(te[F])
    best_pred = base_fit[best_base].predict(te[F])
    report["test"] = {
        "served_model": serving_name, "served_is_baseline": not gate_pass, "calibration_method": calibrator.method,
        "pr_auc": M.pr_auc(yte, p), "pr_auc_best_baseline": M.pr_auc(yte, best_pred), "prevalence_test": float(yte.mean()),
        "brier_raw": M.brier(yte, np.clip(praw, 0, 1)), "brier_calibrated": M.brier(yte, p), "brier_prevalence_baseline": M.brier(yte, np.full(len(yte), prevalence)),
        "ece_raw": M.ece(yte, np.clip(praw, 0, 1)), "ece_calibrated": M.ece(yte, p), "reliability_table": M.reliability_table(yte, p),
        "recall_at_precision": {"precision_floor": floor, "recall": M.recall_at_precision(yte, p, floor)},
        "paired_bootstrap_sq_error_vs_prevalence": M.paired_bootstrap_diff((yte - p) ** 2, (yte - prevalence) ** 2, 600, seed),
        "ood_rate_on_test": float(np.mean([o["ood"] for o in out["ood"]]))}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(200):
        i = rng.integers(0, len(yte), len(yte))
        v = M.pr_auc(yte[i], p[i])
        if not np.isnan(v):
            boots.append(v)
    report["test"]["pr_auc_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    sub: dict[str, Any] = {}
    thr = float(np.quantile(p_cal, 0.80))
    for g in spec.subgroup_cols:
        sub[g] = {}
        for val, idx in te.groupby(g).groups.items():
            pos = te.index.get_indexer(idx)
            if len(pos) >= 100 and yte[pos].sum() >= 5:
                flagged = p[pos] >= thr
                sub[g][str(val)] = {"n": int(len(pos)), "base_rate": float(yte[pos].mean()), "mean_predicted": float(p[pos].mean()), "recall_at_top20pct_threshold": float((flagged & (yte[pos] == 1)).sum() / yte[pos].sum()),
                                    "flag_rate": float(flagged.mean())}
    report["subgroups"] = sub
    abl = {}
    base_est = cands.get(serving_name) if gate_pass else None
    if base_est is not None:
        full = M.pr_auc(yte, p)
        for gname, cols in spec.groups.items():
            keep = [c for c in F if c not in cols]
            if keep:
                m = _fit(base_est, tr[keep], ytr)
                v = M.pr_auc(yte, m.predict_proba(te[keep])[:, 1])
                abl[f"without_{gname}"] = {"features_removed": cols, "pr_auc": v, "delta_vs_full": v - full}
    report["ablation"] = abl
    report["feature_importance_permutation_test"] = permutation_importance(bundle.predict_fn(), te[F], yte, lambda y, q: M.brier(y, np.clip(q, 0, 1)), repeats=3, seed=seed)
    report["performance"] = {"inference_ms_per_1000_rows": round(_times(bundle.predict, pd.concat([te[F]] * max(1, 1000 // len(te) + 1)).head(1000)) * 1000, 2)}
    return bundle, report


# ------------------------------------------------------------------ anomaly detection (AI-18)
ANOMALY_FEATURES = ["success_rate", "min_per_stop", "gps_far_m", "manual_entries", "cod_variance"]


class RobustZ:
    """Baseline: max absolute robust z-score (median/MAD) across features."""
    def fit(self, X, y=None):
        self.med = X.median().to_numpy(float)
        self.mad = np.maximum((X - X.median()).abs().median().to_numpy(float) * 1.4826, 1e-6)
        return self
    def score(self, X): return np.max(np.abs((X.to_numpy(float) - self.med) / self.mad), axis=1)


class IForestScorer:
    def __init__(self, seed: int) -> None: self.seed = seed
    def fit(self, X, y=None):
        from sklearn.ensemble import IsolationForest
        self.m = IsolationForest(n_estimators=200, contamination="auto", random_state=self.seed).fit(X.to_numpy(float))
        return self
    def score(self, X): return -self.m.score_samples(X.to_numpy(float))


def train_anomaly(raw: pd.DataFrame, seed: int = 2026) -> tuple[ModelBundle, dict[str, Any]]:
    """Isolation Forest vs robust-z baseline, evaluated on injected anomalies (chronological split)."""
    d = raw.copy()
    d["date"] = pd.to_datetime(d["date"])
    parts = chronological_split(d, "date", (0.6, 0.2, 0.2), ("train", "valid", "test"))
    audit = audit_split(parts, time_col="date", order=("train", "valid", "test"))
    tr, va, te = (parts[k].reset_index(drop=True) for k in ("train", "valid", "test"))
    F = ANOMALY_FEATURES
    rz, iso = RobustZ().fit(tr[F]), IForestScorer(seed).fit(tr[F])
    res = {}
    for name, sc in (("robust_z_baseline", rz), ("isolation_forest", iso)):
        s = sc.score(te[F]); y = te["injected"].to_numpy()
        k = int(y.sum())
        topk = np.argsort(-s)[:k] if k else np.array([], int)
        res[name] = {"pr_auc": M.pr_auc(y, s), "precision_at_k": float(y[topk].mean()) if k else float("nan"), "k": k, "valid_pr_auc": M.pr_auc(va["injected"].to_numpy(), sc.score(va[F]))}
    champion = "isolation_forest" if res["isolation_forest"]["valid_pr_auc"] >= res["robust_z_baseline"]["valid_pr_auc"] else "robust_z_baseline"
    scorer = iso if champion == "isolation_forest" else rz
    report = {"task": "anomaly", "capability": "AI-18", "dataset": {"origin": "SYNTHETIC", "rows": int(len(d)), "injected_rate": float(d["injected"].mean())},
              "split": {"leakage_audit": audit}, "results": res, "served_model": champion, "seed": seed,
              "evidence_class": "SYNTHETIC_CONTROLLED_EXPERIMENT",
              "limitations": ["anomalies are INJECTED with known shapes; real-world precision is unknown", "an anomaly score is a review prompt, never evidence of misconduct"]}
    bundle = ModelBundle("anomaly", "AI-18", "anomaly", F, scorer, champion, data_origin="SYNTHETIC", limitations=report["limitations"])
    return bundle, report
