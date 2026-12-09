"""Drift detection, champion/challenger gates and shadow evaluation (spec 16.3-16.4).
Drift is a SIGNAL to investigate, never an automatic instruction to retrain or promote."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from vyoma.models import metrics as M

MIN_SAMPLES = 200


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    e, a = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa = np.histogram(a, edges)[0] / len(a)
    pe, pa = np.clip(pe, 1e-4, None), np.clip(pa, 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"features": {}, "missingness": {}, "status": "OK", "notes": []}
    if len(reference) < MIN_SAMPLES or len(current) < MIN_SAMPLES:
        return {"status": "INSUFFICIENT_DATA", "features": {}, "missingness": {}, "notes": [f"need >= {MIN_SAMPLES} rows in both windows (have {len(reference)} / {len(current)}); PSI/KS would be unreliable"],
                "recommendation": "collect more data before judging drift"}
    worst = "OK"
    rank = {"OK": 0, "WATCH": 1, "ALERT": 2}
    for f in features:
        if f not in reference or f not in current:
            out["features"][f] = {"status": "MISSING_COLUMN"}
            worst = "ALERT"
            continue
        r, c = reference[f].dropna(), current[f].dropna()
        out["missingness"][f] = {"reference": float(reference[f].isna().mean()), "current": float(current[f].isna().mean())}
        if len(r) < MIN_SAMPLES or len(c) < MIN_SAMPLES:
            out["features"][f] = {"status": "INSUFFICIENT_DATA"}
            continue
        p = psi(r.to_numpy(), c.to_numpy())
        ks = stats.ks_2samp(r, c)
        status = "ALERT" if p > 0.25 else "WATCH" if p > 0.10 else "OK"
        out["features"][f] = {"psi": round(p, 4), "ks_stat": round(float(ks.statistic), 4), "ks_pvalue": float(ks.pvalue), "status": status}
        if rank[status] > rank[worst]:
            worst = status
        if abs(out["missingness"][f]["current"] - out["missingness"][f]["reference"]) > 0.05 and rank["WATCH"] > rank[worst]:
            worst = "WATCH"
    out["status"] = worst
    out["recommendation"] = {"OK": "no action", "WATCH": "monitor; check upstream data sources", "ALERT": "investigate cause; consider a retraining proposal reviewed by a human (no automatic retrain/promotion)"}[worst]
    out["notes"].append("PSI > 0.25 is a rule-of-thumb threshold, not a statistical test; KS p-values are large-sample sensitive")
    return out


def performance_drift(y_true, y_pred, baseline_metric: float, metric: str = "mae", tolerance: float = 0.15) -> dict[str, Any]:
    """Delayed-label performance check: relative degradation vs the metric measured at promotion time."""
    fn = {"mae": M.mae, "wape": M.wape}[metric]
    cur = fn(y_true, y_pred)
    rel = (cur - baseline_metric) / baseline_metric if baseline_metric else float("nan")
    return {"metric": metric, "baseline": baseline_metric, "current": cur, "relative_change": rel, "status": "ALERT" if rel > tolerance else "OK", "n": int(len(y_true))}


def compare_champion_challenger(y, p_champion, p_challenger, loss: str = "abs", min_relative_improvement: float = 0.02, groups: np.ndarray | None = None,
                                max_group_regression: float = 0.05, cov_champion: float | None = None, cov_challenger: float | None = None,
                                nominal: float = 0.9, coverage_tolerance: float = 0.03, seed: int = 0) -> dict[str, Any]:
    """Predeclared gates on IDENTICAL observations: paired CI + relative gain, no subgroup regression, no coverage regression."""
    y, pc, pn = (np.asarray(a, float) for a in (y, p_champion, p_challenger))
    lc, ln = (np.abs(y - pc), np.abs(y - pn)) if loss == "abs" else ((y - pc) ** 2, (y - pn) ** 2)
    ci = M.paired_bootstrap_diff(ln, lc, 800, seed)  # challenger - champion; negative => challenger better
    rel = -ci["mean_diff"] / max(lc.mean(), 1e-12)
    reasons: list[str] = []
    if not ci["ci95_high"] < 0:
        reasons.append("paired 95% CI does not show the challenger is better")
    if rel < min_relative_improvement:
        reasons.append(f"relative improvement {rel:.3%} below required {min_relative_improvement:.1%}")
    if groups is not None:
        for g in np.unique(groups):
            m = groups == g
            if m.sum() >= 30 and ln[m].mean() > lc[m].mean() * (1 + max_group_regression):
                reasons.append(f"regression in subgroup {g}")
    if cov_champion is not None and cov_challenger is not None and abs(cov_challenger - nominal) > abs(cov_champion - nominal) + coverage_tolerance:
        reasons.append("interval calibration regressed")
    return {"passed": not reasons, "reasons": reasons, "relative_improvement": float(rel), "paired_bootstrap": ci, "n": int(len(y)),
            "rule": "predeclared: CI upper bound < 0, relative gain >= threshold, no subgroup/calibration regression"}


class ShadowRecorder:
    """Shadow mode: log challenger predictions beside the champion's without ever serving them."""

    def __init__(self, path: Path, max_rows: int = 100_000) -> None:
        self.path, self.max_rows = Path(path), max_rows
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, request_id: str, champion: float, challenger: float) -> None:
        if self.path.exists() and self.path.stat().st_size > self.max_rows * 80:
            return  # bounded growth
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"id": request_id, "champion": champion, "challenger": challenger}) + "\n")

    def evaluate(self, labels: dict[str, float], **kw: Any) -> dict[str, Any]:
        rows = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()] if self.path.exists() else []
        joined = [(labels[r["id"]], r["champion"], r["challenger"]) for r in rows if r["id"] in labels]
        if len(joined) < 30:
            return {"passed": False, "reasons": [f"only {len(joined)} labelled shadow observations; need >= 30"], "n": len(joined)}
        y, a, b = map(np.array, zip(*joined))
        return compare_champion_challenger(y, a, b, **kw)


def retraining_recommendation(drift: dict[str, Any], perf: dict[str, Any] | None) -> dict[str, Any]:
    flags = []
    if drift.get("status") == "ALERT":
        flags.append("feature drift ALERT")
    if perf and perf.get("status") == "ALERT":
        flags.append("performance degradation on delayed labels")
    return {"propose_retraining": bool(flags), "evidence": flags, "action": "open a retraining proposal for human review" if flags else "none",
            "automatic_retraining": False, "automatic_promotion": False}
