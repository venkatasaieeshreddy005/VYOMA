"""Metrics, paired bootstrap and subgroup reporting."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve


def mae(y, p): return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))
def rmse(y, p): return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
def medae(y, p): return float(np.median(np.abs(np.asarray(y) - np.asarray(p))))


def wape(y, p) -> float:
    denom = float(np.sum(np.abs(y)))
    return float(np.sum(np.abs(np.asarray(y) - np.asarray(p))) / denom) if denom > 0 else float("nan")


def pinball(y, q, alpha: float) -> float:
    d = np.asarray(y) - np.asarray(q)
    return float(np.mean(np.maximum(alpha * d, (alpha - 1) * d)))


def interval_stats(y, lo, hi) -> dict[str, float]:
    y, lo, hi = map(np.asarray, (y, lo, hi))
    return {"coverage": float(np.mean((y >= lo) & (y <= hi))), "mean_width": float(np.mean(hi - lo))}


def brier(y, p): return float(brier_score_loss(y, p))


def pr_auc(y, p) -> float:
    y = np.asarray(y)
    return float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def ece(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def reliability_table(y, p, bins: int = 10) -> list[dict[str, float]]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return [{"bin": b, "n": int((idx == b).sum()), "mean_predicted": float(p[idx == b].mean()), "observed_rate": float(y[idx == b].mean())} for b in range(bins) if (idx == b).any()]


def recall_at_precision(y, p, min_precision: float) -> float:
    if np.asarray(y).sum() == 0:
        return float("nan")
    pr, rc, _ = precision_recall_curve(y, p)
    ok = pr[:-1] >= min_precision
    return float(rc[:-1][ok].max()) if ok.any() else 0.0


def paired_bootstrap_diff(loss_a: np.ndarray, loss_b: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict[str, float]:
    """Mean(loss_a - loss_b) on identical observations with 95% bootstrap CI. Negative => A better (lower loss)."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean_diff": float(d.mean()), "ci95_low": float(lo), "ci95_high": float(hi), "significant": bool(lo > 0 or hi < 0), "n": int(len(d))}


def subgroup_metrics(df: pd.DataFrame, y_col: str, p: np.ndarray, group_col: str, fn: Callable, min_n: int = 30) -> dict[str, dict[str, float]]:
    out = {}
    for g, idx in df.groupby(group_col).groups.items():
        pos = df.index.get_indexer(idx)
        if len(pos) >= min_n:
            out[str(g)] = {"n": int(len(pos)), "metric": float(fn(df[y_col].values[pos], p[pos]))}
    return out
