"""Leakage-safe splitting and split manifests (spec 6.4, AT-002).

* ``chronological_split``: train < valid < calib < test strictly in time (with an optional embargo gap).
* ``group_split``: entities (route, customer, agent, zone ...) never appear in two partitions.
* ``audit_split`` proves both properties on the produced partitions; it is run in training and in tests.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

from vyoma.core.errors import VyomaError


def chronological_split(df: pd.DataFrame, time_col: str, fractions: tuple[float, ...] = (0.55, 0.15, 0.15, 0.15),
                        names: tuple[str, ...] = ("train", "valid", "calib", "test"), embargo_days: int = 0) -> dict[str, pd.DataFrame]:
    """Split by *unique dates* so a day is never divided between partitions."""
    if len(fractions) != len(names) or abs(sum(fractions) - 1.0) > 1e-9:
        raise VyomaError("INVALID_INPUT", "fractions must sum to 1 and match names")
    t = pd.to_datetime(df[time_col])
    days = np.sort(t.dt.normalize().unique())
    if len(days) < len(names) * 2:
        raise VyomaError("INVALID_INPUT", f"need at least {len(names) * 2} distinct days to split; got {len(days)}")
    edges = np.round(np.cumsum(fractions) * len(days)).astype(int)
    out: dict[str, pd.DataFrame] = {}
    start = 0
    for i, (name, end) in enumerate(zip(names, edges)):
        lo = start + (embargo_days if i > 0 else 0)
        sel = days[lo:end]
        mask = t.dt.normalize().isin(sel)
        out[name] = df[mask.values].copy()
        start = end
    return out


def group_split(df: pd.DataFrame, group_col: str, fractions: tuple[float, ...] = (0.6, 0.2, 0.2),
                names: tuple[str, ...] = ("train", "valid", "test"), seed: int = 2026) -> dict[str, pd.DataFrame]:
    groups = np.array(sorted(df[group_col].astype(str).unique()))
    if len(groups) < len(names):
        raise VyomaError("INVALID_INPUT", "fewer groups than partitions")
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    edges = np.round(np.cumsum(fractions) * len(groups)).astype(int)
    out: dict[str, pd.DataFrame] = {}
    start = 0
    for name, end in zip(names, edges):
        sel = set(groups[start:end])
        out[name] = df[df[group_col].astype(str).isin(sel)].copy()
        start = end
    return out


def audit_split(parts: dict[str, pd.DataFrame], time_col: str | None = None, group_col: str | None = None,
                order: tuple[str, ...] | None = None) -> dict[str, Any]:
    """Return {'passed': bool, 'violations': [...]}. Never raises, so it can be embedded in reports."""
    violations: list[str] = []
    names = order or tuple(parts)
    if time_col:
        prev_max = None
        for n in names:
            if parts[n].empty:
                violations.append(f"partition {n} is empty")
                continue
            t = pd.to_datetime(parts[n][time_col])
            if prev_max is not None and t.min() <= prev_max:
                violations.append(f"time leakage: {n} starts at {t.min()} <= previous partition end {prev_max}")
            prev_max = t.max()
    if group_col:
        seen: dict[str, str] = {}
        for n in names:
            for g in parts[n][group_col].astype(str).unique():
                if g in seen and seen[g] != n:
                    violations.append(f"group leakage: {group_col}={g} in {seen[g]} and {n}")
                seen.setdefault(g, n)
    return {"passed": not violations, "violations": violations[:50], "sizes": {n: int(len(p)) for n, p in parts.items()}}


def split_manifest(parts: dict[str, pd.DataFrame], id_col: str, seed: int, strategy: str) -> dict[str, Any]:
    """Exact partition membership digest: a re-run must reproduce identical hashes."""
    manifest: dict[str, Any] = {"strategy": strategy, "seed": seed, "partitions": {}}
    for n, p in parts.items():
        ids = sorted(map(str, p[id_col].tolist()))
        manifest["partitions"][n] = {"n": len(ids), "id_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
    return manifest
