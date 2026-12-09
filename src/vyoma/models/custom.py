"""Build a TaskSpec for YOUR OWN (real) dataset after you have inspected its schema (Colab notebooks 01 and 05).

VYOMA deliberately ships no hard-coded LaDe/Amazon column names: they could not be verified offline. You supply the mapping.
"""
from __future__ import annotations

import pandas as pd

from vyoma.core.errors import VyomaError
from vyoma.models import baselines as B
from vyoma.models.tasks import TaskSpec


def build_task(task_id: str, capability: str, kind: str, target: str, time_col: str, id_col: str, features: list[str], groups: dict[str, list[str]] | None = None,
               naive_col: str | None = None, count_target: bool = False, subgroup_cols: list[str] | None = None, unit: str = "", limitations: list[str] | None = None) -> TaskSpec:
    if kind not in ("regression", "classification"):
        raise VyomaError("INVALID_INPUT", "kind must be regression or classification")
    if target in features or time_col in features or id_col in features:
        raise VyomaError("INVALID_INPUT", "target/time/id columns must not be model features (leakage)")

    def baselines():
        if kind == "classification":
            return {"prevalence": B.Constant("mean")}
        out: dict = {"global_median": B.Constant("median")}
        if naive_col:
            out["naive_column"] = B.NaiveColumn(naive_col)
        return out

    return TaskSpec(task_id, capability, kind, target, time_col, id_col, features, groups or {f: [f] for f in features}, lambda d: d.reset_index(drop=True), baselines,
                    "pr_auc" if kind == "classification" else ("wape" if count_target else "mae"), unit, count_target=count_target, subgroup_cols=subgroup_cols or [],
                    limitations=(limitations or []) + ["real dataset: claims limited to its geography, period and population"])


def apply_mapping(df: pd.DataFrame, mapping: dict[str, str], required: list[str]) -> pd.DataFrame:
    """Rename source columns to canonical names. Missing source columns are an error (never guessed)."""
    missing = [src for src in mapping.values() if src not in df.columns]
    if missing:
        raise VyomaError("INVALID_SCHEMA", "mapped source columns not found in the dataset", {"missing": missing})
    out = df.rename(columns={src: canon for canon, src in mapping.items()})
    lacking = [c for c in required if c not in out.columns]
    if lacking:
        raise VyomaError("INVALID_SCHEMA", "required canonical columns not provided by the mapping", {"missing": lacking})
    return out
