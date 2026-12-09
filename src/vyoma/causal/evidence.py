"""Evidence labelling for what-if results (spec 11.3).

CAUSAL_ESTIMATE is deliberately NOT produced by this package: DoWhy/EconML are not integrated, and a causal claim needs
a defensible identification design. ``check_identifiability`` lists unmet assumptions; ``observational_association``
returns a stratified association clearly labelled OBSERVATIONAL_ASSOCIATION.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from vyoma.core.errors import VyomaError

EVIDENCE_CLASSES = ("CAUSAL_ESTIMATE", "OBSERVATIONAL_ASSOCIATION", "SIMULATION_ESTIMATE")


def label_whatif(kind: str, baseline: Any, intervention: Any, delta: Any, uncertainty: Any, assumptions: list[str], source: str, limitations: list[str]) -> dict[str, Any]:
    if kind not in EVIDENCE_CLASSES:
        raise VyomaError("INVALID_INPUT", f"evidence class must be one of {EVIDENCE_CLASSES}")
    return {"evidence_class": kind, "baseline": baseline, "intervention": intervention, "delta": delta, "uncertainty": uncertainty, "assumptions": assumptions,
            "evidence_source": source, "limitations": limitations}


def check_identifiability(design: dict[str, Any]) -> list[str]:
    """Return the list of UNMET causal-identification requirements (empty list does not prove causality)."""
    need = {"treatment_defined": "treatment is not clearly defined", "outcome_defined": "outcome is not clearly defined",
            "confounders_measured": "all plausible confounders are not measured", "overlap_checked": "positivity/overlap was not checked",
            "no_interference": "units may interfere with each other (e.g. shared agents/routes)", "temporal_order": "treatment does not provably precede outcome"}
    return [msg for k, msg in need.items() if not design.get(k)]


def observational_association(df: pd.DataFrame, treatment: str, outcome: str, strata: list[str], min_per_arm: int = 20) -> dict[str, Any]:
    """Stratified difference in means for a binary treatment. Association only; unmeasured confounding is not addressed."""
    if set(df[treatment].dropna().unique()) - {0, 1}:
        raise VyomaError("INVALID_INPUT", "treatment must be binary 0/1")
    diffs, weights, dropped = [], [], 0
    for _, g in df.groupby(strata):
        t, c = g[g[treatment] == 1][outcome], g[g[treatment] == 0][outcome]
        if len(t) < min_per_arm or len(c) < min_per_arm:
            dropped += len(g); continue
        diffs.append(t.mean() - c.mean()); weights.append(len(g))
    if not diffs:
        raise VyomaError("INVALID_INPUT", "no stratum has enough treated and control units (no overlap)")
    est = float(np.average(diffs, weights=weights))
    return label_whatif("OBSERVATIONAL_ASSOCIATION", None, None, est, {"strata_used": len(diffs), "rows_dropped_for_no_overlap": dropped},
                        ["stratified comparison within the given strata", "no unmeasured confounding is NOT assumed or tested"], "supplied observational data",
                        ["association only; do not report as a causal effect"])
