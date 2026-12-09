"""Slot-capacity planning (AI-07) and shift-roster optimisation (AI-13) as MILPs solved with SciPy/HiGHS.

Both return explicit status. HiGHS proves optimality of the *encoded* model (PROVEN_OPTIMAL) or reports infeasibility."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from vyoma.core.errors import VyomaError


def _status(res) -> str:
    return {0: "PROVEN_OPTIMAL", 1: "BEST_FOUND", 2: "INFEASIBLE", 3: "UNBOUNDED"}.get(res.status, "TIMEOUT_NO_SOLUTION") if res.status != 1 else ("BEST_FOUND" if res.x is not None else "TIMEOUT_NO_SOLUTION")


def plan_slot_capacity(slots: list[dict[str, Any]], total_agents: int, slots_per_agent: int = 2, throughput_per_agent: float = 10.0, utilisation_cap: float = 0.85) -> dict[str, Any]:
    """Allocate agent-slots to maximise priority-weighted expected demand served; quota = floor(utilisation_cap x capacity).

    slots: [{id, expected_demand, upper_demand?, priority?, max_agents?}]. Each agent can cover at most ``slots_per_agent`` slots.
    """
    if not slots or total_agents < 0 or throughput_per_agent <= 0 or not 0 < utilisation_cap <= 1:
        raise VyomaError("INVALID_INPUT", "invalid slot-capacity inputs")
    S = len(slots)
    # variables: n_s (integer agents in slot s), served_s (continuous)
    c = np.concatenate([np.full(S, 0.001), -np.array([float(s.get("priority", 1.0)) for s in slots])])
    A, lb, ub = [], [], []
    for j, s in enumerate(slots):
        row = np.zeros(2 * S); row[S + j] = 1; row[j] = -throughput_per_agent * utilisation_cap; A.append(row); lb.append(-np.inf); ub.append(0.0)  # served <= cap x n
    row = np.zeros(2 * S); row[:S] = 1; A.append(row); lb.append(0.0); ub.append(float(total_agents * slots_per_agent))
    lo = np.zeros(2 * S)
    hi = np.concatenate([[float(s.get("max_agents", total_agents)) for s in slots], [float(s["expected_demand"]) for s in slots]])
    res = milp(c, constraints=LinearConstraint(np.array(A), lb, ub), integrality=np.concatenate([np.ones(S), np.zeros(S)]), bounds=Bounds(lo, hi))
    if res.x is None:
        return {"status": "INFEASIBLE", "slots": []}
    n = np.round(res.x[:S]).astype(int)
    out = []
    for j, s in enumerate(slots):
        cap = n[j] * throughput_per_agent * utilisation_cap
        quota = int(np.floor(cap))
        up = float(s.get("upper_demand", s["expected_demand"]))
        out.append({"slot_id": s["id"], "agents": int(n[j]), "recommended_quota": quota, "expected_demand": s["expected_demand"], "upper_demand": up,
                    "expected_unserved": round(max(0.0, s["expected_demand"] - quota), 2), "unserved_at_upper_demand": round(max(0.0, up - quota), 2)})
    return {"status": _status(res), "slots": out, "assumptions": [f"throughput {throughput_per_agent} orders/agent-slot", f"utilisation cap {utilisation_cap}", f"each agent covers <= {slots_per_agent} slots"],
            "note": "quotas are recommendations for human review; policy is never changed automatically"}


def optimise_shifts(required: dict[int, int], patterns: list[dict[str, Any]], shortfall_penalty: float = 1000.0) -> dict[str, Any]:
    """Pick integer counts of shift patterns covering required agents per hour at minimum cost; uncovered hours get a penalised shortfall.

    patterns: [{id, start_hour, length_hours, break_hour?, cost, max_count}]. A pattern covers [start, start+length) except break_hour.
    """
    hours = sorted(required)
    if not hours or not patterns:
        raise VyomaError("INVALID_INPUT", "need requirements and patterns")
    P, H = len(patterns), len(hours)
    cov = np.zeros((H, P))
    for j, p in enumerate(patterns):
        for i, h in enumerate(hours):
            if p["start_hour"] <= h < p["start_hour"] + p["length_hours"] and h != p.get("break_hour"):
                cov[i, j] = 1
    c = np.concatenate([[float(p["cost"]) for p in patterns], np.full(H, shortfall_penalty)])
    A = np.hstack([cov, np.eye(H)])
    lb = np.array([float(required[h]) for h in hours])
    hi = np.concatenate([[float(p.get("max_count", 1000)) for p in patterns], np.full(H, np.inf)])
    res = milp(c, constraints=LinearConstraint(A, lb, np.full(H, np.inf)), integrality=np.concatenate([np.ones(P), np.zeros(H)]), bounds=Bounds(np.zeros(P + H), hi))
    if res.x is None:
        return {"status": "INFEASIBLE"}
    counts = np.round(res.x[:P]).astype(int)
    short = res.x[P:]
    return {"status": _status(res), "roster": [{"pattern_id": p["id"], "count": int(k)} for p, k in zip(patterns, counts) if k > 0],
            "total_cost": float(sum(p["cost"] * k for p, k in zip(patterns, counts))), "shortfall_by_hour": {int(h): round(float(s), 2) for h, s in zip(hours, short) if s > 1e-6},
            "covered_fully": bool(np.all(short < 1e-6)), "note": "recommendation only; hours, breaks and availability are inputs you supply"}
