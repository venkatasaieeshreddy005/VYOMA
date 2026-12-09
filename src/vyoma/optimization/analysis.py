"""Baselines, Monte-Carlo robustness of plans and Pareto analysis (spec 9, 10)."""
from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

import numpy as np

from vyoma.optimization.model import Instance, SolverConfig, Weights, simulate_route
from vyoma.optimization.solver import SolverResult, State, construct


# ------------------------------------------------------------------ baselines
def baseline_zone_first_fit(inst: Instance) -> SolverResult:
    """Legacy-SIE-style fallback: orders sorted by window, appended to the route of an agent already serving
    the same zone (else the agent with most remaining stops); no re-optimisation of sequences."""
    t0 = time.perf_counter()
    st = State(inst)
    zone_agent: dict[str, int] = {}
    order = sorted(range(len(inst.orders)), key=lambda i: (inst.orders[i].window_start, inst.orders[i].zone or "", i))
    for i in order:
        if i in inst.pair_delivery or i in inst.pair_pickup:
            continue  # baseline does not handle pairs; they stay unassigned
        z = inst.orders[i].zone or f"cell{int(inst.orders[i].lat * 100)}_{int(inst.orders[i].lng * 100)}"
        cands = list(inst.eligible[i])
        cands.sort(key=lambda k: (k != zone_agent.get(z), -(inst.agents[k].max_stops - len(st.routes[k]))))
        for k in cands:
            seq = st.routes[k] + [i]
            ev = simulate_route(inst, k, seq)
            if ev.ok:
                st.apply({k: (seq, ev)}, newly_assigned=(i,))
                zone_agent.setdefault(z, k)
                break
    return SolverResult(st.routes, st.evals, st.unassigned, "FEASIBLE", 0, time.perf_counter() - t0, st.obj_cache, engine="baseline-zone-first-fit", stop_reason="constructive")


def baseline_greedy_insertion(inst: Instance) -> SolverResult:
    """Construction only (no local search / LNS)."""
    t0 = time.perf_counter()
    st = State(inst)
    order = sorted(range(len(inst.units)), key=lambda u: (inst.orders[inst.units[u][0]].priority, inst.orders[inst.units[u][0]].window_end))
    construct(st, order)
    return SolverResult(st.routes, st.evals, st.unassigned, "FEASIBLE", 0, time.perf_counter() - t0, st.obj_cache, engine="baseline-greedy-insertion", stop_reason="constructive")


# ------------------------------------------------------------------ Monte Carlo robustness
def monte_carlo_plan(inst: Instance, res: SolverResult, runs: int = 200, travel_sigma: float = 0.25, service_sigma: float = 0.2, seed: int = 7) -> dict[str, Any]:
    """Replay the *fixed* sequences under random travel/service times (mean-preserving lognormal noise).

    Evidence class: SIMULATION_ESTIMATE. Assumptions: independent multiplicative noise on every leg and service,
    agents never skip stops, breaks keep their planned start offset.
    """
    rng = np.random.default_rng(seed)
    miss_runs = np.zeros(runs)
    overrun_runs = np.zeros(runs)
    per_order_miss: dict[int, float] = {}
    total_orders = sum(len(r) for r in res.routes)
    if total_orders == 0:
        return {"evidence": "SIMULATION_ESTIMATE", "runs": runs, "expected_sla_misses": 0.0, "ci95": [0.0, 0.0], "overrun_probability": 0.0, "per_order_miss_probability": {}, "assumptions": []}
    mu_t, mu_s = -travel_sigma ** 2 / 2, -service_sigma ** 2 / 2
    for k, seq in enumerate(res.routes):
        if not seq:
            continue
        a, ev = inst.agents[k], res.evals[k]
        dep = inst.depot_idx[a.depot_id]
        noise_t = rng.lognormal(mu_t, travel_sigma, size=(runs, len(seq) + 1))
        noise_s = rng.lognormal(mu_s, service_sigma, size=(runs, len(seq)))
        t = np.full(runs, ev.depart)
        prev = dep
        for j, i in enumerate(seq):
            o = inst.orders[i]
            t = t + inst.min[prev][inst.node[i]] * a.speed_factor * noise_t[:, j]
            t = np.maximum(t, o.window_start)
            miss = t > o.window_end + 1e-9
            miss_runs += miss
            per_order_miss[i] = float(miss.mean())
            t = t + inst.service[i] * noise_s[:, j]
            prev = inst.node[i]
            if ev.break_start is not None and ev.break_after == j:
                t = np.maximum(t, ev.break_start) + a.break_min
        t = t + inst.min[prev][dep] * a.speed_factor * noise_t[:, -1]
        overrun_runs += (t > a.shift_end + inst.cfg.overtime_allowance_min)
    lo, hi = np.percentile(miss_runs, [2.5, 97.5])
    return {"evidence": "SIMULATION_ESTIMATE", "runs": runs, "seed": seed, "expected_sla_misses": round(float(miss_runs.mean()), 3),
            "ci95": [round(float(lo), 3), round(float(hi), 3)], "expected_miss_rate": round(float(miss_runs.mean() / total_orders), 4),
            "overrun_probability": round(float((overrun_runs > 0).mean()), 4),
            "per_order_miss_probability": {inst.orders[i].id: round(p, 3) for i, p in per_order_miss.items() if p > 0.05},
            "assumptions": [f"travel-time noise: lognormal sigma={travel_sigma}", f"service-time noise: lognormal sigma={service_sigma}",
                            "noise independent across legs; no traffic correlation", "agents serve all assigned stops (no skipping)"]}


# ------------------------------------------------------------------ Pareto alternatives
ALTERNATIVES: dict[str, dict[str, Any]] = {
    "cost_focused": {"weights": Weights(cost=1.0, late=5.0, balance=0.0, slack=0.0), "slack_buffer_min": 5.0,
                     "description": "Lowest estimated cost/distance; may increase lateness risk or agent hours."},
    "sla_focused": {"weights": Weights(cost=0.3, late=60.0, balance=0.0, slack=6.0), "slack_buffer_min": 15.0,
                    "description": "Prioritises on-time service and window slack; may use more distance/resources."},
    "balanced": {"weights": Weights(cost=1.0, late=20.0, balance=0.5, slack=2.0), "slack_buffer_min": 10.0,
                 "description": "Compromise between cost, SLA, workload and risk."},
    "workload_balanced": {"weights": Weights(cost=0.5, late=15.0, balance=3.0, slack=1.0), "slack_buffer_min": 10.0,
                          "description": "Reduces extreme agent utilisation; may increase distance."},
    "robust": {"weights": Weights(cost=0.5, late=30.0, balance=0.0, slack=10.0), "slack_buffer_min": 20.0,
               "description": "Prefers plans less sensitive to travel-time variation (larger window slack)."},
}
OBJECTIVE_AXES = [("total_cost", "rupees (estimated)"), ("expected_sla_misses", "orders (Monte-Carlo estimate)"), ("unassigned_priority_weighted", "priority-weighted orders"),
                  ("utilization_std", "std-dev of utilisation (0-1)")]


def dominates(a: list[float], b: list[float], tol: float = 1e-9) -> bool:
    return all(x <= y + tol for x, y in zip(a, b)) and any(x < y - tol for x, y in zip(a, b))


def pareto_front(vectors: dict[str, list[float]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for n, v in vectors.items():
        doms = [m for m, w in vectors.items() if m != n and dominates(w, v)]
        out[n] = {"non_dominated": not doms, "dominated_by": doms}
    return out


def alternative_config(base: SolverConfig, name: str, time_limit_s: float) -> SolverConfig:
    spec = ALTERNATIVES[name]
    w = replace(spec["weights"], unassigned_penalty=base.weights.unassigned_penalty)
    return replace(base, weights=w, slack_buffer_min=spec["slack_buffer_min"], time_limit_s=time_limit_s, engine="native")
