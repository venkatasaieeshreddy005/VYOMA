"""Optimisation entry point: solve -> build plan -> independent validation -> robustness/alternatives."""
from __future__ import annotations

from typing import Any

from vyoma.core.errors import VyomaError
from vyoma.data.schemas import Agent, Depot, Order
from vyoma.geospatial.matrix import TravelMatrix
from vyoma.optimization import ortools_engine
from vyoma.optimization.analysis import (ALTERNATIVES, OBJECTIVE_AXES, alternative_config, monte_carlo_plan, pareto_front)
from vyoma.optimization.model import Instance, SolverConfig
from vyoma.optimization.plan import build_plan
from vyoma.optimization.solver import SolverResult, solve_exact, solve_native
from vyoma.optimization.validator import validate_plan


def _diagnose(inst: Instance, plan: dict[str, Any]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for u in plan["unassigned_orders"]:
        counts[u["reason"]] = counts.get(u["reason"], 0) + 1
    return {"unassigned_by_reason": counts, "available_agents": len(inst.agents), "unavailable_agents": len(inst.unavailable_agents)}


def solve(inst: Instance, try_exact: bool = True) -> SolverResult:
    """Pick the engine. Exact enumeration is only used for tiny instances (it can prove optimality)."""
    notes: list[str] = []
    if try_exact and len(inst.orders) <= 7 and len(inst.agents) <= 2 and not inst.pair_delivery:
        ex = solve_exact(inst, max_evals=150_000)
        if ex is not None:
            return ex
    if inst.cfg.engine == "ortools":
        if not ortools_engine.available():
            notes.append("ortools requested but not installed; used native engine")
        elif (why := ortools_engine.supports(inst)) is not None:
            notes.append(f"ortools engine skipped: {why}; used native engine")
        else:
            try:
                res = ortools_engine.solve_ortools(inst)
                return res
            except Exception as exc:  # noqa: BLE001 - any engine failure must degrade gracefully
                notes.append(f"ortools engine failed ({type(exc).__name__}); used native engine")
    res = solve_native(inst)
    res.notes.extend(notes)
    return res


def optimize(orders: list[Order], agents: list[Agent], depots: list[Depot], tm: TravelMatrix, cfg: SolverConfig,
             service_override: dict[str, float] | None = None, fixed: dict[str, str] | None = None, mc_runs: int = 0) -> dict[str, Any]:
    inst = Instance(orders, agents, depots, tm, cfg, service_override, fixed)
    res = solve(inst)
    plan = build_plan(inst, res)
    plan["validator"] = validate_plan(plan, orders, inst.agents, depots, tm.minutes, tm.km, cfg.max_late_min, cfg.overtime_allowance_min, fixed)
    if not plan["validator"]["passed"]:
        # Spec 9.7: never return an invalid plan as feasible.
        raise VyomaError("INTERNAL_ERROR", "the solver produced a plan that failed independent validation; it was discarded")
    if plan["status"] == "INFEASIBLE" or (not plan["routes"] and orders):
        plan["status"] = plan["solver"]["status"] = "INFEASIBLE" if res.stop_reason != "time_limit" else "TIMEOUT_NO_SOLUTION"
        plan["diagnosis"] = _diagnose(inst, plan)
    if mc_runs:
        plan["robustness"] = monte_carlo_plan(inst, res, runs=mc_runs)
    return plan


def generate_alternatives(orders: list[Order], agents: list[Agent], depots: list[Depot], tm: TravelMatrix, base: SolverConfig,
                          service_override: dict[str, float] | None = None, fixed: dict[str, str] | None = None, mc_runs: int = 150,
                          names: list[str] | None = None) -> dict[str, Any]:
    """Run each policy, validate, estimate expected SLA misses by Monte Carlo, mark Pareto dominance."""
    names = names or list(ALTERNATIVES)
    per = max(0.5, base.time_limit_s)  # every alternative gets the FULL budget so their search effort is comparable
    alts: dict[str, Any] = {}
    vectors: dict[str, list[float]] = {}
    for n in names:
        cfg = alternative_config(base, n, per)
        plan = optimize(orders, agents, depots, tm, cfg, service_override, fixed, mc_runs=mc_runs)
        obj = plan["objectives"]
        misses = plan.get("robustness", {}).get("expected_sla_misses", 0.0)
        vec = [obj["total_cost"], misses, obj["unassigned_priority_weighted"], obj["utilization_std"]]
        vectors[n] = vec
        alts[n] = {"description": ALTERNATIVES[n]["description"], "weights": cfg.weights.__dict__, "plan": plan,
                   "objective_vector": dict(zip([a for a, _ in OBJECTIVE_AXES], vec))}
    front = pareto_front(vectors)
    for n in alts:
        alts[n]["pareto"] = front[n]
    return {"alternatives": alts, "axes": [{"name": a, "unit": u, "direction": "minimize"} for a, u in OBJECTIVE_AXES],
            "note": "Objectives are in different units and are NOT summed. Weights only steer each search; dominance is judged on the raw vector. "
                    "expected_sla_misses is a SIMULATION_ESTIMATE under stated travel/service noise assumptions."}
