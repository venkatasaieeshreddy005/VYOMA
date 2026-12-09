"""INDEPENDENT plan validator (spec 9.7, AT-006).

Independence: this module imports only the *data* types and the raw travel matrix. It does not call
``simulate_route`` or any solver code. It checks inequalities on the explicit events contained in the plan
(arrivals, service starts, breaks, loads, ...) so a bug in the scheduler cannot hide itself here.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from vyoma.data.schemas import Agent, Depot, Order

VALIDATOR_VERSION = "1.0.0"
TOL = 0.06  # minutes (plan times are rounded to 2 decimals)
REASONS = {"NO_CAPACITY", "NO_AVAILABLE_AGENT", "IMPOSSIBLE_TIME_WINDOW", "UNREACHABLE_LOCATION", "VEHICLE_INCOMPATIBLE", "SOLVER_LIMIT"}


def validate_plan(plan: dict[str, Any], orders: list[Order], agents: list[Agent], depots: list[Depot], minutes: Any, km: Any,
                  max_late_min: float = 0.0, overtime_allowance_min: float = 0.0, fixed: dict[str, str] | None = None) -> dict[str, Any]:
    mn, kmm = np.asarray(minutes, dtype=float), np.asarray(km, dtype=float)
    D = len(depots)
    o_by = {o.id: o for o in orders}
    node_of = {o.id: D + i for i, o in enumerate(orders)}
    a_by = {a.id: a for a in agents}
    d_idx = {d.id: i for i, d in enumerate(depots)}
    issues: list[str] = []
    checks = 0

    def check(cond: bool, msg: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            issues.append(msg)

    # 1. every order exactly once (routed XOR unassigned), no strangers
    routed = [s["order_id"] for r in plan["routes"] for s in r["stops"]]
    unassigned = [u["order_id"] for u in plan["unassigned_orders"]]
    seen: dict[str, int] = {}
    for oid in routed + unassigned:
        seen[oid] = seen.get(oid, 0) + 1
    for o in orders:
        check(seen.get(o.id, 0) == 1, f"order {o.id} appears {seen.get(o.id, 0)} times (expected exactly 1)")
    check(set(seen) <= set(o_by), "plan references unknown orders")
    for u in plan["unassigned_orders"]:
        check(u.get("reason") in REASONS, f"unassigned {u['order_id']} has invalid reason {u.get('reason')!r}")
    used_agents: dict[str, int] = {}
    for r in plan["routes"]:
        used_agents[r["agent_id"]] = used_agents.get(r["agent_id"], 0) + 1
    for aid, n in used_agents.items():
        check(n == 1, f"agent {aid} has {n} routes (one route per agent per plan)")

    total_km = total_cost = 0.0
    for r in plan["routes"]:
        aid = r["agent_id"]
        a = a_by.get(aid)
        check(a is not None, f"unknown agent {aid}")
        if a is None:
            continue
        check(a.available, f"agent {aid} is unavailable")
        check(r["depot_id"] == a.depot_id and a.depot_id in d_idx, f"agent {aid} wrong depot")
        stops = r["stops"]
        check(len(stops) <= a.max_stops, f"agent {aid} exceeds max_stops")
        dep = d_idx.get(a.depot_id, 0)
        sf = a.speed_factor
        check(r["depart"] >= a.shift_start - TOL, f"agent {aid} departs before shift start")
        # load profile from first principles
        pos_of = {s["order_id"]: j for j, s in enumerate(stops)}
        carried = [o_by[s["order_id"]] for s in stops if o_by[s["order_id"]].kind == "DELIVERY" and not any(
            p.kind == "PICKUP" and p.paired_with == s["order_id"] for p in orders)]
        load = sum(o.units for o in carried); kg = sum(o.weight_kg for o in carried)
        check(load <= a.capacity_units and kg <= a.capacity_kg + 1e-6, f"agent {aid} initial load exceeds capacity")
        prev_node, ready = dep, r["depart"]
        brk = r.get("break")
        brk_end_after = brk["after_seq"] - 1 if brk else None
        last_service_end = r["depart"]
        for j, s in enumerate(stops):
            o = o_by[s["order_id"]]
            nd = node_of[o.id]
            check(o.requires <= a.allows, f"order {o.id} requires {sorted(o.requires)} not allowed on agent {aid}")
            if fixed and o.id in fixed:
                check(fixed[o.id] == aid, f"frozen order {o.id} must stay on agent {fixed[o.id]}")
            leg = mn[prev_node, nd] * sf
            check(np.isfinite(leg), f"unreachable leg to {o.id}")
            check(s["arrival"] + TOL >= ready + leg, f"agent {aid}: arrival at {o.id} earlier than travel allows")
            check(s["service_start"] + TOL >= s["arrival"] and s["service_start"] + TOL >= o.window_start, f"agent {aid}: service at {o.id} starts before arrival/window")
            check(s["service_start"] <= o.window_end + max_late_min + TOL, f"agent {aid}: {o.id} starts after window end + allowed lateness")
            check(abs(s["late_min"] - max(0.0, s["service_start"] - o.window_end)) <= TOL * 2, f"{o.id} late_min inconsistent")
            check(abs((s["service_end"] - s["service_start"]) - s["service_min"]) <= TOL and s["service_min"] >= 0, f"{o.id} service duration inconsistent")
            check(o.service_min is None or abs(s["service_min"] - o.service_min) <= TOL, f"{o.id} service time differs from the requested value")
            if o.kind == "PICKUP":
                load += o.units; kg += o.weight_kg
                if o.paired_with:
                    check(o.paired_with in pos_of and pos_of[o.paired_with] > j, f"precedence violated: pickup {o.id} must precede delivery {o.paired_with}")
            else:
                load -= o.units; kg -= o.weight_kg
            check(0 <= load <= a.capacity_units and -1e-6 <= kg <= a.capacity_kg + 1e-6, f"agent {aid} load out of range after {o.id}")
            check(s["load_after"] == load, f"{o.id} reported load_after inconsistent")
            total_km += kmm[prev_node, nd]
            prev_node, ready = nd, s["service_end"]
            last_service_end = ready
            if brk and brk_end_after == j:
                check(a.break_min > 0 and abs((brk["end"] - brk["start"]) - a.break_min) <= TOL, f"agent {aid} break length wrong")
                check(brk["start"] + TOL >= s["service_end"], f"agent {aid} break overlaps service")
                check(a.break_earliest - TOL <= brk["start"] <= a.break_latest + TOL, f"agent {aid} break outside allowed window")
                ready = brk["end"]
        if a.break_min > 0 and stops:
            required = last_service_end >= a.break_earliest - TOL
            check((brk is not None) or not required, f"agent {aid} requires a break but none scheduled")
        if brk and brk_end_after == len(stops) - 1:
            last_service_end = brk["end"]
        back = mn[prev_node, dep] * sf
        total_km += kmm[prev_node, dep]
        check(np.isfinite(back), f"agent {aid} cannot return to depot")
        end = (brk["end"] if brk and brk_end_after == len(stops) - 1 else ready) + back
        check(r["end"] + TOL >= end, f"agent {aid} reported end earlier than travel allows")
        check(r["end"] <= a.shift_end + overtime_allowance_min + TOL, f"agent {aid} ends after shift end")
        check(r["end"] - r["depart"] <= a.max_route_min + TOL, f"agent {aid} exceeds max route duration")
        total_cost += r["distance_km"] * a.cost_per_km + r["duration_min"] / 60.0 * a.cost_per_hour
    # reported aggregates must match recomputation from the matrix
    check(abs(plan["objectives"]["distance_km"] - total_km) <= 0.02 * max(1, len(plan["routes"])) + 0.01 * total_km, "reported distance does not match matrix recomputation")
    check(abs(plan["objectives"]["total_cost"] - total_cost) <= max(1.0, 0.01 * total_cost), "reported cost inconsistent with route costs")
    return {"passed": not issues, "checks": checks, "issues": issues[:50], "validator_version": VALIDATOR_VERSION}
