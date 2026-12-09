"""Turn a solver result into a client-facing plan dict with explicit schedule events and unassigned reasons."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from vyoma.optimization.model import Instance, RouteEval, plan_metrics
from vyoma.optimization.solver import SolverResult

UNASSIGNED_CODES = {"NO_CAPACITY", "NO_AVAILABLE_AGENT", "IMPOSSIBLE_TIME_WINDOW", "UNREACHABLE_LOCATION", "VEHICLE_INCOMPATIBLE", "SOLVER_LIMIT"}


def hhmm(m: float) -> str:
    m = int(round(m))
    return f"{m // 60:02d}:{m % 60:02d}"


def _relaxation(inst: Instance, i: int, reason: str) -> dict[str, Any]:
    """Human-reviewed suggestion; NEVER applied automatically (spec 9.6)."""
    o = inst.orders[i]
    if reason == "IMPOSSIBLE_TIME_WINDOW" and inst.agents:
        best = None
        for a in inst.agents:
            dep = inst.depot_idx[a.depot_id]
            go = inst.min[dep][inst.node[i]] * a.speed_factor
            if go == float("inf"):
                continue
            earliest = a.shift_start + go
            best = earliest if best is None else min(best, earliest)
        if best is not None:
            return {"suggestion": "LATER_SLOT", "detail": f"earliest possible service start is about {hhmm(max(best, o.window_start))}; window ends {hhmm(o.window_end)}"}
    if reason == "NO_CAPACITY":
        return {"suggestion": "ADD_AGENT_OR_LATER_SLOT", "detail": "fleet capacity/time is exhausted; add an agent, extend a shift or move the order to a later slot"}
    if reason == "VEHICLE_INCOMPATIBLE":
        return {"suggestion": "ADD_COMPATIBLE_VEHICLE", "detail": f"no available agent supports {sorted(o.requires)}"}
    if reason == "NO_AVAILABLE_AGENT":
        return {"suggestion": "ADD_AGENT", "detail": "no available agent can serve this order"}
    if reason == "UNREACHABLE_LOCATION":
        return {"suggestion": "CHECK_ADDRESS_OR_ROAD_GRAPH", "detail": "no road path from the depot; verify coordinates or graph coverage"}
    return {"suggestion": "INCREASE_TIME_LIMIT_OR_REVIEW_MANUALLY", "detail": "not placed within the solver budget"}


def build_plan(inst: Instance, res: SolverResult, include_geojson: bool = True) -> dict[str, Any]:
    routes_out: list[dict[str, Any]] = []
    for k, seq in enumerate(res.routes):
        ev: RouteEval = res.evals[k]
        if not seq:
            continue
        a = inst.agents[k]
        dep = inst.depot_idx[a.depot_id]
        load = sum(inst.orders[i].units for i in seq if inst.orders[i].kind == "DELIVERY" and i not in inst.pair_pickup)
        prev, ready = dep, ev.depart
        stops, pts = [], [(inst.depots[dep].lat, inst.depots[dep].lng)]
        brk = None
        for j, i in enumerate(seq):
            o = inst.orders[i]
            arrival = ready + inst.min[prev][inst.node[i]] * a.speed_factor
            start = ev.starts[j]
            end = start + inst.service[i]
            load += o.units if o.kind == "PICKUP" else -o.units
            stops.append({"seq": j + 1, "order_id": o.id, "kind": o.kind, "lat": o.lat, "lng": o.lng, "arrival": round(arrival, 2), "service_start": round(start, 2),
                          "service_end": round(end, 2), "window_start": o.window_start, "window_end": o.window_end,
                          "late_min": round(max(0.0, start - o.window_end), 2), "wait_min": round(max(0.0, start - arrival), 2),
                          "service_min": round(inst.service[i], 2), "load_after": load, "arrival_hhmm": hhmm(arrival), "start_hhmm": hhmm(start)})
            pts.append((o.lat, o.lng))
            prev, ready = inst.node[i], end
            if ev.break_start is not None and ev.break_after == j:
                brk = {"after_seq": j + 1, "start": round(ev.break_start, 2), "end": round(ev.break_start + a.break_min, 2)}
                ready = ev.break_start + a.break_min
        pts.append(pts[0])
        route = {"agent_id": a.id, "depot_id": a.depot_id, "depart": round(ev.depart, 2), "end": round(ev.end, 2), "depart_hhmm": hhmm(ev.depart), "end_hhmm": hhmm(ev.end),
                 "distance_km": round(ev.km, 3), "duration_min": round(ev.duration, 2), "cost": round(ev.cost, 2), "utilization": round(ev.util, 4),
                 "break": brk, "stops": stops}
        if include_geojson:
            route["geojson"] = {"type": "Feature", "properties": {"agent_id": a.id, "geometry_note": "straight segments between stops, not road geometry"},
                                "geometry": {"type": "LineString", "coordinates": [[p[1], p[0]] for p in pts]}}
        routes_out.append(route)
    unassigned = []
    for i in sorted(res.unassigned):
        reason = inst.reasons.get(i) or ("SOLVER_LIMIT" if res.stop_reason == "time_limit" else "NO_CAPACITY")
        unassigned.append({"order_id": inst.orders[i].id, "reason": reason, "priority": inst.orders[i].priority, **_relaxation(inst, i, reason)})
    metrics = plan_metrics(inst, res.routes, res.evals, res.unassigned)
    plan = {
        "status": res.status,
        "solver": {"name": "VYOMA-native-LNS" if res.engine == "native" else res.engine, "engine": res.engine, "status": res.status, "runtime_ms": round(res.runtime_s * 1000, 1),
                   "iterations": res.iterations, "stop_reason": res.stop_reason, "seed": inst.cfg.seed, "time_limit_s": inst.cfg.time_limit_s,
                   "objective_value": round(res.objective, 3), "notes": res.notes},
        "objectives": metrics, "routes": routes_out, "unassigned_orders": unassigned,
        "matrix": inst.tm.meta(),
        "config": {"max_late_min": inst.cfg.max_late_min, "overtime_allowance_min": inst.cfg.overtime_allowance_min,
                   "weights": inst.cfg.weights.__dict__, "slack_buffer_min": inst.cfg.slack_buffer_min},
        "limitations": list(inst.tm.limitations) + ["windows constrain service start", "service times may be defaults when no model/override was supplied"],
    }
    plan["plan_hash"] = hashlib.sha256(json.dumps([[r["agent_id"], [s["order_id"] for s in r["stops"]]] for r in routes_out], sort_keys=True).encode()).hexdigest()[:16]
    return plan
