"""Typed optimisation instance, route scheduler and objective (spec 9).

Conventions (documented assumptions, also in docs/ARCHITECTURE.md):

* Time is minutes since local midnight of the plan day.
* A time window constrains the *service start*: ``window_start <= start <= window_end (+ max_late_min)``.
  A start before ``window_start`` means the agent waits.
* The agent leaves the depot as late as possible without causing waiting at the first stop
  (but never before ``shift_start``); active duration is measured from that departure.
* A required break (if ``break_min > 0``) is taken at a stop boundary: at the first boundary where the
  clock is >= ``break_earliest``, or earlier (idling until ``break_earliest``) when waiting would push the next boundary past
  ``break_latest``. A route that finishes its last service before ``break_earliest`` needs no break.
* Delivery load leaves the depot; pickups add load; a pickup paired with a delivery (``paired_with``) must precede
  it on the same route and its load is carried to that delivery.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from vyoma.core.errors import VyomaError
from vyoma.data.schemas import Agent, Depot, Order
from vyoma.geospatial.matrix import TravelMatrix

EPS = 1e-9
PRIORITY_PENALTY_MULT = {1: 2.0, 2: 1.0, 3: 0.6}


def default_service_minutes(o: Order) -> float:
    """Fallback service time (ASSUMPTION, mirrors legacy SIE base values): 5 min + 1/unit (<=6) + COD 3 + fragile 1."""
    return 5.0 + min(o.units, 6) * 1.0 + (3.0 if o.cod else 0.0) + (1.0 if o.fragile else 0.0)


@dataclass(frozen=True)
class Weights:
    cost: float = 1.0
    late: float = 0.0  # per minute of lateness (rupee-equivalent); only meaningful with max_late_min > 0
    balance: float = 0.0  # multiplies std-dev of utilisation x balance_scale
    slack: float = 0.0  # penalty per minute of window slack below slack_buffer
    unassigned_penalty: float = 2000.0  # rupee-equivalent per unassigned order (x priority multiplier)


@dataclass(frozen=True)
class SolverConfig:
    time_limit_s: float = 10.0
    seed: int = 2026
    max_late_min: float = 0.0
    overtime_allowance_min: float = 0.0
    weights: Weights = Weights()
    slack_buffer_min: float = 10.0
    balance_scale: float = 3000.0
    stall_iterations: int = 150
    max_iterations: int = 20_000
    engine: str = "native"  # native | ortools


class Instance:
    """Immutable problem data with list-of-lists matrices for fast scalar access in pure Python."""

    def __init__(self, orders: list[Order], agents: list[Agent], depots: list[Depot], tm: TravelMatrix, cfg: SolverConfig,
                 service_override: dict[str, float] | None = None, fixed: dict[str, str] | None = None) -> None:
        if len(tm.minutes) != len(depots) + len(orders):
            raise VyomaError("INVALID_INPUT", "matrix size does not match depots + orders")
        self.orders, self.depots, self.cfg, self.tm = orders, depots, cfg, tm
        self.agents = [a for a in agents if a.available]
        self.unavailable_agents = [a for a in agents if not a.available]
        D = len(depots)
        self.D = D
        self.depot_idx = {d.id: i for i, d in enumerate(depots)}
        for a in self.agents:
            if a.depot_id not in self.depot_idx:
                raise VyomaError("INVALID_INPUT", f"agent {a.id} references unknown depot {a.depot_id}")
        self.min = np.asarray(tm.minutes, dtype=float).tolist()
        self.km = np.asarray(tm.km, dtype=float).tolist()
        self.node = [D + i for i in range(len(orders))]
        ov = service_override or {}
        self.service = [float(ov.get(o.id, o.service_min if o.service_min is not None else default_service_minutes(o))) for o in orders]
        self.oid = {o.id: i for i, o in enumerate(orders)}
        self.agent_idx = {a.id: i for i, a in enumerate(self.agents)}
        # pickup/delivery pairs
        self.pair_delivery: dict[int, int] = {}
        self.pair_pickup: dict[int, int] = {}
        for i, o in enumerate(orders):
            if o.kind == "PICKUP" and o.paired_with:
                j = self.oid.get(o.paired_with)
                if j is None or orders[j].kind != "DELIVERY":
                    raise VyomaError("INVALID_INPUT", f"pickup {o.id} must be paired with an existing DELIVERY order")
                if orders[j].units != o.units:
                    raise VyomaError("INVALID_INPUT", f"paired orders {o.id}/{o.paired_with} must carry the same units")
                if j in self.pair_pickup:
                    raise VyomaError("INVALID_INPUT", f"delivery {o.paired_with} has more than one pickup")
                self.pair_delivery[i] = j
                self.pair_pickup[j] = i
        self.fixed = {self.oid[k]: v for k, v in (fixed or {}).items() if k in self.oid}
        # solver "units": single orders or (pickup, delivery) pairs
        self.units: list[tuple[int, ...]] = []
        self.unit_of: dict[int, int] = {}
        for i in range(len(orders)):
            if i in self.pair_pickup:
                continue
            u = (i, self.pair_delivery[i]) if i in self.pair_delivery else (i,)
            for m in u:
                self.unit_of[m] = len(self.units)
            self.units.append(u)
        # agents with identical parameters are interchangeable while their routes are empty (symmetry breaking)
        self.sig = [(a.shift_start, a.shift_end, a.capacity_units, a.capacity_kg, a.max_stops, a.max_route_min, a.allows, a.depot_id, a.break_min, a.break_earliest, a.break_latest,
                     a.cost_per_km, a.cost_per_hour, a.speed_factor) for a in self.agents]
        self.eligible, self.reasons = self._static_eligibility()

    # ------------------------------------------------------------------ static pre-check (spec 9.4 step 2)
    def _static_eligibility(self) -> tuple[list[list[int]], dict[int, str]]:
        elig: list[list[int]] = [[] for _ in self.orders]
        reasons: dict[int, str] = {}
        for i, o in enumerate(self.orders):
            causes: set[str] = set()
            if not self.agents:
                reasons[i] = "NO_AVAILABLE_AGENT"
                continue
            cand = range(len(self.agents))
            if i in self.fixed:
                fa = self.agent_idx.get(self.fixed[i])
                if fa is None:
                    reasons[i] = "NO_AVAILABLE_AGENT"
                    continue
                cand = [fa]
            for k in cand:
                a = self.agents[k]
                dep = self.depot_idx[a.depot_id]
                if not o.requires <= a.allows:
                    causes.add("VEHICLE_INCOMPATIBLE"); continue
                if o.units > a.capacity_units or o.weight_kg > a.capacity_kg:
                    causes.add("NO_CAPACITY"); continue
                go, back = self.min[dep][self.node[i]], self.min[self.node[i]][dep]
                if not (np.isfinite(go) and np.isfinite(back)):
                    causes.add("UNREACHABLE_LOCATION"); continue
                sf = a.speed_factor
                start = max(a.shift_start + go * sf, o.window_start)
                if start > o.window_end + self.cfg.max_late_min + EPS or start + self.service[i] + back * sf > a.shift_end + self.cfg.overtime_allowance_min + EPS \
                        or (start + self.service[i] + back * sf - a.shift_start) > a.max_route_min + EPS:
                    causes.add("IMPOSSIBLE_TIME_WINDOW"); continue
                if a.max_stops < 1:
                    causes.add("NO_CAPACITY"); continue
                elig[i].append(k)
            if not elig[i]:
                for code in ("UNREACHABLE_LOCATION", "VEHICLE_INCOMPATIBLE", "IMPOSSIBLE_TIME_WINDOW", "NO_CAPACITY"):
                    if code in causes:
                        reasons[i] = code
                        break
        # a pair needs both halves servable by a common agent
        for p, d in self.pair_delivery.items():
            common = sorted(set(elig[p]) & set(elig[d]))
            if not common:
                for m in (p, d):
                    elig[m] = []
                    reasons.setdefault(m, "VEHICLE_INCOMPATIBLE" if not (elig[p] or elig[d]) else "IMPOSSIBLE_TIME_WINDOW")
            else:
                elig[p], elig[d] = common, common
        return elig, reasons


@dataclass(frozen=True)
class RouteEval:
    ok: bool
    km: float = 0.0
    cost: float = 0.0
    depart: float = 0.0
    end: float = 0.0
    duration: float = 0.0
    late_min: float = 0.0
    late_orders: int = 0
    slack_deficit: float = 0.0
    min_slack: float = 1e9
    wait: float = 0.0
    util: float = 0.0
    break_start: float | None = None
    break_after: int = -1
    starts: tuple[float, ...] = ()  # service start per stop (after the first-stop wait shift)


EMPTY_EVAL = RouteEval(ok=True)
INFEASIBLE = RouteEval(ok=False)


def simulate_route(inst: Instance, k: int, seq: list[int]) -> RouteEval:
    """Forward-simulate agent ``k`` serving ``seq``; returns INFEASIBLE if any hard constraint breaks."""
    if not seq:
        return EMPTY_EVAL
    a = inst.agents[k]
    if len(seq) > a.max_stops:
        return INFEASIBLE
    cfg, mn, km, node, orders = inst.cfg, inst.min, inst.km, inst.node, inst.orders
    sf = a.speed_factor
    dep = inst.depot_idx[a.depot_id]
    # initial load: unpaired deliveries leave the depot
    load = sum(orders[i].units for i in seq if orders[i].kind == "DELIVERY" and i not in inst.pair_pickup)
    kg = sum(orders[i].weight_kg for i in seq if orders[i].kind == "DELIVERY" and i not in inst.pair_pickup)
    if load > a.capacity_units or kg > a.capacity_kg + EPS:
        return INFEASIBLE
    seen_pickups: set[int] = set()
    t, prev, dist = float(a.shift_start), dep, 0.0
    late_min, late_orders, slack_def, min_slack, brk_start, brk_pos = 0.0, 0, 0.0, 1e9, None, -1
    break_taken = a.break_min == 0
    starts: list[float] = []
    first_wait = 0.0
    for pos, i in enumerate(seq):
        o, nd = orders[i], node[i]
        if o.kind == "DELIVERY" and i in inst.pair_pickup and inst.pair_pickup[i] not in seen_pickups:
            return INFEASIBLE  # precedence violated
        if not o.requires <= a.allows:
            return INFEASIBLE
        leg = mn[prev][nd] * sf
        if leg == float("inf"):
            return INFEASIBLE
        if not break_taken and pos > 0:
            arr = t + leg
            fin = max(arr, o.window_start) + inst.service[i]
            if t >= a.break_earliest - EPS or fin > a.break_latest + EPS:
                b0 = max(t, float(a.break_earliest))
                if b0 > a.break_latest + EPS:
                    return INFEASIBLE
                brk_start, brk_pos, t, break_taken = b0, pos - 1, b0 + a.break_min, True
        arr = t + leg
        s = max(arr, float(o.window_start))
        if pos == 0:
            first_wait = max(0.0, o.window_start - arr)
        if s > o.window_end + cfg.max_late_min + EPS:
            return INFEASIBLE
        lateness = max(0.0, s - o.window_end)
        if lateness > EPS:
            late_min += lateness; late_orders += 1
        slack = o.window_end - s
        min_slack = min(min_slack, slack)
        slack_def += max(0.0, cfg.slack_buffer_min - slack)
        # load bookkeeping
        if o.kind == "PICKUP":
            load += o.units; kg += o.weight_kg
            if i in inst.pair_delivery:
                seen_pickups.add(i)
            if load > a.capacity_units or kg > a.capacity_kg + EPS:
                return INFEASIBLE
        else:
            load -= o.units; kg -= o.weight_kg
        dist += km[prev][nd]
        starts.append(s)
        t = s + inst.service[i]
        prev = nd
    if not break_taken and t >= a.break_earliest - EPS:
        b0 = max(t, float(a.break_earliest))
        if b0 > a.break_latest + EPS:
            return INFEASIBLE
        brk_start, brk_pos, t = b0, len(seq) - 1, b0 + a.break_min
    back = mn[prev][dep] * sf
    if back == float("inf"):
        return INFEASIBLE
    dist += km[prev][dep]
    end = t + back
    if end > a.shift_end + cfg.overtime_allowance_min + EPS:
        return INFEASIBLE
    depart = a.shift_start + first_wait
    duration = end - depart
    if duration > a.max_route_min + EPS:
        return INFEASIBLE
    # leave-late shift: first_wait is absorbed at the depot, so every service start is unchanged
    min_slack = min(min_slack, a.shift_end + cfg.overtime_allowance_min - end)
    cost = dist * a.cost_per_km + duration / 60.0 * a.cost_per_hour
    util = duration / max(1.0, a.shift_end - a.shift_start)
    return RouteEval(True, dist, cost, depart, end, duration, late_min, late_orders, slack_def, min_slack, first_wait, util, brk_start, brk_pos, tuple(starts))


# ------------------------------------------------------------------ objective
def route_objective(inst: Instance, ev: RouteEval) -> float:
    w = inst.cfg.weights
    return w.cost * ev.cost + w.late * ev.late_min + w.slack * ev.slack_deficit


def unassigned_penalty(inst: Instance, i: int) -> float:
    return inst.cfg.weights.unassigned_penalty * PRIORITY_PENALTY_MULT.get(inst.orders[i].priority, 1.0)


def balance_term(inst: Instance, utils: list[float]) -> float:
    w = inst.cfg.weights.balance
    if w <= 0 or len(utils) < 2:
        return 0.0
    return w * inst.cfg.balance_scale * float(np.std(utils))


def total_objective(inst: Instance, evals: list[RouteEval], unassigned: set[int]) -> float:
    return (sum(route_objective(inst, e) for e in evals if e.ok) + sum(unassigned_penalty(inst, i) for i in unassigned)
            + balance_term(inst, [e.util for e in evals]))


def plan_metrics(inst: Instance, routes: list[list[int]], evals: list[RouteEval], unassigned: set[int]) -> dict[str, Any]:
    used = [e for e in evals if e.ok and e.duration > 0]
    utils = [e.util for e in evals]
    return {
        "total_cost": round(sum(e.cost for e in used), 2), "distance_km": round(sum(e.km for e in used), 3),
        "active_minutes": round(sum(e.duration for e in used), 1), "late_orders": int(sum(e.late_orders for e in used)),
        "late_minutes": round(sum(e.late_min for e in used), 1), "unassigned_orders": len(unassigned),
        "unassigned_priority_weighted": round(sum(unassigned_penalty(inst, i) / inst.cfg.weights.unassigned_penalty for i in unassigned), 2),
        "agents_used": len(used), "utilization_std": round(float(np.std(utils)) if len(utils) > 1 else 0.0, 4),
        "utilization_max": round(max(utils), 4) if utils else 0.0,
        "slack_deficit_min": round(sum(e.slack_deficit for e in used), 1),
        "orders_assigned": int(sum(len(r) for r in routes)),
    }
