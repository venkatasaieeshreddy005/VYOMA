"""Discrete-event digital twin of a simplified last-mile day (spec 11).

This is an EXPERIMENTAL MODEL, not a replica of any courier company. Assumptions (also in docs/ARCHITECTURE.md):
* Orders are released to the dispatcher before their window (lead 60-240 min, never before 06:00).
* Idle agents pull the next order by earliest-deadline-first with a travel tie-break (a reactive policy,
  not the batch optimiser). Capacity, shifts, breakdowns, depot closure and reloads are modelled.
* Travel and service times are mean-preserving lognormal around the matrix / service means (sigma configurable).
* An order unserved when the day ends, or whose window expired by more than ``abandon_after_min``, counts as a miss.
The engine is a ~40-line heap scheduler (no SimPy dependency; see ADR-003). Results are SIMULATION_ESTIMATE only.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, replace
from typing import Any, Callable

import numpy as np
from scipy import stats

from vyoma.core.errors import VyomaError
from vyoma.optimization.model import Instance

DAY_START = 6 * 60


class Scheduler:
    """Minimal discrete-event core: a time-ordered heap of callbacks (stable for equal times)."""

    def __init__(self) -> None:
        self.now, self._q, self._n = 0.0, [], 0

    def at(self, t: float, fn: Callable[..., None], *args: Any) -> None:
        if t < self.now - 1e-9:
            raise ValueError("cannot schedule in the past")
        self._n += 1
        heapq.heappush(self._q, (t, self._n, fn, args))

    def run(self, until: float) -> None:
        while self._q and self._q[0][0] <= until:
            t, _, fn, args = heapq.heappop(self._q)
            self.now = t
            fn(*args)


@dataclass(frozen=True)
class Scenario:
    name: str = "baseline"
    demand_multiplier: float = 1.0
    travel_multiplier: float = 1.0
    absent_agent_fraction: float = 0.0
    extra_agents: int = 0
    fleet_reduction: int = 0
    window_shift_min: int = 0
    breakdown_prob: float = 0.0
    breakdown_duration_min: float = 60.0
    depot_closed: tuple[float, float] | None = None
    travel_sigma: float = 0.20
    service_sigma: float = 0.20
    reload_min: float = 10.0
    abandon_after_min: float = 60.0
    horizon_min: float = 24 * 60

    def validate(self) -> None:
        if self.demand_multiplier < 0 or self.travel_multiplier <= 0 or not 0 <= self.absent_agent_fraction <= 1 or self.extra_agents < 0 or self.fleet_reduction < 0:
            raise VyomaError("INVALID_INPUT", "invalid scenario parameters")
        if self.horizon_min < 8 * 60:
            raise VyomaError("INVALID_INPUT", "scenario horizon too short (< 8 h)")
        if self.travel_sigma < 0 or self.service_sigma < 0 or not (0 <= self.breakdown_prob <= 1):
            raise VyomaError("INVALID_INPUT", "invalid noise or breakdown parameters")


@dataclass
class _Ord:
    oid: str; node: int; ws: float; we: float; units: int; requires: frozenset; service: float; release: float
    done: bool = False; expired: bool = False


@dataclass
class _Ag:
    a: Any; node: int; free_at: float; load: int; busy: float = 0.0; km: float = 0.0; down_until: float = 0.0; idle: bool = True; served: int = 0
    pending_breakdown: float | None = None; finished: bool = False; started: bool = False


def _run_once(inst: Instance, sc: Scenario, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    mn, km = inst.min, inst.km
    mean_fix = lambda s: -s * s / 2.0  # noqa: E731 - mean-preserving lognormal location
    # ---- build orders
    base = [(i, o) for i, o in enumerate(inst.orders) if o.kind == "DELIVERY"]
    picks: list[tuple[int, Any]] = []
    m = sc.demand_multiplier
    for i, o in base:
        n_copies = int(math.floor(m)) + (1 if rng.random() < (m - math.floor(m)) else 0)
        picks += [(i, o)] * n_copies
    orders: list[_Ord] = []
    for k, (i, o) in enumerate(picks):
        ws, we = o.window_start + sc.window_shift_min, o.window_end + sc.window_shift_min
        rel = max(DAY_START, ws - float(rng.uniform(60, 240)))
        orders.append(_Ord(f"{o.id}#{k}" if m != 1 else o.id, inst.node[i], ws, we, o.units, o.requires, inst.service[i], rel))
    # ---- fleet
    agents = list(inst.agents)
    if sc.fleet_reduction:
        agents = agents[: max(0, len(agents) - sc.fleet_reduction)]
    if sc.absent_agent_fraction > 0 and agents:
        n_abs = int(round(sc.absent_agent_fraction * len(agents)))
        gone = set(rng.choice(len(agents), n_abs, replace=False).tolist()) if n_abs else set()
        agents = [a for j, a in enumerate(agents) if j not in gone]
    if sc.extra_agents and inst.agents:
        agents += [replace(inst.agents[0], id=f"X{j + 1}") for j in range(sc.extra_agents)]
    sim = Scheduler()
    pool: list[_Ord] = []
    st = [_Ag(a, inst.depot_idx[a.depot_id], float(a.shift_start), a.capacity_units) for a in agents]
    closed = sc.depot_closed
    log = {"late_min": [], "wait_min": [], "on_time": 0, "completed": 0}

    def depot_open_at(t: float) -> float:
        return closed[1] if closed and closed[0] <= t < closed[1] else t

    def travel(a: _Ag, x: int, y: int) -> float:
        t = mn[x][y] * a.a.speed_factor * sc.travel_multiplier
        return t * float(rng.lognormal(mean_fix(sc.travel_sigma), sc.travel_sigma)) if sc.travel_sigma > 0 else t

    def wake(a: _Ag) -> None:
        if a.idle and not a.finished:
            sim.at(max(sim.now, a.free_at), dispatch, a)

    def release(o: _Ord) -> None:
        pool.append(o)
        for a in st:
            wake(a)

    def dispatch(a: _Ag) -> None:
        now = sim.now
        if not a.idle or a.finished:
            return
        if now < a.free_at - 1e-9:
            sim.at(a.free_at, dispatch, a); return
        ag = a.a
        if not a.started:
            a.started = True
            reopen = depot_open_at(now)
            if reopen > now:
                a.free_at = reopen; sim.at(reopen, dispatch, a); return
        if a.pending_breakdown is not None and now >= a.pending_breakdown:
            a.down_until = now + sc.breakdown_duration_min; a.pending_breakdown = None
        if now < a.down_until:
            a.free_at = a.down_until; sim.at(a.down_until, dispatch, a); return
        for o in [o for o in pool if now > o.we + sc.abandon_after_min and not o.done]:
            o.expired = True; pool.remove(o)
        best, best_key = None, None
        for o in pool:
            if not o.requires <= ag.allows or o.units > ag.capacity_units:
                continue
            reload_needed = o.units > a.load
            t0 = now
            if reload_needed:
                t0 = depot_open_at(now + mn[a.node][inst.depot_idx[ag.depot_id]] * ag.speed_factor * sc.travel_multiplier) + sc.reload_min
                trav = mn[inst.depot_idx[ag.depot_id]][o.node] * ag.speed_factor * sc.travel_multiplier
            else:
                trav = mn[a.node][o.node] * ag.speed_factor * sc.travel_multiplier
            start = max(t0 + trav, o.ws)
            home = mn[o.node][inst.depot_idx[ag.depot_id]] * ag.speed_factor * sc.travel_multiplier
            if start + o.service + home > ag.shift_end + 1e-9 or start > o.we + sc.abandon_after_min:
                continue
            key = (o.we + 0.5 * trav, o.oid)
            if best_key is None or key < best_key:
                best, best_key = o, key
        if best is None:
            future = [o.release for o in orders if o.release > now and not o.done]
            if future or any(not o.done and o.release <= now for o in pool):
                a.idle = True  # wait for the next release
                return
            go_home(a)
            return
        a.idle = False
        o = best
        pool.remove(o)
        dep = inst.depot_idx[ag.depot_id]
        t = now
        if o.units > a.load:  # return to depot, reload
            leg = travel(a, a.node, dep); a.km += km[a.node][dep]; a.busy += leg; t = depot_open_at(t + leg) + sc.reload_min; a.node, a.load = dep, ag.capacity_units
        leg = travel(a, a.node, o.node)
        a.km += km[a.node][o.node]
        arrive = t + leg
        start = max(arrive, o.ws)
        svc = o.service * float(rng.lognormal(mean_fix(sc.service_sigma), sc.service_sigma)) if sc.service_sigma > 0 else o.service
        end = start + svc
        a.busy += leg + svc
        a.node, a.load, a.free_at, a.served = o.node, a.load - o.units, end, a.served + 1
        sim.at(end, complete, a, o, start)

    def complete(a: _Ag, o: _Ord, start: float) -> None:
        o.done = True
        log["completed"] += 1
        late = max(0.0, start - o.we)
        log["late_min"].append(late)
        log["on_time"] += late <= 1e-9
        a.idle = True
        dispatch(a)

    def go_home(a: _Ag) -> None:
        dep = inst.depot_idx[a.a.depot_id]
        if a.node != dep:
            leg = mn[a.node][dep] * a.a.speed_factor * sc.travel_multiplier
            a.km += km[a.node][dep]; a.busy += leg; a.node = dep
        a.finished = True

    def wake_breakdown(a: _Ag) -> None:
        if a.idle:
            sim.at(sim.now, dispatch, a)

    for o in orders:
        sim.at(o.release, release, o)
    for a in st:
        sim.at(float(a.a.shift_start), dispatch, a)
        if sc.breakdown_prob > 0 and rng.random() < sc.breakdown_prob:
            a.pending_breakdown = float(rng.uniform(a.a.shift_start + 60, max(a.a.shift_start + 61, a.a.shift_end - 60)))
            sim.at(a.pending_breakdown, wake_breakdown, a)

    sim.run(sc.horizon_min)
    for a in st:
        if not a.finished and a.node != inst.depot_idx[a.a.depot_id]:
            go_home(a)
    total = len(orders)
    done = log["completed"]
    cost = sum(a.km * a.a.cost_per_km + a.busy / 60.0 * a.a.cost_per_hour for a in st)
    avail = sum(max(1.0, a.a.shift_end - a.a.shift_start) for a in st)
    return {"orders_total": total, "completed": done, "unserved": total - done, "on_time": int(log["on_time"]),
            "on_time_rate_completed": (log["on_time"] / done) if done else 0.0, "sla_rate_all_orders": (log["on_time"] / total) if total else 1.0,
            "mean_lateness_min": float(np.mean(log["late_min"])) if log["late_min"] else 0.0, "agent_utilization": (sum(a.busy for a in st) / avail) if avail else 0.0,
            "distance_km": float(sum(a.km for a in st)), "estimated_cost": float(cost), "agents": len(st)}


METRICS = ["orders_total", "completed", "unserved", "on_time_rate_completed", "sla_rate_all_orders", "mean_lateness_min", "agent_utilization", "distance_km", "estimated_cost"]


def ci95(x: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), float(x.mean()), float(x.mean())
    se = x.std(ddof=1) / math.sqrt(len(x))
    h = float(stats.t.ppf(0.975, len(x) - 1) * se)
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def monte_carlo(inst: Instance, sc: Scenario, runs: int = 100, seed: int = 2026) -> dict[str, Any]:
    sc.validate()
    if runs < 2 or runs > 5000:
        raise VyomaError("INVALID_INPUT", "runs must be between 2 and 5000")
    results = [_run_once(inst, sc, seed + r) for r in range(runs)]
    summary = {}
    for k in METRICS:
        mean, lo, hi = ci95(np.array([r[k] for r in results]))
        summary[k] = {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    return {"evidence": "SIMULATION_ESTIMATE", "scenario": sc.__dict__, "runs": runs, "seed": seed, "metrics": summary, "assumptions": assumptions(sc)}


def compare(inst: Instance, baseline: Scenario, intervention: Scenario, runs: int = 100, seed: int = 2026) -> dict[str, Any]:
    """Paired comparison with common random seeds (variance reduction). Delta = intervention - baseline."""
    baseline.validate(); intervention.validate()
    b = [_run_once(inst, baseline, seed + r) for r in range(runs)]
    i = [_run_once(inst, intervention, seed + r) for r in range(runs)]
    out = {}
    for k in METRICS:
        d = np.array([y[k] - x[k] for x, y in zip(b, i)])
        mean, lo, hi = ci95(d)
        out[k] = {"baseline": round(float(np.mean([x[k] for x in b])), 4), "intervention": round(float(np.mean([y[k] for y in i])), 4),
                  "delta": round(mean, 4), "delta_ci95": [round(lo, 4), round(hi, 4)], "ci_excludes_zero": bool(lo > 0 or hi < 0)}
    return {"evidence": "SIMULATION_ESTIMATE", "baseline": baseline.__dict__, "intervention": intervention.__dict__, "runs": runs, "seed": seed, "metrics": out,
            "assumptions": assumptions(intervention), "disclaimer": "A simulated improvement is NOT proof of real-world causal impact."}


def assumptions(sc: Scenario) -> list[str]:
    return ["reactive EDF dispatch policy (not the batch optimiser)", f"lognormal travel noise sigma={sc.travel_sigma}, service noise sigma={sc.service_sigma}",
            "orders released 60-240 min before their window", f"orders abandoned {sc.abandon_after_min:.0f} min after window end",
            "spike orders are co-located with their originals", "no live traffic, weather or customer behaviour model", "not calibrated to any real operator"]
