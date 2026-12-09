"""Routing benchmark: native solver vs baselines on seeded SYNTHETIC instances, plus measured optimality gap vs exact enumeration.

Everything here is MEASURED on synthetic instances with the straight-line x 1.35 matrix. It says nothing about real road networks."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from vyoma.data.regions import HYDERABAD
from vyoma.data.schemas import Depot, parse_agents, parse_orders
from vyoma.geospatial.matrix import HaversineProvider
from vyoma.models.metrics import paired_bootstrap_diff
from vyoma.optimization.analysis import baseline_greedy_insertion, baseline_zone_first_fit
from vyoma.optimization.model import Instance, SolverConfig, plan_metrics
from vyoma.optimization.solver import solve_exact, solve_native


def make_instance(n: int, m: int, seed: int, cfg: SolverConfig) -> Instance:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        z = rng.choice(HYDERABAD.zones)
        rows.append({"id": f"O{i}", "lat": z[2] + rng.uniform(-.012, .012), "lng": z[3] + rng.uniform(-.012, .012), "window": rng.choice(["W1", "W2", "W3", "W4"]), "units": rng.choice([1, 1, 2, 3]),
                     "zone": z[0], "priority": rng.choice([1, 2, 2, 3])})
    orders = parse_orders(rows, HYDERABAD).valid
    agents = parse_agents([{"id": f"A{j}", "shift": ["09:00", "21:00"], "capacity_units": 30, "max_stops": 25, "break_min": 30, "break_earliest": 780, "break_latest": 930} for j in range(m)]).valid
    dep = [Depot("D1", *HYDERABAD.depot)]
    pts = [(d.lat, d.lng) for d in dep] + [(o.lat, o.lng) for o in orders]
    return Instance(orders, agents, dep, HaversineProvider().matrix(pts), cfg)


def run_benchmark(out_dir: Path, sizes: list[int], seeds: int = 5, time_limit_s: float = 5.0) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in sizes:
        m = max(2, n // 12 + 1)
        for s in range(seeds):
            cfg = SolverConfig(time_limit_s=time_limit_s, seed=s, max_iterations=2000, stall_iterations=250)
            inst = make_instance(n, m, 1000 + s, cfg)
            rec: dict[str, Any] = {"n": n, "agents": m, "seed": s}
            for name, fn in (("zone_first_fit", baseline_zone_first_fit), ("greedy_insertion", baseline_greedy_insertion), ("vyoma_native", solve_native)):
                t0 = time.perf_counter(); r = fn(inst); dt = time.perf_counter() - t0
                met = plan_metrics(inst, r.routes, r.evals, r.unassigned)
                rec[name] = {"objective": round(r.objective, 2), "cost": met["total_cost"], "km": met["distance_km"], "unassigned": met["unassigned_orders"], "seconds": round(dt, 2), "status": r.status}
            rows.append(rec)
    agg: dict[str, Any] = {}
    for base in ("zone_first_fit", "greedy_insertion"):
        a = np.array([r["vyoma_native"]["objective"] for r in rows]); b = np.array([r[base]["objective"] for r in rows])
        agg[f"objective_vs_{base}"] = {**paired_bootstrap_diff(a, b, 1000, 1), "relative_change_mean": float(np.mean((a - b) / b))}
        agg[f"unassigned_total_{base}"] = int(sum(r[base]["unassigned"] for r in rows))
    agg["unassigned_total_vyoma_native"] = int(sum(r["vyoma_native"]["unassigned"] for r in rows))
    gaps = []
    for s in range(20):
        inst = make_instance(6, 2, 5000 + s, SolverConfig(time_limit_s=2, seed=s, max_iterations=400, stall_iterations=120))
        ex = solve_exact(inst)
        if ex is None:
            continue
        h = solve_native(inst)
        gaps.append((h.objective - ex.objective) / max(ex.objective, 1e-9))
    agg["optimality_gap_vs_exact_n6_m2"] = {"instances": len(gaps), "mean_gap": float(np.mean(gaps)), "max_gap": float(np.max(gaps)), "share_optimal": float(np.mean([g <= 1e-9 for g in gaps]))}
    rep = {"evidence": "MEASURED on SYNTHETIC instances (haversine x1.35 matrix)", "instances": rows, "aggregate": agg,
           "negative_objective_change_means": "VYOMA objective lower (better) than the baseline", "limitations": ["synthetic instances only", "no Solomon/Gehring-Homberger or real road benchmark run in this build"]}
    (out_dir / "routing_benchmark.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep
