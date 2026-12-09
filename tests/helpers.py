"""Shared builders for tests (small, seeded, SYNTHETIC)."""
from __future__ import annotations

import random
import tempfile
from pathlib import Path

from vyoma.core.config import Settings
from vyoma.data.regions import HYDERABAD
from vyoma.data.schemas import Depot, parse_agents, parse_orders
from vyoma.geospatial.matrix import HaversineProvider
from vyoma.optimization.model import Instance, SolverConfig


def make_problem(seed: int, n: int | None = None, m: int | None = None, pairs: int = 0, features: bool = True):
    rng = random.Random(seed)
    n = n if n is not None else rng.randint(5, 30)
    m = m if m is not None else rng.randint(1, 5)
    rows = []
    for i in range(n):
        z = rng.choice(HYDERABAD.zones)
        r = {"id": f"O{i}", "lat": z[2] + rng.uniform(-.01, .01), "lng": z[3] + rng.uniform(-.01, .01), "units": rng.choice([1, 1, 2, 3]), "weight_kg": rng.uniform(0, 10),
             "priority": rng.choice([1, 2, 3])}
        if rng.random() < .5:
            r["window"] = rng.choice(["W1", "W2", "W3", "W4"])
        else:
            s = rng.randint(9 * 60, 19 * 60); r["window_start"], r["window_end"] = s, s + rng.choice([30, 60, 120])
        if features and rng.random() < .15:
            r["requires"] = ["cold"]
        rows.append(r)
    for p in range(pairs):
        z = rng.choice(HYDERABAD.zones); u = rng.choice([1, 2])
        rows.append({"id": f"P{p}", "kind": "PICKUP", "paired_with": f"X{p}", "lat": z[2], "lng": z[3], "window": "W2", "units": u})
        rows.append({"id": f"X{p}", "kind": "DELIVERY", "lat": z[2] + .006, "lng": z[3], "window": "W3", "units": u})
    orders = parse_orders(rows, HYDERABAD).valid
    ag = []
    for j in range(m):
        ag.append({"id": f"A{j}", "shift": ["08:30", "21:00"], "capacity_units": rng.choice([10, 20, 40]), "max_stops": rng.choice([8, 15, 30]),
                   "break_min": rng.choice([0, 30]) if features else 0, "break_earliest": 780, "break_latest": 930,
                   "allows": ["large", "cold"] if rng.random() < .5 else ["large"], "speed_factor": rng.choice([1.0, 1.2]), "max_route_min": 720})
    agents = parse_agents(ag).valid
    dep = [Depot("D1", *HYDERABAD.depot)]
    pts = [(d.lat, d.lng) for d in dep] + [(o.lat, o.lng) for o in orders]
    return orders, agents, dep, HaversineProvider().matrix(pts)


def fast_cfg(**kw) -> SolverConfig:
    base = dict(time_limit_s=2.0, max_iterations=60, stall_iterations=30, seed=1)
    base.update(kw)
    return SolverConfig(**base)


def make_instance(seed: int, **kw) -> Instance:
    cfg_kw = {k: kw.pop(k) for k in list(kw) if k in SolverConfig.__dataclass_fields__}
    o, a, d, tm = make_problem(seed, **kw)
    return Instance(o, a, d, tm, fast_cfg(**cfg_kw))


def test_settings(tmp: Path | None = None, **kw) -> Settings:
    tmp = tmp or Path(tempfile.mkdtemp())
    return Settings(env="test", state_dir=tmp / "state", artifacts_dir=tmp / "artifacts", **kw)
