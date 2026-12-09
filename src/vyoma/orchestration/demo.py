"""The fixed, reproducible demo scenario (spec 19.1). All data SYNTHETIC; no personal data."""
from __future__ import annotations

from typing import Any

from vyoma.data import synthetic as S
from vyoma.data.regions import HYDERABAD


def demo_payload(n_orders: int = 120, n_agents: int = 12) -> dict[str, Any]:
    return {"region": "hyderabad", "data_origin": "SYNTHETIC", "orders": S.demo_orders(n_orders), "agents": S.demo_agents(n_agents),
            "depots": [{"id": "D1", "lat": HYDERABAD.depot[0], "lng": HYDERABAD.depot[1]}],
            "options": {"time_limit_s": 15, "max_late_min": 15, "mc_runs": 150, "alternatives": False}}
