import unittest
from dataclasses import replace

import numpy as np

from tests.helpers import make_instance
from vyoma.core.errors import VyomaError
from vyoma.data.regions import HYDERABAD
from vyoma.data.schemas import Depot, parse_agents, parse_orders
from vyoma.geospatial.matrix import TravelMatrix
from vyoma.optimization.model import Instance, SolverConfig
from vyoma.simulation import des
from vyoma.simulation.des import Scenario, Scheduler, compare, monte_carlo

DET = dict(travel_sigma=0.0, service_sigma=0.0)


def line_instance(n_orders=3, service=10.0, window=("09:00", "20:00"), agents=1, travel_min=5.0, units=1):
    """Depot + n orders; every leg takes exactly ``travel_min`` minutes (hand-computable)."""
    rows = [{"id": f"L{i}", "lat": HYDERABAD.depot[0] + 0.001 * (i + 1), "lng": HYDERABAD.depot[1], "window_start": window[0], "window_end": window[1], "service_min": service, "units": units}
            for i in range(n_orders)]
    orders = parse_orders(rows, HYDERABAD).valid
    ags = parse_agents([{"id": f"A{j}", "shift": ["08:00", "21:00"], "capacity_units": 100, "max_stops": 50} for j in range(agents)]).valid
    n = n_orders + 1
    m = np.full((n, n), travel_min); np.fill_diagonal(m, 0.0)
    km = np.full((n, n), 1.0); np.fill_diagonal(km, 0.0)
    return Instance(orders, ags, [Depot("D1", *HYDERABAD.depot)], TravelMatrix(m, km, "HAVERSINE_FALLBACK"), SolverConfig())


class TestScheduler(unittest.TestCase):
    def test_events_run_in_time_order_and_stable(self):
        s, log = Scheduler(), []
        s.at(5, log.append, "c"); s.at(1, log.append, "a"); s.at(5, log.append, "d"); s.at(3, log.append, "b")
        s.run(10)
        self.assertEqual(log, ["a", "b", "c", "d"])
        self.assertEqual(s.now, 5)

    def test_until_and_no_past_scheduling(self):
        s, log = Scheduler(), []
        s.at(1, log.append, 1); s.at(100, log.append, 2)
        s.run(50)
        self.assertEqual(log, [1])
        with self.assertRaises(ValueError):
            s.at(0.5, log.append, 3)


class TestSimulation(unittest.TestCase):
    def test_deterministic_single_agent_matches_hand_computation(self):
        inst = line_instance(n_orders=3, service=10.0, window=("09:00", "20:00"))
        r = des._run_once(inst, Scenario(**DET), seed=1)
        self.assertEqual((r["orders_total"], r["completed"], r["unserved"]), (3, 3, 0))
        self.assertEqual(r["on_time_rate_completed"], 1.0)
        # distance: depot->L0->L1->L2->depot = 4 legs x 1 km each
        self.assertAlmostEqual(r["distance_km"], 4.0)
        # busy time: 4 x 5 min travel + 3 x 10 min service = 50 min
        agents = r["agents"]; avail = (21 - 8) * 60
        self.assertAlmostEqual(r["agent_utilization"], 50.0 / avail * agents, places=6)

    def test_zero_demand_and_zero_agents(self):
        inst = line_instance(3)
        r = des._run_once(inst, Scenario(demand_multiplier=0.0, **DET), 1)
        self.assertEqual((r["orders_total"], r["sla_rate_all_orders"]), (0, 1.0))
        r = des._run_once(inst, Scenario(fleet_reduction=5, **DET), 1)
        self.assertEqual((r["completed"], r["unserved"]), (0, 3))
        self.assertEqual(r["sla_rate_all_orders"], 0.0)

    def test_reproducible_per_seed_and_varies_across_seeds(self):
        inst = make_instance(3, n=20, m=3)
        a, b = monte_carlo(inst, Scenario(), runs=10, seed=5), monte_carlo(inst, Scenario(), runs=10, seed=5)
        self.assertEqual(a, b)
        self.assertNotEqual(a, monte_carlo(inst, Scenario(), runs=10, seed=6))

    def test_extra_capacity_helps_and_degradation_hurts(self):
        inst = make_instance(4, n=40, m=3, features=False)
        base = Scenario()
        up = compare(inst, base, Scenario(extra_agents=3), runs=25)["metrics"]
        self.assertGreaterEqual(up["completed"]["delta"], 0)
        self.assertLessEqual(up["unserved"]["delta"], 0)
        down = compare(inst, base, Scenario(fleet_reduction=2, demand_multiplier=1.6), runs=25)["metrics"]
        self.assertGreater(down["unserved"]["delta"], 0)
        self.assertLess(down["sla_rate_all_orders"]["delta"], 0)
        self.assertTrue(down["sla_rate_all_orders"]["ci_excludes_zero"])

    def test_traffic_slowdown_increases_distance_time_cost_or_lateness(self):
        inst = make_instance(6, n=30, m=4, features=False)
        c = compare(inst, Scenario(), Scenario(travel_multiplier=2.0), runs=20)["metrics"]
        self.assertGreater(c["estimated_cost"]["delta"], 0)

    def test_breakdown_and_depot_closure_run_and_do_not_improve(self):
        inst = make_instance(7, n=30, m=4, features=False)
        c = compare(inst, Scenario(), Scenario(breakdown_prob=1.0, breakdown_duration_min=300), runs=15)["metrics"]
        self.assertLessEqual(c["completed"]["delta"], 0)
        c2 = compare(inst, Scenario(), Scenario(depot_closed=(9 * 60.0, 13 * 60.0)), runs=15)["metrics"]
        self.assertLessEqual(c2["sla_rate_all_orders"]["delta"], 1e-9)

    def test_demand_spike_scales_orders(self):
        inst = line_instance(4)
        r = des._run_once(inst, Scenario(demand_multiplier=3.0, **DET), 1)
        self.assertEqual(r["orders_total"], 12)

    def test_window_shift_and_absence(self):
        inst = make_instance(8, n=20, m=4, features=False)
        self.assertEqual(monte_carlo(inst, Scenario(window_shift_min=60), runs=5)["runs"], 5)
        r = des._run_once(inst, Scenario(absent_agent_fraction=1.0, **DET), 1)
        self.assertEqual(r["agents"], 0)

    def test_scenario_validation(self):
        inst = line_instance(2)
        for bad in (dict(demand_multiplier=-1), dict(travel_multiplier=0), dict(absent_agent_fraction=1.5), dict(horizon_min=60), dict(travel_sigma=-1), dict(breakdown_prob=2)):
            with self.assertRaises(VyomaError, msg=str(bad)):
                monte_carlo(inst, Scenario(**bad), runs=3)
        for runs in (1, 5001):
            with self.assertRaises(VyomaError):
                monte_carlo(inst, Scenario(), runs=runs)

    def test_ci_is_valid_and_evidence_labelled(self):
        out = monte_carlo(make_instance(9, n=15, m=3), Scenario(), runs=30)
        self.assertEqual(out["evidence"], "SIMULATION_ESTIMATE")
        for v in out["metrics"].values():
            self.assertLessEqual(v["ci95"][0], v["mean"] + 1e-9); self.assertGreaterEqual(v["ci95"][1] + 1e-9, v["mean"])
        self.assertTrue(any("not calibrated" in a for a in out["assumptions"]))
        self.assertIn("NOT proof", compare(make_instance(9, n=15, m=3), Scenario(), Scenario(extra_agents=1), runs=5)["disclaimer"])

    def test_ci95_helper(self):
        m, lo, hi = des.ci95(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
        self.assertEqual(m, 3.0)
        self.assertLess(lo, 3.0)
        self.assertGreater(hi, 3.0)


if __name__ == "__main__":
    unittest.main()
