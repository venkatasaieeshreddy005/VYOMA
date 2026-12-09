import copy
import time
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np

from tests.helpers import fast_cfg, make_instance, make_problem
from vyoma.core.errors import VyomaError
from vyoma.data.schemas import Depot, parse_agents, parse_orders
from vyoma.data.regions import HYDERABAD
from vyoma.geospatial.matrix import HaversineProvider, TravelMatrix
from vyoma.optimization import engine as eng
from vyoma.optimization.analysis import (ALTERNATIVES, baseline_greedy_insertion, baseline_zone_first_fit, dominates, monte_carlo_plan, pareto_front)
from vyoma.optimization.model import Instance, SolverConfig, Weights, simulate_route
from vyoma.optimization.plan import build_plan
from vyoma.optimization.solver import solve_exact, solve_native
from vyoma.optimization.validator import validate_plan


def run(seed, **kw):
    inst = make_instance(seed, **kw)
    res = solve_native(inst)
    plan = build_plan(inst, res)
    plan["validator"] = validate_plan(plan, inst.orders, inst.agents, inst.depots, inst.tm.minutes, inst.tm.km, inst.cfg.max_late_min)
    return inst, res, plan


def small(orders_rows, agents_rows, cfg=None, matrix_mod=None):
    orders = parse_orders(orders_rows, HYDERABAD).valid
    agents = parse_agents(agents_rows).valid
    dep = [Depot("D1", *HYDERABAD.depot)]
    tm = HaversineProvider().matrix([(d.lat, d.lng) for d in dep] + [(o.lat, o.lng) for o in orders])
    if matrix_mod:
        matrix_mod(tm)
    return Instance(orders, agents, dep, tm, cfg or fast_cfg())


O = lambda i, **kw: {"id": f"O{i}", "lat": 17.44 + i * 0.002, "lng": 78.40, "window": "W2", **kw}  # noqa: E731
A = lambda i, **kw: {"id": f"A{i}", "shift": ["08:30", "21:00"], **kw}  # noqa: E731


class TestSolver(unittest.TestCase):
    def test_heuristic_close_to_exact_on_tiny_instances(self):
        gaps = []
        for s in range(15):
            inst = make_instance(300 + s, n=6, m=2, features=False)
            ex = solve_exact(inst)
            self.assertIsNotNone(ex)
            self.assertEqual(ex.status, "PROVEN_OPTIMAL")
            h = solve_native(inst)
            self.assertGreaterEqual(h.objective, ex.objective - 1e-6, "heuristic cannot beat a proven optimum")
            gaps.append((h.objective - ex.objective) / ex.objective)
        self.assertLess(float(np.mean(gaps)), 0.03)

    def test_engine_reports_proven_optimal_only_for_tiny_instances(self):
        small_inst = make_instance(5, n=5, m=1, features=False)
        self.assertEqual(eng.solve(small_inst).status, "PROVEN_OPTIMAL")
        big = make_instance(5, n=25, m=3)
        self.assertNotEqual(eng.solve(big).status, "PROVEN_OPTIMAL")
        self.assertIsNone(solve_exact(big))

    def test_status_semantics(self):
        inst = make_instance(7, n=25, m=3, time_limit_s=1e-9)
        self.assertEqual(solve_native(inst).status, "TIMEOUT_NO_SOLUTION")
        inst = make_instance(7, n=20, m=3, time_limit_s=30, max_iterations=20, stall_iterations=5)
        self.assertEqual(solve_native(inst).status, "FEASIBLE")  # stopped by stall/iteration limit, not by the clock
        inst = make_instance(7, n=30, m=3, time_limit_s=0.4, max_iterations=10**6, stall_iterations=10**6)
        self.assertEqual(solve_native(inst).status, "BEST_FOUND")  # clock ended the search

    def test_time_limit_respected(self):
        inst = make_instance(8, n=60, m=6, time_limit_s=1.0, max_iterations=10**6, stall_iterations=10**6)
        t = time.perf_counter()
        solve_native(inst)
        self.assertLess(time.perf_counter() - t, 5.0)

    def test_capacity_respected_and_reason_reported(self):
        inst = small([O(i, units=3) for i in range(6)] + [O(9, units=50)], [A(0, capacity_units=9)])
        plan = build_plan(inst, solve_native(inst))
        for r in plan["routes"]:
            self.assertLessEqual(sum(s["load_after"] >= 0 and 1 for s in r["stops"]), len(r["stops"]))
        reasons = {u["order_id"]: u["reason"] for u in plan["unassigned_orders"]}
        self.assertEqual(reasons["O9"], "NO_CAPACITY")
        self.assertLessEqual(sum(3 for r in plan["routes"] for _ in r["stops"]), 9)

    def test_impossible_window_gets_reason_and_relaxation(self):
        inst = small([{"id": "X", "lat": 17.44, "lng": 78.40, "window_start": "06:00", "window_end": "07:00"}, O(1)], [A(0)])
        plan = build_plan(inst, solve_native(inst))
        u = {x["order_id"]: x for x in plan["unassigned_orders"]}["X"]
        self.assertEqual(u["reason"], "IMPOSSIBLE_TIME_WINDOW")
        self.assertEqual(u["suggestion"], "LATER_SLOT")

    def test_no_agents_and_all_absent(self):
        for agents in ([], [A(0, available=False)]):
            o = parse_orders([O(1), O(2)], HYDERABAD).valid
            dep = [Depot("D1", *HYDERABAD.depot)]
            tm = HaversineProvider().matrix([(d.lat, d.lng) for d in dep] + [(x.lat, x.lng) for x in o])
            out = eng.optimize(o, parse_agents(agents).valid, dep, tm, fast_cfg())
            self.assertEqual(out["status"], "INFEASIBLE")
            self.assertEqual({u["reason"] for u in out["unassigned_orders"]}, {"NO_AVAILABLE_AGENT"})
            self.assertTrue(out["validator"]["passed"])
            self.assertEqual(out["diagnosis"]["unassigned_by_reason"], {"NO_AVAILABLE_AGENT": 2})

    def test_vehicle_incompatible(self):
        inst = small([O(1, requires=["cold"]), O(2)], [A(0, allows=["large"])])
        plan = build_plan(inst, solve_native(inst))
        self.assertEqual({u["order_id"]: u["reason"] for u in plan["unassigned_orders"]}, {"O1": "VEHICLE_INCOMPATIBLE"})

    def test_unreachable_location(self):
        def cut(tm):
            tm.minutes[1, :] = np.inf; tm.minutes[:, 1] = np.inf; tm.km[1, :] = np.inf; tm.km[:, 1] = np.inf
            tm.minutes[1, 1] = 0; tm.km[1, 1] = 0
        inst = small([O(1), O(2)], [A(0)], matrix_mod=cut)
        plan = build_plan(inst, solve_native(inst))
        self.assertEqual({u["order_id"]: u["reason"] for u in plan["unassigned_orders"]}, {"O1": "UNREACHABLE_LOCATION"})

    def test_every_order_exactly_once_and_deterministic(self):
        inst1, res1, p1 = run(11, n=25, m=3)
        inst2, res2, p2 = run(11, n=25, m=3)
        ids = [s["order_id"] for r in p1["routes"] for s in r["stops"]] + [u["order_id"] for u in p1["unassigned_orders"]]
        self.assertEqual(sorted(ids), sorted(o.id for o in inst1.orders))
        self.assertEqual(p1["plan_hash"], p2["plan_hash"])

    def test_frozen_orders(self):
        o = parse_orders([O(i) for i in range(6)], HYDERABAD).valid
        a = parse_agents([A(0), A(1)]).valid
        dep = [Depot("D1", *HYDERABAD.depot)]
        tm = HaversineProvider().matrix([(d.lat, d.lng) for d in dep] + [(x.lat, x.lng) for x in o])
        inst = Instance(o, a, dep, tm, fast_cfg(), fixed={"O0": "A1", "O1": "A1"})
        plan = build_plan(inst, solve_native(inst))
        where = {s["order_id"]: r["agent_id"] for r in plan["routes"] for s in r["stops"]}
        self.assertEqual((where["O0"], where["O1"]), ("A1", "A1"))
        inst2 = Instance(o, parse_agents([A(0), A(1, available=False)]).valid, dep, tm, fast_cfg(), fixed={"O0": "A1"})
        plan2 = build_plan(inst2, solve_native(inst2))
        self.assertIn(("O0", "NO_AVAILABLE_AGENT"), [(u["order_id"], u["reason"]) for u in plan2["unassigned_orders"]])

    def test_break_is_scheduled_and_valid(self):
        rows = [{"id": f"B{i}", "lat": 17.44 + i * 0.001, "lng": 78.40, "window_start": "09:00", "window_end": "20:00", "service_min": 25} for i in range(14)]
        inst = small(rows, [A(0, break_min=45, break_earliest=720, break_latest=900, capacity_units=100, max_stops=30)])
        res = solve_native(inst); plan = build_plan(inst, res)
        self.assertTrue(plan["routes"][0]["break"], "a long route must contain the required break")
        b = plan["routes"][0]["break"]
        self.assertTrue(720 <= b["start"] <= 900 and abs(b["end"] - b["start"] - 45) < 0.01)
        self.assertTrue(validate_plan(plan, inst.orders, inst.agents, inst.depots, inst.tm.minutes, inst.tm.km)["passed"])

    def test_lateness_allowed_only_when_configured(self):
        rows = [{"id": f"L{i}", "lat": 17.44, "lng": 78.40, "window_start": "09:00", "window_end": "09:30", "service_min": 20} for i in range(4)]
        strict = small(rows, [A(0)], fast_cfg(max_late_min=0, weights=Weights(cost=1, late=10)))
        loose = small(rows, [A(0)], fast_cfg(max_late_min=60, weights=Weights(cost=1, late=10)))
        ps, pl = build_plan(strict, solve_native(strict)), build_plan(loose, solve_native(loose))
        self.assertGreater(len(ps["unassigned_orders"]), 0)
        self.assertLess(len(pl["unassigned_orders"]), len(ps["unassigned_orders"]))
        self.assertGreater(pl["objectives"]["late_orders"], 0)
        self.assertTrue(all(s["late_min"] <= 60 for r in pl["routes"] for s in r["stops"]))

    def test_invalid_instances(self):
        o, a, d, tm = make_problem(1, n=4, m=1)
        with self.assertRaises(VyomaError):
            Instance(o[:-1], a, d, tm, fast_cfg())  # matrix size mismatch
        bad_pair = parse_orders([{"id": "P", "kind": "PICKUP", "paired_with": "X", "lat": 17.44, "lng": 78.4, "window": "W2", "units": 1},
                                 {"id": "X", "kind": "DELIVERY", "lat": 17.45, "lng": 78.4, "window": "W3", "units": 2}], HYDERABAD).valid
        dep = [Depot("D1", *HYDERABAD.depot)]
        tm2 = HaversineProvider().matrix([(dep[0].lat, dep[0].lng)] + [(x.lat, x.lng) for x in bad_pair])
        with self.assertRaises(VyomaError):
            Instance(bad_pair, a, dep, tm2, fast_cfg())  # unequal pair units

    def test_zero_orders(self):
        dep = [Depot("D1", *HYDERABAD.depot)]
        tm = TravelMatrix(np.zeros((1, 1)), np.zeros((1, 1)), "HAVERSINE_FALLBACK")
        out = eng.optimize([], parse_agents([A(0)]).valid, dep, tm, fast_cfg())
        self.assertEqual(out["routes"], [])
        self.assertTrue(out["validator"]["passed"])

    def test_solver_beats_baselines(self):
        native = zone = greedy = 0.0
        for s in range(6):
            inst = make_instance(40 + s, n=35, m=4, time_limit_s=3, max_iterations=150, stall_iterations=60)
            native += solve_native(inst).objective
            zone += baseline_zone_first_fit(inst).objective
            greedy += baseline_greedy_insertion(inst).objective
        self.assertLess(native, zone)
        self.assertLessEqual(native, greedy + 1e-6)

    def test_invalid_plan_is_never_returned(self):
        o, a, d, tm = make_problem(3, n=8, m=2)
        real_build = eng.build_plan

        def corrupt(inst, res, include_geojson=True):
            plan = real_build(inst, res, include_geojson)
            first = next(r for r in plan["routes"] if r["stops"])
            plan["unassigned_orders"].append({"order_id": first["stops"][0]["order_id"], "reason": "NO_CAPACITY"})  # order both routed and unassigned
            return plan
        with mock.patch.object(eng, "build_plan", corrupt), self.assertRaises(VyomaError) as cm:
            eng.optimize(o, a, d, tm, fast_cfg())
        self.assertEqual(cm.exception.code, "INTERNAL_ERROR")


class TestScheduler(unittest.TestCase):
    def test_simulate_route_hand_computed(self):
        inst = small([{"id": "S1", "lat": HYDERABAD.depot[0], "lng": HYDERABAD.depot[1], "window_start": "10:00", "window_end": "11:00", "service_min": 10}], [A(0)])
        ev = simulate_route(inst, 0, [0])
        self.assertTrue(ev.ok)
        self.assertAlmostEqual(ev.starts[0], 600.0)  # starts at window opening, depot-located order
        self.assertAlmostEqual(ev.depart, 600.0)  # leaves as late as possible (no first-stop wait)
        self.assertAlmostEqual(ev.end, 610.0)
        self.assertAlmostEqual(ev.duration, 10.0)

    def test_infeasible_cases(self):
        inst = small([O(1, units=5), O(2, units=5)], [A(0, capacity_units=8)])
        self.assertFalse(simulate_route(inst, 0, [0, 1]).ok)  # capacity
        self.assertTrue(simulate_route(inst, 0, [0]).ok)
        inst = small([O(1), O(2)], [A(0, max_stops=1)])
        self.assertFalse(simulate_route(inst, 0, [0, 1]).ok)  # max stops


class TestValidator(unittest.TestCase):
    """Mutation tests: every corruption of a valid plan must be rejected."""

    def setUp(self):
        self.inst, self.res, self.plan = run(21, n=20, m=3, features=False)
        self.assertTrue(self.plan["validator"]["passed"], self.plan["validator"]["issues"])
        self.assertGreaterEqual(len(self.plan["routes"]), 1)

    def check(self, plan, agents=None, **kw):
        i = self.inst
        return validate_plan(plan, i.orders, agents or i.agents, i.depots, i.tm.minutes, i.tm.km, **kw)

    def mutate(self, fn, expect_fragment=None):
        p = copy.deepcopy(self.plan)
        fn(p)
        rep = self.check(p)
        self.assertFalse(rep["passed"], "mutation was not detected")
        if expect_fragment:
            self.assertTrue(any(expect_fragment in x for x in rep["issues"]), rep["issues"])

    def test_clean_plan_passes_with_many_checks(self):
        self.assertGreater(self.plan["validator"]["checks"], 50)

    def test_mutations_detected(self):
        r0 = lambda p: p["routes"][0]  # noqa: E731
        self.mutate(lambda p: p["unassigned_orders"].append({"order_id": r0(p)["stops"][0]["order_id"], "reason": "NO_CAPACITY"}), "appears 2 times")
        self.mutate(lambda p: r0(p)["stops"].pop(0), "appears 0 times")
        self.mutate(lambda p: r0(p)["stops"][0].update(service_start=r0(p)["stops"][0]["window_start"] - 30), "starts before")
        self.mutate(lambda p: r0(p)["stops"][0].update(service_start=1400, service_end=1410, late_min=0), "window end")
        self.mutate(lambda p: r0(p)["stops"][0].update(arrival=0.0), "arrival")
        self.mutate(lambda p: r0(p).update(end=1500), "ends after shift end")
        self.mutate(lambda p: r0(p).update(depart=0), "departs before shift")
        self.mutate(lambda p: p["objectives"].update(distance_km=p["objectives"]["distance_km"] + 50), "distance")
        self.mutate(lambda p: p["unassigned_orders"].append({"order_id": "ghost", "reason": "NO_CAPACITY"}), "unknown orders")
        self.mutate(lambda p: p["unassigned_orders"].append({"order_id": "ghost2", "reason": "BECAUSE"}), "invalid reason")
        self.mutate(lambda p: r0(p)["stops"][0].update(load_after=999), "load_after")
        self.mutate(lambda p: r0(p).update(agent_id="NOPE"), "unknown agent")

    def test_capacity_violation_detected_by_shrinking_agents(self):
        tight = [replace(a, capacity_units=1) for a in self.inst.agents]
        self.assertFalse(self.check(self.plan, agents=tight)["passed"])

    def test_unavailable_agent_detected(self):
        down = [replace(a, available=False) for a in self.inst.agents]
        self.assertFalse(self.check(self.plan, agents=down)["passed"])

    def test_incompatible_vehicle_detected(self):
        orders = [replace(o, requires=frozenset({"cold"})) for o in self.inst.orders]
        rep = validate_plan(self.plan, orders, [replace(a, allows=frozenset({"large"})) for a in self.inst.agents], self.inst.depots, self.inst.tm.minutes, self.inst.tm.km)
        self.assertFalse(rep["passed"])

    def test_pickup_after_delivery_detected(self):
        inst, res, plan = run(5, n=6, m=2, pairs=2, features=False)
        self.assertTrue(plan["validator"]["passed"])
        mutated = copy.deepcopy(plan)
        for r in mutated["routes"]:
            ids = [s["order_id"] for s in r["stops"]]
            if "P0" in ids and "X0" in ids:
                i, j = ids.index("P0"), ids.index("X0")
                r["stops"][i], r["stops"][j] = r["stops"][j], r["stops"][i]
                break
        else:
            self.skipTest("pair not routed together in this seed")
        self.assertFalse(validate_plan(mutated, inst.orders, inst.agents, inst.depots, inst.tm.minutes, inst.tm.km)["passed"])

    def test_break_violations_detected(self):
        rows = [{"id": f"B{i}", "lat": 17.44 + i * 0.001, "lng": 78.40, "window_start": "09:00", "window_end": "20:00", "service_min": 25} for i in range(14)]
        inst = small(rows, [A(0, break_min=45, break_earliest=720, break_latest=900, capacity_units=100, max_stops=30)])
        plan = build_plan(inst, solve_native(inst))
        for mut in (lambda r: r["break"].update(start=10, end=55), lambda r: r.update({"break": None}), lambda r: r["break"].update(end=r["break"]["start"] + 5)):
            p = copy.deepcopy(plan); mut(p["routes"][0])
            self.assertFalse(validate_plan(p, inst.orders, inst.agents, inst.depots, inst.tm.minutes, inst.tm.km)["passed"])


class TestFuzz(unittest.TestCase):
    def test_random_instances_always_validate(self):
        stats = {"breaks": 0, "late": 0}
        for seed in range(40):
            rng = np.random.default_rng(seed)
            inst = make_instance(seed, pairs=int(rng.integers(0, 3)), max_late_min=float(rng.choice([0, 20])), weights=Weights(cost=1, late=float(rng.choice([0, 10])), balance=float(rng.choice([0, 1])), slack=float(rng.choice([0, 2]))))
            plan = build_plan(inst, solve_native(inst))
            rep = validate_plan(plan, inst.orders, inst.agents, inst.depots, inst.tm.minutes, inst.tm.km, inst.cfg.max_late_min)
            self.assertTrue(rep["passed"], f"seed {seed}: {rep['issues'][:3]}")
            stats["breaks"] += sum(1 for r in plan["routes"] if r["break"]); stats["late"] += plan["objectives"]["late_orders"]
        self.assertGreater(stats["breaks"], 0, "fuzzing never exercised breaks")


class TestPickupDelivery(unittest.TestCase):
    def test_precedence_and_pair_on_same_route(self):
        for seed in range(6):
            inst, res, plan = run(100 + seed, n=8, m=3, pairs=2, features=False)
            self.assertTrue(plan["validator"]["passed"], plan["validator"]["issues"])
            for r in plan["routes"]:
                ids = [s["order_id"] for s in r["stops"]]
                for k in range(2):
                    if f"P{k}" in ids or f"X{k}" in ids:
                        self.assertIn(f"P{k}", ids); self.assertIn(f"X{k}", ids)
                        self.assertLess(ids.index(f"P{k}"), ids.index(f"X{k}"))

    def test_standalone_return_pickup_adds_load(self):
        rows = [{"id": "R1", "kind": "PICKUP", "lat": 17.44, "lng": 78.40, "window": "W2", "units": 3}, O(2, units=2)]
        inst = small(rows, [A(0, capacity_units=5)])
        plan = build_plan(inst, solve_native(inst))
        self.assertTrue(validate_plan(plan, inst.orders, inst.agents, inst.depots, inst.tm.minutes, inst.tm.km)["passed"])
        self.assertEqual(plan["objectives"]["orders_assigned"], 2)


class TestRobustness(unittest.TestCase):
    def test_monte_carlo_reproducible_and_bounded(self):
        inst, res, _ = run(31, n=25, m=3)
        a, b = monte_carlo_plan(inst, res, runs=80, seed=3), monte_carlo_plan(inst, res, runs=80, seed=3)
        self.assertEqual(a, b)
        self.assertEqual(a["evidence"], "SIMULATION_ESTIMATE")
        self.assertTrue(all(0 <= p <= 1 for p in a["per_order_miss_probability"].values()))
        self.assertLessEqual(a["ci95"][0], a["expected_sla_misses"] + 1e-9)
        self.assertGreaterEqual(a["ci95"][1] + 1e-9, a["expected_sla_misses"])

    def test_zero_noise_matches_plan(self):
        inst, res, plan = run(32, n=15, m=3, features=False)
        mc = monte_carlo_plan(inst, res, runs=5, travel_sigma=0.0, service_sigma=0.0)
        self.assertAlmostEqual(mc["expected_sla_misses"], plan["objectives"]["late_orders"], places=6)

    def test_more_noise_means_more_misses(self):
        inst, res, _ = run(33, n=30, m=3, features=False)
        low = monte_carlo_plan(inst, res, runs=150, travel_sigma=0.05, service_sigma=0.05)["expected_sla_misses"]
        high = monte_carlo_plan(inst, res, runs=150, travel_sigma=0.5, service_sigma=0.5)["expected_sla_misses"]
        self.assertGreaterEqual(high, low)

    def test_empty_plan(self):
        inst = make_instance(1, n=3, m=0)
        res = solve_native(inst)
        self.assertEqual(monte_carlo_plan(inst, res, runs=5)["expected_sla_misses"], 0.0)


class TestPareto(unittest.TestCase):
    def test_dominance(self):
        self.assertTrue(dominates([1, 1], [2, 2]))
        self.assertFalse(dominates([1, 3], [2, 2]))
        self.assertFalse(dominates([1, 1], [1, 1]))
        f = pareto_front({"a": [1, 3], "b": [3, 1], "c": [4, 4], "d": [2, 2]})
        self.assertEqual({k for k, v in f.items() if v["non_dominated"]}, {"a", "b", "d"})
        self.assertEqual(f["c"]["dominated_by"], ["a", "b", "d"])

    def test_alternatives_are_all_validated(self):
        o, a, d, tm = make_problem(9, n=18, m=3)
        out = eng.generate_alternatives(o, a, d, tm, fast_cfg(max_late_min=10), mc_runs=30)
        self.assertEqual(set(out["alternatives"]), set(ALTERNATIVES))
        for alt in out["alternatives"].values():
            self.assertTrue(alt["plan"]["validator"]["passed"])
        self.assertTrue(any(v["pareto"]["non_dominated"] for v in out["alternatives"].values()))
        self.assertIn("NOT summed", out["note"])


if __name__ == "__main__":
    unittest.main()
