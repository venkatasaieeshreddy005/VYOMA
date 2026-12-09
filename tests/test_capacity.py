import itertools
import unittest

from vyoma.core.errors import VyomaError
from vyoma.optimization.capacity import optimise_shifts, plan_slot_capacity


class TestSlotCapacity(unittest.TestCase):
    def brute(self, slots, total_agents, spa, thr, cap):
        best = -1e18
        for ns in itertools.product(range(total_agents * spa + 1), repeat=len(slots)):
            if sum(ns) > total_agents * spa or any(n > total_agents for n in ns):
                continue
            val = sum(s.get("priority", 1.0) * min(s["expected_demand"], n * thr * cap) for s, n in zip(slots, ns)) - 0.001 * sum(ns)
            best = max(best, val)
        return best

    def test_matches_brute_force(self):
        slots = [{"id": "W1", "expected_demand": 30, "priority": 1}, {"id": "W2", "expected_demand": 50, "priority": 2}, {"id": "W3", "expected_demand": 12, "priority": 1}]
        out = plan_slot_capacity(slots, total_agents=3, slots_per_agent=2, throughput_per_agent=10, utilisation_cap=0.85)
        self.assertEqual(out["status"], "PROVEN_OPTIMAL")
        agents = {s["slot_id"]: s["agents"] for s in out["slots"]}
        val = sum(s.get("priority", 1.0) * min(s["expected_demand"], agents[s["id"]] * 10 * 0.85) for s in slots) - 0.001 * sum(agents.values())
        self.assertAlmostEqual(val, self.brute(slots, 3, 2, 10, 0.85), places=4)
        self.assertLessEqual(sum(agents.values()), 6)

    def test_quota_never_exceeds_capacity_and_flags_unserved_upper_demand(self):
        out = plan_slot_capacity([{"id": "A", "expected_demand": 40, "upper_demand": 55}], total_agents=2, slots_per_agent=1)
        s = out["slots"][0]
        self.assertLessEqual(s["recommended_quota"], s["agents"] * 10 * 0.85)
        self.assertGreater(s["unserved_at_upper_demand"], 0)

    def test_zero_agents_and_bad_inputs(self):
        out = plan_slot_capacity([{"id": "A", "expected_demand": 10}], total_agents=0)
        self.assertEqual(out["slots"][0]["recommended_quota"], 0)
        for bad in (dict(slots=[], total_agents=1), dict(slots=[{"id": "A", "expected_demand": 1}], total_agents=1, throughput_per_agent=0),
                    dict(slots=[{"id": "A", "expected_demand": 1}], total_agents=1, utilisation_cap=1.5)):
            with self.assertRaises(VyomaError):
                plan_slot_capacity(**bad)


class TestShifts(unittest.TestCase):
    PATTERNS = [{"id": "AM", "start_hour": 9, "length_hours": 4, "cost": 400, "max_count": 5}, {"id": "MID", "start_hour": 10, "length_hours": 4, "cost": 420, "max_count": 5},
                {"id": "PM", "start_hour": 12, "length_hours": 4, "cost": 380, "max_count": 5}]
    REQ = {9: 2, 10: 3, 11: 3, 12: 3, 13: 2, 14: 1, 15: 1}

    def test_matches_brute_force_and_covers(self):
        out = optimise_shifts(self.REQ, self.PATTERNS)
        self.assertEqual(out["status"], "PROVEN_OPTIMAL")
        self.assertTrue(out["covered_fully"])
        best = min(sum(c * p["cost"] for c, p in zip(cs, self.PATTERNS)) for cs in itertools.product(range(6), repeat=3)
                   if all(sum(c for c, p in zip(cs, self.PATTERNS) if p["start_hour"] <= h < p["start_hour"] + p["length_hours"]) >= r for h, r in self.REQ.items()))
        self.assertAlmostEqual(out["total_cost"], best)

    def test_shortfall_reported_when_availability_insufficient(self):
        capped = [{**p, "max_count": 1} for p in self.PATTERNS]
        out = optimise_shifts(self.REQ, capped)
        self.assertFalse(out["covered_fully"])
        self.assertGreater(sum(out["shortfall_by_hour"].values()), 0)

    def test_break_hour_removes_coverage(self):
        out = optimise_shifts({9: 1, 10: 1, 11: 1}, [{"id": "S", "start_hour": 9, "length_hours": 3, "break_hour": 10, "cost": 100, "max_count": 1}])
        self.assertEqual(out["shortfall_by_hour"], {10: 1.0})

    def test_bad_inputs(self):
        with self.assertRaises(VyomaError):
            optimise_shifts({}, self.PATTERNS)


if __name__ == "__main__":
    unittest.main()
