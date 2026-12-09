import unittest

from vyoma.core.errors import VyomaError
from vyoma.rules import ops


class TestRules(unittest.TestCase):
    def test_consolidation_is_deterministic_and_respects_capacity(self):
        orders = [{"id": f"o{i}", "lat": 17.4400 + i * 1e-5, "lng": 78.40, "window": "W1", "units": 4} for i in range(5)] + [{"id": "far", "lat": 17.50, "lng": 78.5, "window": "W1", "units": 1}]
        a, b = ops.consolidate_parcels(orders, max_units=10), ops.consolidate_parcels(orders, max_units=10)
        self.assertEqual(a, b)  # legacy hash() made ids differ per process
        self.assertTrue(all(g["units"] <= 10 for g in a["groups"]))
        self.assertEqual(sorted(i for g in a["groups"] for i in g["order_ids"]), sorted(o["id"] for o in orders))
        self.assertEqual(a["stops_before"] - a["stops_after"], a["stops_saved"])
        self.assertGreater(a["stops_saved"], 0)
        incompatible = ops.consolidate_parcels([{"id": "a", "lat": 17.44, "lng": 78.4, "window": "W1", "requires": ["cold"]}, {"id": "b", "lat": 17.44, "lng": 78.4, "window": "W1"}])
        self.assertEqual(incompatible["stops_saved"], 0)

    def test_warehouse_load(self):
        r = ops.warehouse_load({9: 100, 10: 500}, {9: 5, 10: 5, 11: 0}, 40)
        self.assertEqual(r["bottleneck_hours"], [10])
        self.assertEqual(ops.warehouse_load({12: 10}, {})["bottleneck_hours"], [12])  # load with zero staff
        with self.assertRaises(VyomaError):
            ops.warehouse_load({}, {}, 0)

    def test_wilson_and_branch_performance(self):
        lo, hi = ops.wilson(95, 100)
        self.assertTrue(lo < 0.95 < hi)
        self.assertEqual(ops.wilson(0, 0), (0.0, 1.0))
        r = ops.branch_performance({"A": {"attempts": 400, "successes": 380}, "B": {"attempts": 400, "successes": 340}, "C": {"attempts": 10, "successes": 9}, "D": {"attempts": 400, "successes": 361}})
        self.assertEqual(r["branches"]["A"]["vs_network"], "ABOVE")
        self.assertEqual(r["branches"]["B"]["vs_network"], "BELOW")
        self.assertEqual(r["branches"]["C"]["status"], "INSUFFICIENT_DATA")

    def test_cost_estimate_is_labelled_and_additive(self):
        plan = {"routes": [{"cost": 100.0, "stops": [1, 2, 3, 4]}]}
        c = ops.estimate_plan_cost(plan, expected_failure_rate=0.1, assumptions={"reattempt_cost_per_failed_delivery": 50.0})
        self.assertEqual(c["evidence"], "ESTIMATE")
        self.assertAlmostEqual(c["total_estimated"], 100 + 4 * 0.1 * 50)
        self.assertEqual(ops.estimate_plan_cost({"routes": []})["cost_per_delivery_estimated"], None)

    def test_sla_summary_needs_robustness(self):
        with self.assertRaises(VyomaError):
            ops.sla_risk_summary({})
        plan = {"robustness": {"per_order_miss_probability": {"a": 0.7, "b": 0.3, "c": 0.1}, "expected_sla_misses": 1.1, "ci95": [0, 2], "overrun_probability": 0.0, "evidence": "SIMULATION_ESTIMATE", "assumptions": []}}
        s = ops.sla_risk_summary(plan)
        self.assertEqual([x["order_id"] for x in s["orders_above_20pct"]["HIGH"]], ["a"])
        self.assertEqual([x["order_id"] for x in s["orders_above_20pct"]["MEDIUM"]], ["b"])

    def test_support_classification_and_escalation(self):
        self.assertEqual(ops.classify_support("my parcel is damaged")["intent"], "DAMAGED")
        self.assertEqual(ops.classify_support("where is my order")["intent"], "WHERE_IS_MY_ORDER")
        amb = ops.classify_support("it is damaged and where is it, I want a refund")
        self.assertIsNone(amb["intent"])
        self.assertEqual(ops.classify_support("hello")["confidence"], "LOW")
        self.assertTrue(ops.classify_support("reschedule please")["requires_human_review"])

    def test_exception_recommendations(self):
        r = ops.recommend_exception("CUSTOMER_UNAVAILABLE", 1, failure_risk=0.7)
        self.assertEqual(r["recommended_action"], "RETRY_LATER_SLOT")
        self.assertTrue(r["requires_human_approval"])
        self.assertTrue(any("failure risk" in c for c in r["reason_codes"]))
        self.assertEqual(ops.recommend_exception("CUSTOMER_UNAVAILABLE", 3)["recommended_action"], "RETURN_TO_SENDER_REVIEW")
        with self.assertRaises(VyomaError):
            ops.recommend_exception("ALIENS", 1)

    def test_return_workflow(self):
        self.assertEqual(ops.return_workflow("DELIVERED", 3, "apparel")["workflow"], "RETURN_PICKUP")
        self.assertEqual(ops.return_workflow("DELIVERED", 30, "apparel")["workflow"], "NOT_ELIGIBLE")
        self.assertEqual(ops.return_workflow("DELIVERED", 1, "perishable")["workflow"], "NOT_ELIGIBLE")
        self.assertEqual(ops.return_workflow("IN_TRANSIT", 0, "apparel")["workflow"], "NOT_ELIGIBLE")
        self.assertEqual(ops.return_workflow("DELIVERED", 10, "apparel", {"window_days": 14})["workflow"], "RETURN_PICKUP")

    def test_connector_health(self):
        c = [{"name": "ok", "last_success_ts": 990, "error_rate": 0.01, "schema_hash": "a", "expected_schema_hash": "a"},
             {"name": "bad", "last_success_ts": 0, "error_rate": 0.5, "schema_hash": "b", "expected_schema_hash": "a"}]
        r = ops.connector_health(c, now_ts=1000)["connectors"]
        self.assertEqual(r["ok"]["status"], "HEALTHY")
        self.assertEqual(len(r["bad"]["issues"]), 3)

    def test_report_contains_only_plan_numbers(self):
        plan = {"status": "FEASIBLE", "validator": {"passed": True, "checks": 12}, "objectives": {"orders_assigned": 9, "unassigned_orders": 1, "agents_used": 2, "distance_km": 33.3, "total_cost": 777.0, "late_orders": 0},
                "unassigned_orders": [{"order_id": "Z9", "reason": "NO_CAPACITY", "suggestion": "ADD_AGENT"}], "limitations": ["x"]}
        mc = {"metrics": {"sla_rate_all_orders": {"mean": 0.91, "ci95": [0.9, 0.92]}}}
        cmpd = {"metrics": {"unserved": {"baseline": 3.0, "intervention": 1.0, "delta": -2.0, "delta_ci95": [-2.5, -1.5]}}, "disclaimer": "not proof"}
        for sim, token in ((mc, "0.91"), (cmpd, "delta -2.0")):
            self.assertIn(token, ops.operations_report(plan, sim))
        md = ops.operations_report(plan)
        for token in ("33.3", "777.0", "Z9", "NO_CAPACITY", "FEASIBLE"):
            self.assertIn(token, md)


if __name__ == "__main__":
    unittest.main()
