import copy
import tempfile
import unittest
from pathlib import Path

from tests.helpers import test_settings
from vyoma.core.errors import ValidationFailure, VyomaError
from vyoma.core.security import Principal
from vyoma.data import synthetic as S
from vyoma.orchestration.services import VyomaEngine

ADMIN, OP, OP2, VIEWER = Principal("root", "admin"), Principal("op1", "operator"), Principal("op2", "operator"), Principal("v", "viewer")


def scenario(n=24, m=4):
    return {"region": "hyderabad", "data_origin": "SYNTHETIC", "orders": S.demo_orders(n), "agents": S.demo_agents(m), "options": {"time_limit_s": 2, "max_late_min": 15, "mc_runs": 40}}


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.engine = VyomaEngine(test_settings(cls.tmp))

    @classmethod
    def tearDownClass(cls):
        cls.engine.audit.close()


class TestPredict(Base):
    def test_fallback_is_flagged_and_unavailable_tasks_fail_safely(self):
        r = self.engine.predict("service_time", [{"units": 3}])
        self.assertTrue(r["fallback_used"])
        self.assertEqual(r["predictions"], [8.0])
        self.assertIn("rule-based fallback", r["limitations"][0])
        self.assertEqual(self.engine.predict("travel_time", [{"base_min": 12.5}])["predictions"], [12.5])
        with self.assertRaises(VyomaError) as cm:
            self.engine.predict("delivery_failure", [{"attempt_no": 1}])
        self.assertEqual(cm.exception.code, "MODEL_NOT_AVAILABLE")
        with self.assertRaises(VyomaError) as cm:
            self.engine.predict("nonsense", [{}])
        self.assertEqual(cm.exception.code, "NOT_FOUND")
        with self.assertRaises(VyomaError) as cm:
            self.engine.predict("service_time", [{"wrong": 1}])
        self.assertEqual(cm.exception.code, "INVALID_SCHEMA")
        for bad in ([], None, [{}] * 1001, "rows"):
            with self.assertRaises(VyomaError):
                self.engine.predict("service_time", bad)


class TestPipeline(Base):
    """Train -> register -> promote -> predict -> optimise -> trace, all through the service layer."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        for t in ("service_time", "travel_time"):
            v = cls.engine.train_synthetic(t, ADMIN)["version"]
            cls.engine.promote_model(t, v, ADMIN, True, cls.engine.compare_challenger(t, v, ADMIN)["comparison_id"])

    def test_prediction_with_champion_has_uncertainty_and_provenance(self):
        row = {"units": 2, "cod": 1, "fragile": 0, "gated": 1, "floor": 3, "agent_code": 4}
        r = self.engine.predict("service_time", [row])
        p = r["predictions"][0]
        self.assertFalse(r["fallback_used"])
        self.assertLessEqual(p["uncertainty"]["lower"], p["prediction"] + 1e-9)
        self.assertGreaterEqual(p["uncertainty"]["upper"], p["prediction"] - 1e-9)
        self.assertIsNotNone(p["uncertainty"]["observed_test_coverage"])
        self.assertEqual(r["evidence"]["data_origin"], "SYNTHETIC")
        self.assertTrue(any("not calibrated on real" in x for x in r["limitations"]))
        ood = self.engine.predict("service_time", [{**row, "units": 900, "floor": 800}])["predictions"][0]
        self.assertEqual(ood["abstain"], "INSUFFICIENT_EVIDENCE")

    def test_end_to_end_optimisation_with_models_and_trace(self):
        self.engine.put_scenario("e2e", {**scenario(), "options": {**scenario()["options"], "use_models": True}}, OP)
        r = self.engine.optimize(self.engine.scenario("e2e"), OP)
        plan = r["plan"]
        self.assertTrue(plan["validator"]["passed"])
        self.assertEqual(set(r["model_versions"]), {"service_time", "travel_time"})
        self.assertIn("trained on SYNTHETIC", " ".join(plan["matrix"]["limitations"]))
        trace = self.engine.audit.get_trace(r["decision_trace_id"])
        self.assertEqual(trace["models"], r["model_versions"])
        self.assertEqual(len(trace["input_sha256"]), 64)
        self.assertEqual(trace["plan_hash"], plan["plan_hash"])
        self.assertTrue(r["approval"]["required"])
        ids = [s["order_id"] for rt in plan["routes"] for s in rt["stops"]] + [u["order_id"] for u in plan["unassigned_orders"]]
        self.assertEqual(sorted(ids), sorted(o["id"] for o in scenario()["orders"]))

    def test_model_metrics_and_forecast(self):
        m = self.engine.model_metrics("service_time")
        self.assertEqual(m["data_origin"], "SYNTHETIC")
        with self.assertRaises(VyomaError):
            self.engine.model_metrics("demand")  # no champion
        with self.assertRaises(VyomaError):
            self.engine.forecast_demand()

    def test_challenger_gate_rejects_identical_model_and_forged_comparison(self):
        v = self.engine.train_synthetic("service_time", ADMIN)["version"]  # same data/seed => same quality
        cmp = self.engine.compare_challenger("service_time", v, ADMIN)
        self.assertFalse(cmp["passed"])
        with self.assertRaises(VyomaError) as cm:
            self.engine.promote_model("service_time", v, ADMIN, True, cmp["comparison_id"])
        self.assertEqual(cm.exception.code, "CONFLICT")
        with self.assertRaises(VyomaError):
            self.engine.promote_model("service_time", v, ADMIN, True, None)
        other = self.engine.compare_challenger("service_time", "1.1.0", ADMIN)  # comparison for another version
        with self.assertRaises(VyomaError):
            self.engine.promote_model("service_time", v, ADMIN, True, other["comparison_id"])
        self.assertEqual(self.engine.registry.champion_version("service_time"), "1.1.0")
        with self.assertRaises(VyomaError):
            self.engine.compare_challenger("service_time", v, OP)  # operator may not

    def test_train_requires_admin_and_registers_candidate_only(self):
        with self.assertRaises(VyomaError) as cm:
            self.engine.train_synthetic("service_time", OP)
        self.assertEqual(cm.exception.code, "FORBIDDEN")
        with self.assertRaises(VyomaError):
            self.engine.train_synthetic("../../etc", ADMIN)
        before = self.engine.registry.champion_version("travel_time")
        r = self.engine.train_synthetic("travel_time", ADMIN)
        self.assertEqual(r["approval_status"], "CANDIDATE")
        self.assertEqual(self.engine.registry.champion_version("travel_time"), before)

    def test_copilot_end_to_end_with_real_tools(self):
        self.engine.put_scenario("cop", scenario(n=16, m=3), OP)
        out = self.engine.copilot.handle(OP, "Generate a plan for scenario cop and identify SLA risks")
        self.assertEqual({r["tool"] for r in out["tool_results"]}, {"optimize_dispatch", "predict_sla_risk"})
        plan_res = next(r for r in out["tool_results"] if r["tool"] == "optimize_dispatch")["result"]
        self.assertIn(str(plan_res["objectives"]["distance_km"]), out["summary"])
        self.assertTrue(plan_res["validator_passed"])
        with self.assertRaises(VyomaError):
            self.engine.copilot.handle(VIEWER, "plan")
        bad = self.engine.copilot.handle(OP, "check data scenario ../../etc/passwd")
        used = [r["args"].get("scenario_id") for r in bad["tool_results"]]
        self.assertTrue(all(u == "demo" for u in used), used)  # a path-like id is never captured or used; the safe default applies


class TestOptimizeService(Base):
    def test_validation_errors_have_row_ids(self):
        payload = scenario(5, 2)
        payload["orders"][1] = {**payload["orders"][1], "lat": 0, "lng": 0}
        with self.assertRaises(ValidationFailure) as cm:
            self.engine.optimize(payload, OP)
        self.assertEqual(cm.exception.issues[0]["row_id"], payload["orders"][1]["id"])
        v = self.engine.validate_dataset(payload)
        self.assertEqual((v["rows_valid"], v["rows_quarantined"]), (4, 1))

    def test_malformed_payloads(self):
        for bad in (None, [], {"orders": "x", "agents": []}, {"orders": [], "agents": {}}, {"orders": [], "agents": [], "region": "atlantis"}, {"orders": [], "agents": []}):
            with self.assertRaises(VyomaError, msg=str(bad)):
                self.engine.optimize(bad, OP)
        with self.assertRaises(VyomaError):
            self.engine.optimize({**scenario(3, 1), "options": {"engine": "magic"}}, OP)
        with self.assertRaises(VyomaError):
            self.engine.optimize({**scenario(3, 1), "options": {"weights": {"evil": 1}}}, OP)
        with self.assertRaises(VyomaError):
            self.engine.optimize({**scenario(3, 1), "options": "nope"}, OP)

    def test_permissions_and_limits(self):
        with self.assertRaises(VyomaError) as cm:
            self.engine.optimize(scenario(3, 1), VIEWER)
        self.assertEqual(cm.exception.code, "FORBIDDEN")
        small = VyomaEngine(test_settings(max_orders=5))
        with self.assertRaises(VyomaError) as cm:
            small.optimize(scenario(6, 1), OP)
        self.assertEqual(cm.exception.code, "DATASET_TOO_LARGE")

    def test_require_road_refuses_fallback_matrix(self):
        with self.assertRaises(VyomaError) as cm:
            self.engine.optimize({**scenario(4, 1), "options": {"require_road": True}}, OP)
        self.assertEqual(cm.exception.code, "ROUTING_PROVIDER_UNAVAILABLE")

    def test_time_limit_is_clamped(self):
        cfg = self.engine._cfg({"time_limit_s": 10_000})
        self.assertEqual(cfg.time_limit_s, self.engine.settings.solver_max_time_limit_s)
        self.assertEqual(self.engine._cfg({"time_limit_s": -5}).time_limit_s, 0.5)

    def test_idempotency_replay(self):
        p = scenario(6, 2)
        first = self.engine.optimize(p, OP, "idem-1")
        again = self.engine.optimize(p, OP, "idem-1")
        self.assertTrue(again["idempotent_replay"])
        self.assertEqual(first["result_id"], again["result_id"])
        with self.assertRaises(VyomaError):
            self.engine.optimize(p, OP, "../bad key")

    def test_no_agents_and_all_absent_are_explicit(self):
        p = scenario(6, 2)
        p["agents"] = [{**a, "available": False} for a in p["agents"]]
        r = self.engine.optimize(p, OP)
        self.assertEqual(r["plan"]["status"], "INFEASIBLE")
        self.assertEqual({u["reason"] for u in r["plan"]["unassigned_orders"]}, {"NO_AVAILABLE_AGENT"})

    def test_alternatives_mode_and_report(self):
        p = scenario(12, 3); p["options"] = {"time_limit_s": 1, "mc_runs": 20, "alternatives": True, "max_late_min": 10}
        r = self.engine.optimize(p, OP)
        self.assertEqual(r["mode"], "alternatives")
        self.assertEqual(len(r["alternatives"]), 5)
        self.assertTrue(all(a["plan"]["validator"]["passed"] for a in r["alternatives"].values()))

    def test_external_plan_validation_detects_tampering(self):
        p = scenario(10, 2)
        r = self.engine.optimize(p, OP)
        ok = self.engine.validate_external_plan({**p, "plan": r["plan"], "options": {"max_late_min": 15}})
        self.assertTrue(ok["validator"]["passed"])
        bad = copy.deepcopy(r["plan"]); bad["routes"][0]["stops"][0]["service_start"] = 1400
        self.assertFalse(self.engine.validate_external_plan({**p, "plan": bad, "options": {"max_late_min": 15}})["validator"]["passed"])
        with self.assertRaises(VyomaError):
            self.engine.validate_external_plan({**p, "plan": {"routes": "x"}})
        with self.assertRaises(VyomaError):
            self.engine.validate_external_plan({**p, "plan": {"routes": [{"stops": [{}]}], "unassigned_orders": [], "objectives": {}}})

    def test_simulation_service(self):
        p = {**scenario(15, 3), "runs": 10, "intervention": {"extra_agents": 1}}
        r = self.engine.simulate(p, OP)
        self.assertEqual(r["evidence"], "SIMULATION_ESTIMATE")
        with self.assertRaises(VyomaError):
            self.engine.simulate({**p, "runs": 100000}, OP)
        with self.assertRaises(VyomaError):
            self.engine.simulate({**p, "intervention": {"os_system": "rm"}}, OP)
        with self.assertRaises(VyomaError):
            self.engine.simulate(p, VIEWER)

    def test_scenarios_store_is_protected(self):
        with self.assertRaises(VyomaError):
            self.engine.put_scenario("demo", scenario(3, 1), OP)
        with self.assertRaises(VyomaError):
            self.engine.put_scenario("../x", scenario(3, 1), OP)
        with self.assertRaises(VyomaError):
            self.engine.put_scenario("s", scenario(3, 1), VIEWER)
        with self.assertRaises(VyomaError):
            self.engine.scenario("missing")

    def test_report_contains_only_backend_numbers(self):
        from vyoma.rules import ops
        r = self.engine.optimize(scenario(10, 2), OP)
        md = ops.operations_report(r["plan"])
        self.assertIn(str(r["plan"]["objectives"]["distance_km"]), md)

    def test_drift_demo_and_user_windows(self):
        d = self.engine.drift("service_time")
        self.assertTrue(d["demo_data"])
        self.assertFalse(d["retraining"]["automatic_retraining"])
        with self.assertRaises(VyomaError):
            self.engine.drift("nope")


class TestApprovals(Base):
    def test_human_in_the_loop(self):
        r = self.engine.optimize(scenario(8, 2), OP)
        a = self.engine.request_dispatch_approval(OP, r["result_id"])
        self.assertEqual(a["status"], "PENDING")
        with self.assertRaises(VyomaError) as cm:
            self.engine.decide_approval(OP, a["approval_id"], True)  # cannot approve own request
        self.assertEqual(cm.exception.code, "FORBIDDEN")
        with self.assertRaises(VyomaError):
            self.engine.decide_approval(VIEWER, a["approval_id"], True)
        self.assertEqual(self.engine.decide_approval(OP2, a["approval_id"], True)["status"], "APPROVED")
        with self.assertRaises(VyomaError):
            self.engine.decide_approval(OP2, a["approval_id"], False)  # already decided
        with self.assertRaises(VyomaError):
            self.engine.request_dispatch_approval(OP, "res_missing")

    def test_health_reports_audit_chain(self):
        h = self.engine.health()
        self.assertTrue(h["audit_chain_ok"])
        self.assertEqual(h["capabilities_total"], 25)


if __name__ == "__main__":
    unittest.main()
