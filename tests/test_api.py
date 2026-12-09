"""HTTP-level tests. SKIPPED automatically when FastAPI/httpx are not installed (they were not available in the build sandbox)."""
import unittest

try:
    from fastapi.testclient import TestClient
    HAVE = True
except Exception:  # noqa: BLE001
    HAVE = False

from tests.helpers import test_settings
from vyoma.core.config import Settings

KEYS = {"v" * 30: ("viewer1", "viewer"), "o" * 30: ("op1", "operator"), "p" * 30: ("op2", "operator"), "a" * 30: ("admin1", "admin")}
H = lambda k: {"X-API-Key": k * 30}  # noqa: E731


@unittest.skipUnless(HAVE, "fastapi/httpx not installed")
class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vyoma.api.app import create_app
        from dataclasses import replace
        cls.settings = replace(test_settings(), api_keys=KEYS, rate_limit_per_min=10_000)
        cls.client = TestClient(create_app(cls.settings), raise_server_exceptions=False)

    def scenario(self, n=8, m=2):
        from vyoma.data import synthetic as S
        return {"region": "hyderabad", "orders": S.demo_orders(n), "agents": S.demo_agents(m), "options": {"time_limit_s": 1, "mc_runs": 10}}

    def test_public_liveness_only(self):
        self.assertEqual(self.client.get("/healthz").json(), {"status": "ok"})
        self.assertEqual(self.client.get("/api/v1/health").status_code, 401)

    def test_authn_authz(self):
        self.assertEqual(self.client.get("/api/v1/capabilities").status_code, 401)
        self.assertEqual(self.client.get("/api/v1/capabilities", headers={"X-API-Key": "wrong"}).status_code, 401)
        self.assertEqual(self.client.get("/api/v1/capabilities", headers=H("v")).status_code, 200)
        self.assertEqual(self.client.get("/api/v1/capabilities", headers={"Authorization": "Bearer " + "v" * 30}).status_code, 200)
        self.assertEqual(self.client.post("/api/v1/optimize", json=self.scenario(), headers=H("v")).status_code, 403)
        self.assertEqual(self.client.post("/api/v1/admin/train/service_time", json={}, headers=H("o")).status_code, 403)
        self.assertEqual(self.client.get("/api/v1/admin/audit", headers=H("o")).status_code, 403)

    def test_unauthorised_calls_do_not_mutate_state(self):
        eng = self.client.app.state.engine
        before = eng.audit.entries(1000)
        self.client.post("/api/v1/admin/train/service_time", json={}, headers=H("o"))
        self.client.post("/api/v1/admin/models/service_time/1.1.0/promote", json={"human_approved": True}, headers=H("o"))
        self.client.post("/api/v1/admin/train/service_time", json={})
        self.assertEqual(eng.audit.entries(1000), before)
        self.assertEqual(eng.registry.list_models(), [])

    def test_optimize_contract_and_error_contract(self):
        r = self.client.post("/api/v1/optimize", json=self.scenario(), headers=H("o"))
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        for k in ("plan", "decision_trace_id", "request_id"):
            self.assertIn(k, body)
        self.assertTrue(body["plan"]["validator"]["passed"])
        bad = self.scenario(); bad["orders"][0]["lat"] = 0; bad["orders"][0]["lng"] = 0
        e = self.client.post("/api/v1/optimize", json=bad, headers=H("o"))
        self.assertEqual(e.status_code, 422)
        err = e.json()["error"]
        self.assertEqual(err["code"], "INVALID_SCHEMA")
        self.assertIn("trace_id", err)
        self.assertEqual(err["details"][0]["row_id"], bad["orders"][0]["id"])

    def test_no_internal_leak_on_errors(self):
        r = self.client.post("/api/v1/predict/service_time", json={"rows": "x"}, headers=H("o"))
        self.assertIn(r.status_code, (422,))
        text = r.text.lower()
        for leak in ("traceback", "file \"", "/home/", "c:\\\\", "vyoma/"):
            self.assertNotIn(leak, text)
        r = self.client.get("/api/v1/nope", headers=H("o"))
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json()["error"]["code"], "NOT_FOUND")

    def test_body_size_and_missing_length(self):
        big = {"rows": [{"units": 1}] * 1}
        self.client.app.state.settings  # noqa: B018
        r = self.client.post("/api/v1/predict/service_time", content=b"x" * (6 * 1024 * 1024), headers={**H("o"), "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 413)
        self.assertEqual(self.client.post("/api/v1/predict/service_time", json=big, headers=H("o")).status_code, 200)

    def test_path_traversal_in_ids(self):
        self.assertIn(self.client.get("/api/v1/results/..%2F..%2Fetc%2Fpasswd", headers=H("o")).status_code, (404,))
        r = self.client.post("/api/v1/scenarios/..%2Fx", json=self.scenario(), headers=H("o"))
        self.assertIn(r.status_code, (404, 422))

    def test_cors_is_not_wildcard(self):
        r = self.client.options("/api/v1/capabilities", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"})
        self.assertNotEqual(r.headers.get("access-control-allow-origin"), "*")
        self.assertNotIn("http://evil.example", r.headers.get("access-control-allow-origin", ""))

    def test_security_headers(self):
        r = self.client.get("/healthz")
        self.assertEqual(r.headers["x-content-type-options"], "nosniff")
        self.assertEqual(r.headers["cache-control"], "no-store")
        self.assertIn("x-request-id", r.headers)

    def test_rate_limit(self):
        from dataclasses import replace
        from vyoma.api.app import create_app
        c = TestClient(create_app(replace(self.settings, rate_limit_per_min=5)), raise_server_exceptions=False)
        codes = [c.get("/api/v1/capabilities", headers=H("v")).status_code for _ in range(8)]
        self.assertIn(429, codes)

    def test_approval_flow_and_copilot_over_http(self):
        sid = self.client.post("/api/v1/scenarios/api1", json=self.scenario(10, 2), headers=H("o"))
        self.assertEqual(sid.status_code, 200, sid.text)
        res = self.client.post("/api/v1/optimize", json={"scenario_id": "api1"}, headers=H("o")).json()
        a = self.client.post("/api/v1/approvals", json={"result_id": res["result_id"]}, headers=H("o")).json()
        self.assertEqual(self.client.post(f"/api/v1/approvals/{a['approval_id']}/decision", json={"approve": True}, headers=H("o")).status_code, 403)
        self.assertEqual(self.client.post(f"/api/v1/approvals/{a['approval_id']}/decision", json={"approve": True}, headers=H("p")).json()["status"], "APPROVED")
        c = self.client.post("/api/v1/copilot/chat", json={"message": "validate the data for scenario api1"}, headers=H("o"))
        self.assertEqual(c.status_code, 200)
        self.assertEqual(self.client.post("/api/v1/copilot/chat", json={"message": "x"}, headers=H("v")).status_code, 403)

    def test_docs_disabled_in_prod(self):
        from dataclasses import replace
        from vyoma.api.app import create_app
        c = TestClient(create_app(replace(self.settings, docs_enabled=False)), raise_server_exceptions=False)
        self.assertEqual(c.get("/api/v1/docs").status_code, 404)
        self.assertEqual(c.get("/api/v1/openapi.json").status_code, 404)


if __name__ == "__main__":
    unittest.main()
