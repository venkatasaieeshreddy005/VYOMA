import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from vyoma.core import config
from vyoma.core.audit import AuditStore
from vyoma.core.errors import ValidationFailure, VyomaError
from vyoma.core.security import Principal, RateLimiter, authenticate, redact_pii, safe_join, validate_identifier


class TestConfig(unittest.TestCase):
    def test_placeholder_key_rejected_outside_test(self):
        with self.assertRaises(VyomaError):
            config.parse_api_keys("bob:admin:change-me", "dev")
        with self.assertRaises(VyomaError):
            config.parse_api_keys("bob:admin:short", "prod")

    def test_strong_key_accepted_and_role_validated(self):
        keys = config.parse_api_keys("bob:admin:" + "k" * 30, "prod")
        self.assertEqual(list(keys.values())[0], ("bob", "admin"))
        with self.assertRaises(VyomaError):
            config.parse_api_keys("bob:root:" + "k" * 30, "prod")

    def test_prod_requires_keys_and_wildcard_cors_rejected(self):
        with mock.patch.dict(os.environ, {"VYOMA_ENV": "prod", "VYOMA_API_KEYS": ""}, clear=False), self.assertRaises(VyomaError):
            config.get_settings()
        with mock.patch.dict(os.environ, {"VYOMA_ENV": "dev", "VYOMA_CORS_ORIGINS": "*"}, clear=False), self.assertRaises(VyomaError):
            config.get_settings()

    def test_default_bind_is_localhost(self):
        with mock.patch.dict(os.environ, {"VYOMA_ENV": "dev"}, clear=False):
            os.environ.pop("VYOMA_HOST", None)
            self.assertEqual(config.get_settings().host, "127.0.0.1")

    def test_signing_key_placeholder_rejected_and_generated_otherwise(self):
        with mock.patch.dict(os.environ, {"VYOMA_SIGNING_KEY": "change-me"}), self.assertRaises(VyomaError):
            config.load_or_create_signing_key(Path(tempfile.mkdtemp()))
        with mock.patch.dict(os.environ, {"VYOMA_SIGNING_KEY": ""}):
            d = Path(tempfile.mkdtemp())
            k1 = config.load_or_create_signing_key(d)
            self.assertEqual(len(k1), 32)
            self.assertEqual(k1, config.load_or_create_signing_key(d))  # persisted

    def test_dotenv_does_not_override_existing(self):
        d = Path(tempfile.mkdtemp()); (d / ".env").write_text("VYOMA_TEST_X=fromfile\n")
        with mock.patch.dict(os.environ, {"VYOMA_TEST_X": "fromenv"}):
            config.load_dotenv(d / ".env")
            self.assertEqual(os.environ["VYOMA_TEST_X"], "fromenv")


class TestSecurity(unittest.TestCase):
    def test_authenticate(self):
        keys = {"k" * 30: ("alice", "operator")}
        self.assertEqual(authenticate("k" * 30, keys).role, "operator")
        for bad in (None, "", "wrong", "k" * 29):
            with self.assertRaises(VyomaError) as cm:
                authenticate(bad, keys)
            self.assertEqual(cm.exception.code, "UNAUTHORIZED")
        with self.assertRaises(VyomaError):
            authenticate("anything", {})  # no keys configured: deny

    def test_rbac_hierarchy_and_default_deny(self):
        v, o, a = Principal("v", "viewer"), Principal("o", "operator"), Principal("a", "admin")
        self.assertTrue(v.can("read") and not v.can("optimize") and not v.can("train"))
        self.assertTrue(o.can("optimize") and not o.can("promote_model"))
        self.assertTrue(a.can("train") and a.can("view_audit"))
        self.assertFalse(a.can("not-a-permission"))
        with self.assertRaises(VyomaError) as cm:
            v.require("train")
        self.assertEqual(cm.exception.code, "FORBIDDEN")

    def test_safe_join_blocks_escapes(self):
        root = Path(tempfile.mkdtemp())
        (root / "ok").mkdir()
        self.assertEqual(safe_join(root, "ok"), (root / "ok").resolve())
        for bad in ("..", "../x", "/etc/passwd", "C:\\Windows", "a\x00b", "\\evil"):
            with self.assertRaises(VyomaError):
                safe_join(root, bad)
        outside = Path(tempfile.mkdtemp())
        try:
            os.symlink(outside, root / "link")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks not permitted on this platform")
        with self.assertRaises(VyomaError):
            safe_join(root, "link", "file")

    def test_identifier_validation(self):
        self.assertEqual(validate_identifier("service_time-1.2"), "service_time-1.2")
        for bad in ("", "../x", "a b", "a/b", "x" * 200, ".hidden", "a..b", None, 5):
            with self.assertRaises(VyomaError):
                validate_identifier(bad)

    def test_rate_limiter_bursts_then_refills(self):
        t = [0.0]
        rl = RateLimiter(60, clock=lambda: t[0])
        for _ in range(60):
            rl.check("u")
        with self.assertRaises(VyomaError) as cm:
            rl.check("u")
        self.assertEqual(cm.exception.code, "RATE_LIMITED")
        t[0] += 2.0  # 1 token/second
        rl.check("u")
        rl.check("other")  # separate bucket

    def test_redaction(self):
        out = redact_pii("call +91 98765 43210, mail a.b@x.com, api_key=SECRET123 and token: abc")
        for leaked in ("98765", "a.b@x.com", "SECRET123", "abc"):
            self.assertNotIn(leaked, out)


class TestAudit(unittest.TestCase):
    def test_chain_detects_edit_and_delete(self):
        a = AuditStore(":memory:")
        for i in range(4):
            a.record("u", "act", {"i": i})
        self.assertEqual(a.verify_chain(), (True, None))
        a._conn.execute("UPDATE audit SET actor='mallory' WHERE seq=2")
        self.assertEqual(a.verify_chain(), (False, 2))
        b = AuditStore(":memory:")
        for i in range(4):
            b.record("u", "act", {"i": i})
        b._conn.execute("DELETE FROM audit WHERE seq=2")
        self.assertFalse(b.verify_chain()[0])

    def test_approval_single_decision(self):
        a = AuditStore(":memory:")
        aid = a.create_approval("alice", "dispatch_plan", {"result_id": "r"})
        self.assertEqual(a.get_approval(aid)["status"], "PENDING")
        self.assertEqual(a.decide_approval(aid, "bob", True)["status"], "APPROVED")
        with self.assertRaises(VyomaError):
            a.decide_approval(aid, "carol", False)  # already decided
        with self.assertRaises(VyomaError):
            a.get_approval("apr_missing")

    def test_unwritable_audit_fails_closed(self):
        a = AuditStore(":memory:")
        a._conn.close()
        with self.assertRaises(VyomaError) as cm:
            a.record("u", "x")
        self.assertEqual(cm.exception.code, "AUDIT_UNAVAILABLE")


class TestErrors(unittest.TestCase):
    def test_error_contract_has_no_internals(self):
        d = VyomaError("INVALID_SCHEMA", "bad", [{"row_id": "a"}]).to_dict("t1")
        self.assertEqual(d["error"]["code"], "INVALID_SCHEMA")
        self.assertEqual(d["error"]["trace_id"], "t1")
        with self.assertRaises(ValueError):
            VyomaError("MADE_UP_CODE", "x")

    def test_validation_failure_truncates(self):
        e = ValidationFailure("x", [{"row_id": str(i)} for i in range(500)])
        self.assertLessEqual(len(e.details), 200)


if __name__ == "__main__":
    unittest.main()
