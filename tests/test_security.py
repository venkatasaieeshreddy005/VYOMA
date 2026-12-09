"""Security regression tests: static policy checks (Docker, code patterns, secrets) and abuse-case checks."""
import re
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "vyoma"


class TestDockerPolicy(unittest.TestCase):
    """Static validation only. A real `docker build` was NOT run in the build sandbox (no Docker available)."""

    def setUp(self):
        self.df = (ROOT / "Dockerfile").read_text()
        self.compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]["vyoma"]

    def test_non_root_user_and_healthcheck(self):
        users = re.findall(r"^USER\s+(\S+)", self.df, re.M)
        self.assertTrue(users and users[-1] not in ("root", "0"))
        self.assertIn("HEALTHCHECK", self.df)
        self.assertIn("/healthz", self.df)

    def test_pinned_base_cpu_only(self):
        self.assertRegex(self.df, r"FROM python:3\.11-slim-bookworm")
        for banned in ("cuda", "nvidia", "torch", "tensorflow"):
            self.assertNotIn(banned, self.df.lower())
        self.assertNotIn(":latest", self.df)

    def test_compose_hardening(self):
        c = self.compose
        self.assertTrue(all(p.startswith("127.0.0.1:") for p in c["ports"]), "ports must be published on loopback only")
        self.assertTrue(c["read_only"])
        self.assertIn("ALL", c["cap_drop"])
        self.assertIn("no-new-privileges:true", c["security_opt"])
        for k in ("mem_limit", "cpus", "pids_limit", "healthcheck"):
            self.assertIn(k, c)
        self.assertEqual(c["restart"], "no")
        self.assertEqual(c["environment"]["VYOMA_HOST"], "0.0.0.0")  # must override a native-run .env

    def test_dockerignore_excludes_secrets_and_data(self):
        di = (ROOT / ".dockerignore").read_text()
        for item in (".env", "artifacts", "datasets/raw", ".git"):
            self.assertIn(item, di)

    def test_requirements_are_pinned(self):
        for f in ("requirements.txt", "requirements-optional.txt", "requirements-dev.txt"):
            for line in (ROOT / f).read_text().splitlines():
                line = line.split("#")[0].strip()
                if line and not line.startswith("-r"):
                    self.assertIn("==", line, f"{f}: {line} is not pinned")


class TestSecretsAndPackaging(unittest.TestCase):
    def test_no_secret_like_values_committed(self):
        pat = re.compile(r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"][A-Za-z0-9_\-]{20,}['\"]")
        for f in list(SRC.rglob("*.py")) + list(ROOT.glob("*.example")) + list((ROOT / "configs").rglob("*")):
            if f.is_file():
                self.assertIsNone(pat.search(f.read_text(errors="ignore")), str(f))

    def test_env_example_has_no_values_for_secrets(self):
        txt = (ROOT / ".env.example").read_text()
        self.assertRegex(txt, r"(?m)^VYOMA_API_KEYS=\s*(#.*)?$")
        self.assertRegex(txt, r"(?m)^VYOMA_SIGNING_KEY=\s*(#.*)?$")

    def test_no_env_or_models_in_repo(self):
        self.assertFalse((ROOT / ".env").exists())
        self.assertEqual([p.name for p in (ROOT / "artifacts").iterdir() if p.name != ".gitkeep"], [] if (ROOT / "artifacts").exists() else [])

    def test_gitignore_covers_sensitive_paths(self):
        gi = (ROOT / ".gitignore").read_text()
        for item in (".env", ".vyoma", "datasets/raw", "*.joblib"):
            self.assertIn(item, gi)


class TestCodePolicy(unittest.TestCase):
    """Dangerous primitives must not appear, or must be on a reviewed allowlist."""

    def scan(self, regex, allow=()):
        hits = []
        for f in SRC.rglob("*.py"):
            rel = f.relative_to(SRC).as_posix()
            for n, line in enumerate(f.read_text().splitlines(), 1):
                code = line.split("#")[0]
                if re.search(regex, code) and rel not in allow:
                    hits.append(f"{rel}:{n}: {line.strip()}")
        return hits

    def test_no_eval_exec_shell_or_unsafe_yaml(self):
        for rx in (r"\beval\(", r"\bexec\(", r"shell\s*=\s*True", r"os\.system", r"yaml\.load\(", r"__import__\(\s*[a-z]"):
            hits = self.scan(rx, allow=("orchestration/services.py",) if rx.startswith("__import__") else ())
            self.assertEqual(hits, [], rx)

    def test_pickle_and_joblib_load_only_in_registry(self):
        self.assertEqual(self.scan(r"\b(pickle|joblib|dill|cloudpickle)\.loads?\(", allow=("registry/store.py", "risk_engine.py")), [])
        self.assertEqual(self.scan(r"\bimport (pickle|dill|cloudpickle)\b"), [])

    def test_subprocess_only_for_git_in_tracker(self):
        self.assertEqual(self.scan(r"\bimport subprocess\b|\bsubprocess\.(run|Popen|call|check_output|check_call)\b", allow=("registry/tracking.py",)), [])
        self.assertIn('["git", "rev-parse", "--short", "HEAD"]', (SRC / "registry" / "tracking.py").read_text())

    def test_no_network_calls_except_loopback_ollama(self):
        self.assertEqual(self.scan(r"urllib\.request|requests\.|httpx\.|socket\.", allow=("agents/copilot.py",)), [])

    def test_api_never_returns_exception_text(self):
        api = (SRC / "api" / "app.py").read_text()
        self.assertNotIn("str(exc)", api)
        self.assertNotIn("traceback.format", api)
        self.assertIn("an internal error occurred", api)

    def test_no_wildcard_cors_and_no_credentials(self):
        api = (SRC / "api" / "app.py").read_text()
        self.assertIn("allow_credentials=False", api)
        self.assertNotIn('allow_origins=["*"]', api)


class TestAbuseCases(unittest.TestCase):
    def test_hmac_key_compare_uses_constant_time(self):
        self.assertIn("compare_digest", (SRC / "core" / "security.py").read_text())
        self.assertIn("compare_digest", (SRC / "registry" / "store.py").read_text())

    def test_train_endpoint_takes_no_user_paths(self):
        api = (SRC / "api" / "app.py").read_text()
        block = api[api.index("def train("):api.index("def compare(")]
        self.assertNotIn("path", block.lower())
        self.assertNotIn("data_uri", block)

    def test_zip_and_binary_uploads_rejected_by_ingestion(self):
        import tempfile
        from vyoma.core.errors import VyomaError
        from vyoma.data.ingestion import read_table
        d = Path(tempfile.mkdtemp()); (d / "bomb.csv").write_bytes(b"PK\x03\x04" + b"\x00" * 1000)
        with self.assertRaises(VyomaError):
            read_table(d, "bomb.csv")


if __name__ == "__main__":
    unittest.main()

