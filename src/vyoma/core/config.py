"""Configuration from environment variables with safe defaults.

* No ``.env`` auto-discovery in parent directories (the legacy SIE walked up the tree).
  A ``.env`` file is read only from the current working directory, only when present,
  and never overrides variables that are already set.
* Insecure placeholder secrets are rejected outside ``VYOMA_ENV=test``.
* Default bind address is localhost.
"""
from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

from vyoma.core.errors import VyomaError

PLACEHOLDER_SECRETS = {"", "change-me", "changeme", "secret", "password", "test-key", "default", "admin", "example", "your-key-here"}
MIN_KEY_LEN = 24
ROLES = ("viewer", "operator", "admin")


def load_dotenv(path: Path | None = None) -> None:
    """Read KEY=VALUE lines from ``./.env`` (cwd only). Existing environment wins."""
    env = path or Path.cwd() / ".env"
    if not env.is_file():
        return
    for raw in env.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def parse_api_keys(raw: str, env: str) -> dict[str, tuple[str, str]]:
    """Parse ``name:role:key;name2:role:key`` into ``{key: (name, role)}``; validate strength."""
    out: dict[str, tuple[str, str]] = {}
    for chunk in filter(None, (c.strip() for c in raw.split(";"))):
        parts = chunk.split(":")
        if len(parts) != 3:
            raise VyomaError("INVALID_INPUT", "VYOMA_API_KEYS entries must look like name:role:key")
        name, role, key = (p.strip() for p in parts)
        if role not in ROLES:
            raise VyomaError("INVALID_INPUT", f"unknown role {role!r}; allowed: {', '.join(ROLES)}")
        if env != "test" and (key.lower() in PLACEHOLDER_SECRETS or len(key) < MIN_KEY_LEN):
            raise VyomaError("INVALID_INPUT", f"API key for {name!r} is a placeholder or shorter than {MIN_KEY_LEN} characters")
        out[key] = (name, role)
    return out


@dataclass(frozen=True)
class Settings:
    env: str = "dev"
    host: str = "127.0.0.1"
    port: int = 8000
    state_dir: Path = Path(".vyoma")
    artifacts_dir: Path = Path("artifacts")
    datasets_dir: Path = Path("datasets")
    api_keys: dict[str, tuple[str, str]] = field(default_factory=dict)
    cors_origins: tuple[str, ...] = ("http://localhost:3000", "http://127.0.0.1:3000")
    max_body_bytes: int = 5 * 1024 * 1024
    max_orders: int = 2000
    max_upload_rows: int = 500_000
    max_upload_bytes: int = 50 * 1024 * 1024
    rate_limit_per_min: int = 120
    solver_time_limit_s: float = 20.0
    solver_max_time_limit_s: float = 120.0
    ollama_url: str = ""  # empty = copilot LLM disabled (rule-based mode only)
    ollama_model: str = ""
    docs_enabled: bool = True

    @property
    def db_path(self) -> Path:
        return self.state_dir / "vyoma.sqlite"


def get_settings() -> Settings:
    load_dotenv()
    env = os.environ.get("VYOMA_ENV", "dev").lower()
    if env not in {"dev", "test", "prod"}:
        raise VyomaError("INVALID_INPUT", "VYOMA_ENV must be dev, test or prod")
    keys = parse_api_keys(os.environ.get("VYOMA_API_KEYS", ""), env)
    if env == "prod" and not keys:
        raise VyomaError("INVALID_INPUT", "VYOMA_API_KEYS must be configured when VYOMA_ENV=prod")
    cors = tuple(o.strip() for o in os.environ.get("VYOMA_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",") if o.strip())
    if "*" in cors:
        raise VyomaError("INVALID_INPUT", "wildcard CORS origin is not allowed")
    return Settings(
        env=env,
        host=os.environ.get("VYOMA_HOST", "127.0.0.1"),
        port=int(os.environ.get("VYOMA_PORT", "8000")),
        state_dir=Path(os.environ.get("VYOMA_STATE_DIR", ".vyoma")),
        artifacts_dir=Path(os.environ.get("VYOMA_ARTIFACTS_DIR", "artifacts")),
        datasets_dir=Path(os.environ.get("VYOMA_DATASETS_DIR", "datasets")),
        api_keys=keys,
        cors_origins=cors,
        max_body_bytes=int(os.environ.get("VYOMA_MAX_BODY_BYTES", str(5 * 1024 * 1024))),
        max_orders=int(os.environ.get("VYOMA_MAX_ORDERS", "2000")),
        rate_limit_per_min=int(os.environ.get("VYOMA_RATE_LIMIT_PER_MIN", "120")),
        solver_time_limit_s=float(os.environ.get("VYOMA_SOLVER_TIME_LIMIT_S", "20")),
        ollama_url=os.environ.get("VYOMA_OLLAMA_URL", ""),
        ollama_model=os.environ.get("VYOMA_OLLAMA_MODEL", ""),
        docs_enabled=os.environ.get("VYOMA_DOCS", "1") == "1" and env != "prod",
    )


def load_or_create_signing_key(state_dir: Path) -> bytes:
    """HMAC key used to sign model manifests. From VYOMA_SIGNING_KEY, else a random key persisted in state_dir."""
    env_key = os.environ.get("VYOMA_SIGNING_KEY", "")
    if env_key:
        if env_key.lower() in PLACEHOLDER_SECRETS or len(env_key) < MIN_KEY_LEN:
            raise VyomaError("INVALID_INPUT", "VYOMA_SIGNING_KEY is a placeholder or too short")
        return env_key.encode()
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / "signing.key"
    if not path.exists():
        path.write_bytes(secrets.token_bytes(32))
        try:
            path.chmod(0o600)  # best effort; limited effect on Windows
        except OSError:
            pass
    return path.read_bytes()
