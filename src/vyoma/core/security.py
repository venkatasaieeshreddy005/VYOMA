"""Security helpers: authentication, RBAC, safe paths, rate limiting, PII redaction.

Design notes (see docs/SECURITY.md):
* API keys are compared with ``hmac.compare_digest`` against every configured key so
  timing does not leak which key matched.
* RBAC is checked server-side; role hierarchy is viewer < operator < admin.
* ``safe_join`` resolves paths and refuses anything that escapes the allowed root
  (``..``, absolute paths, symlink escape, drive letters, NUL bytes).
"""
from __future__ import annotations

import hmac
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from vyoma.core.errors import VyomaError

ROLE_RANK = {"viewer": 1, "operator": 2, "admin": 3}

# permission -> minimum role
PERMISSIONS: dict[str, str] = {
    "read": "viewer",
    "predict": "viewer",
    "optimize": "operator",
    "simulate": "operator",
    "copilot": "operator",
    "approve_action": "operator",
    "register_model": "admin",
    "promote_model": "admin",
    "rollback_model": "admin",
    "train": "admin",
    "delete_data": "admin",
    "view_audit": "admin",
}

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")


@dataclass(frozen=True)
class Principal:
    name: str
    role: str

    def can(self, permission: str) -> bool:
        need = PERMISSIONS.get(permission)
        if need is None:
            return False  # unknown permission: deny by default
        return ROLE_RANK.get(self.role, 0) >= ROLE_RANK[need]

    def require(self, permission: str) -> None:
        if not self.can(permission):
            raise VyomaError("FORBIDDEN", "your role is not allowed to perform this action")


def authenticate(presented: str | None, api_keys: dict[str, tuple[str, str]]) -> Principal:
    """Constant-time match of the presented key against all configured keys."""
    if not presented or not api_keys:
        raise VyomaError("UNAUTHORIZED", "missing or invalid credentials")
    matched: tuple[str, str] | None = None
    candidate = presented.encode()
    for key, ident in api_keys.items():
        if hmac.compare_digest(candidate, key.encode()):
            matched = ident
    if matched is None:
        raise VyomaError("UNAUTHORIZED", "missing or invalid credentials")
    return Principal(name=matched[0], role=matched[1])


def validate_identifier(value: str, what: str = "identifier") -> str:
    """Allow only conservative identifiers for dataset ids, model ids, versions."""
    if not isinstance(value, str) or not _ID_RE.match(value) or ".." in value:
        raise VyomaError("INVALID_INPUT", f"invalid {what}")
    return value


def safe_join(root: Path, *parts: str) -> Path:
    """Join user-influenced path parts under ``root`` and prove the result stays inside it."""
    root_resolved = Path(root).resolve()
    for p in parts:
        if not isinstance(p, str) or "\x00" in p or ":" in p or p.startswith(("/", "\\")):
            raise VyomaError("INVALID_INPUT", "invalid path component")
    candidate = root_resolved.joinpath(*parts).resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise VyomaError("INVALID_INPUT", "path escapes the allowed directory")
    return candidate


class RateLimiter:
    """Token bucket per principal/IP. In-memory: fine for a single local process."""

    def __init__(self, per_minute: int, clock=time.monotonic) -> None:
        self.capacity = max(1, per_minute)
        self.rate = self.capacity / 60.0
        self._clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        now = self._clock()
        with self._lock:
            tokens, last = self._buckets.get(key, (float(self.capacity), now))
            tokens = min(float(self.capacity), tokens + (now - last) * self.rate)
            if tokens < 1.0:
                self._buckets[key] = (tokens, now)
                raise VyomaError("RATE_LIMITED", "too many requests; slow down")
            self._buckets[key] = (tokens - 1.0, now)
            if len(self._buckets) > 10_000:  # bound memory
                self._buckets.clear()


_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d[\d\s\-]{8,14}\d)(?!\d)")
_SECRETISH = re.compile(r"(?i)\b(api[_-]?key|token|secret|password|authorization)\b\s*[:=]\s*\S+")


def redact_pii(text: str) -> str:
    """Best-effort redaction of emails, phone-like numbers and key=value secrets for logs/prompts."""
    text = _SECRETISH.sub(lambda m: m.group(1) + "=[REDACTED]", text)
    text = _EMAIL.sub("[EMAIL]", text)
    return _PHONE.sub("[PHONE]", text)
