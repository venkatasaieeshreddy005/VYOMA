"""Stable error contract (spec section 14.4).

Every error carries a stable machine code, a safe human message and an HTTP status.
Internal exception text is never exposed to clients; it goes to protected logs only.
"""
from __future__ import annotations

from typing import Any

ERROR_STATUS: dict[str, int] = {
    "INVALID_SCHEMA": 422,
    "INVALID_COORDINATE": 422,
    "INVALID_INPUT": 422,
    "DATASET_TOO_LARGE": 413,
    "MODEL_NOT_AVAILABLE": 503,
    "OUT_OF_DISTRIBUTION": 422,
    "NO_FEASIBLE_PLAN": 409,
    "SOLVER_TIMEOUT": 504,
    "ROUTING_PROVIDER_UNAVAILABLE": 503,
    "UNAUTHORIZED": 401,
    "FORBIDDEN": 403,
    "NOT_FOUND": 404,
    "RATE_LIMITED": 429,
    "APPROVAL_REQUIRED": 409,
    "CONFLICT": 409,
    "AUDIT_UNAVAILABLE": 503,
    "INTEGRITY_ERROR": 422,
    "INTERNAL_ERROR": 500,
}


class VyomaError(Exception):
    """Domain error with a stable code. ``details`` must contain only client-safe data."""

    def __init__(self, code: str, message: str, details: Any = None) -> None:
        if code not in ERROR_STATUS:
            raise ValueError(f"unknown error code {code!r}")
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details

    @property
    def http_status(self) -> int:
        return ERROR_STATUS[self.code]

    def to_dict(self, trace_id: str | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details is not None:
            body["details"] = self.details
        if trace_id:
            body["trace_id"] = trace_id
        return {"error": body}


class ValidationFailure(VyomaError):
    """Row-level validation failure; ``details`` is a list of {row_id, field, reason}."""

    def __init__(self, message: str, issues: list[dict[str, Any]], code: str = "INVALID_SCHEMA") -> None:
        super().__init__(code, message, issues[:200])
        self.issues = issues
