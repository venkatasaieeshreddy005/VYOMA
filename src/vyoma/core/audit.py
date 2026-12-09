"""Append-only audit log and decision-trace store (SQLite, hash-chained).

Each audit row stores ``hash = sha256(prev_hash || canonical_json(record))`` so any edit or
deletion of an earlier row is detectable with :meth:`AuditStore.verify_chain`.
If the database cannot be written, mutating operations fail with AUDIT_UNAVAILABLE rather than
silently losing the record (spec section 17.4).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vyoma.core.errors import VyomaError


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class AuditStore:
    GENESIS = "0" * 64

    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS audit (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL, actor TEXT NOT NULL, action TEXT NOT NULL,
                detail TEXT NOT NULL, prev_hash TEXT NOT NULL, hash TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS traces (
                trace_id TEXT PRIMARY KEY, ts TEXT NOT NULL, kind TEXT NOT NULL, body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS approvals (
                approval_id TEXT PRIMARY KEY, ts TEXT NOT NULL, requested_by TEXT NOT NULL,
                action TEXT NOT NULL, payload TEXT NOT NULL, status TEXT NOT NULL,
                decided_by TEXT, decided_ts TEXT);
            """
        )
        self._conn.commit()

    # ------------------------------------------------------------------ audit chain
    def record(self, actor: str, action: str, detail: dict[str, Any] | None = None) -> str:
        detail_json = canonical_json(detail or {})
        try:
            with self._lock:
                row = self._conn.execute("SELECT hash FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
                prev = row[0] if row else self.GENESIS
                ts = utcnow()
                digest = sha256_text(prev + canonical_json({"ts": ts, "actor": actor, "action": action, "detail": detail_json}))
                self._conn.execute(
                    "INSERT INTO audit (ts, actor, action, detail, prev_hash, hash) VALUES (?,?,?,?,?,?)",
                    (ts, actor, action, detail_json, prev, digest),
                )
                self._conn.commit()
            return digest
        except sqlite3.Error as exc:  # never lose records silently
            raise VyomaError("AUDIT_UNAVAILABLE", "audit log unavailable; operation not performed") from exc

    def entries(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT seq, ts, actor, action, detail, hash FROM audit ORDER BY seq DESC LIMIT ?", (limit,)).fetchall()
        return [{"seq": r[0], "ts": r[1], "actor": r[2], "action": r[3], "detail": json.loads(r[4]), "hash": r[5]} for r in rows]

    def verify_chain(self) -> tuple[bool, int | None]:
        """Return (ok, first_bad_seq)."""
        with self._lock:
            rows = self._conn.execute("SELECT seq, ts, actor, action, detail, prev_hash, hash FROM audit ORDER BY seq").fetchall()
        prev = self.GENESIS
        for seq, ts, actor, action, detail, prev_hash, digest in rows:
            expect = sha256_text(prev + canonical_json({"ts": ts, "actor": actor, "action": action, "detail": detail}))
            if prev_hash != prev or digest != expect:
                return False, seq
            prev = digest
        return True, None

    # ------------------------------------------------------------------ decision traces
    def save_trace(self, kind: str, body: dict[str, Any]) -> str:
        trace_id = new_id("dt")
        try:
            with self._lock:
                self._conn.execute("INSERT INTO traces (trace_id, ts, kind, body) VALUES (?,?,?,?)", (trace_id, utcnow(), kind, canonical_json(body)))
                self._conn.commit()
        except sqlite3.Error as exc:
            raise VyomaError("AUDIT_UNAVAILABLE", "trace store unavailable") from exc
        return trace_id

    def get_trace(self, trace_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute("SELECT trace_id, ts, kind, body FROM traces WHERE trace_id=?", (trace_id,)).fetchone()
        if not row:
            raise VyomaError("NOT_FOUND", "trace not found")
        return {"trace_id": row[0], "ts": row[1], "kind": row[2], **json.loads(row[3])}

    # ------------------------------------------------------------------ approvals (human in the loop)
    def create_approval(self, requested_by: str, action: str, payload: dict[str, Any]) -> str:
        aid = new_id("apr")
        with self._lock:
            self._conn.execute("INSERT INTO approvals (approval_id, ts, requested_by, action, payload, status) VALUES (?,?,?,?,?,'PENDING')",
                               (aid, utcnow(), requested_by, action, canonical_json(payload)))
            self._conn.commit()
        self.record(requested_by, "approval.requested", {"approval_id": aid, "action": action})
        return aid

    def get_approval(self, approval_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute("SELECT approval_id, ts, requested_by, action, payload, status, decided_by FROM approvals WHERE approval_id=?", (approval_id,)).fetchone()
        if not row:
            raise VyomaError("NOT_FOUND", "approval not found")
        return {"approval_id": row[0], "ts": row[1], "requested_by": row[2], "action": row[3], "payload": json.loads(row[4]), "status": row[5], "decided_by": row[6]}

    def decide_approval(self, approval_id: str, decided_by: str, approve: bool) -> dict[str, Any]:
        current = self.get_approval(approval_id)
        if current["status"] != "PENDING":
            raise VyomaError("CONFLICT", "approval already decided")
        status = "APPROVED" if approve else "REJECTED"
        with self._lock:
            self._conn.execute("UPDATE approvals SET status=?, decided_by=?, decided_ts=? WHERE approval_id=? AND status='PENDING'", (status, decided_by, utcnow(), approval_id))
            self._conn.commit()
        self.record(decided_by, f"approval.{status.lower()}", {"approval_id": approval_id, "action": current["action"]})
        return self.get_approval(approval_id)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
