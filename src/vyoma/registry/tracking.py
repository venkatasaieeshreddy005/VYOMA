"""Local-first experiment tracking (JSONL). MLflow was considered and rejected for the core path: one append-only
file gives run id, params, metrics, data/code identifiers and artifacts with zero services (see docs/adr/ADR-004)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from vyoma.core.audit import new_id, utcnow


def git_commit(cwd: Path | None = None) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5, cwd=cwd, check=False)  # noqa: S603,S607
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class Tracker:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log_run(self, name: str, params: dict[str, Any], metrics: dict[str, Any], tags: dict[str, Any] | None = None) -> str:
        run = {"run_id": new_id("run"), "ts": utcnow(), "name": name, "params": params, "metrics": metrics, "tags": tags or {}, "git_commit": git_commit()}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(run, default=str) + "\n")
        return run["run_id"]

    def runs(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]
