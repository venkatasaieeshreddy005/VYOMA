"""Model registry with signed manifests (spec 14.1, 16).

Trust model (see docs/SECURITY.md): ``joblib``/pickle can execute code on load, so a model file is loaded ONLY if
  1. it lives under the registry root (path confinement),
  2. its SHA-256 equals the value in the manifest, and
  3. the manifest carries a valid HMAC-SHA256 signature made with the local signing key.
This protects against tampered or swapped artifacts. It does NOT make a malicious artifact signed by you safe - only
register models you trained yourself or fully trust.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import platform
import shutil
import tempfile
from pathlib import Path
from typing import Any

import joblib

from vyoma.core.audit import AuditStore, canonical_json, utcnow
from vyoma.core.errors import VyomaError
from vyoma.core.security import Principal, safe_join, validate_identifier
from vyoma.data.provenance import sha256_file
from vyoma.models.bundle import ModelBundle

MANIFEST_FIELDS = ["model_id", "capability_id", "version", "artifact_path", "sha256", "training_code_commit", "dataset_ids", "dataset_checksums",
                   "feature_schema_version", "preprocessing_version", "train_start", "train_end", "split_manifest", "hyperparameters", "metrics",
                   "calibration_version", "created_at", "python_version", "dependency_lock_hash", "approval_status"]


def _sign(manifest: dict[str, Any], key: bytes) -> str:
    body = {k: v for k, v in manifest.items() if k != "signature"}
    return hmac.new(key, canonical_json(body).encode(), hashlib.sha256).hexdigest()


class ModelRegistry:
    def __init__(self, root: Path, signing_key: bytes, audit: AuditStore | None = None) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._key, self.audit = signing_key, audit

    # ---------------------------------------------------------------- paths / state
    def _dir(self, task: str, version: str | None = None) -> Path:
        validate_identifier(task, "task id")
        if version is not None:
            validate_identifier(version, "version")
            return safe_join(self.root, task, version)
        return safe_join(self.root, task)

    def _state_path(self, task: str) -> Path:
        return self._dir(task) / "state.json"

    def _state(self, task: str) -> dict[str, Any]:
        p = self._state_path(task)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return {"champion": None, "previous": [], "versions": []}

    def _save_state(self, task: str, st: dict[str, Any]) -> None:
        self._dir(task).mkdir(parents=True, exist_ok=True)
        tmp = self._state_path(task).with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=2), encoding="utf-8")
        tmp.replace(self._state_path(task))

    def _audit(self, actor: str, action: str, detail: dict[str, Any]) -> None:
        if self.audit is not None:
            self.audit.record(actor, action, detail)

    # ---------------------------------------------------------------- register
    def register_candidate(self, bundle: ModelBundle, report: dict[str, Any], dataset_ids: list[str], dataset_checksums: dict[str, str] | None = None,
                           actor: str = "system", code_commit: str = "unknown", lock_hash: str = "unknown", hyperparameters: dict[str, Any] | None = None,
                           model_card: str = "") -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as td:
            art = Path(td) / "model.joblib"
            joblib.dump(bundle, art, compress=3)
            return self.register_candidate_file(bundle.task_id, bundle.capability, art, report, dataset_ids, dataset_checksums, actor, code_commit, lock_hash, hyperparameters, model_card,
                                                bundle.data_origin, bundle.model_name, bundle.is_baseline, getattr(bundle.calibrator, "method", "conformal"))

    def register_candidate_file(self, task: str, capability: str, artifact: Path, report: dict[str, Any], dataset_ids: list[str], dataset_checksums: dict[str, str] | None = None,
                                actor: str = "system", code_commit: str = "unknown", lock_hash: str = "unknown", hyperparameters: dict[str, Any] | None = None, model_card: str = "",
                                data_origin: str = "UNKNOWN", served_model: str = "", served_is_baseline: bool = False, calibration: str = "conformal") -> dict[str, Any]:
        """Copy an artifact file into the registry and sign its manifest WITHOUT deserialising it (deserialisation only happens in ``load``)."""
        validate_identifier(task, "task id")
        validate_identifier(capability, "capability id")
        st = self._state(task)
        version = f"1.{len(st['versions']) + 1}.0"
        d = self._dir(task, version)
        d.mkdir(parents=True, exist_ok=False)
        art = d / "model.joblib"
        shutil.copyfile(artifact, art)
        (d / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        (d / "model_card.md").write_text(model_card or "(no model card supplied)", encoding="utf-8")
        split = report.get("split", {})
        times = report.get("dataset", {}).get("time_range", ["", ""])
        manifest = {"model_id": f"{task}-{version}", "capability_id": capability, "version": version, "artifact_path": "model.joblib", "sha256": sha256_file(art),
                    "training_code_commit": code_commit, "dataset_ids": dataset_ids, "dataset_checksums": dataset_checksums or {}, "feature_schema_version": "1",
                    "preprocessing_version": "1", "train_start": times[0], "train_end": times[1], "split_manifest": split.get("manifest", {}), "hyperparameters": hyperparameters or {},
                    "metrics": report.get("test", {}), "calibration_version": f"{calibration}-1", "created_at": utcnow(), "python_version": platform.python_version(),
                    "dependency_lock_hash": lock_hash, "approval_status": "CANDIDATE", "data_origin": data_origin, "served_model": served_model, "served_is_baseline": served_is_baseline}
        manifest["signature"] = _sign(manifest, self._key)
        (d / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        st["versions"].append(version)
        self._save_state(task, st)
        self._audit(actor, "model.register", {"task": task, "version": version, "sha256": manifest["sha256"]})
        return manifest

    # ---------------------------------------------------------------- verify / load
    def read_manifest(self, task: str, version: str) -> dict[str, Any]:
        p = self._dir(task, version) / "manifest.json"
        if not p.is_file():
            raise VyomaError("NOT_FOUND", "model version not found")
        m = json.loads(p.read_text(encoding="utf-8"))
        if not hmac.compare_digest(m.get("signature", ""), _sign(m, self._key)):
            raise VyomaError("INTEGRITY_ERROR", "manifest signature invalid; artifact rejected")
        return m

    def verify(self, task: str, version: str) -> dict[str, Any]:
        m = self.read_manifest(task, version)
        art = safe_join(self._dir(task, version), m["artifact_path"])
        if not art.is_file() or sha256_file(art) != m["sha256"]:
            raise VyomaError("INTEGRITY_ERROR", "artifact checksum mismatch; artifact rejected")
        return m

    def load(self, task: str, version: str) -> ModelBundle:
        m = self.verify(task, version)
        obj = joblib.load(safe_join(self._dir(task, version), m["artifact_path"]))  # noqa: S301 - verified above
        if not isinstance(obj, ModelBundle):
            raise VyomaError("INTEGRITY_ERROR", "artifact is not a ModelBundle")
        return obj

    # ---------------------------------------------------------------- queries
    def list_models(self) -> list[dict[str, Any]]:
        out = []
        for tdir in sorted(p for p in self.root.iterdir() if p.is_dir()):
            st = self._state(tdir.name)
            out.append({"task": tdir.name, "champion": st["champion"], "versions": st["versions"]})
        return out

    def champion_version(self, task: str) -> str | None:
        return self._state(task)["champion"]

    def champion(self, task: str) -> ModelBundle | None:
        v = self.champion_version(task)
        return self.load(task, v) if v else None

    # ---------------------------------------------------------------- lifecycle (human approval, no auto-promotion)
    def promote(self, task: str, version: str, approver: Principal, human_approved: bool, comparison: dict[str, Any] | None = None) -> dict[str, Any]:
        approver.require("promote_model")
        if not human_approved:
            raise VyomaError("APPROVAL_REQUIRED", "promotion needs explicit human approval")
        m = self.verify(task, version)  # governance gate: signed + checksum + files present
        if not (self._dir(task, version) / "model_card.md").is_file():
            raise VyomaError("CONFLICT", "governance gate: model card missing")
        st = self._state(task)
        if st["champion"] is not None:  # a champion exists: a passing champion/challenger comparison is mandatory
            if not comparison or not comparison.get("passed"):
                raise VyomaError("CONFLICT", "promotion rejected: champion/challenger gates not passed", (comparison or {}).get("reasons"))
        elif m.get("served_is_baseline") is False and not (self.read_report(task, version).get("performance_gate", {}).get("passed", True)):
            raise VyomaError("CONFLICT", "promotion rejected: candidate did not pass the performance gate")
        if st["champion"] is not None:
            st["previous"].append(st["champion"])
        st["champion"] = version
        self._save_state(task, st)
        m["approval_status"] = "CHAMPION"
        m["signature"] = _sign(m, self._key)
        (self._dir(task, version) / "manifest.json").write_text(json.dumps(m, indent=2, default=str), encoding="utf-8")
        self._audit(approver.name, "model.promote", {"task": task, "version": version})
        return {"task": task, "champion": version, "previous": st["previous"][-1] if st["previous"] else None}

    def rollback(self, task: str, approver: Principal, human_approved: bool) -> dict[str, Any]:
        approver.require("rollback_model")
        if not human_approved:
            raise VyomaError("APPROVAL_REQUIRED", "rollback needs explicit human approval")
        st = self._state(task)
        if not st["previous"]:
            raise VyomaError("CONFLICT", "no previous champion to roll back to")
        target = st["previous"][-1]
        self.verify(task, target)  # rollback test: the target must still verify BEFORE any state change
        st["previous"].pop()
        failed = st["champion"]
        st["champion"] = target
        self._save_state(task, st)
        self._audit(approver.name, "model.rollback", {"task": task, "from": failed, "to": target})
        return {"task": task, "champion": target, "rolled_back_from": failed}

    def read_report(self, task: str, version: str) -> dict[str, Any]:
        p = self._dir(task, version) / "report.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

    def delete_version(self, task: str, version: str, actor: Principal, human_approved: bool) -> None:
        actor.require("delete_data")
        if not human_approved:
            raise VyomaError("APPROVAL_REQUIRED", "deletion needs explicit human approval")
        st = self._state(task)
        if st["champion"] == version:
            raise VyomaError("CONFLICT", "cannot delete the champion version")
        shutil.rmtree(self._dir(task, version), ignore_errors=True)
        st["versions"] = [v for v in st["versions"] if v != version]
        st["previous"] = [v for v in st["previous"] if v != version]
        self._save_state(task, st)
        self._audit(actor.name, "model.delete", {"task": task, "version": version})
