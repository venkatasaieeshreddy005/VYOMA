"""Resumable training jobs for Google Colab (and any machine).

Colab Free can disconnect at any time, so a job is a list of independent TASK units. Each unit writes its outputs to a temp
directory and is then atomically renamed; ``DONE.json`` (with the artifact SHA-256) is written LAST. On restart, a unit is skipped
only if its DONE marker exists AND the artifact checksum still matches (spec 15.4: "never assume a completed cell means the
final artifact was saved"). Point ``out_dir`` at Google Drive so it survives runtime loss.

Real data: ``run_custom_job`` reads a YAML config (explicit column mapping - VYOMA never guesses a dataset schema), enforces the
dataset license gate, optionally verifies the file checksum, and trains with the same leakage-safe pipeline.
"""
from __future__ import annotations

import json
import platform
import shutil
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml

from vyoma.core.audit import utcnow
from vyoma.core.errors import VyomaError
from vyoma.core.security import safe_join, validate_identifier
from vyoma.data import synthetic as S
from vyoma.data.ingestion import read_table
from vyoma.data.provenance import DatasetCatalog, assert_use_allowed, sha256_file
from vyoma.models.bundle import ModelBundle
from vyoma.models.custom import apply_mapping, build_task
from vyoma.models.tasks import TASKS
from vyoma.models.training import train_anomaly, train_task
from vyoma.registry.tracking import git_commit
from vyoma.reporting.cards import model_card

SYNTH = {"demand": lambda: S.demand_history(), "returns": lambda: S.returns_from_demand(S.demand_history()), "service_time": lambda: S.service_times(),
         "travel_time": lambda: S.travel_legs(), "delivery_failure": lambda: S.delivery_outcomes(), "agent_no_show": lambda: S.agent_attendance(), "anomaly": lambda: S.agent_days()}


def unit_done(unit_dir: Path) -> bool:
    marker = unit_dir / "DONE.json"
    if not marker.is_file():
        return False
    try:
        meta = json.loads(marker.read_text(encoding="utf-8"))
        art = unit_dir / "model.joblib"
        return art.is_file() and sha256_file(art) == meta["sha256"]
    except (OSError, ValueError, KeyError):
        return False


def _write_unit(out_dir: Path, name: str, bundle: ModelBundle, report: dict[str, Any], config: dict[str, Any], dataset_ids: list[str], checksums: dict[str, str]) -> dict[str, Any]:
    final = out_dir / name
    tmp = out_dir / f".{name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(final, ignore_errors=True)  # a unit without a valid DONE marker is incomplete: redo it
    tmp.mkdir(parents=True)
    joblib.dump(bundle, tmp / "model.joblib", compress=3)
    (tmp / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (tmp / "model_card.md").write_text(model_card(bundle, report), encoding="utf-8")
    meta = {"task": bundle.task_id, "capability": bundle.capability, "sha256": sha256_file(tmp / "model.joblib"), "created_at": utcnow(), "config": config, "dataset_ids": dataset_ids,
            "dataset_checksums": checksums, "git_commit": git_commit(), "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
            "data_origin": bundle.data_origin}
    tmp.replace(final)
    (final / "DONE.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")  # written LAST
    return meta


def run_training_job(tasks: list[str], out_dir: Path, seed: int = 2026, resume: bool = True, log=print) -> dict[str, str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    status: dict[str, str] = {}
    for t in tasks:
        if t not in SYNTH:
            raise VyomaError("NOT_FOUND", f"unknown synthetic task {t!r}")
        unit = out_dir / t
        if resume and unit_done(unit):
            status[t] = "skipped (valid checkpoint)"; log(f"[{t}] valid checkpoint found - skipping"); continue
        log(f"[{t}] training (seed {seed}) ...")
        raw = SYNTH[t]()
        bundle, report = train_anomaly(raw, seed) if t == "anomaly" else train_task(TASKS[t], raw, seed)
        _write_unit(out_dir, t, bundle, report, {"seed": seed, "task": t}, [f"synthetic:{t}"], {})
        status[t] = "trained"; log(f"[{t}] done")
    return status


def run_custom_job(config_path: Path, datasets_root: Path, catalog_path: Path, out_dir: Path, resume: bool = True, log=print) -> str:
    """Train on a user-supplied dataset described by a YAML config (see configs/datasets/custom_task_template.yaml)."""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    for k in ("dataset_id", "file", "task_id", "capability", "kind", "target", "time_col", "id_col", "features", "mapping"):
        if k not in cfg:
            raise VyomaError("INVALID_INPUT", f"config is missing '{k}'")
    validate_identifier(cfg["task_id"], "task id")
    entry = DatasetCatalog(catalog_path).get(cfg["dataset_id"])
    assert_use_allowed(entry, "research")  # refuses unknown licenses
    path = safe_join(datasets_root, *Path(cfg["file"]).parts)
    if entry.sha256 and sha256_file(path) != entry.sha256:
        raise VyomaError("INTEGRITY_ERROR", "dataset checksum differs from the catalogue; refusing to train")
    unit = Path(out_dir) / cfg["task_id"]
    if resume and unit_done(unit):
        log(f"[{cfg['task_id']}] valid checkpoint found - skipping"); return "skipped"
    raw = read_table(datasets_root, cfg["file"], max_bytes=2 * 1024**3, max_rows=5_000_000)
    required = list(dict.fromkeys(cfg["features"] + [cfg["target"], cfg["time_col"], cfg["id_col"]]))
    df = apply_mapping(raw, cfg["mapping"], required)
    df["data_origin"] = entry.origin
    spec = build_task(cfg["task_id"], cfg["capability"], cfg["kind"], cfg["target"], cfg["time_col"], cfg["id_col"], cfg["features"], cfg.get("groups"), cfg.get("naive_col"),
                      bool(cfg.get("count_target", False)), cfg.get("subgroup_cols"), cfg.get("unit", ""), [f"dataset {entry.dataset_id}: {entry.allowed_claims}"])
    log(f"[{cfg['task_id']}] training on {len(df)} rows ...")
    bundle, report = train_task(spec, df, int(cfg.get("seed", 2026)))
    _write_unit(Path(out_dir), cfg["task_id"], bundle, report, cfg, [entry.dataset_id], {entry.dataset_id: sha256_file(path)})
    return "trained"


def import_job_outputs(job_dir: Path, registry, actor: str = "job-import") -> list[dict[str, Any]]:
    """Register every VALID unit found in ``job_dir`` as a CANDIDATE. The artifact is checksum-verified and copied; it is NOT
    deserialised here (only ``ModelRegistry.load`` does that, after signature + checksum verification). Importing is still an act
    of trust: only import job folders you produced yourself (see docs/SECURITY.md)."""
    out = []
    for unit in sorted(p for p in Path(job_dir).iterdir() if p.is_dir() and not p.name.startswith(".")):
        if not unit_done(unit):
            continue
        meta = json.loads((unit / "DONE.json").read_text(encoding="utf-8"))
        report = json.loads((unit / "report.json").read_text(encoding="utf-8"))
        test = report.get("test", {})
        served = test.get("served_model") or report.get("served_model", "")
        out.append(registry.register_candidate_file(meta["task"], meta["capability"], unit / "model.joblib", report, meta["dataset_ids"], meta.get("dataset_checksums"), actor,
                                                    meta.get("git_commit", "unknown"), model_card=(unit / "model_card.md").read_text(encoding="utf-8"), data_origin=meta.get("data_origin", "UNKNOWN"),
                                                    served_model=served, served_is_baseline=bool(test.get("served_is_baseline", False))))
    return out
