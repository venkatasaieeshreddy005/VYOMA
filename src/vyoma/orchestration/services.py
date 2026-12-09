"""Application services: the single place that wires data -> models -> optimiser -> validator -> trace.

The API, scripts and copilot tools all call these methods, so behaviour is identical everywhere and unit-testable
without HTTP. No FastAPI imports here (spec 13.3 dependency direction).
"""
from __future__ import annotations

import json
import time
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import vyoma
from vyoma.agents.copilot import Copilot, OllamaClient, ToolRegistry, ToolSpec
from vyoma.core.audit import AuditStore, canonical_json, new_id, sha256_text
from vyoma.core.config import Settings, load_or_create_signing_key
from vyoma.core.errors import VyomaError
from vyoma.core.security import Principal, validate_identifier
from vyoma.data import synthetic as S
from vyoma.data.regions import REGIONS, Region
from vyoma.data.schemas import parse_agents, parse_depots, parse_orders
from vyoma.geospatial.matrix import GraphProvider, HaversineProvider, MatrixCache, RoadGraph, TravelMatrix, build_matrix
from vyoma.models.bundle import ModelBundle
from vyoma.models.forecast import forecast_next_day
from vyoma.models.tasks import TASKS
from vyoma.models.training import train_anomaly, train_task
from vyoma.monitoring.drift import drift_report, retraining_recommendation
from vyoma.optimization import ortools_engine
from vyoma.optimization.engine import generate_alternatives, optimize as run_optimize
from vyoma.optimization.model import Instance, SolverConfig, Weights
from vyoma.optimization.validator import validate_plan
from vyoma.orchestration import capabilities
from vyoma.orchestration.demo import demo_payload
from vyoma.registry.store import ModelRegistry
from vyoma.registry.tracking import Tracker, git_commit
from vyoma.rules import ops
from vyoma.simulation import des

MAX_PREDICT_ROWS = 1000
SYNTH_DATASETS = {"demand": lambda: S.demand_history(), "returns": lambda: S.returns_from_demand(S.demand_history()), "service_time": lambda: S.service_times(),
                  "travel_time": lambda: S.travel_legs(), "delivery_failure": lambda: S.delivery_outcomes(), "agent_no_show": lambda: S.agent_attendance()}
FALLBACK_PREDICTORS = {"service_time": ("legacy_rule_5_plus_units", lambda r: 5.0 + float(r["units"])), "travel_time": ("routing_free_flow", lambda r: float(r["base_min"]))}


class VyomaEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        settings.state_dir.mkdir(parents=True, exist_ok=True)
        self.audit = AuditStore(settings.db_path)
        self.registry = ModelRegistry(settings.artifacts_dir / "models", load_or_create_signing_key(settings.state_dir), self.audit)
        self.cache = MatrixCache()
        self.tracker = Tracker(settings.state_dir / "runs.jsonl")
        self._results: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._idem: dict[str, str] = {}
        self._scenarios: dict[str, dict[str, Any]] = {"demo": demo_payload()}
        self._bundles: dict[tuple[str, str], ModelBundle] = {}
        graph_path = Path(__import__("os").environ.get("VYOMA_ROAD_GRAPH", ""))
        self.provider: Any = HaversineProvider()
        if graph_path.name and graph_path.is_file():
            self.provider = GraphProvider(self._load_graph(graph_path))
        self.tools = ToolRegistry()
        self._register_tools()
        llm = OllamaClient(settings.ollama_url, settings.ollama_model) if settings.ollama_url and settings.ollama_model else None
        self.copilot = Copilot(self.tools, self.audit, "demo", llm)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _load_graph(path: Path) -> RoadGraph:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return RoadGraph({k: tuple(v) for k, v in raw["nodes"].items()}, raw["edges"], raw.get("version", path.stem))

    def _store(self, kind: str, body: dict[str, Any]) -> str:
        rid = new_id("res")
        self._results[rid] = {"result_id": rid, "kind": kind, **body}
        while len(self._results) > 100:
            self._results.popitem(last=False)
        return rid

    def get_result(self, rid: str) -> dict[str, Any]:
        if rid not in self._results:
            raise VyomaError("NOT_FOUND", "result not found or expired")
        return self._results[rid]

    def scenario(self, sid: str) -> dict[str, Any]:
        validate_identifier(sid, "scenario id")
        if sid not in self._scenarios:
            raise VyomaError("NOT_FOUND", "scenario not found")
        return self._scenarios[sid]

    def put_scenario(self, sid: str, payload: dict[str, Any], principal: Principal) -> dict[str, Any]:
        principal.require("optimize")
        validate_identifier(sid, "scenario id")
        if sid == "demo" or len(self._scenarios) >= 50:
            raise VyomaError("CONFLICT", "cannot overwrite the demo scenario or exceed 50 scenarios")
        self._parse(payload, strict=False)  # shape check only
        self._scenarios[sid] = payload
        self.audit.record(principal.name, "scenario.put", {"scenario_id": sid, "orders": len(payload.get("orders", []))})
        return {"scenario_id": sid, "orders": len(payload["orders"]), "agents": len(payload["agents"])}

    def _bundle(self, task: str) -> tuple[ModelBundle, str] | None:
        v = self.registry.champion_version(task)
        if not v:
            return None
        if (task, v) not in self._bundles:
            self._bundles[(task, v)] = self.registry.load(task, v)
        return self._bundles[(task, v)], v

    # ------------------------------------------------------------------ data validation
    def _region(self, payload: dict[str, Any]) -> Region | None:
        name = payload.get("region")
        if name is None:
            return None
        if str(name).lower() not in REGIONS:
            raise VyomaError("INVALID_INPUT", f"unknown region; available: {sorted(REGIONS)}")
        return REGIONS[str(name).lower()]

    def _parse(self, payload: dict[str, Any], strict: bool = True):
        if not isinstance(payload, dict):
            raise VyomaError("INVALID_INPUT", "payload must be an object")
        for key in ("orders", "agents"):
            if not isinstance(payload.get(key), list):
                raise VyomaError("INVALID_SCHEMA", f"'{key}' must be a list")
        region = self._region(payload)
        orders = parse_orders(payload["orders"], region, strict=strict, max_rows=self.settings.max_orders)
        agents = parse_agents(payload["agents"], strict=strict)
        depot_rows = payload.get("depots") or ([{"id": "D1", "lat": region.depot[0], "lng": region.depot[1]}] if region else None)
        if depot_rows is None:
            raise VyomaError("INVALID_SCHEMA", "'depots' is required when no region is given")
        return orders, agents, parse_depots(depot_rows, region)

    def validate_dataset(self, payload: dict[str, Any]) -> dict[str, Any]:
        orders, agents, depots = self._parse(payload, strict=False)
        rid = self._store("validation", {"orders": orders.report, "agents": agents.report})
        return {"result_id": rid, "rows_in": orders.report["rows_in"], "rows_valid": orders.report["rows_valid"], "rows_quarantined": orders.report["rows_quarantined"],
                "quarantined": orders.quarantined[:200], "ignored_extra_columns": orders.report["ignored_extra_columns"], "agents": agents.report,
                "agent_issues": agents.quarantined[:50], "depots": len(depots), "coercions": 0,
                "policy": "invalid rows are quarantined with reasons; nothing is silently corrected"}

    # ------------------------------------------------------------------ prediction
    def predict(self, task: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
        if task not in TASKS:
            raise VyomaError("NOT_FOUND", f"unknown task; available: {sorted(TASKS)}")
        if not isinstance(rows, list) or not rows or len(rows) > MAX_PREDICT_ROWS:
            raise VyomaError("INVALID_INPUT", f"rows must be a list of 1..{MAX_PREDICT_ROWS} objects")
        spec = TASKS[task]
        rid = new_id("req")
        got = self._bundle(task)
        base = {"request_id": rid, "capability_id": spec.capability, "task": task}
        if got is None:
            if task not in FALLBACK_PREDICTORS:
                raise VyomaError("MODEL_NOT_AVAILABLE", "no champion model is registered for this task and no safe fallback exists")
            name, fn = FALLBACK_PREDICTORS[task]
            try:
                preds = [round(fn(r), 3) for r in rows]
            except (KeyError, TypeError, ValueError) as exc:
                raise VyomaError("INVALID_SCHEMA", "rows are missing required fields for the fallback rule") from exc
            return {**base, "status": "ok", "predictions": preds, "unit": spec.unit, "model": {"name": name, "version": "rule"}, "fallback_used": True,
                    "uncertainty": None, "limitations": ["rule-based fallback; no model champion registered; no uncertainty available"]}
        bundle, version = got
        df = pd.DataFrame(rows)
        out = bundle.predict(df)
        items = []
        for i in range(len(df)):
            it: dict[str, Any] = {"prediction": round(float(out["prediction"][i]), 4)}
            if "lower" in out:
                it["uncertainty"] = {"lower": round(float(out["lower"][i]), 4), "upper": round(float(out["upper"][i]), 4), "nominal_coverage": out["nominal_coverage"],
                                     "observed_test_coverage": bundle.empirical_coverage}
            if "risk_band" in out:
                it["risk_band"] = out["risk_band"][i]
            it["ood"] = out["ood"][i]["ood"]
            if out["ood"][i]["ood"]:
                it["abstain"] = "INSUFFICIENT_EVIDENCE"; it["ood_reasons"] = out["ood"][i]["reasons"]
            items.append(it)
        return {**base, "status": "ok", "predictions": items, "unit": spec.unit, "model": {"name": bundle.model_name, "version": version}, "fallback_used": out["fallback_used"],
                "evidence": {"data_origin": bundle.data_origin, "feature_schema": "1"}, "limitations": bundle.limitations +
                ([f"trained on {bundle.data_origin} data only; not calibrated on real courier ground truth"] if bundle.data_origin == "SYNTHETIC" else [])}

    def forecast_demand(self, scenario_id: str = "demo", task: str = "demand") -> dict[str, Any]:
        got = self._bundle(task)
        if got is None:
            raise VyomaError("MODEL_NOT_AVAILABLE", "no champion demand model registered")
        hist = S.demand_history() if task == "demand" else S.returns_from_demand(S.demand_history())
        df = forecast_next_day(hist, got[0])
        rid = self._store("forecast", {"rows": df.to_dict("records")})
        return {"result_id": rid, "rows": int(len(df)), "total_expected": round(float(df["expected"].sum()), 2), "model_version": got[1], "data_origin": "SYNTHETIC",
                "forecast": df.head(50).to_dict("records")}

    # ------------------------------------------------------------------ optimisation
    def _cfg(self, options: dict[str, Any]) -> SolverConfig:
        s = self.settings
        try:
            w = options.get("weights", {})
            if not isinstance(w, dict) or set(w) - set(Weights.__dataclass_fields__):
                raise ValueError
            weights = Weights(**{k: float(v) for k, v in w.items() if float(v) >= 0})
            engine = options.get("engine", "native")
            if engine not in ("native", "ortools"):
                raise ValueError
            return SolverConfig(time_limit_s=float(min(max(options.get("time_limit_s", s.solver_time_limit_s), 0.5), s.solver_max_time_limit_s)), seed=int(options.get("seed", 2026)),
                                max_late_min=float(min(max(options.get("max_late_min", 0), 0), 120)), overtime_allowance_min=float(min(max(options.get("overtime_allowance_min", 0), 0), 120)),
                                weights=weights, engine=engine)
        except (ValueError, TypeError) as exc:
            raise VyomaError("INVALID_INPUT", "invalid solver options") from exc

    def _service_override(self, orders, use_models: bool) -> tuple[dict[str, float], dict[str, str]]:
        got = self._bundle("service_time") if use_models else None
        if got is None:
            return {}, {}
        bundle, ver = got
        todo = [o for o in orders if o.service_min is None]
        if not todo:
            return {}, {"service_time": ver}
        df = pd.DataFrame({"units": [o.units for o in todo], "cod": [int(o.cod) for o in todo], "fragile": [int(o.fragile) for o in todo]})
        for c in bundle.features:  # unknown-at-planning features use the training median (documented)
            if c not in df:
                df[c] = bundle.medians.get(c, 0.0)
        out = bundle.predict(df[bundle.features])
        return {o.id: float(p) for o, p in zip(todo, out["prediction"])}, {"service_time": ver}

    def _matrix(self, orders, depots, region, options) -> tuple[TravelMatrix, dict[str, str]]:
        pts = [(d.lat, d.lng) for d in depots] + [(o.lat, o.lng) for o in orders]
        tm = build_matrix(pts, self.provider, "DEFAULT", self.cache, require_road=bool(options.get("require_road", False)))
        versions: dict[str, str] = {}
        if options.get("use_models") and region is not None and len(pts) <= 400:
            got = self._bundle("travel_time")
            if got is not None:
                bundle, ver = got
                n = len(pts)
                zc = np.array([int(np.argmin([(la - z[2]) ** 2 + (lo - z[3]) ** 2 for z in region.zones])) for la, lo in pts])
                ii, jj = np.where(~np.eye(n, dtype=bool))
                feats = pd.DataFrame({"base_min": tm.minutes[ii, jj], "km": tm.km[ii, jj], "hour": int(options.get("plan_hour", 13)), "weekday": int(options.get("plan_weekday", 2)),
                                      "monsoon": float(options.get("monsoon", 0)), "origin_zone": zc[ii], "dest_zone": zc[jj]})
                pred = np.asarray(bundle.predict(feats[bundle.features])["prediction"], float)
                new = tm.minutes.copy()
                new[ii, jj] = np.maximum(pred, 0.5 * tm.minutes[ii, jj])
                tm = TravelMatrix(new, tm.km, tm.mode, tm.graph_version, tm.profile, tm.unreachable, tm.snap_failures,
                                  tm.limitations + [f"minutes scaled by the travel_time model v{ver} (trained on {bundle.data_origin} data) at hour {options.get('plan_hour', 13)}"])
                versions["travel_time"] = ver
        return tm, versions

    def optimize(self, payload: dict[str, Any], principal: Principal, idempotency_key: str | None = None) -> dict[str, Any]:
        principal.require("optimize")
        if idempotency_key:
            validate_identifier(idempotency_key, "idempotency key")
            if idempotency_key in self._idem and self._idem[idempotency_key] in self._results:
                return {**self._results[self._idem[idempotency_key]]["response"], "idempotent_replay": True}
        orders, agents, depots = self._parse(payload, strict=True)
        options = payload.get("options", {}) or {}
        if not isinstance(options, dict):
            raise VyomaError("INVALID_INPUT", "options must be an object")
        region = self._region(payload)
        cfg = self._cfg(options)
        tm, versions = self._matrix(orders.valid, depots, region, options)
        override, v2 = self._service_override(orders.valid, bool(options.get("use_models")))
        versions.update(v2)
        fixed = options.get("fixed") or None
        t0 = time.perf_counter()
        mc = int(min(max(options.get("mc_runs", 0), 0), 1000))
        if options.get("alternatives"):
            cfg = replace(cfg, time_limit_s=min(cfg.time_limit_s, 20.0))  # per alternative; total = 5 x this value
            alt = generate_alternatives(orders.valid, agents.valid, depots, tm, cfg, override, fixed, mc_runs=mc or 100)
            body: dict[str, Any] = {"mode": "alternatives", **alt}
            vres = {n: a["plan"]["validator"]["passed"] for n, a in alt["alternatives"].items()}
            plan_hash = {n: a["plan"]["plan_hash"] for n, a in alt["alternatives"].items()}
            status = {n: a["plan"]["status"] for n, a in alt["alternatives"].items()}
        else:
            plan = run_optimize(orders.valid, agents.valid, depots, tm, cfg, override, fixed, mc_runs=mc)
            body = {"mode": "single", "plan": plan}
            vres, plan_hash, status = plan["validator"]["passed"], plan["plan_hash"], plan["status"]
        snapshot = sha256_text(canonical_json({"orders": payload["orders"], "agents": payload["agents"], "depots": payload.get("depots"), "options": options}))
        trace_id = self.audit.save_trace("optimize", {"principal": principal.name, "input_sha256": snapshot, "models": versions, "solver_config": {**cfg.__dict__, "weights": cfg.weights.__dict__},
                                                         "matrix": tm.meta(), "validator": vres, "plan_hash": plan_hash, "status": status, "engine_version": vyoma.__version__,
                                                         "data_origin": payload.get("data_origin", "UNSPECIFIED")})
        response = {"request_id": new_id("req"), **body, "decision_trace_id": trace_id, "model_versions": versions, "input_validation": orders.report,
                    "runtime_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "approval": {"required": True, "note": "decision support only: a human must approve before any dispatch (POST /api/v1/approvals)"}}
        rid = self._store("optimize", {"response": response, "problem": payload})
        response["result_id"] = rid
        self._results[rid]["response"] = response
        if idempotency_key:
            self._idem[idempotency_key] = rid
            if len(self._idem) > 500:
                self._idem.pop(next(iter(self._idem)))
        self.audit.record(principal.name, "optimize", {"result_id": rid, "trace": trace_id, "status": status})
        return response

    def validate_external_plan(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run the independent validator on a plan supplied by a client (e.g. produced elsewhere)."""
        orders, agents, depots = self._parse(payload, strict=True)
        plan = payload.get("plan")
        if not isinstance(plan, dict) or not isinstance(plan.get("routes"), list) or not isinstance(plan.get("unassigned_orders"), list) or not isinstance(plan.get("objectives"), dict):
            raise VyomaError("INVALID_SCHEMA", "plan must contain routes, unassigned_orders and objectives")
        options = payload.get("options", {}) or {}
        tm, _ = self._matrix(orders.valid, depots, self._region(payload), {"require_road": options.get("require_road", False)})
        try:
            rep = validate_plan(plan, orders.valid, [a for a in agents.valid], depots, tm.minutes, tm.km, float(options.get("max_late_min", 0)), float(options.get("overtime_allowance_min", 0)), options.get("fixed"))
        except (KeyError, TypeError, ValueError) as exc:
            raise VyomaError("INVALID_SCHEMA", "plan structure is malformed") from exc
        return {"validator": rep, "matrix": tm.meta()}

    def sla_risk(self, scenario_id: str = "demo", principal: Principal | None = None) -> dict[str, Any]:
        payload = dict(self.scenario(scenario_id))
        payload["options"] = {**(payload.get("options") or {}), "mc_runs": 200}
        res = self.optimize(payload, principal or Principal("system", "operator"))
        plan = res["plan"]
        return {**ops.sla_risk_summary(plan), "result_id": res["result_id"]}

    # ------------------------------------------------------------------ simulation / what-if
    def simulate(self, payload: dict[str, Any], principal: Principal) -> dict[str, Any]:
        principal.require("simulate")
        orders, agents, depots = self._parse(payload, strict=True)
        tm, _ = self._matrix(orders.valid, depots, self._region(payload), payload.get("options", {}) or {})
        inst = Instance(orders.valid, agents.valid, depots, tm, SolverConfig())
        runs = int(payload.get("runs", 100))
        if not 2 <= runs <= 2000:
            raise VyomaError("INVALID_INPUT", "runs must be between 2 and 2000")
        allowed = set(des.Scenario.__dataclass_fields__) - {"name"}

        def mk(d: Any, name: str) -> des.Scenario:
            d = d or {}
            if not isinstance(d, dict) or set(d) - allowed:
                raise VyomaError("INVALID_INPUT", f"invalid scenario fields; allowed: {sorted(allowed)}")
            if isinstance(d.get("depot_closed"), list):
                d = {**d, "depot_closed": tuple(d["depot_closed"])}
            try:
                return des.Scenario(name=name, **d)
            except TypeError as exc:
                raise VyomaError("INVALID_INPUT", "invalid scenario values") from exc
        base, inter = mk(payload.get("baseline"), "baseline"), mk(payload.get("intervention"), "intervention")
        seed = int(payload.get("seed", 2026))
        out = des.compare(inst, base, inter, runs, seed) if payload.get("intervention") else des.monte_carlo(inst, base, runs, seed)
        rid = self._store("simulation", {"result": out})
        self.audit.record(principal.name, "simulate", {"result_id": rid, "runs": runs})
        return {**out, "result_id": rid}

    # ------------------------------------------------------------------ models / MLOps
    def train_synthetic(self, task: str, principal: Principal, seed: int = 2026) -> dict[str, Any]:
        """Admin-only. Trains on built-in SYNTHETIC data only (no user paths); registers a CANDIDATE, never promotes."""
        principal.require("train")
        if task not in SYNTH_DATASETS and task != "anomaly":
            raise VyomaError("NOT_FOUND", f"task must be one of {sorted(SYNTH_DATASETS) + ['anomaly']}")
        if not 0 <= int(seed) < 2**31:
            raise VyomaError("INVALID_INPUT", "invalid seed")
        raw = S.agent_days() if task == "anomaly" else SYNTH_DATASETS[task]()
        bundle, report = train_anomaly(raw, seed) if task == "anomaly" else train_task(TASKS[task], raw, seed)
        from vyoma.reporting.cards import model_card
        manifest = self.registry.register_candidate(bundle, report, [f"synthetic:{task}"], actor=principal.name, code_commit=git_commit(), model_card=model_card(bundle, report))
        run_id = self.tracker.log_run(f"train:{task}", {"seed": seed}, {"gate_passed": report.get("performance_gate", {}).get("passed")}, {"version": manifest["version"]})
        return {"task": task, "version": manifest["version"], "approval_status": manifest["approval_status"], "run_id": run_id,
                "performance_gate": report.get("performance_gate"), "note": "registered as CANDIDATE; promotion needs a human decision"}

    def model_metrics(self, task: str) -> dict[str, Any]:
        v = self.registry.champion_version(task)
        if not v:
            raise VyomaError("MODEL_NOT_AVAILABLE", "no champion registered for this task")
        m, r = self.registry.read_manifest(task, v), self.registry.read_report(task, v)
        return {"task": task, "version": v, "served_model": m.get("served_model"), "served_is_baseline": m.get("served_is_baseline"), "data_origin": m.get("data_origin"),
                "test": r.get("test"), "performance_gate": r.get("performance_gate"), "limitations": r.get("limitations")}

    def drift(self, task: str, reference: list[dict] | None = None, current: list[dict] | None = None) -> dict[str, Any]:
        if task not in TASKS:
            raise VyomaError("NOT_FOUND", "unknown task")
        spec = TASKS[task]
        demo = reference is None or current is None
        if demo:  # DEMO: compares the earlier and later part of the synthetic dataset (no live data exists in this phase)
            df = spec.prepare(SYNTH_DATASETS[task]())
            cut = int(len(df) * 0.7)
            ref, cur = df.iloc[:cut], df.iloc[cut:]
        else:
            if max(len(reference), len(current)) > 50_000:
                raise VyomaError("DATASET_TOO_LARGE", "at most 50000 rows per window")
            ref, cur = pd.DataFrame(reference), pd.DataFrame(current)
        rep = drift_report(ref, cur, spec.features)
        rep["demo_data"] = demo
        rep["retraining"] = retraining_recommendation(rep, None)
        return rep

    def compare_challenger(self, task: str, version: str, principal: Principal) -> dict[str, Any]:
        """Server-side champion/challenger gate on the SAME held-out test partition (demo: regenerated SYNTHETIC data).
        Promotion looks the result up by id, so a client cannot supply its own 'passed' verdict."""
        principal.require("promote_model")
        if task not in SYNTH_DATASETS:
            raise VyomaError("NOT_FOUND", "comparison is available for the built-in synthetic tasks")
        from vyoma.data.splits import chronological_split
        from vyoma.monitoring.drift import compare_champion_challenger
        champ_v = self.registry.champion_version(task)
        if champ_v is None:
            res = {"task": task, "version": version, "passed": True, "reasons": [], "note": "no champion exists yet (first promotion)"}
        else:
            spec = TASKS[task]
            chall, champ = self.registry.load(task, version), self.registry.load(task, champ_v)
            test = chronological_split(spec.prepare(SYNTH_DATASETS[task]()), spec.time_col)["test"].reset_index(drop=True)
            F, y = spec.features, test[spec.target].to_numpy(float)
            pc, pn = champ.predict(test[F])["prediction"], chall.predict(test[F])["prediction"]
            groups = test[spec.subgroup_cols[0]].to_numpy() if spec.subgroup_cols else None
            cmp = compare_champion_challenger(y, pc, pn, loss="abs" if spec.kind == "regression" else "sq", groups=groups, cov_champion=champ.empirical_coverage if spec.kind == "regression" else None,
                                              cov_challenger=chall.empirical_coverage if spec.kind == "regression" else None)
            res = {"task": task, "version": version, "champion": champ_v, **cmp}
        rid = self._store("comparison", {"comparison": res})
        self.audit.record(principal.name, "model.compare", {"task": task, "version": version, "passed": res["passed"], "comparison_id": rid})
        return {**res, "comparison_id": rid}

    def promote_model(self, task: str, version: str, principal: Principal, human_approved: bool, comparison_id: str | None) -> dict[str, Any]:
        cmp = None
        if comparison_id:
            r = self.get_result(comparison_id)
            c = r.get("comparison") if r["kind"] == "comparison" else None
            if c and c["task"] == task and c["version"] == version:
                cmp = c
        out = self.registry.promote(task, version, principal, human_approved, cmp)
        self._bundles.clear()
        return out

    def rollback_model(self, task: str, principal: Principal, human_approved: bool) -> dict[str, Any]:
        out = self.registry.rollback(task, principal, human_approved)
        self._bundles.clear()
        return out

    # ------------------------------------------------------------------ copilot tools & approvals
    def request_dispatch_approval(self, principal: Principal, result_id: str) -> dict[str, Any]:
        res = self.get_result(result_id)
        if res["kind"] != "optimize":
            raise VyomaError("INVALID_INPUT", "approvals can only be requested for optimisation results")
        aid = self.audit.create_approval(principal.name, "dispatch_plan", {"result_id": result_id, "trace": res["response"].get("decision_trace_id")})
        return {"approval_id": aid, "status": "PENDING", "note": "a human operator must decide; VYOMA performs no real-world dispatch in this phase"}

    def decide_approval(self, principal: Principal, approval_id: str, approve: bool) -> dict[str, Any]:
        principal.require("approve_action")
        current = self.audit.get_approval(approval_id)
        if current["requested_by"] == principal.name and principal.role != "admin":
            raise VyomaError("FORBIDDEN", "the requester cannot approve their own request")
        return self.audit.decide_approval(approval_id, principal.name, approve)

    def _summ_plan(self, res: dict[str, Any]) -> dict[str, Any]:
        plan = res["plan"]
        return {"result_id": res["result_id"], "status": plan["status"], "objectives": plan["objectives"], "validator_passed": plan["validator"]["passed"],
                "expected_sla_misses": (plan.get("robustness") or {}).get("expected_sla_misses"), "decision_trace_id": res["decision_trace_id"]}

    def _register_tools(self) -> None:
        sid = {"scenario_id": {"type": str, "required": False, "default": "demo", "max_len": 40}}
        tid = {"task": {"type": str, "required": True, "enum": sorted(TASKS), "max_len": 30}}

        def t_validate(p, scenario_id="demo"): return self.validate_dataset(self.scenario(scenario_id))
        def t_forecast(p, scenario_id="demo"): return self.forecast_demand(scenario_id)
        def t_eta(p, task="travel_time"): return self.model_metrics(task)
        def t_sla(p, scenario_id="demo"): 
            r = self.sla_risk(scenario_id, p)
            return {**r, "high_or_medium_count": len(r["orders_above_20pct"]["HIGH"]) + len(r["orders_above_20pct"]["MEDIUM"])}
        def t_opt(p, scenario_id="demo", mc_runs=100):
            pl = dict(self.scenario(scenario_id)); pl["options"] = {**(pl.get("options") or {}), "mc_runs": mc_runs, "alternatives": False}
            return self._summ_plan(self.optimize(pl, p))
        def t_valplan(p, result_id):
            r = self.get_result(result_id)
            return {"result_id": result_id, "validator": r["response"]["plan"]["validator"]} if r["kind"] == "optimize" and r["response"].get("mode") == "single" else {"result_id": result_id, "note": "not a single plan"}
        def t_compare(p, scenario_id="demo"):
            pl = dict(self.scenario(scenario_id)); pl["options"] = {**(pl.get("options") or {}), "alternatives": True, "mc_runs": 80, "time_limit_s": 10}
            r = self.optimize(pl, p)
            return {"result_id": r["result_id"], "alternatives": {n: {"objective_vector": a["objective_vector"], "non_dominated": a["pareto"]["non_dominated"], "status": a["plan"]["status"]} for n, a in r["alternatives"].items()}}
        def t_sim(p, scenario_id="demo", extra_agents=2, runs=100):
            pl = dict(self.scenario(scenario_id)); pl["runs"], pl["intervention"] = runs, {"extra_agents": extra_agents}
            return self.simulate(pl, p)
        def t_drift(p, task="service_time"): return self.drift(task)
        def t_metrics(p, task="service_time"): return self.model_metrics(task)
        def t_report(p, scenario_id="demo"):
            pl = dict(self.scenario(scenario_id)); pl["options"] = {**(pl.get("options") or {}), "mc_runs": 100}
            r = self.optimize(pl, p)
            return {"result_id": r["result_id"], "report_markdown": ops.operations_report(r["plan"])}
        def t_approval(p, result_id): return self.request_dispatch_approval(p, result_id)
        rid = {"result_id": {"type": str, "required": True, "max_len": 40}}
        for name, desc, perm, args, fn in [
            ("validate_dataset", "Validate a stored scenario's orders and agents", "predict", sid, t_validate),
            ("forecast_demand", "Next-day parcel demand forecast per zone", "predict", sid, t_forecast),
            ("predict_eta", "Show the travel-time model's registered metrics", "predict", {"task": {"type": str, "required": False, "default": "travel_time", "enum": ["travel_time", "service_time"], "max_len": 20}}, t_eta),
            ("predict_sla_risk", "Estimate SLA miss risk for a scenario plan", "optimize", sid, t_sla),
            ("optimize_dispatch", "Optimise assignment and routes for a scenario", "optimize", {**sid, "mc_runs": {"type": int, "required": False, "default": 100, "min": 0, "max": 500}}, t_opt),
            ("validate_plan", "Show the independent validation report of a stored plan", "read", rid, t_valplan),
            ("compare_plans", "Generate Pareto alternatives for a scenario", "optimize", sid, t_compare),
            ("run_simulation", "Monte-Carlo what-if: extra agents", "simulate", {**sid, "extra_agents": {"type": int, "required": False, "default": 2, "min": 0, "max": 20}, "runs": {"type": int, "required": False, "default": 100, "min": 2, "max": 500}}, t_sim),
            ("analyze_drift", "Feature drift report (demo data windows)", "read", {"task": {"type": str, "required": False, "default": "service_time", "enum": sorted(TASKS), "max_len": 30}}, t_drift),
            ("get_model_metrics", "Registered metrics of a champion model", "read", {"task": {"type": str, "required": False, "default": "service_time", "enum": sorted(TASKS), "max_len": 30}}, t_metrics),
            ("generate_report", "Operations report from verified plan outputs", "optimize", sid, t_report),
            ("request_dispatch_approval", "Create a PENDING human approval request for a plan (does not dispatch)", "optimize", rid, t_approval)]:
            self.tools.register(ToolSpec(name, desc, perm, args, fn))

    # ------------------------------------------------------------------ health
    def health(self) -> dict[str, Any]:
        ok, bad = self.audit.verify_chain()
        return {"status": "ok" if ok else "degraded", "version": vyoma.__version__, "audit_chain_ok": ok, "audit_first_bad_seq": bad, "matrix_cache": self.cache.stats(),
                "routing_provider": self.provider.name, "optional": {"ortools": ortools_engine.available(), "llm_configured": bool(self.settings.ollama_url)},
                "models": self.registry.list_models(), "capabilities_total": len(capabilities.CAPABILITIES)}
