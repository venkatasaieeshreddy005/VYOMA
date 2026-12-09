"""Versioned FastAPI boundary (/api/v1). Thin: authentication, authorisation, limits, error contract; logic lives in services.

NOTE: FastAPI is not installable in the build sandbox, so this module was syntax-checked but its HTTP behaviour was NOT
executed there. ``tests/test_api.py`` exercises it (via FastAPI's TestClient) wherever FastAPI is installed.
"""
from __future__ import annotations

import logging
import secrets
import sys
import threading
import uuid
from contextlib import contextmanager
from typing import Any

from fastapi import Body, Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

import vyoma
from vyoma.core.config import Settings, get_settings
from vyoma.core.errors import VyomaError
from vyoma.core.security import Principal, RateLimiter, authenticate
from vyoma.optimization.capacity import optimise_shifts, plan_slot_capacity
from vyoma.orchestration import capabilities
from vyoma.orchestration.services import VyomaEngine
from vyoma.rules import ops

log = logging.getLogger("vyoma")
PREFIX = "/api/v1"


def ensure_keys(settings: Settings) -> Settings:
    """Dev convenience: with no keys configured, mint one ephemeral admin key and show it on the local console only."""
    if settings.api_keys or settings.env != "dev":
        return settings
    key = secrets.token_urlsafe(32)
    print(f"[vyoma] No VYOMA_API_KEYS configured: generated an EPHEMERAL admin key for this process only:\n[vyoma] X-API-Key: {key}", file=sys.stderr)
    from dataclasses import replace
    return replace(settings, api_keys={key: ("dev-admin", "admin")})


def create_app(settings: Settings | None = None, engine: VyomaEngine | None = None) -> FastAPI:
    settings = ensure_keys(settings or get_settings())
    engine = engine or VyomaEngine(settings)
    app = FastAPI(title="VYOMA Intelligence & Operations Engine", version=vyoma.__version__, docs_url="/docs",
                  redoc_url=None, openapi_url="/openapi.json")
    app.state.engine, app.state.settings = engine, settings
    limiter = RateLimiter(settings.rate_limit_per_min)
    ip_limiter = RateLimiter(settings.rate_limit_per_min * 3)
    heavy_slots = threading.BoundedSemaphore(2)

    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_credentials=False, allow_methods=["GET", "POST"],
                       allow_headers=["Authorization", "Content-Type", "X-API-Key", "Idempotency-Key", "X-Request-ID"])

    @app.middleware("http")
    async def guard(request: Request, call_next):  # type: ignore[no-untyped-def]
        trace = uuid.uuid4().hex[:16]
        request.state.trace_id = trace
        try:
            ip_limiter.check(request.client.host if request.client else "unknown")
            if request.method in ("POST", "PUT", "PATCH"):
                cl = request.headers.get("content-length")
                if cl is None:
                    raise VyomaError("INVALID_INPUT", "Content-Length header is required")
                if not cl.isdigit() or int(cl) > settings.max_body_bytes:
                    raise VyomaError("DATASET_TOO_LARGE", "request body too large")
        except VyomaError as exc:
            return JSONResponse(exc.to_dict(trace), status_code=exc.http_status, headers={"X-Request-ID": trace})
        response = await call_next(request)
        response.headers.update({"X-Request-ID": trace, "X-Content-Type-Options": "nosniff", "Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})
        return response

    @app.exception_handler(VyomaError)
    async def _vyoma(request: Request, exc: VyomaError):  # type: ignore[no-untyped-def]
        if exc.code == "INTERNAL_ERROR":
            log.error("internal error trace=%s: %s", getattr(request.state, "trace_id", "-"), exc.message)
        return JSONResponse(exc.to_dict(getattr(request.state, "trace_id", None)), status_code=exc.http_status)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):  # type: ignore[no-untyped-def]
        fields = [{"field": ".".join(str(p) for p in e.get("loc", [])[1:]), "reason": e.get("type", "invalid")} for e in exc.errors()][:20]
        return JSONResponse(VyomaError("INVALID_SCHEMA", "request does not match the schema", fields).to_dict(getattr(request.state, "trace_id", None)), status_code=422)

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException):  # type: ignore[no-untyped-def]
        code = {404: "NOT_FOUND", 401: "UNAUTHORIZED", 403: "FORBIDDEN", 429: "RATE_LIMITED"}.get(exc.status_code, "INVALID_INPUT")
        return JSONResponse(VyomaError(code, "request could not be served").to_dict(getattr(request.state, "trace_id", None)), status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):  # type: ignore[no-untyped-def]
        trace = getattr(request.state, "trace_id", "-")
        log.exception("unhandled error trace=%s", trace)  # full detail stays in the server log only
        return JSONResponse(VyomaError("INTERNAL_ERROR", "an internal error occurred").to_dict(trace), status_code=500)

    def auth(x_api_key: str | None = Header(default=None), authorization: str | None = Header(default=None)) -> Principal:
        key = x_api_key or (authorization[7:] if authorization and authorization.lower().startswith("bearer ") else None)
        p = authenticate(key, settings.api_keys)
        limiter.check(p.name)
        return p

    @contextmanager
    def heavy():  # type: ignore[no-untyped-def]
        if not heavy_slots.acquire(timeout=1.0):
            raise VyomaError("RATE_LIMITED", "server is busy with other heavy jobs; retry shortly")
        try:
            yield
        finally:
            heavy_slots.release()

    def need(perm: str):  # type: ignore[no-untyped-def]
        def dep(p: Principal = Depends(auth)) -> Principal:
            p.require(perm)
            return p
        return dep

    # ---------------------------------------------------------------- public liveness
    @app.get("/healthz", include_in_schema=False)
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    # ---------------------------------------------------------------- read endpoints
    @app.get(f"{PREFIX}/health")
    def health(p: Principal = Depends(need("read"))) -> dict[str, Any]:
        return engine.health()

    @app.get(f"{PREFIX}/capabilities")
    def caps(p: Principal = Depends(need("read"))) -> dict[str, Any]:
        return {"capabilities": capabilities.as_dicts()}

    @app.get(f"{PREFIX}/capabilities/{{cid}}")
    def cap(cid: str, p: Principal = Depends(need("read"))) -> dict[str, Any]:
        if cid not in capabilities.BY_ID:
            raise VyomaError("NOT_FOUND", "unknown capability")
        return capabilities.as_dicts()[[c.id for c in capabilities.CAPABILITIES].index(cid)]

    @app.get(f"{PREFIX}/results/{{rid}}")
    def result(rid: str, p: Principal = Depends(need("read"))) -> dict[str, Any]:
        return engine.get_result(rid)

    @app.get(f"{PREFIX}/traces/{{tid}}")
    def trace(tid: str, p: Principal = Depends(need("read"))) -> dict[str, Any]:
        return engine.audit.get_trace(tid)

    @app.get(f"{PREFIX}/models")
    def models(p: Principal = Depends(need("read"))) -> dict[str, Any]:
        return {"models": engine.registry.list_models()}

    @app.get(f"{PREFIX}/models/{{task}}/metrics")
    def metrics(task: str, p: Principal = Depends(need("read"))) -> dict[str, Any]:
        return engine.model_metrics(task)

    @app.get(f"{PREFIX}/forecast/demand")
    def forecast(p: Principal = Depends(need("predict"))) -> dict[str, Any]:
        return engine.forecast_demand()

    @app.get(f"{PREFIX}/reports/{{rid}}", response_class=PlainTextResponse)
    def report(rid: str, p: Principal = Depends(need("read"))) -> str:
        r = engine.get_result(rid)
        if r["kind"] != "optimize" or r["response"].get("mode") != "single":
            raise VyomaError("INVALID_INPUT", "reports are available for single-plan optimisation results")
        return ops.operations_report(r["response"]["plan"])

    # ---------------------------------------------------------------- compute endpoints
    @app.post(f"{PREFIX}/data/validate")
    def validate(payload: dict[str, Any] = Body(...), p: Principal = Depends(need("predict"))) -> dict[str, Any]:
        return engine.validate_dataset(payload)

    @app.post(f"{PREFIX}/predict/{{task}}")
    def predict(task: str, payload: dict[str, Any] = Body(...), p: Principal = Depends(need("predict"))) -> dict[str, Any]:
        return engine.predict(task, payload.get("rows"))

    @app.post(f"{PREFIX}/scenarios/{{sid}}")
    def put_scenario(sid: str, payload: dict[str, Any] = Body(...), p: Principal = Depends(need("optimize"))) -> dict[str, Any]:
        return engine.put_scenario(sid, payload, p)

    @app.post(f"{PREFIX}/optimize")
    def optimize(payload: dict[str, Any] = Body(...), p: Principal = Depends(need("optimize")), idempotency_key: str | None = Header(default=None)) -> dict[str, Any]:
        with heavy():
            if "scenario_id" in payload and "orders" not in payload:
                payload = {**engine.scenario(payload["scenario_id"]), "options": {**(engine.scenario(payload["scenario_id"]).get("options") or {}), **(payload.get("options") or {})}}
            return engine.optimize(payload, p, idempotency_key)

    @app.post(f"{PREFIX}/plans/validate")
    def validate_plan_ep(payload: dict[str, Any] = Body(...), p: Principal = Depends(need("optimize"))) -> dict[str, Any]:
        return engine.validate_external_plan(payload)

    @app.post(f"{PREFIX}/simulate")
    def simulate(payload: dict[str, Any] = Body(...), p: Principal = Depends(need("simulate"))) -> dict[str, Any]:
        with heavy():
            if "scenario_id" in payload and "orders" not in payload:
                payload = {**engine.scenario(payload["scenario_id"]), **{k: v for k, v in payload.items() if k != "scenario_id"}}
            return engine.simulate(payload, p)

    @app.post(f"{PREFIX}/capacity/slots")
    def slots(payload: dict[str, Any] = Body(...), p: Principal = Depends(need("optimize"))) -> dict[str, Any]:
        return plan_slot_capacity(payload["slots"], int(payload["total_agents"]), int(payload.get("slots_per_agent", 2)), float(payload.get("throughput_per_agent", 10.0)), float(payload.get("utilisation_cap", 0.85)))

    @app.post(f"{PREFIX}/capacity/shifts")
    def shifts(payload: dict[str, Any] = Body(...), p: Principal = Depends(need("optimize"))) -> dict[str, Any]:
        return optimise_shifts({int(k): int(v) for k, v in payload["required"].items()}, payload["patterns"])

    @app.post(f"{PREFIX}/rules/{{name}}")
    def rules(name: str, payload: dict[str, Any] = Body(...), p: Principal = Depends(need("predict"))) -> dict[str, Any]:
        table = {"consolidate": lambda d: ops.consolidate_parcels(d["orders"], int(d.get("max_units", 40))), "support": lambda d: ops.classify_support(str(d["text"])),
                 "exception": lambda d: ops.recommend_exception(d["reason"], int(d.get("attempt_no", 1)), d.get("failure_risk"), bool(d.get("cod", False))),
                 "return-workflow": lambda d: ops.return_workflow(d["state"], int(d["days_since_delivery"]), d["category"], d.get("policy")),
                 "branch-performance": lambda d: ops.branch_performance(d["branches"]), "warehouse-load": lambda d: ops.warehouse_load({int(k): float(v) for k, v in d["hourly_parcels"].items()}, {int(k): int(v) for k, v in d["staff_per_hour"].items()})}
        if name not in table:
            raise VyomaError("NOT_FOUND", f"unknown rule; available: {sorted(table)}")
        try:
            return table[name](payload)
        except (KeyError, TypeError, ValueError) as exc:
            raise VyomaError("INVALID_SCHEMA", "rule payload is missing or has malformed fields") from exc

    @app.post(f"{PREFIX}/monitoring/drift")
    def drift(payload: dict[str, Any] = Body(...), p: Principal = Depends(need("read"))) -> dict[str, Any]:
        return engine.drift(payload.get("task", ""), payload.get("reference"), payload.get("current"))

    # ---------------------------------------------------------------- human approvals & copilot
    @app.post(f"{PREFIX}/approvals")
    def approval_request(payload: dict[str, Any] = Body(...), p: Principal = Depends(need("optimize"))) -> dict[str, Any]:
        return engine.request_dispatch_approval(p, str(payload.get("result_id", "")))

    @app.get(f"{PREFIX}/approvals/{{aid}}")
    def approval_get(aid: str, p: Principal = Depends(need("read"))) -> dict[str, Any]:
        return engine.audit.get_approval(aid)

    @app.post(f"{PREFIX}/approvals/{{aid}}/decision")
    def approval_decide(aid: str, payload: dict[str, Any] = Body(...), p: Principal = Depends(need("approve_action"))) -> dict[str, Any]:
        if not isinstance(payload.get("approve"), bool):
            raise VyomaError("INVALID_INPUT", "'approve' must be true or false")
        return engine.decide_approval(p, aid, payload["approve"])

    @app.post(f"{PREFIX}/copilot/chat")
    def chat(payload: dict[str, Any] = Body(...), p: Principal = Depends(need("copilot"))) -> dict[str, Any]:
        with heavy():
            return engine.copilot.handle(p, payload.get("message"))

    # ---------------------------------------------------------------- admin
    @app.post(f"{PREFIX}/admin/train/{{task}}")
    def train(task: str, payload: dict[str, Any] = Body(default={}), p: Principal = Depends(need("train"))) -> dict[str, Any]:
        with heavy():
            return engine.train_synthetic(task, p, int(payload.get("seed", 2026)))

    @app.post(f"{PREFIX}/admin/models/{{task}}/{{version}}/compare")
    def compare(task: str, version: str, p: Principal = Depends(need("promote_model"))) -> dict[str, Any]:
        with heavy():
            return engine.compare_challenger(task, version, p)

    @app.post(f"{PREFIX}/admin/models/{{task}}/{{version}}/promote")
    def promote(task: str, version: str, payload: dict[str, Any] = Body(...), p: Principal = Depends(need("promote_model"))) -> dict[str, Any]:
        return engine.promote_model(task, version, p, payload.get("human_approved") is True, payload.get("comparison_id"))

    @app.post(f"{PREFIX}/admin/models/{{task}}/rollback")
    def rollback(task: str, payload: dict[str, Any] = Body(...), p: Principal = Depends(need("rollback_model"))) -> dict[str, Any]:
        return engine.rollback_model(task, p, payload.get("human_approved") is True)

    @app.get(f"{PREFIX}/admin/audit")
    def audit(limit: int = 100, p: Principal = Depends(need("view_audit"))) -> dict[str, Any]:
        ok, bad = engine.audit.verify_chain()
        return {"chain_ok": ok, "first_bad_seq": bad, "entries": engine.audit.entries(min(max(limit, 1), 500))}

    from vyoma.api.intelligence import router as intelligence_router
    app.include_router(intelligence_router)
    return app

