# API (v1)

Base path `/api/v1` (public liveness: `GET /healthz`). Auth: `X-API-Key: <key>` or `Authorization: Bearer <key>`. Interactive docs: `/api/v1/docs` (disabled when `VYOMA_ENV=prod`).
Bodies are JSON objects validated by the service layer (strict, row-level errors) rather than pydantic models - so OpenAPI shows generic objects; schemas are documented here and enforced in `data/schemas.py`.

**Roles:** viewer (read, predict) < operator (+ optimize, simulate, copilot, approve) < admin (+ train, compare/promote/rollback, audit).

## Error contract
```json
{"error": {"code": "INVALID_SCHEMA", "message": "2 invalid order row(s)", "details": [{"row_id": "O7", "reason": "INVALID_COORDINATE: (0,0) null island"}], "trace_id": "9f2c..."}}
```
Codes -> HTTP: INVALID_SCHEMA/INVALID_COORDINATE/INVALID_INPUT/OUT_OF_DISTRIBUTION/INTEGRITY_ERROR 422, DATASET_TOO_LARGE 413, UNAUTHORIZED 401, FORBIDDEN 403, NOT_FOUND 404, RATE_LIMITED 429, NO_FEASIBLE_PLAN/CONFLICT/APPROVAL_REQUIRED 409,
MODEL_NOT_AVAILABLE/ROUTING_PROVIDER_UNAVAILABLE/AUDIT_UNAVAILABLE 503, SOLVER_TIMEOUT 504, INTERNAL_ERROR 500. Never contains stack traces, paths or secrets.

## Routes
| Method + path | Role | Purpose |
|---|---|---|
| `GET /healthz` | public | liveness only (`{"status":"ok"}`) |
| `GET /health` | viewer | audit-chain status, cache stats, models, optional features |
| `GET /capabilities`, `/capabilities/{id}` | viewer | AI-01..25 with evidence-backed status |
| `POST /data/validate` | viewer | validation report; invalid rows quarantined with reasons |
| `POST /predict/{task}` | viewer | tasks: demand, returns, service_time, travel_time, delivery_failure, agent_no_show; `{"rows":[...]}` |
| `GET /forecast/demand` | viewer | next-day zone forecast with intervals (needs a champion) |
| `POST /scenarios/{id}`, `POST /optimize` | operator | store a scenario; optimise (`Idempotency-Key` header supported) |
| `POST /plans/validate` | operator | run the independent validator on any plan |
| `POST /simulate` | operator | Monte-Carlo or paired what-if (`SIMULATION_ESTIMATE`) |
| `POST /capacity/slots`, `/capacity/shifts` | operator | MILP planners |
| `POST /rules/{consolidate,support,exception,return-workflow,branch-performance,warehouse-load}` | viewer | deterministic rules |
| `POST /monitoring/drift` | viewer | PSI/KS drift (demo windows if no data supplied) |
| `GET /results/{id}`, `/traces/{id}`, `/reports/{result_id}`, `/models`, `/models/{task}/metrics` | viewer | retrieval |
| `POST /approvals`, `GET /approvals/{id}`, `POST /approvals/{id}/decision` | operator | human-in-the-loop (decider must differ from requester unless admin) |
| `POST /copilot/chat` | operator | allowlisted-tool copilot |
| `POST /admin/train/{task}` | admin | train on built-in SYNTHETIC data -> CANDIDATE |
| `POST /admin/models/{task}/{version}/compare`, `/promote`, `POST /admin/models/{task}/rollback` | admin | gated lifecycle; promotion body `{"human_approved": true, "comparison_id": "..."}` |
| `GET /admin/audit` | admin | audit entries + chain verification |

## Optimise request (abridged)
```json
{"region": "hyderabad",
 "orders": [{"id":"O1","lat":17.44,"lng":78.40,"window":"W2","units":2,"weight_kg":3.1,"priority":1,"requires":["cold"],"cod":false}],
 "agents": [{"id":"A1","shift_start":"09:00","shift_end":"21:00","capacity_units":25,"max_stops":14,"break_min":30,"break_earliest":780,"break_latest":930,"allows":["large"]}],
 "depots": [{"id":"D1","lat":17.471,"lng":78.444}],
 "options": {"time_limit_s":15,"max_late_min":15,"mc_runs":150,"alternatives":false,"use_models":true,"require_road":false,
             "engine":"native","seed":2026,"weights":{"cost":1,"late":20},"fixed":{"O1":"A1"}}}
```
Windows: `W1..W4` = 09-12, 12-15, 15-18, 18-21 (service *start* must fall inside) or `window_start/window_end` as `HH:MM`. `PICKUP` orders with `paired_with` must precede their delivery on the same route.
Response: `{status, plan:{status, solver:{name,status,runtime_ms,seed,...}, objectives, routes:[{agent_id, stops:[{order_id, arrival, service_start, window..., load_after}], break, geojson}], unassigned_orders:[{order_id, reason, suggestion}], validator:{passed, checks, issues}, robustness, matrix, limitations}, decision_trace_id, model_versions, approval}`.
Solver statuses: `PROVEN_OPTIMAL` (tiny instances only), `FEASIBLE` (search stopped by stall/iteration limit), `BEST_FOUND` (clock ended search), `INFEASIBLE`, `TIMEOUT_NO_SOLUTION`; invalid input -> 4xx `INVALID_*`.

## Prediction response (spec 14.2 shape)
`{request_id, capability_id, status, predictions:[{prediction, uncertainty:{lower,upper,nominal_coverage,observed_test_coverage}, risk_band?, ood, abstain?}], unit, model:{name,version}, fallback_used, evidence:{data_origin,...}, limitations:[...]}`.
`fallback_used=true` when no champion exists and a documented rule is used (service_time, travel_time only).
