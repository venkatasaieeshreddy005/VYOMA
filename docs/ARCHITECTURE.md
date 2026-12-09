# VYOMA architecture

## 1. Shape: a modular monolith
One Python package (`src/vyoma`), one process, clear module boundaries, no microservices. Dependency direction (spec 13.3):
`api -> orchestration/services -> {data, models, optimization, simulation, ...} -> core`. Domain code never imports FastAPI, and
notebooks call the same functions as the CLI/API. FastAPI is an optional outer shell: the whole engine is usable (and tested)
through `VyomaEngine` without it.

```
 client / CLI / Colab notebook
        |
  api/app.py (auth, RBAC, rate limit, size limit, safe errors)        cli.py / jobs.py
        |                                                                   |
  orchestration/services.py  --- VyomaEngine: wires everything, writes audit + decision traces
   |        |          |            |             |                |
  data/   models/   optimization/  simulation/  registry/      agents/copilot
  (validate, (baseline->  (instance, solver,    (DES twin,   (signed manifests,  (allowlisted tools,
  quarantine) candidates, validator, Pareto,    Monte Carlo) promote/rollback)   approvals)
              conformal)  MILP planners)
        \________ geospatial (matrix providers, cache) ________/      monitoring (drift, champion/challenger)
                              core: config, errors, security, audit (SQLite hash chain)
```

## 2. Request lifecycle for `optimize` (what to narrate in an interview)
1. **Parse & validate** (`data/schemas.py`): every row checked; bad rows rejected with row ids (strict) or quarantined (lenient). Nothing is silently fixed.
2. **Travel matrix** (`geospatial/matrix.py`): road graph if configured, otherwise a *labelled* straight-line x 1.35 fallback; `require_road=true` refuses the fallback. Cached by (graph version, profile, coordinates).
3. **Optional ML inputs** (`use_models`): service-time model fills missing service minutes; travel-time model rescales matrix minutes. Both are SYNTHETIC-trained here and say so in the plan's limitations.
4. **Instance** (`optimization/model.py`): typed problem + static eligibility pre-check (impossible orders get a reason code before any search).
5. **Solve** (`optimization/solver.py`): construct -> local search -> LNS, bounded by time/iterations/stall; tiny instances are enumerated exactly (`PROVEN_OPTIMAL`).
6. **Plan** (`optimization/plan.py`): explicit schedule events per stop, break events, unassigned orders with reason + human-reviewed relaxation suggestion.
7. **Independent validation** (`optimization/validator.py`): re-checks the *output events* from first principles. If it fails, the plan is discarded (`INTERNAL_ERROR`) - an invalid plan is never returned as feasible.
8. **Robustness** (`analysis.monte_carlo_plan`): replay the fixed sequences under random travel/service noise -> expected SLA misses with an interval (`SIMULATION_ESTIMATE`).
9. **Decision trace + audit**: input SHA-256, model versions, solver config, matrix metadata, validator result, plan hash. Human approval is a separate, authenticated step.

## 3. Folder & file guide
| Path | Purpose |
|---|---|
| `core/config.py` | env-based settings; rejects placeholder secrets/wildcard CORS; loopback default |
| `core/security.py` | constant-time key auth, RBAC permissions, `safe_join`, rate limiter, PII redaction |
| `core/audit.py` | SQLite append-only audit with **hash chain**, decision traces, approvals |
| `core/errors.py` | stable error codes + HTTP mapping (safe messages only) |
| `data/schemas.py` | `Order/Agent/Depot`, strict validation, quarantine |
| `data/ingestion.py` | safe CSV/Parquet reading: ext allowlist, size/row caps, content sniffing, path confinement |
| `data/provenance.py` | dataset catalogue, **license gate**, SHA-256, data cards |
| `data/splits.py` | chronological/group splits, **leakage audit**, split manifests |
| `data/synthetic.py` | labelled-SYNTHETIC generators with known ground truth |
| `features/` | calendar features, feature-store contract |
| `models/tasks.py` | the six prediction tasks (target, leakage-safe features, baselines, ablation groups) |
| `models/training.py` | the training/evaluation pipeline (section 5) + anomaly detector |
| `models/bundle.py` | deployable bundle: estimator + intervals + calibrator + OOD + metadata |
| `uncertainty/` | split conformal + CQR, probability calibration, OOD/abstention |
| `explainability/local.py` | permutation importance, occlusion explanations |
| `geospatial/` | haversine, road-graph provider (scipy Dijkstra), matrix cache, GeoJSON |
| `optimization/model.py` | instance, `simulate_route` (all hard constraints), objective |
| `optimization/solver.py` | insertion + local search + LNS + exact enumeration |
| `optimization/validator.py` | independent plan validator |
| `optimization/analysis.py` | baselines, Monte-Carlo robustness, Pareto |
| `optimization/capacity.py` | slot-quota and shift-roster MILPs |
| `optimization/ortools_engine.py` | optional OR-Tools engine (**unexecuted here**) |
| `simulation/des.py` | discrete-event digital twin |
| `causal/evidence.py` | evidence classes, identifiability checklist, observational association |
| `registry/` | signed model registry, JSONL experiment tracker |
| `monitoring/drift.py` | PSI/KS drift, champion/challenger gates, shadow mode |
| `agents/copilot.py` | safe copilot |
| `rules/ops.py` | AI-10/11/16/17/19/21-25 deterministic rules |
| `orchestration/` | service layer, capability registry (evidence-backed), demo scenario |
| `api/` | FastAPI app + ASGI factory |
| `jobs.py` | resumable (checkpointed) training jobs, real-dataset jobs |

## 4. Algorithms explained (learning notes)

**Baseline-first modelling.** For each task we fit naive/statistical/rule baselines (seasonal naive, zone x weekday mean, median,
free-flow routing minutes, "5 + units" legacy rule, prevalence, additive rule score) *before* ML. A candidate is only *served* if it
beats the best baseline on validation by a **predeclared margin (3%)**; otherwise the baseline is served and flagged. This is why
`delivery_failure` and `returns` serve baselines in the evaluation: the models did not earn their place.

**Leakage-safe evaluation.** Data are split by *whole days* in time order into train | valid | calib | test. Lag/rolling features use only values strictly before the forecast day
(`shift(1)` first); a unit test perturbs the final day's target and proves earlier features do not change. `audit_split` proves
no time overlap and no shared groups. Test is read once for headline numbers.

**Gradient-boosted trees (GBDT).** Ensembles of shallow decision trees fitted sequentially to the residual errors of the previous trees.
Strong on tabular data, CPU-friendly. The code uses scikit-learn's `HistGradientBoosting*` (histogram binning -> fast) and
auto-adds LightGBM / XGBoost / CatBoost if installed. A linear/Poisson model is always a competing candidate.

**Quantile regression + conformal prediction (CQR).** Two GBDTs predict the 5% and 95% quantiles; a *calibration* partition measures how often reality falls outside; the
conformal step widens the interval by exactly the amount needed to reach the nominal coverage on that partition (finite-sample corrected). **Coverage is then re-measured on the untouched test partition** and reported (e.g. 0.89-0.90 for a nominal 0.90).
A nominal 90% interval is *not* assumed to be 90% calibrated.

**Probability calibration.** A classifier's raw score is not a probability. Platt scaling (logistic fit on the score) or isotonic regression is fitted on the
calibration partition; the better by validation Brier is kept. ECE and a reliability table are reported (e.g. delivery-failure ECE 0.127 -> 0.009).

**OOD / abstention.** Per-feature training-range box + Mahalanobis distance. Out-of-range rows get `INSUFFICIENT_EVIDENCE` instead of a falsely precise number.

**VRPTW heuristic (why it is built this way).** Exact VRPTW is NP-hard; production solvers use heuristics. (1) *Insertion*: place each order at its cheapest feasible position over all routes; (2) *local search*: relocate/swap/2-opt while improving;
(3) *LNS (ruin & recreate)*: repeatedly remove a related cluster of orders (Shaw relatedness: nearby in travel time) and re-insert greedily with noise; keep improvements. Every candidate is checked by `simulate_route`, so the
search never leaves the feasible region. Measured: it matched the exact optimum on all 20 tiny instances and beat baselines by 25-40% cost on synthetic benchmarks (`docs/EVALUATION.md`).
Search is seeded; results are reproducible for fixed seed + iteration limits (wall-clock limits can change the trajectory).

**Why not OR-Tools by default?** OR-Tools is excellent but was not installable/verifiable in the build environment, and the native engine lets every hard constraint (breaks, precedence, lateness policy) be tested here. OR-Tools remains an optional
engine; whatever it returns is re-simulated and re-validated, or the system falls back to native.

**Independent validator.** Different code path from the solver: it checks inequalities on the plan's *events* (arrival >= previous end + travel, start within window, load at every stop, break inside its window and between stops, shift end, precedence, every
order exactly once, reported distance/cost match the matrix). 12 mutation tests prove each corruption is caught.

**Pareto.** Five policy alternatives (cost, SLA, balanced, workload, robust) are produced by different objective weights, validated, scored on a *vector* (cost, expected SLA misses, unassigned, utilisation spread) and filtered by dominance. Units are never summed.
With short budgets, search noise can be comparable to differences between alternatives (visible in the demo) - run longer for decisions.

**MILPs.** Slot quotas and shift rosters are small integer programs solved to proven optimality by HiGHS via `scipy.optimize.milp`; tests compare them with brute force.

**Discrete-event simulation.** A heap-ordered event scheduler (~40 lines) drives reactive earliest-deadline dispatch with capacity, reloads, breakdowns, depot closure; many seeded runs -> mean and t-interval; what-ifs use common random numbers (paired) for lower variance.
Validated against hand-computed single-agent cases. It is uncalibrated: every result is labelled `SIMULATION_ESTIMATE`.

**Evidence labels.** `CAUSAL_ESTIMATE` is intentionally never produced (no DoWhy/EconML, no defensible identification design). What-ifs are `SIMULATION_ESTIMATE`; stratified comparisons are `OBSERVATIONAL_ASSOCIATION`.

## 5. Model-training pipeline (`models/training.py`)
prepare features -> data gate (schema, nulls, >=200 rows, learnable target) -> chronological split + leakage audit + split manifest hash -> baselines (valid/test) -> candidates fit on train -> select on valid ->
performance gate -> quantile models + conformal (or calibrator) on calib -> test: headline + paired bootstrap vs best baseline + bootstrap CI + subgroup slices + feature-group ablation + permutation importance + latency -> report JSON + model card.

## 6. Where state lives
SQLite (`.vyoma/vyoma.sqlite`): audit chain, traces, approvals. `artifacts/models/<task>/<version>/`: `model.joblib`, `manifest.json` (HMAC-signed), `report.json`, `model_card.md`, plus `state.json` (champion/previous).
JSONL experiment log. In-memory: results store (last 100), matrix cache, idempotency keys (lost on restart by design).
