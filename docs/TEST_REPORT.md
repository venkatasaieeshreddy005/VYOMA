# Test report (exact, from the build run)

Command: `PYTHONPATH=src python -m unittest discover -s tests -t .` on Linux, **Python 3.12**, numpy 2.x / pandas 3.x / scikit-learn 1.9 / scipy 1.18 (newer than the pinned versions), 1 CPU, no network.
Result: **240 tests ran - 226 passed - 14 skipped - 0 failed - 48.8 s**. The suite also passed with `DeprecationWarning` promoted to an error. Nothing below is marked passed unless it ran.

| Module | Tests | Skipped | Covers |
|---|---|---|---|
| test_core | 17 | 0 | config/secret rules, auth, RBAC, safe_join (incl. symlink), rate limiter, redaction, audit hash-chain tamper detection, fail-closed audit |
| test_data | 22 | 0 | row-level validation edge matrix, ingestion limits/sniffing/traversal, leakage audits, license gate, catalogue honesty, synthetic determinism |
| test_geo | 14 | 0 | haversine, road-graph shortest paths, one-way/unreachable/disconnected, snap failure, fallback labelling, `require_road`, cache |
| test_optimization | 35 | 0 | exact-vs-heuristic gap, status semantics, capacity/window/vehicle/unreachable/no-agent reasons, frozen orders, breaks, lateness, determinism, **12 validator mutations**, pickup/delivery, 40-instance fuzz, Monte-Carlo, Pareto, "invalid plan never returned" |
| test_capacity | 7 | 0 | slot and shift MILPs vs brute force |
| test_models | 36 | 0 | training pipeline, leakage perturbation test, conformal/CQR coverage, calibration, OOD, metrics, bootstrap, explainability, anomaly, drift, champion/challenger, shadow, registry (signing, tamper, rollback, RBAC) |
| test_simulation | 13 | 0 | scheduler, hand-computed deterministic day, seeds, scenarios, validation |
| test_rules | 10 | 0 | all deterministic rules |
| test_copilot | 19 | 0 | allowlist, arg validation, RBAC, injection, budget, timeout, error containment, grounding, Ollama loopback |
| test_services | 22 | 0 | end-to-end train->promote->predict->optimise->trace, governance, approvals, idempotency, limits |
| test_jobs | 7 | 0 | checkpoint/resume, corrupt/incomplete units, import, real-dataset job with license/checksum gates |
| test_security | 18 | 0 | static Docker/compose policy, secret scan, dangerous-primitive lint, abuse cases |
| test_capability_registry | 5 | 0 | evidence references exist; no overstated statuses |
| **test_api** | 12 | **12** | HTTP auth/RBAC/limits/CORS/headers/contract - **skipped: FastAPI/httpx not installed** |
| **test_ortools_engine** | 3 | **2** | OR-Tools engine - **skipped: ortools not installed** (the fallback-guard test ran) |

## Additional ad-hoc checks (reproducible, not part of the suite)
* **API handler execution against a FastAPI stub:** 27 of the 29 route handlers (all except `GET /healthz` and `GET /approvals/{id}`) were called directly (auth dependencies bypassed): correct results and error codes; the unhandled-exception handler leaked nothing. This is *not* HTTP-level evidence.
* **Fuzz campaign:** 460 random instances (breaks, pickup/delivery, lateness, balance/slack weights) through solver + validator: 0 violations (the suite's 40-instance fuzz is the committed subset).
* **Reproducibility (AT-009):** retraining all 7 tasks from scratch reproduced all 96 compared metric values bit-for-bit (max abs diff 0.0) and identical split manifests.
* **Solver convergence study:** measured pruning vs no-pruning and local-search time-boxing on the 120-order demo; defaults chosen from it (`solver.py` comments).
* **Syntax compatibility:** a tokenizer scan found no Python-3.12-only syntax (the container targets 3.11); not run on 3.11.

## Specification acceptance tests (AT-001 .. AT-014)
| AT | Status | Note |
|---|---|---|
| 001 provenance | partial | synthetic entry complete (source, license, schema via data card); real datasets have **no checksum** because none was downloaded; their licenses are unverified |
| 002 leakage | pass | `audit_split`, perturbation test |
| 003 baseline | pass | every ML task has baselines + report |
| 004 model packaging | partial | load + schema check tested in-process and from a fresh extracted copy (see below); not tested on a separate clean Windows environment |
| 005 uncertainty | pass* | coverage/width reported on untouched test - *synthetic data |
| 006 route feasibility | pass | validator on every returned plan; mutation + fuzz |
| 007 unassigned orders | pass | every order routed or listed with a reason |
| 008 solver status | pass | semantics tested |
| 009 reproducibility | pass* | training bit-for-bit; optimisation reproducible for fixed seed + iteration limits, **not** for wall-clock-limited runs |
| 010 copilot safety | pass | rule-based path; Ollama path tested with fakes only |
| 011 governance | pass | identical challenger rejected; human approval required |
| 012 security | partial | enforced and tested at service level; HTTP-level tests skipped here |
| 013 CPU inference | partial | latency measured (about 8 ms per 1,000 rows on the 1-CPU sandbox); memory not measured on a 16 GB laptop |
| 014 end-to-end fresh env | partial | demo executed from a fresh extraction of the shipped ZIP in this sandbox; not on Windows |

## Not run / not verified
Docker build and health check; Windows PowerShell scripts; native Windows install; Colab notebooks; OR-Tools/LightGBM/XGBoost/CatBoost/SHAP/Ollama paths; pinned dependency versions; Python 3.11; any real dataset; HTTP layer.
