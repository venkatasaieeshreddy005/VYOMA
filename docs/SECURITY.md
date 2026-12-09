# Security, privacy and threat model

Scope: a local-first decision-support engine. Default posture: loopback only, authenticated, read-mostly, no outbound network except an *optional loopback* LLM.
**Honest status:** controls below are implemented and tested where marked; HTTP-level behaviour (`tests/test_api.py`) and the Docker build could **not** be executed in the build sandbox (FastAPI/Docker unavailable) - run them on your machine before relying on them.
No professional penetration test or dependency CVE scan (`pip-audit`) was possible offline; run `pip-audit -r requirements.txt` yourself.

## Threats and controls
| Threat | Control | Evidence |
|---|---|---|
| Unauthorised API use | API keys (>=24 chars, placeholders rejected), constant-time compare, RBAC viewer<operator<admin, default-deny permissions, per-principal + per-IP token buckets | `tests/test_core.py`, `test_api.py`* |
| Privilege misuse | train/promote/rollback/delete/audit are admin-only; approvals cannot be self-approved by non-admins | `test_services.py`, `test_models.py::TestRegistry` |
| Malicious/oversized upload | ext allowlist (csv/parquet), size and row caps, content sniffing (zip/binary rejected), chunked reads, no archive extraction (no zip-bomb surface), API body cap + required Content-Length | `test_data.py::TestIngestion`, `test_security.py` |
| Path traversal / arbitrary file access | `safe_join` (resolved-path confinement incl. symlinks, drive letters, NUL); identifiers validated; **no API endpoint accepts a path** (legacy `/train data_uri` removed) | `test_core.py`, `test_models.py::test_path_injection...` |
| Unsafe model loading (pickle/joblib) | one deserialisation site (`ModelRegistry.load`) guarded by HMAC-signed manifest + SHA-256 + type check; policy lint forbids `pickle/joblib.load` elsewhere; no remote model download | `test_models.py::TestRegistry`, `test_security.py::TestCodePolicy` |
| Secret leakage | env/.env (cwd only, never overrides env, git-ignored), keys never logged, PII/secret redaction in logs and copilot prompts, `.dockerignore` excludes `.env`, committed-secret scan test | `test_security.py`, `test_copilot.py` |
| Exception/stack-trace disclosure | stable error contract; unhandled errors -> generic message + trace id; tool failures contained | `test_api.py`*, `test_copilot.py` |
| SQL injection | audit store uses parameterised queries only; no user-built SQL anywhere; copilot has no SQL tool | code review + tests |
| Prompt injection / tool misuse | tool allowlist (12), strict arg schemas, RBAC per tool, budget (5 calls), timeout, user text never concatenated into instructions, injection patterns flagged, LLM output re-validated, LLM summaries must be numerically grounded, **no consequential tool exists** (approval is a request, decided by a human via a separate endpoint) | `test_copilot.py` |
| CORS abuse | explicit origin allowlist, wildcard rejected at startup, no credentials | `test_core.py`, `test_api.py`* |
| Resource exhaustion | max orders/rows/bytes, solver time clamp, runs clamp, max 2 concurrent heavy jobs, rate limits | `test_services.py`, `test_simulation.py` |
| Tampering with history | hash-chained audit log; modified/deleted rows detected; audit failure -> operation refused (fail closed) | `test_core.py::TestAudit` |
| Container escape/privilege | non-root uid 10001, read-only FS, tmpfs /tmp, all caps dropped, no-new-privileges, pids/mem/cpu limits, loopback publish, HEALTHCHECK | `test_security.py::TestDockerPolicy` (static only) |
| Supply chain | pinned requirements, optional extras separate, no network at runtime, no telemetry | `test_security.py` |
| External data exfiltration | no outbound calls except Ollama on loopback (URL host validated); nothing is uploaded; Colab notebooks only mount Drive on request | `test_copilot.py::test_ollama_is_loopback_only` |

## Residual risks (read these)
1. **Signed pickles are still pickles.** The HMAC stops tampering and swapping, not a malicious artifact you yourself trained/registered or import with `job-import`. Only import job folders you produced. If the signing key file (`.vyoma/signing.key`) is stolen, an attacker can forge manifests: protect the state directory.
2. Rate limits/idempotency/result stores are in-memory (single process); a multi-process deployment would need a shared store.
3. API keys are bearer secrets over plain HTTP on loopback; for any remote exposure put TLS in front (not provided). Do not publish the port beyond 127.0.0.1.
4. PII redaction is regex-based best effort. Do not paste personal data into the copilot; orders carry no names/phones by design (extra columns are ignored and reported).
5. SQLite audit chain proves integrity only against casual tampering; an attacker with write access to the DB *and* code can rebuild the chain. Ship logs elsewhere if you need non-repudiation.
6. Dependency CVEs were not scanned (offline). Pins may need security updates.

## Windows/laptop safety (spec 17.3)
No antivirus/firewall/system settings are touched; no admin rights; per-project virtualenv; no execution-policy change (scripts call `.venv\Scripts\python.exe` directly); no background services (the API runs in the foreground; Docker `restart: "no"`); no automatic uploads.
