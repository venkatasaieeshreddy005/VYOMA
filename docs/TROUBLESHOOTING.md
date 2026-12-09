# Troubleshooting
| Symptom | Cause / fix |
|---|---|
| `python` not found (Windows) | Install Python 3.11+ from python.org (per-user install, no admin). Re-open PowerShell. |
| `ModuleNotFoundError: vyoma` | Run from the project root and set `$env:PYTHONPATH="src"` (the PowerShell scripts do this) or `pip install -e .`. |
| `pip install` fails on a pinned version | Pins could not be resolved offline when this was built. Relax the specific pin (keep the major/minor), re-run `python -m unittest`, then update the pin. |
| `INVALID_INPUT: API key ... placeholder or shorter than 24` | Generate keys: `python -m vyoma.cli keys` and paste into `.env`. |
| API starts but every call is 401 | Send `X-API-Key: <key>`; in `dev` with no keys, use the ephemeral key printed to the console at startup. |
| `Refusing to bind a non-loopback address` | Intended. Keep `VYOMA_HOST=127.0.0.1` natively. Containers set the override themselves. |
| Docker: unreachable on `localhost:8000` | Check `.env` does not matter for host (compose pins it), `docker compose ps` health, and `docker compose logs`. `prod` needs `VYOMA_API_KEYS`. |
| `MODEL_NOT_AVAILABLE` | No champion yet: `train` then `promote ... --i-approve` (the PowerShell `run_demo.ps1` does this). Service/travel time fall back to documented rules with `fallback_used=true`. |
| `INTEGRITY_ERROR: artifact checksum mismatch` | The file changed after registration, or the signing key changed (`.vyoma/signing.key` deleted?). Re-register the model; never edit artifacts. |
| `ROUTING_PROVIDER_UNAVAILABLE` | `require_road=true` but no road graph is configured (`VYOMA_ROAD_GRAPH`) or points are > 500 m from the graph. |
| Plan status `BEST_FOUND` with unassigned `SOLVER_LIMIT` | Search budget too short for the instance: raise `time_limit_s`. |
| Many `NO_CAPACITY` unassigned | The fleet is saturated; see each order's `suggestion` (add an agent, later slot). Use `/simulate` for what-ifs. |
| Slow `train` on a small laptop | Training uses 1 thread for boosters; synthetic tasks take 1-4 s each. Use Colab for large real data. |
| Parquet files rejected | `pip install pyarrow` (optional). CSV works without it. |
| `ResourceWarning`/SQLite file locked on Windows during tests | Close other processes using `.vyoma`; tests use temp dirs. |
