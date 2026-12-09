# Configuration (environment variables / `.env` in the working directory)
| Variable | Default | Meaning |
|---|---|---|
| `VYOMA_ENV` | `dev` | `dev`, `test`, `prod`. `prod` requires API keys and disables interactive docs. `dev` with no keys mints an **ephemeral admin key printed once to the local console**. |
| `VYOMA_API_KEYS` | empty | `name:role:key;name2:role:key`. roles viewer/operator/admin; key >= 24 chars, not a placeholder. Generate with `python -m vyoma.cli keys`. |
| `VYOMA_SIGNING_KEY` | auto | HMAC key for model manifests (>= 24 chars). If empty a random 32-byte key is stored in `VYOMA_STATE_DIR/signing.key`. |
| `VYOMA_HOST` / `VYOMA_PORT` | `127.0.0.1` / `8000` | bind address. Non-loopback needs `VYOMA_ALLOW_NONLOCAL_BIND=1` (set only inside the container). |
| `VYOMA_STATE_DIR` | `.vyoma` | SQLite audit DB, signing key, experiment log |
| `VYOMA_ARTIFACTS_DIR` | `artifacts` | model registry root (`models/<task>/<version>`) |
| `VYOMA_DATASETS_DIR` | `datasets` | root for confined dataset reads |
| `VYOMA_CORS_ORIGINS` | localhost:3000 | comma list; `*` rejected |
| `VYOMA_MAX_BODY_BYTES` / `VYOMA_MAX_ORDERS` | 5 MiB / 2000 | request limits |
| `VYOMA_RATE_LIMIT_PER_MIN` | 120 | per principal (3x per IP) |
| `VYOMA_SOLVER_TIME_LIMIT_S` | 20 | default solve budget (client value clamped to 0.5..120; alternatives <= 20 s each) |
| `VYOMA_ROAD_GRAPH` | empty | JSON road graph file -> `ROAD_GRAPH` matrices (see `.env.example`) |
| `VYOMA_OLLAMA_URL` / `VYOMA_OLLAMA_MODEL` | empty | optional local LLM; loopback hosts only; empty = rule-based copilot |
| `VYOMA_DOCS` | `1` | `0` disables interactive docs |
Native Windows: `$env:VYOMA_STATE_DIR="C:\vyoma\state"` (session-scoped) or edit `.env`. Never commit `.env`.
