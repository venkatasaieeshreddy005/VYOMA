# Known limitations and untested components (read before presenting)

## What was NOT done (and why)
1. **No real-world data was used.** Offline sandbox; no dataset could be downloaded, licenses could not be verified. All ML results are synthetic-controlled. Real-data training code/notebooks exist but were never run on real data.
2. **No local (Hyderabad/Bengaluru) evaluation** of any kind. No OSM road graph was built (needs network + OSMnx); routing used the labelled straight-line x 1.35 fallback and a synthetic grid graph in tests.
3. **Not executed in the build sandbox** (libraries/tools unavailable): FastAPI HTTP layer (`tests/test_api.py` skipped; handlers were executed via a stub), OR-Tools engine, LightGBM/XGBoost/CatBoost candidates, SHAP, SimPy, pytest runner, Docker build/run, Colab notebooks, Ollama integration, Windows PowerShell scripts, Python 3.11 (tests ran on 3.12; a scan found no 3.12-only syntax), the pinned dependency versions (tests ran on newer numpy/pandas/scikit-learn).
4. No Solomon/Gehring-Homberger/Delivering-Data/Amazon benchmark run; solver quality is shown against baselines and exact enumeration on **synthetic** instances only.
5. No causal estimates (DoWhy/EconML not integrated): `CAUSAL_ESTIMATE` is never produced.
6. No dependency vulnerability scan, no penetration test.

## Scientific caveats
* Synthetic ground truth is simple and known; good scores prove pipeline correctness, not generalisation. Some models do not beat baselines (`delivery_failure`, `returns` serve baselines; `demand` gain is not significant on test; `agent_no_show` passes the validation gate but is not significant on test) - this is reported, not hidden.
* Conformal coverage assumes exchangeability between calibration and test; under drift it degrades (visible in the first, season-limited demand experiment). Coverage is re-measured on test and shown beside every interval.
* Travel time is **static per plan** (one representative hour); no time-dependent routing, no live traffic. Windows constrain service *start*.
* Monte-Carlo SLA risk assumes independent lognormal noise per leg/service; no correlated congestion.
* The digital twin is uncalibrated and uses a reactive EDF policy; it is not the batch optimiser and not any real operator.
* Heuristic solver: no optimality guarantee beyond tiny instances; wall-clock-limited runs are not bit-reproducible; at 120 orders results vary by about +/-10% between seeds at 6-10 s budgets (see `EVALUATION.md` benchmark table), so differences between Pareto alternatives smaller than that are noise.
* Matrix size capped at 1,500 points; practical interactive limit is a few hundred orders. Single route per agent per plan (no multi-trip), single day, no split deliveries, no multi-depot *routing* optimisation beyond agent-specific depots.
* Cost figures are estimates from supplied rates; the festival calendar and default service-time formula are assumptions.
* The copilot's LLM path (Ollama) was only tested with fakes; the rule-based path is the verified one. No retrieval/RAG advisor.

## Engineering caveats
* In-memory results/rate-limit/idempotency state (single process). SQLite only; no PostgreSQL/PostGIS.
* Pydantic request models were intentionally not used (validation in `data/schemas.py`), so OpenAPI is generic.
* The legacy SIE was preserved but not run.
