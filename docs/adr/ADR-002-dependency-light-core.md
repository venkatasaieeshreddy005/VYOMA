# ADR-002 Dependency-light core with optional accelerators

**Status:** accepted

**Context.** The build sandbox had no network; pip could not install FastAPI, OR-Tools, LightGBM, SimPy, pytest. Users have CPU laptops.

**Decision.** Core algorithms use numpy/pandas/scikit-learn/scipy only. OR-Tools, LightGBM, XGBoost, CatBoost, pyarrow are optional, auto-detected, and guarded; tests use unittest (pytest-compatible).

**Consequences.** Everything central is executable and tested; optional paths are labelled unexecuted. Native solver may be weaker than OR-Tools at scale (must be benchmarked on real instances).
