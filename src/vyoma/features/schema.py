"""Feature-store contract (spec 6.3): name, dtype, unit, availability, source, transform version, missing policy."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from vyoma.core.errors import VyomaError

FEATURE_SCHEMA_VERSION = "1"


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    dtype: str  # "float" | "int" | "category_code"
    unit: str
    available_at: str  # when the value is known relative to the prediction time
    source: str
    missing_policy: str = "reject"  # reject | fill_median (median fitted on train only)


def check_frame(df: pd.DataFrame, specs: list[FeatureSpec]) -> None:
    """Fail on missing columns or all-null columns (spec edge matrix: feature schema mismatch / all-null feature)."""
    missing = [s.name for s in specs if s.name not in df.columns]
    if missing:
        raise VyomaError("INVALID_SCHEMA", "feature schema mismatch", {"missing_features": missing})
    allnull = [s.name for s in specs if df[s.name].isna().all()]
    if allnull:
        raise VyomaError("INVALID_SCHEMA", "feature column is entirely null", {"features": allnull})
