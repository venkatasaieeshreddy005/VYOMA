"""Task definitions: target, leakage-safe feature builders, baselines, candidates, ablation groups."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from vyoma.features.calendar import calendar_frame
from vyoma.models import baselines as B


@dataclass
class TaskSpec:
    task_id: str
    capability: str
    kind: str  # regression | classification
    target: str
    time_col: str
    id_col: str
    features: list[str]
    groups: dict[str, list[str]]
    prepare: Callable[[pd.DataFrame], pd.DataFrame]
    baselines: Callable[[], dict[str, object]]
    primary: str  # mae | wape | pr_auc
    unit: str = ""
    base_col: str | None = None
    count_target: bool = False
    subgroup_cols: list[str] = field(default_factory=list)
    min_improvement: float = 0.03  # predeclared relative improvement required over the best baseline
    limitations: list[str] = field(default_factory=list)
    precision_floor_mult: float = 2.0


def _demand_prepare(df: pd.DataFrame) -> pd.DataFrame:
    d = df.sort_values(["zone", "date"]).reset_index(drop=True).copy()
    d["date"] = pd.to_datetime(d["date"])
    g = d.groupby("zone")["parcels"]
    # every history feature uses ONLY values strictly before the forecast day (shift(1) first)
    d["lag1"], d["lag7"], d["lag14"] = g.shift(1), g.shift(7), g.shift(14)
    s1 = g.shift(1)
    d["roll7"] = s1.groupby(d["zone"]).transform(lambda s: s.rolling(7).mean())
    d["roll28"] = s1.groupby(d["zone"]).transform(lambda s: s.rolling(28).mean())
    cal = calendar_frame(d["date"])
    d = pd.concat([d, cal], axis=1)
    d["zone_code"] = d["zone"].astype("category").cat.codes
    d["row_id"] = d["zone"].astype(str) + "|" + d["date"].dt.strftime("%Y-%m-%d")
    return d.dropna(subset=["lag1", "lag7", "lag14", "roll7", "roll28"]).reset_index(drop=True)


def _service_prepare(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["agent_code"] = d["agent"].astype(str).str.replace(r"\D", "", regex=True).replace("", "0").astype(int)
    return d.reset_index(drop=True)


DEMAND = TaskSpec(
    "demand", "AI-01", "regression", "parcels", "date", "row_id",
    ["lag1", "lag7", "lag14", "roll7", "roll28", "weekday", "dom", "month", "festival", "post_festival", "monsoon", "zone_code"],
    {"lags": ["lag1", "lag7", "lag14"], "rolling": ["roll7", "roll28"], "calendar": ["weekday", "dom", "month", "festival", "post_festival", "monsoon"], "zone": ["zone_code"]},
    _demand_prepare, lambda: {"seasonal_naive_lag7": B.NaiveColumn("lag7"), "moving_average_7d": B.NaiveColumn("roll7"), "zone_weekday_mean": B.GroupMean(["zone_code", "weekday"])},
    "wape", "parcels/day (1-day-ahead)", count_target=True, subgroup_cols=["zone_code", "festival"],
    limitations=["1-day-ahead horizon only", "festival calendar is an assumed demo table, not sourced holiday data"])

SERVICE = TaskSpec(
    "service_time", "AI-02", "regression", "service_min", "date", "order_id",
    ["units", "cod", "gated", "fragile", "floor", "agent_code"],
    {"package": ["units", "fragile"], "access": ["gated", "floor"], "payment": ["cod"], "agent": ["agent_code"]},
    _service_prepare, lambda: {"global_median": B.Constant("median"), "legacy_rule_5_plus_units": B.RuleLinear("units", 5.0, 1.0)},
    "mae", "minutes", subgroup_cols=["units", "gated"], limitations=["agent_code is an identifier, not a personal trait; unseen agents are flagged OOD only by range"])

TRAVEL = TaskSpec(
    "travel_time", "AI-03", "regression", "actual_min", "date", "leg_id",
    ["base_min", "km", "hour", "weekday", "monsoon", "origin_zone", "dest_zone"],
    {"time_of_day": ["hour", "weekday"], "weather": ["monsoon"], "geography": ["origin_zone", "dest_zone", "km"]},
    lambda d: d.reset_index(drop=True),
    lambda: {"routing_free_flow": B.NaiveColumn("base_min"), "routing_x_median_congestion": B.ScaledColumn("base_min")},
    "mae", "minutes", base_col="base_min", subgroup_cols=["hour", "monsoon"], limitations=["trained on SYNTHETIC congestion; no live traffic"])

FAILURE = TaskSpec(
    "delivery_failure", "AI-04", "classification", "failed", "date", "order_id",
    ["attempt_no", "first_time", "cod", "gated", "window_code", "pref_match", "cust_failures"],
    {"history": ["attempt_no", "first_time", "cust_failures"], "payment": ["cod"], "access": ["gated"], "slot": ["window_code"], "preference": ["pref_match"]},
    lambda d: d.reset_index(drop=True),
    lambda: {"prevalence": B.Constant("mean"), "rule_score": B.RuleScore({"attempt_no": 0.5, "first_time": 0.5, "cust_failures": 0.4, "cod": 0.3, "gated": 0.3})},
    "pr_auc", "probability", subgroup_cols=["window_code", "cod"], limitations=["labels are SYNTHETIC with a known logistic ground truth"])

NOSHOW = TaskSpec(
    "agent_no_show", "AI-05", "classification", "no_show", "date", "record_id",
    ["weekday", "monsoon", "festival", "prev_absences_30d", "tenure_months", "shift_hours"],
    {"history": ["prev_absences_30d", "tenure_months"], "calendar": ["weekday", "monsoon", "festival"], "shift": ["shift_hours"]},
    lambda d: d.reset_index(drop=True),
    lambda: {"prevalence": B.Constant("mean"), "historical_rate_by_prior_absences": B.GroupMean(["prev_absences_30d"], clip=3)},
    "pr_auc", "probability", subgroup_cols=["weekday"],
    limitations=["uses operational history only; never infer or use sensitive personal traits", "labels are SYNTHETIC"])

RETURNS = TaskSpec(**{**DEMAND.__dict__, "task_id": "returns", "capability": "AI-06", "limitations": ["SYNTHETIC returns derived from lagged demand by thinning"]})

TASKS: dict[str, TaskSpec] = {t.task_id: t for t in (DEMAND, SERVICE, TRAVEL, FAILURE, NOSHOW, RETURNS)}
