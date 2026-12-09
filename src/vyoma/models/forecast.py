"""Next-day demand forecast from a history frame using the registered demand/returns bundle."""
from __future__ import annotations

import pandas as pd

from vyoma.models.bundle import ModelBundle
from vyoma.models.tasks import _demand_prepare


def forecast_next_day(history: pd.DataFrame, bundle: ModelBundle) -> pd.DataFrame:
    h = history[["date", "zone", "parcels"]].copy()
    h["date"] = pd.to_datetime(h["date"])
    nxt = h["date"].max() + pd.Timedelta(days=1)
    fut = pd.DataFrame({"date": nxt, "zone": sorted(h["zone"].unique()), "parcels": float("nan")})
    full = _demand_prepare(pd.concat([h, fut], ignore_index=True))
    rows = full[full["date"] == nxt].reset_index(drop=True)
    if rows.empty:
        return rows
    out = bundle.predict(rows[bundle.features])
    res = pd.DataFrame({"zone": rows["zone"], "date": nxt.date().isoformat(), "expected": out["prediction"].round(2)})
    if "lower" in out:
        res["lower"], res["upper"] = out["lower"].round(2), out["upper"].round(2)
    res["ood"] = [o["ood"] for o in out["ood"]]
    return res
