"""SYNTHETIC data generators. Every frame carries ``data_origin = "SYNTHETIC"``.

These generators embed *known* ground-truth processes. Models trained on them are therefore tested for pipeline
correctness and for recovering a known signal; their metrics say NOTHING about real couriers (spec 5.1).
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from vyoma.data.regions import HYDERABAD, Region
from vyoma.features.calendar import WEEKDAY_FACTOR, festival_info, is_monsoon
from vyoma.geospatial.distance import haversine_km

ORIGIN = "SYNTHETIC"


def demand_history(days: int = 420, seed: int = 7, region: Region = HYDERABAD, anchor: date = date(2025, 1, 1), dispersion: float = 12.0) -> pd.DataFrame:
    """Daily parcels per zone: base x weekday x festival x slow trend, negative-binomial noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for zi, (pin, loc, _, _) in enumerate(region.zones):
        base = rng.uniform(6, 22)
        for d in range(days):
            dd = anchor + timedelta(days=d)
            fest = festival_info(dd)[1]
            lam = base * WEEKDAY_FACTOR[dd.weekday()] * fest * (1 + 0.0007 * d) * (1.1 if is_monsoon(dd) else 1.0)
            n = rng.negative_binomial(dispersion, dispersion / (dispersion + lam))
            rows.append({"date": dd, "zone": pin, "parcels": int(n)})
    df = pd.DataFrame(rows)
    df["data_origin"] = ORIGIN
    return df


def service_times(n: int = 6000, seed: int = 11, days: int = 120, anchor: date = date(2026, 3, 1)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    day = rng.integers(0, days, n)
    units = rng.choice([1, 1, 1, 2, 3, 4], n)
    cod = rng.random(n) < 0.3
    gated = rng.random(n) < 0.25
    fragile = rng.random(n) < 0.1
    floor = rng.integers(0, 12, n)
    agent = rng.integers(0, 12, n)
    agent_eff = rng.normal(0, 0.8, 12)
    mu = 4.0 + 1.1 * units + 2.5 * cod + 2.0 * gated + 1.0 * fragile + 0.25 * floor + agent_eff[agent]
    y = mu * rng.lognormal(0, 0.25, n)
    df = pd.DataFrame({"date": [anchor + timedelta(days=int(d)) for d in day], "order_id": [f"S{i}" for i in range(n)], "agent": agent.astype(str), "units": units,
                       "cod": cod.astype(int), "gated": gated.astype(int), "fragile": fragile.astype(int), "floor": floor, "service_min": y})
    df["data_origin"] = ORIGIN
    return df.sort_values("date").reset_index(drop=True)


def travel_legs(n: int = 8000, seed: int = 13, days: int = 120, anchor: date = date(2026, 3, 1), region: Region = HYDERABAD) -> pd.DataFrame:
    """Observed leg minutes = free-flow routing minutes x congestion multiplier (hour, monsoon, noise)."""
    rng = np.random.default_rng(seed)
    z = np.array([[p[2], p[3]] for p in region.zones])
    rows = []
    for i in range(n):
        a, b = rng.integers(0, len(z), 2)
        la, lo = z[a] + rng.normal(0, 0.006, 2), z[b] + rng.normal(0, 0.006, 2)
        km = haversine_km((la[0], la[1]), (lo[0], lo[1])) * 1.35
        base = km / 22.0 * 60.0
        hour = int(rng.integers(8, 21))
        dd = anchor + timedelta(days=int(rng.integers(0, days)))
        rush = 0.45 if 17 <= hour < 20 else 0.30 if 8 <= hour < 11 else 0.05
        mult = (1 + rush + (0.15 if is_monsoon(dd) else 0.0) + 0.002 * km) * rng.lognormal(0, 0.12 + 0.02 * min(km, 10))
        rows.append({"date": dd, "leg_id": f"L{i}", "km": km, "base_min": max(base, 0.3), "hour": hour, "weekday": dd.weekday(), "monsoon": float(is_monsoon(dd)),
                     "origin_zone": int(a), "dest_zone": int(b), "actual_min": max(base, 0.3) * mult})
    df = pd.DataFrame(rows)
    df["data_origin"] = ORIGIN
    return df.sort_values("date").reset_index(drop=True)


def delivery_outcomes(n: int = 12000, seed: int = 17, days: int = 150, anchor: date = date(2026, 3, 1)) -> pd.DataFrame:
    """Binary delivery-failure with known logistic ground truth (about 8% base rate)."""
    rng = np.random.default_rng(seed)
    attempt = rng.choice([1, 1, 1, 1, 2, 3], n)
    first = rng.random(n) < 0.2
    cod = rng.random(n) < 0.3
    gated = rng.random(n) < 0.25
    window = rng.integers(1, 5, n)
    pref_match = rng.random(n) < 0.5
    cust_fail = rng.poisson(0.3, n)
    day = rng.integers(0, days, n)
    z = (-3.2 + 0.7 * (attempt - 1) + 0.5 * first + 0.35 * cod + 0.3 * gated + 0.45 * (window == 1) - 0.5 * pref_match + 0.4 * cust_fail)
    p = 1 / (1 + np.exp(-z))
    y = rng.random(n) < p
    df = pd.DataFrame({"date": [anchor + timedelta(days=int(d)) for d in day], "order_id": [f"F{i}" for i in range(n)], "customer": rng.integers(0, 3000, n).astype(str),
                       "attempt_no": attempt, "first_time": first.astype(int), "cod": cod.astype(int), "gated": gated.astype(int), "window_code": window,
                       "pref_match": pref_match.astype(int), "cust_failures": cust_fail, "failed": y.astype(int)})
    df["data_origin"] = ORIGIN
    return df.sort_values("date").reset_index(drop=True)


def agent_days(n_agents: int = 40, days: int = 120, seed: int = 19, anomaly_rate: float = 0.03, anchor: date = date(2026, 3, 1)) -> pd.DataFrame:
    """Agent-day operating vectors with injected anomalies (label ``injected``) for anomaly-detector evaluation."""
    rng = np.random.default_rng(seed)
    rows = []
    for a in range(n_agents):
        skill = rng.normal(0, 0.03)
        for d in range(days):
            rows.append({"date": anchor + timedelta(days=d), "agent": f"A{a}", "success_rate": float(np.clip(0.93 + skill + rng.normal(0, 0.03), 0.5, 1)),
                         "min_per_stop": float(max(4, rng.normal(14, 2.5))), "gps_far_m": float(abs(rng.normal(60, 40))), "manual_entries": int(rng.poisson(0.4)),
                         "cod_variance": float(abs(rng.normal(0, 15))), "injected": 0})
    df = pd.DataFrame(rows)
    k = max(5, int(len(df) * anomaly_rate))
    idx = rng.choice(len(df), k, replace=False)
    kind = rng.integers(0, 3, k)
    for i, kd in zip(idx, kind):
        if kd == 0: df.loc[i, "gps_far_m"] = rng.uniform(500, 1500)
        elif kd == 1: df.loc[i, ["manual_entries", "min_per_stop"]] = [rng.integers(5, 12), rng.uniform(4, 6)]
        else: df.loc[i, ["cod_variance", "success_rate"]] = [rng.uniform(300, 2000), rng.uniform(0.5, 0.75)]
        df.loc[i, "injected"] = 1
    df["data_origin"] = ORIGIN
    return df


def demo_orders(n: int = 120, seed: int = 2026, region: Region = HYDERABAD) -> list[dict]:
    """The fixed demo scenario (spec 19.1): n synthetic orders across zones and four slots."""
    rng = np.random.default_rng(seed)
    out = []
    w_share = [0.18, 0.18, 0.28, 0.36]
    for i in range(n):
        pin, loc, la, lo = region.zones[int(rng.integers(0, len(region.zones)))]
        w = f"W{int(rng.choice(4, p=w_share)) + 1}"
        r = {"id": f"O{i + 1:03d}", "lat": round(la + float(rng.uniform(-0.012, 0.012)), 6), "lng": round(lo + float(rng.uniform(-0.012, 0.012)), 6), "window": w,
             "units": int(rng.choice([1, 1, 1, 2, 3])), "weight_kg": round(float(rng.uniform(0.2, 9)), 1), "zone": pin, "cod": bool(rng.random() < 0.3),
             "fragile": bool(rng.random() < 0.08), "priority": int(rng.choice([1, 2, 2, 3])), "attempts": int(rng.choice([0, 0, 0, 1, 2]))}
        if rng.random() < 0.05:
            r["requires"] = ["cold"]
        out.append(r)
    return out


def demo_agents(n: int = 12) -> list[dict]:
    out = []
    for j in range(n):
        van = j % 6 == 5
        out.append({"id": f"A{j + 1:02d}", "vehicle": "VAN" if van else "BIKE", "shift_start": "13:00" if j % 4 == 3 else "09:00", "shift_end": "21:00",
                    "capacity_units": 120 if van else 25, "max_stops": 30 if van else 14, "break_min": 30, "break_earliest": 13 * 60, "break_latest": 15 * 60 + 30,
                    "allows": ["large", "cold"] if van else ["large"], "cost_per_km": 8.0 if van else 3.0, "cost_per_hour": 150.0 if van else 120.0, "speed_factor": 1.15 if van else 1.0})
    return out


def returns_from_demand(demand: pd.DataFrame, rate: float = 0.09, lag_days: int = 7, seed: int = 23) -> pd.DataFrame:
    """SYNTHETIC returns: binomial thinning of parcels delivered ``lag_days`` earlier."""
    rng = np.random.default_rng(seed)
    d = demand.sort_values(["zone", "date"]).copy()
    lagged = d.groupby("zone")["parcels"].shift(lag_days).fillna(0).astype(int)
    d["parcels"] = rng.binomial(lagged.values, rate)
    return d.reset_index(drop=True)


def agent_attendance(n: int = 9000, seed: int = 29, days: int = 150, anchor: date = date(2026, 3, 1)) -> pd.DataFrame:
    """SYNTHETIC no-show labels; only operational features (no personal/sensitive attributes)."""
    rng = np.random.default_rng(seed)
    day = rng.integers(0, days, n)
    dd = [anchor + timedelta(days=int(x)) for x in day]
    weekday = np.array([x.weekday() for x in dd])
    monsoon = np.array([float(is_monsoon(x)) for x in dd])
    festival = np.array([float(festival_info(x)[0]) for x in dd])
    prev_abs = rng.poisson(0.6, n)
    tenure = rng.integers(1, 60, n)
    shift_len = rng.choice([6, 8, 10], n)
    z = -3.0 + 0.5 * prev_abs - 0.02 * tenure + 0.15 * (shift_len - 8) + 0.5 * monsoon + 0.5 * (weekday == 0) + 0.3 * festival
    y = rng.random(n) < 1 / (1 + np.exp(-z))
    df = pd.DataFrame({"date": dd, "record_id": [f"R{i}" for i in range(n)], "weekday": weekday, "monsoon": monsoon, "festival": festival, "prev_absences_30d": prev_abs,
                       "tenure_months": tenure, "shift_hours": shift_len, "no_show": y.astype(int)})
    df["data_origin"] = ORIGIN
    return df.sort_values("date").reset_index(drop=True)
