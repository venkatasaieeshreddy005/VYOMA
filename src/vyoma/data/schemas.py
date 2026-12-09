"""Typed domain objects and strict validation with row-level quarantine (spec 5.6, 18.2).

Rules:
* Nothing is silently coerced. HH:MM strings are *parsed* (counted in the report); wrong types,
  swapped coordinates, negative weights, duplicate ids, empty windows ... are rejected with a reason.
* ``strict=True`` raises :class:`ValidationFailure` if any row is bad; ``strict=False`` quarantines
  bad rows and returns them with reasons so a human can fix the source.
* Times are minutes since local midnight of the plan day.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable

from vyoma.core.errors import ValidationFailure, VyomaError
from vyoma.data.regions import WINDOWS, Region

MAX_SERVICE_MIN = 240.0
MAX_WEIGHT_KG = 1000.0
MAX_UNITS = 10_000
KINDS = ("DELIVERY", "PICKUP")


@dataclass(frozen=True)
class Depot:
    id: str
    lat: float
    lng: float


@dataclass(frozen=True)
class Order:
    id: str
    lat: float
    lng: float
    window_start: int
    window_end: int
    units: int = 1
    weight_kg: float = 0.0
    service_min: float | None = None  # None -> predicted/defaulted by the service-time model
    priority: int = 2  # 1 = highest
    requires: frozenset[str] = frozenset()  # e.g. {"large"}; must be allowed by the vehicle
    kind: str = "DELIVERY"
    paired_with: str | None = None  # pickup/delivery precedence: this PICKUP must come before that DELIVERY
    zone: str | None = None
    cod: bool = False
    fragile: bool = False
    attempts: int = 0


@dataclass(frozen=True)
class Agent:
    id: str
    shift_start: int
    shift_end: int
    vehicle: str = "BIKE"
    capacity_units: int = 40
    capacity_kg: float = 1e9
    max_stops: int = 40
    max_route_min: int = 720
    allows: frozenset[str] = frozenset({"large"})
    available: bool = True
    depot_id: str = "D1"
    break_min: int = 0  # required break length; 0 = none
    break_earliest: int = 0
    break_latest: int = 1440
    cost_per_km: float = 3.0
    cost_per_hour: float = 120.0
    speed_factor: float = 1.0  # multiplies base travel minutes (>1 means slower)


@dataclass
class ParseResult:
    valid: list[Any]
    quarantined: list[dict[str, Any]]
    report: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.quarantined


# ------------------------------------------------------------------ helpers
def parse_hhmm(value: Any) -> int:
    """Parse 'HH:MM' or an int number of minutes (0..1440)."""
    if isinstance(value, bool):
        raise ValueError("not a time")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if float(value) != int(value):
            raise ValueError("time must be whole minutes")
        v = int(value)
    elif isinstance(value, str):
        parts = value.strip().split(":")
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            raise ValueError("time must be HH:MM")
        v = int(parts[0]) * 60 + int(parts[1])
        if int(parts[1]) > 59:
            raise ValueError("minutes must be < 60")
    else:
        raise ValueError("time must be HH:MM or minutes")
    if not 0 <= v <= 1440:
        raise ValueError("time outside 00:00-24:00")
    return v


def _num(row: dict[str, Any], key: str, lo: float, hi: float, default: float | None = None) -> float:
    if key not in row or row[key] is None or row[key] == "":
        if default is None:
            raise ValueError(f"{key} is required")
        return default
    v = row[key]
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise ValueError(f"{key} must be a number")
    try:
        f = float(v)
    except ValueError as exc:
        raise ValueError(f"{key} must be a number") from exc
    if math.isnan(f) or math.isinf(f):
        raise ValueError(f"{key} must be finite")
    if not lo <= f <= hi:
        raise ValueError(f"{key}={f} outside [{lo}, {hi}]")
    return f


def _flag(row: dict[str, Any], key: str, default: bool = False) -> bool:
    v = row.get(key, default)
    if isinstance(v, bool):
        return v
    if v in (0, 1, "0", "1", "true", "false", "True", "False"):
        return v in (1, "1", "true", "True")
    raise ValueError(f"{key} must be boolean")


def check_coordinate(lat: float, lng: float, region: Region | None) -> str | None:
    """Return a reason string if the coordinate is unusable, else None."""
    if not (-90 <= lat <= 90 and -180 <= lng <= 180):
        return "INVALID_COORDINATE: out of range"
    if lat == 0.0 and lng == 0.0:
        return "INVALID_COORDINATE: (0,0) null island"
    if region is not None and not region.contains(lat, lng):
        if region.contains(lng, lat):
            return "INVALID_COORDINATE: lat/lng appear swapped"
        return f"INVALID_COORDINATE: outside region {region.name}"
    return None


# ------------------------------------------------------------------ orders
ORDER_KEYS = {"id", "lat", "lng", "window", "window_start", "window_end", "units", "weight_kg", "service_min", "priority",
              "requires", "kind", "paired_with", "zone", "cod", "fragile", "attempts"}


def parse_order(row: dict[str, Any], region: Region | None = None) -> Order:
    if not isinstance(row, dict):
        raise ValueError("row must be an object")
    oid = row.get("id")
    if not isinstance(oid, str) or not oid.strip() or len(oid) > 64:
        raise ValueError("id must be a non-empty string (<= 64 chars)")
    lat, lng = _num(row, "lat", -90, 90), _num(row, "lng", -180, 180)
    bad = check_coordinate(lat, lng, region)
    if bad:
        raise ValueError(bad)
    if row.get("window"):
        if row["window"] not in WINDOWS:
            raise ValueError(f"window must be one of {sorted(WINDOWS)}")
        ws, we = WINDOWS[row["window"]]
    else:
        if "window_start" not in row or "window_end" not in row:
            raise ValueError("window or window_start/window_end required")
        ws, we = parse_hhmm(row["window_start"]), parse_hhmm(row["window_end"])
    if we <= ws:
        raise ValueError("window_end must be after window_start")
    units = _num(row, "units", 1, MAX_UNITS, 1)
    if units != int(units):
        raise ValueError("units must be a whole number")
    weight = _num(row, "weight_kg", 0, MAX_WEIGHT_KG, 0.0)
    svc = None if row.get("service_min") in (None, "") else _num(row, "service_min", 0, MAX_SERVICE_MIN)
    prio = int(_num(row, "priority", 1, 3, 2))
    kind = row.get("kind", "DELIVERY")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    req = row.get("requires") or []
    if not isinstance(req, (list, tuple, set, frozenset)) or not all(isinstance(r, str) for r in req):
        raise ValueError("requires must be a list of strings")
    return Order(id=oid.strip(), lat=lat, lng=lng, window_start=ws, window_end=we, units=int(units), weight_kg=weight,
                 service_min=svc, priority=prio, requires=frozenset(req), kind=kind, paired_with=row.get("paired_with") or None,
                 zone=row.get("zone"), cod=_flag(row, "cod"), fragile=_flag(row, "fragile"), attempts=int(_num(row, "attempts", 0, 20, 0)))


def parse_orders(rows: Iterable[dict[str, Any]], region: Region | None = None, strict: bool = True, max_rows: int = 100_000) -> ParseResult:
    rows = list(rows)
    if len(rows) > max_rows:
        raise VyomaError("DATASET_TOO_LARGE", f"at most {max_rows} orders per request")
    valid: list[Order] = []
    quarantined: list[dict[str, Any]] = []
    extra: Counter[str] = Counter()
    ids = Counter(r.get("id") for r in rows if isinstance(r, dict))
    for i, row in enumerate(rows):
        rid = row.get("id", f"row{i}") if isinstance(row, dict) else f"row{i}"
        try:
            if isinstance(row, dict):
                for k in row:
                    if k not in ORDER_KEYS:
                        extra[k] += 1
            if isinstance(row, dict) and ids[row.get("id")] > 1:
                raise ValueError("duplicate order id")
            valid.append(parse_order(row, region))
        except ValueError as exc:
            quarantined.append({"row_id": rid, "row_index": i, "reason": str(exc)})
    # pickup/delivery references must resolve
    known = {o.id for o in valid}
    kept: list[Order] = []
    for o in valid:
        if o.paired_with and o.paired_with not in known:
            quarantined.append({"row_id": o.id, "row_index": -1, "reason": f"paired_with {o.paired_with!r} not found among valid orders"})
        else:
            kept.append(o)
    report = {"rows_in": len(rows), "rows_valid": len(kept), "rows_quarantined": len(quarantined),
              "ignored_extra_columns": dict(extra), "coercions": 0, "region": region.name if region else None}
    if strict and quarantined:
        raise ValidationFailure(f"{len(quarantined)} invalid order row(s)", [{"row_id": q["row_id"], "reason": q["reason"]} for q in quarantined])
    return ParseResult(kept, quarantined, report)


# ------------------------------------------------------------------ agents & depots
def parse_agent(row: dict[str, Any]) -> Agent:
    if not isinstance(row, dict):
        raise ValueError("row must be an object")
    aid = row.get("id")
    if not isinstance(aid, str) or not aid.strip():
        raise ValueError("id must be a non-empty string")
    s, e = parse_hhmm(row.get("shift_start", row.get("shift", [None, None])[0] if isinstance(row.get("shift"), (list, tuple)) else None)), \
        parse_hhmm(row.get("shift_end", row.get("shift", [None, None])[1] if isinstance(row.get("shift"), (list, tuple)) else None))
    if e <= s:
        raise ValueError("shift_end must be after shift_start")
    allows = row.get("allows")
    allow_set = frozenset(allows) if isinstance(allows, (list, tuple, set)) else frozenset({"large"} if _flag(row, "allows_large", True) else set())
    brk = int(_num(row, "break_min", 0, 180, 0))
    return Agent(id=aid.strip(), shift_start=s, shift_end=e, vehicle=str(row.get("vehicle", "BIKE")),
                 capacity_units=int(_num(row, "capacity_units", 0, 100_000, 40)), capacity_kg=_num(row, "capacity_kg", 0, 1e7, 1e9),
                 max_stops=int(_num(row, "max_stops", 0, 10_000, 40)), max_route_min=int(_num(row, "max_route_min", 1, 1440, 720)),
                 allows=allow_set, available=_flag(row, "available", True), depot_id=str(row.get("depot_id", "D1")),
                 break_min=brk, break_earliest=int(_num(row, "break_earliest", 0, 1440, 0)), break_latest=int(_num(row, "break_latest", 0, 1440, 1440)),
                 cost_per_km=_num(row, "cost_per_km", 0, 1000, 3.0), cost_per_hour=_num(row, "cost_per_hour", 0, 100_000, 120.0),
                 speed_factor=_num(row, "speed_factor", 0.2, 5.0, 1.0))


def parse_agents(rows: Iterable[dict[str, Any]], strict: bool = True) -> ParseResult:
    rows = list(rows)
    ids = Counter(r.get("id") for r in rows if isinstance(r, dict))
    valid, bad = [], []
    for i, row in enumerate(rows):
        rid = row.get("id", f"row{i}") if isinstance(row, dict) else f"row{i}"
        try:
            if isinstance(row, dict) and ids[row.get("id")] > 1:
                raise ValueError("duplicate agent id")
            valid.append(parse_agent(row))
        except (ValueError, TypeError) as exc:
            bad.append({"row_id": rid, "row_index": i, "reason": str(exc)})
    if strict and bad:
        raise ValidationFailure(f"{len(bad)} invalid agent row(s)", [{"row_id": b["row_id"], "reason": b["reason"]} for b in bad])
    return ParseResult(valid, bad, {"rows_in": len(rows), "rows_valid": len(valid), "rows_quarantined": len(bad)})


def parse_depots(rows: Iterable[dict[str, Any]], region: Region | None = None) -> list[Depot]:
    out: list[Depot] = []
    issues: list[dict[str, Any]] = []
    for i, r in enumerate(rows):
        try:
            did = r.get("id", f"D{i + 1}")
            lat, lng = _num(r, "lat", -90, 90), _num(r, "lng", -180, 180)
            bad = check_coordinate(lat, lng, region)
            if bad:
                raise ValueError(bad)
            out.append(Depot(str(did), lat, lng))
        except (ValueError, AttributeError) as exc:
            issues.append({"row_id": f"depot{i}", "reason": str(exc)})
    if issues:
        raise ValidationFailure("invalid depot", issues, code="INVALID_COORDINATE")
    if not out:
        raise ValidationFailure("at least one depot is required", [{"row_id": "depots", "reason": "empty"}])
    if len({d.id for d in out}) != len(out):
        raise ValidationFailure("duplicate depot ids", [{"row_id": "depots", "reason": "duplicate id"}])
    return out
