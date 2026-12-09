"""Calendar features. The festival table and weekday factors are carried over from the legacy SIE and are
ASSUMED demo values (not sourced holiday data); the spec requires holidays only "where sourced"."""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

FESTIVALS: list[tuple[str, str, int, float]] = [
    ("Republic Day sale", "01-17", 6, 1.5), ("Independence Day sale", "08-06", 6, 1.5), ("Great Indian Festival", "09-26", 7, 1.65),
    ("Big Billion Days", "10-04", 7, 1.7), ("Dussehra", "10-18", 4, 1.5), ("Diwali", "11-05", 7, 1.6), ("Christmas", "12-20", 6, 1.5),
]
WEEKDAY_FACTOR = {0: 1.15, 1: 1.05, 2: 1.0, 3: 1.0, 4: 0.95, 5: 0.9, 6: 0.6}


def festival_info(d: date) -> tuple[bool, float, bool]:
    """(inside a festival window, demand multiplier, inside the post-festival week)."""
    for _, md, length, mult in FESTIVALS:
        start = date(d.year, int(md[:2]), int(md[3:]))
        if start <= d < start + timedelta(days=length):
            return True, mult, False
        if start + timedelta(days=length) <= d < start + timedelta(days=length + 7):
            return False, 0.85, True
    return False, 1.0, False


def is_monsoon(d: date) -> bool:
    return 6 <= d.month <= 9


def calendar_frame(dates: pd.Series) -> pd.DataFrame:
    ds = pd.to_datetime(dates).dt.date
    rows = []
    for d in ds:
        fest, _, post = festival_info(d)
        rows.append({"weekday": d.weekday(), "dom": d.day, "month": d.month, "festival": float(fest), "post_festival": float(post), "monsoon": float(is_monsoon(d))})
    return pd.DataFrame(rows, index=dates.index)
