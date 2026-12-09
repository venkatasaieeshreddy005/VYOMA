"""Distance primitives (vectorised haversine) and simple spatial helpers."""
from __future__ import annotations

import math

import numpy as np

EARTH_KM = 6371.0088


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * EARTH_KM * math.asin(min(1.0, math.sqrt(h)))


def haversine_matrix_km(points: list[tuple[float, float]]) -> np.ndarray:
    p = np.radians(np.asarray(points, dtype=float))
    lat, lng = p[:, 0][:, None], p[:, 1][:, None]
    dlat, dlng = lat.T - lat, lng.T - lng
    h = np.sin(dlat / 2) ** 2 + np.cos(lat) * np.cos(lat.T) * np.sin(dlng / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.minimum(1.0, np.sqrt(h)))


def grid_cell(lat: float, lng: float, size_deg: float = 0.01) -> str:
    """Lightweight spatial bucket id (~1.1 km at 0.01 deg). H3 is a drop-in alternative when installed."""
    return f"g{math.floor(lat / size_deg)}_{math.floor(lng / size_deg)}"
