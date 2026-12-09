"""Travel matrices with explicit provenance.

Two providers:

* ``HaversineProvider`` - straight line x detour factor / assumed speed. ALWAYS labelled
  ``HAVERSINE_FALLBACK``; never described as road travel time (spec section 8).
* ``GraphProvider`` - shortest paths over a supplied road graph (directed, one-way aware) with
  snapping, snap-distance limits and unreachable-node detection.

``build_matrix`` adds an LRU cache keyed by (graph version, profile, rounded coordinates) and
hit/miss counters for monitoring.
"""
from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vyoma.core.errors import VyomaError
from vyoma.geospatial.distance import haversine_matrix_km

ROAD_MODE = "ROAD_GRAPH"
FALLBACK_MODE = "HAVERSINE_FALLBACK"

DEFAULT_SPEED_KMPH = {"BIKE": 22.0, "VAN": 18.0, "DEFAULT": 20.0}
DETOUR_FACTOR = 1.35  # documented ASSUMPTION: urban road distance ~ 1.35 x straight line


@dataclass
class TravelMatrix:
    minutes: np.ndarray  # free-flow minutes, shape (n, n)
    km: np.ndarray
    mode: str
    graph_version: str = "none"
    profile: str = "DEFAULT"
    unreachable: list[tuple[int, int]] = field(default_factory=list)
    snap_failures: list[int] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    @property
    def is_road(self) -> bool:
        return self.mode == ROAD_MODE

    def meta(self) -> dict[str, Any]:
        return {"mode": self.mode, "graph_version": self.graph_version, "profile": self.profile, "n": int(self.minutes.shape[0]),
                "unreachable_pairs": len(self.unreachable), "snap_failures": list(self.snap_failures), "limitations": list(self.limitations)}


class HaversineProvider:
    name = "haversine"

    def __init__(self, speed_kmph: float | None = None, detour: float = DETOUR_FACTOR) -> None:
        self.speed_kmph, self.detour = speed_kmph, detour

    def matrix(self, points: list[tuple[float, float]], profile: str = "DEFAULT") -> TravelMatrix:
        speed = self.speed_kmph or DEFAULT_SPEED_KMPH.get(profile, DEFAULT_SPEED_KMPH["DEFAULT"])
        km = haversine_matrix_km(points) * self.detour
        np.fill_diagonal(km, 0.0)
        return TravelMatrix(minutes=km / speed * 60.0, km=km, mode=FALLBACK_MODE, profile=profile,
                            limitations=["straight-line x detour factor; not road network travel time", f"assumed speed {speed} km/h, detour {self.detour}"])


class RoadGraph:
    """Directed road graph: nodes with (lat, lng); edges with length_m and optional speed_kph."""

    def __init__(self, nodes: dict[str, tuple[float, float]], edges: list[dict[str, Any]], version: str, default_speed_kph: float = 25.0) -> None:
        from scipy.sparse import csr_matrix
        from scipy.spatial import cKDTree

        if not nodes:
            raise VyomaError("INVALID_INPUT", "road graph has no nodes")
        self.ids = list(nodes)
        self.index = {n: i for i, n in enumerate(self.ids)}
        self.coords = np.array([nodes[n] for n in self.ids], dtype=float)
        n = len(self.ids)
        rows, cols, dist, tmin = [], [], [], []
        for e in edges:
            u, v = e["u"], e["v"]
            if u not in self.index or v not in self.index:
                raise VyomaError("INVALID_INPUT", "edge references unknown node")
            length = float(e["length_m"])
            if not length > 0:
                raise VyomaError("INVALID_INPUT", "edge length must be positive")
            speed = float(e.get("speed_kph", default_speed_kph))
            pairs = [(u, v)] if e.get("oneway", False) else [(u, v), (v, u)]
            for a, b in pairs:
                rows.append(self.index[a]); cols.append(self.index[b]); dist.append(length); tmin.append(length / 1000.0 / speed * 60.0)
        self.dist = csr_matrix((dist, (rows, cols)), shape=(n, n))
        self.time = csr_matrix((tmin, (rows, cols)), shape=(n, n))
        self.version = version
        # equirectangular projection for nearest-node snapping (fine at city scale)
        self._lat0 = float(self.coords[:, 0].mean())
        self._tree = cKDTree(self._project(self.coords))

    def _project(self, pts: np.ndarray) -> np.ndarray:
        k = np.cos(np.radians(self._lat0))
        return np.column_stack([pts[:, 0] * 111.32, pts[:, 1] * 111.32 * k])  # km

    def snap(self, points: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
        d, idx = self._tree.query(self._project(np.asarray(points, dtype=float)))
        return idx, d  # node index, snap distance km


class GraphProvider:
    name = "graph"

    def __init__(self, graph: RoadGraph, max_snap_km: float = 0.5) -> None:
        self.graph, self.max_snap_km = graph, max_snap_km

    def matrix(self, points: list[tuple[float, float]], profile: str = "DEFAULT") -> TravelMatrix:
        from scipy.sparse.csgraph import dijkstra

        idx, snap_d = self.graph.snap(points)
        bad = [int(i) for i, d in enumerate(snap_d) if d > self.max_snap_km]
        if bad:
            raise VyomaError("ROUTING_PROVIDER_UNAVAILABLE", "some points are farther than the snap limit from the road graph",
                             {"point_indices": bad, "max_snap_km": self.max_snap_km})
        uniq = sorted(set(int(i) for i in idx))
        pos = {u: k for k, u in enumerate(uniq)}
        dist_m = dijkstra(self.graph.dist, directed=True, indices=uniq)
        time_m = dijkstra(self.graph.time, directed=True, indices=uniq)
        n = len(points)
        km = np.zeros((n, n)); minutes = np.zeros((n, n)); unreachable: list[tuple[int, int]] = []
        for i in range(n):
            for j in range(n):
                if idx[i] == idx[j]:
                    continue  # same snapped node: zero road distance
                d, t = dist_m[pos[int(idx[i])], int(idx[j])], time_m[pos[int(idx[i])], int(idx[j])]
                if np.isinf(d):
                    unreachable.append((i, j)); km[i, j] = np.inf; minutes[i, j] = np.inf
                else:
                    km[i, j], minutes[i, j] = d / 1000.0, t
        return TravelMatrix(minutes=minutes, km=km, mode=ROAD_MODE, graph_version=self.graph.version, profile=profile,
                            unreachable=unreachable, limitations=["free-flow edge speeds; no live traffic"])


class MatrixCache:
    def __init__(self, size: int = 64) -> None:
        self.size, self.hits, self.misses = size, 0, 0
        self._d: OrderedDict[str, TravelMatrix] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> TravelMatrix | None:
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key); self.hits += 1
                return self._d[key]
            self.misses += 1
            return None

    def put(self, key: str, value: TravelMatrix) -> None:
        with self._lock:
            self._d[key] = value; self._d.move_to_end(key)
            while len(self._d) > self.size:
                self._d.popitem(last=False)

    def stats(self) -> dict[str, float]:
        total = self.hits + self.misses
        return {"hits": self.hits, "misses": self.misses, "hit_rate": (self.hits / total) if total else 0.0}


def cache_key(provider_name: str, graph_version: str, profile: str, points: list[tuple[float, float]]) -> str:
    payload = json.dumps([provider_name, graph_version, profile, [(round(p[0], 6), round(p[1], 6)) for p in points]])
    return hashlib.sha256(payload.encode()).hexdigest()


def build_matrix(points: list[tuple[float, float]], provider: Any, profile: str = "DEFAULT", cache: MatrixCache | None = None,
                 require_road: bool = False) -> TravelMatrix:
    """Build (or fetch) a matrix. With ``require_road`` a straight-line fallback is refused (spec 17.4)."""
    if len(points) < 2:
        raise VyomaError("INVALID_INPUT", "need at least two points")
    if len(points) > 1500:
        raise VyomaError("DATASET_TOO_LARGE", "matrix too large for the in-memory provider (max 1500 points)")
    if require_road and getattr(provider, "name", "") != "graph":
        raise VyomaError("ROUTING_PROVIDER_UNAVAILABLE", "a road-network provider is required for this request")
    gv = getattr(getattr(provider, "graph", None), "version", "none")
    key = cache_key(provider.name, gv, profile, points)
    if cache is not None and (hit := cache.get(key)) is not None:
        return hit
    m = provider.matrix(points, profile)
    if cache is not None:
        cache.put(key, m)
    return m


def synthetic_grid_graph(rows: int = 8, cols: int = 8, spacing_m: float = 500.0, origin: tuple[float, float] = (17.40, 78.40),
                         one_way_every: int = 0) -> RoadGraph:
    """A SYNTHETIC grid road network used for tests/demos. It is not real OSM data."""
    dlat = spacing_m / 111_320.0
    dlng = spacing_m / (111_320.0 * np.cos(np.radians(origin[0])))
    nodes = {f"n{r}_{c}": (origin[0] + r * dlat, origin[1] + c * dlng) for r in range(rows) for c in range(cols)}
    edges = []
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                edges.append({"u": f"n{r}_{c}", "v": f"n{r}_{c + 1}", "length_m": spacing_m, "oneway": bool(one_way_every and r % one_way_every == 0)})
            if r + 1 < rows:
                edges.append({"u": f"n{r}_{c}", "v": f"n{r + 1}_{c}", "length_m": spacing_m})
    return RoadGraph(nodes, edges, version="synthetic-grid-v1")


def route_geojson(points: list[tuple[float, float]], properties: dict[str, Any] | None = None) -> dict[str, Any]:
    """GeoJSON LineString ([lng, lat] order per RFC 7946). Straight segments between stops, not road geometry."""
    return {"type": "Feature", "properties": properties or {}, "geometry": {"type": "LineString", "coordinates": [[p[1], p[0]] for p in points]}}
