import unittest

import numpy as np

from vyoma.core.errors import VyomaError
from vyoma.geospatial.distance import grid_cell, haversine_km, haversine_matrix_km
from vyoma.geospatial.matrix import (FALLBACK_MODE, ROAD_MODE, GraphProvider, HaversineProvider, MatrixCache, RoadGraph, build_matrix, route_geojson,
                                     synthetic_grid_graph)

STEP = 500 / 111320.0
LNG_STEP = 500 / (111320.0 * np.cos(np.radians(17.40)))


class TestDistance(unittest.TestCase):
    def test_known_distance(self):
        self.assertAlmostEqual(haversine_km((0, 0), (0, 1)), 111.19, delta=0.1)
        self.assertAlmostEqual(haversine_km((17.4, 78.4), (17.4, 78.4)), 0.0)

    def test_matrix_matches_scalar_and_is_symmetric(self):
        pts = [(17.4, 78.4), (17.5, 78.5), (17.45, 78.3)]
        m = haversine_matrix_km(pts)
        self.assertAlmostEqual(m[0, 1], haversine_km(pts[0], pts[1]), places=6)
        np.testing.assert_allclose(m, m.T)

    def test_grid_cell_stable(self):
        self.assertEqual(grid_cell(17.4412, 78.4012), grid_cell(17.4419, 78.4019))


class TestMatrix(unittest.TestCase):
    def setUp(self):
        self.graph = synthetic_grid_graph(5, 5, 500)
        self.gp = GraphProvider(self.graph)

    def test_graph_shortest_path_is_manhattan(self):
        pts = [(17.40, 78.40), (17.40 + 2 * STEP, 78.40), (17.40 + 4 * STEP, 78.40 + 4 * LNG_STEP)]
        m = self.gp.matrix(pts)
        self.assertEqual(m.mode, ROAD_MODE)
        np.testing.assert_allclose(m.km, [[0, 1, 4], [1, 0, 3], [4, 3, 0]], atol=1e-6)
        self.assertAlmostEqual(m.minutes[0, 1], 1.0 / 25.0 * 60.0, places=6)  # 25 km/h default

    def test_fallback_is_labelled_and_longer_than_straight_line(self):
        pts = [(17.40, 78.40), (17.45, 78.45)]
        m = HaversineProvider().matrix(pts)
        self.assertEqual(m.mode, FALLBACK_MODE)
        self.assertGreater(m.km[0, 1], haversine_km(*pts))
        self.assertTrue(any("not road network" in x for x in m.limitations))

    def test_require_road_refuses_fallback(self):
        with self.assertRaises(VyomaError) as cm:
            build_matrix([(17.4, 78.4), (17.41, 78.41)], HaversineProvider(), require_road=True)
        self.assertEqual(cm.exception.code, "ROUTING_PROVIDER_UNAVAILABLE")
        build_matrix([(17.40, 78.40), (17.40 + STEP, 78.40)], self.gp, require_road=True)

    def test_snap_failure(self):
        with self.assertRaises(VyomaError) as cm:
            self.gp.matrix([(17.9, 78.9), (17.40, 78.40)])
        self.assertEqual(cm.exception.details["point_indices"], [0])

    def test_one_way_makes_reverse_unreachable_or_longer(self):
        g = synthetic_grid_graph(3, 3, 500, one_way_every=1)
        m = GraphProvider(g).matrix([(17.40, 78.40), (17.40, 78.40 + 2 * LNG_STEP)])
        self.assertAlmostEqual(m.km[0, 1], 1.0, places=6)
        self.assertTrue(np.isinf(m.km[1, 0]))
        self.assertEqual(m.unreachable, [(1, 0)])

    def test_disconnected_graph(self):
        g = RoadGraph({"a": (17.40, 78.40), "b": (17.401, 78.40), "c": (17.41, 78.41), "d": (17.411, 78.41)},
                      [{"u": "a", "v": "b", "length_m": 100}, {"u": "c", "v": "d", "length_m": 100}], "two-islands")
        m = GraphProvider(g, max_snap_km=1.0).matrix([(17.40, 78.40), (17.411, 78.41)])
        self.assertTrue(np.isinf(m.km[0, 1]))

    def test_identical_points_zero_distance(self):
        m = self.gp.matrix([(17.40, 78.40), (17.40, 78.40)])
        self.assertEqual(m.km[0, 1], 0.0)

    def test_invalid_graph_inputs(self):
        with self.assertRaises(VyomaError):
            RoadGraph({}, [], "v")
        with self.assertRaises(VyomaError):
            RoadGraph({"a": (1, 1)}, [{"u": "a", "v": "zzz", "length_m": 5}], "v")
        with self.assertRaises(VyomaError):
            RoadGraph({"a": (1, 1), "b": (1, 1.1)}, [{"u": "a", "v": "b", "length_m": 0}], "v")

    def test_cache_hit_and_key_sensitivity(self):
        cache = MatrixCache()
        pts = [(17.40, 78.40), (17.40 + STEP, 78.40)]
        a = build_matrix(pts, self.gp, cache=cache)
        b = build_matrix(pts, self.gp, cache=cache)
        self.assertIs(a, b)
        build_matrix([(17.40, 78.40), (17.40 + 2 * STEP, 78.40)], self.gp, cache=cache)
        self.assertEqual((cache.hits, cache.misses), (1, 2))

    def test_size_limits(self):
        with self.assertRaises(VyomaError):
            build_matrix([(17.4, 78.4)], HaversineProvider())
        with self.assertRaises(VyomaError):
            build_matrix([(17.4 + i * 1e-5, 78.4) for i in range(1501)], HaversineProvider())

    def test_geojson_order_is_lng_lat(self):
        f = route_geojson([(17.4, 78.4), (17.5, 78.5)])
        self.assertEqual(f["geometry"]["coordinates"][0], [78.4, 17.4])


if __name__ == "__main__":
    unittest.main()
