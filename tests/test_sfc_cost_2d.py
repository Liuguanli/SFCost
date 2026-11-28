from fractions import Fraction
from pathlib import Path
import random
import runpy
import unittest
from unittest.mock import patch

from sfc_crossings import CountingStats
from tools import sfc_cost_2d as costs


def segment_intersections(a, b, query):
    """Independent exact slab clipping of a straight center-to-center segment."""
    lower, upper = query
    if any(lo >= hi for lo, hi in zip(lower, upper)):
        return 0
    enter, leave = Fraction(0), Fraction(1)
    for axis in (0, 1):
        start = 2 * a[axis] + 1
        delta = 2 * (b[axis] - a[axis])
        lo, hi = 2 * lower[axis], 2 * upper[axis]
        if not delta:
            if not lo < start < hi:
                return 0
            continue
        first, last = sorted((Fraction(lo - start, delta), Fraction(hi - start, delta)))
        enter, leave = max(enter, first), min(leave, last)
        if enter >= leave:
            return 0
    return int(enter > 0) + int(leave < 1)


def geometric_intersections(order, query):
    return sum(segment_intersections(a, b, query) for a, b in zip(order, order[1:]))


def segment_crossings(a, b, query):
    lower, upper = query
    inside_a = all(lo <= value < hi for value, lo, hi in zip(a, lower, upper))
    inside_b = all(lo <= value < hi for value, lo, hi in zip(b, lower, upper))
    return int(inside_a != inside_b)


def crossings(order, query):
    return sum(segment_crossings(a, b, query) for a, b in zip(order, order[1:]))


def decode_morton(key, p):
    return (
        sum(((key >> (2 * bit)) & 1) << bit for bit in range(p)),
        sum(((key >> (2 * bit + 1)) & 1) << bit for bit in range(p)),
    )


def curve_orders(p):
    helpers = runpy.run_path(str(Path(__file__).with_name("test_hilbert_cost_2d_reference.py")))
    side = 1 << p
    # Decode keys rather than use the analytical pattern tables or production encoder.
    zc = [decode_morton(key, p) for key in range(side * side)]
    return {
        "HC": helpers["curve_points"](p),
        "ZC": zc,
        "LEX": [(x, y) for x in range(side) for y in range(side)],
    }


class CrossingTests(unittest.TestCase):
    def test_segment_passage_tangency_and_corner_entry(self):
        query = ((1, 1), (3, 3))
        for a, b, intersections, expected in (
            ((0, 1), (3, 1), 2, 0),
            ((0, 0), (3, 3), 2, 0),
            ((0, 1), (1, 0), 0, 0),
            ((0, 0), (1, 1), 1, 1),
            ((1, 1), (2, 2), 0, 0),
            ((0, 0), (0, 0), 0, 0),
            ((1, 1), (1, 1), 0, 0),
        ):
            self.assertEqual(segment_crossings(a, b, query), expected)
            self.assertEqual(segment_crossings(b, a, query), expected)
            self.assertEqual(segment_intersections(a, b, query), intersections)

    def test_all_rectangles_through_order_four(self):
        for p in range(5):
            n = 1 << p
            for curve, order in curve_orders(p).items():
                for x1 in range(n):
                    for x2 in range(x1 + 1, n + 1):
                        for y1 in range(n):
                            for y2 in range(y1 + 1, n + 1):
                                query = ((x1, y1), (x2, y2))
                                actual = costs.analytical_boundary_crossings(p, curve, query)
                                expected = crossings(order, query)
                                self.assertEqual(actual, expected, (p, curve, query))
                                transitions = costs.analytical_crossings(p, curve, query)
                                self.assertEqual(actual, transitions)
                                intersections = costs.analytical_boundary_intersections(p, curve, query)
                                self.assertEqual(intersections, geometric_intersections(order, query))
                                self.assertGreaterEqual(intersections, actual)
                                self.assertEqual((intersections - actual) % 2, 0)
                                if curve == "HC":
                                    self.assertEqual(actual, intersections)

    def test_linear_outside_passages_are_not_crossings(self):
        query = ((2, 2), (4, 5))
        self.assertEqual(costs.analytical_crossings(3, "LEX", query), 4)
        self.assertEqual(costs.analytical_boundary_crossings(3, "LEX", query), 4)
        self.assertEqual(costs.analytical_boundary_intersections(3, "LEX", query), 10)
        self.assertEqual(segment_crossings((2, 7), (3, 0), query), 0)
        self.assertEqual(segment_intersections((2, 7), (3, 0), query), 2)
        self.assertFalse(costs.contains((2, 7), query))
        self.assertFalse(costs.contains((3, 0), query))

    def test_linear_and_morton_crossing_ranking_can_reverse(self):
        orders = curve_orders(3)
        for query, expected in (
            (((1, 1), (3, 3)), {"LEX": 4, "ZC": 8}),
            (((2, 2), (4, 4)), {"LEX": 4, "ZC": 2}),
            (((2, 2), (4, 5)), {"LEX": 4, "ZC": 4}),
        ):
            for layout, count in expected.items():
                self.assertEqual(crossings(orders[layout], query), count)
                self.assertEqual(costs.analytical_boundary_crossings(3, layout, query), count)

    def test_linear_midpoint_and_edges(self):
        p, n = 4, 16
        order = curve_orders(p)["LEX"]
        for y1, y2 in ((0, 1), (0, n), (7, 8), (8, 9), (7, 9), (15, 16)):
            for x1, x2 in ((0, 1), (0, n), (3, 4), (3, 9), (15, 16)):
                query = ((x1, y1), (x2, y2))
                self.assertEqual(costs.analytical_boundary_crossings(p, "LEX", query),
                                 crossings(order, query), query)

    def test_random_queries_at_larger_enumerable_orders(self):
        rng = random.Random(20261005)
        for p in (4, 5, 6):
            n = 1 << p
            orders = curve_orders(p)
            for _ in range(24):
                x1, x2 = sorted(rng.sample(range(n + 1), 2))
                y1, y2 = sorted(rng.sample(range(n + 1), 2))
                query = ((x1, y1), (x2, y2))
                for curve, order in orders.items():
                    self.assertEqual(costs.analytical_boundary_crossings(p, curve, query),
                                     crossings(order, query), (p, curve, query))

    def test_high_precision_has_bounded_work_without_enumeration(self):
        for p in (4, 8, 16, 17, 18, 19, 20, 32, 64):
            n = 1 << p
            query = ((1, 1), (n - 1, n - 1))
            stats = CountingStats()
            with patch.object(costs, "_rise_reset_hits", side_effect=AssertionError("Python pattern")), \
                    patch.object(costs, "morton_key", side_effect=AssertionError("enumeration")), \
                    patch.object(costs, "summarize", side_effect=AssertionError("scan")):
                actual = costs.analytical_boundary_crossings(p, "ZC", query)
                self.assertEqual(actual, costs._native_curve(p, "ZC").count(*query, stats=stats))
                self.assertEqual(stats.families, 2 * p)
                self.assertGreaterEqual(actual, costs.analytical_crossings(p, "ZC", query))
            width = n - 2
            self.assertEqual(costs.analytical_boundary_crossings(p, "LEX", query), 2 * width)
            self.assertEqual(costs.analytical_boundary_intersections(p, "LEX", query), 4 * width + 2)
            for curve in ("HC", "ZC", "LEX"):
                self.assertEqual(costs.analytical_boundary_crossings(p, curve, ((0, 0), (n, n))), 0)

    def test_high_precision_families_against_rational_clipping(self):
        rng = random.Random(20261006)
        for p in (4, 8, 16, 17, 18, 19, 20, 32):
            n = 1 << p
            queries = [
                ((0, 0), (n, n)),
                ((n // 2 - 1, n // 2 - 1), (n // 2 + 1, n // 2 + 1)),
                ((0, n // 2), (n // 2, n)),
                ((n - 1, n - 1), (n, n)),
            ]
            for _ in range(16):
                x1, x2 = sorted(rng.sample(range(n + 1), 2))
                y1, y2 = sorted(rng.sample(range(n + 1), 2))
                queries.append(((x1, y1), (x2, y2)))
            for level in range(p - 2, p + 1):
                scale = 1 << level
                for axis in (0, 1):
                    bit = 2 * level - 2 + axis
                    keys = [(prefix << (bit + 1)) + (1 << bit) - 1
                            for prefix in range(1 << (2 * p - bit - 1))]
                    segments = [(decode_morton(key, p), decode_morton(key + 1, p)) for key in keys]
                    for query in queries:
                        low, high = query
                        expected = sum(
                            bool(segment_intersections(a, b, query) or costs.contains(a, query) or costs.contains(b, query))
                            for a, b in segments
                        )
                        actual = costs._rise_reset_hits(
                            low[axis], high[axis], low[1 - axis], high[1 - axis],
                            scale, scale // 2 if axis == 0 else scale, n,
                        )
                        self.assertEqual(actual, expected, (p, level, axis, query))

    def test_validation_and_empty_queries(self):
        for curve in ("HC", "ZC", "LEX"):
            self.assertEqual(costs.analytical_boundary_crossings(4, curve, ((2, 3), (2, 9))), 0)
            self.assertEqual(costs.analytical_boundary_crossings(4, curve, ((2, 3), (9, 3))), 0)
        for p, curve, query in (
            (-1, "ZC", ((0, 0), (1, 1))),
            (True, "ZC", ((0, 0), (1, 1))),
            (2, "UNKNOWN", ((0, 0), (1, 1))),
            (2, "ZC", ((0, 0), (5, 1))),
            (2, "ZC", ((2, 0), (1, 1))),
            (2, "ZC", ((0.0, 0), (1, 1))),
        ):
            with self.assertRaises(ValueError):
                costs.analytical_boundary_crossings(p, curve, query)


if __name__ == "__main__":
    unittest.main()
