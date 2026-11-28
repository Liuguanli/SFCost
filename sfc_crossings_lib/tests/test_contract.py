import itertools
import random
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from sfc_crossings import CountingStats, Curve, StateLimitExceeded, backend_info
from sfc_crossings import _reference as reference


def boxes(bits):
    intervals = [tuple(itertools.combinations(range((1 << p) + 1), 2)) for p in bits]
    for selected in itertools.product(*intervals):
        yield tuple(a for a, _ in selected), tuple(b for _, b in selected)


class ContractTests(unittest.TestCase):
    def check_curve(self, curve, queries):
        points = reference.path(curve)
        queries = list(queries)
        crossings = curve.count_many(queries)
        geometric = curve.boundary_intersections_many(queries)
        endpoint = curve.endpoint_transitions_many(queries)
        for query, count, intersections, transitions in zip(queries, crossings, geometric, endpoint):
            with self.subTest(curve=curve.configuration(), query=query):
                self.assertEqual(count, reference.endpoint_count(curve, *query, points=points))
                self.assertEqual(count, len(reference.crossing_events(curve, *query, points=points)))
                self.assertEqual(intersections, reference.geometric_count(curve, *query, points=points))
                self.assertEqual(transitions, reference.endpoint_count(curve, *query, points=points))
                self.assertEqual(count, curve.count(*query))
                self.assertEqual(count, transitions)
                self.assertEqual(intersections, curve.boundary_intersections(*query))
                self.assertEqual(transitions, curve.endpoint_transitions(*query))
                self.assertGreaterEqual(intersections, count)
                self.assertEqual((intersections - count) % 2, 0)
                inside = [reference.contains(point, *query) for point in points]
                runs = sum(value and (index == 0 or not inside[index - 1])
                           for index, value in enumerate(inside))
                self.assertEqual(2 * runs, count + inside[0] + inside[-1])

    def test_documented_distinct_metrics(self):
        lower, upper = (2, 2), (4, 5)
        for curve, expected in (
            (Curve.bmc((3, 3), "YXYXYX"), 6),
            (Curve.z_order((3, 3)), 6),
            (Curve.linear((3, 3)), 10),
            (Curve.hilbert(3, 2), 4),
        ):
            self.assertEqual(curve.count(lower, upper), 4)
            self.assertEqual(curve.boundary_intersections(lower, upper), expected)
            self.assertEqual(curve.endpoint_transitions(lower, upper), 4)

    def test_outside_passages_never_become_crossings_or_plot_markers(self):
        for curve, query, expected, excluded in (
            (Curve.z_order((3, 3), (0, 1)), ((2, 2), (4, 5)), 6, 1),
            (Curve.z_order((3, 3), (1, 0)), ((2, 2), (4, 5)), 4, 1),
            (Curve.bmc((3, 3), "XXYXYY"), ((2, 2), (4, 5)), 6, 2),
            (Curve.linear((3, 3)), ((2, 2), (4, 5)), 4, 3),
            (Curve.z_order((2,) * 3), ((1,) * 3, (3,) * 3), 16, 3),
            (Curve.bmc((2,) * 3, "XZYXYZ"), ((1,) * 3, (3,) * 3), 16, 3),
            (Curve.linear((2,) * 3), ((1,) * 3, (3,) * 3), 8, 9),
        ):
            points = reference.path(curve)
            events = reference.crossing_events(curve, *query, points=points)
            self.assertEqual(curve.count(*query), expected)
            self.assertEqual(len(events), expected)
            self.assertEqual(curve.boundary_intersections(*query), expected + 2 * excluded)
            excluded_segments = {
                index for index, (first, last) in enumerate(zip(points, points[1:]))
                if not reference.contains(first, *query) and not reference.contains(last, *query)
                and len(reference.clip_segment(first, last, *query)) == 2
            }
            self.assertEqual(len(excluded_segments), excluded)
            self.assertTrue(excluded_segments.isdisjoint(event.segment for event in events))
            self.assertTrue(all(reference.contains(points[event.segment], *query)
                                != reference.contains(points[event.segment + 1], *query)
                                for event in events))

    def test_all_short_bmc_sequences(self):
        for bits in ((0, 0), (0, 3), (2, 2), (1, 3), (1, 1, 1), (1, 2, 1)):
            symbols = tuple(axis for axis, p in enumerate(bits) for _ in range(p))
            for sequence in sorted(set(itertools.permutations(symbols))):
                self.check_curve(Curve.bmc(bits, sequence), boxes(bits))

    def test_linear_orders_and_unequal_zc(self):
        for bits in ((0, 0), (0, 3), (3, 0), (2, 3), (1, 2, 1), (0, 2, 1)):
            for order in itertools.permutations(range(len(bits))):
                for factory in (Curve.linear, Curve.z_order):
                    curve = factory(bits, axis_order=order)
                    self.check_curve(curve, boxes(bits))

    def test_hilbert_small_boxes_and_transforms(self):
        for d, p in ((2, 2), (3, 2), (4, 1), (5, 1), (6, 1)):
            self.check_curve(Curve.hilbert(p, d), boxes((p,) * d))
        for d in (2, 3):
            for order in itertools.permutations(range(d)):
                for flips in range(1 << d):
                    self.check_curve(Curve.hilbert(1, d, order, flips), boxes((1,) * d))

    def test_seeded_high_dimensional_sequences(self):
        rng = random.Random(20261008)
        for d in range(3, 7):
            bits = tuple(1 + (axis == 0) for axis in range(d))
            for _ in range(4):
                sequence = [axis for axis, p in enumerate(bits) for _ in range(p)]
                rng.shuffle(sequence)
                queries = []
                for _ in range(16):
                    intervals = [sorted(rng.sample(range((1 << p) + 1), 2)) for p in bits]
                    queries.append((tuple(x[0] for x in intervals), tuple(x[1] for x in intervals)))
                self.check_curve(Curve.bmc(bits, sequence), queries)

    def test_boundaries_empty_and_single_cell(self):
        for d in range(2, 7):
            for curve in (Curve.z_order((64,) * d), Curve.linear((64,) * d), Curve.hilbert(64, d)):
                self.assertEqual(curve.count((0,) * d, (1 << 64,) * d), 0)
                self.assertEqual(curve.count((0,) * d, (0,) * d), 0)
                self.assertEqual(curve.count((0,) * d, (1,) * d), 1)
                self.assertEqual(curve.endpoint_transitions((0,) * d, (1,) * d), 1)
            self.assertEqual(Curve.hilbert(0, d).count((0,) * d, (1,) * d), 0)

    def test_validation(self):
        for bits, sequence in (((65, 1), "XY"), ((True, 1), "XY"), ((2, 2), "XY"),
                               ((2, 2), "XXXX"), ((1, 1), "XZ"), ((1,), "X")):
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                Curve.bmc(bits, sequence)
        for factory in (Curve.linear, Curve.z_order):
            with self.assertRaises(ValueError):
                factory((2, 2), axis_order=(0, 0))
        with self.assertRaises(ValueError):
            Curve.hilbert(2, True)
        with self.assertRaises(ValueError):
            Curve("hilbert", (1, 2))
        curve = Curve.z_order((3, 3))
        for query in (((0, 0), (9, 1)), ((2, 0), (1, 2)), ((-1, 0), (2, 2)),
                      ((False, 0), (1, 1)), ((0.0, 0), (1, 1)), ((0,), (1, 1)),
                      ((0, 0), (1 << 65, 1))):
            with self.assertRaises((ValueError, TypeError, OverflowError)):
                curve.count(*query)
        for limit in (0, -1, True, 1.5):
            with self.assertRaises((ValueError, OverflowError)):
                curve.count((0, 0), (1, 1), max_states=limit)
        with self.assertRaisesRegex(ValueError, r"query\[1\]"):
            curve.count_many([((0, 0), (1, 1)), ((0, 0), (9, 1))])
        with self.assertRaisesRegex(ValueError, r"query\[0\]"):
            curve.count_many([((False, 0), (1, 1))])
        self.assertEqual(curve.count_many([]), [])
        self.assertEqual(curve.boundary_intersections_many([]), [])
        with self.assertRaisesRegex(ValueError, r"query\[1\]"):
            curve.boundary_intersections_many([((0, 0), (1, 1)), ((0, 0), (9, 1))])

    def test_no_reference_fallback_and_bounded_work(self):
        stats = CountingStats()
        with patch.object(reference, "path", side_effect=AssertionError("grid enumeration")):
            curve = Curve.z_order((64,) * 6)
            curve.count((1,) * 6, ((1 << 64) - 1,) * 6, stats=stats)
            self.assertEqual(stats.families, 384)
            hc = Curve.hilbert(64, 6)
            value = hc.count((0, 0, 0, 0, 0, 1), (1 << 64,) * 5 + (2,), stats=stats)
            self.assertGreater(value, 1 << 128)
            self.assertLessEqual(stats.levels, 64)
            self.assertLess(stats.peak_states, 100)
        with self.assertRaises(StateLimitExceeded):
            Curve.hilbert(8, 3).count((13, 29, 17), (217, 238, 221), max_states=1)
        self.assertEqual(len(backend_info()["source_sha256"]), 64)
        self.assertEqual(backend_info()["api_version"], 2)
        self.assertEqual(backend_info()["crossing_semantics"], "endpoint-membership-v1")

    def test_context_reuse_and_concurrency(self):
        curve = Curve.hilbert(16, 4)
        queries = [((i, 1, 2, 3), (i + 12, 31, 47, 56)) for i in range(12)]
        expected = curve.count_many(queries)
        with ThreadPoolExecutor(max_workers=4) as executor:
            self.assertEqual(list(executor.map(lambda q: curve.count(*q), queries)), expected)
        self.assertEqual(curve.count_many(queries), expected)

    def test_events_and_corner_semantics(self):
        lower, upper = (1, 1), (3, 3)
        curve = Curve.z_order((2, 2))
        for first, last, intersections, crossings in (
            ((0, 1), (3, 1), 2, 0), ((0, 0), (3, 3), 2, 0),
            ((0, 1), (1, 0), 0, 0), ((0, 0), (1, 1), 1, 1),
        ):
            self.assertEqual(len(reference.clip_segment(first, last, lower, upper)), intersections)
            self.assertEqual(len(reference.crossing_events(
                curve, lower, upper, points=[first, last])), crossings)
        events = reference.crossing_events(Curve.linear((3, 3)), (2, 2), (4, 5))
        self.assertEqual(len(events), 4)
        self.assertTrue(all(event.faces for event in events))
        with self.assertRaisesRegex(ValueError, "max_cells"):
            reference.path(Curve.z_order((64, 64)))


if __name__ == "__main__":
    unittest.main()
