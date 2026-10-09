import io
import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from random import Random
from unittest.mock import patch

from tools import hilbert_cost_2d_reference as reference


def curve_points(p):
    """Independent distance-to-point decoder, not the production index/shape code."""
    points = []
    for distance in range(1 << (2 * p)):
        x = y = 0
        remaining = distance
        side = 1
        while side < 1 << p:
            rx = (remaining // 2) & 1
            ry = (remaining ^ rx) & 1
            if ry == 0:
                if rx:
                    x, y = side - 1 - x, side - 1 - y
                x, y = y, x
            x += side * rx
            y += side * ry
            remaining //= 4
            side *= 2
        points.append((x, y))
    return points


def transform(point, n, orientation):
    x, y = point
    return {
        "I": (x, y),
        "R90": (y, n - 1 - x),
        "R180": (n - 1 - x, n - 1 - y),
        "R270": (n - 1 - y, x),
        "MX": (n - 1 - x, y),
        "MY": (x, n - 1 - y),
        "MD": (y, x),
        "MA": (n - 1 - y, n - 1 - x),
    }[orientation]


def path_counts(points, query):
    (x1, y1), (x2, y2) = query
    inside = [x1 <= x < x2 and y1 <= y < y2 for x, y in points]
    crossings = sum(a != b for a, b in zip(inside, inside[1:]))
    runs = int(inside[0]) + sum(not a and b for a, b in zip(inside, inside[1:]))
    return crossings, runs, int(inside[0]), int(inside[-1])


def oriented_count(counter, query, quarter_turns):
    rotations = ("I", "R90", "R180", "R270")
    (x1, y1), (x2, y2) = query
    root = rotations[quarter_turns]
    vertical = rotations[(quarter_turns + 1) % 4]
    return (
        counter.count_horizontal(y1, (x1, x2), root)
        + counter.count_horizontal(y2, (x1, x2), root)
        + counter.count_horizontal(counter.n - x1, (y1, y2), vertical)
        + counter.count_horizontal(counter.n - x2, (y1, y2), vertical)
    )


class HilbertAnalyticalTests(unittest.TestCase):
    def tearDown(self):
        reference._clear_shape_caches()

    def test_independent_curve_decoder(self):
        for p in range(6):
            points = curve_points(p)
            self.assertEqual(len(set(points)), 1 << (2 * p))
            self.assertEqual(points[0], (0, 0))
            self.assertEqual(points[-1], ((1 << p) - 1, 0))
            for distance, point in enumerate(points):
                self.assertEqual(reference.hilbert_index_2d(p, *point), distance)
            for a, b in zip(points, points[1:]):
                self.assertEqual(abs(a[0] - b[0]) + abs(a[1] - b[1]), 1)

    def test_all_rectangles_through_order_four_against_full_curve(self):
        for p in range(5):
            n = 1 << p
            points = curve_points(p)
            counters = [
                factory(p) for factory in reference.COUNTER_FACTORIES.values()
            ]
            checked = 0
            for x1 in range(n):
                for x2 in range(x1 + 1, n + 1):
                    for y1 in range(n):
                        for y2 in range(y1 + 1, n + 1):
                            query = ((x1, y1), (x2, y2))
                            expected, runs, first, last = path_counts(points, query)
                            self.assertEqual(expected, 2 * runs - first - last)
                            for counter in counters:
                                actual = counter.count(query)
                                if actual != expected:
                                    self.fail(
                                        f"{type(counter).__name__}: p={p}, query={query}, "
                                        f"expected={expected}, actual={actual}"
                                    )
                            checked += 1
            self.assertEqual(checked, (n * (n + 1) // 2) ** 2)

    def test_every_orientation_and_boundary_prefix(self):
        for p in range(6):
            n = 1 << p
            counter = reference.HilbertAnalyticalPattern2D(p)
            canonical = curve_points(p)
            for orientation in reference.D4_NAMES:
                points = [transform(point, n, orientation) for point in canonical]
                crossings = [[0] * n for _ in range(n + 1)]
                for a, b in zip(points, points[1:]):
                    if a[0] == b[0]:
                        crossings[max(a[1], b[1])][a[0]] += 1
                for boundary in range(n + 1):
                    expected = 0
                    for length in range(n + 1):
                        if length:
                            expected += crossings[boundary][length - 1]
                        actual = counter.count_horizontal(
                            boundary, (0, length), orientation
                        )
                        self.assertEqual(
                            actual, expected, (p, orientation, boundary, length)
                        )

    def test_connector_templates_at_multiple_scales(self):
        for p in range(1, 6):
            n = 1 << p
            half = n // 2
            for state, orientation in enumerate(reference.D4_NAMES):
                points = [
                    transform(point, n, orientation) for point in curve_points(p)
                ]
                expected = sorted(
                    a[0]
                    for a, b in zip(points, points[1:])
                    if a[0] == b[0] and {a[1], b[1]} == {half - 1, half}
                )
                actual = sorted(
                    multiplier * half + correction
                    for multiplier, correction in reference.HILBERT_MIDPOINT_PATTERNS[state]
                )
                self.assertEqual(actual, expected, (p, orientation))
                self.assertEqual(len(actual), len(set(actual)))

    def test_child_transitions_match_independent_curve_segments(self):
        for p in range(2, 5):
            n = 1 << p
            half = n // 2
            child_points = curve_points(p - 1)
            for state, orientation in enumerate(reference.D4_NAMES):
                points = [
                    transform(point, n, orientation) for point in curve_points(p)
                ]
                for offset in range(0, len(points), half * half):
                    segment = points[offset:offset + half * half]
                    qx, qy = segment[0][0] // half, segment[0][1] // half
                    child_state = reference.HILBERT_CHILD_STATES[state][2 * qy + qx]
                    expected = []
                    for point in child_points:
                        x, y = transform(point, half, reference.D4_NAMES[child_state])
                        expected.append((qx * half + x, qy * half + y))
                    self.assertEqual(segment, expected, (p, orientation, qx, qy))

    def test_requested_precisions_and_dyadic_edge_cases(self):
        for p in reference.DEFAULT_COMPARISON_BITS:
            n = 1 << p
            counter = reference.HilbertAnalyticalPattern2D(p)
            queries = [
                case.query for case in reference.generate_query_workload(p)[:25]
            ]
            queries.extend([
                ((0, 0), (n, n)),
                ((n - 1, n - 1), (n, n)),
                ((0, 0), (1, 1)),
                ((1, 1), (n - 1, n - 1)),
            ])
            for bit in range(p):
                for boundary in ((1 << bit) - 1, 1 << bit, (1 << bit) + 1):
                    if 0 < boundary < n:
                        queries.append(((0, boundary - 1), (n, boundary)))
                        queries.append(((boundary - 1, 0), (boundary, n)))
            for query in queries:
                expected = reference.HilbertShapePattern2D(p).count(query)
                self.assertEqual(counter.count(query), expected, (p, query))
            cell = ((n - 1, n - 1), (n, n))
            self.assertEqual(
                counter.count(cell),
                reference.count_hilbert_crossings_2d_exact(p, cell),
            )

    def test_rotation_requires_rotating_the_curve(self):
        for p in (4, 8, 32):
            counter = reference.HilbertAnalyticalPattern2D(p)
            n = counter.n
            for case in reference.generate_query_workload(p)[:30]:
                expected = counter.count(case.query)
                query = case.query
                for turns in range(4):
                    self.assertEqual(oriented_count(counter, query, turns), expected)
                    (x1, y1), (x2, y2) = query
                    query = ((y1, n - x2), (y2, n - x1))
        counter = reference.HilbertAnalyticalPattern2D(2)
        self.assertNotEqual(
            counter.count(((0, 0), (1, 1))),
            counter.count(((0, 3), (1, 4))),
        )

    def test_prefix_additivity_and_full_width(self):
        rng = Random(713)
        for p in (4, 16, 32):
            counter = reference.HilbertAnalyticalPattern2D(p)
            n = counter.n
            for orientation in reference.D4_NAMES:
                for _ in range(20):
                    boundary = rng.randrange(1, n)
                    cut = rng.randrange(n + 1)
                    self.assertEqual(
                        counter.count_horizontal(boundary, (0, cut), orientation)
                        + counter.count_horizontal(boundary, (cut, n), orientation),
                        counter.count_horizontal(boundary, (0, n), orientation),
                    )
            self.assertEqual(counter.count_horizontal(0, (0, n)), 0)
            self.assertEqual(counter.count_horizontal(n, (0, n)), 0)

    def test_no_scans_recursion_or_query_dependent_state(self):
        cases = reference.generate_query_workload(32)[:30]
        expected = [
            reference.HilbertShapePattern2D(32).count(case.query) for case in cases
        ]
        active = set()
        previous_profile = sys.getprofile()

        def profile(frame, event, arg):
            code = frame.f_code
            if code.co_filename != reference.__file__:
                return
            if event == "call":
                if code in active:
                    raise AssertionError(f"recursive call to {code.co_name}")
                active.add(code)
            elif event == "return":
                active.remove(code)

        with ExitStack() as stack:
            for owner, name in (
                (reference, "hilbert_index_2d"),
                (reference, "_are_hilbert_neighbors"),
                (reference, "_oriented_child_specs"),
                (reference, "_shape_endpoint"),
                (reference.HorizontalPatternCounter, "pattern"),
                (reference.HilbertCost2D, "_horizontal"),
                (reference.HilbertCost2D, "_vertical"),
                (reference.HilbertShapePattern2D, "_count_horizontal"),
            ):
                stack.enter_context(
                    patch.object(owner, name, side_effect=AssertionError(f"called {name}"))
                )
            counter = reference.HilbertAnalyticalPattern2D(32)
            state = dict(vars(counter))
            try:
                sys.setprofile(profile)
                for case, exact in zip(cases, expected):
                    self.assertEqual(counter.count(case.query), exact)
                    self.assertEqual(
                        reference.HilbertAnalyticalPattern2D(32).count(case.query), exact
                    )
            finally:
                sys.setprofile(previous_profile)
            self.assertEqual(vars(counter), state)
            self.assertEqual(reference._retained_entries(counter), 0)
        self.assertFalse(active)

    def test_state_transition_bound(self):
        reads = [0]

        class CountedRow:
            def __init__(self, row):
                self.row = row

            def __getitem__(self, index):
                reads[0] += 1
                return self.row[index]

        table = tuple(CountedRow(row) for row in reference.HILBERT_CHILD_STATES)
        with patch.object(reference, "HILBERT_CHILD_STATES", table):
            for p in reference.DEFAULT_COMPARISON_BITS:
                counter = reference.HilbertAnalyticalPattern2D(p)
                for case in reference.generate_query_workload(p)[:50]:
                    reads[0] = 0
                    counter.count(case.query)
                    self.assertLessEqual(reads[0], 144 * p, (p, case.query))
        self.assertEqual(len(table), 8)

    def test_invalid_inputs(self):
        for p in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                reference.HilbertAnalyticalPattern2D(p)
        counter = reference.HilbertAnalyticalPattern2D(4)
        for query in (
            ((0, 0), (0, 1)),
            ((-1, 0), (1, 1)),
            ((0, 0), (17, 1)),
            ((0.5, 0), (1, 1)),
            ((False, 0), (1, 1)),
        ):
            with self.assertRaises(ValueError):
                counter.count(query)
        for boundary, limits, orientation in (
            (-1, (0, 16), "I"),
            (17, (0, 16), "I"),
            (1, (2, 1), "I"),
            (1, (0, 17), "I"),
            (1, (0, 16), "unknown"),
            (1.5, (0, 16), "I"),
        ):
            with self.assertRaises(ValueError):
                counter.count_horizontal(boundary, limits, orientation)


class WorkloadAndComparisonTests(unittest.TestCase):
    def tearDown(self):
        reference._clear_shape_caches()

    def test_all_eight_workloads_are_unique_mixed_and_reproducible(self):
        digests = []
        for p in reference.DEFAULT_COMPARISON_BITS:
            cases = reference.generate_query_workload(p)
            self.assertEqual(len(cases), 1000)
            self.assertEqual(len({case.query for case in cases}), 1000)
            self.assertEqual([case.query_id for case in cases], list(range(1000)))
            self.assertEqual(
                Counter(case.category for case in cases),
                {"random": 600, "small": 100, "strip": 100, "edge": 100, "dyadic": 100},
            )
            n = 1 << p
            self.assertIn(((0, 0), (n, n)), [case.query for case in cases])
            for case in cases:
                reference._validate_query(p, case.query)
            self.assertTrue(any(
                case.query[1][0] - case.query[0][0] >= n // 4
                and case.query[1][1] - case.query[0][1] >= n // 4
                for case in cases if case.category == "random"
            ))
            digest = reference.workload_digest(cases)
            digests.append(digest)
            self.assertEqual(cases, reference.generate_query_workload(p))
            self.assertNotEqual(
                digest, reference.workload_digest(reference.generate_query_workload(p, base_seed=1))
            )
        self.assertEqual(len(set(digests)), 8)

    def test_degenerate_workloads_and_invalid_requests(self):
        for p, count in ((0, 1), (1, 9)):
            cases = reference.generate_query_workload(p, count)
            self.assertEqual(len({case.query for case in cases}), count)
        for p, count in ((-1, 1000), (1, 1000), (4, 0), (4, 1.5)):
            with self.assertRaises(ValueError):
                reference.generate_query_workload(p, count)
        for bits, count in (([], 10), ([4, 4], 10), ([33], 10), ([4], 0), ([1], 1000)):
            with self.assertRaises(ValueError):
                reference._validate_comparison_request(bits, count)

    def test_resource_policy_preserves_small_grid_coverage(self):
        for p in (4, 8):
            cases = reference.generate_query_workload(p)
            for method in reference.COUNTER_FACTORIES:
                selected, skipped = reference._select_comparison_queries(method, p, cases)
                self.assertEqual(selected, list(range(1000)))
                self.assertFalse(skipped)
        cases = reference.generate_query_workload(32)
        for method in ("B4_recursive", "analytical_rotation"):
            selected, skipped = reference._select_comparison_queries(method, 32, cases)
            self.assertEqual(len(selected), 1000)
            self.assertFalse(skipped)
        for method in ("B2_prefix", "B3_scanned_rotation"):
            selected, skipped = reference._select_comparison_queries(method, 32, cases)
            self.assertEqual(len(selected) + len(skipped), 1000)
            self.assertTrue(skipped)
            for index in selected:
                self.assertEqual(cases[index].query, ((0, 0), (1 << 32, 1 << 32)))
        selected, skipped = reference._select_comparison_queries("B1_direct", 32, cases)
        self.assertTrue(skipped)
        self.assertTrue(
            {case.query_id for case in cases if case.category == "small"} <= set(selected)
        )
        with self.assertRaises(ValueError):
            reference._select_comparison_queries("unknown", 4, [])

    def test_comparison_report_records_all_counts_and_timings(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "comparison.json"
            with redirect_stdout(io.StringIO()):
                report = reference.compare_methods((4, 8), 20, 27, output)
            saved = json.loads(output.read_text())
        self.assertEqual(report.status, "complete")
        self.assertEqual(report.verified_queries, 40)
        self.assertEqual(saved["verified_queries"], 40)
        self.assertEqual(saved["batch_size"], reference.COMPARISON_BATCH_SIZE)
        for precision in report.precisions:
            self.assertEqual(len(precision.cases), 20)
            self.assertEqual(len(precision.expected_counts), 20)
            self.assertEqual(precision.seed, 27 + precision.p)
            self.assertEqual(len(precision.methods), 5)
            for method in precision.methods:
                self.assertEqual(method.status, "complete")
                self.assertEqual(method.query_ids, list(range(20)))
                self.assertEqual(method.counts, precision.expected_counts)
                self.assertTrue(all(method.verified))
                self.assertFalse(method.skipped)
                self.assertFalse(method.mismatches)
                self.assertEqual(method.first.calls, 20)
                self.assertEqual(method.warm.calls, 20 * reference.COMPARISON_WARM_PASSES)
                self.assertGreaterEqual(method.peak_python_bytes, 0)

    def test_skipped_baselines_do_not_report_zero_timings_as_results(self):
        with tempfile.TemporaryDirectory() as directory:
            with redirect_stdout(io.StringIO()):
                report = reference.compare_methods(
                    (32,), 1, 27, Path(directory) / "partial.json"
                )
        self.assertEqual(report.status, "complete")
        self.assertEqual(report.verified_queries, 1)
        methods = {
            result.method: result for result in report.precisions[0].methods
        }
        for name in ("B2_prefix", "B3_scanned_rotation"):
            result = methods[name]
            self.assertEqual(result.status, "skipped")
            self.assertFalse(result.query_ids)
            self.assertFalse(result.counts)
            self.assertEqual(len(result.skipped), 1)
            self.assertIsNone(result.first)
            self.assertIsNone(result.warm)
            self.assertIsNone(result.peak_python_bytes)

    def test_default_entrypoint_and_legacy_helpers(self):
        with patch.object(sys, "argv", [reference.__file__]), patch.object(
            reference, "verify"
        ) as verify, patch.object(reference, "benchmark") as benchmark:
            reference.main()
        verify.assert_called_once_with(max_p=6, random_trials=5000)
        benchmark.assert_called_once_with(p=10, query_count=2000)
        output = io.StringIO()
        with redirect_stdout(output):
            reference.verify(max_p=2)
            reference.benchmark(p=4, query_count=12)
        self.assertIn("cached prefix first", output.getvalue())
        self.assertIn("analytical+rotation warm", output.getvalue())

    def test_mismatch_report_is_not_success_shaped(self):
        class WrongCounter:
            def count(self, query):
                return -1

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "failed.json"
            with patch.dict(
                reference.COUNTER_FACTORIES,
                {"analytical_rotation": lambda p: WrongCounter()},
            ), redirect_stdout(io.StringIO()):
                report = reference.compare_methods((4,), 5, 9, output)
            saved = json.loads(output.read_text())
        self.assertEqual(report.status, "failed")
        self.assertEqual(saved["status"], "failed")
        self.assertEqual(report.verified_queries, 0)
        method = report.precisions[0].methods[-1]
        self.assertTrue(method.mismatches)
        self.assertEqual(method.mismatches[0].actual, -1)
        self.assertEqual(
            set(method.mismatches[0].reference_and_analytical_sides),
            {"bottom", "top", "left", "right"},
        )
        self.assertIsNone(method.peak_python_bytes)

    def test_interrupted_comparison_persists_incomplete_status(self):
        class BrokenCounter:
            def count(self, query):
                raise RuntimeError("reference failed")

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "incomplete.json"
            with patch.dict(
                reference.COUNTER_FACTORIES,
                {"B2_prefix": lambda p: BrokenCounter()},
            ), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "reference failed"):
                    reference.compare_methods((4,), 5, 9, output)
            saved = json.loads(output.read_text())
        self.assertEqual(saved["status"], "incomplete")
        self.assertEqual(saved["precisions"][0]["methods"][-1]["status"], "incomplete")

    def test_cli_rejects_incomplete_or_ambiguous_arguments(self):
        for arguments in (("--compare",), ("--bits", "4")):
            result = subprocess.run(
                [sys.executable, "-B", reference.__file__, *arguments],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("require", result.stderr)


if __name__ == "__main__":
    unittest.main()
