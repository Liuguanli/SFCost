import itertools
import io
import json
import subprocess
import sys
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from functools import lru_cache
from html.parser import HTMLParser
from math import factorial
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tools import hilbert_cost_nd_reference as nd
from tools.hilbert_cost_2d_reference import HilbertAnalyticalPattern2D


@lru_cache(maxsize=16)
def small_path(p, d):
    if p * d > 12:
        raise ValueError("complete-path test is restricted to at most 4096 cells")
    return [nd.reference_point(p, d, h) for h in range(1 << (p * d))]


def path_cost(p, d, query, transform=None):
    points = small_path(p, d)
    if transform is not None:
        side = 1 << p
        points = [
            tuple(
                side - 1 - point[source] if (transform.flips >> axis) & 1 else point[source]
                for axis, source in enumerate(transform.permutation)
            )
            for point in points
        ]
    included = [all(a <= value < b for a, b, value in zip(*query, point)) for point in points]
    return sum(a != b for a, b in zip(included, included[1:]))


class HilbertNDTests(unittest.TestCase):
    def test_analytical_child_rules_match_independently_inferred_paths(self):
        rng = Random(20261003)
        for d in nd.SUPPORTED_DIMENSIONS:
            rules = nd._analytical_child_rules(d)
            for quadrant, expected in nd._reference_child_rules(d):
                key = sum(value << axis for axis, value in enumerate(quadrant))
                self.assertEqual(rules[key], expected)
            for p in (2, 4, 8, 16, 17, 18, 19, 20, 32):
                half = 1 << (p - 1)
                length = 1 << ((p - 1) * d)
                for _ in range(24):
                    distance = rng.randrange(1 << (p * d))
                    index, local_distance = divmod(distance, length)
                    quadrant = nd.reference_point(1, d, index)
                    rule = rules[sum(value << axis for axis, value in enumerate(quadrant))]
                    local = nd.reference_point(p - 1, d, local_distance)
                    predicted = tuple(
                        half * quadrant[axis] + (
                            half - 1 - local[source] if (rule.flips >> axis) & 1 else local[source]
                        )
                        for axis, source in enumerate(rule.permutation)
                    )
                    self.assertEqual(predicted, nd.reference_point(p, d, distance))

    def test_exhaustive_small_boxes(self):
        for p, d in ((0, 2), (0, 6), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (2, 2), (2, 3)):
            side = 1 << p
            intervals = list(itertools.combinations(range(side + 1), 2))
            counter = nd.HilbertAnalyticalPatternND(p, d)
            for bounds in itertools.product(intervals, repeat=d):
                query = tuple(pair[0] for pair in bounds), tuple(pair[1] for pair in bounds)
                expected = path_cost(p, d, query)
                self.assertEqual(counter.count(query), expected, (p, d, query))
                self.assertEqual(nd.reference_crossings(p, d, query), expected, (p, d, query))
                self.assertEqual(nd.iterative_reference_crossings(p, d, query), expected, (p, d, query))

    def test_two_dimensional_compatibility_through_four_bits(self):
        for p in range(1, 5):
            side = 1 << p
            old = HilbertAnalyticalPattern2D(p)
            new = nd.HilbertAnalyticalPatternND(p, 2)
            intervals = list(itertools.combinations(range(side + 1), 2))
            for x, y in itertools.product(intervals, repeat=2):
                query = (x[0], y[0]), (x[1], y[1])
                self.assertEqual(new.count(query), old.count(query), (p, query))

    def test_all_global_transforms_on_small_boxes(self):
        rng = Random(1427)
        for d in (2, 3, 4):
            p = 2
            queries = [
                ((0,) * d, (4,) * d),
                ((0,) * d, (1,) * d),
                (tuple(rng.randrange(2) for _ in range(d)), tuple(rng.randrange(2, 5) for _ in range(d))),
            ]
            counter = nd.HilbertAnalyticalPatternND(p, d)
            for permutation in itertools.permutations(range(d)):
                for flips in range(1 << d):
                    transform = nd.HilbertTransform(permutation, flips)
                    for query in queries:
                        expected = path_cost(p, d, query, transform)
                        self.assertEqual(counter.count(query, transform), expected)
                        self.assertEqual(nd.reference_crossings(p, d, query, transform), expected)
                        self.assertEqual(nd.iterative_reference_crossings(p, d, query, transform), expected)

    def test_all_high_dimensional_unit_grid_transforms(self):
        for d in (5, 6):
            low = tuple(int(axis % 3 == 1) for axis in range(d))
            high = tuple(1 if axis % 3 == 0 else 2 for axis in range(d))
            query = low, high
            counter = nd.HilbertAnalyticalPatternND(1, d)
            for permutation in itertools.permutations(range(d)):
                for flips in range(1 << d):
                    transform = nd.HilbertTransform(permutation, flips)
                    expected = path_cost(1, d, query, transform)
                    self.assertEqual(counter.count(query, transform), expected)
                    self.assertEqual(nd.reference_crossings(1, d, query, transform), expected)
                    self.assertEqual(nd.iterative_reference_crossings(1, d, query, transform), expected)

    def test_larger_transformed_boxes(self):
        rng = Random(67428)
        for d in nd.SUPPORTED_DIMENSIONS:
            for p in (4, 16, 32):
                side = 1 << p
                counter = nd.HilbertAnalyticalPatternND(p, d)
                for _ in range(8):
                    widths = [rng.randrange(1, 5) for _ in range(d)]
                    low = tuple(rng.randrange(side - width + 1) for width in widths)
                    high = tuple(a + width for a, width in zip(low, widths))
                    transform = nd.HilbertTransform(tuple(rng.sample(range(d), d)), rng.randrange(1 << d))
                    expected = nd.reference_crossings(p, d, (low, high), transform)
                    self.assertEqual(counter.count((low, high), transform), expected)
                    self.assertEqual(nd.iterative_reference_crossings(p, d, (low, high), transform), expected)

    def test_local_pattern_recurrence_against_decoded_connectors(self):
        rng = Random(731009)
        for d in nd.SUPPORTED_DIMENSIONS:
            for p in (3, 8, 32):
                side, half = 1 << p, 1 << (p - 1)
                intervals = (
                    (1, 2), (0, 1), (half - 1, half), (0, half), (half, half + 1),
                    (half - 1, half + 1), (0, half + 1), (side - 1, side),
                    (half, side), (half - 1, side), (0, side),
                )
                for _ in range(128):
                    codes = [rng.randrange(11) for _ in range(d)]
                    query = tuple(intervals[i][0] for i in codes), tuple(intervals[i][1] for i in codes)
                    expected = sum(
                        nd._inside(query, first) != nd._inside(query, second)
                        for first, second in nd._reference_connectors(p, d)
                    )
                    self.assertEqual(nd._local_crossings([nd.FLAG_MASKS[i] for i in codes]), expected)

    def test_complete_connector_grammar_and_precision_scaling(self):
        for d in nd.SUPPORTED_DIMENSIONS:
            patterns = [{()}, {(0,), (3,)}]
            for length in range(2, d):
                patterns.append(
                    {word + (0,) for word in patterns[-1]}
                    | {word + (middle, 2) for word in patterns[-2] for middle in (1, 2)}
                )
            symbolic_edges = []
            for normal in range(d):
                suffix = (2,) + (0,) * (d - normal - 2) if normal + 1 < d else ()
                for word in patterns[normal]:
                    symbolic_edges.append((word + (1,) + suffix, word + (2,) + suffix))
            for p in (1, 2) + nd.DEFAULT_BITS:
                side, half = 1 << p, 1 << (p - 1)
                markers = (0, half - 1, half, side - 1)
                expected = {
                    tuple(sorted(tuple(markers[value] for value in point) for point in edge))
                    for edge in symbolic_edges
                }
                actual = {tuple(sorted(edge)) for edge in nd._reference_connectors(p, d)}
                self.assertEqual(len(expected), (1 << d) - 1)
                self.assertEqual(actual, expected, (p, d))

    def test_large_precision_and_exact_integers(self):
        for d in nd.SUPPORTED_DIMENSIONS:
            p = 32
            side = 1 << p
            counter = nd.HilbertAnalyticalPatternND(p, d)
            queries = [
                ((0,) * d, (side,) * d),
                ((0,) * d, (1,) * d),
                ((side - 1,) + (0,) * (d - 1), (side,) + (1,) * (d - 1)),
                ((0,) * d, (side // 2,) + (side,) * (d - 1)),
                ((1,) * d, (2,) * d),
            ]
            for query in queries:
                actual = counter.count(query)
                self.assertEqual(actual, nd.reference_crossings(p, d, query))
                self.assertEqual(actual, nd.iterative_reference_crossings(p, d, query))
            slab = ((0,) * (d - 1) + (1,), (side,) * (d - 1) + (2,))
            actual = counter.count(slab)
            self.assertEqual(actual, nd.reference_crossings(p, d, slab))
            self.assertEqual(actual, nd.iterative_reference_crossings(p, d, slab))
            if d >= 4:
                self.assertGreater(actual, 1 << 64)

    def test_fixed_tables_and_state_merging_not_grid_work(self):
        d = 4
        rules = nd._dimension_rules(d)
        table_length = len(rules.local_patterns)
        self.assertEqual(table_length, 11 ** d)
        self.assertEqual(len(rules.children), 1 << d)
        for p in (8, 16, 32):
            side = 1 << p
            query = ((0, 0, 0, 1), (side, side, side, 2))
            stats = nd.CountingStats()
            counter = nd.HilbertAnalyticalPatternND(p, d)
            with patch.object(nd, "reference_point", side_effect=AssertionError("decoder scan")), \
                 patch.object(nd, "reference_crossings", side_effect=AssertionError("recursive oracle")), \
                 patch.object(nd, "iterative_reference_crossings", side_effect=AssertionError("iterative oracle")):
                result = counter.count(query, stats=stats)
            self.assertGreater(result, 0)
            self.assertLessEqual(stats.levels, p)
            self.assertLessEqual(stats.peak_states, counter.shape_bound)
            self.assertLessEqual(stats.states, p * counter.shape_bound)
            self.assertLessEqual(stats.child_transitions, stats.states * (1 << d))
            self.assertGreater(stats.merged_children, 0)
            self.assertEqual(len(rules.local_patterns), table_length)
            self.assertLess(stats.peak_states, 100)

    def test_interval_catalogue_closes_under_child_shapes(self):
        rng = Random(9871)
        for d in nd.SUPPORTED_DIMENSIONS:
            p = 8
            low = tuple(rng.randrange(128) for _ in range(d))
            high = tuple(rng.randrange(128, 257) for _ in range(d))
            query = low, high
            for level in range(p, 1, -1):
                side = 1 << level
                half = side // 2
                catalogue = nd._interval_catalogue(query, side)
                following = nd._interval_catalogue(query, half)
                self.assertLessEqual(len(catalogue.intervals), 6 * d + 1)
                for a, b in catalogue.intervals:
                    self.assertIn((side - b, side - a), catalogue.indices)
                    for quadrant in (0, 1):
                        start = max(0, a - quadrant * half)
                        end = min(half, b - quadrant * half)
                        if start < end:
                            self.assertIn((start, end), following.indices)
                            self.assertIn((half - end, half - start), following.indices)

    def test_path_reversal_is_axis_zero_reflection(self):
        rng = Random(543)
        for d in nd.SUPPORTED_DIMENSIONS:
            for p in (1, 2, 4, 8, 32):
                side = 1 << p
                for _ in range(32):
                    h = rng.randrange(1 << (d * p))
                    point = nd.reference_point(p, d, h)
                    reverse = nd.reference_point(p, d, (1 << (d * p)) - 1 - h)
                    self.assertEqual(reverse, (side - 1 - point[0],) + point[1:])

    def test_precision_does_not_consume_python_call_stack(self):
        previous = sys.getrecursionlimit()
        try:
            sys.setrecursionlimit(100)
            stats = nd.CountingStats()
            value = nd.HilbertAnalyticalPatternND(512, 3).count(((1, 1, 1), (2, 2, 2)), stats=stats)
        finally:
            sys.setrecursionlimit(previous)
        self.assertEqual(value, 2)
        self.assertEqual(stats.levels, 512)
        self.assertEqual(stats.peak_states, 1)

    def test_invalid_inputs_and_explicit_resource_limits(self):
        for p, d in ((-1, 2), (True, 2), (1, 1), (1, 7), (1, False)):
            with self.assertRaises(ValueError):
                nd.HilbertAnalyticalPatternND(p, d)
        counter = nd.HilbertAnalyticalPatternND(4, 3)
        for query in ((), ((0, 0), (1, 1)), ((0, 0, 0), (0, 1, 1)),
                      ((-1, 0, 0), (1, 1, 1)), ((0, 0, 0), (17, 1, 1)),
                      ((False, 0, 0), (1, 1, 1))):
            with self.assertRaises(ValueError):
                counter.count(query)
        for permutation, flips in (((0, 0), 0), ((0, 1), 4), ((0, 1), -1), ((0, True), 0)):
            with self.assertRaises(ValueError):
                nd.HilbertTransform(permutation, flips)
        with self.assertRaises(ValueError):
            counter.count(((0, 0, 0), (1, 1, 1)), nd.HilbertTransform((0, 1)))
        for limit in (0, -1, True):
            with self.assertRaises(ValueError):
                counter.count(((0, 0, 0), (1, 1, 1)), max_states=limit)
        with self.assertRaises(ValueError):
            counter.count(((0, 0, 0), (1, 1, 1)), stats={})
        query = ((1, 2, 3), (13, 14, 15))
        stats = nd.CountingStats()
        with self.assertRaises(nd.StateLimitExceeded):
            counter.count(query, max_states=1, stats=stats)
        self.assertEqual(stats.peak_states, 1)
        with self.assertRaises(nd.StateLimitExceeded):
            nd.reference_crossings(4, 3, query, max_states=1)
        self.assertEqual(counter.shape_bound, factorial(3) * 8 ** 3)
        for distance in (-1, 64, True, 1.5):
            with self.assertRaises(ValueError):
                nd.reference_point(2, 3, distance)

    def test_iterative_reference_bounds_frontiers_not_cumulative_work(self):
        p, d = 20, 3
        query = ((137, 174731, 319823), (824567, 913747, 1023679))
        expected = nd.reference_crossings(p, d, query, max_states=10000)
        with self.assertRaises(nd.StateLimitExceeded):
            nd.reference_crossings(p, d, query, max_states=500)
        stats = nd.CountingStats()
        value = nd.iterative_reference_crossings(p, d, query, max_states=500, stats=stats)
        self.assertEqual(value, expected)
        self.assertGreater(stats.states, 500)
        self.assertLessEqual(stats.peak_states, 500)
        self.assertLessEqual(stats.child_transitions, stats.states * (1 << d))
        with self.assertRaises(nd.StateLimitExceeded):
            nd.iterative_reference_crossings(p, d, query, max_states=1)
        for limit in (0, -1, True):
            with self.assertRaises(ValueError):
                nd.iterative_reference_crossings(p, d, query, max_states=limit)
        with self.assertRaises(ValueError):
            nd.iterative_reference_crossings(p, d, query, stats={})

    def test_iterative_reference_is_independent_of_analytical_helpers(self):
        query = ((13, 27, 39), (47, 59, 63))
        expected = nd.reference_crossings(6, 3, query)
        nd._reference_masks.cache_clear()
        with patch.object(nd, "_analytical_child_rules", side_effect=AssertionError("analytical rules")), \
             patch.object(nd, "_local_crossings", side_effect=AssertionError("analytical formula")), \
             patch.object(nd, "_interval_catalogue", side_effect=AssertionError("analytical catalogue")), \
             patch.object(nd, "reference_crossings", side_effect=AssertionError("recursive fallback")), \
             patch.object(nd.HilbertAnalyticalPatternND, "count", side_effect=AssertionError("analytical answer")):
            self.assertEqual(nd.iterative_reference_crossings(6, 3, query), expected)
        for d in nd.SUPPORTED_DIMENSIONS:
            masks = nd._reference_masks(d)
            self.assertEqual(len(masks.edge_masks), d)
            self.assertTrue(all(len(row) == 16 for row in masks.edge_masks))
            self.assertTrue(all(value.bit_length() <= (1 << d) - 1 for row in masks.edge_masks for value in row))

    def test_documented_examples_and_three_dimensional_diagram(self):
        class GuideParser(HTMLParser):
            def __init__(self):
                super().__init__()
                self.outputs = []
                self.active = None
                self.path_points = None
                self.crossing_lines = []
                self.ids = []
                self.links = []

            def handle_starttag(self, tag, attrs):
                attrs = dict(attrs)
                if "id" in attrs:
                    self.ids.append(attrs["id"])
                if tag == "a" and "href" in attrs:
                    self.links.append(attrs["href"])
                if tag == "output":
                    if self.active is not None:
                        raise AssertionError("nested documentation outputs")
                    self.active = attrs, []
                if tag == "polyline" and attrs.get("id") == "unit-hilbert-path":
                    self.path_points = attrs["points"]
                if tag == "line" and "unit-crossing" in attrs.get("class", "").split():
                    self.crossing_lines.append(attrs)

            def handle_data(self, data):
                if self.active is not None:
                    self.active[1].append(data)

            def handle_endtag(self, tag):
                if tag == "output" and self.active is not None:
                    attrs, text = self.active
                    self.outputs.append((attrs, "".join(text).strip()))
                    self.active = None

        document = Path(__file__).resolve().parents[1] / "docs" / "hilbert-nd-crossings.html"
        guide = GuideParser()
        guide.feed(document.read_text(encoding="utf-8"))
        guide.close()
        self.assertIsNone(guide.active)
        self.assertEqual(len(guide.ids), len(set(guide.ids)))
        for href in guide.links:
            target, _, fragment = href.partition("#")
            if target:
                self.assertTrue((document.parent / target).is_file(), href)
            elif fragment:
                self.assertIn(fragment, guide.ids)

        examples = [(attrs, text) for attrs, text in guide.outputs if "data-example" in attrs]
        self.assertEqual(len(examples), 7)
        statistics = {}
        queries = {}
        for attrs, text in examples:
            p, d = int(attrs["data-bits"]), int(attrs["data-dimension"])
            if attrs.get("data-shape") == "last-axis-slab":
                query = ((0,) * (d - 1) + (1,), (1 << p,) * (d - 1) + (2,))
            else:
                query = (
                    tuple(int(value) for value in attrs["data-low"].split(",")),
                    tuple(int(value) for value in attrs["data-high"].split(",")),
                )
            transform = None
            if "data-permutation" in attrs or "data-flips" in attrs:
                permutation = tuple(int(value) for value in attrs["data-permutation"].split(","))
                transform = nd.HilbertTransform(permutation, int(attrs.get("data-flips", "0"), 0))
            stats = nd.CountingStats()
            expected = int(text)
            self.assertEqual(nd.HilbertAnalyticalPatternND(p, d).count(query, transform, stats), expected)
            self.assertEqual(nd.iterative_reference_crossings(p, d, query, transform), expected)
            if p * d <= 12:
                self.assertEqual(path_cost(p, d, query, transform), expected)
            statistics[attrs["data-example"]] = stats
            queries[attrs["data-example"]] = query

        box = queries["3d-box"]
        points = small_path(4, 3)
        included = [all(a <= value < b for a, b, value in zip(*box, point)) for point in points]
        crossings_by_level = Counter()
        for distance in range(1, len(points)):
            if included[distance - 1] != included[distance]:
                trailing = (distance & -distance).bit_length() - 1
                crossings_by_level[1 + trailing // 3] += 1
        states_by_level = dict(zip(range(4, 0, -1), statistics["3d-box"].level_states))
        trace = [(attrs, int(text)) for attrs, text in guide.outputs if "data-level" in attrs]
        self.assertEqual({(int(attrs["data-level"]), attrs["data-stat"]) for attrs, _ in trace},
                         {(level, kind) for level in range(1, 5) for kind in ("states", "crossings")})
        for attrs, value in trace:
            level = int(attrs["data-level"])
            expected = states_by_level[level] if attrs["data-stat"] == "states" else crossings_by_level[level]
            self.assertEqual(value, expected)

        unit = small_path(1, 3)
        projected = [(60 + 150 * x + 80 * y, 160 + 60 * y - 110 * z) for x, y, z in unit]
        self.assertIsNotNone(guide.path_points)
        actual = [tuple(int(value) for value in pair.split(",")) for pair in guide.path_points.split()]
        self.assertEqual(actual, projected)
        self.assertEqual(sorted(int(line["data-step"]) for line in guide.crossing_lines), [1, 3, 5, 7])
        for line in guide.crossing_lines:
            step = int(line["data-step"])
            self.assertEqual((int(line["x1"]), int(line["y1"])), projected[step - 1])
            self.assertEqual((int(line["x2"]), int(line["y2"])), projected[step])
            self.assertNotEqual(unit[step - 1][2] == 1, unit[step][2] == 1)


class HilbertNDWorkloadTests(unittest.TestCase):
    def test_requested_workload_matrix_is_distinct_and_reproducible(self):
        seeds = set()
        for d in nd.SUPPORTED_DIMENSIONS:
            for p in nd.DEFAULT_BITS:
                cases = nd.generate_workload(p, d)
                self.assertEqual(len(cases), 1000)
                self.assertEqual(len({case.bounds for case in cases}), 1000)
                self.assertEqual(
                    Counter(case.category for case in cases),
                    {"random": 600, "small": 100, "strip": 100, "edge": 100, "dyadic": 100},
                )
                self.assertEqual([case.query_id for case in cases], list(range(1000)))
                self.assertEqual(cases, nd.generate_workload(p, d))
                self.assertIn(((0,) * d, (1 << p,) * d), [case.bounds for case in cases])
                for case in cases:
                    self.assertEqual(nd._validate_box(p, d, case.bounds), case.bounds)
                seeds.add(nd.workload_seed(20260624, d, p))
        self.assertEqual(len(seeds), 40)

    def test_report_preserves_large_counts_and_resumes_without_recounting(self):
        p, d = 32, 4
        side = 1 << p
        query = ((0, 0, 0, 1), (side, side, side, 2))
        cases = [nd.QueryCase(0, "strip", query)]
        with TemporaryDirectory() as directory, patch.object(nd, "generate_workload", return_value=cases), \
             redirect_stdout(io.StringIO()):
            path = Path(directory) / "costs.json"
            report = nd.verify_workloads(path, [d], [p], queries=1)
            record = report["results"][0]
            self.assertTrue(report["complete"])
            self.assertIsInstance(record["analytical"], str)
            self.assertGreater(int(record["analytical"]), 1 << 64)
            self.assertEqual(record["analytical"], record["reference"])
            self.assertEqual(record["reference_method"], "iterative_internal_edges")
            self.assertEqual(record["reference_state_limit_kind"], "frontier")
            self.assertIsInstance(record["reference_stats"]["peak_states"], str)
            self.assertEqual(json.loads(path.read_text())["results"][0], record)
            with patch.object(nd.HilbertAnalyticalPatternND, "count", side_effect=AssertionError("recount")):
                resumed = nd.verify_workloads(path, [d], [p], queries=1, resume=True)
            self.assertTrue(resumed["complete"])
            self.assertEqual(resumed["matched_queries"], 1)
            with self.assertRaises(FileExistsError):
                nd.verify_workloads(path, [d], [p], queries=1)
            with self.assertRaises(ValueError):
                nd.verify_workloads(path, [d], [p], queries=1, seed=42, resume=True)

    def test_resource_failure_is_incomplete_and_can_be_retried(self):
        cases = [nd.QueryCase(0, "random", ((1, 2, 3), (13, 14, 15)))]
        with TemporaryDirectory() as directory, patch.object(nd, "generate_workload", return_value=cases), \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
            path = Path(directory) / "costs.json"
            report = nd.verify_workloads(path, [3], [4], queries=1, max_states=1)
            self.assertFalse(report["complete"])
            self.assertEqual(report["matched_queries"], 0)
            self.assertEqual(report["results"][0]["status"], "resource_limit")
            self.assertIsNone(report["results"][0]["analytical"])
            self.assertIsNone(report["results"][0]["reference"])
            self.assertIn("analytical:", errors.getvalue())
            self.assertFalse(json.loads(path.read_text())["complete"])
            resumed = nd.verify_workloads(path, [3], [4], queries=1, resume=True)
            self.assertTrue(resumed["complete"])
            self.assertEqual(resumed["recorded_queries"], 1)
            self.assertEqual(len(path.with_name(path.name + ".jsonl").read_text().splitlines()), 2)

    def test_reference_frontier_failure_keeps_the_completed_analytical_value(self):
        cases = [nd.QueryCase(0, "random", ((1, 2, 3), (13, 14, 15)))]
        with TemporaryDirectory() as directory, patch.object(nd, "generate_workload", return_value=cases), \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
            path = Path(directory) / "costs.json"
            report = nd.verify_workloads(path, [3], [4], queries=1, max_reference_states=1)
            record = report["results"][0]
            self.assertFalse(report["complete"])
            self.assertIsInstance(record["analytical"], str)
            self.assertIsNone(record["reference"])
            self.assertEqual(record["status"], "resource_limit")
            self.assertEqual(record["reference_state_limit_kind"], "frontier")
            self.assertEqual(record["reference_stats"]["peak_states"], "1")
            self.assertIn("reference:", errors.getvalue())
            self.assertTrue(nd.verify_workloads(path, [3], [4], queries=1, resume=True)["complete"])

    def test_mismatch_is_persisted_not_reported_as_success(self):
        cases = [nd.QueryCase(0, "edge", ((0, 0), (16, 16)))]
        with TemporaryDirectory() as directory, patch.object(nd, "generate_workload", return_value=cases), \
             patch.object(HilbertAnalyticalPattern2D, "count", return_value=1), \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
            path = Path(directory) / "costs.json"
            report = nd.verify_workloads(path, [2], [4], queries=1)
            self.assertFalse(report["complete"])
            self.assertEqual(report["results"][0]["status"], "mismatch")
            self.assertEqual(report["results"][0]["analytical"], "0")
            self.assertEqual(report["results"][0]["reference"], "1")
            self.assertIn("mismatch", errors.getvalue())

    def test_interrupted_journal_tail_is_explicitly_repaired(self):
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), \
             redirect_stderr(io.StringIO()) as errors:
            path = Path(directory) / "costs.json"
            nd.verify_workloads(path, [2], [4], queries=2)
            journal = path.with_name(path.name + ".jsonl")
            with journal.open("ab") as stream:
                stream.write(b'{"d":2')
            report = nd.verify_workloads(path, [2], [4], queries=2, resume=True)
            self.assertTrue(report["complete"])
            self.assertIn("Discarding interrupted journal tail", errors.getvalue())
            self.assertEqual(len(journal.read_text().splitlines()), 2)

    def test_attempt_budget_does_not_reduce_the_expected_workload(self):
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            path = Path(directory) / "costs.json"
            report = nd.verify_workloads(path, [2, 3], [4], queries=10, stop_after=7)
            self.assertFalse(report["complete"])
            self.assertEqual(report["expected_queries"], 20)
            self.assertEqual(report["matched_queries"], 7)
            self.assertIn("attempt limit", report["stop_reason"])
            resumed = nd.verify_workloads(path, [2, 3], [4], queries=10, resume=True, stop_after=13)
            self.assertTrue(resumed["complete"])
            self.assertEqual(resumed["matched_queries"], 20)
            self.assertEqual(len(path.with_name(path.name + ".jsonl").read_text().splitlines()), 20)

    def test_standalone_verification_cli(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "costs.json"
            result = subprocess.run(
                [sys.executable, "-B", str(Path(nd.__file__)), "--verify",
                 "--dimensions", "2", "3", "--bits", "4", "--queries", "10", "--output", str(path)],
                check=True, capture_output=True, text=True,
            )
            self.assertIn("complete: 20/20 exact matches", result.stdout)
            report = json.loads(path.read_text())
            self.assertTrue(report["complete"])
            self.assertEqual(report["matched_queries"], 20)


if __name__ == "__main__":
    unittest.main()
