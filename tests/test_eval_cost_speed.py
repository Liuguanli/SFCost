import csv
import json
import random
import shutil
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest import mock

import numpy as np
from sfc_crossings._reference import decode

from tools.eval_cost_speed import (build, curve_tables, enumerate_runs, make_curve, ours, plot,
                                   queries_of, refine, run, setup, sha256, shown, time_level, times)
from tools.eval_rankspace_overhead import coarsen
from tools.sfc_cost_2d import analytical_local_cost


def brute_force(kind, bits, boxes):
    """Count the runs of in-box cells along the decoded curve."""
    d = boxes.shape[1] // 2
    curve = make_curve(kind, bits, d)
    cells = np.asarray([decode(curve, key) for key in range(1 << (d * bits))], dtype=np.int64)
    inside = np.all((boxes[:, None, :d] <= cells) & (cells < boxes[:, None, d:]), axis=2)
    return (inside & ~np.pad(inside, ((0, 0), (1, 0)))[:, :-1]).sum(axis=1)


def spans(bits):
    n = 1 << bits
    return [(lo, hi) for lo in range(n + 1) for hi in range(lo, n + 1)]


@unittest.skipUnless(shutil.which("cc"), "a C compiler is required")
class CostSpeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.count, _ = build(cls.directory.name)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def check(self, kind, bits, boxes, expected):
        boxes = np.ascontiguousarray(boxes, dtype=np.int64)
        curve, tables, ends = setup(kind, bits, boxes.shape[1] // 2)
        enumerated, _ = enumerate_runs(self.count, tables, bits, boxes)
        counted, _ = ours(curve, ends, queries_of(boxes), boxes)
        self.assertEqual(enumerated.tolist(), list(expected), (kind, bits))
        self.assertEqual(counted.tolist(), list(expected), (kind, bits))

    def check_2d(self, kind, bits, boxes):
        boxes = np.asarray(boxes, dtype=np.int64)
        self.check(kind, bits, boxes, [analytical_local_cost(bits, kind, q) for q in queries_of(boxes)])

    def test_every_rectangle_of_small_grids(self):
        for kind in ("HC", "ZC"):
            for bits in range(4):
                self.check_2d(kind, bits, [(x1, y1, x2, y2) for x1, x2 in spans(bits)
                                           for y1, y2 in spans(bits)])

    def test_random_rectangles_of_large_grids(self):
        rng = random.Random(3)
        for kind in ("HC", "ZC"):
            for bits in (9, 16):
                n = 1 << bits
                boxes = [[0, 0, n, n], [0, 0, 0, 0]]
                for _ in range(100):
                    x1, x2 = sorted(rng.randrange(n + 1) for _ in range(2))
                    y1, y2 = sorted(rng.randrange(n + 1) for _ in range(2))
                    boxes.append([x1, y1, x2, y2])
                self.check_2d(kind, bits, boxes)

    def test_small_rectangles_of_32_bit_grids(self):
        # Large unaligned boxes have about 2^32 runs, so these stay small or aligned.
        rng, n = random.Random(4), 1 << 32
        boxes = [[0, 0, n, n], [0, 0, n // 2, n], [n // 4, 0, n, n // 2],
                 [n - 3000, n - 2000, n, n], [n - 3000, 0, n, 2000]]
        for _ in range(50):
            x, y = rng.randrange(n - 4096), rng.randrange(n - 4096)
            boxes.append([x, y, x + rng.randrange(1, 4097), y + rng.randrange(1, 4097)])
        for kind in ("HC", "ZC"):
            self.check_2d(kind, 32, boxes)

    def test_higher_dimensions_match_the_decoded_curve(self):
        rng = random.Random(5)
        for kind in ("HC", "ZC"):
            for dims, bits, limit in ((3, 1, None), (3, 2, None), (4, 1, None), (3, 3, 2000), (4, 2, 2000)):
                chosen = (product(spans(bits), repeat=dims) if limit is None else
                          ([rng.choice(spans(bits)) for _ in range(dims)] for _ in range(limit)))
                boxes = np.asarray([[lo for lo, _ in c] + [hi for _, hi in c] for c in chosen], dtype=np.int64)
                self.check(kind, bits, boxes, brute_force(kind, bits, boxes).tolist())

    def test_tables_of_the_curves(self):
        orthant, following = curve_tables("HC", 2)
        self.assertEqual(orthant.tolist(), [[0, 2, 3, 1], [0, 1, 3, 2], [3, 2, 0, 1], [3, 1, 0, 2]])
        self.assertEqual(following.tolist(), [[1, 0, 0, 2], [0, 1, 1, 3], [3, 2, 2, 0], [2, 3, 3, 1]])
        self.assertEqual([len(curve_tables("HC", d)[0]) for d in (2, 3, 4)], [4, 24, 192])
        orthant, following = curve_tables("ZC", 3)
        self.assertEqual((orthant.tolist(), following.tolist()), ([list(range(8))], [[0] * 8]))

    @mock.patch("tools.eval_cost_speed.MIN_NS", 2_000_000)
    def test_short_batches_are_repeated_within_a_repetition(self):
        rng = np.random.default_rng(7)
        for kind, dims, bits in (("HC", 2, 9), ("ZC", 3, 4)):
            lower = rng.integers(0, (1 << bits) - 3, size=(5, dims))
            boxes = np.ascontiguousarray(np.hstack([lower, lower + 3]), dtype=np.int64)
            row = time_level(self.count, kind, bits, boxes, repeats=2)
            self.assertGreater(min(row["ours_loops"], row["enumeration_loops"]), 1)
            self.assertEqual(len(row["ours_samples_us"].split()), 2)
            self.assertAlmostEqual(row["mean_runs"], brute_force(kind, bits, boxes).mean())
            self.assertIsNone(row["ours_tile_states"])

    @mock.patch("tools.eval_cost_speed.MIN_NS", 2_000_000)
    def test_tile_states_of_the_general_hilbert_counter(self):
        lower = np.random.default_rng(8).integers(0, 13, size=(5, 3))
        boxes = np.ascontiguousarray(np.hstack([lower, lower + 3]), dtype=np.int64)
        row = time_level(self.count, "HC", 4, boxes, repeats=1)
        self.assertGreater(row["ours_tile_states"], 0)

    def test_run_keeps_the_sources_it_ran(self):
        row = {"curve": "HC", "dims": 2, "bits": 4, "sample": "all"}
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch("tools.eval_cost_speed.dims_panel", return_value=([row], {})):
            output = Path(directory)
            run(output, output, 1, ["dims"])
            meta = json.loads((output / "dims.json").read_text())
            self.assertEqual(len(meta["source_snapshots"]), 2)
            for path, snapshot in meta["source_snapshots"].items():
                self.assertEqual(sha256(output / snapshot), meta["fingerprints"][path])

    def test_rejects_invalid_input(self):
        tables = curve_tables("HC", 2)
        for box in ([0, 0, 5, 4], [2, 0, 1, 4], [-1, 0, 1, 1]):
            with self.assertRaises(AssertionError):
                enumerate_runs(self.count, tables, 2, np.asarray([box], dtype=np.int64))
        orthant, following = (t.copy() for t in tables)
        orthant[1, 2] = orthant[1, 1]
        with self.assertRaises(AssertionError):
            enumerate_runs(self.count, (orthant, following), 2, np.asarray([[0, 0, 1, 1]], dtype=np.int64))
        with self.assertRaises(AssertionError):
            enumerate_runs(self.count, tables, 2, np.zeros((1, 6), dtype=np.int64))


class RefineTests(unittest.TestCase):
    def test_outward_rounding_returns_the_saved_boxes(self):
        rng = np.random.default_rng(1)
        lower = rng.integers(0, 1 << 24, size=(500, 2))
        rects = np.hstack([lower, np.minimum(lower + rng.integers(0, 64, size=(500, 2)), 1 << 24)])
        fine = refine(rects, 24, 32, np.random.default_rng(2))
        self.assertTrue(np.all(fine[:, :2] <= fine[:, 2:]))
        self.assertTrue(np.any(fine[:, 2:] - fine[:, :2] < (rects[:, 2:] - rects[:, :2]) << 8))
        for bits in (0, 8, 24):
            self.assertTrue(np.array_equal(coarsen(fine, 32, bits), coarsen(rects, 24, bits)))


class FigureTests(unittest.TestCase):
    def test_speedups_use_two_significant_figures(self):
        for value, label in ((0.94, "0.94×"), (3.3346, "3.3×"), (10.62, "11×"), (474.6, "470×"),
                             (1652.6, "1.7k×"), (64_123, "64k×"), (1_234_567, "1.2M×")):
            self.assertEqual(times(value), label)

    def test_panel_a_shows_all_queries_where_they_were_timed(self):
        rows = [{"curve": "HC", "bits": b, "sample": s} for b, s in
                (("24", "all"), ("24", "1/64"), ("28", "1/64"))]
        self.assertEqual([(r["bits"], r["sample"]) for r in shown(rows)], [("24", "all"), ("28", "1/64")])

    def test_plot_writes_the_figure(self):
        # The single rounded sample lies above the full-precision median; its bar must not go negative.
        header = ("curve", "dims", "bits", "sample", "ours_us", "enumeration_us", "speedup",
                  "ours_samples_us", "enumeration_samples_us")
        panels = {
            "bits": [("HC", 2, 8, "all", 0.80808, 0.4, "0.8081", "0.3 0.4 0.5"),
                     ("HC", 2, 8, "1/64", 0.9, 0.5, "0.9", "0.5"),
                     ("HC", 2, 32, "1/64", 9.0, 1.6e6, "8 9 10", "1.5e6 1.6e6 1.7e6"),
                     ("ZC", 2, 8, "all", 1.9, 0.2, "1.8 1.9 2.0", "0.2 0.2 0.3"),
                     ("ZC", 2, 32, "1/64", 15.0, 6e5, "14 15 16", "5.9e5 6e5 6.1e5")],
            "dims": [("HC", d, 16, "all", o, e, f"{o}", f"{e}") for d, o, e in ((2, 2.2, 3.9), (4, 390, 1.7e5))]
                    + [("ZC", d, 16, "all", o, e, f"{o}", f"{e}") for d, o, e in ((2, 4.1, 3.2), (4, 15, 1.6e5))],
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for panel, rows in panels.items():
                with (output / f"{panel}.csv").open("w", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(header)
                    writer.writerows((c, d, p, s, o, e, e / o, so, se) for c, d, p, s, o, e, so, se in rows)
            plot(output, paper=False)
            for suffix in (".pdf", ".png"):
                self.assertGreater((output / f"eval_cost_speed{suffix}").stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
