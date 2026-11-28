import importlib.util
import unittest
from unittest import mock

import numpy as np

from tools import parquet_retention_bound_poc as poc


def identity_column(n):
    return poc.Column(None, None, np.arange(1, n), True)


class CostRoutineTests(unittest.TestCase):
    def test_costs_match_enumeration(self):
        checks, _ = poc.verify_rect_costs(max_bits=3, sample_bits=(4,), samples=50,
                                          native_bits=(10,), native_samples=200)
        rectangles = sum((n * (n + 1) // 2) ** 2 for n in (2, 4, 8))
        for curve in poc.CURVES:
            self.assertEqual(checks[f"exhaustive_{curve}"], rectangles)

    def test_lex_closed_form_example(self):
        # x-primary LEX on 4x4: full-height slab, and an interior 2x2 square.
        self.assertEqual(poc.lex_costs(2, (1, 0, 3, 4)), (1, 1, 2))
        self.assertEqual(poc.lex_costs(2, (1, 1, 3, 3)), (2, 5, 16))
        seq_x, seq_y = poc.grid_sequence(2, "LEX")
        self.assertEqual(poc.brute_costs(seq_x, seq_y, (1, 1, 3, 3)), (2, 5, 16))

    def test_block_rectangles(self):
        self.assertEqual(poc.verify_block_rects(max_bits=4), 3 * (2 + 3 + 4 + 5))


class QuantizationTests(unittest.TestCase):
    def test_identity_map(self):
        column = identity_column(8)
        self.assertEqual(poc.quantize(column, [(">=", 2), ("<", 5)], 8), ((2, 5), False, 1))
        self.assertEqual(poc.quantize(column, [(">", 2)], 8), ((3, 8), False, 1))
        self.assertEqual(poc.quantize(column, [("<=", 4)], 8), ((0, 5), False, 0))
        self.assertEqual(poc.quantize(column, [(">=", -5)], 8), ((0, 8), False, 0))
        self.assertEqual(poc.quantize(column, [("<", 100)], 8), ((0, 8), False, 0))

    def test_empty_integer_range_maps_to_the_upper_cell(self):
        self.assertEqual(poc.quantize(identity_column(8), [(">", 3), ("<", 4)], 8), ((3, 4), True, 2))

    def test_coarse_and_double_maps(self):
        coarse = poc.Column(None, None, np.array([10, 20, 30]), True)
        self.assertEqual(poc.quantize(coarse, [(">", 15)], 4)[0], (1, 4))
        self.assertEqual(poc.quantize(coarse, [(">", 19)], 4)[0], (2, 4))
        self.assertEqual(poc.quantize(coarse, [("<", 20)], 4)[0], (0, 2))
        self.assertEqual(poc.quantize(coarse, [("<", 25)], 4)[0], (0, 3))
        double = poc.Column(None, None, np.array([0.5]), False)
        self.assertEqual(poc.quantize(double, [("<", 0.5)], 2)[0], (0, 1))
        self.assertEqual(poc.quantize(double, [("<=", 0.5)], 2)[0], (0, 2))

    def test_per_conjunct_refutation(self):
        cases = (((">=", 5), True), ((">=", 4), False), ((">", 4), True), (("<", 0), True),
                 (("<=", 0), False), (("=", 5), True), (("in", (-1, 5)), True), (("in", (-1, 3)), False),
                 (("hull", (-1, 5)), False))
        for (op, value), expected in cases:
            self.assertEqual(poc.refuted(op, value, 0, 4), expected, (op, value))


class TheoremTests(unittest.TestCase):
    def test_boxes_use_only_nonempty_blocks(self):
        rects = poc.block_rects(1, "HC", 1)
        boxes = poc.boxes_from_counts(rects, np.array([2, 0, 1, 1]), [(0, 2), (2, 4)])
        np.testing.assert_array_equal(boxes[0], rects[0])
        union = (min(rects[2][0], rects[3][0]), min(rects[2][1], rects[3][1]),
                 max(rects[2][2], rects[3][2]), max(rects[2][3], rects[3][3]))
        self.assertEqual(tuple(boxes[1]), union)

    def test_synthetic_tables_have_no_violation(self):
        totals, rows = poc.verify_synthetic(bits_range=(2, 3), tables=8, predicates=6, seed=3)
        self.assertEqual(len(rows), 2 * 3 * 2)
        for name in ("multi_run_tables", "tables_with_nonkeyed_rows", "empty_range_predicates",
                     "tightened_ends", "z_units"):
            self.assertGreater(totals[name], 0, name)

    def test_random_phase_lemma(self):
        checks = poc.verify_random_phase(bits_range=(2, 3), trials=10)
        self.assertEqual(checks["s_a_queries"], 2 * 3 * 10)


class MutationTests(unittest.TestCase):
    """Each injected error must make the synthetic checks fail."""

    CONFIG = dict(bits_range=(2, 3, 4), tables=15, predicates=10, seed=7)

    def assert_detected(self, name, replacement):
        with mock.patch.object(poc, name, replacement):
            with self.assertRaises(AssertionError):
                poc.verify_synthetic(**self.CONFIG)

    def test_unmutated_configuration_passes(self):
        poc.verify_synthetic(**self.CONFIG)

    def test_always_tightening_open_upper_ends(self):
        def quantize(column, conjuncts, n):
            lo, hi = 0, n - 1
            for op, value in conjuncts:
                cell = column.cell(value)
                if op in (">=", ">", "="):
                    lo = max(lo, cell)
                if op in ("<=", "<", "="):
                    hi = min(hi, cell - (op == "<"))
            hi = max(hi, 0)
            return ((hi, hi + 1) if lo > hi else (lo, hi + 1)), lo > hi, 0
        self.assert_detected("quantize", quantize)

    def test_empty_range_mapped_to_cell_zero(self):
        original = poc.quantize

        def quantize(column, conjuncts, n):
            interval, empty, tightened = original(column, conjuncts, n)
            return ((0, 1) if empty else interval), empty, tightened
        self.assert_detected("quantize", quantize)

    def test_dropped_exterior_term(self):
        original = poc.rect_costs
        self.assert_detected("rect_costs", lambda bits, curve, rect: (
            lambda c: (c[0], 0, c[2]))(original(bits, curve, rect)))

    def test_halved_local_cost(self):
        original = poc.rect_costs
        self.assert_detected("rect_costs", lambda bits, curve, rect: (
            lambda c: (c[0] // 2, c[1], c[2]))(original(bits, curve, rect)))

    def test_old_z_definition(self):
        def check_retention(table, run, predicate, qbar, bounds, counters):
            a_q = bounds[0]
            for null_aware in (False, True):
                keep = poc.retained(run, predicate, null_aware)
                z = int(np.count_nonzero(keep[len(run["spans"]):]))  # units without keyed rows only
                poc.require(int(keep.sum()) <= a_q + z, "old z definition")
        self.assert_detected("check_retention", check_retention)


@unittest.skipUnless(importlib.util.find_spec("pyarrow") and (poc.PILOT / "parquet").is_dir(),
                     "pyarrow or the pilot files are unavailable")
class PilotSmokeTests(unittest.TestCase):
    def test_pilot_bounds_and_selection_tables(self):
        rows, scores, checks, _, _ = poc.evaluate_pilot(levels=(5,), rates=(0.01,), seeds=1,
                                                        queries_per_workload=2)
        self.assertEqual(checks["pilot_query_layouts"], 2 * 3 * 10)
        for row in rows:
            self.assertLessEqual(row["retained_rgs"], min(row["b_h5"], row["theorem_r_exact_k"]))
            self.assertEqual(row["retained_rgs"], row["b_h10"])
        workload_rows, query_rows = poc.selection_tables(scores)
        self.assertTrue(workload_rows and query_rows)
        self.assertTrue(poc.occupancy_rows(rows))


if __name__ == "__main__":
    unittest.main()
