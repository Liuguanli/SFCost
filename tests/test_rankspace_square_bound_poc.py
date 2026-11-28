import itertools
import unittest

import numpy as np

from tools import rankspace_square_bound_poc as poc
from tools.hc_zc_bound_comparison_poc import explicit_reads, explicit_tree
from tools.hilbert_cost_2d_reference import hilbert_index_2d
from tools.sfc_cost_2d import morton_key


def scalar_key(bits, curve):
    if curve == "HC":
        return lambda p: hilbert_index_2d(bits, *p)
    return lambda p: morton_key(bits, p)


class RankspaceSquareBoundTests(unittest.TestCase):
    def test_keys_and_rectangle_local_cost_bounds(self):
        self.assertGreater(poc.verify_keys(max_bits=3, sample_bits=(12,), samples=100)["key_checks"], 0)
        result, rows = poc.verify_rectangle_local_cost(max_bits=3)
        self.assertEqual(result["rectangle_checks"], 2 * sum(
            (n * (n + 1) // 2) ** 2 for n in (2, 4, 8)))
        for row in rows:
            self.assertLessEqual(row["max_local_cost"], row["lemma4_upper"])

    def test_aligned_rounding_is_the_coarse_curve(self):
        result = poc.verify_coarse_equivalence(max_bits=3, sample_bits=(8,), samples=10)
        self.assertGreater(result["independent_exterior_checks"], 0)

    def test_closed_form_dominates_finite_theorem(self):
        result = poc.verify_closed_form_algebra(exhaustive_bits=5, sample_bits=(12, 40), samples=200)
        self.assertGreater(result["closed_form_level_checks"], 0)
        for value in result["max_theorem1_over_theorem2_level"].values():
            self.assertLessEqual(value, 1.0)

    def test_evaluator_matches_explicit_fifo_trees(self):
        rng = np.random.default_rng(7)
        for bits, records in ((3, 8), (3, 6), (4, 16), (4, 11)):
            queries = poc._coarse_rectangles(bits)
            sample = [queries[i] for i in rng.choice(len(queries), 150, replace=False)]
            for curve in poc.CURVES:
                geometry = poc.query_geometry(bits, curve, sample)
                xs = np.sort(rng.choice(1 << bits, records, replace=False))
                ys = rng.choice(1 << bits, records, replace=False)
                points = sorted(zip(xs.tolist(), ys.tolist()), key=scalar_key(bits, curve))
                for fanout in (2, 3, 4):
                    out, violations, _ = poc.evaluate_dataset(
                        geometry, xs, ys, fanout, per_rect=True, previous=records == 1 << bits)
                    self.assertEqual(violations, {})
                    root = explicit_tree(points, fanout)
                    for i, (x1, y1, x2, y2) in enumerate(sample):
                        self.assertEqual(out["reads"][i], explicit_reads(root, ((x1, y1), (x2, y2))))

    def test_all_partial_permutations_on_the_four_by_four_grid(self):
        queries = poc._coarse_rectangles(2)
        geometry = {c: poc.query_geometry(2, c, queries) for c in poc.CURVES}
        cases = 0
        for records in (2, 3, 4):
            for xs, ys in poc._partial_permutations(4, records):
                for curve, fanout in itertools.product(poc.CURVES, (2, 3)):
                    _, violations, _ = poc.evaluate_dataset(
                        geometry[curve], xs, ys, fanout, per_rect=True, previous=records == 4)
                    self.assertEqual(violations, {})
                    cases += 1
        self.assertEqual(cases, 192 * 4)

    def test_lower_bound_families_need_the_exterior_term(self):
        rows = poc.verify_lower_bound_families(max_exponent=5, explicit_exponent=4)
        for row in rows:
            self.assertEqual(row["actual_reads"], poc.FAMILY_READS[row["curve"]][row["exponent_h"] - 2])
            self.assertLessEqual(row["actual_reads"], row["certificate_upper"])
            self.assertLessEqual(row["certificate_upper"], row["theorem1_upper"])
            self.assertLessEqual(row["theorem1_upper"], row["theorem2_upper"])
            # k=0, so answer-carrying nodes alone would certify only the root.
            self.assertGreater(row["actual_reads"], 1)

    def test_seeded_study_orders_the_bounds(self):
        rows = poc.seeded_study(bits_list=(8,), fanouts=(2, 4), positions=1, rectangles=10)
        self.assertEqual({r["data"] for r in rows}, set(poc.STUDY_DATA))
        for row in rows:
            self.assertLessEqual(row["actual_reads"], row["combined_upper"])
            self.assertLessEqual(row["combined_upper"], row["certificate_upper"])
            if row["previous_upper"] != "":
                self.assertLessEqual(row["combined_upper"], row["previous_upper"])
            if row["kind"] == "square":
                self.assertLessEqual(row["certificate_upper"], row["theorem1_upper"])
                self.assertLessEqual(row["theorem1_upper"], row["theorem2_upper"] + 1e-9)
        self.assertTrue(poc.summarize_study(rows, ("curve", "fanout", "kind", "side_bucket")))


if __name__ == "__main__":
    unittest.main()
