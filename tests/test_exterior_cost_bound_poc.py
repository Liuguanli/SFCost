import itertools
import unittest

from tools import exterior_cost_bound_poc as poc
from tools.hc_zc_bound_comparison_poc import explicit_reads, explicit_tree
from tools.sfc_mbr_partition_poc import safe_partition


class ExteriorCostBoundTests(unittest.TestCase):
    def test_exact_patterns_match_decoder_and_independent_optimum(self):
        result = poc.verify_patterns(3)
        self.assertEqual(result["decoded_rectangle_checks"], 2812)
        self.assertEqual(result["independent_optimum_checks"], 220)
        self.assertEqual(result["hc_orientation_checks"], 800)

    def test_all_small_square_sizes_and_translations_have_a_valid_cover(self):
        rows, checks = poc.verify_square_positions(3, 4)
        self.assertGreater(checks, 600)
        for row in rows:
            self.assertLessEqual(row["observed_maximum_cuts"], row["proved_uniform_cut_upper"])
            self.assertEqual(row["positions_exhausted"], (row["grid_side"] - row["width"] + 1) ** 2)

    def test_packed_trees_and_separate_answer_charge(self):
        result = poc.verify_packed_trees(4)
        self.assertEqual(result["exhaustive_packed_cases"], 21080)
        self.assertGreater(result["zero_answer_cases"], 0)
        self.assertGreater(result["nonzero_answer_cases"], 0)
        wrong = result["counterexample_to_charging_answers_as_k_over_capacity"]
        self.assertIsNotNone(wrong)
        self.assertGreater(wrong["actual_reads"], wrong["incorrect_upper"])

    def test_arbitrary_placements_have_zero_and_nonzero_sparse_rank_permutations(self):
        bits, n = 3, 8
        for x, y in itertools.product(range(n // 2 + 1), repeat=2):
            query = ((x, y), (x + n // 2, y + n // 2))
            for k in range(n // 2 + 1):
                ys = poc.sparse_half_square_data(bits, query, k, 123)
                self.assertEqual(set(ys), set(range(n)))
                for curve in ("HC", "ZC"):
                    points = poc.ordered_points(bits, curve, ys)
                    actual = explicit_reads(explicit_tree(points, 3), query)
                    bound = poc.refined_cost_bound(bits, curve, query, 3, k)
                    self.assertLessEqual(actual, bound["tree_upper"])
                    self.assertLessEqual(bound["tree_upper"], bound["previous_cost_upper"])

    def test_paired_curves_share_data_and_query(self):
        rows = poc.paired_study(4)
        pairs = {}
        for row in rows:
            key = row["bits"], row["query_x"], row["query_y"], row["family"]
            pairs.setdefault(key, []).append(row)
            self.assertLessEqual(row["actual_tree_reads"], row["refined_cost_upper"])
            self.assertLessEqual(row["refined_cost_upper"], row["all_position_theory_upper"])
            self.assertLessEqual(row["refined_cost_upper"], row["previous_cost_upper"])
            self.assertIsNone(row["source_numeric_upper"])
        for pair in pairs.values():
            self.assertEqual({r["curve"] for r in pair}, {"HC", "ZC"})
            self.assertEqual(pair[0]["seed"], pair[1]["seed"])
            self.assertEqual(pair[0]["answer_count"], pair[1]["answer_count"])

    def test_high_precision_theorem_and_normalized_state_count(self):
        rows = poc.high_precision_study()
        self.assertEqual(len(rows), 128)
        for row in rows:
            self.assertLessEqual(row["refined_cost_upper"], row["exterior_theory_upper"])
            self.assertLessEqual(row["exterior_theory_upper"], 26 * row["h"] ** 2)
            self.assertIsNone(row["source_numeric_upper"])

    def test_empty_query_full_domain_and_single_node(self):
        for curve in ("HC", "ZC"):
            self.assertEqual(safe_partition(3, curve, ((0, 0), (8, 8)), exterior_only=True)["cuts"], 0)
            self.assertEqual(poc.refined_cost_bound(3, curve, ((2, 1), (2, 8)), 4)["tree_upper"], 0)
            self.assertEqual(poc.refined_cost_bound(0, curve, ((0, 0), (1, 1)), 4)["tree_upper"], 1)
            self.assertEqual(poc.refined_cost_bound(3, curve, ((0, 0), (8, 8)), 2)["tree_upper"], 7)

    def test_exterior_mode_preserves_default_partition(self):
        for curve in ("HC", "ZC"):
            for query in (((0, 0), (4, 4)), ((1, 1), (3, 3)), ((0, 1), (4, 3))):
                self.assertEqual(safe_partition(2, curve, query),
                                 safe_partition(2, curve, query, exterior_only=False))

    def test_validation_does_not_extend_square_claim_to_rectangles(self):
        for bits in (-1, 65, True):
            with self.assertRaises(ValueError):
                poc.square_cut_upper(bits)
        for query in (((0, 0), (1, 8)), ((1, 1), (1, 1)), ((0, 0), (9, 9))):
            with self.assertRaises(ValueError):
                poc.square_cover_profile(3, query)
        with self.assertRaises(ValueError):
            safe_partition(3, "HC", ((0, 0), (4, 4)), exterior_only=1)
        for k in (-1, True, 5):
            with self.assertRaises(ValueError):
                poc.exterior_tree_bound(3, "HC", ((0, 0), (4, 4)), 8, 4, k)
        with self.assertRaises(ValueError):
            poc.exterior_tree_bound(3, "ZC", ((0, 0), (8, 8)), 8, 4, 0)
        with self.assertRaises(ValueError):
            poc.exterior_tree_bound(3, "HC", ((0, 0), (4, 4)), 3, 4, 0)
        with self.assertRaises(ValueError):
            poc.exterior_tree_bound(3, "HC", ((0, 0), (4, 4)), 8, 1, 0)
        with self.assertRaises(ValueError):
            poc.paired_study(17)
        with self.assertRaises(ValueError):
            poc.high_precision_study(33)


if __name__ == "__main__":
    unittest.main()
