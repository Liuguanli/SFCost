import itertools
import unittest

from tools import cost_derived_bounds_poc as poc
from tools.rankspace_worstcase_poc import independent_order, oracle_levels, oracle_visits
from tools.sfc_cost_2d import contains, full_cut_budget


class CostDerivedBoundTests(unittest.TestCase):
    def test_exact_cost_patterns_and_independent_decoder(self):
        counts = poc.verify_cost_identities(7, 5)
        self.assertGreater(counts["native_cut_identity_checks"], 500)
        self.assertGreater(counts["independent_decoded_cut_checks"], 200)

    def test_hc_hull_is_exact_rectangle_with_attained_corners(self):
        for bits in range(2, 65):
            n = 1 << bits
            lower = (2 * n + (-1) ** bits) // 3
            upper = 3 * n // 2 - lower
            profiles = poc.hc_odd_hull(bits)
            coordinates = {(x, x + y) for x, y, _, _ in profiles}
            self.assertEqual(coordinates, set(itertools.product(
                (lower, upper), (2 * n - lower, n + lower))))
            for x, y, reverse_y, boundary in profiles:
                self.assertEqual(2 * x + y + reverse_y, 3 * n)
                self.assertEqual((x, y, reverse_y), poc.hc_cut_profile(bits, boundary))

    def test_exact_all_position_maxima_have_native_witnesses(self):
        axes, shapes, hulls = poc.maxima_evidence()
        self.assertEqual(len(axes), 256)
        self.assertEqual(len(shapes), 128)
        self.assertGreater(len(hulls), 240)
        for row in axes + shapes:
            self.assertEqual(row["theoretical_maximum"], row["computed_witness_cost"])

    def test_coarsening_and_all_half_square_placements(self):
        bits = 6
        for coarse_bits in range(1, 5):
            q, tile = 1 << coarse_bits, 1 << (bits - coarse_bits)
            for curve in ("HC", "ZC"):
                worst = 0
                for a, b in itertools.product(range(q // 2 + 1), repeat=2):
                    coarse = ((a, b), (a + q // 2, b + q // 2))
                    query = tuple(tuple(v * tile for v in end) for end in coarse)
                    cost = full_cut_budget(bits, curve, query)
                    self.assertEqual(cost, full_cut_budget(coarse_bits, curve, coarse))
                    worst = max(worst, cost)
                self.assertEqual(worst, poc.half_square_maximum(coarse_bits, curve)["cut_budget"])

    def test_every_small_rank_permutation_and_rectangle(self):
        counts = poc.verify_small_trees()
        self.assertEqual(counts["exhaustive_packed_cases"], 19352)
        self.assertGreater(counts["prefix_halfspace_exact_cases"], 0)
        self.assertGreater(counts["suffix_halfspace_exact_cases"], 0)

    def test_shell_population_bound_and_rounding_validity(self):
        bits, n = 3, 8
        query = ((1, 2), (5, 6))
        keys = {p: i for i, p in enumerate(independent_order(bits, "ZC"))}
        scales = {k: poc.rounding_scales(bits, "ZC", query, k) for k in range(5)}
        for ys in itertools.permutations(range(n)):
            points = list(enumerate(ys))
            k = sum(contains(p, query) for p in points)
            for scale in scales[k]:
                rounded = tuple(tuple(v * scale["tile_side"] for v in end)
                                for end in scale["coarse_query"])
                self.assertTrue(all(contains(p, rounded) for p in points if contains(p, query)))
                self.assertLessEqual(sum(contains(p, rounded) for p in points),
                                     scale["population_upper"])
            if ys[0] == 0 and ys[1] == 1:
                ordered = sorted(points, key=keys.__getitem__)
                actual = oracle_visits(oracle_levels(ordered, 3), query)
                self.assertLessEqual(actual, poc.cost_derived_bound(bits, "ZC", query, 3, k)["tree_upper"])

    def test_arbitrary_offsets_can_improve_the_existing_full_cut_bound(self):
        query = ((85, 85), (213, 213))
        for curve in ("HC", "ZC"):
            bound = poc.cost_derived_bound(8, curve, query, 4, 0)
            self.assertLess(bound["tree_upper"], bound["full_cut_tree_upper"])
            self.assertTrue(any(level["tile_side"] > 1 for level in bound["levels"]))
            self.assertLessEqual(bound["tree_upper"], poc.half_square_theory(8, 8, curve, 4, 0))

    def test_unrestricted_half_square_theory_covers_every_small_translation(self):
        for bits in range(1, 6):
            n = 1 << bits
            for curve in ("HC", "ZC"):
                for count in (0, n // 4, n // 2):
                    for fanout in (2, 3, 4):
                        upper = poc.half_square_theory(bits, bits, curve, fanout, count)
                        for a, b in itertools.product(range(n // 2 + 1), repeat=2):
                            query = ((a, b), (a + n // 2, b + n // 2))
                            computed = poc.cost_derived_bound(bits, curve, query, fanout, count)
                            self.assertLessEqual(computed["tree_upper"], upper)

    def test_both_curves_receive_the_same_paired_data_and_query(self):
        rows, controls = poc.paired_study(4)
        pairs = {}
        for row in rows:
            key = (row["records"], row["coarse_bits"], row["query_x"], row["query_y"], row["family"])
            pairs.setdefault(key, []).append(row)
            self.assertLessEqual(row["actual_tree_reads"], row["computed_cost_upper"])
            self.assertLessEqual(row["computed_cost_upper"], row["theoretical_family_upper"])
            self.assertIsNone(row["source_numeric_upper"])
        for pair in pairs.values():
            self.assertEqual({r["curve"] for r in pair}, {"HC", "ZC"})
            self.assertEqual(pair[0]["seed"], pair[1]["seed"])
            self.assertEqual(pair[0]["answer_count"], pair[1]["answer_count"])
        for row in controls:
            if row["certificate"] in ("prefix-halfspace", "suffix-halfspace"):
                self.assertEqual(row["actual_reads"], row["computed_upper"])

    def test_zero_answers_do_not_mean_an_empty_geometric_query(self):
        query = ((0, 0), (8, 8))
        for curve in ("HC", "ZC"):
            bound = poc.cost_derived_bound(4, curve, query, 4, 0)
            self.assertGreaterEqual(bound["tree_upper"], 1)
            for empty in (((1, 1), (1, 8)), ((0, 0), (16, 0))):
                self.assertEqual(poc.cost_derived_bound(4, curve, empty, 4)["tree_upper"], 0)

    def test_large_integer_rates_are_not_fabricated_source_bounds(self):
        rows = poc.rate_evidence()
        self.assertGreater(len(rows), 150)
        for row in rows:
            self.assertIsNone(row["source_numeric_upper"])
            self.assertLessEqual(row["computed_cost_upper"], row["theoretical_family_upper"])

    def test_validation_and_resource_limits(self):
        for bits in (-1, 65, True):
            with self.assertRaises(ValueError):
                poc.axis_maximum(bits, "HC", 0)
        for axis in (-1, 2, True):
            with self.assertRaises(ValueError):
                poc.zc_cut(2, axis, 1)
        with self.assertRaises(ValueError):
            poc.half_square_maximum(0, "HC")
        with self.assertRaises(ValueError):
            poc.half_square_maximum(2, "LEX")
        with self.assertRaises(ValueError):
            poc.cost_derived_bound(3, "HC", ((0, 0), (8, 8)), 4, 0)
        with self.assertRaises(ValueError):
            poc.cost_derived_bound(3, "HC", ((0, 0), (4, 4)), True, 0)
        with self.assertRaises(ValueError):
            poc.cost_derived_bound(3, "HC", ((0, 0), (4, 4)), 4, True)
        with self.assertRaises(ValueError):
            poc.half_square_theory(3, 4, "HC", 4, 0)
        with self.assertRaises(ValueError):
            poc.paired_study(17)
        with self.assertRaises(ValueError):
            poc.empty_half_square_data(17, ((0, 0), (65536, 65536)), 0)
        with self.assertRaises(ValueError):
            poc.ordered_points(1, "LEX", [0, 1])


if __name__ == "__main__":
    unittest.main()
