import unittest

from tools import hc_zc_bound_comparison_poc as poc
from tools.rankspace_worstcase_poc import independent_order, oracle_levels, oracle_visits
from tools.sfc_mbr_partition_poc import shifted_diagonal_reads, singleton_worst_upper


class TwoCurveBoundsTests(unittest.TestCase):
    def test_negative_slope_oracle_all_small_shifts(self):
        for bits in range(1, 5):
            n = 1 << bits
            for curve in ("HC", "ZC"):
                keys = {point: index for index, point in enumerate(independent_order(bits, curve))}
                for shift in range(n):
                    points = sorted(((x, (shift - x) % n) for x in range(n)), key=keys.__getitem__)
                    for fanout in (2, 3, 4):
                        levels = oracle_levels(points, fanout)
                        root = poc.explicit_tree(points, fanout)
                        for point in ((n // 3, (shift - n // 3) % n), (n // 2, n // 2)):
                            query = (point, tuple(v + 1 for v in point))
                            actual = shifted_diagonal_reads(bits, curve, shift, fanout, point, slope=-1)
                            self.assertEqual(actual["tree_reads"], oracle_visits(levels, query))
                            self.assertEqual(actual["tree_reads"], poc.explicit_reads(root, query))

    def test_morton_order_matches_source_bit_interleaving(self):
        for bits in range(1, 5):
            for index, (x, y) in enumerate(independent_order(bits, "ZC")):
                key = sum((((y >> b) & 1) << (2 * b + 1)) + (((x >> b) & 1) << (2 * b))
                          for b in range(bits))
                self.assertEqual(key, index)
                self.assertEqual(key, poc.morton_key(bits, (x, y)))

    def test_reflected_prefix_and_repeated_band_pattern(self):
        for exponent in (2, 3, 4, 5):
            n, s = 4 ** exponent, (4 ** exponent - 1) // 3
            points, _, _ = poc.materialized_family(exponent, "reflected_shift", "ZC")
            for depth in range(1, exponent - 1):
                side = 4 ** (exponent - depth)
                small_shift = (side - 1) // 3
                origin = 2 * (s - small_shift)
                ranks = [i for i, point in enumerate(points)
                         if all(origin <= point[a] < origin + side for a in (0, 1))]
                prefix = s + (4 ** (exponent + 1) - 4 ** (exponent - depth + 1) + 6 * depth) // 9
                self.assertEqual(ranks[0], prefix)
                self.assertEqual(ranks, list(range(ranks[0], ranks[-1] + 1)))
                v = side // 4
                b, a = (v - 1) // 3, v - (v - 1) // 3
                cut = prefix + a
                self.assertEqual(9 * cut, 7 * n - 10 * v + 6 * depth)
                self.assertTrue(all(origin + 3 * v + b <= x < origin + 4 * v
                                    for x, _ in points[cut - a:cut]))
                self.assertTrue(all(origin + v + b <= x < origin + 2 * v
                                    for x, _ in points[cut:cut + a]))

    def test_zc_constructive_lower_witnesses(self):
        for exponent in (2, 3, 4, 8, 16, 32):
            n, slope, shift, point, _ = poc.family_parameters(exponent, "reflected_shift")
            actual = shifted_diagonal_reads(2 * exponent, "ZC", shift, 4, point, slope=slope)
            self.assertEqual(actual["query_answer_count"], 0)
            for level, row in enumerate(actual["levels"], 1):
                groups = [w["group"] for w in poc.shifted_zc_lower_witnesses(exponent, level)]
                self.assertEqual(len(groups), len(set(groups)))
                self.assertTrue(set(groups) <= set(row["hit_groups"]))
                j = max(0, exponent - level - 2)
                self.assertEqual(len(groups), j - j // (row["capacity"] // 2))

    def test_finite_insensitive_comparison(self):
        for exponent in range(1, 65):
            generic, _ = poc.insensitive_column_reconstruction(exponent)
            upper = singleton_worst_upper(exponent)
            self.assertLessEqual(upper, generic)
            if exponent >= 3:
                self.assertLess(upper, generic)

    def test_both_curves_on_both_families(self):
        rows, witnesses = poc.paired_study(4, 4)
        self.assertEqual(len(rows), 16)
        self.assertGreater(len(witnesses), 0)
        for row in rows:
            self.assertEqual(row["actual_tree_reads"], row["explicit_fifo_reads"])
            self.assertLessEqual(row["actual_tree_reads"], row["computed_partition_upper"])
            self.assertLessEqual(row["computed_partition_upper"], row["all_position_singleton_upper"])
            self.assertIsNone(row["source_query_sensitive_numeric_upper"])

    def test_two_by_two_queries_are_empty_and_have_witnesses(self):
        rows = poc.verify_nonempty_area_controls(5)
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual(row["answer_count"], 0)
            self.assertLessEqual(row["certified_lower"], row["actual_reads"])

    def test_validation(self):
        for slope in (0, 2, True):
            with self.assertRaises(ValueError):
                shifted_diagonal_reads(2, "ZC", 0, 2, (1, 1), slope=slope)
        with self.assertRaises(ValueError):
            poc.family_parameters(4, "unproved_family")
        with self.assertRaises(ValueError):
            poc.shifted_zc_lower_witnesses(4, 4)
        with self.assertRaises(ValueError):
            poc.insensitive_column_reconstruction(0)
        with self.assertRaises(ValueError):
            poc.materialized_family(9, "reflected_shift", "ZC")
        with self.assertRaises(ValueError):
            poc.materialized_family(4, "reflected_shift", "LEX")
        with self.assertRaises(ValueError):
            poc.paired_study(0)
        with self.assertRaises(ValueError):
            poc.paired_study(32, 9)


if __name__ == "__main__":
    unittest.main()
