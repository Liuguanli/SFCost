import unittest

from tools import rankspace_worstcase_poc as poc


class WorstCasePoCTests(unittest.TestCase):
    def test_hilbert_templates_and_coarsening(self):
        result = poc.verify_templates()
        self.assertEqual(result["checks"], 64)
        self.assertEqual(result["minimum_internal_edges_per_row_or_column"], 1)
        rows, checks = poc.verify_structural(4)
        self.assertGreater(checks, 0)
        for row in rows:
            if row["curve"] == "HC":
                self.assertLessEqual(row["maximum_category_changes"], row["refined_hc_envelope"])

    def test_hilbert_bound_does_not_transfer_to_z_order(self):
        order = poc.independent_order(2, "ZC")
        maximum = max(poc.strip_categories(order, 0, j, j + 1) for j in range(4))
        self.assertEqual(maximum, 9)
        self.assertGreater(maximum, poc.strip_envelope(4, False))
        self.assertGreater(maximum, poc.strip_envelope(4, True))

    def test_small_exact_tree_oracle(self):
        # Two leaves and a root; the second leaf's MBR misses this query.
        levels = poc.oracle_levels([(0, 0), (1, 1), (2, 2), (3, 3)], 2)
        self.assertEqual(poc.oracle_visits(levels, ((0, 0), (1, 1))), 2)
        self.assertEqual(poc.oracle_visits(levels, ((0, 0), (4, 4))), 3)
        self.assertEqual(poc.full_tree_nodes(4, 2), 3)

    def test_all_rank_permutations_through_four_records(self):
        maxima, counts = poc.verify_rank_permutations(4)
        self.assertGreater(counts["query_cases"], 10000)
        self.assertEqual(counts["line_cases"], 796)
        for row in maxima:
            self.assertLessEqual(
                row["actual_worst_tree_reads"],
                poc.full_tree_nodes(row["records"], row["fanout"]),
            )

    def test_separable_worst_case_equals_all_positions(self):
        cuts = poc.native_cuts(3, "HC")
        for width in range(1, 9):
            for height in range(1, 9):
                expected = max(
                    cuts[0][x] + cuts[0][x + width] + cuts[1][y] + cuts[1][y + height]
                    for x in range(9 - width) for y in range(9 - height)
                )
                actual, (x, y) = poc.worst_full_cut(cuts, 8, width, height)
                self.assertEqual(actual, expected)
                self.assertEqual(actual, cuts[0][x] + cuts[0][x + width]
                                 + cuts[1][y] + cuts[1][y + height])

    def test_one_cell_worst_full_cut_saturates(self):
        for curve in ("HC", "ZC"):
            budget, _ = poc.worst_full_cut(poc.native_cuts(4, curve), 16, 1, 1)
            self.assertEqual(poc.tree_from_cut_budget(16, 2, 1, budget),
                             poc.full_tree_nodes(16, 2))

    def test_explicit_hc_envelope_dominance_and_strict_win(self):
        rows = poc.finite_envelope_table()
        self.assertTrue(any(row["refined_hc_tree_upper"] < row["generic_hc_tree_upper"]
                            for row in rows))
        for row in rows:
            self.assertLessEqual(row["refined_hc_tree_upper"], row["generic_hc_tree_upper"])
            self.assertLessEqual(row["generic_hc_tree_upper"], row["full_tree_nodes"])

    def test_total_domain_and_single_node(self):
        for records in range(2, 9):
            grid = 1 << (records - 1).bit_length()
            for refined in (False, True):
                self.assertEqual(
                    poc.shape_tree_envelope(records, 2, grid, records, records, refined),
                    poc.full_tree_nodes(records, 2),
                )
                self.assertEqual(poc.shape_tree_envelope(records, records, grid, 1, 1, refined), 1)

    def test_validation(self):
        for cells in (0, 3, -1, True):
            with self.assertRaises(ValueError):
                poc.strip_envelope(cells, True)
        for records, capacity, grid in ((0, 2, 8), (9, 2, 8), (8, 1, 8), (4, 2, 6)):
            with self.assertRaises(ValueError):
                poc.line_envelope(records, capacity, grid, True)
        with self.assertRaises(ValueError):
            poc.shape_tree_envelope(8, 2, 8, 9, 1, True)
        with self.assertRaises(ValueError):
            poc.tree_from_cut_budget(8, 2, 1, -1)


if __name__ == "__main__":
    unittest.main()
