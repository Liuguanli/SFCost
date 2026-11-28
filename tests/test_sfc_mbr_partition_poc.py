import itertools
import unittest

from tools import sfc_mbr_partition_poc as poc


class MbrPartitionTests(unittest.TestCase):
    def test_all_small_rectangles_and_orientations(self):
        result = poc.verify_partitions(2)
        self.assertEqual(result["all_rectangle_checks"], 220)
        self.assertEqual(result["orientation_checks"], 24)

    def test_greedy_partition_is_minimum(self):
        order = poc.independent_order(2, "HC")
        for x1, y1 in itertools.product(range(4), repeat=2):
            for x2, y2 in itertools.product(range(x1 + 1, 5), range(y1 + 1, 5)):
                query = ((x1, y1), (x2, y2))
                masks = [poc.region_mask(point, query) for point in order]
                optimum = [0] + [len(order) + 1] * len(order)
                for end in range(1, len(order) + 1):
                    common = 31
                    for start in range(end - 1, -1, -1):
                        common &= masks[start]
                        if not common:
                            break
                        optimum[end] = min(optimum[end], optimum[start] + 1)
                self.assertEqual(len(poc.enumerated_partition(order, query)), optimum[-1])

    def test_exhaustive_rank_data_with_short_tail(self):
        families, count = poc.verify_rank_permutations(5)
        self.assertGreater(count, 100000)
        for row in families:
            self.assertLessEqual(row["actual_worst_reads"], row["certificate_worst_upper"])
            self.assertLessEqual(row["certificate_worst_upper"], row["generic_cell_worst_upper"])

    def test_nontrivial_pointwise_improvement(self):
        query = ((85, 85), (86, 86))
        for curve in ("HC", "ZC"):
            bound = poc.partition_tree_bound(8, curve, query, 256, 16)
            direct = poc.rankspace_access_bounds(8, curve, query, 256, 16)
            self.assertEqual(bound["tree_upper"], 9)
            self.assertEqual(bound["generic_cell_upper"], 11)
            self.assertEqual(direct["tree_upper"], 17)

    def test_singleton_two_cuts_per_recursive_level(self):
        for bits in range(1, 5):
            n = 1 << bits
            for curve in ("HC", "ZC"):
                for point in itertools.product(range(n), repeat=2):
                    result = poc.safe_partition(bits, curve, (point, tuple(v + 1 for v in point)))
                    self.assertLessEqual(result["cuts"], 2 * bits)
        for exponent in range(1, 5):
            n = 4 ** exponent
            for curve in ("HC", "ZC"):
                point = (n // 3, 2 * (n // 3) + 1)
                bound = poc.partition_tree_bound(2 * exponent, curve,
                                                 (point, tuple(v + 1 for v in point)), n, 4)
                self.assertLessEqual(bound["tree_upper"], poc.singleton_worst_upper(exponent))
            self.assertLessEqual(poc.singleton_worst_upper(exponent), 2 * exponent ** 2 - exponent)

    def test_nonempty_single_node_and_full_domain(self):
        for records in (1, 3, 8, 9):
            bits = (records - 1).bit_length()
            for curve in ("HC", "ZC"):
                bound = poc.partition_tree_bound(bits, curve, ((0, 0), (records, records)),
                                                 records, 2)
                self.assertEqual(bound["tree_upper"], poc.full_tree_nodes(records, 2))
                bound = poc.partition_tree_bound(bits, curve, ((0, 0), (1, 1)),
                                                 records, max(records, 2))
                self.assertEqual(bound["tree_upper"], 1)

    def test_empty_query(self):
        self.assertEqual(poc.partition_tree_bound(3, "HC", ((1, 1), (1, 2)), 8, 2)["tree_upper"], 0)

    def test_coarsest_scale_caps_whole_tree(self):
        scales = poc.certificate_scales(4, "HC", ((2, 3), (4, 7)), 13)
        self.assertEqual(scales[-1]["cuts"], 0)
        self.assertEqual(scales[-1]["rank_budget"], 13)

    def test_high_precision_uses_bounded_normalized_states(self):
        n = 1 << 64
        query = ((n // 3, n // 5), (n // 3 + n // 16, n // 5 + n // 8))
        for curve in ("HC", "ZC"):
            result = poc.safe_partition(64, curve, query)
            self.assertLessEqual(result["memo_states"], 200 * 65)
            self.assertLessEqual(result["cuts"], result["generic_cell_cuts"])

    def test_implicit_permutation_oracle_matches_explicit_tree(self):
        for bits in range(1, 5):
            n = 1 << bits
            for curve in ("HC", "ZC"):
                keys = {point: index for index, point in enumerate(poc.independent_order(bits, curve))}
                for shift in range(n):
                    points = sorted(((x, (x + shift) % n) for x in range(n)), key=keys.__getitem__)
                    for fanout in (2, 3, 4):
                        levels = poc.oracle_levels(points, fanout)
                        for point in ((n // 3, (n // 3 + shift) % n), (n // 2, n // 2)):
                            query = (point, tuple(v + 1 for v in point))
                            implicit = poc.shifted_diagonal_reads(bits, curve, shift, fanout, point)
                            self.assertEqual(implicit["tree_reads"], poc.oracle_visits(levels, query))
                            for actual, expected in zip(implicit["levels"], levels[:-1]):
                                count = sum(all(box[0][i] <= point[i] < box[1][i] for i in (0, 1))
                                            for box in expected)
                                self.assertEqual(actual["actual_reads"], count)

    def test_structured_hc_lower_bound_witnesses(self):
        for exponent in (2, 3, 4, 8, 16, 32):
            n = 4 ** exponent
            shift = (n - 1) // 3
            result = poc.shifted_diagonal_reads(2 * exponent, "HC", shift, 4, (shift, 2 * shift + 1))
            self.assertEqual(result["query_answer_count"], 0)
            for level, actual in enumerate(result["levels"], 1):
                groups = [w["group"] for w in poc.shifted_hc_lower_witnesses(exponent, level)]
                self.assertEqual(len(groups), len(set(groups)))
                self.assertTrue(set(groups) <= set(actual["hit_groups"]))
                j = max(0, exponent - level - 2)
                self.assertEqual(len(groups), j - j // actual["capacity"])

    def test_lower_bound_prefix_and_band_structure(self):
        from tools.hilbert_cost_2d_reference import hilbert_index_2d

        for exponent in (2, 3, 4, 5):
            n = 4 ** exponent
            shift = (n - 1) // 3
            points = sorted(((x, (x + shift) % n) for x in range(n)),
                            key=lambda p: hilbert_index_2d(2 * exponent, *p))
            for depth in range(exponent - 1):
                side = 4 ** (exponent - depth)
                local_shift = (side - 1) // 3
                origin = (shift - local_shift, 2 * shift - 2 * local_shift)
                ranks = [i for i, point in enumerate(points)
                         if all(origin[a] <= point[a] < origin[a] + side for a in (0, 1))]
                prefix = (4 ** (exponent + 1) - 4 ** (exponent - depth + 1) - 3 * depth) // 9
                self.assertEqual(ranks[0], prefix)
                self.assertEqual(ranks, list(range(ranks[0], ranks[-1] + 1)))
                quarter, small = side // 4, (side // 4 - 1) // 3
                cut = prefix + quarter
                band_points = points[cut - small:cut + small]
                low = [(x, y) for x, y in band_points
                       if origin[0] + quarter - small <= x < origin[0] + quarter]
                high = [(x, y) for x, y in band_points
                        if origin[0] + 2 * quarter - small <= x < origin[0] + 2 * quarter]
                self.assertEqual(len(low), small)
                self.assertEqual(len(high), small)
                self.assertEqual(set(low) | set(high), set(band_points))

    def test_larger_explicit_shifted_permutations(self):
        from tools.hilbert_cost_2d_reference import hilbert_index_2d
        from tools.sfc_cost_2d import morton_key

        for bits in (6, 8, 10, 12):
            n, shift = 1 << bits, ((1 << bits) - 1) // 3
            point = (shift, 2 * shift + 1)
            for curve in ("HC", "ZC"):
                points = sorted(((x, (x + shift) % n) for x in range(n)),
                                key=(lambda p: hilbert_index_2d(bits, *p)) if curve == "HC"
                                else (lambda p: morton_key(bits, p)))
                levels = poc.oracle_levels(points, 4)
                query = (point, tuple(v + 1 for v in point))
                result = poc.shifted_diagonal_reads(bits, curve, shift, 4, point)
                self.assertEqual(result["tree_reads"], poc.oracle_visits(levels, query))

    def test_invalid_inputs(self):
        for bits, curve, query in ((-1, "HC", ((0, 0), (1, 1))),
                                    (3, "LEX", ((0, 0), (1, 1))),
                                    (3, "HC", ((0, 0), (9, 1))),
                                    (3, "HC", ((0, 0), (True, 1)))):
            with self.assertRaises(ValueError):
                poc.safe_partition(bits, curve, query)
        with self.assertRaises(ValueError):
            poc.safe_partition(3, "HC", ((0, 0), (0, 1)))
        with self.assertRaises(ValueError):
            poc.partition_tree_bound(3, "HC", ((0, 0), (5, 1)), 4, 2)
        with self.assertRaises(ValueError):
            poc.partition_tree_bound(3, "HC", ((0, 0), (1, 1)), 8, 1)


if __name__ == "__main__":
    unittest.main()
