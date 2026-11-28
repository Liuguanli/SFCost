import itertools
import unittest

from tools import hilbert_face_bounds_poc as poc


class HilbertFaceTests(unittest.TestCase):
    def test_first_order_axis_anisotropy(self):
        for dimensions, expected in ((2, (1, 2)), (3, (1, 2, 4))):
            oracle = poc.FaceOracle(1, dimensions)
            self.assertEqual(tuple(oracle.count(axis, 1, (0,) * (dimensions - 1),
                                                (2,) * (dimensions - 1))
                                   for axis in range(dimensions)), expected)

    def test_native_face_identity_and_external_faces(self):
        for dimensions in (2, 3):
            oracle = poc.FaceOracle(2, dimensions)
            for axis, boundary in itertools.product(range(dimensions), range(5)):
                for lower in itertools.product(range(4), repeat=dimensions - 1):
                    upper = tuple(a + 1 for a in lower)
                    self.assertEqual(
                        poc.calculated_face(oracle.curve, axis, boundary, lower, upper),
                        oracle.count(axis, boundary, lower, upper),
                    )
                    if boundary in (0, 4):
                        self.assertEqual(oracle.count(axis, boundary, lower, upper), 0)

    def test_face_decomposition_matches_path_membership(self):
        for dimensions in (2, 3):
            oracle = poc.FaceOracle(2, dimensions)
            intervals = ((0, 1), (1, 3), (0, 4), (3, 4))
            for ranges in itertools.product(intervals, repeat=dimensions):
                lower, upper = tuple(a for a, _ in ranges), tuple(b for _, b in ranges)
                self.assertEqual(oracle.query_count(lower, upper),
                                 oracle.direct_membership(lower, upper))

    def test_empty_faces_and_queries(self):
        for dimensions in (2, 3):
            oracle = poc.FaceOracle(2, dimensions)
            lower = (1,) * dimensions
            upper = (1,) + (3,) * (dimensions - 1)
            self.assertEqual(oracle.query_count(lower, upper), 0)
            self.assertEqual(oracle.query_count(lower, upper),
                             oracle.direct_membership(lower, upper))
            self.assertEqual(poc.calculated_face(oracle.curve, 0, 2,
                                                lower[1:], lower[1:]), 0)
            with self.assertRaises(ValueError):
                oracle.query_count((0,) * dimensions, (5,) * dimensions)

    def test_independent_edges_can_be_simultaneously_unattainable(self):
        rows, _ = poc.query_study(2, 3)
        self.assertTrue(any(r["independent_face_upper"] > r["ground_truth_worst_crossings"]
                            for r in rows))
        for row in rows:
            self.assertEqual(row["ground_truth_worst_crossings"], row["calculated_worst_crossings"])
            self.assertLessEqual(row["ground_truth_worst_crossings"], row["independent_face_upper"])
            self.assertLessEqual(row["independent_face_upper"], row["geometric_degree_upper"])
            self.assertIsNone(row["rankspace_upper"])

    def test_all_horizontal_lengths_reach_area_bound(self):
        oracle = poc.FaceOracle(3, 2)
        for length in range(1, 9):
            maximum, _, _ = poc.maximum_face(oracle, 1, (length,))
            self.assertEqual(maximum, length)
            if length <= 4:
                vertical, _, _ = poc.maximum_face(oracle, 0, (length,))
                self.assertEqual(vertical, length)

    def test_3d_rectangular_face_witnesses(self):
        oracle = poc.FaceOracle(2, 3)
        for axis in range(3):
            for shape in ((1, 4), (2, 2), (4, 1)):
                maximum, (b, lo), _ = poc.maximum_face(oracle, axis, shape)
                hi = tuple(a + w for a, w in zip(lo, shape))
                self.assertEqual(maximum, oracle.count(axis, b, lo, hi))
                self.assertLessEqual(maximum, 4)

    def test_validation(self):
        for bits, dimensions in ((0, 2), (2, 4), (8, 3)):
            with self.assertRaises(ValueError):
                poc.FaceOracle(bits, dimensions)
        oracle = poc.FaceOracle(2, 2)
        for axis, boundary, low, high in ((-1, 1, (0,), (1,)),
                                          (2, 1, (0,), (1,)),
                                          (0, 5, (0,), (1,)),
                                          (0, 1, (), ())):
            with self.assertRaises(ValueError):
                poc.calculated_face(oracle.curve, axis, boundary, low, high)
        with self.assertRaises(ValueError):
            poc.maximum_face(oracle, 0, (5,))


if __name__ == "__main__":
    unittest.main()
