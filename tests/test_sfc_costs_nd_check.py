import unittest

from tools import sfc_costs_nd_check as nd


class SfcCostsNdCheckTest(unittest.TestCase):
    def test_exhaustive_required_ranges(self):
        summary = dict(nd.run_verification())
        self.assertEqual(summary["exhaustive d=2 p<= 4 box-cost curve-cases"], 59703)
        self.assertEqual(summary["exhaustive d=2 p<= 4 cut curve-cases"], 204)
        self.assertEqual(summary["exhaustive d=3 p<= 3 box-cost curve-cases"], 143049)
        self.assertEqual(summary["exhaustive d=3 p<= 3 cut curve-cases"], 153)
        self.assertEqual(summary["exhaustive d=4 p<= 2 box-cost curve-cases"], 30243)
        self.assertEqual(summary["exhaustive d=4 p<= 2 cut curve-cases"], 96)
        self.assertEqual(summary["seeded random box-cost curve-cases"], 1800)
        self.assertEqual(summary["seeded random cut checks"], 7200)
        self.assertEqual(summary.get("mismatches", 0), 0)

    def test_zc_2d_cut_laws_reduce_to_paper_formulas(self):
        for p in range(1, 6):
            n = 1 << p
            for b in range(1, n):
                nu = (b & -b).bit_length() - 1
                self.assertEqual(nd.zc_cut(p, 2, 0, b), 2 * n // (1 << nu) - 1)
                self.assertEqual(nd.zc_cut(p, 2, 1, b), n // (1 << nu) - 1)

    def test_skilling_2d_is_paper_hilbert_curve(self):
        from tools.hilbert_cost_2d_reference import hilbert_index_2d
        from tools.hilbert_cost_nd_reference import reference_point

        for p in range(1, 5):
            for key in range(1 << (2 * p)):
                self.assertEqual(hilbert_index_2d(p, *reference_point(p, 2, key)), key)


if __name__ == "__main__":
    unittest.main()
