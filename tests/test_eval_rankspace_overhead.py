import unittest

import numpy as np

from tools.eval_rankspace_bounds import Histogram, PackedTree, RankSpace, certificate_levels
from tools.eval_rankspace_overhead import ablate, coarsen, full_cut_levels
from tools.rankspace_square_bound_poc import query_geometry


class RankspaceOverheadTests(unittest.TestCase):
    def test_outward_coarsening(self):
        rects = np.asarray([[1, 3, 5, 8], [0, 0, 16, 16]])
        coarse = coarsen(rects, 4, 2)
        np.testing.assert_array_equal(coarse, [[0, 0, 2, 2], [0, 0, 4, 4]])
        self.assertTrue(np.all(coarse[:, :2] * 4 <= rects[:, :2]))
        self.assertTrue(np.all(coarse[:, 2:] * 4 >= rects[:, 2:]))
        np.testing.assert_array_equal(coarsen(rects, 4, 4), rects)
        with self.assertRaises(AssertionError):
            coarsen(rects, 4, 5)

    def test_ablation_matches_saved_form_and_bounds_traversal(self):
        ranks = RankSpace(np.arange(16), (np.arange(16) * 5 + 3) % 16)
        hist = Histogram(ranks, 2)
        rects = np.asarray([[0, 0, 1, 1], [1, 2, 9, 10],
                            [2, 3, 15, 6], [0, 0, 16, 16]])
        for curve in ("HC", "ZC"):
            tree = PackedTree(ranks, curve, 4)
            geometry = query_geometry(ranks.bits, curve, list(map(tuple, rects.tolist())))
            answers = hist.bound(rects)
            k_only = 1 + certificate_levels(
                geometry, rects, answers, ranks.n, tree.info(),
            ).sum(1)
            enhanced = 1 + certificate_levels(
                geometry, rects, answers, ranks.n, tree.info(), hist=hist, curve=curve,
            ).sum(1)
            rows = []
            for i, rect in enumerate(rects):
                reads, _ = tree.search(rect)
                rows.append({
                    "A": 1 + sum(reads), "U_K_h2": k_only[i], "U_H_h2": enhanced[i],
                })
            summary, totals = ablate(
                rows, geometry, rects, ranks.n, tree.info(), hist, curve,
            )
            self.assertEqual(len(summary), 4)
            self.assertTrue(all(v["violations"] == 0 for v in summary.values()))
            np.testing.assert_array_equal(totals["query_K_only"], k_only)
            broken = [dict(r) for r in rows]
            broken[0]["U_H_h2"] += 1
            with self.assertRaises(AssertionError):
                ablate(broken, geometry, rects, ranks.n, tree.info(), hist, curve)

    def test_root_only_tree(self):
        ranks = RankSpace(np.arange(2), np.arange(2))
        hist = Histogram(ranks, 1)
        rects = np.asarray([[0, 0, 1, 1]])
        geometry = query_geometry(1, "HC", [(0, 0, 1, 1)])
        levels = full_cut_levels(geometry, rects, hist.bound(rects), 2, [], hist)
        self.assertEqual(levels.shape, (1, 0))


if __name__ == "__main__":
    unittest.main()
