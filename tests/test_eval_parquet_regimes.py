import unittest

import numpy as np

from tools import eval_parquet_layouts as harness
from tools import eval_parquet_regimes as reg
from tools import parquet_retention_bound_poc as poc


def clustered_cells(rng, bits, n):
    side = 1 << bits
    centres = rng.integers(0, side, size=(4, 2))
    pick = centres[rng.integers(0, 4, size=n)]
    cells = np.clip(pick + rng.normal(0, side / 10, size=(n, 2)).astype(np.int64), 0, side - 1)
    return cells[:, 0].astype(np.int64), cells[:, 1].astype(np.int64)


def random_rect(rng, side):
    x1, x2 = sorted(int(t) for t in rng.choice(side + 1, 2, replace=False))
    y1, y2 = sorted(int(t) for t in rng.choice(side + 1, 2, replace=False))
    return x1, y1, x2, y2


class BlockBoxTests(unittest.TestCase):
    def test_sparse_boxes_match_dense_histogram(self):
        rng = np.random.default_rng(1)
        for bits in (5, 6):
            cx, cy = clustered_cells(rng, bits, 3000)
            n = len(cx)
            for curve in reg.CURVES:
                keys = poc.keys_for(bits, curve, cx, cy)
                for level in range(1, bits + 1):
                    dense = np.bincount(keys >> (2 * (bits - level)), minlength=1 << (2 * level))
                    hist = reg.lex_histogram if curve == "LEX" else reg.square_histogram
                    rects, counts = reg.blocks_in_key_order(curve, bits, level, *hist(cx, cy, bits, level))
                    for kappa in (64, 100, 1024, 5000):
                        spans = [(s, min(n, s + kappa)) for s in range(0, n, kappa)]
                        expected = poc.boxes_from_counts(poc.block_rects(bits, curve, level), dense, spans)
                        got = reg.unit_block_boxes(rects, counts, n, kappa)
                        np.testing.assert_array_equal(got, expected, err_msg=f"{curve} p={bits} l={level} k={kappa}")

    def test_full_depth_boxes_are_cell_boxes(self):
        rng = np.random.default_rng(2)
        bits = 6
        cx, cy = clustered_cells(rng, bits, 2000)
        for curve in reg.CURVES:
            order = np.argsort(poc.keys_for(bits, curve, cx, cy), kind="stable")
            hist = reg.lex_histogram if curve == "LEX" else reg.square_histogram
            rects, counts = reg.blocks_in_key_order(curve, bits, bits, *hist(cx, cy, bits, bits))
            starts = np.arange(0, len(cx), 128)
            np.testing.assert_array_equal(reg.unit_block_boxes(rects, counts, len(cx), 128),
                                          reg.cell_boxes(cx[order], cy[order], starts))

    def test_hilbert_end_cell(self):
        bits = 5
        side = 1 << bits
        self.assertEqual(int(poc.keys_for(bits, "HC", [side - 1], [0])[0]), side * side - 1)
        self.assertEqual(int(poc.keys_for(bits, "ZC", [side - 1], [side - 1])[0]), side * side - 1)


class CountAndRetentionTests(unittest.TestCase):
    def test_exact_counter_with_fringe(self):
        rng = np.random.default_rng(3)
        bits = 8
        cx, cy = clustered_cells(rng, bits, 5000)
        counter = reg.ExactCounter(cx, cy, bits, level=5)
        for _ in range(300):
            x1, y1, x2, y2 = random_rect(rng, 1 << bits)
            expected = int(np.count_nonzero((cx >= x1) & (cx < x2) & (cy >= y1) & (cy < y2)))
            self.assertEqual(counter.count((x1, y1, x2, y2)), expected)

    def test_retained_counts_match_harness_metadata_metrics(self):
        rng = np.random.default_rng(4)
        n, kappa = 1500, 64
        u = rng.normal(0.0, 1.0, n)
        v = rng.normal(0.0, 1.0, n)
        order = np.argsort(u + 0.3 * v, kind="stable")
        su, sv = u[order], v[order]
        starts = np.arange(0, n, kappa)
        lo_u, hi_u = reg.unit_stats(su, starts)
        lo_v, hi_v = reg.unit_stats(sv, starts)
        rgs = [{"u_min": a, "u_max": b, "v_min": c, "v_max": d, "rows": 1, "compressed_bytes": 1}
               for a, b, c, d in zip(lo_u, hi_u, lo_v, hi_v)]
        inv = {"files": [{"u_min": su.min(), "u_max": su.max(), "v_min": sv.min(), "v_max": sv.max(),
                          "row_groups": rgs, "pages": []}]}
        queries = []
        for _ in range(60):
            a, b = sorted(rng.normal(0.0, 1.2, 2))
            c, d = sorted(rng.normal(0.0, 1.2, 2))
            queries.append({"u_lo": a, "u_hi": b, "v_lo": c, "v_hi": d})
        queries.append({"u_lo": float(lo_u[3]), "u_hi": float(hi_u[3]), "v_lo": float(hi_v[3]), "v_hi": float(hi_v[3]) + 1})
        arrays = {k: np.asarray([q[k] for q in queries]) for k in ("u_lo", "u_hi", "v_lo", "v_hi")}
        got = reg.retained_counts(lo_u, hi_u, lo_v, hi_v, arrays)
        expected = [harness.metadata_metrics(inv, q)["rgs_retained"] for q in queries]
        np.testing.assert_array_equal(got, expected)


class CertificateTests(unittest.TestCase):
    def test_certificate_and_estimate_match_poc(self):
        rng = np.random.default_rng(5)
        bits = 6
        cx, cy = clustered_cells(rng, bits, 4000)
        counter = reg.ExactCounter(cx, cy, bits, level=bits)
        qbar = np.asarray([random_rect(rng, 1 << bits) for _ in range(40)], dtype=np.int64)
        for curve in reg.CURVES:
            _, terms, xs = reg.family_terms(bits, curve, qbar, counter.count)
            for kappa in (50, 256):
                units = -(-len(cx) // kappa)
                ut, sa = reg.certificate_values(terms, None, units, kappa)
                for i, q in enumerate(qbar):
                    bound, estimate, _ = poc.theorem_r(bits, curve, tuple(int(t) for t in q), kappa, units, counter.count)
                    self.assertEqual(ut[i], bound)
                    self.assertAlmostEqual(sa[i], estimate)
            seq_x, seq_y = poc.grid_sequence(bits, curve)
            inside = (qbar[:, None, 0] <= seq_x) & (seq_x < qbar[:, None, 2]) & (qbar[:, None, 1] <= seq_y) & (seq_y < qbar[:, None, 3])
            crossings = (inside[:, 1:] != inside[:, :-1]).sum(axis=1)
            np.testing.assert_array_equal(xs, crossings)


class SelectionTests(unittest.TestCase):
    def test_tie_aware_pick(self):
        hit, regret = reg.tie_aware(np.array([1.0, 1.0, 3.0]), np.array([10.0, 12.0, 9.0]))
        self.assertAlmostEqual(hit, 0.0)
        self.assertAlmostEqual(regret, (1 / 9 + 3 / 9) / 2)
        hit, regret = reg.tie_aware(np.array([2.0, 1.0, 3.0]), np.array([10.0, 9.0, 9.0]))
        self.assertEqual((hit, regret), (1.0, 0.0))


class ConfirmTests(unittest.TestCase):
    def test_chunk_ranges_map_reads_to_row_groups(self):
        import tempfile
        from pathlib import Path

        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.parquet"
            table = pa.table({"a": np.arange(3000, dtype=np.int64), "b": np.arange(3000, dtype=np.float64)})
            pq.write_table(table, path, row_group_size=1000, write_page_index=True)
            starts, ends, rgs = reg.chunk_ranges(path)
            md = pq.ParquetFile(path).metadata
            self.assertEqual(len(starts), 6)
            self.assertEqual(sorted(set(rgs.tolist())), [0, 1, 2])
            self.assertLessEqual(int(ends.max()), harness.parquet_footer_start(path))
            for i in range(3):
                sel = rgs == i
                g = md.row_group(i)
                self.assertEqual(int((ends[sel] - starts[sel]).sum()),
                                 sum(g.column(j).total_compressed_size for j in range(g.num_columns)))
            ranges = {"t": (starts, ends, rgs)}
            mid = int(starts[rgs == 1][0]) + 1
            self.assertEqual(reg.touched_row_groups([{"file": "t", "offset": mid, "returned": 2}], ranges), {("t", 1)})
            self.assertEqual(reg.touched_row_groups([{"file": "t", "offset": int(ends.max()), "returned": 50}], ranges), set())
            self.assertEqual(reg.touched_row_groups([{"file": "t", "offset": 0, "returned": int(ends.max())}], ranges),
                             {("t", 0), ("t", 1), ("t", 2)})


if __name__ == "__main__":
    unittest.main()
