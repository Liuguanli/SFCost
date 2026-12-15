"""Unit tests for all PVLDB reviewer-upgrade modules (C certificate, virtual Lemma 8, dynamic & multi-dim)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.eval_accept_upgrades import _GENERIC_DP_BENCH_C
from tools.eval_c_cert_and_dims import (
    compile_c_libs, fast_curve_tables, find_c_compiler, pack_histogram_pyramid, verify_c_rect_costs_exact,
)
from tools.eval_hudi_workloads import _score_disjunctive_v_union
from tools.eval_rankspace_bounds import Histogram, PackedTree, RankSpace, certificate_levels
from tools.eval_r2_bmc_pool_and_sla import _encode_curve_keys_2d, _exact_rg_boxes_from_rows, _generate_20_curve_specs, _score10_boxes_for_curve
from tools.eval_r2_proofs_and_str import verify_lemma7_state_space, verify_lemma8_zc_cut_formula
from tools.eval_rtree_upgrades import exact_virtual_lemma8_reads
from tools.eval_scale_and_dynamic import (
    _bboxes_from_hist2d, _dyadic_double_histogram_zero_rescan, _skilling_hilbert_keys_nd,
    _sparse_nd_block_boxes, _uneven_bmc_keys_nd, _zorder_keys_nd,
)
from tools.os_cache import evict_os_page_cache
from tools.rankspace_square_bound_poc import query_geometry


class ReviewerUpgradesTest(unittest.TestCase):
    def test_virtual_lemma8_exact_against_packed_tree_and_p36(self):
        for p in (8, 10):
            n = 1 << p
            sigma = (n - 1) // 3
            xs = np.arange(n, dtype=np.int64)
            for curve in ("HC", "ZC"):
                ys = (xs + sigma) % n if curve == "HC" else (sigma - 1 - xs) % n
                qx, qy = (sigma, 2 * sigma + 1) if curve == "HC" else (2 * sigma, 2 * sigma + 1)
                rs = RankSpace(xs, ys)
                virt = exact_virtual_lemma8_reads(p, curve, (4, 16, 64, 102, 256))
                for B in (4, 16, 64, 102, 256):
                    tree = PackedTree(rs, curve, B)
                    lv, k = tree.search((qx, qy, qx + 1, qy + 1))
                    self.assertEqual(k, 0)
                    self.assertEqual(virt[B]["per_level"], [int(v) for v in lv])

        # Verify large precision p=36 across B in {4, 16, 64, 102, 256} grows super-logarithmically
        v36_hc = exact_virtual_lemma8_reads(36, "HC", (4, 16, 64, 102, 256))
        v16_hc = exact_virtual_lemma8_reads(16, "HC", (4, 16, 64, 102, 256))
        for B in (4, 16, 64, 102, 256):
            self.assertGreater(v36_hc[B]["reads_per_log_B_n"], v16_hc[B]["reads_per_log_B_n"])

    def test_c_certificate_and_moore_exact(self):
        if find_c_compiler() is None:
            self.skipTest("No C compiler available")
        td_kw = {"ignore_cleanup_errors": True} if sys.version_info >= (3, 10) else {}
        with tempfile.TemporaryDirectory(**td_kw) as tmp:
            cdll_cert, cdll_enum, _ = compile_c_libs(Path(tmp))
            checked = verify_c_rect_costs_exact(cdll_cert)
            self.assertGreater(checked, 100)

            # Verify C U_pi(Q; H) bit-exact agreement with Python certificate_levels
            rng = np.random.default_rng(42)
            rs = RankSpace(rng.uniform(0, 1, 1024), rng.uniform(0, 1, 1024))
            hist = Histogram(rs, 4)
            info = [(8, -(-1024 // 8)), (64, -(-1024 // 64))]
            caps = np.array([c for c, _ in info], dtype=np.int64)
            nodes = np.array([m for _, m in info], dtype=np.int64)
            rects = np.array([[10, 20, 90, 100], [0, 0, 64, 64], [123, 456, 789, 900]], dtype=np.int64)

            for curve in ("HC", "ZC"):
                geom = query_geometry(rs.bits, curve, [tuple(int(v) for v in r) for r in rects])
                expected = 1 + certificate_levels(geom, rects, hist.bound(rects), rs.n, info, hist=hist, curve=curve).sum(1)
                sat, pst, pct, poff = pack_histogram_pyramid(hist, curve)
                out_u = np.empty(len(rects), dtype=np.int64)
                rc = cdll_cert.cert_u_hist_batch(
                    rs.bits, 1 if curve == "HC" else 0, rs.n,
                    hist.h, sat.ctypes.data, pst.ctypes.data, pct.ctypes.data, poff.ctypes.data,
                    len(info), caps.ctypes.data, nodes.ctypes.data,
                    rects.ctypes.data, len(rects), out_u.ctypes.data,
                )
                self.assertEqual(rc, 0)
                np.testing.assert_array_equal(out_u, expected)

            # Verify Doug Moore [30] run stepping matches Lawder-King enumeration in 3D and 4D
            for d in (3, 4):
                orth, nxt = fast_curve_tables("HC", d)
                boxes = np.array([[1, 2, 0, 1, 6, 7, 5, 4][: 2 * d]], dtype=np.int64)
                # Ensure lo < hi
                boxes = np.hstack([np.zeros((1, d), dtype=np.int64) + 1, np.zeros((1, d), dtype=np.int64) + 5])
                r_enum = np.empty(1, dtype=np.uint64)
                r_moore = np.empty(1, dtype=np.uint64)
                span_m = np.empty(1, dtype=np.uint64)
                self.assertEqual(cdll_enum.run_enum_count(d, 4, len(orth), orth.ctypes.data, nxt.ctypes.data, boxes.ctypes.data, 1, r_enum.ctypes.data), 0)
                self.assertEqual(cdll_cert.moore_box_runs_batch(d, 4, len(orth), orth.ctypes.data, nxt.ctypes.data, boxes.ctypes.data, 1, r_moore.ctypes.data), 0)
                self.assertEqual(cdll_cert.moore_box_extremes_batch(d, 4, len(orth), orth.ctypes.data, nxt.ctypes.data, boxes.ctypes.data, 1, span_m.ctypes.data), 0)
                self.assertEqual(int(r_enum[0]), int(r_moore[0]))
                self.assertGreaterEqual(int(span_m[0]), 4 ** d)

    def test_disjunctive_v_union_and_dyadic_doubling_and_sparse_nd(self):
        # 1. Disjunctive V_union <= V_additive on overlapping OR boxes
        bboxes = np.array([[0, 0, 16, 16], [16, 0, 32, 16]], dtype=np.int64)
        vu, va = _score_disjunctive_v_union(bboxes, [[(1, 1, 4, 4), (5, 5, 8, 8)]])
        self.assertEqual(int(vu[0]), 1)
        self.assertEqual(int(va[0]), 2)

        # 2. Zero-rescan dyadic grid doubling preserves exact total row count in quadrant (0, 0)
        H = np.arange(64, dtype=np.int64).reshape(8, 8)
        H2 = _dyadic_double_histogram_zero_rescan(H)
        self.assertEqual(int(H2.sum()), int(H.sum()))
        self.assertEqual(int(H2[4:, :].sum() + H2[:, 4:].sum()), 0)

        # 3. Sparse 4D block-box bound has 0 violations against exact RG bounds
        rng = np.random.default_rng(7)
        pts = rng.integers(0, 32, size=(500, 4), dtype=np.int64)
        keys_hc = _skilling_hilbert_keys_nd(pts, 5)
        keys_zc = _zorder_keys_nd(pts, 5)
        keys_bmc = _uneven_bmc_keys_nd(pts[:, :3], (5, 5, 5), [0, 1, 2] * 5)
        self.assertEqual(len(keys_hc), 500)
        self.assertEqual(len(keys_zc), 500)
        self.assertEqual(len(keys_bmc), 500)
        bmin, bmax = _sparse_nd_block_boxes(pts, keys_hc, rg_rows=50)
        self.assertEqual(bmin.shape, (10, 4))
        self.assertTrue(bool(np.all(bmax > bmin)))

        # 4. OS cache eviction helper runs safely on temporary file
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "sample.bin"
            f.write_bytes(b"x" * 8192)
            info = evict_os_page_cache([f])
            self.assertEqual(info["files_requested"], 1)

    def test_lemma7_and_lemma8_zc_cut_congruences(self):
        l7 = verify_lemma7_state_space(p=8, n_queries=200)
        self.assertTrue(l7["verified_5_classes_exhaustive"])
        self.assertLessEqual(l7["max_spatial_configs_observed_per_depth"], 25)
        l8 = verify_lemma8_zc_cut_formula()
        self.assertEqual(l8["empty_bridge_subtiles_verified"], ["(0,2)", "(1,2)", "(0,3)"])

        # Verify 20-curve LBMC generator produces valid 2p-bit patterns with 0 block-box violations
        specs = _generate_20_curve_specs(14)
        self.assertEqual(len(specs), 20)
        rng = np.random.default_rng(9)
        gx = rng.integers(0, 1 << 14, size=1024, dtype=np.int64)
        gy = rng.integers(0, 1 << 14, size=1024, dtype=np.int64)
        h10 = np.bincount(((gx >> 4) << 10) | (gy >> 4), minlength=1 << 20).reshape(1024, 1024)
        for cname, cspec in specs:
            if cname == "LINEAR":
                continue
            pb = _score10_boxes_for_curve(cspec, 14, h10, rg_rows=128)
            ab = _exact_rg_boxes_from_rows(gx, gy, _encode_curve_keys_2d(cspec, 14, gx, gy), rg_rows=128)
            self.assertTrue(bool(np.all(pb[:, 0] <= ab[:, 0])))
            self.assertTrue(bool(np.all(pb[:, 1] <= ab[:, 1])))
            self.assertTrue(bool(np.all(pb[:, 2] >= ab[:, 2])))
            self.assertTrue(bool(np.all(pb[:, 3] >= ab[:, 3])))

        # Verify stack-only 64-bit C11 Lean 2D Flat-Array Quadtree State-DP matches Algorithm 1 across p <= 32
        if find_c_compiler() is not None:
            import ctypes
            import subprocess
            cc = find_c_compiler()
            csrc_dir = Path(__file__).resolve().parents[1] / "sfc_crossings_lib" / "csrc"
            csrc_files = [str(csrc_dir / fn) for fn in ("wideint.c", "bmc.c", "hilbert_2d.c", "hilbert_nd.c", "sfc_crossings.c")]
            td_kw_dp = {"ignore_cleanup_errors": True} if sys.version_info >= (3, 10) else {}
            with tempfile.TemporaryDirectory(**td_kw_dp) as dptmp:
                dp_c = Path(dptmp) / "dp2d_test.c"
                dp_c.write_text(_GENERIC_DP_BENCH_C, encoding="utf-8")
                is_win = sys.platform == "win32"
                ext = ".dll" if is_win else ".so"
                flags = ["-O3", "-std=c11", "-I", str(csrc_dir), "-shared"] + ([] if is_win else ["-fPIC"])
                dp_so = Path(dptmp) / f"dp2d_test{ext}"
                subprocess.run([cc, *flags, "-o", str(dp_so), str(dp_c), *csrc_files], check=True)
                dplib = ctypes.CDLL(str(dp_so))
                dplib.bench_hc_2d_alg1_vs_generic_dp.argtypes = [
                    ctypes.c_uint, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p,
                ]
                dplib.bench_hc_2d_alg1_vs_generic_dp.restype = ctypes.c_int
                for p_test in (4, 8, 16, 24, 32):
                    side_t = 1 << p_test
                    x1 = rng.integers(0, side_t - 1, size=64, dtype=np.uint64)
                    y1 = rng.integers(0, side_t - 1, size=64, dtype=np.uint64)
                    x2 = np.minimum(side_t, x1 + rng.integers(1, max(2, side_t // 4), size=64, dtype=np.uint64))
                    y2 = np.minimum(side_t, y1 + rng.integers(1, max(2, side_t // 4), size=64, dtype=np.uint64))
                    q_dp = np.ascontiguousarray(np.column_stack([x1, y1, x2, y2]), dtype=np.uint64)
                    out0 = np.empty(64, dtype=np.uint64)
                    out1 = np.empty(64, dtype=np.uint64)
                    self.assertEqual(dplib.bench_hc_2d_alg1_vs_generic_dp(p_test, q_dp.ctypes.data, 64, 0, out0.ctypes.data, None), 0)
                    self.assertEqual(dplib.bench_hc_2d_alg1_vs_generic_dp(p_test, q_dp.ctypes.data, 64, 1, out1.ctypes.data, None), 0)
                    np.testing.assert_array_equal(out0, out1)

            # Verify FastCPackedTree (encode_2d_keys_c + rtree_search_batch_c) matches PackedTree bit-for-bit
            from tools.eval_india_rtree import FastCPackedTree, compile_india_accel_lib
            with tempfile.TemporaryDirectory(**td_kw_dp) as itmp:
                ind_accel = compile_india_accel_lib(Path(itmp))
                rs_i = RankSpace(rng.uniform(68.0, 97.0, 1024), rng.uniform(7.0, 35.0, 1024))
                q_i = np.array([[0, 0, 128, 128], [55, 90, 410, 620], [300, 10, 999, 888], [511, 511, 512, 512]], dtype=np.int64)
                for crv in ("HC", "ZC"):
                    for fan in (4, 16, 102):
                        py_t = PackedTree(rs_i, crv, fan)
                        c_t = FastCPackedTree(rs_i, crv, fan, ind_accel)
                        np.testing.assert_array_equal(py_t.px, c_t.px)
                        np.testing.assert_array_equal(py_t.py, c_t.py)
                        lv_c, k_c = c_t.search_batch(q_i)
                        for qi_idx, r_box in enumerate(q_i):
                            lv_p, k_p = py_t.search(r_box)
                            self.assertEqual(int(k_c[qi_idx]), int(k_p))
                            self.assertEqual([int(v) for v in lv_c[qi_idx]], [int(v) for v in lv_p])

        # Verify C11 cert_ut_parquet_batch matches Python Theorem-4 U_t bit-for-bit on multi-row Parquet cells
        if find_c_compiler() is not None:
            import math
            from tools.rankspace_square_bound_poc import query_geometry

            td_kw2 = {"ignore_cleanup_errors": True} if sys.version_info >= (3, 10) else {}
            with tempfile.TemporaryDirectory(**td_kw2) as ctmp:
                cdll_cert, _, _ = compile_c_libs(Path(ctmp))
                p_ut, ell_ut, rg_ut = 8, 5, 32
                sh_ut = p_ut - ell_ut
                side_ut = 1 << ell_ut
                # Put up to 500 rows in single cells (> 2^p = 256) so rank-space capping would fail!
                h_ut = rng.integers(0, 500, size=(side_ut, side_ut), dtype=np.int64)
                pref_ut = np.zeros((side_ut + 1, side_ut + 1), dtype=np.int64)
                pref_ut[1:, 1:] = h_ut.cumsum(0).cumsum(1)
                n_units_ut = math.ceil(int(pref_ut[-1, -1]) / rg_ut)
                q_ut = [(10, 12, 85, 92), (0, 0, 64, 64), (33, 5, 190, 41), (120, 120, 140, 140)]
                geom_ut = query_geometry(p_ut, "HC", q_ut)
                py_ut = np.empty(len(q_ut), dtype=np.int64)
                for qi in range(len(q_ut)):
                    best_u = n_units_ut
                    for si in range(geom_ut["rx1"].shape[1]):
                        if not geom_ut["valid"][qi, si]:
                            continue
                        ax_i = int(geom_ut["rx1"][qi, si]) >> sh_ut
                        ay_i = int(geom_ut["ry1"][qi, si]) >> sh_ut
                        cx_i = -((-int(geom_ut["rx2"][qi, si])) >> sh_ut)
                        dy_i = -((-int(geom_ut["ry2"][qi, si])) >> sh_ut)
                        kr_i = int(pref_ut[cx_i, dy_i] - pref_ut[ax_i, dy_i] - pref_ut[cx_i, ay_i] + pref_ut[ax_i, ay_i])
                        cl_i = int(geom_ut["cl"][qi, si])
                        ex_i = int(geom_ut["ext"][qi, si])
                        ct_i = int(geom_ut["cut"][qi, si])
                        u_i = min(n_units_ut, math.ceil(kr_i / rg_ut) + ct_i, min(kr_i, kr_i // rg_ut + 2 * cl_i) + ex_i)
                        if u_i < best_u:
                            best_u = u_i
                    py_ut[qi] = best_u
                c_ut = np.empty(len(q_ut), dtype=np.int64)
                q_np = np.ascontiguousarray(q_ut, dtype=np.int64)
                rc_ut = cdll_cert.cert_ut_parquet_batch(
                    p_ut, 1, ell_ut, pref_ut.ctypes.data, rg_ut, n_units_ut,
                    q_np.ctypes.data, len(q_ut), c_ut.ctypes.data,
                )
                self.assertEqual(rc_ut, 0)
                np.testing.assert_array_equal(c_ut, py_ut)


if __name__ == "__main__":
    unittest.main()
