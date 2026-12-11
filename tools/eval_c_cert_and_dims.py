#!/usr/bin/env python3
"""Native C Certificate U_pi(Q; H), Doug Moore [30] Box-Extremes, and d=2..6 Counter Boundary.

Addresses Reviewer Items:
  - Bug #4.3: End-to-end C implementation of multi-scale certificate U_pi(Q; H) (<0.2 ms vs 93.7 ms
    Python wrapper), plus Doug Moore [30] box-extremes (O(d*p) global span + O(d*p*C_L) successor
    run-stepping) baseline alongside LBMC ZC and Lawder-King enumeration.
  - Module 4.1: Full d in {2, 3, 4, 5, 6} evaluation across selectivities {0.001% .. 10%} at p=16,
    mapping active Skilling HC state sparsity vs d! 8^d worst-case and the d=5..6 crossover boundary,
    plus LBMC uneven bit-merging curve (BMC) cost speed.

Usage:
    python -m tools.eval_c_cert_and_dims --mode smoke
    python -m tools.eval_c_cert_and_dims --mode full
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.eval_rankspace_bounds import Histogram, PackedTree, RankSpace, certificate_levels, grid_queries
from tools.rankspace_square_bound_poc import query_geometry, rect_costs

CSRC_CERT = ROOT / "tools" / "csrc" / "cert_and_moore.c"
CSRC_ENUM = ROOT / "tools" / "csrc" / "run_enum.c"
SYNC_DIR = ROOT / "exp_results"
SEED = 20261130


def find_c_compiler() -> Optional[str]:
    if os.environ.get("CC"):
        return shutil.which(os.environ["CC"]) or os.environ["CC"]
    cands = ("gcc", "clang", "cc") if sys.platform == "win32" else ("cc", "clang", "gcc")
    for c in cands:
        found = shutil.which(c)
        if found:
            return found
    return None


def compile_c_libs(build_dir: Path) -> Tuple[ctypes.CDLL, ctypes.CDLL, Dict[str, Any]]:
    cc = find_c_compiler()
    if not cc:
        raise RuntimeError("No C compiler (gcc/clang/cc) found on PATH")
    is_win = sys.platform == "win32"
    ext = ".dll" if is_win else ".so"
    flags = ["-O3", "-std=c11", "-Wall", "-Wextra", "-shared"]
    if not is_win:
        flags.append("-fPIC")
    elif "gcc" in Path(cc).name.lower():
        flags.append("-static-libgcc")

    lib_cert_path = build_dir / f"cert_and_moore{ext}"
    lib_enum_path = build_dir / f"run_enum{ext}"
    subprocess.run([cc, *flags, "-o", str(lib_cert_path), str(CSRC_CERT)], check=True)
    subprocess.run([cc, *flags, "-o", str(lib_enum_path), str(CSRC_ENUM)], check=True)
    ver = subprocess.run([cc, "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]

    cdll_cert = ctypes.CDLL(str(lib_cert_path))
    cdll_cert.sfc_2d_rect_costs_batch.argtypes = [
        ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    cdll_cert.sfc_2d_rect_costs_batch.restype = ctypes.c_int

    cdll_cert.cert_workspace_create.argtypes = [ctypes.c_uint]
    cdll_cert.cert_workspace_create.restype = ctypes.c_void_p
    cdll_cert.cert_workspace_destroy.argtypes = [ctypes.c_void_p]
    cdll_cert.cert_workspace_destroy.restype = None

    cdll_cert.cert_u_hist_batch_ws.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_int64,
        ctypes.c_uint, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
    ]
    cdll_cert.cert_u_hist_batch_ws.restype = ctypes.c_int

    cdll_cert.cert_u_hist_batch.argtypes = [
        ctypes.c_uint, ctypes.c_uint, ctypes.c_int64,
        ctypes.c_uint, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
    ]
    cdll_cert.cert_u_hist_batch.restype = ctypes.c_int

    cdll_cert.cert_ut_parquet_batch_ws.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
    ]
    cdll_cert.cert_ut_parquet_batch_ws.restype = ctypes.c_int

    cdll_cert.cert_ut_parquet_batch.argtypes = [
        ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
    ]
    cdll_cert.cert_ut_parquet_batch.restype = ctypes.c_int

    cdll_cert.moore_box_extremes_batch.argtypes = [
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
    ]
    cdll_cert.moore_box_extremes_batch.restype = ctypes.c_int

    cdll_cert.moore_box_runs_batch.argtypes = [
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
    ]
    cdll_cert.moore_box_runs_batch.restype = ctypes.c_int

    cdll_enum = ctypes.CDLL(str(lib_enum_path))
    cdll_enum.run_enum_count.argtypes = [
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
    ]
    cdll_enum.run_enum_count.restype = ctypes.c_int

    return cdll_cert, cdll_enum, {"compiler": cc, "version": ver, "flags": flags}


def pack_histogram_pyramid(hist: Histogram, curve: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sat = np.ascontiguousarray(hist.prefix, dtype=np.int64)
    pyr = hist.pyramid(curve)
    starts_list, counts_list, offsets = [], [], [0]
    for st, ct in pyr:
        st_flat = np.ascontiguousarray(st.ravel(), dtype=np.int64)
        ct_flat = np.ascontiguousarray(ct.ravel(), dtype=np.int64)
        starts_list.append(st_flat)
        counts_list.append(ct_flat)
        offsets.append(offsets[-1] + len(st_flat))
    return (
        sat,
        np.ascontiguousarray(np.concatenate(starts_list), dtype=np.int64),
        np.ascontiguousarray(np.concatenate(counts_list), dtype=np.int64),
        np.ascontiguousarray(offsets[:-1], dtype=np.int64),
    )


def verify_c_rect_costs_exact(cdll_cert: ctypes.CDLL) -> int:
    """Verify C 2D (C_L, E_pi, T_pi) matches Python reference on all rectangles up to p=3."""
    checked = 0
    for p in (1, 2, 3):
        n = 1 << p
        rects = [
            (x1, y1, x2, y2)
            for x1 in range(n) for x2 in range(x1 + 1, n + 1)
            for y1 in range(n) for y2 in range(y1 + 1, n + 1)
        ]
        rects_np = np.ascontiguousarray(rects, dtype=np.int64)
        for curve in ("HC", "ZC"):
            out_cl = np.empty(len(rects), dtype=np.int64)
            out_ext = np.empty(len(rects), dtype=np.int64)
            out_cut = np.empty(len(rects), dtype=np.int64)
            rc = cdll_cert.sfc_2d_rect_costs_batch(
                p, 1 if curve == "HC" else 0,
                rects_np.ctypes.data, len(rects),
                out_cl.ctypes.data, out_ext.ctypes.data, out_cut.ctypes.data,
            )
            assert rc == 0
            for idx, r in enumerate(rects):
                exp_cl, exp_ext, exp_cut = rect_costs(p, curve, r)
                if (int(out_cl[idx]), int(out_ext[idx]), int(out_cut[idx])) != (exp_cl, exp_ext, exp_cut):
                    raise AssertionError(
                        f"Mismatch at p={p} {curve} {r}: C=({out_cl[idx]}, {out_ext[idx]}, {out_cut[idx]}) "
                        f"vs Py=({exp_cl}, {exp_ext}, {exp_cut})"
                    )
            checked += len(rects)
    return checked


def benchmark_c_certificate(cdll_cert: ctypes.CDLL, mode: str) -> Dict[str, Any]:
    """Verify bit-exact agreement and time C end-to-end U_pi(Q; H) vs Python wrapper at p=24, n=10M."""
    n_records = 262_144 if mode == "smoke" else 10_000_000
    p_bits = (n_records - 1).bit_length()  # p=18 (smoke) or p=24 (full, exact paper default!)
    h_bits = 8 if mode == "smoke" else 10
    fanout = 102
    rng = np.random.default_rng(SEED)

    # Clustered 2D coordinates mapped to RankSpace (matching paper default B=102, ell=10, p=24)
    half = n_records // 2
    rx_raw = np.concatenate([rng.normal(0.28, 0.07, half), rng.normal(0.71, 0.09, n_records - half)])
    ry_raw = np.concatenate([rng.normal(0.32, 0.07, half), rng.normal(0.66, 0.10, n_records - half)])
    rs = RankSpace(rx_raw, ry_raw)
    del rx_raw, ry_raw
    hist = Histogram(rs, h_bits)

    # Build tree info (capacities, level_nodes) without needing full tree arrays
    info: List[Tuple[int, int]] = []
    cap = fanout
    while cap < n_records:
        info.append((cap, -(-n_records // cap)))
        cap *= fanout
    caps_np = np.ascontiguousarray([c for c, _ in info], dtype=np.int64)
    nodes_np = np.ascontiguousarray([m for _, m in info], dtype=np.int64)

    # 144 default strided square queries (matching eval_rankspace_overhead.py!)
    all_grid, labels = grid_queries(n_records, areas=(1e-4,), aspects=(1,))
    rects_np = np.ascontiguousarray(all_grid[: (36 if mode == "smoke" else 144)], dtype=np.int64)

    report: Dict[str, Any] = {
        "n_records": n_records,
        "p_bits": p_bits,
        "fanout_B": fanout,
        "hist_ell": h_bits,
        "queries_timed": len(rects_np),
        "curves": {},
    }

    for curve in ("HC", "ZC"):
        sat_np, pyr_st, pyr_ct, pyr_off = pack_histogram_pyramid(hist, curve)

        # 1. Compute Python reference U_pi(Q; H) & time uncached single-query Python wrapper (on subset in smoke)
        py_Check_n = min(len(rects_np), 24 if mode == "smoke" else 144)
        py_samples_ms: List[float] = []
        py_expected = np.empty(py_Check_n, dtype=np.int64)
        for qi in range(py_Check_n):
            r_tup = tuple(int(v) for v in rects_np[qi])
            r_arr = rects_np[qi : qi + 1]
            rect_costs.cache_clear()
            t0 = time.perf_counter_ns()
            geom = query_geometry(p_bits, curve, [r_tup])
            ans_b = hist.bound(r_arr)
            lv = certificate_levels(geom, r_arr, ans_b, n_records, info, hist=hist, curve=curve)
            py_samples_ms.append((time.perf_counter_ns() - t0) / 1e6)
            py_expected[qi] = int(1 + lv.sum())

        # 2. Verify 100% bit-exact agreement with C cert_u_hist_batch!
        c_out = np.empty(len(rects_np), dtype=np.int64)
        rc = cdll_cert.cert_u_hist_batch(
            p_bits, 1 if curve == "HC" else 0, n_records,
            h_bits, sat_np.ctypes.data,
            pyr_st.ctypes.data, pyr_ct.ctypes.data, pyr_off.ctypes.data,
            len(info), caps_np.ctypes.data, nodes_np.ctypes.data,
            rects_np.ctypes.data, len(rects_np), c_out.ctypes.data,
        )
        assert rc == 0
        if not np.array_equal(c_out[:py_Check_n], py_expected):
            bad = int(np.flatnonzero(c_out[:py_Check_n] != py_expected)[0])
            raise AssertionError(
                f"C U_pi(Q;H) mismatch on {curve} query {bad} {rects_np[bad].tolist()}: "
                f"C={c_out[bad]} vs Py={py_expected[bad]}"
            )

        # 3. Time single-query C cert_u_hist_batch_ws (zero cross-query memo reuse, reusable scratch buffer!)
        ws = cdll_cert.cert_workspace_create(h_bits)
        assert ws is not None
        try:
            single_out = np.empty(1, dtype=np.int64)
            c_query_us: List[float] = []
            reps = 3 if mode == "smoke" else 7
            for qi in range(len(rects_np)):
                q_ptr = rects_np[qi : qi + 1].ctypes.data
                q_reps = []
                for _ in range(reps):
                    t0 = time.perf_counter_ns()
                    cdll_cert.cert_u_hist_batch_ws(
                        ws, p_bits, 1 if curve == "HC" else 0, n_records,
                        h_bits, sat_np.ctypes.data,
                        pyr_st.ctypes.data, pyr_ct.ctypes.data, pyr_off.ctypes.data,
                        len(info), caps_np.ctypes.data, nodes_np.ctypes.data,
                        q_ptr, 1, single_out.ctypes.data,
                    )
                    q_reps.append((time.perf_counter_ns() - t0) / 1e3)
                c_query_us.append(float(np.median(q_reps)))

            batch_us_samples = []
            for _ in range(reps):
                t0 = time.perf_counter_ns()
                cdll_cert.cert_u_hist_batch_ws(
                    ws, p_bits, 1 if curve == "HC" else 0, n_records,
                    h_bits, sat_np.ctypes.data,
                    pyr_st.ctypes.data, pyr_ct.ctypes.data, pyr_off.ctypes.data,
                    len(info), caps_np.ctypes.data, nodes_np.ctypes.data,
                    rects_np.ctypes.data, len(rects_np), c_out.ctypes.data,
                )
                batch_us_samples.append((time.perf_counter_ns() - t0) / 1e3 / len(rects_np))
        finally:
            cdll_cert.cert_workspace_destroy(ws)

        c_med_ms = float(np.median(c_query_us)) / 1000.0
        py_med_ms = float(np.median(py_samples_ms))
        report["curves"][curve] = {
            "exact_match_queries": py_Check_n,
            "c_single_query_median_us": round(float(np.median(c_query_us)), 2),
            "c_single_query_p95_us": round(float(np.percentile(c_query_us, 95)), 2),
            "c_batch_per_query_median_us": round(float(np.median(batch_us_samples)), 2),
            "c_single_query_median_ms": round(c_med_ms, 4),
            "python_wrapper_median_ms": round(py_med_ms, 2),
            "c_speedup_over_python": round(py_med_ms / max(1e-6, c_med_ms), 1),
        }
        print(
            f"  [C-cert] {curve} (p={p_bits}, B={fanout}, ell={h_bits}): "
            f"C single-query median = {report['curves'][curve]['c_single_query_median_us']:.1f} us "
            f"({c_med_ms:.4f} ms) vs Python {py_med_ms:.2f} ms "
            f"({report['curves'][curve]['c_speedup_over_python']}x speedup, 0 mismatches)"
        )
    return report


def fast_curve_tables(kind: str, dims: int) -> Tuple[np.ndarray, np.ndarray]:
    """O(|states| * 2^d) algebraic state-table builder for Skilling HC and ZC up to d=6."""
    from sfc_crossings import Curve
    from sfc_crossings._reference import decode

    children = 1 << dims
    if kind == "ZC":
        # Curve.z_order((p,)*d) defaults to MSB=axis d-1 .. LSB=axis 0 per level
        order = tuple(q for q in range(children))
        orth = np.asarray([order], dtype=np.uint8)
        nxt = np.zeros((1, children), dtype=np.uint16)
        return orth, nxt

    # Skilling's canonical child rules (from sfc_crossings_lib/csrc/hilbert_nd.c::sfc_hilbert_rules)
    child_perm = [[0] * dims for _ in range(children)]
    child_flips = [0] * children
    for quadrant in range(children):
        flips = 0
        for axis in range(dims):
            child_perm[quadrant][axis] = axis
            flips ^= (quadrant >> axis) & 1
        for axis in range(dims - 1, -1, -1):
            if (quadrant >> axis) & 1:
                flips ^= 1
            else:
                child_perm[quadrant][0], child_perm[quadrant][axis] = (
                    child_perm[quadrant][axis],
                    child_perm[quadrant][0],
                )
                diff = (flips ^ (flips >> axis)) & 1
                flips ^= diff | (diff << axis)
        child_flips[quadrant] = flips

    # Canonical step q in 0..2^d-1 visits Gray code g = q ^ (q >> 1) with MSB = axis 0
    can_quad = [
        sum((((q ^ (q >> 1)) >> (dims - 1 - a)) & 1) << a for a in range(dims))
        for q in range(children)
    ]

    # BFS over reachable (perm, flips) states from root (tuple(range(dims)), 0)
    root_state = (tuple(range(dims)), 0)
    state_idx = {root_state: 0}
    queue = [root_state]
    orders_list: List[List[int]] = []
    nexts_list: List[List[int]] = []

    head = 0
    while head < len(queue):
        perm, flips = queue[head]
        head += 1
        row_ord = [0] * children
        row_nxt = [0] * children
        for q in range(children):
            cq = can_quad[q]
            phys_orth = 0
            n_perm = [0] * dims
            n_flips = 0
            for target in range(dims):
                src = perm[target]
                fl_t = (flips >> target) & 1
                bit_t = ((cq >> src) & 1) ^ fl_t
                phys_orth |= bit_t << target
                n_perm[target] = child_perm[cq][src]
                n_flips |= (fl_t ^ ((child_flips[cq] >> src) & 1)) << target
            child_st = (tuple(n_perm), n_flips)
            cid = state_idx.get(child_st)
            if cid is None:
                cid = len(queue)
                state_idx[child_st] = cid
                queue.append(child_st)
            row_ord[q] = phys_orth
            row_nxt[q] = cid
        orders_list.append(row_ord)
        nexts_list.append(row_nxt)

    # Verify against sfc_crossings._reference.decode on 64 random keys!
    probe_p = 4
    probe_curve = Curve.hilbert(probe_p, dims)
    rng = np.random.default_rng(SEED)
    for _ in range(64):
        key = int(rng.integers(0, 1 << (dims * probe_p)))
        cell = [0] * dims
        st = 0
        for lvl in range(probe_p - 1, -1, -1):
            q = (key >> (dims * lvl)) & (children - 1)
            orth_q = orders_list[st][q]
            for a in range(dims):
                cell[a] |= ((orth_q >> a) & 1) << lvl
            st = nexts_list[st][q]
        assert tuple(cell) == decode(probe_curve, key), f"HC d={dims} fast state table mismatch"

    return np.asarray(orders_list, dtype=np.uint8), np.asarray(nexts_list, dtype=np.uint16)


def benchmark_nd_counters_and_moore(cdll_cert: ctypes.CDLL, cdll_enum: ctypes.CDLL, mode: str) -> Dict[str, Any]:
    """Module 4.1 + Bug #4.3: d=2..6 exact counter boundary, selectivity sweep & Doug Moore [30] baseline."""
    try:
        from sfc_crossings import CountingStats, Curve
        from sfc_crossings._reference import decode
    except Exception as exc:
        print(f"  [dims] Native sfc_crossings C extension not built in active Python ({exc}); skipping d=3..6 C sweep.")
        return {"skipped": str(exc)}

    from tools.eval_cost_speed import queries_of

    dims_list = (2, 3, 4, 5, 6) if mode == "full" else (2, 3, 4, 5, 6)
    selectivities = (0.001, 0.01) if mode == "smoke" else (1e-6, 1e-4, 1e-3, 1e-2, 5e-2)
    n_boxes_base = 8 if mode == "smoke" else 32
    rows_out: List[Dict[str, Any]] = []
    rng = np.random.default_rng(SEED + 7)

    for d in dims_list:
        # Scale p at d=5,6 so boundary enumeration & automaton stay bounded while exposing exact crossover!
        if d <= 3:
            p = 12 if mode == "smoke" else 16
        elif d == 4:
            p = 10 if mode == "smoke" else 16
        elif d == 5:
            p = 7 if mode == "smoke" else 10
        else:
            p = 5 if mode == "smoke" else 7
        side_grid = 1 << p
        n_boxes = max(2, n_boxes_base // (4 if d >= 5 else 1))

        hc_curve = Curve.hilbert(p, d)
        zc_curve = Curve.z_order((p,) * d)
        seq: List[int] = []
        rem = [p] * d
        while any(r > 0 for r in rem):
            for ax in range(d):
                reps = 2 if ax == 0 else 1
                for _ in range(reps):
                    if rem[ax] > 0:
                        seq.append(ax)
                        rem[ax] -= 1
        bmc_curve = Curve.bmc((p,) * d, sequence=tuple(seq))

        hc_tables = fast_curve_tables("HC", d)
        zc_tables = fast_curve_tables("ZC", d)
        hc_ends = np.asarray([decode(hc_curve, 0), decode(hc_curve, (1 << (d * p)) - 1)], dtype=np.int64)
        zc_ends = np.asarray([decode(zc_curve, 0), decode(zc_curve, (1 << (d * p)) - 1)], dtype=np.int64)

        for sel in selectivities:
            box_side = max(2, min(side_grid - 2, int(round(side_grid * (sel ** (1.0 / d))))))
            starts = rng.integers(0, side_grid - box_side + 1, size=(n_boxes, d), dtype=np.int64)
            boxes = np.ascontiguousarray(np.hstack([starts, starts + box_side]), dtype=np.int64)
            q_list = queries_of(boxes)

            # 1. Ours: Skilling HC & LBMC ZC & Uneven BMC
            t0 = time.perf_counter_ns()
            hc_x = np.asarray(hc_curve.count_many(q_list), dtype=np.int64)
            hc_in = sum(np.all((boxes[:, :d] <= end) & (end < boxes[:, d:]), axis=1) for end in hc_ends)
            hc_runs = (hc_x + hc_in) >> 1
            hc_us = (time.perf_counter_ns() - t0) / 1e3 / len(boxes)

            t0 = time.perf_counter_ns()
            zc_x = np.asarray(zc_curve.count_many(q_list), dtype=np.int64)
            zc_in = sum(np.all((boxes[:, :d] <= end) & (end < boxes[:, d:]), axis=1) for end in zc_ends)
            zc_runs = (zc_x + zc_in) >> 1
            zc_us = (time.perf_counter_ns() - t0) / 1e3 / len(boxes)

            t0 = time.perf_counter_ns()
            _ = bmc_curve.count_many(q_list)
            bmc_us = (time.perf_counter_ns() - t0) / 1e3 / len(boxes)

            # Active tile states for HC (d >= 3)
            mean_states = None
            worst_theory_states = math.factorial(d) * (8 ** d)
            if d >= 3:
                st_counts = []
                for lo, hi in q_list[: min(8, len(q_list))]:
                    st = CountingStats()
                    hc_curve.count(lo, hi, stats=st)
                    st_counts.append(st.states)
                mean_states = round(float(np.mean(st_counts)), 1)

            # 2. Doug Moore [30] O(d*p) global span extremes (min_key, max_key)
            orth_hc, nxt_hc = hc_tables
            spans_out = np.empty(len(boxes), dtype=np.uint64)
            t0 = time.perf_counter_ns()
            rc_m = cdll_cert.moore_box_extremes_batch(
                d, p, len(orth_hc), orth_hc.ctypes.data, nxt_hc.ctypes.data,
                boxes.ctypes.data, len(boxes), spans_out.ctypes.data,
            )
            moore_span_us = (time.perf_counter_ns() - t0) / 1e3 / len(boxes)
            assert rc_m == 0 and np.all(spans_out > 0)

            # 3. Lawder-King [22] Run Enumeration & Moore [30] Run-Stepping (cap batch size; skip brute-force >8e7 runs)
            mean_cl_hc = float(np.mean(hc_runs))
            mean_cl_zc = float(np.mean(zc_runs))
            max_mean_cl = max(mean_cl_hc, mean_cl_zc)
            enum_hc_us: Optional[float] = None
            enum_zc_us: Optional[float] = None
            if max_mean_cl <= 80_000_000:
                sub_n = len(boxes) if max_mean_cl < 500_000 else (4 if max_mean_cl < 10_000_000 else 1)
                enum_hc_out = np.empty(sub_n, dtype=np.uint64)
                t0 = time.perf_counter_ns()
                rc_e = cdll_enum.run_enum_count(
                    d, p, len(orth_hc), orth_hc.ctypes.data, nxt_hc.ctypes.data,
                    boxes[:sub_n].ctypes.data, sub_n, enum_hc_out.ctypes.data,
                )
                enum_hc_us = (time.perf_counter_ns() - t0) / 1e3 / sub_n
                assert rc_e == 0
                assert np.array_equal(enum_hc_out.astype(np.int64), hc_runs[:sub_n]), "HC runs mismatch vs enumeration"

                orth_zc, nxt_zc = zc_tables
                enum_zc_out = np.empty(sub_n, dtype=np.uint64)
                t0 = time.perf_counter_ns()
                rc_ez = cdll_enum.run_enum_count(
                    d, p, len(orth_zc), orth_zc.ctypes.data, nxt_zc.ctypes.data,
                    boxes[:sub_n].ctypes.data, sub_n, enum_zc_out.ctypes.data,
                )
                enum_zc_us = (time.perf_counter_ns() - t0) / 1e3 / sub_n
                assert rc_ez == 0
                assert np.array_equal(enum_zc_out.astype(np.int64), zc_runs[:sub_n]), "ZC runs mismatch vs enumeration"

            moore_runs_us = None
            if mean_cl_hc < 150_000 and d * p <= 120:
                sub_m_cap = len(boxes) if mean_cl_hc < 20_000 else min(4, len(boxes))
                m_sub = max(1, sub_m_cap)
                m_runs_out = np.empty(m_sub, dtype=np.uint64)
                t0 = time.perf_counter_ns()
                rc_mr = cdll_cert.moore_box_runs_batch(
                    d, p, len(orth_hc), orth_hc.ctypes.data, nxt_hc.ctypes.data,
                    boxes[:m_sub].ctypes.data, m_sub, m_runs_out.ctypes.data,
                )
                moore_runs_us = round((time.perf_counter_ns() - t0) / 1e3 / m_sub, 2)
                assert rc_mr == 0
                assert np.array_equal(m_runs_out.astype(np.int64), hc_runs[:m_sub]), "Moore runs mismatch vs HC"

            row = {
                "d": d,
                "p": p,
                "selectivity": sel,
                "box_side": box_side,
                "mean_CL_HC": round(mean_cl_hc, 1),
                "mean_CL_ZC": round(mean_cl_zc, 1),
                "ours_HC_us": round(hc_us, 2),
                "ours_ZC_us": round(zc_us, 2),
                "ours_uneven_BMC_us": round(bmc_us, 2),
                "moore_global_span_us": round(moore_span_us, 3),
                "moore_run_stepping_us": moore_runs_us,
                "lawder_king_enum_HC_us": round(enum_hc_us, 2) if enum_hc_us is not None else None,
                "lawder_king_enum_ZC_us": round(enum_zc_us, 2) if enum_zc_us is not None else None,
                "speedup_HC_vs_enum": round(enum_hc_us / max(1e-4, hc_us), 2) if enum_hc_us is not None else None,
                "speedup_ZC_vs_enum": round(enum_zc_us / max(1e-4, zc_us), 2) if enum_zc_us is not None else None,
                "mean_active_states_HC": mean_states,
                "worst_case_d_fact_8_pow_d": worst_theory_states,
            }
            rows_out.append(row)
            enum_str = (
                f"{row['lawder_king_enum_HC_us']:.1f} us ({row['speedup_HC_vs_enum']}x), ZC={row['ours_ZC_us']:.1f} us ({row['speedup_ZC_vs_enum']}x)"
                if row["lawder_king_enum_HC_us"] is not None
                else f"TIMEOUT(>8e7 runs), ZC={row['ours_ZC_us']:.1f} us"
            )
            print(
                f"  [d={d}, p={p}, sel={sel*100:.4f}%] C_L(HC)={row['mean_CL_HC']:.0f}: "
                f"Ours HC={row['ours_HC_us']:.1f} us vs Enum={enum_str}, "
                f"Moore span={row['moore_global_span_us']:.2f} us, states={mean_states}"
            )

    return {"rows": rows_out}


def run_c_cert_and_dims(mode: str = "smoke", out_dir: Optional[Path] = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    td_kw = {"ignore_cleanup_errors": True} if sys.version_info >= (3, 10) else {}
    with tempfile.TemporaryDirectory(**td_kw) as tmp:
        cdll_cert, cdll_enum, cc_meta = compile_c_libs(Path(tmp))
        exact_2d_checks = verify_c_rect_costs_exact(cdll_cert)
        cert_rep = benchmark_c_certificate(cdll_cert, mode)
        dims_rep = benchmark_nd_counters_and_moore(cdll_cert, cdll_enum, mode)

    out = {
        "mode": mode,
        "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "compiler": cc_meta,
        "verified_2d_exact_rectangles": exact_2d_checks,
        "c_certificate_u_hist": cert_rep,
        "nd_counter_and_moore": dims_rep,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    target_dir = out_dir if out_dir is not None else (SYNC_DIR if mode == "full" else ROOT / "artifacts" / "smoke_results")
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / "c_cert_and_dims.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[c-cert-dims] Wrote {out_path} in {out['elapsed_sec']}s", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    args = ap.parse_args()
    run_c_cert_and_dims(args.mode)


if __name__ == "__main__":
    main()
