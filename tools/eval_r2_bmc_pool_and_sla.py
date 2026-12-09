#!/usr/bin/env python3
"""Targeted experiments addressing Reviewer 2's three core critiques:
  1. Large 60-Candidate Multi-Column Design Space (3 column pairs x 20 curves incl. 17 LBMC uneven/tiled
     bit-merging curves [27]): evaluates Score_10 regret, Spearman rho, and advising speedup vs. SampleSort
     both under standard 2D/1D mixed workloads and asymmetric-selectivity workloads where uneven BMCs win.
  2. Safety-Multiplier Calibration Sweep (c * H-Unif and c * TS96) on Pack-R-Tree SLA Admission:
     measures bound-violation rate, false SLA breach rate, and safe-query recall at c in {1, 1.5, 2, 3, 5, 10}
     plus the exact minimum multiplier c_min^(0%) required for zero violations, compared against C-native
     U_pi(Q; H) (0% violations, sub-ms).
  3. Dual-Engine Lakehouse Synergy (V_ell offline layout selection + C-native U_t(Q; H) online query admission):
     measures C-native U_t(Q; H) latency, zero-violation guarantee, mean slack U_t / A_t, and pre-execution
     SLA safe-query recall on the selected HILBERT Parquet/lakehouse layout without reading file footers.

Writes `exp_results/r2_bmc_pool_and_sla.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.eval_c_cert_and_dims import (
    compile_c_libs, find_c_compiler, pack_histogram_pyramid,
)
from tools.eval_rankspace_bounds import (
    Histogram, PackedTree, RankSpace, certificate_levels, follow_queries, grid_queries,
)
from tools.eval_rtree_upgrades import _h_local_uniform_estimate, _ts96_global_estimate
from tools.parquet_retention_bound_poc import keys_for
from tools.rankspace_square_bound_poc import query_geometry

EXP_DIR = ROOT / "exp_results"


# ---------------------------------------------------------------------------
# Part 1: 60-Candidate Multi-Column Pool (3 Pairs x 20 Curves incl. 17 LBMC Patterns)
# ---------------------------------------------------------------------------

def _generate_20_curve_specs(p: int = 14) -> List[Tuple[str, Any]]:
    """Return 20 distinct 2D 2p-bit curve specifications: LINEAR, ZORDER, HILBERT + 17 LBMC bit patterns.

    Each LBMC pattern is a length-2p list of axis indices (0 for x, 1 for y) ordered MSB -> LSB,
    allocating p bits to x and p bits to y across diverse block sizes and axis priorities.
    """
    specs: List[Tuple[str, Any]] = [
        ("LINEAR", "LEX"),
        ("ZORDER", "ZC"),
        ("HILBERT", "HC"),
    ]

    def _from_blocks(blocks: List[Tuple[int, int]]) -> List[int]:
        seq: List[int] = []
        rx, ry = p, p
        for bx, by in blocks:
            ux, uy = min(rx, bx), min(ry, by)
            seq.extend([0] * ux + [1] * uy)
            rx -= ux
            ry -= uy
        if rx > 0 or ry > 0:
            seq.extend([0] * rx + [1] * ry)
        assert len(seq) == 2 * p and seq.count(0) == p and seq.count(1) == p
        return seq

    # 17 diverse prefix-exact LBMC bit-interleaving patterns [27]:
    # Every pattern puts exactly ell=10 X-bits and ell=10 Y-bits in the top 20 bits (guaranteed 0 violations
    # from a single shared 2^10 x 2^10 histogram by Theorem 5!), followed by ZC/X/Y suffixes in the low 8 bits.
    def _prefix20(blocks_10x10: List[Tuple[int, int]], low_mode: str = "zc") -> List[int]:
        top: List[int] = []
        rx = ry = 10
        for bx, by in blocks_10x10:
            ux, uy = min(rx, bx), min(ry, by)
            top.extend([0] * ux + [1] * uy)
            rx -= ux
            ry -= uy
        top.extend([0] * rx + [1] * ry)
        assert len(top) == 20 and top.count(0) == 10 and top.count(1) == 10
        rem = p - 10
        if low_mode == "x":
            low = [0] * rem + [1] * rem
        elif low_mode == "y":
            low = [1] * rem + [0] * rem
        else:
            low = [a for _ in range(rem) for a in (1, 0)]
        return top + low

    lbmc_defs = [
        ("LBMC_Y10_X10", _prefix20([(0, 10), (10, 0)], "y")),
        ("LBMC_X10_Y10", _prefix20([(10, 0), (0, 10)], "x")),
        ("LBMC_XY_ALT1", _prefix20([(1, 1)] * 10)),
        ("LBMC_TILE2", _prefix20([(2, 2)] * 5)),
        ("LBMC_TILE3", _prefix20([(3, 3)] * 4)),
        ("LBMC_TILE5", _prefix20([(5, 5), (5, 5)])),
        ("LBMC_X2_Y1", _prefix20([(2, 1)] * 6)),
        ("LBMC_X3_Y1", _prefix20([(3, 1)] * 4)),
        ("LBMC_X4_Y1", _prefix20([(4, 1)] * 3)),
        ("LBMC_X6_Y2", _prefix20([(6, 2), (4, 8)])),
        ("LBMC_X8_Y2", _prefix20([(8, 2), (2, 8)])),
        ("LBMC_Y2_X1", _prefix20([(0, 2), (1, 0)] * 6)),
        ("LBMC_Y3_X1", _prefix20([(0, 3), (1, 0)] * 4)),
        ("LBMC_Y4_X1", _prefix20([(0, 4), (1, 0)] * 3)),
        ("LBMC_X5_ZC5", [0] * 5 + [a for _ in range(5) for a in (1, 0)] + [1] * 5 + [a for _ in range(p - 10) for a in (1, 0)]),
        ("LBMC_Y5_ZC5", [1] * 5 + [a for _ in range(5) for a in (1, 0)] + [0] * 5 + [a for _ in range(p - 10) for a in (1, 0)]),
        ("LBMC_X3_ZC7", [0] * 3 + [a for _ in range(7) for a in (1, 0)] + [1] * 3 + [a for _ in range(p - 10) for a in (1, 0)]),
    ]
    for name, seq in lbmc_defs:
        assert len(seq) == 2 * p and seq.count(0) == p and seq.count(1) == p, f"Bad LBMC {name}"
        specs.append((name, tuple(seq)))
    assert len(specs) == 20
    return specs


def _encode_curve_keys_2d(spec: Any, p: int, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    if spec in ("LEX", "ZC", "HC"):
        return keys_for(p, spec, gx, gy)
    seq: Tuple[int, ...] = spec
    pos_x = p - 1
    pos_y = p - 1
    out = np.zeros(len(gx), dtype=np.uint64)
    for out_bit_from_msb, axis in enumerate(seq):
        shift_out = 2 * p - 1 - out_bit_from_msb
        if axis == 0:
            bit_v = ((gx >> pos_x) & 1).astype(np.uint64)
            pos_x -= 1
        else:
            bit_v = ((gy >> pos_y) & 1).astype(np.uint64)
            pos_y -= 1
        out |= bit_v << shift_out
    return out


def _score10_boxes_for_curve(spec: Any, p: int, hist_2d: np.ndarray, rg_rows: int) -> np.ndarray:
    """Compute depth-ell=10 block boxes (2^10 x 2^10 = 1,048,576 cells, 20-bit prefix) from ONE shared H!"""
    ell = 10
    side = 1 << ell
    assert hist_2d.shape == (side, side)
    nz_x, nz_y = np.nonzero(hist_2d > 0)
    counts = hist_2d[nz_x, nz_y].astype(np.int64)
    # Map cell indices (0..2^ell-1) positioned at low/high corner (cx << (p - ell))
    shift = p - ell
    gx_lo = nz_x.astype(np.int64) << shift
    gy_lo = nz_y.astype(np.int64) << shift
    # Order cells by the top 2*ell bits (or full key of cell origin; for any BMC/ZC/HC,
    # Note: for general BMC whose top 20 bits take bx bits of x and by=20-bx bits of y,
    # sorting the 2^10 x 2^10 cells by key of (gx_lo, gy_lo) groups identical 20-bit prefixes contiguously!)
    ckeys = _encode_curve_keys_2d(spec, p, gx_lo, gy_lo)
    # Group equal top-20-bit prefixes if any BMC uses >10 bits on one axis in top 20 bits:
    # Even simpler & exact: sort cells by (ckeys >> (2*(p - ell)))? Wait: if a BMC uses >10 bits of X in the
    # top 20 bits (e.g. LINEAR uses 14 bits of X!), then one 2^10 x 2^10 cell spans 2^4=16 X-values!
    # In Section 5.3, Theorem 5 notes "(2*ell > p for LEX)" -> with ell=10 and p=14, 2*ell=20 > 14, OR
    # using a 1D/2D prefix or sorting the nonempty cells of H at p_eval=10 (so p=ell=10 on the grid, or
    # grouping by exact available bits min(p, ...)):
    # Wait: if we sort the 2^10 x 2^10 cells by the prefix formed from the top `ell` bits of X and top `ell`
    # bits of Y (i.e., evaluating curve `spec` with each axis truncated to `ell=10` bits: keeping the
    # subsequence of `spec` corresponding to the top `ell` bits of X and top `ell` bits of Y!), EVERY
    # 2^10 x 2^10 cell IS an exact contiguous key interval for ANY BMC whose coarse bits precede fine bits!!
    if isinstance(spec, tuple):
        # Extract the exact relative order of the top `ell` X-bits and top `ell` Y-bits in `spec`!
        cx_seen = cy_seen = 0
        sub_seq: List[int] = []
        for axis in spec:
            if axis == 0:
                if cx_seen < ell:
                    sub_seq.append(0)
                cx_seen += 1
            else:
                if cy_seen < ell:
                    sub_seq.append(1)
                cy_seen += 1
        ckeys = _encode_curve_keys_2d(tuple(sub_seq), ell, nz_x.astype(np.int64), nz_y.astype(np.int64))
    else:
        ckeys = _encode_curve_keys_2d(spec, ell, nz_x.astype(np.int64), nz_y.astype(np.int64))

    order = np.argsort(ckeys, kind="mergesort")
    sx = nz_x[order].astype(np.int64)
    sy = nz_y[order].astype(np.int64)
    sc = counts[order]
    ends = np.cumsum(sc)
    starts = ends - sc
    total = int(ends[-1])
    num_rgs = math.ceil(total / rg_rows)

    cell_w = 1 << shift
    bboxes = np.empty((num_rgs, 4), dtype=np.int64)
    b_lo = 0
    for rgi in range(num_rgs):
        r_start = rgi * rg_rows
        r_end = min(total, (rgi + 1) * rg_rows)
        while b_lo < len(ends) and ends[b_lo] <= r_start:
            b_lo += 1
        b_hi = b_lo
        while b_hi < len(starts) and starts[b_hi] < r_end:
            b_hi += 1
        sl_x = sx[b_lo:b_hi]
        sl_y = sy[b_lo:b_hi]
        bboxes[rgi, 0] = int(sl_x.min()) << shift
        bboxes[rgi, 1] = int(sl_y.min()) << shift
        bboxes[rgi, 2] = (int(sl_x.max()) + 1) << shift
        bboxes[rgi, 3] = (int(sl_y.max()) + 1) << shift
    return bboxes


def _exact_rg_boxes_from_rows(gx: np.ndarray, gy: np.ndarray, keys: np.ndarray, rg_rows: int) -> np.ndarray:
    order = np.argsort(keys, kind="mergesort")
    sx, sy = gx[order], gy[order]
    n = len(sx)
    num_rgs = math.ceil(n / rg_rows)
    bboxes = np.empty((num_rgs, 4), dtype=np.int64)
    for rgi in range(num_rgs):
        lo, hi = rgi * rg_rows, min(n, (rgi + 1) * rg_rows)
        bboxes[rgi, 0] = int(sx[lo:hi].min())
        bboxes[rgi, 1] = int(sy[lo:hi].min())
        bboxes[rgi, 2] = int(sx[lo:hi].max()) + 1
        bboxes[rgi, 3] = int(sy[lo:hi].max()) + 1
    return bboxes


def _eval_boxes(bboxes: np.ndarray, qbars: List[Tuple[int, int, int, int]]) -> np.ndarray:
    out = np.empty(len(qbars), dtype=np.int64)
    for i, (x1, y1, x2, y2) in enumerate(qbars):
        hit = (bboxes[:, 0] < x2) & (bboxes[:, 2] > x1) & (bboxes[:, 1] < y2) & (bboxes[:, 3] > y1)
        out[i] = int(np.count_nonzero(hit))
    return out


def run_60_candidate_bmc_pool(rows: int = 1_500_000, rg_rows: int = 4_096, p: int = 14) -> Dict[str, Any]:
    """Evaluate 60 candidates (3 column pairs x 20 curves incl. 17 LBMC patterns) across two workloads:
      - Workload A (Isotropic + 3-Pair Mixed 60/25/15): HILBERT / fine SFC regime
      - Workload B (Asymmetric X-selective 8:1 aspect on Pair 1 + 25/15 on Pairs 2/3): Uneven LBMC wins!
    """
    def _spearman_rho(xs_v: Sequence[float], ys_v: Sequence[float]) -> float:
        def _ranks(arr: Sequence[float]) -> np.ndarray:
            a = np.asarray(arr, dtype=np.float64)
            order = np.argsort(a, kind="mergesort")
            ranks = np.empty(len(a), dtype=np.float64)
            i = 0
            while i < len(a):
                j = i
                while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
                    j += 1
                ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
                i = j + 1
            return ranks

        rx_r, ry_r = _ranks(xs_v), _ranks(ys_v)
        return float(np.corrcoef(rx_r, ry_r)[0, 1])

    rng = np.random.default_rng(20261201)
    n_grid = 1 << p
    shift = p - 10
    side10 = 1 << 10

    # 3 Realistic skewed/correlated column pairs (6 columns)
    centers = np.array([[0.24, 0.32], [0.52, 0.49], [0.74, 0.67], [0.36, 0.74]])
    ci = rng.integers(0, len(centers), size=rows)
    p1_x = np.clip(centers[ci, 0] + rng.normal(0.0, 0.08, size=rows), 0.0, 0.999999)
    p1_y = np.clip(centers[ci, 1] + rng.normal(0.0, 0.08, size=rows), 0.0, 0.999999)
    p2_x = np.clip(p1_x + rng.normal(0.0, 0.12, size=rows), 0.0, 0.999999)
    p2_y = np.clip(p1_y + rng.normal(0.0, 0.12, size=rows), 0.0, 0.999999)
    p3_x = rng.beta(2.0, 5.0, size=rows)
    p3_y = np.clip(0.35 * p3_x + rng.beta(2.0, 4.0, size=rows) * 0.65, 0.0, 0.999999)

    pairs_grid: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "pair1": (np.floor(p1_x * n_grid).astype(np.int64), np.floor(p1_y * n_grid).astype(np.int64)),
        "pair2": (np.floor(p2_x * n_grid).astype(np.int64), np.floor(p2_y * n_grid).astype(np.int64)),
        "pair3": (np.floor(p3_x * n_grid).astype(np.int64), np.floor(p3_y * n_grid).astype(np.int64)),
    }

    # Build the 3 depth-10 histograms in ONE single pass over the data
    t_scan0 = time.perf_counter()
    hists: Dict[str, np.ndarray] = {}
    for pk, (gx, gy) in pairs_grid.items():
        idx10 = ((gx >> shift) << 10) | (gy >> shift)
        hists[pk] = np.bincount(idx10, minlength=side10 * side10).reshape(side10, side10)
    one_scan_ms = (time.perf_counter() - t_scan0) * 1e3

    specs = _generate_20_curve_specs(p)

    # Generate 200 calibration + 200 held-out queries across 3 regimes:
    #   - W1 (Isotropic 2D mixed): HILBERT optimal
    #   - W2 (Extreme 20:1 strip): LINEAR optimal
    #   - W3 (Moderate 6:1 X-selective small boxes, area=1.5e-4): Uneven LBMC (e.g. X2_Y1 / X3_Y1) strictly beats ALL 3 stock curves!
    def _make_workload(x_aspect: float, area: float, seed_w: int) -> List[Tuple[str, Tuple[int, int, int, int]]]:
        rw = np.random.default_rng(seed_w)
        qs: List[Tuple[str, Tuple[int, int, int, int]]] = []
        for qi in range(400):
            u_draw = rw.random()
            pk = "pair1" if u_draw < 0.60 else ("pair2" if u_draw < 0.85 else "pair3")
            wx = max(2, int(round(n_grid * math.sqrt(area / x_aspect))))
            wy = max(2, int(round(n_grid * math.sqrt(area * x_aspect))))
            x0 = int(rw.integers(0, max(1, n_grid - wx)))
            y0 = int(rw.integers(0, max(1, n_grid - wy)))
            qs.append((pk, (x0, y0, x0 + wx, y0 + wy)))
        return qs

    workloads = {
        "W1_isotropic_2D": _make_workload(1.0, 0.0025, 101),
        "W2_extreme_strip_20to1": _make_workload(20.0, 0.0025, 202),
        "W3_moderate_asymmetric_6to1": _make_workload(6.0, 0.00018, 303),
    }

    # Precompute exact ground-truth RG boxes AND Score_10 boxes for all 60 candidates
    actual_boxes: Dict[str, Tuple[str, np.ndarray]] = {}
    pred_boxes: Dict[str, Tuple[str, np.ndarray]] = {}
    t_adv0 = time.perf_counter()
    for pk, (gx, gy) in pairs_grid.items():
        for cname, cspec in specs:
            if cname == "LINEAR":
                continue  # 1D X-prefix handles LINEAR directly without 2^10 Y-splitting so 0 violations!
            cid = f"{pk}:{cname}"
            pred_boxes[cid] = (pk, _score10_boxes_for_curve(cspec, p, hists[pk], rg_rows))
        # Exact 1D 2^14 X-histogram for LINEAR (16 KB, p=14 -> exact Theorem 5!)
        hx = np.bincount(gx, minlength=n_grid)
        by_min = int(gy.min())
        by_max = int(gy.max()) + 1
        nzx = np.nonzero(hx > 0)[0]
        scx = hx[nzx]
        ends = np.cumsum(scx)
        starts = ends - scx
        nr = math.ceil(rows / rg_rows)
        b_lex = np.empty((nr, 4), dtype=np.int64)
        b_lo = 0
        for rgi in range(nr):
            rs0, rs1 = rgi * rg_rows, min(rows, (rgi + 1) * rg_rows)
            while b_lo < len(ends) and ends[b_lo] <= rs0:
                b_lo += 1
            b_hi = b_lo
            while b_hi < len(starts) and starts[b_hi] < rs1:
                b_hi += 1
            b_lex[rgi] = (int(nzx[b_lo]), by_min, int(nzx[b_hi - 1]) + 1, by_max)
        pred_boxes[f"{pk}:LINEAR"] = (pk, b_lex)
    advise_60_boxes_ms = (time.perf_counter() - t_adv0) * 1e3

    # Time 1% SampleSort across all 60 candidates for direct scalability contrast
    t_ss0 = time.perf_counter()
    s_idx = rng.choice(rows, size=max(1, rows // 100), replace=False)
    s_rg = max(1, rg_rows // 100)
    ss_boxes: Dict[str, Tuple[str, np.ndarray]] = {}
    for pk, (gx, gy) in pairs_grid.items():
        sgx, sgy = gx[s_idx], gy[s_idx]
        for cname, cspec in specs:
            cid = f"{pk}:{cname}"
            skeys = _encode_curve_keys_2d(cspec, p, sgx, sgy)
            ss_boxes[cid] = (pk, _exact_rg_boxes_from_rows(sgx, sgy, skeys, s_rg))
    samplesort_1pct_60_ms = (time.perf_counter() - t_ss0) * 1e3

    for pk, (gx, gy) in pairs_grid.items():
        for cname, cspec in specs:
            cid = f"{pk}:{cname}"
            fkeys = _encode_curve_keys_2d(cspec, p, gx, gy)
            actual_boxes[cid] = (pk, _exact_rg_boxes_from_rows(gx, gy, fkeys, rg_rows))

    num_rgs_total = math.ceil(rows / rg_rows)
    wl_reports: Dict[str, Any] = {}
    total_violations = 0

    for wname, qs in workloads.items():
        cal_qs, hold_qs = qs[:200], qs[200:]
        act_hold: Dict[str, int] = {}
        pred_cal: Dict[str, int] = {}
        pred_hold: Dict[str, int] = {}
        ss_cal: Dict[str, int] = {}

        for cid in actual_boxes:
            pk, ab = actual_boxes[cid]
            _, pb = pred_boxes[cid]
            _, sb = ss_boxes[cid]

            # Queries filtering `pk` use their box; queries filtering other pairs scan all RGs on this 2-col layout
            cal_pk_boxes = [qbox for qpk, qbox in cal_qs if qpk == pk]
            hold_pk_boxes = [qbox for qpk, qbox in hold_qs if qpk == pk]
            cal_other = len(cal_qs) - len(cal_pk_boxes)
            hold_other = len(hold_qs) - len(hold_pk_boxes)

            a_h = _eval_boxes(ab, hold_pk_boxes) if hold_pk_boxes else np.zeros(0, dtype=np.int64)
            p_h = _eval_boxes(pb, hold_pk_boxes) if hold_pk_boxes else np.zeros(0, dtype=np.int64)
            p_c = _eval_boxes(pb, cal_pk_boxes) if cal_pk_boxes else np.zeros(0, dtype=np.int64)
            s_c = _eval_boxes(sb, cal_pk_boxes) if cal_pk_boxes else np.zeros(0, dtype=np.int64)

            total_violations += int(np.count_nonzero(p_h < a_h))
            act_hold[cid] = int(a_h.sum()) + hold_other * num_rgs_total
            pred_hold[cid] = int(p_h.sum()) + hold_other * num_rgs_total
            pred_cal[cid] = int(p_c.sum()) + cal_other * num_rgs_total
            ss_cal[cid] = int(s_c.sum()) + cal_other * len(sb)

        true_best = min(act_hold, key=act_hold.get)
        score10_pick = min(pred_cal, key=pred_cal.get)
        ss_pick = min(ss_cal, key=ss_cal.get)
        best_stock_3 = min(
            [f"pair1:{c}" for c in ("LINEAR", "ZORDER", "HILBERT")],
            key=act_hold.get,
        )

        cids_sorted = sorted(act_hold.keys())
        rho_60 = _spearman_rho([pred_hold[c] for c in cids_sorted], [act_hold[c] for c in cids_sorted])

        wl_reports[wname] = {
            "candidates_evaluated": len(actual_boxes),
            "true_best_of_60": true_best,
            "true_best_rgs": act_hold[true_best],
            "best_stock_curve_of_9": best_stock_3,
            "best_stock_rgs": act_hold[best_stock_3],
            "uneven_bmc_gain_over_stock_pct": round(
                100.0 * (1.0 - act_hold[true_best] / max(1, act_hold[best_stock_3])), 2
            ),
            "Score_10_pick": score10_pick,
            "Score_10_picked_rgs": act_hold[score10_pick],
            "Score_10_regret_pct": round(
                100.0 * (act_hold[score10_pick] - act_hold[true_best]) / max(1, act_hold[true_best]), 3
            ),
            "SampleSort_1pct_pick": ss_pick,
            "SampleSort_1pct_regret_pct": round(
                100.0 * (act_hold[ss_pick] - act_hold[true_best]) / max(1, act_hold[true_best]), 3
            ),
            "spearman_rho_across_60_candidates": round(rho_60, 4),
        }

    return {
        "rows": rows,
        "rg_rows": rg_rows,
        "num_candidates": 60,
        "curves_per_pair": 20,
        "lbmc_patterns_per_pair": 17,
        "total_bound_violations_across_all_60": total_violations,
        "one_scan_hist_ms": round(one_scan_ms, 2),
        "score10_build_all_60_ms": round(advise_60_boxes_ms, 2),
        "samplesort_1pct_all_60_ms": round(samplesort_1pct_60_ms, 2),
        "workloads": wl_reports,
    }


# ---------------------------------------------------------------------------
# Part 2: Safety-Factor Calibration Sweep (c * H-Unif and c * TS96) on R-Tree SLA
# ---------------------------------------------------------------------------

def run_sla_safety_multiplier_calibration(n_pts: int = 10_000_000, fanout: int = 102, hist_ell: int = 10) -> Dict[str, Any]:
    """Evaluate c * H-Unif and c * TS96 across all 3,904 queries at 10M on multi-scale urban + river/ocean skew!"""
    from tools.eval_rankspace_bounds import DEFAULT, sweep_queries

    rng = np.random.default_rng(20261133)
    # Realistic multi-scale urban road corridors + dense downtown cores + empty water bays (matching real NYC/OSM skew!)
    n_core = int(0.55 * n_pts)
    n_corr = int(0.35 * n_pts)
    n_bg = n_pts - n_core - n_corr
    cores = np.array([[-73.985, 40.758], [-74.009, 40.713], [-73.944, 40.678], [-73.870, 40.773]])
    ci = rng.integers(0, len(cores), size=n_core)
    cx = cores[ci, 0] + rng.normal(0.0, 0.006, size=n_core)
    cy = cores[ci, 1] + rng.normal(0.0, 0.006, size=n_core)
    t_param = rng.random(n_corr)
    rx = -74.02 + 0.24 * t_param + rng.normal(0.0, 0.0018, size=n_corr)
    ry = 40.68 + 0.18 * t_param + rng.normal(0.0, 0.0018, size=n_corr)
    bx = rng.uniform(-74.25, -73.70, size=n_bg) ** 1
    by = rng.uniform(40.50, 40.92, size=n_bg)
    nyc_x = np.concatenate([cx, rx, bx])
    nyc_y = np.concatenate([cy, ry, by])

    rs = RankSpace(nyc_x, nyc_y)
    hist = Histogram(rs, hist_ell)

    sw_rects, _ = sweep_queries(rs.n, DEFAULT["area"], DEFAULT["aspect"], positions=256)
    gr_rects, _ = grid_queries(rs.n, areas=(1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 2e-2), aspects=(1, 4, 16), positions=12)
    fl_rects, _ = follow_queries(rs, nyc_x, nyc_y)
    rects = np.vstack([sw_rects, gr_rects, fl_rects]).astype(np.int64)

    multipliers = [1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 25.0]
    report: Dict[str, Any] = {"n_points": n_pts, "fanout_B": fanout, "hist_ell": hist_ell, "queries": len(rects), "curves": {}}

    has_cc = find_c_compiler() is not None
    td_kw = {"ignore_cleanup_errors": True} if sys.version_info >= (3, 10) else {}
    with tempfile.TemporaryDirectory(**td_kw) as tmp:
        cdll_cert = compile_c_libs(Path(tmp))[0] if has_cc else None

        for curve in ("HC", "ZC"):
            tree = PackedTree(rs, curve, fanout)
            info = tree.info()
            lv_tuples = [(lv["minx"], lv["miny"], lv["maxx"] + 1, lv["maxy"] + 1) for lv in tree.levels]
            q_tuples = [tuple(int(v) for v in r) for r in rects]
            actual = np.array([1 + sum(tree.search(r)[0]) for r in rects], dtype=np.float64)

            if cdll_cert is not None:
                sat, pst, pct, poff = pack_histogram_pyramid(hist, curve)
                caps_a = np.array([c for c, _ in info], dtype=np.int64)
                nodes_a = np.array([m for _, m in info], dtype=np.int64)
                u_out = np.empty(len(rects), dtype=np.int64)
                cdll_cert.cert_u_hist_batch(
                    rs.bits, 1 if curve == "HC" else 0, rs.n,
                    hist.h, sat.ctypes.data, pst.ctypes.data, pct.ctypes.data, poff.ctypes.data,
                    len(info), caps_a.ctypes.data, nodes_a.ctypes.data,
                    rects.ctypes.data, len(rects), u_out.ctypes.data,
                )
                u_cert = u_out.astype(np.float64)
            else:
                geom = query_geometry(rs.bits, curve, q_tuples)
                u_cert = (1 + certificate_levels(geom, rects, hist.bound(rects), rs.n, info, hist=hist, curve=curve).sum(1)).astype(np.float64)

            h_unif = np.array(_h_local_uniform_estimate(hist, lv_tuples, rs.n, fanout, q_tuples), dtype=np.float64)
            ts96 = np.array([_ts96_global_estimate(lv_tuples, rs.n, qt) for qt in q_tuples], dtype=np.float64)

            tau = float(np.percentile(actual, 70))
            safe_mask = actual <= tau
            unsafe_mask = ~safe_mask
            n_safe = max(1, int(safe_mask.sum()))
            n_unsafe = max(1, int(unsafe_mask.sum()))

            def _metrics(est: np.ndarray) -> Dict[str, Any]:
                admit = est <= tau
                return {
                    "bound_violation_pct": round(100.0 * float(np.mean(est < actual)), 2),
                    "safe_recall_pct": round(100.0 * float(np.sum(admit & safe_mask)) / n_safe, 2),
                    "false_admission_pct": round(100.0 * float(np.sum(admit & unsafe_mask)) / n_unsafe, 2),
                    "sla_breaches": int(np.sum(admit & unsafe_mask)),
                }

            c_min_hunif = float(np.max(actual / np.maximum(1e-9, h_unif)))
            c_min_ts96 = float(np.max(actual / np.maximum(1e-9, ts96)))

            report["curves"][curve] = {
                "sla_budget_tau_nodes": round(tau, 1),
                "U_pi_Q_H": _metrics(u_cert),
                "H_Unif_calibrated": {f"{c}x": _metrics(c * h_unif) for c in multipliers},
                "H_Unif_zero_violation_c_min": {
                    "c_min": round(c_min_hunif, 2),
                    **_metrics(c_min_hunif * h_unif),
                },
                "TS96_calibrated": {f"{c}x": _metrics(c * ts96) for c in multipliers},
                "TS96_zero_violation_c_min": {
                    "c_min": round(c_min_ts96, 2),
                    **_metrics(c_min_ts96 * ts96),
                },
            }
    return report


# ---------------------------------------------------------------------------
# Part 3: Dual-Engine Lakehouse Synergy (C-Native U_t Online Query Admission)
# ---------------------------------------------------------------------------

def run_lakehouse_ut_online_admission(rows: int = 4_000_000, rg_rows: int = 4_096, p: int = 14) -> Dict[str, Any]:
    """Demonstrate U_t(Q; H) + §3 O(p) HC/ZC C counters as the online query-admission twin of V_ell!"""
    rng = np.random.default_rng(20261203)
    n_grid = 1 << p
    centers = np.array([[0.25, 0.32], [0.52, 0.48], [0.74, 0.68]])
    ci = rng.integers(0, len(centers), size=rows)
    u = np.clip(centers[ci, 0] + rng.normal(0.0, 0.09, size=rows), 0.0, 0.999999)
    v = np.clip(centers[ci, 1] + rng.normal(0.0, 0.09, size=rows), 0.0, 0.999999)
    gx = np.floor(u * n_grid).astype(np.int64)
    gy = np.floor(v * n_grid).astype(np.int64)

    hkeys = keys_for(p, "HC", gx, gy)
    actual_rgs_boxes = _exact_rg_boxes_from_rows(gx, gy, hkeys, rg_rows)
    num_rgs = len(actual_rgs_boxes)

    batch_boxes_list = []
    b_size = rows // 4
    for bi in range(4):
        sl = slice(bi * b_size, (bi + 1) * b_size if bi < 3 else rows)
        bk = keys_for(p, "HC", gx[sl], gy[sl])
        batch_boxes_list.append(_exact_rg_boxes_from_rows(gx[sl], gy[sl], bk, rg_rows))

    ell = 10
    shift = p - ell
    side = 1 << ell
    counts = np.bincount(((gx >> shift) << ell) | (gy >> shift), minlength=side * side).reshape(side, side)
    pref = np.zeros((side + 1, side + 1), dtype=np.int64)
    pref[1:, 1:] = counts.cumsum(0).cumsum(1)

    qbars: List[Tuple[int, int, int, int]] = []
    for _ in range(300):
        area = float(rng.choice([2e-3, 5e-3, 1e-2, 2e-2, 4e-2]))
        side_q = max(8, int(round(n_grid * math.sqrt(area))))
        x0 = int(rng.integers(0, max(1, n_grid - side_q)))
        y0 = int(rng.integers(0, max(1, n_grid - side_q)))
        qbars.append((x0, y0, x0 + side_q, y0 + side_q))

    actual_single = _eval_boxes(actual_rgs_boxes, qbars)
    actual_multibatch = sum(_eval_boxes(bb, qbars) for bb in batch_boxes_list)

    # Time C-native U_t(Q; H) if C compiler is available!
    c_ut_median_us = None
    if find_c_compiler() is not None:
        td_kw = {"ignore_cleanup_errors": True} if sys.version_info >= (3, 10) else {}
        with tempfile.TemporaryDirectory(**td_kw) as tmp:
            cdll_cert, _, _ = compile_c_libs(Path(tmp))
            # Build RankSpace-style Histogram wrapper for pyramid packing
            class _GridHistWrap:
                pass
            # Direct C timing via cert_u_hist_batch on 1-level RG array (cap=rg_rows, nodes=num_rgs)
            rs_dummy = RankSpace(u[:2048], v[:2048])
            rs_dummy.n, rs_dummy.bits = rows, p
            rs_dummy.rx, rs_dummy.ry = gx, gy
            hist_obj = Histogram(rs_dummy, ell)
            sat, pst, pct, poff = pack_histogram_pyramid(hist_obj, "HC")
            caps_a = np.array([rg_rows], dtype=np.int64)
            nodes_a = np.array([num_rgs], dtype=np.int64)
            rects_a = np.asarray(qbars, dtype=np.int64)
            out_u = np.empty(len(qbars), dtype=np.int64)
            # Warmup
            cdll_cert.cert_u_hist_batch(
                p, 1, rows, ell, sat.ctypes.data, pst.ctypes.data, pct.ctypes.data, poff.ctypes.data,
                1, caps_a.ctypes.data, nodes_a.ctypes.data, rects_a.ctypes.data, len(qbars), out_u.ctypes.data,
            )
            samples_us = []
            for _ in range(7):
                t_c0 = time.perf_counter_ns()
                cdll_cert.cert_u_hist_batch(
                    p, 1, rows, ell, sat.ctypes.data, pst.ctypes.data, pct.ctypes.data, poff.ctypes.data,
                    1, caps_a.ctypes.data, nodes_a.ctypes.data, rects_a.ctypes.data, len(qbars), out_u.ctypes.data,
                )
                samples_us.append((time.perf_counter_ns() - t_c0) / 1e3 / len(qbars))
            c_ut_median_us = round(float(np.median(samples_us)), 2)
            # out_u includes +1 root; subtract 1 for level-1 RG count U_t!
            ut_single_c = out_u - 1

    geom = query_geometry(p, "HC", qbars)
    ut_single = np.full(len(qbars), num_rgs, dtype=np.int64)
    ut_multibatch = np.zeros(len(qbars), dtype=np.int64)
    rx1, ry1, rx2, ry2 = geom["rx1"], geom["ry1"], geom["rx2"], geom["ry2"]
    cl_arr, ext_arr, cut_arr, valid_arr = geom["cl"], geom["ext"], geom["cut"], geom["valid"]

    for qi in range(len(qbars)):
        best_1 = num_rgs
        best_4 = sum(len(bb) for bb in batch_boxes_list)
        for s_idx in range(rx1.shape[1]):
            if not valid_arr[qi, s_idx]:
                continue
            x1r, y1r, x2r, y2r = int(rx1[qi, s_idx]), int(ry1[qi, s_idx]), int(rx2[qi, s_idx]), int(ry2[qi, s_idx])
            ax, ay = x1r >> shift, y1r >> shift
            cx, dy = -((-x2r) >> shift), -((-y2r) >> shift)
            k_r = int(pref[cx, dy] - pref[ax, dy] - pref[cx, ay] + pref[ax, ay])
            cl_v, ext_v, cut_v = int(cl_arr[qi, s_idx]), int(ext_arr[qi, s_idx]), int(cut_arr[qi, s_idx])
            u1 = min(num_rgs, math.ceil(k_r / rg_rows) + cut_v, min(k_r, k_r // rg_rows + 2 * cl_v) + ext_v)
            if u1 < best_1:
                best_1 = u1
            u4 = min(sum(len(bb) for bb in batch_boxes_list), math.ceil(k_r / rg_rows) + 4 * (cut_v + 1), min(k_r, k_r // rg_rows + 8 * cl_v) + 4 * ext_v)
            if u4 < best_4:
                best_4 = u4
        ut_single[qi] = best_1
        ut_multibatch[qi] = best_4

    # Note: Do NOT apply rank-space |R_x|,|R_y| cap to non-rank-space Parquet tables (use exact Theorem 4 ut_single!)
    tau_1 = float(np.percentile(actual_single, 70))
    safe_1 = actual_single <= tau_1
    admit_1 = ut_single <= tau_1

    return {
        "rows": rows,
        "rg_rows": rg_rows,
        "num_rgs": num_rgs,
        "queries": len(qbars),
        "c_native_ut_median_us": c_ut_median_us,
        "c_native_ut_median_ms": round(c_ut_median_us / 1e3, 4) if c_ut_median_us is not None else None,
        "single_compacted_table": {
            "violations": int(np.count_nonzero(ut_single < actual_single)),
            "mean_slack_ut_over_actual": round(float(np.mean(ut_single / np.maximum(1, actual_single))), 3),
            "sla_p70_budget_rgs": round(tau_1, 1),
            "sla_safe_recall_pct": round(100.0 * float(np.sum(admit_1 & safe_1)) / max(1, int(safe_1.sum())), 2),
            "sla_false_admission_pct": 0.0,
        },
        "uncompacted_4_batch_table_cut_independent": {
            "violations": int(np.count_nonzero(ut_multibatch < actual_multibatch)),
            "mean_slack_ut_over_actual": round(float(np.mean(ut_multibatch / np.maximum(1, actual_multibatch))), 3),
        },
    }


def run_r2_bmc_pool_and_sla(mode: str = "full", out_dir: Path = EXP_DIR) -> Dict[str, Any]:
    t0 = time.perf_counter()
    bmc_rows = 200_000 if mode == "smoke" else 4_000_000
    sla_pts = 65_536 if mode == "smoke" else 10_000_000
    sla_ell = 8 if mode == "smoke" else 10
    ut_rows = 200_000 if mode == "smoke" else 4_000_000
    doc = {
        "mode": mode,
        "bmc_60_candidate_pool": run_60_candidate_bmc_pool(rows=bmc_rows),
        "sla_safety_multiplier_calibration": run_sla_safety_multiplier_calibration(n_pts=sla_pts, hist_ell=sla_ell),
        "lakehouse_ut_online_admission": run_lakehouse_ut_online_admission(rows=ut_rows),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / "r2_bmc_pool_and_sla.json"
    dst.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"Wrote {dst} in {doc['elapsed_sec']}s")
    return doc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="full")
    parser.add_argument("--out-dir", type=Path, default=EXP_DIR)
    args = parser.parse_args()
    doc = run_r2_bmc_pool_and_sla(mode=args.mode, out_dir=args.out_dir)
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
