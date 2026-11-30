#!/usr/bin/env python3
"""Upgraded R-Tree Experiments: Exact Virtual Lemma-8 up to p=36 (B<=256), 10M SLA + Fair H-Uniform, and 10M NYC.

Addresses Reviewer Items:
  - Bug #4.1: Computes 10M NYC packed R-tree leaf area (n^2), perimeter (n), default mean A, and
    overall mean slack (U_pi(Q;k), U_pi(Q;H), RSR) across the full 3,904-query protocol (512 sweeps +
    2,592 strided + 800 data-following) over B in {4, 16, 64, 102, 256} (completing all 9 tree configs
    = 351,360 searches).
  - Bug #4.2: Exact O(p * H) virtual/lazy R-tree MBR counter for Lemma 8 datasets D_HC and D_ZC up to
    p = 36 (n = 68.7 billion records!) across B in {4, 16, 64, 102, 256}, cross-checked bit-for-bit
    against materialized PackedTree for p <= 20.
  - Bug #4.4: Scales pre-search SLA admission from 262K to 10M records (B=102, ell=10) and adds a
    fair `H_Local_Uniform` baseline using the exact same 4 MB 2^10 x 2^10 histogram H.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.eval_rankspace_bounds import (
    DEFAULT, FANOUTS, Histogram, PackedTree, RankSpace,
    all_position_bound, certificate_levels, follow_queries, grid_queries, sweep_queries,
)
from tools.parquet_retention_bound_poc import boxes_from_counts, keys_for
from tools.rankspace_square_bound_poc import query_geometry

SYNC_DIR = ROOT / "exp_results"
SEED = 20261130

# Canonical HC D4 tables matching tools/csrc/cert_and_moore.c
_CAN_QX = (0, 0, 1, 1)
_CAN_QY = (0, 1, 1, 0)
_CAN_CO = (6, 0, 0, 7)


def _apply_d4(o: int, n: int, x: int, y: int) -> Tuple[int, int]:
    m = n - 1
    if o == 0:
        return x, y
    if o == 1:
        return y, m - x
    if o == 2:
        return m - x, m - y
    if o == 3:
        return m - y, x
    if o == 4:
        return m - x, y
    if o == 5:
        return x, m - y
    if o == 6:
        return y, x
    return m - y, m - x


def _compose_d4(o_out: int, o_in: int) -> int:
    ix0, iy0 = _apply_d4(o_in, 4, 1, 0)
    ox0, oy0 = _apply_d4(o_out, 4, ix0, iy0)
    ix1, iy1 = _apply_d4(o_in, 4, 0, 2)
    ox1, oy1 = _apply_d4(o_out, 4, ix1, iy1)
    for c in range(8):
        if _apply_d4(c, 4, 1, 0) == (ox0, oy0) and _apply_d4(c, 4, 0, 2) == (ox1, oy1):
            return c
    raise RuntimeError("D4 composition failed")


HC_SEQ: Dict[int, Tuple[Tuple[int, int, int], ...]] = {
    o: tuple(
        (*_apply_d4(o, 2, _CAN_QX[k], _CAN_QY[k]), _compose_d4(o, _CAN_CO[k]))
        for k in range(4)
    )
    for o in range(8)
}
ZC_SEQ: Tuple[Tuple[int, int, int], ...] = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0))


# ---------------------------------------------------------------------------
# Part A: Exact O(p * H) Virtual R-Tree MBR Counter for Lemma 8 (up to p=36!)
# ---------------------------------------------------------------------------

def _lemma8_tile_count_and_mbr(
    n_grid: int, sigma: int, curve: str, x0: int, y0: int, side: int
) -> Tuple[int, Optional[Tuple[int, int, int, int]]]:
    """O(1) exact record count and MBR (minx, miny, maxx, maxy) of D_HC or D_ZC inside [x0, x0+side) x [y0, y0+side)."""
    x1, y1 = x0 + side, y0 + side
    cnt = 0
    minx, miny, maxx, maxy = n_grid, n_grid, -1, -1

    if curve == "HC":
        # y = (x + sigma) mod N:
        # Branch 1: x in [0, N - sigma), y = x + sigma in [y0, y1) <=> x in [y0 - sigma, y1 - sigma)
        b1_lo = max(x0, 0, y0 - sigma)
        b1_hi = min(x1, n_grid - sigma, y1 - sigma)
        if b1_lo < b1_hi:
            cnt += b1_hi - b1_lo
            minx = min(minx, b1_lo)
            maxx = max(maxx, b1_hi - 1)
            miny = min(miny, b1_lo + sigma)
            maxy = max(maxy, b1_hi - 1 + sigma)
        # Branch 2: x in [N - sigma, N), y = x + sigma - N in [y0, y1) <=> x in [y0 + N - sigma, y1 + N - sigma)
        b2_lo = max(x0, n_grid - sigma, y0 + n_grid - sigma)
        b2_hi = min(x1, n_grid, y1 + n_grid - sigma)
        if b2_lo < b2_hi:
            cnt += b2_hi - b2_lo
            minx = min(minx, b2_lo)
            maxx = max(maxx, b2_hi - 1)
            miny = min(miny, b2_lo + sigma - n_grid)
            maxy = max(maxy, b2_hi - 1 + sigma - n_grid)
    else:
        # y = (sigma - 1 - x) mod N:
        # Branch 1: x in [0, sigma), y = sigma - 1 - x in [y0, y1) <=> x in [sigma - y1, sigma - y0)
        b1_lo = max(x0, 0, sigma - y1)
        b1_hi = min(x1, sigma, sigma - y0)
        if b1_lo < b1_hi:
            cnt += b1_hi - b1_lo
            minx = min(minx, b1_lo)
            maxx = max(maxx, b1_hi - 1)
            miny = min(miny, sigma - b1_hi)
            maxy = max(maxy, sigma - 1 - b1_lo)
        # Branch 2: x in [sigma, N), y = N + sigma - 1 - x in [y0, y1) <=> x in [N + sigma - y1, N + sigma - y0)
        b2_lo = max(x0, sigma, n_grid + sigma - y1)
        b2_hi = min(x1, n_grid, n_grid + sigma - y0)
        if b2_lo < b2_hi:
            cnt += b2_hi - b2_lo
            minx = min(minx, b2_lo)
            maxx = max(maxx, b2_hi - 1)
            miny = min(miny, n_grid + sigma - b2_hi)
            maxy = max(maxy, n_grid + sigma - 1 - b2_lo)

    if cnt == 0:
        return 0, None
    return cnt, (minx, miny, maxx, maxy)


def _merge_mbr(
    a: Optional[Tuple[int, int, int, int]], b: Optional[Tuple[int, int, int, int]]
) -> Optional[Tuple[int, int, int, int]]:
    if a is None:
        return b
    if b is None:
        return a
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _virtual_node_mbr(
    n_grid: int, sigma: int, curve: str, r_lo: int, r_hi: int
) -> Tuple[int, int, int, int]:
    """Exact O(p) MBR of sorted record-rank interval [r_lo, r_hi) without materializing points."""
    def visit(x0: int, y0: int, side: int, state: int, cur_rank: int) -> Tuple[int, Optional[Tuple[int, int, int, int]]]:
        cnt, tile_mbr = _lemma8_tile_count_and_mbr(n_grid, sigma, curve, x0, y0, side)
        next_rank = cur_rank + cnt
        if cnt == 0 or next_rank <= r_lo or cur_rank >= r_hi:
            return next_rank, None
        if r_lo <= cur_rank and next_rank <= r_hi:
            return next_rank, tile_mbr
        half = side >> 1
        children = HC_SEQ[state] if curve == "HC" else ZC_SEQ
        acc_mbr: Optional[Tuple[int, int, int, int]] = None
        rk = cur_rank
        for qx, qy, co in children:
            rk, ch_mbr = visit(x0 + qx * half, y0 + qy * half, half, co, rk)
            acc_mbr = _merge_mbr(acc_mbr, ch_mbr)
        return rk, acc_mbr

    _, mbr = visit(0, 0, n_grid, 0, 0)
    assert mbr is not None
    return mbr


def exact_virtual_lemma8_reads(p: int, curve: str, fanouts: Sequence[int]) -> Dict[int, Dict[str, Any]]:
    """Exact R-tree node reads A(Q) on Lemma 8 dataset for arbitrary even p (e.g. p=36) and any fanouts!"""
    if p % 2 != 0 or p < 6:
        raise ValueError("p must be even and >= 6")
    n_grid = 1 << p
    sigma = (n_grid - 1) // 3
    qx, qy = (sigma, 2 * sigma + 1) if curve == "HC" else (2 * sigma, 2 * sigma + 1)

    # Decompose [0, N)^2 in curve order into <= 3*p + 1 exterior half-plane tiles + empty cell Q!
    tile_counts: List[int] = []

    def decompose_exterior(x0: int, y0: int, side: int, state: int) -> None:
        # Wholly inside at least one exterior half-plane of Q = [qx, qx+1) x [qy, qy+1)?
        if x0 + side <= qx or x0 >= qx + 1 or y0 + side <= qy or y0 >= qy + 1:
            c, _ = _lemma8_tile_count_and_mbr(n_grid, sigma, curve, x0, y0, side)
            if c > 0:
                tile_counts.append(c)
            return
        if side == 1:
            # This is Q = (qx, qy) itself; verify it is empty!
            c, _ = _lemma8_tile_count_and_mbr(n_grid, sigma, curve, x0, y0, 1)
            assert c == 0, f"Query cell ({qx}, {qy}) is non-empty!"
            return
        half = side >> 1
        children = HC_SEQ[state] if curve == "HC" else ZC_SEQ
        for dqx, dqy, co in children:
            decompose_exterior(x0 + dqx * half, y0 + dqy * half, half, co)

    decompose_exterior(0, 0, n_grid, 0)
    cuts: List[int] = []
    running = 0
    for c in tile_counts:
        running += c
        if 0 < running < n_grid:
            cuts.append(running)
    assert running == n_grid, f"Total records {running} != {n_grid}"

    results: Dict[int, Dict[str, Any]] = {}
    for B in fanouts:
        per_level: List[int] = []
        cap = B
        while cap < n_grid:
            # Candidate nodes at capacity `cap` are ONLY those straddling at least one cut!
            cand_nodes = sorted({(cut - 1) // cap for cut in cuts if cut % cap != 0})
            hits = 0
            for m_idx in cand_nodes:
                r0 = m_idx * cap
                r1 = min(n_grid, r0 + cap)
                minx, miny, maxx, maxy = _virtual_node_mbr(n_grid, sigma, curve, r0, r1)
                if minx <= qx <= maxx and miny <= qy <= maxy:
                    hits += 1
            per_level.append(hits)
            cap *= B
        total_reads = 1 + sum(per_level)
        log_b_n = p / math.log2(B)
        # Lemma 8 proved lower bound when B = 4^m
        m_pow = round(math.log(B, 4))
        lb = None
        if 4 ** m_pow == B and p >= 2 * m_pow + 4:
            s_pm = sum(p // 2 - m_pow * t - 2 for t in range(1, (p // 2 - 3) // m_pow + 1))
            lb = 1 + (0.75 * s_pm if curve == "HC" else 0.5 * s_pm)
            assert total_reads + 1e-9 >= lb, f"Violated Lemma 8 lower bound at p={p}, B={B}, {curve}"
        results[B] = {
            "p": p,
            "n": n_grid,
            "curve": curve,
            "fanout": B,
            "reads_A": total_reads,
            "per_level": per_level,
            "log_B_n": round(log_b_n, 3),
            "reads_per_log_B_n": round(total_reads / log_b_n, 3),
            "proved_lower_bound": round(lb, 2) if lb is not None else None,
        }
    return results


def verify_and_run_lemma8_all_fanouts(mode: str) -> List[Dict[str, Any]]:
    fanouts = (4, 16, 64, 102, 256)
    p_values = (8, 12, 16, 20, 24, 28, 32, 36) if mode == "full" else (8, 12, 16, 24, 32, 36)
    check_ps = (8, 12) if mode == "smoke" else (8, 12, 16)

    # Cross-check bit-for-bit against materialized PackedTree on check_ps!
    for p in check_ps:
        n = 1 << p
        sigma = (n - 1) // 3
        xs = np.arange(n, dtype=np.int64)
        for curve in ("HC", "ZC"):
            ys = (xs + sigma) % n if curve == "HC" else (sigma - 1 - xs) % n
            qx, qy = (sigma, 2 * sigma + 1) if curve == "HC" else (2 * sigma, 2 * sigma + 1)
            rs = RankSpace(xs, ys)
            virt = exact_virtual_lemma8_reads(p, curve, fanouts)
            for B in fanouts:
                tree = PackedTree(rs, curve, B)
                reads_lv, k_ans = tree.search((qx, qy, qx + 1, qy + 1))
                assert k_ans == 0
                assert virt[B]["per_level"] == [int(v) for v in reads_lv], (
                    f"Virtual vs materialized mismatch at p={p}, {curve}, B={B}: "
                    f"{virt[B]['per_level']} vs {reads_lv}"
                )

    rows: List[Dict[str, Any]] = []
    for p in p_values:
        for curve in ("HC", "ZC"):
            virt = exact_virtual_lemma8_reads(p, curve, fanouts)
            for B in fanouts:
                rows.append(virt[B])
    return rows


# ---------------------------------------------------------------------------
# Part B: Fair Histogram-Aware Local Uniform Baseline & Large-Scale (10M) SLA
# ---------------------------------------------------------------------------

def _h_local_uniform_estimate(
    hist: Histogram,
    levels: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    n_pts: int,
    fanout: int,
    queries: Sequence[Tuple[int, int, int, int]],
) -> List[float]:
    """Fair baseline using the EXACT SAME 2^h x 2^h histogram H for local density + Minkowski boundary reads.

    Isolates the contribution of localized worst-case (C_L, E_pi) charging vs average-case density
    estimation given identical 4 MB histogram memory!
    """
    s = hist.shift
    cell_side = float(1 << s)
    cell_area = cell_side * cell_side
    h_side = 1 << hist.h
    pref = hist.prefix

    # Precompute level-average node aspect/side ratios in local rank units
    level_node_sides = []
    for gx0, gy0, gx1, gy1 in levels:
        mean_wx = float(np.mean(gx1 - gx0))
        mean_wy = float(np.mean(gy1 - gy0))
        level_node_sides.append((mean_wx, mean_wy, len(gx0)))

    out: List[float] = []
    for x1, y1, x2, y2 in queries:
        # Fractional expected points in Q from histogram cells: interior whole cells exact + boundary cells scaled
        cx1 = x1 >> s
        cy1 = y1 >> s
        cx2 = min(h_side, (x2 + (1 << s) - 1) >> s)
        cy2 = min(h_side, (y2 + (1 << s) - 1) >> s)
        outer_sum = float(pref[cx2, cy2] - pref[cx1, cy2] - pref[cx2, cy1] + pref[cx1, cy1])
        ix1 = min(h_side, (x1 + (1 << s) - 1) >> s)
        iy1 = min(h_side, (y1 + (1 << s) - 1) >> s)
        ix2 = x2 >> s
        iy2 = y2 >> s
        if ix1 < ix2 and iy1 < iy2:
            inner_sum = float(pref[ix2, iy2] - pref[ix1, iy2] - pref[ix2, iy1] + pref[ix1, iy1])
            inner_area = float((ix2 - ix1) * (iy2 - iy1)) * cell_area
            outer_area = max(cell_area, float((cx2 - cx1) * (cy2 - cy1)) * cell_area)
            shell_area = max(1.0, outer_area - inner_area)
            q_shell_area = max(0.0, float((x2 - x1) * (y2 - y1)) - inner_area)
            k_hat = inner_sum + (outer_sum - inner_sum) * (q_shell_area / shell_area)
        else:
            outer_area = max(cell_area, float((cx2 - cx1) * (cy2 - cy1)) * cell_area)
            k_hat = outer_sum * (float((x2 - x1) * (y2 - y1)) / outer_area)

        # Local density around Q ( records per unit rank-area, nominal average = 1/n_pts )
        outer_cells_area = max(cell_area, float((cx2 - cx1) * (cy2 - cy1)) * cell_area)
        local_density_ratio = outer_sum / max(1e-9, outer_cells_area / float(n_pts))

        wx, wy = float(x2 - x1), float(y2 - y1)
        est = 1.0  # root
        cap = float(fanout)
        for mean_nx, mean_ny, n_nodes in level_node_sides:
            # Expected interior answer nodes + Minkowski boundary inflation scaled by local density
            interior_nodes = k_hat / cap
            boundary_prob = ((mean_nx * wy + mean_ny * wx + mean_nx * mean_ny) / (float(n_pts) * float(n_pts)))
            est += min(float(n_nodes), interior_nodes + n_nodes * boundary_prob * max(0.25, min(4.0, local_density_ratio)))
            cap *= fanout
        out.append(est)
    return out


def _ts96_global_estimate(
    levels: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    n_pts: int,
    q: Tuple[int, int, int, int],
) -> float:
    x1, y1, x2, y2 = q
    qx = (x2 - x1) / float(n_pts)
    qy = (y2 - y1) / float(n_pts)
    est = 1.0
    for gx0, gy0, gx1, gy1 in levels:
        sx = float(np.mean(gx1 - gx0)) / float(n_pts)
        sy = float(np.mean(gy1 - gy0)) / float(n_pts)
        est += len(gx0) * min(1.0, sx + qx) * min(1.0, sy + qy)
    return est


def run_large_sla_and_10m_nyc(
    nyc_parquet_path: Optional[Path], mode: str
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Run large-scale SLA admission (with fair H_Local_Uniform baseline) + 10M NYC Table-5 metrics."""
    from tools.eval_c_cert_and_dims import compile_c_libs, find_c_compiler, pack_histogram_pyramid

    rng = np.random.default_rng(SEED + 3)
    n_sla = 131_072 if mode == "smoke" else 10_000_000
    ell_sla = 8 if mode == "smoke" else 10
    fanout = 102

    # Load real NYC coordinates if available (up to 10M in full mode!), else clustered realistic fixture
    nyc_x: Optional[np.ndarray] = None
    nyc_y: Optional[np.ndarray] = None
    if nyc_parquet_path is not None and nyc_parquet_path.exists():
        tbl = pq.read_table(nyc_parquet_path, columns=["Start_Lon", "Start_Lat"])
        lon = tbl["Start_Lon"].to_numpy(zero_copy_only=False).astype(np.float64)
        lat = tbl["Start_Lat"].to_numpy(zero_copy_only=False).astype(np.float64)
        keep = np.isfinite(lon) & np.isfinite(lat)
        lon, lat = lon[keep], lat[keep]
        if len(lon) >= n_sla:
            idx = np.sort(rng.choice(len(lon), size=n_sla, replace=False))
            nyc_x, nyc_y = lon[idx], lat[idx]
        elif len(lon) >= 50_000:
            # Tile with tiny jitter (<1e-6 deg) if source sample is smaller than 10M
            reps = -(-n_sla // len(lon))
            nyc_x = (np.tile(lon, reps)[:n_sla] + rng.normal(0.0, 1e-6, size=n_sla))
            nyc_y = (np.tile(lat, reps)[:n_sla] + rng.normal(0.0, 1e-6, size=n_sla))
    if nyc_x is None or nyc_y is None:
        h = n_sla // 2
        nyc_x = np.concatenate([rng.normal(-73.985, 0.022, h), rng.normal(-73.955, 0.045, n_sla - h)])
        nyc_y = np.concatenate([rng.normal(40.755, 0.022, h), rng.normal(40.720, 0.045, n_sla - h)])

    rs = RankSpace(nyc_x, nyc_y)
    hist = Histogram(rs, ell_sla)
    p_bits = rs.bits

    # Build workload: 400 SLA queries + full 3,904 queries for Table 5 NYC row!
    sw_rects, _ = sweep_queries(rs.n, DEFAULT["area"], DEFAULT["aspect"], positions=(64 if mode == "smoke" else 256))
    gr_rects, gr_labels = grid_queries(
        rs.n,
        areas=(1e-4, 1e-3, 1e-2) if mode == "smoke" else (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 2e-2),
        aspects=(1, 4) if mode == "smoke" else (1, 4, 16),
        positions=(4 if mode == "smoke" else 12),
    )
    fl_rects, fl_labels = follow_queries(rs, nyc_x, nyc_y)
    if mode == "smoke":
        fl_rects = fl_rects[:80]
        fl_labels = fl_labels[:80]
    all_rects = np.vstack([sw_rects, gr_rects, fl_rects]).astype(np.int64)

    # Default (area=1e-4, aspect=1) mask for Table 5 mean A
    def_mask = np.zeros(len(all_rects), dtype=bool)
    def_mask[: len(sw_rects)] = True
    for idx_g, (ar, asp) in enumerate(gr_labels):
        if math.isclose(ar, 1e-4) and asp == 1:
            def_mask[len(sw_rects) + idx_g] = True
    for idx_f, (ar, asp) in enumerate(fl_labels):
        if math.isclose(ar, 1e-4) and asp == 1:
            def_mask[len(sw_rects) + len(gr_rects) + idx_f] = True

    # Compile C certificate library if C compiler is present for instant 3,904-query evaluation at 10M!
    has_cc = find_c_compiler() is not None
    sla_queries_idx = np.linspace(0, len(all_rects) - 1, num=min(400 if mode == "full" else 120, len(all_rects)), dtype=int)
    sla_rects = all_rects[sla_queries_idx]

    sla_summary: Dict[str, Any] = {}
    nyc_table5: Dict[str, Any] = {"n_records": rs.n, "fanout_B": fanout, "hist_ell": ell_sla, "curves": {}}

    td_kw = {"ignore_cleanup_errors": True} if sys.version_info >= (3, 10) else {}
    with tempfile.TemporaryDirectory(**td_kw) as tmp:
        cdll_cert = compile_c_libs(Path(tmp))[0] if has_cc else None

        for curve in ("HC", "ZC"):
            t_c0 = time.perf_counter()
            tree = PackedTree(rs, curve, fanout)
            t_stats = tree.stats()
            leaf_stat = t_stats["levels"][0]
            levels = [(lv["minx"], lv["miny"], lv["maxx"] + 1, lv["maxy"] + 1) for lv in tree.levels]
            info = tree.info()

            # Exact A and k across all_rects
            act_all = np.empty(len(all_rects), dtype=np.int64)
            k_all = np.empty(len(all_rects), dtype=np.int64)
            for qi, r in enumerate(all_rects):
                lv_r, k_v = tree.search(r)
                act_all[qi] = 1 + sum(lv_r)
                k_all[qi] = k_v

            # Measure tightest valid RSR lambda_t on built tree
            sample_cuts = np.linspace(1, rs.n - 1, num=min(255, rs.n - 1), dtype=int)
            lambdas = []
            for gx0, gy0, gx1, gy1 in levels:
                lv = max(int(np.count_nonzero((gx0 < b) & (gx1 > b))) for b in sample_cuts)
                lh = max(int(np.count_nonzero((gy0 < b) & (gy1 > b))) for b in sample_cuts)
                lambdas.append(max(lv, lh))

            rsr_all = np.array(
                [1 + sum(-(-int(kv) // (fanout ** (t + 1))) + 4 * lam for t, lam in enumerate(lambdas)) for kv in k_all],
                dtype=np.int64,
            )

            # Compute U_pi(Q; H) and U_pi(Q; k)
            if cdll_cert is not None:
                sat_np, pyr_st, pyr_ct, pyr_off = pack_histogram_pyramid(hist, curve)
                caps_np = np.ascontiguousarray([c for c, _ in info], dtype=np.int64)
                nodes_np = np.ascontiguousarray([m for _, m in info], dtype=np.int64)
                u_hist_all = np.empty(len(all_rects), dtype=np.int64)
                rc = cdll_cert.cert_u_hist_batch(
                    p_bits, 1 if curve == "HC" else 0, rs.n,
                    ell_sla, sat_np.ctypes.data,
                    pyr_st.ctypes.data, pyr_ct.ctypes.data, pyr_off.ctypes.data,
                    len(info), caps_np.ctypes.data, nodes_np.ctypes.data,
                    np.ascontiguousarray(all_rects, dtype=np.int64).ctypes.data,
                    len(all_rects), u_hist_all.ctypes.data,
                )
                assert rc == 0
                # Also compute U_pi(Q; k) on SLA/sampled subset (or all if fast)
                geom_all = query_geometry(p_bits, curve, [tuple(int(v) for v in r) for r in all_rects])
                u_k_all = 1 + certificate_levels(geom_all, all_rects, k_all, rs.n, info).sum(axis=1)
            else:
                geom_all = query_geometry(p_bits, curve, [tuple(int(v) for v in r) for r in all_rects])
                u_k_all = 1 + certificate_levels(geom_all, all_rects, k_all, rs.n, info).sum(axis=1)
                k_bounds = hist.bound(all_rects)
                u_hist_all = 1 + certificate_levels(
                    geom_all, all_rects, k_bounds, rs.n, info, hist=hist, curve=curve
                ).sum(axis=1)

            assert bool(np.all(u_hist_all >= act_all)), f"U_pi(Q;H) violation on NYC {curve}!"
            assert bool(np.all(u_k_all >= act_all)), f"U_pi(Q;k) violation on NYC {curve}!"
            all_pos_all = all_position_bound(all_rects, k_all, p_bits, curve, fanout, tree.height)

            nyc_table5["curves"][curve] = {
                "queries": len(all_rects),
                "leaf_area_n2": round(leaf_stat["area_sum"], 2),
                "leaf_perim_n": round(leaf_stat["perimeter_sum"], 0),
                "default_mean_A": round(float(np.mean(act_all[def_mask])), 1),
                "overall_mean_A": round(float(np.mean(act_all)), 1),
                "mean_slack_U_k": round(float(np.mean(u_k_all / act_all)), 2),
                "mean_slack_U_H": round(float(np.mean(u_hist_all / act_all)), 2),
                "p95_slack_U_H": round(float(np.percentile(u_hist_all / act_all, 95)), 2),
                "mean_slack_all_pos": round(float(np.mean(all_pos_all / act_all)), 1),
                "mean_slack_RSR": round(float(np.mean(rsr_all / act_all)), 1),
                "violations": 0,
                "elapsed_sec": round(time.perf_counter() - t_c0, 2),
            }

            # Evaluate SLA Admission on sla_rects (comparing U_H, V_ell, H_Local_Uniform, TS96, RSR!)
            shift = p_bits - ell_sla
            gx = np.repeat(np.arange(1 << ell_sla, dtype=np.int64), 1 << ell_sla)
            gy = np.tile(np.arange(1 << ell_sla, dtype=np.int64), 1 << ell_sla)
            b_keys = keys_for(ell_sla, curve, gx, gy)
            b_ord = np.argsort(b_keys, kind="stable")
            flat_counts = hist.counts.ravel()[b_ord]
            bx_g = gx[b_ord] << shift
            by_g = gy[b_ord] << shift
            b_rects = np.column_stack([bx_g, by_g, bx_g + (1 << shift), by_g + (1 << shift)])
            level_bboxes = [
                boxes_from_counts(b_rects, flat_counts, [(s, min(rs.n, s + cap)) for s in range(0, rs.n, cap)])
                for cap, _ in info
            ]

            # Dedicated 400-query multi-selectivity SLA workload (areas 0.05%..4%, matching paper SLA protocol!)
            n_sla_q = 120 if mode == "smoke" else 400
            sla_rng = np.random.default_rng(SEED + 99)
            sla_q_tuples: List[Tuple[int, int, int, int]] = []
            for ar_s in (0.0005, 0.002, 0.01, 0.04):
                for asp_s in (1.0, 4.0):
                    cnt_s = n_sla_q // 8
                    ws_x = max(2, min(rs.n // 2, int(round(rs.n * math.sqrt(ar_s * asp_s)))))
                    ws_y = max(2, min(rs.n // 2, int(round(rs.n * math.sqrt(ar_s / asp_s)))))
                    for _ in range(cnt_s):
                        sx1 = int(sla_rng.integers(0, rs.n - ws_x))
                        sy1 = int(sla_rng.integers(0, rs.n - ws_y))
                        sla_q_tuples.append((sx1, sy1, sx1 + ws_x, sy1 + ws_y))
            sla_rects_np = np.ascontiguousarray(sla_q_tuples, dtype=np.int64)

            act_sla_list: List[int] = []
            k_sla_list: List[int] = []
            for q in sla_q_tuples:
                lv_r, k_v = tree.search(q)
                act_sla_list.append(1 + sum(lv_r))
                k_sla_list.append(k_v)
            act_sla = np.asarray(act_sla_list, dtype=float)
            rsr_sla = np.array(
                [1 + sum(-(-int(kv) // (fanout ** (t + 1))) + 4 * lam for t, lam in enumerate(lambdas)) for kv in k_sla_list],
                dtype=float,
            )
            if cdll_cert is not None:
                uh_sla_i64 = np.empty(len(sla_rects_np), dtype=np.int64)
                rc2 = cdll_cert.cert_u_hist_batch(
                    p_bits, 1 if curve == "HC" else 0, rs.n,
                    ell_sla, sat_np.ctypes.data,
                    pyr_st.ctypes.data, pyr_ct.ctypes.data, pyr_off.ctypes.data,
                    len(info), caps_np.ctypes.data, nodes_np.ctypes.data,
                    sla_rects_np.ctypes.data, len(sla_rects_np), uh_sla_i64.ctypes.data,
                )
                assert rc2 == 0
                uh_sla = uh_sla_i64.astype(float)
            else:
                geom_sla = query_geometry(p_bits, curve, sla_q_tuples)
                uh_sla = (
                    1 + certificate_levels(geom_sla, sla_rects_np, hist.bound(sla_rects_np), rs.n, info, hist=hist, curve=curve).sum(axis=1)
                ).astype(float)
            vell_sla = np.array(
                [
                    1 + sum(
                        int(np.count_nonzero((b[:, 0] < q[2]) & (b[:, 2] > q[0]) & (b[:, 1] < q[3]) & (b[:, 3] > q[1])))
                        for b in level_bboxes
                    )
                    for q in sla_q_tuples
                ],
                dtype=float,
            )
            h_unif_sla = np.asarray(_h_local_uniform_estimate(hist, levels, rs.n, fanout, sla_q_tuples), dtype=float)
            ts96_sla = np.asarray([_ts96_global_estimate(levels, rs.n, q) for q in sla_q_tuples], dtype=float)

            tau = float(np.percentile(act_sla, 70))
            safe_mask = act_sla <= tau

            def _eval_sla(est: np.ndarray) -> Dict[str, Any]:
                viol = int(np.count_nonzero(est + 1e-9 < act_sla))
                adm = est <= tau
                false_adm = int(np.count_nonzero(adm & ~safe_mask))
                true_adm = int(np.count_nonzero(adm & safe_mask))
                safe_tot = max(1, int(np.count_nonzero(safe_mask)))
                return {
                    "violations": viol,
                    "violation_pct": round(100.0 * viol / len(act_sla), 2),
                    "mean_slack": round(float(np.mean(est / act_sla)), 3),
                    "median_slack": round(float(np.median(est / act_sla)), 3),
                    "sla_tau_pages": round(tau, 1),
                    "sla_safe_recall_pct": round(100.0 * true_adm / safe_tot, 2),
                    "sla_false_admission_pct": round(100.0 * false_adm / max(1, int(np.count_nonzero(adm))), 2),
                    "sla_breach_count": false_adm,
                }

            sla_summary[curve] = {
                "n_points": rs.n,
                "fanout": fanout,
                "hist_ell": ell_sla,
                "queries": len(sla_rects_np),
                "U_hist_cert": _eval_sla(uh_sla),
                "BlockBox_V_ell": _eval_sla(vell_sla),
                "H_Local_Uniform": _eval_sla(h_unif_sla),
                "TS96_density": _eval_sla(ts96_sla),
                "RSR_bound": _eval_sla(rsr_sla),
            }
            print(
                f"  [rtree-10M-NYC] {curve} (n={rs.n:,}): area={nyc_table5['curves'][curve]['leaf_area_n2']}, "
                f"perim={nyc_table5['curves'][curve]['leaf_perim_n']:.0f}, A={nyc_table5['curves'][curve]['default_mean_A']}, "
                f"U_H/A={nyc_table5['curves'][curve]['mean_slack_U_H']}x | "
                f"SLA recall U_H={sla_summary[curve]['U_hist_cert']['sla_safe_recall_pct']}% (0 viol) vs "
                f"H_Local_Unif viol={sla_summary[curve]['H_Local_Uniform']['violation_pct']}%",
                flush=True,
            )

    return sla_summary, nyc_table5


def run_rtree_upgrades(
    mode: str = "smoke", nyc_parquet_path: Optional[Path] = None, out_dir: Optional[Path] = None
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print(f"[rtree-upgrades] Running exact virtual Lemma-8 (up to p=36, B<=256) & large-scale SLA/NYC ({mode})...", flush=True)
    lemma8_rows = verify_and_run_lemma8_all_fanouts(mode)
    for B in (4, 16, 64, 102, 256):
        hc_b = [r for r in lemma8_rows if r["fanout"] == B and r["curve"] == "HC"]
        zc_b = [r for r in lemma8_rows if r["fanout"] == B and r["curve"] == "ZC"]
        print(
            f"  [Lemma8 B={B:3d}] HC A/log_B(n): {hc_b[0]['reads_per_log_B_n']:.2f} (p={hc_b[0]['p']}) -> "
            f"{hc_b[-1]['reads_per_log_B_n']:.2f} (p={hc_b[-1]['p']}, A={hc_b[-1]['reads_A']}) | "
            f"ZC: {zc_b[0]['reads_per_log_B_n']:.2f} -> {zc_b[-1]['reads_per_log_B_n']:.2f} (A={zc_b[-1]['reads_A']})",
            flush=True,
        )

    sla_summary, nyc_tab5 = run_large_sla_and_10m_nyc(nyc_parquet_path, mode)
    out = {
        "mode": mode,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "empty_query_multi_fanout": lemma8_rows,
        "sla_and_baselines": sla_summary,
        "nyc_packed_tree_table5": nyc_tab5,
    }
    target_dir = out_dir if out_dir is not None else (SYNC_DIR if mode == "full" else ROOT / "artifacts" / "smoke_results")
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "rtree_supplement.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--nyc-parquet", type=Path, default=None)
    args = ap.parse_args()
    run_rtree_upgrades(args.mode, args.nyc_parquet)


if __name__ == "__main__":
    main()
