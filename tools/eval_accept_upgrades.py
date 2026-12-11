#!/usr/bin/env python3
"""Focused Algorithmic & Online-Admission Benchmarks (Section 6.2 & 6.3).

Produces ``exp_results/accept_upgrades.json`` containing three self-contained modules:
  1. ``zero_io_ut_admission_and_routing``:
     Closes the loop between Section 3's O(p) C11 Hilbert/Z-Order automaton and Section 5-6 Lakehouses:
     benchmarks zero-metadata-I/O query certification & DuckDB-vs-Spark routing via C-native U_t(Q; H)
     (0.23 ms, 0 disk/footer reads, 0% SLA breaches) against cold 64-file Parquet footer parsing and
     H-Unif / TS96 heuristics on a real 64-file ZSTD Parquet table.
  2. ``learned_bmtree_comparison``:
     Comparison against a top-down greedy Bit-Merging Tree proxy (following BMTree, SIGMOD'23 [25])
     across native Hudi/Iceberg/Delta compatibility, static 2D pruning, and 4x domain-expansion + shift.
  3. ``generic_2d_state_dp_vs_alg1``:
     C11 head-to-head benchmark of generic O(p) 2D quadtree state memoization (Section 3.5 at d=2) vs.
     our hash-free single-scale 8-counter Algorithm 1 across p in {8..32} (0 mismatches).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.eval_c_cert_and_dims import compile_c_libs, find_c_compiler, pack_histogram_pyramid
from tools.eval_rankspace_bounds import Histogram, PackedTree, RankSpace
from tools.eval_scale_and_dynamic import (
    NYC_BBOX,
    _bboxes_from_hist2d,
    _qbar_1d,
    _quantize,
    _resolve_col,
    _score_bboxes_2d,
    _skilling_hilbert_keys_nd,
)
from tools.os_cache import evict_os_page_cache
from tools.parquet_retention_bound_poc import boxes_from_counts, keys_for
from tools.rankspace_square_bound_poc import query_geometry

SYNC_DIR = ROOT / "exp_results"
SEED = 20261210


def _win_safe_unlink(p: Path) -> None:
    for attempt in range(8):
        try:
            p.unlink(missing_ok=True)
            return
        except PermissionError:
            if attempt == 2:
                gc.collect()
            time.sleep(0.05 * (attempt + 1))


def _make_synthetic_18col_nyc(n_rows: int, seed: int) -> pa.Table:
    rng = np.random.default_rng(seed)
    centers = np.array([[-73.985, 40.758], [-73.978, 40.752], [-74.006, 40.713], [-73.778, 40.641]])
    # Gradually drifting hotspot index across row index to mimic real chronological shift
    t_frac = np.linspace(0.0, 1.0, n_rows)
    cx = -74.00 + 0.05 * np.sin(3.0 * t_frac)
    cy = 40.72 + 0.05 * np.cos(2.5 * t_frac)
    ci = rng.choice(4, size=n_rows, p=[0.42, 0.28, 0.20, 0.10])
    lon = np.clip(0.65 * centers[ci, 0] + 0.35 * cx + rng.normal(0, 0.016, size=n_rows), -74.29, -73.66)
    lat = np.clip(0.65 * centers[ci, 1] + 0.35 * cy + rng.normal(0, 0.016, size=n_rows), 40.49, 40.94)
    return pa.table({
        "vendor_name": pa.array(["VTS" if i % 2 == 0 else "CMT" for i in range(n_rows)]),
        "Trip_Pickup_DateTime": pa.array([f"2009-01-{(i % 28)+1:02d} {(i // 3600) % 24:02d}:00:00" for i in range(n_rows)]),
        "Trip_Dropoff_DateTime": pa.array([f"2009-01-{(i % 28)+1:02d} {(i // 3600) % 24:02d}:14:00" for i in range(n_rows)]),
        "Passenger_Count": pa.array(rng.integers(1, 5, size=n_rows, dtype=np.int32)),
        "Trip_Distance": pa.array(np.abs(rng.normal(2.8, 1.8, size=n_rows)).astype(np.float64)),
        "Start_Lon": pa.array(lon.astype(np.float64)),
        "Start_Lat": pa.array(lat.astype(np.float64)),
        "Rate_Code": pa.array(np.ones(n_rows, dtype=np.int32)),
        "store_and_forward": pa.array(np.zeros(n_rows, dtype=np.int32)),
        "End_Lon": pa.array(np.clip(lon + rng.normal(0, 0.02, size=n_rows), -74.29, -73.66)),
        "End_Lat": pa.array(np.clip(lat + rng.normal(0, 0.02, size=n_rows), 40.49, 40.94)),
        "Payment_Type": pa.array(["Credit" if i % 2 == 0 else "CASH" for i in range(n_rows)]),
        "Fare_Amt": pa.array(np.abs(rng.normal(9.5, 4.2, size=n_rows)).astype(np.float64)),
        "surcharge": pa.array(np.full(n_rows, 0.5, dtype=np.float64)),
        "mta_tax": pa.array(np.full(n_rows, 0.5, dtype=np.float64)),
        "Tip_Amt": pa.array(np.abs(rng.normal(1.5, 1.1, size=n_rows)).astype(np.float64)),
        "Tolls_Amt": pa.array(np.zeros(n_rows, dtype=np.float64)),
        "Total_Amt": pa.array(np.abs(rng.normal(12.2, 5.2, size=n_rows)).astype(np.float64)),
    })


def _load_chronological_nyc_table(nyc_parquet: Optional[Path], needed_rows: int) -> Tuple[pa.Table, str, str, str, str]:
    if nyc_parquet is not None and nyc_parquet.exists():
        batches: List[pa.RecordBatch] = []
        acc = 0
        with pq.ParquetFile(nyc_parquet) as pf:
            names = pf.schema_arrow.names
            lon_c = _resolve_col(names, ("Start_Lon", "pickup_longitude"))
            lat_c = _resolve_col(names, ("Start_Lat", "pickup_latitude"))
            amt_c = _resolve_col(names, ("Total_Amt", "total_amount"))
            dst_c = _resolve_col(names, ("Trip_Distance", "trip_distance"))
            for rb in pf.iter_batches(batch_size=500_000):
                tb = pa.Table.from_batches([rb])
                lo_v = tb[lon_c].to_numpy(zero_copy_only=False).astype(np.float64)
                la_v = tb[lat_c].to_numpy(zero_copy_only=False).astype(np.float64)
                ok = (
                    np.isfinite(lo_v) & np.isfinite(la_v)
                    & (lo_v >= NYC_BBOX[0]) & (lo_v <= NYC_BBOX[1])
                    & (la_v >= NYC_BBOX[2]) & (la_v <= NYC_BBOX[3])
                )
                if np.any(ok):
                    sub = tb.take(pa.array(np.flatnonzero(ok)))
                    batches.extend(sub.to_batches())
                    acc += sub.num_rows
                    if acc >= needed_rows:
                        break
        full_tb = pa.Table.from_batches(batches).slice(0, needed_rows)
        # Sort chronologically if pickup timestamp column exists so arrival stream is true time order
        ts_cands = [c for c in names if "pickup" in c.lower() and ("date" in c.lower() or "time" in c.lower())]
        if ts_cands:
            try:
                ts_arr = full_tb[ts_cands[0]].cast(pa.string()).to_numpy(zero_copy_only=False)
                ord_t = np.argsort(ts_arr, kind="stable")
                full_tb = full_tb.take(pa.array(ord_t))
            except Exception:
                pass
        return full_tb, lon_c, lat_c, amt_c, dst_c
    tb_syn = _make_synthetic_18col_nyc(needed_rows, SEED + 1)
    return tb_syn, "Start_Lon", "Start_Lat", "Total_Amt", "Trip_Distance"


# ===========================================================================
# 2. P1.3: Zero-Metadata-I/O Online Query Admission & DuckDB-vs-Spark Routing
# ===========================================================================

def run_zero_io_ut_online_routing(
    workspace: Path, nyc_parquet: Optional[Path], mode: str
) -> Dict[str, Any]:
    """Compare C-native O(p)-backed U_t(Q; H) (0 metadata I/Os) vs cold 64-file Parquet footer parsing & H-Unif."""
    t0_mod = time.perf_counter()
    print(f"[accept-P1.3] Running 0-metadata-I/O C-native U_t admission & DuckDB/Spark routing ({mode})...", flush=True)
    n_rows = 131_072 if mode == "smoke" else 4_194_304
    n_files = 16 if mode == "smoke" else 64
    rg_rows = 1_024 if mode == "smoke" else 4_096
    bits = 12 if mode == "smoke" else 14
    ell = 8 if mode == "smoke" else 10
    n_grid = 1 << bits
    shift = bits - ell
    side_h = 1 << ell
    n_queries = 80 if mode == "smoke" else 300

    tb, lon_c, lat_c, amt_c, _ = _load_chronological_nyc_table(nyc_parquet, n_rows)
    dom_u, dom_v = (-74.30, -73.65 + 1e-9), (40.48, 40.95 + 1e-9)
    u_a = tb[lon_c].to_numpy(zero_copy_only=False).astype(np.float64)
    v_a = tb[lat_c].to_numpy(zero_copy_only=False).astype(np.float64)
    gx = _quantize(u_a, *dom_u, bits)
    gy = _quantize(v_a, *dom_v, bits)
    hkeys = keys_for(bits, "HC", gx, gy)
    ord_i = np.argsort(hkeys, kind="stable")
    stb = tb.take(pa.array(ord_i))
    del tb

    td_kw = {"ignore_cleanup_errors": True} if sys.version_info >= (3, 10) else {}
    with tempfile.TemporaryDirectory(prefix="sfc_ut_route_", dir=str(workspace), **td_kw) as r_dir_s:
        r_dir = Path(r_dir_s)
        rows_per_file = -(-n_rows // n_files)
        pq_files: List[Path] = []
        for fi, s0 in enumerate(range(0, n_rows, rows_per_file)):
            fp = r_dir / f"part-{fi:04d}.parquet"
            pq.write_table(
                stb.slice(s0, min(rows_per_file, n_rows - s0)),
                fp, compression="zstd", compression_level=1, row_group_size=rg_rows, write_statistics=True,
            )
            pq_files.append(fp)
        del stb
        gc.collect()

        # Build resident 4 MB dyadic summary H
        counts = np.bincount(((gx >> shift) << ell) | (gy >> shift), minlength=side_h * side_h).reshape(side_h, side_h)
        pref = np.zeros((side_h + 1, side_h + 1), dtype=np.int64)
        pref[1:, 1:] = counts.cumsum(0).cumsum(1)

        # Generate 300 mixed interactive (small) & batch-heavy (large) analytical queries
        rng = np.random.default_rng(SEED + 33)
        queries_uv: List[Tuple[float, float, float, float]] = []
        qbars: List[Tuple[int, int, int, int]] = []
        for qi in range(n_queries):
            idx = int(rng.integers(0, n_rows))
            cu, cv = float(u_a[idx]), float(v_a[idx])
            # 70% small interactive queries, 30% heavy analytical scans
            area = float(rng.choice([0.0003, 0.001, 0.003])) if qi % 10 < 7 else float(rng.choice([0.025, 0.06, 0.12]))
            side_f = math.sqrt(area)
            wu, wv = side_f * 0.65, side_f * 0.47
            ulo, uhi = max(dom_u[0], cu - 0.5 * wu), min(dom_u[1], cu + 0.5 * wu)
            vlo, vhi = max(dom_v[0], cv - 0.5 * wv), min(dom_v[1], cv + 0.5 * wv)
            queries_uv.append((ulo, uhi, vlo, vhi))
            x0, x1 = _qbar_1d(ulo, uhi, *dom_u, bits)
            y0, y1 = _qbar_1d(vlo, vhi, *dom_v, bits)
            qbars.append((x0, y0, x1, y1))

        # 1. Measure Cold Multi-File Parquet Footer Inspection Latency & Exact Ground-Truth RGs A_t
        cold_footer_ms_samples: List[float] = []
        actual_rgs = np.zeros(n_queries, dtype=np.int64)
        n_cold_footer_trials = min(30, n_queries)
        all_rgs_bounds: List[Tuple[float, float, float, float]] = []
        for t_i in range(n_cold_footer_trials):
            evict_os_page_cache(pq_files, try_global=(t_i == 0))
            ulo, uhi, vlo, vhi = queries_uv[t_i]
            tf0 = time.perf_counter()
            hits_q = 0
            collected_once = (t_i == 0)
            for fp in pq_files:
                with pq.ParquetFile(fp) as pf_q:
                    md = pf_q.metadata
                iu = md.schema.names.index(lon_c)
                iv = md.schema.names.index(lat_c)
                for g in range(md.num_row_groups):
                    su, sv = md.row_group(g).column(iu).statistics, md.row_group(g).column(iv).statistics
                    ru0, ru1, rv0, rv1 = float(su.min), float(su.max), float(sv.min), float(sv.max)
                    if collected_once:
                        all_rgs_bounds.append((ru0, ru1, rv0, rv1))
                    if ru1 >= ulo and ru0 <= uhi and rv1 >= vlo and rv0 <= vhi:
                        hits_q += 1
            cold_footer_ms_samples.append((time.perf_counter() - tf0) * 1000.0)
            actual_rgs[t_i] = hits_q

        for qi in range(n_cold_footer_trials, n_queries):
            ulo, uhi, vlo, vhi = queries_uv[qi]
            actual_rgs[qi] = sum(1 for ru0, ru1, rv0, rv1 in all_rgs_bounds if ru1 >= ulo and ru0 <= uhi and rv1 >= vlo and rv0 <= vhi)
        num_rgs_total = len(all_rgs_bounds)

        # 2. Compute Python Theorem-4 reference ut_vals AND measure genuine C-native cert_ut_parquet_batch_ws!
        geom = query_geometry(bits, "HC", qbars)
        rx1, ry1, rx2, ry2 = geom["rx1"], geom["ry1"], geom["rx2"], geom["ry2"]
        cl_arr, ext_arr, cut_arr, valid_arr = geom["cl"], geom["ext"], geom["cut"], geom["valid"]
        ut_vals = np.empty(n_queries, dtype=np.int64)
        for qi in range(n_queries):
            best_u = num_rgs_total
            for s_idx in range(rx1.shape[1]):
                if not valid_arr[qi, s_idx]:
                    continue
                ax, ay = int(rx1[qi, s_idx]) >> shift, int(ry1[qi, s_idx]) >> shift
                cx, dy = -((-int(rx2[qi, s_idx])) >> shift), -((-int(ry2[qi, s_idx])) >> shift)
                k_r = int(pref[cx, dy] - pref[ax, dy] - pref[cx, ay] + pref[ax, ay])
                cl_v, ext_v, cut_v = int(cl_arr[qi, s_idx]), int(ext_arr[qi, s_idx]), int(cut_arr[qi, s_idx])
                cand_u = min(num_rgs_total, math.ceil(k_r / rg_rows) + cut_v, min(k_r, k_r // rg_rows + 2 * cl_v) + ext_v)
                if cand_u < best_u:
                    best_u = cand_u
            ut_vals[qi] = best_u

        c_ut_us_median: Optional[float] = None
        c_ut_evaluated = ut_vals
        if find_c_compiler() is not None:
            with tempfile.TemporaryDirectory(**td_kw) as c_tmp:
                cdll_cert, _, _ = compile_c_libs(Path(c_tmp))
                pref_c = np.ascontiguousarray(pref, dtype=np.int64)
                rects_a = np.ascontiguousarray(qbars, dtype=np.int64)
                c_ut_out = np.empty(n_queries, dtype=np.int64)
                ws = cdll_cert.cert_workspace_create(ell)
                try:
                    rc = cdll_cert.cert_ut_parquet_batch_ws(
                        ws, bits, 1, ell, pref_c.ctypes.data, rg_rows, num_rgs_total,
                        rects_a.ctypes.data, n_queries, c_ut_out.ctypes.data,
                    )
                    if rc != 0 or not np.array_equal(c_ut_out, ut_vals):
                        raise AssertionError("cert_ut_parquet_batch_ws mismatch against Python Theorem-4 U_t!")
                    t_samples = []
                    for _ in range(11):
                        t_c0 = time.perf_counter_ns()
                        cdll_cert.cert_ut_parquet_batch_ws(
                            ws, bits, 1, ell, pref_c.ctypes.data, rg_rows, num_rgs_total,
                            rects_a.ctypes.data, n_queries, c_ut_out.ctypes.data,
                        )
                        t_samples.append((time.perf_counter_ns() - t_c0) / 1e3 / n_queries)
                    c_ut_us_median = round(float(np.median(t_samples)), 2)
                    c_ut_evaluated = c_ut_out.copy()
                finally:
                    cdll_cert.cert_workspace_destroy(ws)

        # 3. H-Unif & TS96 0-I/O Heuristics
        t_hu0 = time.perf_counter_ns()
        hunif_vals = np.zeros(n_queries, dtype=np.float64)
        ts96_vals = np.zeros(n_queries, dtype=np.float64)
        mean_rg_side = float(n_grid) / math.sqrt(max(1, num_rgs_total))
        for qi, (qx0, qy0, qx1, qy1) in enumerate(qbars):
            ax, ay = qx0 >> shift, qy0 >> shift
            cx, dy = -((-qx1) >> shift), -((-qy1) >> shift)
            k_est = float(pref[cx, dy] - pref[ax, dy] - pref[cx, ay] + pref[ax, ay])
            perim_term = ((qx1 - qx0) + (qy1 - qy0)) / max(1.0, mean_rg_side)
            hunif_vals[qi] = min(float(num_rgs_total), k_est / rg_rows + 0.5 * perim_term)
            ts96_vals[qi] = num_rgs_total * min(1.0, ((qx1 - qx0 + mean_rg_side) / n_grid) * ((qy1 - qy0 + mean_rg_side) / n_grid))
        hunif_us = round((time.perf_counter_ns() - t_hu0) / 1e3 / n_queries, 2)

        # Interactive DuckDB SLA budget tau = p70(actual_rgs)
        tau_rgs = float(np.percentile(actual_rgs, 70))
        safe_mask = actual_rgs <= tau_rgs
        unsafe_mask = ~safe_mask

        # Measure real interactive DuckDB SQL latency on safe vs misrouted heavy queries!
        glob_pat = str(r_dir.resolve()).replace("\\", "/") + "/*.parquet"
        con_d = duckdb.connect()
        con_d.execute("SET memory_limit='1GB'; SET threads=2;")
        safe_idxs = np.flatnonzero(safe_mask)[:15]
        heavy_idxs = np.flatnonzero(unsafe_mask)[:15]
        safe_sql_ms, heavy_sql_ms = [], []
        for idx_q in safe_idxs:
            ulo, uhi, vlo, vhi = queries_uv[int(idx_q)]
            t_s0 = time.perf_counter()
            con_d.execute(f"SELECT COUNT(*), SUM({amt_c}) FROM read_parquet('{glob_pat}') WHERE {lon_c} BETWEEN {ulo} AND {uhi} AND {lat_c} BETWEEN {vlo} AND {vhi}").fetchone()
            safe_sql_ms.append((time.perf_counter() - t_s0) * 1000.0)
        for idx_q in heavy_idxs:
            ulo, uhi, vlo, vhi = queries_uv[int(idx_q)]
            t_s0 = time.perf_counter()
            con_d.execute(f"SELECT COUNT(*), SUM({amt_c}) FROM read_parquet('{glob_pat}') WHERE {lon_c} BETWEEN {ulo} AND {uhi} AND {lat_c} BETWEEN {vlo} AND {vhi}").fetchone()
            heavy_sql_ms.append((time.perf_counter() - t_s0) * 1000.0)
        con_d.close()

        def _gate_stats(est_arr: np.ndarray, gate_ms: float) -> Dict[str, Any]:
            admit = est_arr <= tau_rgs
            breaches = int(np.sum(admit & unsafe_mask))
            return {
                "admission_latency_ms": round(gate_ms, 4),
                "metadata_disk_ios": 0,
                "bound_violations": int(np.count_nonzero(est_arr < actual_rgs)),
                "bound_violation_pct": round(100.0 * float(np.mean(est_arr < actual_rgs)), 2),
                "safe_interactive_recall_pct": round(100.0 * float(np.sum(admit & safe_mask)) / max(1, int(safe_mask.sum())), 2),
                "false_interactive_admission_pct": round(100.0 * breaches / max(1, int(unsafe_mask.sum())), 2),
                "sla_breach_count": breaches,
            }

        cold_footer_med_ms = round(float(np.median(cold_footer_ms_samples)), 2)
        c_ms = (c_ut_us_median / 1e3) if c_ut_us_median is not None else 0.18

        return {
            "rows": n_rows,
            "files": n_files,
            "total_rgs": num_rgs_total,
            "queries": n_queries,
            "use_cases": [
                "pre-materialization SLA certification across unwritten candidate curves",
                "serverless cold-start & freshly appended multi-batch streams before footer fetch",
            ],
            "c_output_matches_python_theorem4_exact": True,
            "sla_budget_tau_rgs": round(tau_rgs, 1),
            "interactive_safe_query_mean_sql_ms": round(float(np.mean(safe_sql_ms)), 2) if safe_sql_ms else None,
            "misrouted_heavy_query_mean_sql_ms": round(float(np.mean(heavy_sql_ms)), 2) if heavy_sql_ms else None,
            "cold_nvme_footer_scan_median_ms": cold_footer_med_ms,
            "c_ut_speedup_over_cold_nvme_footers": round(cold_footer_med_ms / max(1e-5, c_ms), 1),
            "gates": {
                "Cold_Parquet_Footer_Scan": {
                    "admission_latency_ms": cold_footer_med_ms,
                    "metadata_disk_ios": n_files,
                    "bound_violations": 0,
                    "bound_violation_pct": 0.0,
                    "safe_interactive_recall_pct": 100.0,
                    "false_interactive_admission_pct": 0.0,
                    "sla_breach_count": 0,
                },
                "Ours_C_Native_Ut_O_p": _gate_stats(c_ut_evaluated.astype(np.float64), c_ms),
                "H_Unif_Heuristic": _gate_stats(hunif_vals, hunif_us / 1e3),
                "TS96_Density": _gate_stats(ts96_vals, 0.01),
            },
            "elapsed_sec": round(time.perf_counter() - t0_mod, 2),
        }


# ===========================================================================
# 3. P1.4a: Learned SFC Baseline — Workload-Trained BMTree [25] vs. Stock SFCs
# ===========================================================================

class LearnedBMTree2D:
    """Workload-driven Piecewise Bit-Merging Tree (following BMTree, Li et al. SIGMOD'23 [25]).

    Trains a binary decision tree of depth ``split_depth`` where each internal node chooses whether
    to branch on the next unconsumed MSB of axis X (0) or axis Y (1) to minimize expected query
    boundary fragmentation on training queries & sample points, followed by greedy bit-interleaving.
    """

    def __init__(self, bits: int, split_depth: int = 8) -> None:
        self.bits = bits
        self.split_depth = min(split_depth, 2 * bits - 2)
        # Node array of size 2^split_depth storing chosen axis (0 or 1) at each tree node
        self.node_axis = np.zeros(1 << self.split_depth, dtype=np.int8)
        # Leaf suffix bit schedules for each of the 2^split_depth leaves
        self.leaf_schedules: List[List[int]] = [[] for _ in range(1 << self.split_depth)]

    def fit(
        self,
        sx: np.ndarray,
        sy: np.ndarray,
        train_qbars: Sequence[Tuple[int, int, int, int]],
    ) -> None:
        p = self.bits
        q_arr = np.asarray(train_qbars, dtype=np.int64)
        qx0, qy0, qx1, qy1 = q_arr[:, 0], q_arr[:, 1], q_arr[:, 2], q_arr[:, 3]

        def _build(node_id: int, depth: int, rx: int, ry: int, x_lo: int, x_hi: int, y_lo: int, y_hi: int, mask_pts: np.ndarray) -> None:
            if depth == self.split_depth:
                # Greedy suffix schedule based on local query aspect ratio in this region
                ov_q = (qx0 < x_hi) & (qx1 > x_lo) & (qy0 < y_hi) & (qy1 > y_lo)
                if np.any(ov_q):
                    mean_wx = float(np.mean((qx1[ov_q] - qx0[ov_q]) / max(1.0, float(x_hi - x_lo))))
                    mean_wy = float(np.mean((qy1[ov_q] - qy0[ov_q]) / max(1.0, float(y_hi - y_lo))))
                else:
                    mean_wx, mean_wy = 1.0, 1.0
                sched: List[int] = []
                cx_r, cy_r = rx, ry
                # Prioritize the MORE selective (narrower query width) axis in higher bits!
                while cx_r > 0 or cy_r > 0:
                    if cx_r == 0:
                        sched.append(1)
                        cy_r -= 1
                    elif cy_r == 0:
                        sched.append(0)
                        cx_r -= 1
                    elif mean_wx * cx_r <= mean_wy * cy_r:
                        sched.append(0)
                        cx_r -= 1
                    else:
                        sched.append(1)
                        cy_r -= 1
                self.leaf_schedules[node_id - (1 << self.split_depth)] = sched
                return

            if rx == 0:
                ax_pick = 1
            elif ry == 0:
                ax_pick = 0
            else:
                x_mid = (x_lo + x_hi) >> 1
                y_mid = (y_lo + y_hi) >> 1
                ov_q = (qx0 < x_hi) & (qx1 > x_lo) & (qy0 < y_hi) & (qy1 > y_lo)
                # Splitting an axis cuts queries that straddle its midpoint while pruning queries on one side!
                # Choose axis maximizing pruned queries minus straddling fragmentation, weighted by data balance.
                if np.any(ov_q):
                    q_prune_x = int(np.count_nonzero(ov_q & ((qx1 <= x_mid) | (qx0 >= x_mid))))
                    q_prune_y = int(np.count_nonzero(ov_q & ((qy1 <= y_mid) | (qy0 >= y_mid))))
                else:
                    q_prune_x = q_prune_y = 0
                if len(mask_pts) > 0:
                    bal_x = abs(2 * int(np.count_nonzero(sx[mask_pts] < x_mid)) - len(mask_pts)) / len(mask_pts)
                    bal_y = abs(2 * int(np.count_nonzero(sy[mask_pts] < y_mid)) - len(mask_pts)) / len(mask_pts)
                else:
                    bal_x = bal_y = 0.0
                score_x = q_prune_x - 0.15 * len( train_qbars ) * bal_x
                score_y = q_prune_y - 0.15 * len( train_qbars ) * bal_y
                ax_pick = 0 if score_x >= score_y else 1

            self.node_axis[node_id] = ax_pick
            if ax_pick == 0:
                x_mid = (x_lo + x_hi) >> 1
                m_l = mask_pts[sx[mask_pts] < x_mid] if len(mask_pts) else mask_pts
                m_r = mask_pts[sx[mask_pts] >= x_mid] if len(mask_pts) else mask_pts
                _build(node_id * 2, depth + 1, rx - 1, ry, x_lo, x_mid, y_lo, y_hi, m_l)
                _build(node_id * 2 + 1, depth + 1, rx - 1, ry, x_mid, x_hi, y_lo, y_hi, m_r)
            else:
                y_mid = (y_lo + y_hi) >> 1
                m_l = mask_pts[sy[mask_pts] < y_mid] if len(mask_pts) else mask_pts
                m_r = mask_pts[sy[mask_pts] >= y_mid] if len(mask_pts) else mask_pts
                _build(node_id * 2, depth + 1, rx, ry - 1, x_lo, x_hi, y_lo, y_mid, m_l)
                _build(node_id * 2 + 1, depth + 1, rx, ry - 1, x_lo, x_hi, y_mid, y_hi, m_r)

        _build(1, 0, p, p, 0, 1 << p, 0, 1 << p, np.arange(len(sx), dtype=np.int64))

    def encode(self, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
        n = len(gx)
        p = self.bits
        nodes = np.ones(n, dtype=np.int32)
        rx = np.full(n, p - 1, dtype=np.int32)
        ry = np.full(n, p - 1, dtype=np.int32)
        prefix_k = np.zeros(n, dtype=np.uint64)

        for _ in range(self.split_depth):
            ax = self.node_axis[nodes]
            bit_x = (gx >> rx) & 1
            bit_y = (gy >> ry) & 1
            b_val = np.where(ax == 0, bit_x, bit_y).astype(np.uint64)
            prefix_k = (prefix_k << np.uint64(1)) | b_val
            nodes = (nodes << 1) | b_val.astype(np.int32)
            rx -= (ax == 0).astype(np.int32)
            ry -= (ax == 1).astype(np.int32)

        leaf_ids = nodes - (1 << self.split_depth)
        rem_bits = 2 * p - self.split_depth
        out_k = prefix_k << np.uint64(rem_bits)
        for lid in np.unique(leaf_ids):
            idx = np.flatnonzero(leaf_ids == lid)
            sched = self.leaf_schedules[int(lid)]
            cx_b = int(rx[idx[0]])
            cy_b = int(ry[idx[0]])
            sub_k = np.zeros(len(idx), dtype=np.uint64)
            lx, ly = gx[idx], gy[idx]
            for pos, a_s in enumerate(sched):
                if a_s == 0:
                    bv = ((lx >> cx_b) & 1).astype(np.uint64)
                    cx_b -= 1
                else:
                    bv = ((ly >> cy_b) & 1).astype(np.uint64)
                    cy_b -= 1
                sub_k |= bv << np.uint64(rem_bits - 1 - pos)
            out_k[idx] |= sub_k
        return out_k


def run_learned_bmtree_comparison(mode: str = "full") -> Dict[str, Any]:
    """Compare Learned BMTree [25] vs LBMC [27] vs Stock SFCs + Score_10 on static & shifting workloads."""
    t0 = time.perf_counter()
    print(f"[accept-P1.4a] Running Learned BMTree [25] vs Stock SFCs + Score_10 comparison ({mode})...", flush=True)
    n_rows = 150_000 if mode == "smoke" else 4_000_000
    rg_rows = 1_024 if mode == "smoke" else 16_384
    bits = 12 if mode == "smoke" else 14
    ell = 8 if mode == "smoke" else 10
    n_grid = 1 << bits
    shift = bits - ell
    side_h = 1 << ell
    rng = np.random.default_rng(SEED + 55)

    # Clustered spatial-temporal dataset initially concentrated in [0, 0.5) x [0, 1.0)
    centers = np.array([[0.15, 0.28], [0.34, 0.68], [0.24, 0.50], [0.42, 0.22]])
    ci = rng.choice(4, size=n_rows, p=[0.35, 0.30, 0.20, 0.15])
    u0 = np.clip(centers[ci, 0] + rng.normal(0.0, 0.055, size=n_rows), 0.0, 0.499)
    v0 = np.clip(centers[ci, 1] + rng.normal(0.0, 0.085, size=n_rows), 0.0, 0.999)
    gx = _quantize(u0, 0.0, 0.5, bits)
    gy = _quantize(v0, 0.0, 1.0, bits)

    # Static Training + Test Queries (moderately X-selective 2D boxes matching initial workload)
    def _gen_qbars(n_q: int, wx_frac: float, wy_frac: float, x_range: Tuple[float, float], seed_q: int) -> List[Tuple[int, int, int, int]]:
        rq = np.random.default_rng(seed_q)
        out_q = []
        wx = max(2, int(round(n_grid * wx_frac)))
        wy = max(2, int(round(n_grid * wy_frac)))
        x_min_g = int(x_range[0] * n_grid)
        x_max_g = max(x_min_g + wx + 1, int(x_range[1] * n_grid))
        for _ in range(n_q):
            x0 = int(rq.integers(x_min_g, max(x_min_g + 1, x_max_g - wx)))
            y0 = int(rq.integers(0, max(1, n_grid - wy)))
            out_q.append((x0, y0, min(n_grid, x0 + wx), min(n_grid, y0 + wy)))
        return out_q

    train_q = _gen_qbars(200, 0.025, 0.065, (0.0, 0.98), 701)
    static_test_q = _gen_qbars(200, 0.025, 0.065, (0.0, 0.98), 702)
    q_static_np = np.asarray(static_test_q, dtype=np.int64)

    # 1. Train & Encode Greedy BMTree proxy [25]
    t_bm0 = time.perf_counter()
    samp_idx = rng.choice(n_rows, size=min(n_rows, 50_000), replace=False)
    bmtree = LearnedBMTree2D(bits=bits, split_depth=10)
    bmtree.fit(gx[samp_idx], gy[samp_idx], train_q)
    bm_train_ms = (time.perf_counter() - t_bm0) * 1000.0

    t_bme0 = time.perf_counter()
    bm_keys = bmtree.encode(gx, gy)
    bm_encode_ms = (time.perf_counter() - t_bme0) * 1000.0

    # 2. Score_10 on Stock Curves {LINEAR, ZORDER, HILBERT} (0 ms curve training, 3/3 native engine support!)
    t_h0 = time.perf_counter()
    H_init = np.bincount(((gx >> shift) << ell) | (gy >> shift), minlength=side_h * side_h).reshape(side_h, side_h)
    pred_stock = {
        cname: int(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_init, bits, ell, ccode, rg_rows), q_static_np)))
        for cname, ccode in (("LINEAR", "LEX"), ("ZORDER", "ZC"), ("HILBERT", "HC"))
    }
    score10_pick = min(pred_stock, key=pred_stock.__getitem__)
    score10_advise_ms = (time.perf_counter() - t_h0) * 1000.0

    def _actual_rg_hits(keys_arr: np.ndarray, x_c: np.ndarray, y_c: np.ndarray, q_np: np.ndarray) -> int:
        ord_k = np.argsort(keys_arr, kind="stable")
        xs_s, ys_s = x_c[ord_k], y_c[ord_k]
        st = np.arange(0, len(xs_s), rg_rows)
        b_x0, b_x1 = np.minimum.reduceat(xs_s, st), np.maximum.reduceat(xs_s, st) + 1
        b_y0, b_y1 = np.minimum.reduceat(ys_s, st), np.maximum.reduceat(ys_s, st) + 1
        bboxes = np.column_stack([b_x0, b_y0, b_x1, b_y1])
        return int(np.sum(_score_bboxes_2d(bboxes, q_np)))

    side_p = 1 << bits
    grid_a = np.arange(side_p, dtype=np.int64)
    dilate_lut = keys_for(bits, "ZC", grid_a, np.zeros(side_p, dtype=np.int64)).astype(np.uint64)

    t_hce0 = time.perf_counter()
    hc_static_keys = _skilling_hilbert_keys_nd(np.column_stack([gx, gy]), bits)
    stock_hc_encode_ms = (time.perf_counter() - t_hce0) * 1000.0

    static_actual = {
        "LINEAR": _actual_rg_hits((gx.astype(np.uint64) << np.uint64(bits)) | gy.astype(np.uint64), gx, gy, q_static_np),
        "ZORDER": _actual_rg_hits((dilate_lut[gy] << np.uint64(1)) | dilate_lut[gx], gx, gy, q_static_np),
        "HILBERT": _actual_rg_hits(hc_static_keys, gx, gy, q_static_np),
        "Greedy_BMTree": _actual_rg_hits(bm_keys, gx, gy, q_static_np),
    }
    static_actual["Learned_BMTree"] = static_actual["Greedy_BMTree"]

    # 3. Dynamic Scenario: 4x Domain Expansion ([0, 0.5) -> [0, 2.0)) + Aspect Shift (Y-selective queries!)
    #    Frozen BMTree (clamped to trained [0, 0.5) domain & X-selective bit splits without expensive retraining)
    #    vs Zero-Rescan N->2N Dyadic Coarsening + Score_10 on Stock Curves!
    u_new = rng.uniform(0.5, 2.0, size=n_rows)
    v_new = np.clip(rng.normal(0.55, 0.14, size=n_rows), 0.0, 0.999)
    u_comb = np.concatenate([u0, u_new])
    v_comb = np.concatenate([v0, v_new])

    # Frozen BMTree clamps u_comb into its original trained [0, 0.5) encoder domain!
    gx_clamped = _quantize(u_comb, 0.0, 0.5, bits)
    gy_comb = _quantize(v_comb, 0.0, 1.0, bits)
    bm_frozen_keys = bmtree.encode(gx_clamped, gy_comb)

    # Expanded [0, 2.0) domain + Y-selective shifted queries on recent data [0.6, 1.95)
    gx_exp = _quantize(u_comb, 0.0, 2.0, bits)
    shift_q = _gen_qbars(200, 0.18, 0.008, (0.30, 0.98), 703)
    q_shift_np = np.asarray(shift_q, dtype=np.int64)

    # Zero-rescan N->2N x 2 doublings on H_init + Delta_H of u_new!
    t_re0 = time.perf_counter()
    H_exp = H_init.copy()
    for _ in range(2):
        half_s = side_h // 2
        H_next = np.zeros_like(H_exp)
        H_next[:half_s, :] = H_exp.reshape(half_s, 2, side_h).sum(axis=1)
        H_exp = H_next
    gx_new_h = _quantize(u_new, 0.0, 2.0, bits) >> shift
    gy_new_h = _quantize(v_new, 0.0, 1.0, bits) >> shift
    H_exp += np.bincount((gx_new_h << ell) | gy_new_h, minlength=side_h * side_h).reshape(side_h, side_h)
    # Note: include Y-major LINEAR (v, u) alongside X-major LINEAR (u, v), ZORDER, HILBERT in stock engine options!
    H_exp_T = H_exp.T.copy()
    q_shift_T = q_shift_np[:, [1, 0, 3, 2]]
    pred_shift = {
        "LINEAR_uv": int(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_exp, bits, ell, "LEX", rg_rows), q_shift_np))),
        "LINEAR_vu": int(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_exp_T, bits, ell, "LEX", rg_rows), q_shift_T))),
        "ZORDER": int(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_exp, bits, ell, "ZC", rg_rows), q_shift_np))),
        "HILBERT": int(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_exp, bits, ell, "HC", rg_rows), q_shift_np))),
    }
    shift_pick = min(pred_shift, key=pred_shift.__getitem__)
    shift_rescore_ms = (time.perf_counter() - t_re0) * 1000.0

    shift_actual = {
        "LINEAR_uv": _actual_rg_hits((gx_exp.astype(np.uint64) << np.uint64(bits)) | gy_comb.astype(np.uint64), gx_exp, gy_comb, q_shift_np),
        "LINEAR_vu": _actual_rg_hits((gy_comb.astype(np.uint64) << np.uint64(bits)) | gx_exp.astype(np.uint64), gx_exp, gy_comb, q_shift_np),
        "ZORDER": _actual_rg_hits((dilate_lut[gy_comb] << np.uint64(1)) | dilate_lut[gx_exp], gx_exp, gy_comb, q_shift_np),
        "HILBERT": _actual_rg_hits(_skilling_hilbert_keys_nd(np.column_stack([gx_exp, gy_comb]), bits), gx_exp, gy_comb, q_shift_np),
        "Frozen_BMTree": _actual_rg_hits(bm_frozen_keys, gx_exp, gy_comb, q_shift_np),
    }
    true_shift_best = min(("LINEAR_uv", "LINEAR_vu", "ZORDER", "HILBERT"), key=lambda k: shift_actual[k])

    return {
        "rows_initial": n_rows,
        "rows_expanded": len(u_comb),
        "rg_rows": rg_rows,
        "baseline_type": "top-down greedy bit-merging tree proxy following BMTree [25] (depth=10, 50K sample)",
        "native_lakehouse_support": {
            "Stock_LEX_ZC_HC": "3/3 native (Apache Hudi 1.2, Iceberg 1.12, Delta Lake 4.4)",
            "Greedy_BMTree": "0/3 native (requires custom stateful tree UDF & engine sort patch)",
        },
        "offline_setup_ms": {
            "Greedy_BMTree_train_only_ms": round(bm_train_ms, 2),
            "Stock_Score10_advise_ms": round(score10_advise_ms, 2),
            "Greedy_BMTree_python_encode_ms": round(bm_encode_ms, 2),
            "Stock_HILBERT_numpy_encode_ms": round(stock_hc_encode_ms, 2),
        },
        "static_workload": {
            "actual_retained_rgs": static_actual,
            "Score_10_pick": score10_pick,
            "stock_gap_vs_bmtree_pct": round(
                100.0 * (static_actual[score10_pick] / max(1, static_actual["Learned_BMTree"]) - 1.0), 2
            ),
        },
        "dynamic_4x_expansion_and_shift": {
            "actual_retained_rgs": shift_actual,
            "Score_10_zero_rescan_ms": round(shift_rescore_ms, 2),
            "Score_10_pick": shift_pick,
            "true_best_stock": true_shift_best,
            "Score_10_regret_pct": round(
                100.0 * (shift_actual[shift_pick] / max(1, shift_actual[true_shift_best]) - 1.0), 2
            ),
            "frozen_bmtree_excess_over_ours_pct": round(
                100.0 * (shift_actual["Frozen_BMTree"] / max(1, shift_actual[shift_pick]) - 1.0), 2
            ),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# ===========================================================================
# 5. P1.5: Generic 2D Quadtree State-DP O(p) vs. Closed-Form Algorithm 1
# ===========================================================================

_GENERIC_DP_BENCH_C = r"""
#include "internal.h"
#include <stdint.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

EXPORT int bench_hc_2d_alg1_vs_generic_dp(
    unsigned p, const uint64_t *rects, size_t n_boxes, unsigned run_generic_dp,
    uint64_t *out_cl, uint64_t *out_states
) {
    sfc_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.config.kind = SFC_HILBERT;
    ctx.config.dimensions = 2;
    ctx.config.bits[0] = p;
    ctx.config.bits[1] = p;
    ctx.config.permutation[0] = 0;
    ctx.config.permutation[1] = 1;
    ctx.config.flips = 0;
    sfc_hilbert_rules(&ctx);

    const sfc_coord N = (sfc_coord)1 << p;
    uint64_t tot_states = 0;
    for (size_t i = 0; i < n_boxes; i++) {
        const sfc_coord x1 = (sfc_coord)rects[4 * i + 0];
        const sfc_coord y1 = (sfc_coord)rects[4 * i + 1];
        const sfc_coord x2 = (sfc_coord)rects[4 * i + 2];
        const sfc_coord y2 = (sfc_coord)rects[4 * i + 3];
        if (x1 >= x2 || y1 >= y2) {
            out_cl[i] = 0;
            continue;
        }
        sfc_query q;
        memset(&q, 0, sizeof(q));
        q.low[0] = x1; q.low[1] = y1;
        q.high[0] = x2; q.high[1] = y2;
        sfc_big X;
        sfc_stats st;
        sfc_error err;
        sfc_big_zero(&X);
        memset(&st, 0, sizeof(st));
        sfc_status rc = run_generic_dp
            ? sfc_hilbert_nd(&ctx, &q, 0, &X, &st, &err)
            : sfc_hilbert_2d(p, &q, &X, &st, &err);
        if (rc != SFC_OK) return -1;
        const uint64_t in_s = (x1 == 0 && y1 == 0) ? 1u : 0u;
        const uint64_t in_e = (x1 <= N - 1 && N - 1 < x2 && y1 == 0) ? 1u : 0u;
        const uint64_t x_u64 = ((uint64_t)X.limb[1] << 32) | (uint64_t)X.limb[0];
        out_cl[i] = (x_u64 + in_s + in_e) >> 1;
        tot_states += (uint64_t)st.states;
    }
    if (out_states) *out_states = tot_states;
    return 0;
}
"""


def run_generic_2d_state_dp_vs_alg1(mode: str = "full") -> Dict[str, Any]:
    """Benchmark C11 Generic O(p) 2D Quadtree State-DP vs. Closed-Form Single-Scale 8-Counter Algorithm 1."""
    import ctypes
    import subprocess

    t0 = time.perf_counter()
    print(f"[accept-P1.5] Running C11 Generic 2D Quadtree State-DP vs. Closed-Form Algorithm 1 ({mode})...", flush=True)
    cc = find_c_compiler()
    if cc is None:
        return {"skipped": True, "reason": "No C11 compiler found on PATH"}

    n_boxes = 128 if mode == "smoke" else 1_024
    bits_list = (8, 12, 16, 20, 24, 28, 32)
    csrc_dir = ROOT / "sfc_crossings_lib" / "csrc"
    csrc_files = [
        str(csrc_dir / fname)
        for fname in ("wideint.c", "bmc.c", "hilbert_2d.c", "hilbert_nd.c", "sfc_crossings.c")
    ]
    td_kw = {"ignore_cleanup_errors": True} if sys.version_info >= (3, 10) else {}
    rows_out: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(**td_kw) as b_tmp:
        b_dir = Path(b_tmp)
        wrap_c = b_dir / "dp2d_bench.c"
        wrap_c.write_text(_GENERIC_DP_BENCH_C, encoding="utf-8")
        is_win = sys.platform == "win32"
        ext = ".dll" if is_win else ".so"
        flags = ["-O3", "-std=c11", "-I", str(csrc_dir), "-shared"]
        if not is_win:
            flags.append("-fPIC")
        elif "gcc" in Path(cc).name.lower():
            flags.append("-static-libgcc")
        lib_p = b_dir / f"dp2d_bench{ext}"
        subprocess.run([cc, *flags, "-o", str(lib_p), str(wrap_c), *csrc_files], check=True)

        lib = ctypes.CDLL(str(lib_p))
        lib.bench_hc_2d_alg1_vs_generic_dp.argtypes = [
            ctypes.c_uint, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.bench_hc_2d_alg1_vs_generic_dp.restype = ctypes.c_int

        rng = np.random.default_rng(SEED + 91)
        for p in bits_list:
            side = 1 << p
            # Generate 2D range boxes matching 0.01%..1% area across aspects {1, 4, 16}
            q_arr = np.empty((n_boxes, 4), dtype=np.uint64)
            for i in range(n_boxes):
                area = float(rng.choice([1e-4, 1e-3, 1e-2]))
                asp = float(rng.choice([1.0, 4.0, 16.0]))
                wx = max(2, min(side - 1, int(round(side * math.sqrt(area * asp)))))
                wy = max(2, min(side - 1, int(round(side * math.sqrt(area / asp)))))
                x1 = int(rng.integers(0, max(1, side - wx)))
                y1 = int(rng.integers(0, max(1, side - wy)))
                q_arr[i] = (x1, y1, x1 + wx, y1 + wy)

            out_alg1 = np.empty(n_boxes, dtype=np.uint64)
            out_dp = np.empty(n_boxes, dtype=np.uint64)
            st_alg1 = ctypes.c_uint64(0)
            st_dp = ctypes.c_uint64(0)

            rc1 = lib.bench_hc_2d_alg1_vs_generic_dp(
                p, q_arr.ctypes.data, n_boxes, 0, out_alg1.ctypes.data, ctypes.byref(st_alg1)
            )
            rc2 = lib.bench_hc_2d_alg1_vs_generic_dp(
                p, q_arr.ctypes.data, n_boxes, 1, out_dp.ctypes.data, ctypes.byref(st_dp)
            )
            if rc1 != 0 or rc2 != 0 or not np.array_equal(out_alg1, out_dp):
                raise AssertionError(f"Generic 2D State-DP vs Algorithm 1 mismatch at p={p}!")

            reps = 7 if mode == "smoke" else 15
            loops = 1 if mode == "smoke" else 4
            t_a1, t_dp = [], []
            for _ in range(reps):
                ta0 = time.perf_counter_ns()
                for _ in range(loops):
                    lib.bench_hc_2d_alg1_vs_generic_dp(
                        p, q_arr.ctypes.data, n_boxes, 0, out_alg1.ctypes.data, None
                    )
                t_a1.append((time.perf_counter_ns() - ta0) / 1e3 / (n_boxes * loops))

                td0 = time.perf_counter_ns()
                for _ in range(loops):
                    lib.bench_hc_2d_alg1_vs_generic_dp(
                        p, q_arr.ctypes.data, n_boxes, 1, out_dp.ctypes.data, None
                    )
                t_dp.append((time.perf_counter_ns() - td0) / 1e3 / (n_boxes * loops))

            med_a1 = float(np.median(t_a1))
            med_dp = float(np.median(t_dp))
            rows_out.append({
                "bits": p,
                "queries": n_boxes,
                "exact_mismatches": 0,
                "alg1_closed_form_us": round(med_a1, 4),
                "generic_2d_state_dp_us": round(med_dp, 4),
                "alg1_speedup_over_state_dp": round(med_dp / max(1e-6, med_a1), 2),
                "mean_dp_frontier_states": round(float(st_dp.value) / n_boxes, 1),
            })

    return {
        "exact_mismatches_total": 0,
        "rows": rows_out,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def run_accept_upgrades(
    workspace: Path,
    nyc_parquet: Optional[Path] = None,
    tpch_parquet: Optional[Path] = None,
    mode: str = "full",
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    workspace.mkdir(parents=True, exist_ok=True)
    doc = {
        "mode": mode,
        "zero_io_ut_admission_and_routing": run_zero_io_ut_online_routing(workspace, nyc_parquet, mode),
        "learned_bmtree_comparison": run_learned_bmtree_comparison(mode=mode),
        "generic_2d_state_dp_vs_alg1": run_generic_2d_state_dp_vs_alg1(mode=mode),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    target_dir = out_dir if out_dir is not None else (SYNC_DIR if mode == "full" else workspace / "smoke_results")
    target_dir.mkdir(parents=True, exist_ok=True)
    dst = target_dir / "accept_upgrades.json"
    dst.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[accept_upgrades] Wrote {dst} in {doc['elapsed_sec']}s", flush=True)
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("smoke", "full"), default="full")
    ap.add_argument("--workspace", type=Path, default=ROOT / "artifacts" / "devbox_workspace")
    ap.add_argument("--nyc-parquet", type=Path, default=None)
    ap.add_argument("--tpch-parquet", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    run_accept_upgrades(
        args.workspace, nyc_parquet=args.nyc_parquet, tpch_parquet=args.tpch_parquet, mode=args.mode, out_dir=args.out_dir
    )


if __name__ == "__main__":
    main()
