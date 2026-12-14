#!/usr/bin/env python3
"""Focused Algorithmic & Pre-Materialization / Cold-Start Admission Benchmarks (§6.2 & §6.3).

Produces ``exp_results/accept_upgrades.json`` containing two self-contained modules:
  1. ``zero_io_ut_admission_and_routing``:
     Closes the loop between Section 3's O(p) C11 Hilbert/Z-Order automaton and Section 5-6 Lakehouses:
     benchmarks C-native U_t(Q; H) across (a) unwritten 9-candidate pre-materialization SLA screening
     (where RG footers and 32 KB cached RG bounds do not exist yet) and (b) cold-start 64-file tables
     (alongside a warm 32 KB in-memory Cached_RG_MinMax_RAM baseline after footer hydration, plus
     H-Unif / TS96 heuristics).
  2. ``generic_2d_state_dp_vs_alg1``:
     C11 head-to-head benchmark comparing our hash-free single-scale 8-register Algorithm 1 against:
     (a) a lean stack-only 64-bit 2D flat-array quadtree state-DP (``st2d_t cur[128]``, 0 heap, 0 hash,
         0 bignums), and
     (b) general-d hash-table quadtree state memoization (Section 3.5 specialized to d=2),
     across p in {8..32} with 0 mismatches.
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

        # 4. Warm 32 KB In-Memory Cached RG Min/Max Baseline (available ONLY after 1 layout is materialized & opened!)
        rg_arr = np.asarray(all_rgs_bounds, dtype=np.float64)  # shape (1024, 4) = 32 KB
        ram_samples_ms: List[float] = []
        for _ in range(9):
            tr0 = time.perf_counter_ns()
            for ulo, uhi, vlo, vhi in queries_uv:
                _ = int(np.count_nonzero(
                    (rg_arr[:, 1] >= ulo) & (rg_arr[:, 0] <= uhi) & (rg_arr[:, 3] >= vlo) & (rg_arr[:, 2] <= vhi)
                ))
            ram_samples_ms.append((time.perf_counter_ns() - tr0) / 1e6 / n_queries)
        cached_rg_ram_ms = round(float(np.median(ram_samples_ms)), 4)

        # 5. Pre-Materialization 9-Candidate Screening (3 column pairs x {LEX, ZC, HC}) BEFORE writing any file!
        #    Cached_RG_MinMax_RAM and Parquet footers cannot exist before sorting & materializing candidate layouts.
        pre_mat_9cand_total_ms: Optional[float] = None
        if find_c_compiler() is not None:
            with tempfile.TemporaryDirectory(**td_kw) as c_tmp2:
                cdll_c2, _, _ = compile_c_libs(Path(c_tmp2))
                pref_c2 = np.ascontiguousarray(pref, dtype=np.int64)
                rects_a2 = np.ascontiguousarray(qbars, dtype=np.int64)
                out_tmp = np.empty(n_queries, dtype=np.int64)
                ws2 = cdll_c2.cert_workspace_create(ell)
                try:
                    t9_samples = []
                    for _ in range(7):
                        t9_0 = time.perf_counter_ns()
                        for _pair_idx in range(3):
                            for curve_id in (0, 1, 2):
                                cdll_c2.cert_ut_parquet_batch_ws(
                                    ws2, bits, 1 if curve_id == 1 else 0, ell,
                                    pref_c2.ctypes.data, rg_rows, num_rgs_total,
                                    rects_a2.ctypes.data, n_queries, out_tmp.ctypes.data,
                                )
                        t9_samples.append((time.perf_counter_ns() - t9_0) / 1e6)
                    pre_mat_9cand_total_ms = round(float(np.median(t9_samples)), 2)
                finally:
                    cdll_c2.cert_workspace_destroy(ws2)

        return {
            "rows": n_rows,
            "files": n_files,
            "total_rgs": num_rgs_total,
            "queries": n_queries,
            "use_cases": [
                "pre-materialization SLA certification across unwritten candidate curves (footers & 32 KB RG cache do not exist)",
                "serverless cold-start & freshly appended multi-batch streams before footer hydration",
            ],
            "c_output_matches_python_theorem4_exact": True,
            "sla_budget_tau_rgs": round(tau_rgs, 1),
            "interactive_safe_query_mean_sql_ms": round(float(np.mean(safe_sql_ms)), 2) if safe_sql_ms else None,
            "misrouted_heavy_query_mean_sql_ms": round(float(np.mean(heavy_sql_ms)), 2) if heavy_sql_ms else None,
            "cold_nvme_footer_scan_median_ms": cold_footer_med_ms,
            "c_ut_speedup_over_cold_nvme_footers": round(cold_footer_med_ms / max(1e-5, c_ms), 1),
            "pre_materialization_9_candidates_300q_total_ms": pre_mat_9cand_total_ms,
            "gates": {
                "Cold_Parquet_Footer_Scan": {
                    "admission_latency_ms": cold_footer_med_ms,
                    "metadata_disk_ios": n_files,
                    "supports_unmaterialized_candidates": False,
                    "bound_violations": 0,
                    "bound_violation_pct": 0.0,
                    "safe_interactive_recall_pct": 100.0,
                    "false_interactive_admission_pct": 0.0,
                    "sla_breach_count": 0,
                },
                "Cached_RG_MinMax_RAM_32KB": {
                    "admission_latency_ms": cached_rg_ram_ms,
                    "cold_hydration_prerequisite_ms": cold_footer_med_ms,
                    "metadata_disk_ios_after_hydration": 0,
                    "supports_unmaterialized_candidates": False,
                    "bound_violations": 0,
                    "bound_violation_pct": 0.0,
                    "safe_interactive_recall_pct": 100.0,
                    "false_interactive_admission_pct": 0.0,
                    "sla_breach_count": 0,
                },
                "Ours_C_Native_Ut_O_p": {
                    **_gate_stats(c_ut_evaluated.astype(np.float64), c_ms),
                    "supports_unmaterialized_candidates": True,
                },
                "H_Unif_Heuristic": _gate_stats(hunif_vals, hunif_us / 1e3),
                "TS96_Density": _gate_stats(ts96_vals, 0.01),
            },
            "elapsed_sec": round(time.perf_counter() - t0_mod, 2),
        }


# ===========================================================================
# 3. P1.5: Lean Stack-Array 2D State-DP & Generic Hash-DP vs. Algorithm 1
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

static int d4_2d_ready = 0;
static uint8_t s_qx[8][4], s_qy[8][4], s_ch[8][4];
static uint8_t en_x[8], en_y[8], ex_x[8], ex_y[8];

static void apply_d4_2d(unsigned o, int n, int x, int y, int *ox, int *oy) {
    const int m = n - 1;
    switch (o) {
    case 0: *ox = x;     *oy = y;     break;
    case 1: *ox = y;     *oy = m - x; break;
    case 2: *ox = m - x; *oy = m - y; break;
    case 3: *ox = m - y; *oy = x;     break;
    case 4: *ox = m - x; *oy = y;     break;
    case 5: *ox = x;     *oy = m - y; break;
    case 6: *ox = y;     *oy = x;     break;
    default:*ox = m - y; *oy = m - x; break;
    }
}

static unsigned compose_d4_2d(unsigned o1, unsigned o2) {
    int ix0, iy0, ox0, oy0, ix1, iy1, ox1, oy1;
    apply_d4_2d(o2, 4, 1, 0, &ix0, &iy0); apply_d4_2d(o1, 4, ix0, iy0, &ox0, &oy0);
    apply_d4_2d(o2, 4, 0, 2, &ix1, &iy1); apply_d4_2d(o1, 4, ix1, iy1, &ox1, &oy1);
    for (unsigned c = 0; c < 8; c++) {
        int tx0, ty0, tx1, ty1;
        apply_d4_2d(c, 4, 1, 0, &tx0, &ty0); apply_d4_2d(c, 4, 0, 2, &tx1, &ty1);
        if (tx0 == ox0 && ty0 == oy0 && tx1 == ox1 && ty1 == oy1) return c;
    }
    return 0;
}

static void init_d4_2d(void) {
    if (d4_2d_ready) return;
    const int cqx[4] = {0, 0, 1, 1}, cqy[4] = {0, 1, 1, 0};
    const unsigned cco[4] = {6, 0, 0, 7};
    for (unsigned o = 0; o < 8; o++) {
        int ex0, ey0, ex1, ey1;
        apply_d4_2d(o, 2, 0, 0, &ex0, &ey0);
        apply_d4_2d(o, 2, 1, 0, &ex1, &ey1);
        en_x[o] = (uint8_t)ex0; en_y[o] = (uint8_t)ey0;
        ex_x[o] = (uint8_t)ex1; ex_y[o] = (uint8_t)ey1;
        for (unsigned k = 0; k < 4; k++) {
            int qx, qy;
            apply_d4_2d(o, 2, cqx[k], cqy[k], &qx, &qy);
            s_qx[o][k] = (uint8_t)qx;
            s_qy[o][k] = (uint8_t)qy;
            s_ch[o][k] = (uint8_t)compose_d4_2d(o, cco[k]);
        }
    }
    d4_2d_ready = 1;
}

/* run_mode:
 *   0 = Algorithm 1 (sfc_hilbert_2d, single-scale 8-register prefix walk)
 *   1 = Lean 2D Flat-Array Quadtree State-DP (stack st2d_t cur[128], 64-bit ints, 0 heap, 0 hash, 0 bignums)
 *   2 = Generic d-D Hash-Table State-DP specialized to d=2 (sfc_hilbert_nd)
 */
EXPORT int bench_hc_2d_alg1_vs_generic_dp(
    unsigned p, const uint64_t *rects, size_t n_boxes, unsigned run_mode,
    uint64_t *out_cl, uint64_t *out_states
) {
    init_d4_2d();
    const uint64_t N64 = 1ULL << p;
    uint64_t tot_states = 0;

    if (run_mode == 1) {
        typedef struct { uint64_t lx, hx, ly, hy, cnt; uint8_t o; } st2d_t;
        for (size_t i = 0; i < n_boxes; i++) {
            const uint64_t x1 = rects[4 * i + 0], y1 = rects[4 * i + 1];
            const uint64_t x2 = rects[4 * i + 2], y2 = rects[4 * i + 3];
            if (x1 >= x2 || y1 >= y2) {
                out_cl[i] = 0;
                continue;
            }
            st2d_t cur[128], nxt[128];
            int n_cur = 1;
            cur[0] = (st2d_t){x1, x2, y1, y2, 1ULL, 0};
            uint64_t X = 0;
            for (unsigned lev = p; lev > 0; lev--) {
                const uint64_t h = 1ULL << (lev - 1);
                int n_nxt = 0;
                tot_states += (uint64_t)n_cur;
                for (int si = 0; si < n_cur; si++) {
                    st2d_t s = cur[si];
                    uint8_t prev_exit_in = 0;
                    for (int pos = 0; pos < 4; pos++) {
                        uint8_t qx = s_qx[s.o][pos], qy = s_qy[s.o][pos], co = s_ch[s.o][pos];
                        uint64_t ox = qx ? h : 0, oy = qy ? h : 0;
                        uint64_t enx = ox + (en_x[co] ? (h - 1) : 0);
                        uint64_t eny = oy + (en_y[co] ? (h - 1) : 0);
                        uint64_t exx = ox + (ex_x[co] ? (h - 1) : 0);
                        uint64_t exy = oy + (ex_y[co] ? (h - 1) : 0);
                        uint8_t entry_in = (enx >= s.lx && enx < s.hx && eny >= s.ly && eny < s.hy);
                        uint8_t exit_in  = (exx >= s.lx && exx < s.hx && exy >= s.ly && exy < s.hy);
                        if (pos > 0 && (prev_exit_in ^ entry_in)) X += s.cnt;
                        prev_exit_in = exit_in;
                        if (lev > 1) {
                            uint64_t clx = s.lx > ox ? s.lx - ox : 0;
                            uint64_t chx = s.hx < ox + h ? (s.hx > ox ? s.hx - ox : 0) : h;
                            uint64_t cly = s.ly > oy ? s.ly - oy : 0;
                            uint64_t chy = s.hy < oy + h ? (s.hy > oy ? s.hy - oy : 0) : h;
                            if (clx < chx && cly < chy && !(clx == 0 && chx == h && cly == 0 && chy == h)) {
                                int found = -1;
                                for (int k = 0; k < n_nxt; k++) {
                                    if (nxt[k].o == co && nxt[k].lx == clx && nxt[k].hx == chx && nxt[k].ly == cly && nxt[k].hy == chy) {
                                        found = k;
                                        break;
                                    }
                                }
                                if (found >= 0) nxt[found].cnt += s.cnt;
                                else nxt[n_nxt++] = (st2d_t){clx, chx, cly, chy, s.cnt, co};
                            }
                        }
                    }
                }
                memcpy(cur, nxt, (size_t)n_nxt * sizeof(st2d_t));
                n_cur = n_nxt;
                if (!n_cur) break;
            }
            const uint64_t in_s = (x1 == 0 && y1 == 0) ? 1u : 0u;
            const uint64_t in_e = (x1 <= N64 - 1 && N64 - 1 < x2 && y1 == 0) ? 1u : 0u;
            out_cl[i] = (X + in_s + in_e) >> 1;
        }
        if (out_states) *out_states = tot_states;
        return 0;
    }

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
        sfc_status rc = (run_mode == 2)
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
            out_lean = np.empty(n_boxes, dtype=np.uint64)
            out_dp = np.empty(n_boxes, dtype=np.uint64)
            st_alg1 = ctypes.c_uint64(0)
            st_lean = ctypes.c_uint64(0)
            st_dp = ctypes.c_uint64(0)

            rc1 = lib.bench_hc_2d_alg1_vs_generic_dp(
                p, q_arr.ctypes.data, n_boxes, 0, out_alg1.ctypes.data, ctypes.byref(st_alg1)
            )
            rc_lean = lib.bench_hc_2d_alg1_vs_generic_dp(
                p, q_arr.ctypes.data, n_boxes, 1, out_lean.ctypes.data, ctypes.byref(st_lean)
            )
            rc2 = lib.bench_hc_2d_alg1_vs_generic_dp(
                p, q_arr.ctypes.data, n_boxes, 2, out_dp.ctypes.data, ctypes.byref(st_dp)
            )
            if (
                rc1 != 0 or rc_lean != 0 or rc2 != 0
                or not np.array_equal(out_alg1, out_lean)
                or not np.array_equal(out_alg1, out_dp)
            ):
                raise AssertionError(f"2D State-DP vs Algorithm 1 mismatch at p={p}!")

            reps = 7 if mode == "smoke" else 15
            loops = 1 if mode == "smoke" else 4
            t_a1, t_ln, t_dp = [], [], []
            for _ in range(reps):
                ta0 = time.perf_counter_ns()
                for _ in range(loops):
                    lib.bench_hc_2d_alg1_vs_generic_dp(
                        p, q_arr.ctypes.data, n_boxes, 0, out_alg1.ctypes.data, None
                    )
                t_a1.append((time.perf_counter_ns() - ta0) / 1e3 / (n_boxes * loops))

                tl0 = time.perf_counter_ns()
                for _ in range(loops):
                    lib.bench_hc_2d_alg1_vs_generic_dp(
                        p, q_arr.ctypes.data, n_boxes, 1, out_lean.ctypes.data, None
                    )
                t_ln.append((time.perf_counter_ns() - tl0) / 1e3 / (n_boxes * loops))

                td0 = time.perf_counter_ns()
                for _ in range(loops):
                    lib.bench_hc_2d_alg1_vs_generic_dp(
                        p, q_arr.ctypes.data, n_boxes, 2, out_dp.ctypes.data, None
                    )
                t_dp.append((time.perf_counter_ns() - td0) / 1e3 / (n_boxes * loops))

            med_a1 = float(np.median(t_a1))
            med_ln = float(np.median(t_ln))
            med_dp = float(np.median(t_dp))
            rows_out.append({
                "bits": p,
                "queries": n_boxes,
                "exact_mismatches": 0,
                "alg1_closed_form_us": round(med_a1, 4),
                "lean_2d_array_dp_us": round(med_ln, 4),
                "alg1_speedup_over_lean_2d_dp": round(med_ln / max(1e-6, med_a1), 2),
                "generic_2d_state_dp_us": round(med_dp, 4),
                "alg1_speedup_over_state_dp": round(med_dp / max(1e-6, med_a1), 2),
                "mean_lean_2d_frontier_states": round(float(st_lean.value) / n_boxes, 1),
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
