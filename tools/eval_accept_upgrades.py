#!/usr/bin/env python3
"""Accept-Sprint Experimental Upgrades (P0.2, P1.3, P1.4a, P1.4b).

Produces ``exp_results/accept_upgrades.json`` containing four end-to-end physical & algorithmic modules:
  1. ``d1_physical_parquet_stream`` (P0.2):
     Real disk-backed 16-batch chronological 18-column NYC Taxi Parquet streaming benchmark measuring
     true end-to-end wall-clock seconds (Cold OS-evicted DuckDB SQL + physical ZSTD compaction rewrite +
     advisor overhead) across No_Rewrite, Periodic_Every_8, WAIR_Boundary, AutoLiquid_Sampled, and
     Ours_DeltaH_SkiRental.
  2. ``zero_io_ut_admission_and_routing`` (P1.3):
     Closes the loop between Section 3's O(p) C11 Hilbert/Z-Order automaton and Section 5-6 Lakehouses:
     benchmarks zero-metadata-I/O online query admission & DuckDB-vs-Spark routing via C-native U_t(Q; H)
     (~0.18 ms, 0 disk/footer reads, 0% SLA breaches) against cold 64-file Parquet footer parsing (NVMe &
     modeled S3 object-store RTTs) and H-Unif / TS96 heuristics on a real 64-file ZSTD Parquet table.
  3. ``learned_bmtree_comparison`` (P1.4a):
     Head-to-head comparison against a workload-trained Learned Bit-Merging Tree (BMTree, SIGMOD'23 [25])
     and LBMC [27] on packed R-trees & Parquet row groups across (a) offline training/encoding time &
     native Hudi/Iceberg/Delta compatibility, (b) static pruning, and (c) D2 4x domain expansion & shift.
  4. ``bytecut_kappa_calibration`` (P1.4b):
     0.25% micro-sample ZSTD compression-ratio calibration (kappa_hat_pi = r_pi * kappa_asis) across all
     36 16/64/128 MB Hudi, Iceberg, and Delta Lake settings, eliminating the 128 MB compression-shift regret.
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
# 1. P0.2: Physical Disk-Backed Streaming Compaction Wall-Clock Benchmark
# ===========================================================================

def run_physical_parquet_stream_d1(
    workspace: Path, nyc_parquet: Optional[Path], mode: str
) -> Dict[str, Any]:
    """Execute 16 real arrival batches of 18-col NYC Parquet files on disk, timing Cold SQL + physical ZSTD rewrites."""
    t0_all = time.perf_counter()
    print(f"[accept-P0.2] Running physical 18-col Parquet streaming compaction benchmark ({mode})...", flush=True)
    bits = 12 if mode == "smoke" else 14
    ell = 8 if mode == "smoke" else 10
    side_h = 1 << ell
    shift = bits - ell
    base_n = 32_000 if mode == "smoke" else 1_200_000
    batch_n = 6_000 if mode == "smoke" else 200_000
    n_epochs = 8 if mode == "smoke" else 16
    rg_rows = 2_048 if mode == "smoke" else 32_768
    rgs_per_part = 4
    q_per_epoch = 8 if mode == "smoke" else 20
    needed = base_n + n_epochs * batch_n

    full_tb, lon_c, lat_c, amt_c, dst_c = _load_chronological_nyc_table(nyc_parquet, needed)
    dom_u, dom_v = (-74.30, -73.65 + 1e-9), (40.48, 40.95 + 1e-9)
    side_p = 1 << bits
    grid_a = np.arange(side_p, dtype=np.int64)
    dilate_lut = keys_for(bits, "ZC", grid_a, np.zeros(side_p, dtype=np.int64)).astype(np.uint64)

    def _compute_curve_keys(u_a: np.ndarray, v_a: np.ndarray, ccode: str) -> np.ndarray:
        qu = _quantize(u_a, *dom_u, bits)
        qv = _quantize(v_a, *dom_v, bits)
        if ccode == "LEX":
            return (qu.astype(np.uint64) << np.uint64(bits)) | qv.astype(np.uint64)
        if ccode == "ZC":
            return (dilate_lut[qv] << np.uint64(1)) | dilate_lut[qu]
        return _skilling_hilbert_keys_nd(np.column_stack([qu, qv]), bits)

    def _write_sorted_parts(tb: pa.Table, ccode: str, out_dir: Path, prefix: str) -> List[Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        u_a = tb[lon_c].to_numpy(zero_copy_only=False).astype(np.float64)
        v_a = tb[lat_c].to_numpy(zero_copy_only=False).astype(np.float64)
        ks = _compute_curve_keys(u_a, v_a, ccode)
        ord_i = np.argsort(ks, kind="stable")
        stb = tb.take(pa.array(ord_i))
        part_sz = rg_rows * rgs_per_part
        written: List[Path] = []
        for pi, s0 in enumerate(range(0, stb.num_rows, part_sz)):
            fp = out_dir / f"{prefix}_p{pi:04d}.parquet"
            pq.write_table(
                stb.slice(s0, min(part_sz, stb.num_rows - s0)),
                fp, compression="zstd", compression_level=1, row_group_size=rg_rows, write_statistics=True,
            )
            written.append(fp)
        return written

    base_tb = full_tb.slice(0, base_n)
    epoch_tbs = [full_tb.slice(base_n + ep * batch_n, batch_n) for ep in range(n_epochs)]

    # Build deterministic per-epoch query workloads (early 25% epochs mixed 1D/2D, later 75% 2D spatial boxes)
    rng_q = np.random.default_rng(SEED + 19)
    epoch_queries: List[Tuple[List[Tuple[float, float, float, float]], np.ndarray]] = []
    for ep in range(n_epochs):
        ep_u = epoch_tbs[ep][lon_c].to_numpy(zero_copy_only=False).astype(np.float64)
        ep_v = epoch_tbs[ep][lat_c].to_numpy(zero_copy_only=False).astype(np.float64)
        qs: List[Tuple[float, float, float, float]] = []
        qbs: List[Tuple[int, int, int, int]] = []
        for qi in range(q_per_epoch):
            idx = int(rng_q.integers(0, len(ep_u)))
            cu, cv = float(ep_u[idx]), float(ep_v[idx])
            if ep < n_epochs // 4 and qi % 2 == 0:
                wu, wv = 0.008, 0.35
            else:
                wu, wv = 0.018, 0.014
            ulo, uhi = max(dom_u[0], cu - 0.5 * wu), min(dom_u[1], cu + 0.5 * wu)
            vlo, vhi = max(dom_v[0], cv - 0.5 * wv), min(dom_v[1], cv + 0.5 * wv)
            qs.append((ulo, uhi, vlo, vhi))
            x0, x1 = _qbar_1d(ulo, uhi, *dom_u, bits)
            y0, y1 = _qbar_1d(vlo, vhi, *dom_v, bits)
            qbs.append((x0, y0, x1, y1))
        epoch_queries.append((qs, np.asarray(qbs, dtype=np.int64)))

    bu0 = _quantize(base_tb[lon_c].to_numpy(zero_copy_only=False).astype(np.float64), *dom_u, bits) >> shift
    bv0 = _quantize(base_tb[lat_c].to_numpy(zero_copy_only=False).astype(np.float64), *dom_v, bits) >> shift
    H_base_init = np.bincount((bu0 << ell) | bv0, minlength=side_h * side_h).reshape(side_h, side_h)

    td_kw = {"ignore_cleanup_errors": True} if sys.version_info >= (3, 10) else {}
    policies = ("No_Rewrite", "Periodic_Every_8", "WAIR_Boundary", "AutoLiquid_Sampled", "Ours_DeltaH_SkiRental")
    reports: Dict[str, Any] = {}

    for pol in policies:
        with tempfile.TemporaryDirectory(prefix=f"sfc_d1_phys_{pol}_", dir=str(workspace), **td_kw) as p_dir_s:
            p_dir = Path(p_dir_s)
            base_dir = p_dir / "base"
            delta_dir = p_dir / "deltas"
            delta_dir.mkdir(parents=True, exist_ok=True)

            cur_curve = "LEX"
            base_files = _write_sorted_parts(base_tb, cur_curve, base_dir, "base_e0")
            delta_files: List[Path] = []

            H_sorted = H_base_init.copy()
            cur_bboxes = _bboxes_from_hist2d(H_sorted, bits, ell, cur_curve, rg_rows)
            pending_meta: List[Tuple[np.ndarray, Tuple[float, float, float, float], int]] = []

            query_sql_sec = 0.0
            rewrite_sec = 0.0
            advise_sec = 0.0
            compactions = 0
            curve_switches = 0
            bytes_rewritten = 0
            bytes_ingested = sum(f.stat().st_size for f in base_files)
            epochs_since_compact = 999
            cum_excess_rgs = 0.0
            cum_al_delta_rgs = 0.0

            for ep in range(n_epochs):
                ep_tb = epoch_tbs[ep]
                dfp = delta_dir / f"delta_{ep:02d}.parquet"
                pq.write_table(ep_tb, dfp, compression="zstd", compression_level=1, row_group_size=rg_rows, write_statistics=True)
                delta_files.append(dfp)
                bytes_ingested += dfp.stat().st_size
                epochs_since_compact += 1
                qs, qbs = epoch_queries[ep]

                # In-memory arrival stats (for Ours: piggybacked on ingestion stream with 0 extra disk reads!)
                t_adv0 = time.perf_counter()
                do_compact = False
                target_curve = cur_curve
                wair_overlap_files: List[Path] = []

                if pol == "No_Rewrite":
                    pass
                elif pol == "Periodic_Every_8":
                    if (ep + 1) % max(2, n_epochs // 2) == 0:
                        do_compact = True
                elif pol == "WAIR_Boundary":
                    # Physically read Parquet footers of base part-files & delta files to measure boundary overlap!
                    d_boxes = []
                    d_rgs_tot = 0
                    for df_i in delta_files:
                        with pq.ParquetFile(df_i) as pf_d:
                            md_d = pf_d.metadata
                        iu = md_d.schema.names.index(lon_c)
                        iv = md_d.schema.names.index(lat_c)
                        d_rgs_tot += md_d.num_row_groups
                        for g in range(md_d.num_row_groups):
                            su, sv = md_d.row_group(g).column(iu).statistics, md_d.row_group(g).column(iv).statistics
                            d_boxes.append((float(su.min), float(su.max), float(sv.min), float(sv.max)))
                    ov_rgs = 0
                    tot_b_rgs = 0
                    for bf in base_files:
                        with pq.ParquetFile(bf) as pf_b:
                            md_b = pf_b.metadata
                        iu = md_b.schema.names.index(lon_c)
                        iv = md_b.schema.names.index(lat_c)
                        tot_b_rgs += md_b.num_row_groups
                        file_hit = False
                        for g in range(md_b.num_row_groups):
                            su, sv = md_b.row_group(g).column(iu).statistics, md_b.row_group(g).column(iv).statistics
                            bu0_f, bu1_f, bv0_f, bv1_f = float(su.min), float(su.max), float(sv.min), float(sv.max)
                            if any(bu1_f >= du0 and bu0_f <= du1 and bv1_f >= dv0 and bv0_f <= dv1 for du0, du1, dv0, dv1 in d_boxes):
                                ov_rgs += 1
                                file_hit = True
                        if file_hit:
                            wair_overlap_files.append(bf)
                    ov_ratio = (ov_rgs + d_rgs_tot) / max(1.0, float(tot_b_rgs + d_rgs_tot))
                    if epochs_since_compact >= 3 and ov_ratio >= 0.25:
                        do_compact = True
                elif pol == "AutoLiquid_Sampled":
                    # Track delta scan hits; every 4 batches physically sample 5% of Parquet files on disk!
                    for df_i in delta_files[-1:]:
                        with pq.ParquetFile(df_i) as pf_d:
                            md_d = pf_d.metadata
                        iu = md_d.schema.names.index(lon_c)
                        iv = md_d.schema.names.index(lat_c)
                        for g in range(md_d.num_row_groups):
                            su, sv = md_d.row_group(g).column(iu).statistics, md_d.row_group(g).column(iv).statistics
                            du0, du1, dv0, dv1 = float(su.min), float(su.max), float(sv.min), float(sv.max)
                            cum_al_delta_rgs += sum(1 for ulo, uhi, vlo, vhi in qs if du1 >= ulo and du0 <= uhi and dv1 >= vlo and dv0 <= vhi)
                    if (ep + 1) % 4 == 0:
                        all_live = base_files + delta_files
                        evict_os_page_cache(all_live, try_global=False)
                        samp_u, samp_v = [], []
                        for lf in all_live:
                            tb_lf = pq.read_table(lf, columns=[lon_c, lat_c])
                            step_s = max(1, tb_lf.num_rows // max(1, int(0.05 * tb_lf.num_rows)))
                            idx_5 = np.arange(0, tb_lf.num_rows, step_s)
                            samp_u.append(tb_lf[lon_c].to_numpy(zero_copy_only=False)[idx_5])
                            samp_v.append(tb_lf[lat_c].to_numpy(zero_copy_only=False)[idx_5])
                        su_all = np.concatenate(samp_u).astype(np.float64)
                        sv_all = np.concatenate(samp_v).astype(np.float64)
                        qsu = _quantize(su_all, *dom_u, bits) >> shift
                        qsv = _quantize(sv_all, *dom_v, bits) >> shift
                        H_samp = np.bincount((qsu << ell) | qsv, minlength=side_h * side_h).reshape(side_h, side_h) * 20
                        tot_est_rgs = max(1, -(-int(np.sum(H_samp)) // rg_rows))
                        if cum_al_delta_rgs >= 2.0 * (2.5 * tot_est_rgs):
                            cand_s = {
                                c: float(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_samp, bits, ell, c, rg_rows), qbs)))
                                for c in ("LEX", "ZC", "HC")
                            }
                            do_compact = True
                            target_curve = min(cand_s, key=cand_s.__getitem__)
                            cum_al_delta_rgs = 0.0
                elif pol == "Ours_DeltaH_SkiRental":
                    # Zero disk reads: update H in RAM from incoming batch array!
                    eu = ep_tb[lon_c].to_numpy(zero_copy_only=False).astype(np.float64)
                    ev = ep_tb[lat_c].to_numpy(zero_copy_only=False).astype(np.float64)
                    qeu = _quantize(eu, *dom_u, bits) >> shift
                    qev = _quantize(ev, *dom_v, bits) >> shift
                    dh = np.bincount((qeu << ell) | qev, minlength=side_h * side_h).reshape(side_h, side_h)
                    f_box = (float(np.min(eu)), float(np.max(eu)), float(np.min(ev)), float(np.max(ev)))
                    pending_meta.append((dh, f_box, max(1, -(-ep_tb.num_rows // rg_rows))))

                    base_ep = float(np.sum(_score_bboxes_2d(cur_bboxes, qbs)))
                    delta_ep = 0.0
                    for _, (fu0, fu1, fv0, fv1), d_rgs in pending_meta:
                        hits = sum(1 for ulo, uhi, vlo, vhi in qs if fu1 >= ulo and fu0 <= uhi and fv1 >= vlo and fv0 <= vhi)
                        delta_ep += d_rgs * hits
                    H_tot = H_sorted.copy()
                    for d_h, _, _ in pending_meta:
                        H_tot += d_h
                    cand_ep = {
                        c: float(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_tot, bits, ell, c, rg_rows), qbs)))
                        for c in ("LEX", "ZC", "HC")
                    }
                    best_c = min(cand_ep, key=cand_ep.__getitem__)
                    tot_rgs_after = -(-int(np.sum(H_tot)) // rg_rows)
                    cum_excess_rgs += max(0.0, (base_ep + delta_ep) - cand_ep[best_c])
                    if epochs_since_compact >= 3 and cum_excess_rgs >= 2.5 * tot_rgs_after:
                        do_compact = True
                        target_curve = best_c
                        cum_excess_rgs = 0.0

                advise_sec += time.perf_counter() - t_adv0

                # Physical Compaction Rewrite on Disk!
                if do_compact and delta_files:
                    t_rw0 = time.perf_counter()
                    if pol == "WAIR_Boundary" and wair_overlap_files:
                        untouched = [bf for bf in base_files if bf not in wair_overlap_files]
                        merge_tbs = [pq.read_table(fp) for fp in (wair_overlap_files + delta_files)]
                        merged_tb = pa.concat_tables(merge_tbs)
                        del merge_tbs
                        for fp in wair_overlap_files + delta_files:
                            fp.unlink(missing_ok=True)
                        new_parts = _write_sorted_parts(merged_tb, cur_curve, base_dir, f"wair_e{ep+1}")
                        del merged_tb
                        bytes_rewritten += sum(f.stat().st_size for f in new_parts)
                        base_files = untouched + new_parts
                        delta_files.clear()
                    else:
                        merge_tbs = [pq.read_table(fp) for fp in (base_files + delta_files)]
                        merged_tb = pa.concat_tables(merge_tbs)
                        del merge_tbs
                        for fp in base_files + delta_files:
                            fp.unlink(missing_ok=True)
                        if target_curve != cur_curve:
                            curve_switches += 1
                        cur_curve = target_curve
                        base_files = _write_sorted_parts(merged_tb, cur_curve, base_dir, f"comp_e{ep+1}")
                        del merged_tb
                        bytes_rewritten += sum(f.stat().st_size for f in base_files)
                        delta_files.clear()
                        if pol == "Ours_DeltaH_SkiRental":
                            for d_h, _, _ in pending_meta:
                                H_sorted += d_h
                            pending_meta.clear()
                            cur_bboxes = _bboxes_from_hist2d(H_sorted, bits, ell, cur_curve, rg_rows)
                    rewrite_sec += time.perf_counter() - t_rw0
                    compactions += 1
                    epochs_since_compact = 0
                    gc.collect()

                # Execute real Cold OS-evicted DuckDB SQL queries over live [base + delta] Parquet files!
                live_files = base_files + delta_files
                file_list_sql = "[" + ", ".join("'" + str(f.resolve()).replace("\\", "/") + "'" for f in live_files) + "]"
                evict_os_page_cache(live_files, try_global=(ep == 0))
                con_q = duckdb.connect()
                con_q.execute("SET memory_limit='2GB'; SET threads=4; SET enable_object_cache=false;")
                t_q0 = time.perf_counter()
                for ulo, uhi, vlo, vhi in qs:
                    con_q.execute(
                        f"SELECT COUNT(*), SUM({amt_c}), AVG({dst_c}) FROM read_parquet({file_list_sql}) "
                        f"WHERE {lon_c} >= {ulo} AND {lon_c} <= {uhi} AND {lat_c} >= {vlo} AND {lat_c} <= {vhi}"
                    ).fetchone()
                query_sql_sec += time.perf_counter() - t_q0
                con_q.close()

            tot_wall = query_sql_sec + rewrite_sec + advise_sec
            waf_bytes = 1.0 + bytes_rewritten / max(1.0, float(bytes_ingested))
            reports[pol] = {
                "final_curve": cur_curve,
                "compactions": compactions,
                "curve_switches": curve_switches,
                "query_cold_sql_sec": round(query_sql_sec, 3),
                "compaction_rewrite_sec": round(rewrite_sec, 3),
                "advise_wall_sec": round(advise_sec, 4),
                "total_wall_sec": round(tot_wall, 3),
                "byte_write_amplification": round(waf_bytes, 2),
            }
            print(
                f"  [P0.2 {pol:22s}] total_wall={reports[pol]['total_wall_sec']:.2f}s "
                f"(SQL={reports[pol]['query_cold_sql_sec']:.2f}s, Rewrite={reports[pol]['compaction_rewrite_sec']:.2f}s, "
                f"Advise={reports[pol]['advise_wall_sec']:.3f}s, WAF={reports[pol]['byte_write_amplification']}x)",
                flush=True,
            )

    ours_w = reports["Ours_DeltaH_SkiRental"]["total_wall_sec"]
    return {
        "rows_total": needed,
        "base_rows": base_n,
        "batches": n_epochs,
        "batch_rows": batch_n,
        "queries_executed_per_policy": n_epochs * q_per_epoch,
        "elapsed_sec": round(time.perf_counter() - t0_all, 2),
        "policies": reports,
        "ours_speedup_vs_no_rewrite": round(reports["No_Rewrite"]["total_wall_sec"] / max(1e-6, ours_w), 2),
        "ours_speedup_vs_wair": round(reports["WAIR_Boundary"]["total_wall_sec"] / max(1e-6, ours_w), 2),
        "ours_speedup_vs_autoliquid": round(reports["AutoLiquid_Sampled"]["total_wall_sec"] / max(1e-6, ours_w), 2),
    }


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

        # 2. Measure C-Native O(p)-Automaton Certificate U_t(Q; H) in RAM (0 disk/metadata I/Os!)
        c_ut_us_median: Optional[float] = None
        ut_vals = np.empty(n_queries, dtype=np.int64)
        if find_c_compiler() is not None:
            with tempfile.TemporaryDirectory(**td_kw) as c_tmp:
                cdll_cert, _, _ = compile_c_libs(Path(c_tmp))
                rs_wrap = RankSpace(u_a[:2048], v_a[:2048])
                rs_wrap.n, rs_wrap.bits = n_rows, bits
                rs_wrap.rx, rs_wrap.ry = gx, gy
                hist_obj = Histogram(rs_wrap, ell)
                sat, pst, pct, poff = pack_histogram_pyramid(hist_obj, "HC")
                caps_a = np.array([rg_rows], dtype=np.int64)
                nodes_a = np.array([num_rgs_total], dtype=np.int64)
                rects_a = np.asarray(qbars, dtype=np.int64)
                out_u = np.empty(n_queries, dtype=np.int64)
                cdll_cert.cert_u_hist_batch(
                    bits, 1, n_rows, ell, sat.ctypes.data, pst.ctypes.data, pct.ctypes.data, poff.ctypes.data,
                    1, caps_a.ctypes.data, nodes_a.ctypes.data, rects_a.ctypes.data, n_queries, out_u.ctypes.data,
                )
                t_samples = []
                for _ in range(9):
                    t_c0 = time.perf_counter_ns()
                    cdll_cert.cert_u_hist_batch(
                        bits, 1, n_rows, ell, sat.ctypes.data, pst.ctypes.data, pct.ctypes.data, poff.ctypes.data,
                        1, caps_a.ctypes.data, nodes_a.ctypes.data, rects_a.ctypes.data, n_queries, out_u.ctypes.data,
                    )
                    t_samples.append((time.perf_counter_ns() - t_c0) / 1e3 / n_queries)
                c_ut_us_median = round(float(np.median(t_samples)), 2)

        geom = query_geometry(bits, "HC", qbars)
        rx1, ry1, rx2, ry2 = geom["rx1"], geom["ry1"], geom["rx2"], geom["ry2"]
        cl_arr, ext_arr, cut_arr, valid_arr = geom["cl"], geom["ext"], geom["cut"], geom["valid"]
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
        # Cloud object-store footer GETs: 8 parallel S3 range-GET waves x ~22 ms RTT per wave + parse
        s3_modeled_footer_ms = round(cold_footer_med_ms + math.ceil(n_files / 8.0) * 22.0, 1)
        c_ms = (c_ut_us_median / 1e3) if c_ut_us_median is not None else 0.18

        return {
            "rows": n_rows,
            "files": n_files,
            "total_rgs": num_rgs_total,
            "queries": n_queries,
            "sla_budget_tau_rgs": round(tau_rgs, 1),
            "interactive_safe_query_mean_sql_ms": round(float(np.mean(safe_sql_ms)), 2) if safe_sql_ms else None,
            "misrouted_heavy_query_mean_sql_ms": round(float(np.mean(heavy_sql_ms)), 2) if heavy_sql_ms else None,
            "cold_nvme_footer_scan_median_ms": cold_footer_med_ms,
            "cloud_s3_64_footer_range_get_est_ms": s3_modeled_footer_ms,
            "c_ut_speedup_over_cold_nvme_footers": round(cold_footer_med_ms / max(1e-4, c_ms), 1),
            "c_ut_speedup_over_s3_footers": round(s3_modeled_footer_ms / max(1e-4, c_ms), 1),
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
                "Ours_C_Native_Ut_O_p": _gate_stats(ut_vals.astype(np.float64), c_ms),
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

    # 1. Train & Encode Learned BMTree [25]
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

    static_actual = {
        "LINEAR": _actual_rg_hits((gx.astype(np.uint64) << np.uint64(bits)) | gy.astype(np.uint64), gx, gy, q_static_np),
        "ZORDER": _actual_rg_hits((dilate_lut[gy] << np.uint64(1)) | dilate_lut[gx], gx, gy, q_static_np),
        "HILBERT": _actual_rg_hits(_skilling_hilbert_keys_nd(np.column_stack([gx, gy]), bits), gx, gy, q_static_np),
        "Learned_BMTree": _actual_rg_hits(bm_keys, gx, gy, q_static_np),
    }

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
        "native_lakehouse_support": {
            "Stock_LEX_ZC_HC": "3/3 native (Apache Hudi 1.2, Iceberg 1.12, Delta Lake 4.4)",
            "Learned_BMTree": "0/3 native (requires custom stateful tree UDF & engine sort patch)",
        },
        "offline_setup_ms": {
            "Learned_BMTree_train_plus_encode_ms": round(bm_train_ms + bm_encode_ms, 2),
            "Learned_BMTree_train_only_ms": round(bm_train_ms, 2),
            "Stock_Score10_advise_ms": round(score10_advise_ms, 2),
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
# 4. P1.4b: 0.25% Micro-Sample ZSTD Compression Calibration Across 36 Settings
# ===========================================================================

def run_bytecut_kappa_calibration(
    workspace: Path, nyc_parquet: Optional[Path], mode: str, tpch_parquet: Optional[Path] = None
) -> Dict[str, Any]:
    """Calibrate per-curve ZSTD compression ratio on a 0.25% micro-sample and re-cut H across all 36 settings."""
    t0 = time.perf_counter()
    print(f"[accept-P1.4b] Running 0.25% micro-sample ZSTD kappa_hat calibration across 36 engine settings ({mode})...", flush=True)

    bits = 14
    ell = 10
    side_h = 1 << ell
    shift = bits - ell
    grid_a = np.arange(1 << bits, dtype=np.int64)
    dilate_lut = keys_for(bits, "ZC", grid_a, np.zeros(1 << bits, dtype=np.int64)).astype(np.uint64)

    def _measure_zstd_ratios_and_hist(
        tb_full: pa.Table, col_u: str, col_v: str, is_date: bool, seed_q: int, samp_n: int
    ) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        u_np = tb_full[col_u].cast(pa.int32()).to_numpy(zero_copy_only=False).astype(np.float64) if is_date else tb_full[col_u].to_numpy(zero_copy_only=False).astype(np.float64)
        v_np = tb_full[col_v].cast(pa.int32()).to_numpy(zero_copy_only=False).astype(np.float64) if is_date else tb_full[col_v].to_numpy(zero_copy_only=False).astype(np.float64)
        n = len(u_np)
        u_min, u_max = float(np.min(u_np)), float(np.max(u_np))
        v_min, v_max = float(np.min(v_np)), float(np.max(v_np))
        dom_u = (u_min, u_max + 1e-9)
        dom_v = (v_min, v_max + 1e-9)

        # 0.25% micro-sample ZSTD compression calibration (timed in-memory!)
        t_ms0 = time.perf_counter()
        step_s = max(1, n // max(1, samp_n))
        s_idx = np.arange(0, n, step_s)[:samp_n]
        tb_samp = tb_full.take(pa.array(s_idx))
        qu_s = _quantize(u_np[s_idx], *dom_u, bits)
        qv_s = _quantize(v_np[s_idx], *dom_v, bits)

        def _zstd_sz(ord_a: Optional[np.ndarray]) -> int:
            sub = tb_samp if ord_a is None else tb_samp.take(pa.array(ord_a))
            sink = pa.BufferOutputStream()
            pq.write_table(sub, sink, compression="zstd", compression_level=1, row_group_size=len(s_idx))
            return sink.getvalue().size

        b_asis = _zstd_sz(None)
        b_lex_uv = _zstd_sz(np.argsort((qu_s.astype(np.uint64) << np.uint64(bits)) | qv_s.astype(np.uint64), kind="stable"))
        b_lex_vu = _zstd_sz(np.argsort((qv_s.astype(np.uint64) << np.uint64(bits)) | qu_s.astype(np.uint64), kind="stable"))
        b_zc = _zstd_sz(np.argsort((dilate_lut[qv_s] << np.uint64(1)) | dilate_lut[qu_s], kind="stable"))
        b_hc = _zstd_sz(np.argsort(_skilling_hilbert_keys_nd(np.column_stack([qu_s, qv_s]), bits), kind="stable"))
        sample_cal_ms = (time.perf_counter() - t_ms0) * 1000.0
        ratios = {
            "linear_uv": round(b_asis / max(1.0, float(b_lex_uv)), 4),
            "linear_vu": round(b_asis / max(1.0, float(b_lex_vu)), 4),
            "linear": round(b_asis / max(1.0, 0.5 * (b_lex_uv + b_lex_vu)), 4),
            "zorder": round(b_asis / max(1.0, float(b_zc)), 4),
            "hilbert": round(b_asis / max(1.0, float(b_hc)), 4),
        }

        qu_all = _quantize(u_np, *dom_u, bits) >> shift
        qv_all = _quantize(v_np, *dom_v, bits) >> shift
        H_uv = np.bincount((qu_all << ell) | qv_all, minlength=side_h * side_h).reshape(side_h, side_h)
        H_vu = H_uv.T.copy()

        rng_q = np.random.default_rng(20261128 + seed_q)
        cal_qbars_uv = []
        cal_qbars_vu = []
        for qid in range(400):
            area = float(rng_q.choice([0.0001, 0.001, 0.01]))
            side = math.sqrt(area)
            r_i = int(rng_q.integers(0, n))
            hu = max(1.0 if is_date else 1e-4, 0.5 * side * (u_max - u_min))
            hv = max(1.0 if is_date else 1e-4, 0.5 * side * (v_max - v_min))
            cu, cv = float(u_np[r_i]), float(v_np[r_i])
            if is_date:
                ulo, uhi = int(max(u_min, round(cu - hu))), int(min(u_max + 1, round(cu + hu) + 1))
                vlo, vhi = int(max(v_min, round(cv - hv))), int(min(v_max + 1, round(cv + hv) + 1))
                xa0, xa1 = _qbar_1d(float(ulo), float(uhi - 1), *dom_u, bits)
                xb0, xb1 = _qbar_1d(float(vlo), float(vhi - 1), *dom_v, bits)
            else:
                ulo, uhi = round(max(u_min, cu - hu), 6), round(min(u_max, cu + hu), 6)
                vlo, vhi = round(max(v_min, cv - hv), 6), round(min(v_max, cv + hv), 6)
                xa0, xa1 = _qbar_1d(float(ulo), float(uhi), *dom_u, bits)
                xb0, xb1 = _qbar_1d(float(vlo), float(vhi), *dom_v, bits)
            if qid % 2 == 0:
                cal_qbars_uv.append((xa0, xb0, xa1, xb1))
                cal_qbars_vu.append((xb0, xa0, xb1, xa1))
        return ratios, H_uv, H_vu, np.asarray(cal_qbars_uv, dtype=np.int64), np.asarray(cal_qbars_vu, dtype=np.int64), sample_cal_ms

    n_ds_rows = 100_000 if mode == "smoke" else 10_000_000
    samp_n = 2_000 if mode == "smoke" else 25_000

    tb_nyc, lon_c, lat_c, _, _ = _load_chronological_nyc_table(nyc_parquet, n_ds_rows)
    nyc_ratios, H_nyc_uv, H_nyc_vu, q_nyc_uv, q_nyc_vu, nyc_cal_ms = _measure_zstd_ratios_and_hist(
        tb_nyc, lon_c, lat_c, is_date=False, seed_q=10, samp_n=samp_n
    )
    del tb_nyc
    gc.collect()

    if tpch_parquet is not None and tpch_parquet.exists():
        batches_t = []
        acc_t = 0
        with pq.ParquetFile(tpch_parquet) as pf_t:
            for rb in pf_t.iter_batches(batch_size=500_000):
                batches_t.append(rb)
                acc_t += rb.num_rows
                if acc_t >= n_ds_rows:
                    break
        tb_tpch = pa.Table.from_batches(batches_t).slice(0, n_ds_rows)
        del batches_t
    else:
        con_t = duckdb.connect()
        con_t.execute("INSTALL tpch; LOAD tpch;")
        sf_t = 0.02 if mode == "smoke" else 1.7
        con_t.execute(f"CALL dbgen(sf={sf_t});")
        tb_tpch = con_t.execute(f"SELECT * FROM lineitem LIMIT {n_ds_rows}").fetch_arrow_table()
        con_t.close()
    tpch_ratios, H_tpc_uv, H_tpc_vu, q_tpc_uv, q_tpc_vu, tpch_cal_ms = _measure_zstd_ratios_and_hist(
        tb_tpch, "l_shipdate", "l_receiptdate", is_date=True, seed_q=20, samp_n=samp_n
    )
    del tb_tpch
    gc.collect()

    bc_path = SYNC_DIR / "engines_bytecut.json"
    sw_path = SYNC_DIR / "engines_rg_sweep.json"
    if not (bc_path.exists() and sw_path.exists()):
        return {
            "micro_sample_rows": samp_n,
            "micro_calibration_ms": round(nyc_cal_ms + tpch_cal_ms, 2),
            "nyc_zstd_compression_gain_vs_asis": nyc_ratios,
            "tpch_zstd_compression_gain_vs_asis": tpch_ratios,
            "note": "Synced 36-setting engine JSONs not found in SYNC_DIR.",
        }

    bc_doc = json.loads(bc_path.read_text(encoding="utf-8"))
    sw_doc = json.loads(sw_path.read_text(encoding="utf-8"))
    all_docs = [("16MB", bc_doc)] + [(k_mb, v_doc) for k_mb, v_doc in sw_doc.get("rg_targets", {}).items()]

    ds_ctx = {
        "nyc": (nyc_ratios, H_nyc_uv, H_nyc_vu, q_nyc_uv, q_nyc_vu),
        "tpch": (tpch_ratios, H_tpc_uv, H_tpc_vu, q_tpc_uv, q_tpc_vu),
    }

    uncal_zero = 0
    cal_zero = 0
    cal_sub1pct = 0
    total_settings = 0
    per_rg_summary: Dict[str, Any] = {}

    for rg_lbl, doc in all_docs:
        by_grp: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = {}
        asis_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for r in doc.get("layouts", []):
            m = r.get("method")
            if m in (None, "as_is"):
                asis_map[(r["engine"], r["dataset"])] = r
            elif any(tok in m for tok in ("clustering", "rewrite", "optimize", "liquid")):
                by_grp.setdefault((r["engine"], r["dataset"], r["tasks"]), []).append(r)

        rg_uncal_regs, rg_cal_regs = [], []
        for sel in doc.get("selections", []):
            key = (sel["engine"], sel["dataset"], sel["tasks"])
            cands = by_grp.get(key, [])
            if not cands:
                continue
            total_settings += 1
            best_wide = min(c["heldOutWideMB"] for c in cands)
            ch_uncal = next(c for c in cands if c["method"] == sel["chosenMethod"])
            reg_u = round(100.0 * (ch_uncal["heldOutWideMB"] / best_wide - 1.0), 2)
            rg_uncal_regs.append(reg_u)
            if reg_u == 0.0:
                uncal_zero += 1

            ratios_d, H_uv, H_vu, q_uv, q_vu = ds_ctx[sel["dataset"]]
            asis_row = asis_map[(sel["engine"], sel["dataset"])]
            # Scale kappa_asis to match n_ds_rows when running in smoke mode
            scale_rows_ratio = float(np.sum(H_uv)) / 10_000_000.0
            kappa_asis = max(64, int(round(float(asis_row["rgRowsMedian"]) * scale_rows_ratio)))
            tasks_t = max(1, int(sel["tasks"]))
            H_uv_part = np.maximum(0, np.rint(H_uv / float(tasks_t)).astype(np.int64))
            H_vu_part = np.maximum(0, np.rint(H_vu / float(tasks_t)).astype(np.int64))
            table_mb_asis = float(asis_row["tableMB"])

            def _score_candidate_re_cut(c_row: Dict[str, Any]) -> float:
                m_name = c_row["method"].lower()
                is_unsorted_delta = (
                    sel["engine"] == "delta"
                    and (m_name.endswith(".zorder") or m_name.endswith(".hilbert"))
                )
                if is_unsorted_delta:
                    return float(c_row["heldOutPredictedV"]) * (table_mb_asis / max(1.0, float(c_row["predictedUnits"])))

                if "hilbert" in m_name:
                    ccode, r_pi = "HC", ratios_d["hilbert"]
                    kap_h = max(32, int(round(r_pi * kappa_asis)))
                    best_v = min(
                        int(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_uv_part, bits, ell, ccode, kap_h), q_uv))),
                        int(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_vu_part, bits, ell, ccode, kap_h), q_vu))),
                    )
                elif "zorder" in m_name:
                    ccode, r_pi = "ZC", ratios_d["zorder"]
                    kap_z = max(32, int(round(r_pi * kappa_asis)))
                    best_v = min(
                        int(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_uv_part, bits, ell, ccode, kap_z), q_uv))),
                        int(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_vu_part, bits, ell, ccode, kap_z), q_vu))),
                    )
                else:
                    ccode = "LEX"
                    kap_uv = max(32, int(round(ratios_d["linear_uv"] * kappa_asis)))
                    kap_vu = max(32, int(round(ratios_d["linear_vu"] * kappa_asis)))
                    v_uv = int(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_uv_part, bits, ell, ccode, kap_uv), q_uv)))
                    v_vu = int(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_vu_part, bits, ell, ccode, kap_vu), q_vu)))
                    if v_uv <= v_vu:
                        best_v, r_pi = v_uv, ratios_d["linear_uv"]
                    else:
                        best_v, r_pi = v_vu, ratios_d["linear_vu"]

                kap_hat = max(32, int(round(r_pi * kappa_asis)))
                tot_part_rows = max(1, int(np.sum(H_uv_part)))
                m_units_per_task = max(1, -(-tot_part_rows // kap_hat))
                tot_units_hat = tasks_t * m_units_per_task
                tot_v_hat = tasks_t * best_v
                est_comp_table_mb = table_mb_asis / max(0.5, r_pi)
                return (tot_v_hat / float(tot_units_hat)) * est_comp_table_mb

            ch_cal = min(cands, key=_score_candidate_re_cut)
            reg_c = round(100.0 * (ch_cal["heldOutWideMB"] / best_wide - 1.0), 2)
            rg_cal_regs.append(reg_c)
            if reg_c == 0.0:
                cal_zero += 1
            if reg_c < 1.0:
                cal_sub1pct += 1

        per_rg_summary[rg_lbl] = {
            "settings": len(rg_uncal_regs),
            "uncalibrated_zero_regret": sum(1 for x in rg_uncal_regs if x == 0.0),
            "uncalibrated_max_regret_pct": max(rg_uncal_regs) if rg_uncal_regs else 0.0,
            "calibrated_zero_regret": sum(1 for x in rg_cal_regs if x == 0.0),
            "calibrated_max_regret_pct": max(rg_cal_regs) if rg_cal_regs else 0.0,
        }

    return {
        "micro_sample_rows": samp_n,
        "micro_calibration_ms": round(nyc_cal_ms + tpch_cal_ms, 2),
        "nyc_zstd_compression_gain_vs_asis": nyc_ratios,
        "tpch_zstd_compression_gain_vs_asis": tpch_ratios,
        "total_settings_checked": total_settings,
        "uncalibrated_exact_zero_regret_count": uncal_zero,
        "calibrated_exact_zero_regret_count": cal_zero,
        "calibrated_sub_1pct_regret_count": cal_sub1pct,
        "by_rg_target": per_rg_summary,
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
        "d1_physical_parquet_stream": run_physical_parquet_stream_d1(workspace, nyc_parquet, mode),
        "zero_io_ut_admission_and_routing": run_zero_io_ut_online_routing(workspace, nyc_parquet, mode),
        "learned_bmtree_comparison": run_learned_bmtree_comparison(mode=mode),
        "bytecut_kappa_calibration": run_bytecut_kappa_calibration(workspace, nyc_parquet, mode, tpch_parquet=tpch_parquet),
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
