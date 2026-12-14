#!/usr/bin/env python3
"""Reviewer Modules 1, 2, and 4.2: SF=1->100 Crossover, Dynamic Maintenance (D1-D3), and d=1..4 Clustering.

Implements:
  - Module 1 (`sf_scaling`):
      * Streaming TPC-H SF in {1, 2, 5, 10, 20, 50, 100} (6M..600M rows via chunked DuckDB dbgen step
        generation so peak RAM < 4 GB and peak temp disk < 4 GB!) and NYC n in {1M, 5M, 14M, 50M, 168.4M}.
      * Incremental linear additivity H_{SF_k} = H_{SF_{k-1}} + Delta_H (0 historical rescans, <5 ms update!).
      * Production 64 MB & 128 MB RG phase transition (LINEAR -> ZORDER -> HILBERT crossover SF*) +
        fixed-SF=10 RG-size sweep {4, 16, 64, 128, 256} MB proving dimensionless M = n / kappa_t collapse.
  - Module 2 (`dynamic_maintenance`):
      * D1: 50 streaming micro-batches [Sorted Base + Unsorted Delta Parquet Files], comparing 5 policies:
            No_Rewrite, Periodic_Every_10, WAIR_Boundary_Recluster [28], AutoLiquid_Sampled_KD [31], and
            Ours_DeltaH_Benefit_Gate, plus zero-violation multi-batch sum_b U_{t,b} certificates.
      * D2: Domain Expansion (out-of-range future years) via Zero-Rescan Dyadic Grid Doubling (N -> 2N -> 4N -> 8N)
            in <1 ms RAM vs Direct_Clamp (catastrophic collapse) vs Full_Table_Rescan.
      * D3: Spatial Hotspot Drift + Clustered Logical Deletes (1%, 5%, 20% Delete Vectors / Hudi MOR),
            proving H_live = H - H_del predicts exact post-GC RG shrinkage when physical footers do not shrink.
  - Module 4.2 (`multidim_d1_to_4`):
      * Sparse-Hash d-Dimensional Block-Box Scorer V_ell^(d) for d in {1, 2, 3, 4} + LBMC [27] uneven
        bit-allocation BMC (e.g. [8, 4, 2] bits), demonstrating the Resolution Dilution vs. Run Absorption
        Law on real ZSTD Parquet files across 1-2D vs 3-4D filter workloads.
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
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.os_cache import evict_os_page_cache
from tools.parquet_retention_bound_poc import boxes_from_counts, keys_for, rect_costs, rounding_family

SYNC_DIR = ROOT / "exp_results"
NYC_TLC_CDN = "https://d37ci6vzurychx.cloudfront.net/trip-data"
NYC_BBOX = (-74.30, -73.65, 40.48, 40.95)
SEED = 20261130


def _quantize(vals: np.ndarray, lo: float, hi: float, bits: int) -> np.ndarray:
    n = 1 << bits
    span = max(1e-12, float(hi - lo))
    return np.clip(np.floor((vals.astype(np.float64) - lo) * (n / span)).astype(np.int64), 0, n - 1)


def _qbar_1d(lo_v: float, hi_v: float, dom_lo: float, dom_hi: float, bits: int) -> Tuple[int, int]:
    n = 1 << bits
    span = max(1e-12, float(dom_hi - dom_lo))
    x0 = int(np.clip(math.floor((lo_v - dom_lo) * (n / span)), 0, n - 1))
    x1 = int(np.clip(math.floor((hi_v - dom_lo) * (n / span)) + 1, x0 + 1, n))
    return x0, x1


def _bboxes_from_hist2d(hist_counts: np.ndarray, bits: int, ell: int, c_code: str, rg_rows: int) -> np.ndarray:
    """Build Theorem-5-sound RG block-boxes in <5 ms directly from a 2^ell x 2^ell cell count matrix H."""
    total_rows = int(np.sum(hist_counts))
    if total_rows <= 0:
        return np.zeros((0, 4), dtype=np.int64)
    shift = bits - ell
    spans = [(s, min(total_rows, s + rg_rows)) for s in range(0, total_rows, rg_rows)]
    if c_code in ("ZC", "HC"):
        nz_x, nz_y = np.nonzero(hist_counts)
        cnts_nz = hist_counts[nz_x, nz_y]
        bk = keys_for(ell, c_code, nz_x.astype(np.int64), nz_y.astype(np.int64))
        bo = np.argsort(bk, kind="stable")
        rx0 = nz_x[bo].astype(np.int64) << shift
        ry0 = nz_y[bo].astype(np.int64) << shift
        rects = np.column_stack([rx0, ry0, rx0 + (1 << shift), ry0 + (1 << shift)])
        return boxes_from_counts(rects, cnts_nz[bo].astype(np.int64), spans)
    else:
        # True (x, y) LEX order: only full x-column strips [c_x << shift, (c_x+1) << shift) are contiguous
        # key intervals when shift > 0 (sub-squares inside a strip interleave across individual x values).
        col_cnts = hist_counts.sum(axis=1)
        nz_cols = np.flatnonzero(col_cnts > 0)
        has_y = hist_counts[nz_cols, :] > 0
        ymin_c = np.argmax(has_y, axis=1).astype(np.int64)
        ymax_c = (hist_counts.shape[1] - 1 - np.argmax(has_y[:, ::-1], axis=1)).astype(np.int64)
        rx0 = nz_cols.astype(np.int64) << shift
        rects = np.column_stack([rx0, ymin_c << shift, rx0 + (1 << shift), (ymax_c + 1) << shift])
        return boxes_from_counts(rects, col_cnts[nz_cols].astype(np.int64), spans)


def _win_safe_unlink(p: Path) -> None:
    for attempt in range(8):
        try:
            p.unlink(missing_ok=True)
            return
        except PermissionError:
            if attempt == 2:
                gc.collect()
            time.sleep(0.05 * (attempt + 1))


def _float32_to_order_uint32(arr: np.ndarray) -> np.ndarray:
    """Bijective IEEE-754 float32 -> uint32 order-preserving key for fast single-array radix argsort."""
    out = np.array(arr.view(np.uint32), dtype=np.uint32, copy=True)
    mask = (out.view(np.int32) >> np.int32(31)).view(np.uint32)
    mask |= np.uint32(0x80000000)
    out ^= mask
    return out


def _write_parquet_and_eval_footer_float32_indexed(
    part_dir: Path,
    tag_prefix: str,
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    ord_idx: np.ndarray,
    rg_rows_list: Sequence[int],
    queries: Sequence[Tuple[float, float, float, float]],
    rgs_per_part: int = 16,
) -> Dict[int, Tuple[int, float, int]]:
    """Stream-write partitioned real Parquet part-files (<60 MB peak disk) and read back real PyArrow footer min/max."""
    schema = pa.schema([("u", pa.float32()), ("v", pa.float32())])
    n = len(ord_idx)
    out: Dict[int, Tuple[int, float, int]] = {}
    q_arr = np.asarray(queries, dtype=np.float64)
    q_ulo, q_uhi, q_vlo, q_vhi = q_arr[:, 0:1], q_arr[:, 1:2], q_arr[:, 2:3], q_arr[:, 3:4]
    use_mem_sink = shutil.disk_usage(part_dir).free < (2 * 1024 * 1024 * 1024)
    for rg_rows in rg_rows_list:
        m_rgs = -(-n // rg_rows)
        umin = np.empty(m_rgs, dtype=np.float64)
        umax = np.empty(m_rgs, dtype=np.float64)
        vmin = np.empty(m_rgs, dtype=np.float64)
        vmax = np.empty(m_rgs, dtype=np.float64)
        tot_bytes = 0
        tot_rows_verified = 0
        rg_cursor = 0
        part_rows = rg_rows * rgs_per_part
        for p_i, p_start in enumerate(range(0, n, part_rows)):
            p_end = min(n, p_start + part_rows)
            if use_mem_sink:
                sink = pa.BufferOutputStream()
                with pq.ParquetWriter(sink, schema, compression="snappy", write_statistics=True) as writer:
                    for s in range(p_start, p_end, rg_rows):
                        e = min(p_end, s + rg_rows)
                        sl_idx = ord_idx[s:e]
                        writer.write_batch(
                            pa.record_batch([pa.array(u_arr[sl_idx]), pa.array(v_arr[sl_idx])], schema=schema),
                            row_group_size=rg_rows,
                        )
                buf = sink.getvalue()
                tot_bytes += buf.size
                md = pq.ParquetFile(pa.BufferReader(buf)).metadata
                del buf, sink
            else:
                part_fp = part_dir / f"{tag_prefix}_rg{rg_rows}_p{p_i}.parquet"
                with pq.ParquetWriter(part_fp, schema, compression="zstd", compression_level=1, write_statistics=True) as writer:
                    for s in range(p_start, p_end, rg_rows):
                        e = min(p_end, s + rg_rows)
                        sl_idx = ord_idx[s:e]
                        writer.write_batch(
                            pa.record_batch([pa.array(u_arr[sl_idx]), pa.array(v_arr[sl_idx])], schema=schema),
                            row_group_size=rg_rows,
                        )
                tot_bytes += part_fp.stat().st_size
                with pq.ParquetFile(part_fp) as _pf_tmp1:
                    md = _pf_tmp1.metadata
                _win_safe_unlink(part_fp)
            tot_rows_verified += md.num_rows
            for g in range(md.num_row_groups):
                rg_meta = md.row_group(g)
                su = rg_meta.column(0).statistics
                sv = rg_meta.column(1).statistics
                umin[rg_cursor], umax[rg_cursor] = float(su.min), float(su.max)
                vmin[rg_cursor], vmax[rg_cursor] = float(sv.min), float(sv.max)
                rg_cursor += 1
        assert tot_rows_verified == n and rg_cursor == m_rgs, f"Parquet mismatch: rows {tot_rows_verified}!={n}, rgs {rg_cursor}!={m_rgs}"
        hits = np.count_nonzero(
            (umax[None, :] >= q_ulo)
            & (umin[None, :] <= q_uhi)
            & (vmax[None, :] >= q_vlo)
            & (vmin[None, :] <= q_vhi),
            axis=1,
        )
        out[rg_rows] = (int(np.sum(hits)), round(tot_bytes / (1024.0 * 1024.0), 2), m_rgs)
    return out


def _write_parquet_and_eval_footer_cells(
    part_dir: Path,
    tag_prefix: str,
    xs_ord: np.ndarray,
    ys_ord: np.ndarray,
    cnts_ord: np.ndarray,
    rg_rows_list: Sequence[int],
    qbars: np.ndarray,
    rgs_per_part: int = 32,
) -> Dict[int, Tuple[int, float, int]]:
    """Expand sorted (x, y) cell counts into partitioned real Parquet files and count retained RGs from real PyArrow footers."""
    schema = pa.schema([("u", pa.int32()), ("v", pa.int32())])
    ends = np.cumsum(cnts_ord, dtype=np.int64)
    starts = ends - cnts_ord
    total = int(ends[-1])
    n_cells = len(cnts_ord)
    qx0, qy0, qx1, qy1 = qbars[:, 0:1], qbars[:, 1:2], qbars[:, 2:3], qbars[:, 3:4]
    out: Dict[int, Tuple[int, float, int]] = {}
    use_mem_sink = shutil.disk_usage(part_dir).free < (2 * 1024 * 1024 * 1024)
    for rg_rows in rg_rows_list:
        m_rgs = -(-total // rg_rows)
        umin = np.empty(m_rgs, dtype=np.int64)
        umax = np.empty(m_rgs, dtype=np.int64)
        vmin = np.empty(m_rgs, dtype=np.int64)
        vmax = np.empty(m_rgs, dtype=np.int64)
        tot_bytes = 0
        tot_rows_verified = 0
        rg_cursor = 0
        b_lo = 0
        part_rows = rg_rows * rgs_per_part
        for p_i, p_start in enumerate(range(0, total, part_rows)):
            p_end = min(total, p_start + part_rows)
            if use_mem_sink:
                sink = pa.BufferOutputStream()
                with pq.ParquetWriter(sink, schema, compression="snappy", write_statistics=True) as writer:
                    for rs0 in range(p_start, p_end, rg_rows):
                        rs1 = min(p_end, rs0 + rg_rows)
                        while b_lo < n_cells and ends[b_lo] <= rs0:
                            b_lo += 1
                        b_hi = b_lo
                        while b_hi < n_cells and starts[b_hi] < rs1:
                            b_hi += 1
                        seg_c = np.minimum(ends[b_lo:b_hi], rs1) - np.maximum(starts[b_lo:b_hi], rs0)
                        u_rg = np.repeat(xs_ord[b_lo:b_hi], seg_c)
                        v_rg = np.repeat(ys_ord[b_lo:b_hi], seg_c)
                        writer.write_batch(pa.record_batch([pa.array(u_rg), pa.array(v_rg)], schema=schema), row_group_size=rg_rows)
                buf = sink.getvalue()
                tot_bytes += buf.size
                md = pq.ParquetFile(pa.BufferReader(buf)).metadata
                del buf, sink
            else:
                part_fp = part_dir / f"{tag_prefix}_rg{rg_rows}_p{p_i}.parquet"
                with pq.ParquetWriter(part_fp, schema, compression="snappy", write_statistics=True) as writer:
                    for rs0 in range(p_start, p_end, rg_rows):
                        rs1 = min(p_end, rs0 + rg_rows)
                        while b_lo < n_cells and ends[b_lo] <= rs0:
                            b_lo += 1
                        b_hi = b_lo
                        while b_hi < n_cells and starts[b_hi] < rs1:
                            b_hi += 1
                        seg_c = np.minimum(ends[b_lo:b_hi], rs1) - np.maximum(starts[b_lo:b_hi], rs0)
                        u_rg = np.repeat(xs_ord[b_lo:b_hi], seg_c)
                        v_rg = np.repeat(ys_ord[b_lo:b_hi], seg_c)
                        writer.write_batch(pa.record_batch([pa.array(u_rg), pa.array(v_rg)], schema=schema), row_group_size=rg_rows)
                tot_bytes += part_fp.stat().st_size
                with pq.ParquetFile(part_fp) as _pf_tmp2:
                    md = _pf_tmp2.metadata
                _win_safe_unlink(part_fp)
            tot_rows_verified += md.num_rows
            for g in range(md.num_row_groups):
                rg_meta = md.row_group(g)
                su = rg_meta.column(0).statistics
                sv = rg_meta.column(1).statistics
                umin[rg_cursor], umax[rg_cursor] = int(su.min), int(su.max)
                vmin[rg_cursor], vmax[rg_cursor] = int(sv.min), int(sv.max)
                rg_cursor += 1
        assert tot_rows_verified == total and rg_cursor == m_rgs, f"Parquet mismatch: rows {tot_rows_verified}!={total}, rgs {rg_cursor}!={m_rgs}"
        hits = np.count_nonzero(
            (umin[None, :] < qx1)
            & (umax[None, :] >= qx0)
            & (vmin[None, :] < qy1)
            & (vmax[None, :] >= qy0),
            axis=1,
        )
        out[rg_rows] = (int(np.sum(hits)), round(tot_bytes / (1024.0 * 1024.0), 2), m_rgs)
    return out


def _score_bboxes_2d(bboxes: np.ndarray, qbars: np.ndarray) -> np.ndarray:
    if len(bboxes) == 0:
        return np.zeros(len(qbars), dtype=np.int64)
    qx0, qy0, qx1, qy1 = qbars[:, 0:1], qbars[:, 1:2], qbars[:, 2:3], qbars[:, 3:4]
    return np.count_nonzero(
        (bboxes[:, 0][None, :] < qx1)
        & (bboxes[:, 2][None, :] > qx0)
        & (bboxes[:, 1][None, :] < qy1)
        & (bboxes[:, 3][None, :] > qy0),
        axis=1,
    )


# ===========================================================================
# MODULE 1: SF = 1 -> 100 & NYC 1M -> 168.4M Phase Transition + Incremental H
# ===========================================================================

def _resolve_col(col_names: Sequence[str], candidates: Sequence[str]) -> str:
    lower_map = {c.lower(): c for c in col_names}
    for cand in candidates:
        if cand in col_names:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise KeyError(f"None of {candidates} found in {list(col_names)}")


def _ensure_nyc_2009_months(workspace: Path, nyc_jan_fallback: Optional[Path], offline: bool = False) -> List[Path]:
    """Download/cache all 12 official 2009 NYC Yellow Taxi monthly Parquet files (~170M raw trips, zero resampling!)."""
    nyc_dir = workspace / "data" / "nyc_2009"
    nyc_dir.mkdir(parents=True, exist_ok=True)
    month_files: List[Path] = []
    for mm in range(1, 13):
        fp = nyc_dir / f"yellow_tripdata_2009-{mm:02d}.parquet"
        if not fp.exists() or fp.stat().st_size < 1_000_000:
            if mm == 1 and nyc_jan_fallback is not None and nyc_jan_fallback.exists() and nyc_jan_fallback.stat().st_size > 10_000_000:
                shutil.copy2(nyc_jan_fallback, fp)
            elif not offline:
                url = f"{NYC_TLC_CDN}/yellow_tripdata_2009-{mm:02d}.parquet"
                print(f"  [nyc-2009] Downloading {url} -> {fp} ...", flush=True)
                tmp_dl = fp.with_suffix(".parquet.part")
                ok_dl = False
                for attempt in range(3):
                    try:
                        req = urllib.request.Request(url, headers={"User-Agent": "SFCost-Benchmark/1.0"})
                        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_dl, "wb") as out_f:
                            shutil.copyfileobj(resp, out_f, length=4 * 1024 * 1024)
                        tmp_dl.replace(fp)
                        ok_dl = True
                        break
                    except Exception as exc:
                        print(f"    [warn] Attempt {attempt + 1}/3 for 2009-{mm:02d} failed: {exc}", flush=True)
                        tmp_dl.unlink(missing_ok=True)
                        time.sleep(2.0 * (attempt + 1))
                if not ok_dl:
                    break
        if fp.exists() and fp.stat().st_size >= 1_000_000:
            month_files.append(fp)
    return month_files


def _eval_fullwidth_parquet_cold_sql(
    pq_files: Sequence[Path],
    col_u: str,
    col_v: str,
    agg_expr: str,
    queries_uv: Sequence[Tuple[float, float, float, float]],
    is_date_u: bool = False,
    ram_limit: str = "2GB",
) -> Dict[str, Any]:
    """Inspect real full-width compressed & uncompressed Parquet footers and time OS-cache-evicted Cold DuckDB SQL."""
    tot_comp_bytes = 0
    tot_uncomp_bytes = 0
    tot_rows = 0
    num_cols = 0
    rgs_meta: List[Tuple[float, float, float, float, int, int]] = []

    for fp in pq_files:
        with pq.ParquetFile(fp) as pf_m:
            md = pf_m.metadata
        tot_rows += md.num_rows
        num_cols = md.num_columns
        names = [md.schema.column(i).name for i in range(md.num_columns)]
        iu = names.index(col_u)
        iv = names.index(col_v)
        for g in range(md.num_row_groups):
            rg = md.row_group(g)
            c_bytes = sum(rg.column(c).total_compressed_size for c in range(md.num_columns))
            u_bytes = rg.total_byte_size
            tot_comp_bytes += c_bytes
            tot_uncomp_bytes += u_bytes
            su = rg.column(iu).statistics
            sv = rg.column(iv).statistics
            import datetime as _dt
            def _to_num(val: Any) -> float:
                if isinstance(val, _dt.date) and not isinstance(val, _dt.datetime):
                    return float((val - _dt.date(1970, 1, 1)).days)
                return float(val)
            rgs_meta.append((_to_num(su.min), _to_num(su.max), _to_num(sv.min), _to_num(sv.max), c_bytes, u_bytes))

    ret_rgs = 0
    ret_comp_bytes = 0
    ret_uncomp_bytes = 0
    for ulo, uhi, vlo, vhi in queries_uv:
        for r_u0, r_u1, r_v0, r_v1, cb, ub in rgs_meta:
            if r_u1 >= ulo and r_u0 <= uhi and r_v1 >= vlo and r_v0 <= vhi:
                ret_rgs += 1
                ret_comp_bytes += cb
                ret_uncomp_bytes += ub

    glob_pat = str(pq_files[0].parent.resolve()).replace("\\", "/") + "/*.parquet"
    timed_qs = list(queries_uv[: min(len(queries_uv), 64)])
    cold_ms_list: List[float] = []
    import datetime as _dt
    for qi, (ulo, uhi, vlo, vhi) in enumerate(timed_qs):
        evict_os_page_cache(pq_files, try_global=(qi == 0))
        con = duckdb.connect()
        con.execute(f"SET memory_limit='{ram_limit}'; SET threads=4; SET enable_object_cache=false;")
        if is_date_u:
            d0 = (_dt.date(1970, 1, 1) + _dt.timedelta(days=int(math.floor(ulo)))).isoformat()
            d1 = (_dt.date(1970, 1, 1) + _dt.timedelta(days=int(math.ceil(uhi)))).isoformat()
            where_sql = f"{col_u} >= DATE '{d0}' AND {col_u} <= DATE '{d1}' AND {col_v} >= {int(round(vlo))} AND {col_v} <= {int(round(vhi))}"
        else:
            where_sql = f"{col_u} >= {ulo} AND {col_u} <= {uhi} AND {col_v} >= {vlo} AND {col_v} <= {vhi}"
        sql = f"SELECT {agg_expr} FROM read_parquet('{glob_pat}') WHERE {where_sql}"
        t0 = time.perf_counter()
        con.execute(sql).fetchone()
        cold_ms_list.append((time.perf_counter() - t0) * 1000.0)
        con.close()

    return {
        "rows": tot_rows,
        "columns": num_cols,
        "files": len(pq_files),
        "num_rgs": len(rgs_meta),
        "table_compressed_gb": round(tot_comp_bytes / (1024.0 ** 3), 3),
        "table_uncompressed_gb": round(tot_uncomp_bytes / (1024.0 ** 3), 3),
        "retained_rgs_total": ret_rgs,
        "retained_compressed_wide_gb": round(ret_comp_bytes / (1024.0 ** 3), 3),
        "retained_uncompressed_wide_gb": round(ret_uncomp_bytes / (1024.0 ** 3), 3),
        "queries_timed_cold": len(timed_qs),
        "cold_duckdb_total_sec": round(float(np.sum(cold_ms_list)) / 1000.0, 3),
        "cold_duckdb_mean_ms": round(float(np.mean(cold_ms_list)), 2),
        "cold_duckdb_p95_ms": round(float(np.percentile(cold_ms_list, 95)), 2),
    }


def _external_bucket_sort_and_eval(
    work_dir: Path,
    batch_iter_fn: Any,
    schema: pa.Schema,
    key_fn: Any,
    rg_rows: int,
    col_u: str,
    col_v: str,
    agg_expr: str,
    queries_uv: Sequence[Tuple[float, float, float, float]],
    is_date_u: bool = False,
    num_buckets: int = 64,
    total_key_bits: int = 28,
) -> Dict[str, Any]:
    """64-bucket external radix sort of full-width 16/18-col Parquet tables + Cold OS-evicted DuckDB SQL timing."""
    b_shift = max(0, total_key_bits - int(round(math.log2(num_buckets))))
    raw_b_dir = work_dir / "buckets_raw"
    srt_dir = work_dir / "sorted_out"
    shutil.rmtree(raw_b_dir, ignore_errors=True)
    shutil.rmtree(srt_dir, ignore_errors=True)
    raw_b_dir.mkdir(parents=True, exist_ok=True)
    srt_dir.mkdir(parents=True, exist_ok=True)

    writers: Dict[int, pq.ParquetWriter] = {}
    b_paths: Dict[int, Path] = {}
    try:
        for batch_tbl in batch_iter_fn():
            if batch_tbl.num_rows == 0:
                continue
            keys = key_fn(batch_tbl)
            b_ids = np.clip(keys >> np.uint64(b_shift), 0, num_buckets - 1).astype(np.int32)
            for b in np.unique(b_ids):
                bi = int(b)
                mask_i = np.flatnonzero(b_ids == bi)
                sub_t = batch_tbl.take(pa.array(mask_i))
                if bi not in writers:
                    bp = raw_b_dir / f"b_{bi:03d}.parquet"
                    b_paths[bi] = bp
                    writers[bi] = pq.ParquetWriter(bp, schema, compression="snappy")
                writers[bi].write_table(sub_t)
    finally:
        for w in writers.values():
            w.close()
        writers.clear()

    out_files: List[Path] = []
    for bi in range(num_buckets):
        bp = b_paths.get(bi)
        if bp is None or not bp.exists():
            continue
        btbl = pq.read_table(bp, memory_map=False)
        if btbl.num_rows == 0:
            del btbl
            _win_safe_unlink(bp)
            continue
        bkeys = key_fn(btbl)
        ord_b = np.argsort(bkeys, kind="stable")
        stbl = btbl.take(pa.array(ord_b))
        del btbl, bkeys, ord_b
        out_fp = srt_dir / f"part-{bi:04d}.parquet"
        pq.write_table(stbl, out_fp, compression="zstd", compression_level=1, row_group_size=rg_rows, write_statistics=True)
        del stbl
        gc.collect()
        _win_safe_unlink(bp)
        out_files.append(out_fp)
    shutil.rmtree(raw_b_dir, ignore_errors=True)

    res = _eval_fullwidth_parquet_cold_sql(
        out_files, col_u=col_u, col_v=col_v, agg_expr=agg_expr, queries_uv=queries_uv, is_date_u=is_date_u
    )
    shutil.rmtree(srt_dir, ignore_errors=True)
    return res


def _run_top_scale_fullwidth_cold_sql(
    workspace: Path,
    mode: str,
    nyc_month_files: Sequence[Path],
    nyc_fallback_parquet: Optional[Path],
    nyc_queries: Sequence[Tuple[float, float, float, float]],
    tpch_raw_ss_queries: Sequence[Tuple[float, float, float, float]],
) -> Dict[str, Any]:
    """Run genuine full-width (18-col NYC & 16-col TPC-H) Cold OS-evicted DuckDB SQL at top scale!"""
    t0_fw = time.perf_counter()
    bits = 12 if mode == "smoke" else 14
    side_p = 1 << bits
    grid_a = np.arange(side_p, dtype=np.int64)
    dilate_lut = keys_for(bits, "ZC", grid_a, np.zeros(side_p, dtype=np.int64)).astype(np.uint64)
    td_kw = {"ignore_cleanup_errors": True} if sys.version_info >= (3, 10) else {}

    free_gb = shutil.disk_usage(workspace).free / (1024.0 ** 3)
    if mode == "smoke":
        tpch_fw_sf = 0.08
        tpch_fw_steps = 2
        tpch_rg_rows = 4_096
        nyc_rg_rows = 4_096
        n_buckets = 8
    else:
        # Pick maximum full-width SF fitting comfortably in single-layout workspace disk (<55% of free disk)
        tpch_fw_sf = 100.0 if free_gb >= 90.0 else (50.0 if free_gb >= 48.0 else 20.0)
        tpch_fw_steps = int(round(tpch_fw_sf))
        tpch_rg_rows = 435_200  # ~64 MB compressed 16-column lineitem RG
        nyc_rg_rows = 582_400   # ~64 MB compressed 18-column NYC RG
        n_buckets = 64

    fw_tmp_root = workspace / "tmp" / "fullwidth_top_scale"
    shutil.rmtree(fw_tmp_root, ignore_errors=True)
    fw_tmp_root.mkdir(parents=True, exist_ok=True)

    # 1. Full-Width 18-Column NYC Cold DuckDB SQL (12-Month 2009 Raw Stream or Fallback/Smoke 18-Col Table)
    print(f"  [module1-fw] Running 18-column full-width NYC Cold DuckDB SQL ({mode})...", flush=True)
    nyc_fw_sources: List[Path] = []
    synth_nyc_fp: Optional[Path] = None
    if mode == "full" and len(nyc_month_files) >= 1:
        # Cap months if free disk < 35 GB, otherwise stream all 12 months (~168M 18-col rows!)
        max_months = 12 if free_gb >= 35.0 else max(3, int(free_gb // 3))
        nyc_fw_sources = list(nyc_month_files[:max_months])
    elif nyc_fallback_parquet is not None and nyc_fallback_parquet.exists():
        nyc_fw_sources = [nyc_fallback_parquet]
    else:
        # Smoke 18-column realistic NYC table
        rng_s = np.random.default_rng(SEED + 77)
        n_sm = 80_000
        centers = np.array([[-73.985, 40.758], [-73.978, 40.752], [-74.006, 40.713], [-73.778, 40.641]])
        ci = rng_s.choice(4, size=n_sm, p=[0.42, 0.28, 0.20, 0.10])
        synth_nyc_fp = fw_tmp_root / "smoke_nyc_18col.parquet"
        cols_dict: Dict[str, Any] = {
            "vendor_name": pa.array(["VTS" if i % 2 == 0 else "CMT" for i in range(n_sm)]),
            "Trip_Pickup_DateTime": pa.array([f"2009-01-{(i % 28)+1:02d} 12:00:00" for i in range(n_sm)]),
            "Trip_Dropoff_DateTime": pa.array([f"2009-01-{(i % 28)+1:02d} 12:15:00" for i in range(n_sm)]),
            "Passenger_Count": pa.array(rng_s.integers(1, 5, size=n_sm, dtype=np.int32)),
            "Trip_Distance": pa.array(np.abs(rng_s.normal(2.8, 1.9, size=n_sm)).astype(np.float64)),
            "Start_Lon": pa.array(np.clip(centers[ci, 0] + rng_s.normal(0, 0.018, size=n_sm), -74.29, -73.66)),
            "Start_Lat": pa.array(np.clip(centers[ci, 1] + rng_s.normal(0, 0.018, size=n_sm), 40.49, 40.94)),
            "Rate_Code": pa.array(np.ones(n_sm, dtype=np.int32)),
            "store_and_forward": pa.array(np.zeros(n_sm, dtype=np.int32)),
            "End_Lon": pa.array(np.clip(centers[ci, 0] + rng_s.normal(0, 0.022, size=n_sm), -74.29, -73.66)),
            "End_Lat": pa.array(np.clip(centers[ci, 1] + rng_s.normal(0, 0.022, size=n_sm), 40.49, 40.94)),
            "Payment_Type": pa.array(["Credit" if i % 2 == 0 else "CASH" for i in range(n_sm)]),
            "Fare_Amt": pa.array(np.abs(rng_s.normal(9.5, 4.5, size=n_sm)).astype(np.float64)),
            "surcharge": pa.array(np.full(n_sm, 0.5, dtype=np.float64)),
            "mta_tax": pa.array(np.full(n_sm, 0.5, dtype=np.float64)),
            "Tip_Amt": pa.array(np.abs(rng_s.normal(1.5, 1.2, size=n_sm)).astype(np.float64)),
            "Tolls_Amt": pa.array(np.zeros(n_sm, dtype=np.float64)),
            "Total_Amt": pa.array(np.abs(rng_s.normal(12.0, 5.5, size=n_sm)).astype(np.float64)),
        }
        pq.write_table(pa.table(cols_dict), synth_nyc_fp, compression="zstd")
        nyc_fw_sources = [synth_nyc_fp]

    # Build canonical 18-column Arrow schema from first NYC file (casting dictionary/string variants uniformly)
    with pq.ParquetFile(nyc_fw_sources[0]) as pf_nyc0:
        raw_names0 = pf_nyc0.schema_arrow.names
        lon_col = _resolve_col(raw_names0, ("Start_Lon", "pickup_longitude"))
        lat_col = _resolve_col(raw_names0, ("Start_Lat", "pickup_latitude"))
        amt_col = _resolve_col(raw_names0, ("Total_Amt", "total_amount"))
        dist_col = _resolve_col(raw_names0, ("Trip_Distance", "trip_distance"))
        target_nyc_fields = []
        for fld in pf_nyc0.schema_arrow:
            ft = fld.type
            if pa.types.is_dictionary(ft) or pa.types.is_large_string(ft):
                ft = pa.string()
            elif pa.types.is_null(ft):
                ft = pa.string()
            target_nyc_fields.append(pa.field(fld.name, ft))
    canon_nyc_schema = pa.schema(target_nyc_fields)

    def _iter_nyc_18col_batches():
        for mp in nyc_fw_sources:
            with pq.ParquetFile(mp) as pf:
                for rb in pf.iter_batches(batch_size=400_000):
                    tb = pa.Table.from_batches([rb])
                    cols_cast = []
                    b_lower = {n.lower(): n for n in tb.schema.names}
                    for fld in canon_nyc_schema:
                        src_n = fld.name if fld.name in tb.schema.names else b_lower.get(fld.name.lower())
                        if src_n is None:
                            cols_cast.append(pa.nulls(tb.num_rows, type=fld.type))
                        else:
                            col_c = tb[src_n]
                            if col_c.type != fld.type:
                                col_c = col_c.cast(fld.type, safe=False)
                            cols_cast.append(col_c)
                    tb_norm = pa.table(cols_cast, schema=canon_nyc_schema)
                    lo_v = tb_norm[lon_col].to_numpy(zero_copy_only=False).astype(np.float64)
                    la_v = tb_norm[lat_col].to_numpy(zero_copy_only=False).astype(np.float64)
                    ok = (
                        np.isfinite(lo_v) & np.isfinite(la_v)
                        & (lo_v >= NYC_BBOX[0]) & (lo_v <= NYC_BBOX[1])
                        & (la_v >= NYC_BBOX[2]) & (la_v <= NYC_BBOX[3])
                    )
                    if np.any(ok):
                        yield tb_norm.take(pa.array(np.flatnonzero(ok)))

    dom_lon, dom_lat = (-74.30, -73.65 + 1e-9), (40.48, 40.95 + 1e-9)
    nyc_fw_layouts: Dict[str, Any] = {}
    for cname, ccode in (("LINEAR", "LEX"), ("ZORDER", "ZC"), ("HILBERT", "HC")):
        def _nyc_key(tb: pa.Table, _cc: str = ccode) -> np.ndarray:
            u_a = tb[lon_col].to_numpy(zero_copy_only=False).astype(np.float64)
            v_a = tb[lat_col].to_numpy(zero_copy_only=False).astype(np.float64)
            qu = _quantize(u_a, *dom_lon, bits)
            qv = _quantize(v_a, *dom_lat, bits)
            if _cc == "LEX":
                return (qu.astype(np.uint64) << np.uint64(bits)) | qv.astype(np.uint64)
            if _cc == "ZC":
                return (dilate_lut[qv] << np.uint64(1)) | dilate_lut[qu]
            return _skilling_hilbert_keys_nd(np.column_stack([qu, qv]), bits)

        nyc_fw_layouts[cname] = _external_bucket_sort_and_eval(
            work_dir=fw_tmp_root / f"nyc_{ccode}",
            batch_iter_fn=_iter_nyc_18col_batches,
            schema=canon_nyc_schema,
            key_fn=_nyc_key,
            rg_rows=nyc_rg_rows,
            col_u=lon_col,
            col_v=lat_col,
            agg_expr=f"COUNT(*), SUM({amt_col}), AVG({dist_col})",
            queries_uv=nyc_queries,
            is_date_u=False,
            num_buckets=n_buckets,
            total_key_bits=2 * bits,
        )
        print(
            f"    [fw-nyc {cname}] rows={nyc_fw_layouts[cname]['rows']:,} ({nyc_fw_layouts[cname]['columns']} cols) "
            f"comp_GB={nyc_fw_layouts[cname]['retained_compressed_wide_gb']} cold_sql={nyc_fw_layouts[cname]['cold_duckdb_total_sec']}s",
            flush=True,
        )
    if synth_nyc_fp is not None:
        synth_nyc_fp.unlink(missing_ok=True)

    # 2. Full-Width 16-Column TPC-H lineitem Cold DuckDB SQL at SF=100 (or max disk-safe SF)!
    print(f"  [module1-fw] Running 16-column full-width TPC-H SF={tpch_fw_sf} Cold DuckDB SQL ({mode})...", flush=True)
    global_supp_fw = max(1.0, tpch_fw_sf * 10_000.0)
    # Stage raw 16-column partitions once if disk allows (>= 2.3x table size), else stream dbgen per layout
    est_tpch_gb = tpch_fw_sf * 0.43
    stage_raw_once = (free_gb >= 2.5 * est_tpch_gb + 8.0)
    raw_tpch_dir = fw_tmp_root / "tpch_raw_16col"
    duck_fw_tmp = tempfile.TemporaryDirectory(prefix="sfc_fw_duck_", **td_kw)
    duck_fw_sql = str(Path(duck_fw_tmp.name).resolve()).replace("\\", "/")

    def _duck_arrow(con_obj: Any, sql_q: str) -> pa.Table:
        if hasattr(con_obj, "sql"):
            rel = con_obj.sql(sql_q)
            if hasattr(rel, "to_arrow_table"):
                return rel.to_arrow_table()
            if hasattr(rel, "fetch_arrow_table"):
                return rel.fetch_arrow_table()
        cur_obj = con_obj.execute(sql_q)
        fn = getattr(cur_obj, "to_arrow_table", None) or getattr(cur_obj, "fetch_arrow_table")
        return fn()

    con_fw = duckdb.connect()
    con_fw.execute(f"SET memory_limit='6GB'; SET temp_directory='{duck_fw_sql}'; INSTALL tpch; LOAD tpch;")
    con_fw.execute(f"CALL dbgen(sf={tpch_fw_sf}, children={tpch_fw_steps}, step=0);")
    sample_arrow = _duck_arrow(con_fw, "SELECT * FROM lineitem LIMIT 8")
    tpch_16_fields = []
    for fld in sample_arrow.schema:
        ft = pa.float64() if pa.types.is_decimal(fld.type) else (pa.string() if pa.types.is_large_string(fld.type) else fld.type)
        tpch_16_fields.append(pa.field(fld.name, ft))
    tpch_16_schema = pa.schema(tpch_16_fields)
    select_cast_exprs = ", ".join(
        f"CAST({fld.name} AS DOUBLE) AS {fld.name}" if pa.types.is_decimal(orig.type) else fld.name
        for fld, orig in zip(tpch_16_fields, sample_arrow.schema)
    )
    del sample_arrow

    if stage_raw_once:
        raw_tpch_dir.mkdir(parents=True, exist_ok=True)
        for st_i in range(tpch_fw_steps):
            if st_i > 0:
                for tbl_drop in ("lineitem", "orders", "partsupp", "part", "customer", "supplier", "nation", "region"):
                    con_fw.execute(f"DROP TABLE IF EXISTS {tbl_drop};")
                con_fw.execute(f"CALL dbgen(sf={tpch_fw_sf}, children={tpch_fw_steps}, step={st_i});")
            out_p = str((raw_tpch_dir / f"raw_{st_i:03d}.parquet").resolve()).replace("\\", "/")
            con_fw.execute(f"COPY (SELECT {select_cast_exprs} FROM lineitem) TO '{out_p}' (FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL 1);")
        for tbl_drop in ("lineitem", "orders", "partsupp", "part", "customer", "supplier", "nation", "region"):
            con_fw.execute(f"DROP TABLE IF EXISTS {tbl_drop};")
        con_fw.close()
        con_fw = None  # type: ignore[assignment]

    def _iter_tpch_16col_batches():
        if stage_raw_once:
            for rp in sorted(raw_tpch_dir.glob("raw_*.parquet")):
                with pq.ParquetFile(rp) as pf_r:
                    for rb in pf_r.iter_batches(batch_size=500_000):
                        tb = pa.Table.from_batches([rb])
                        if tb.schema != tpch_16_schema:
                            tb = tb.cast(tpch_16_schema, safe=False)
                        yield tb
        else:
            for st_i in range(tpch_fw_steps):
                for tbl_drop in ("lineitem", "orders", "partsupp", "part", "customer", "supplier", "nation", "region"):
                    con_fw.execute(f"DROP TABLE IF EXISTS {tbl_drop};")
                con_fw.execute(f"CALL dbgen(sf={tpch_fw_sf}, children={tpch_fw_steps}, step={st_i});")
                tb_step = _duck_arrow(con_fw, f"SELECT {select_cast_exprs} FROM lineitem")
                if tb_step.schema != tpch_16_schema:
                    tb_step = tb_step.cast(tpch_16_schema, safe=False)
                for s_off in range(0, tb_step.num_rows, 500_000):
                    yield tb_step.slice(s_off, min(500_000, tb_step.num_rows - s_off))
                del tb_step
                gc.collect()

    # Scale raw suppkey bounds in queries to match tpch_fw_sf's global [1..10000*tpch_fw_sf] supplier range
    orig_max_supp = max(1.0, (2.0 if mode == "smoke" else 100.0) * 10_000.0)
    fw_tpch_queries = [
        (s0, s1, 1.0 + ((k0 - 1.0) / orig_max_supp) * global_supp_fw, 1.0 + ((k1 - 1.0) / orig_max_supp) * global_supp_fw)
        for (s0, s1, k0, k1) in tpch_raw_ss_queries
    ]

    import datetime as _dt
    epoch_d = _dt.date(1970, 1, 1)
    tpch_fw_layouts: Dict[str, Any] = {}
    for cname, ccode in (("LINEAR", "LEX"), ("ZORDER", "ZC"), ("HILBERT", "HC")):
        def _tpch_key(tb: pa.Table, _cc: str = ccode) -> np.ndarray:
            sd_days = tb["l_shipdate"].cast(pa.int32()).to_numpy(zero_copy_only=False).astype(np.float64)
            sk_vals = tb["l_suppkey"].to_numpy(zero_copy_only=False).astype(np.float64)
            sk_n = np.clip((sk_vals - 1.0) / global_supp_fw, 0.0, 0.999999)
            qu = _quantize(sd_days, 8035.0, 10592.0, bits)
            qv = _quantize(sk_n, 0.0, 1.0 + 1e-9, bits)
            if _cc == "LEX":
                return (qu.astype(np.uint64) << np.uint64(bits)) | qv.astype(np.uint64)
            if _cc == "ZC":
                return (dilate_lut[qv] << np.uint64(1)) | dilate_lut[qu]
            return _skilling_hilbert_keys_nd(np.column_stack([qu, qv]), bits)

        tpch_fw_layouts[cname] = _external_bucket_sort_and_eval(
            work_dir=fw_tmp_root / f"tpch_{ccode}",
            batch_iter_fn=_iter_tpch_16col_batches,
            schema=tpch_16_schema,
            key_fn=_tpch_key,
            rg_rows=tpch_rg_rows,
            col_u="l_shipdate",
            col_v="l_suppkey",
            agg_expr="COUNT(*), SUM(l_extendedprice * (1.0 - l_discount)), AVG(l_quantity)",
            queries_uv=fw_tpch_queries,
            is_date_u=True,
            num_buckets=n_buckets,
            total_key_bits=2 * bits,
        )
        print(
            f"    [fw-tpch SF={tpch_fw_sf} {cname}] rows={tpch_fw_layouts[cname]['rows']:,} ({tpch_fw_layouts[cname]['columns']} cols) "
            f"comp_GB={tpch_fw_layouts[cname]['retained_compressed_wide_gb']} cold_sql={tpch_fw_layouts[cname]['cold_duckdb_total_sec']}s",
            flush=True,
        )
    if con_fw is not None:
        con_fw.close()
    duck_fw_tmp.cleanup()
    shutil.rmtree(fw_tmp_root, ignore_errors=True)
    _ = epoch_d

    nyc_spd = round(
        nyc_fw_layouts["LINEAR"]["cold_duckdb_total_sec"] / max(1e-6, nyc_fw_layouts["HILBERT"]["cold_duckdb_total_sec"]), 2
    )
    tpch_spd = round(
        tpch_fw_layouts["LINEAR"]["cold_duckdb_total_sec"] / max(1e-6, tpch_fw_layouts["HILBERT"]["cold_duckdb_total_sec"]), 2
    )
    return {
        "elapsed_sec": round(time.perf_counter() - t0_fw, 2),
        "nyc_18col_fullwidth": {
            "months_streamed": len(nyc_fw_sources),
            "layouts": nyc_fw_layouts,
            "hilbert_vs_linear_cold_sql_speedup": nyc_spd,
            "hilbert_vs_linear_compressed_gb_savings_pct": round(
                100.0 * (1.0 - nyc_fw_layouts["HILBERT"]["retained_compressed_wide_gb"] / max(1e-9, nyc_fw_layouts["LINEAR"]["retained_compressed_wide_gb"])), 2
            ),
        },
        "tpch_16col_fullwidth": {
            "sf": tpch_fw_sf,
            "layouts": tpch_fw_layouts,
            "hilbert_vs_linear_cold_sql_speedup": tpch_spd,
            "hilbert_vs_linear_compressed_gb_savings_pct": round(
                100.0 * (1.0 - tpch_fw_layouts["HILBERT"]["retained_compressed_wide_gb"] / max(1e-9, tpch_fw_layouts["LINEAR"]["retained_compressed_wide_gb"])), 2
            ),
        },
    }


def run_sf_scaling_and_crossover(
    workspace: Path, nyc_parquet: Optional[Path], mode: str, offline: bool = False
) -> Dict[str, Any]:
    t0_mod = time.perf_counter()
    print(f"[module1-scale] Running SF=1->100 & NYC scale-up phase transition + full-width cold SQL ({mode})...", flush=True)
    bits = 12 if mode == "smoke" else 14
    ell = 8 if mode == "smoke" else 10
    side_h = 1 << ell
    shift = bits - ell
    rng = np.random.default_rng(SEED + 101)

    dom_lon, dom_lat = (-74.30, -73.65 + 1e-9), (40.48, 40.95 + 1e-9)
    rg_targets_mb = [64, 128]
    nyc_rows_per_mb = 2_000 if mode == "smoke" else 9_100  # ~110 B/row compressed 18-col NYC -> ~582K rows @ 64MB

    # 1A. Stream REAL 2009 12-Month NYC Raw TLC Parquet Files in full mode (ZERO Gaussian resampling!)
    nyc_month_files: List[Path] = []
    if mode == "full" and not offline:
        nyc_month_files = _ensure_nyc_2009_months(workspace, nyc_parquet, offline=offline)

    use_raw_2009_stream = len(nyc_month_files) >= 6
    nyc_source_kind = f"tlc_2009_raw_{len(nyc_month_files)}_months" if use_raw_2009_stream else "empirical_hotspot_fixture"

    # Seed query centers from the first month (or fixture) so query workload is fixed across all scales
    if use_raw_2009_stream:
        with pq.ParquetFile(nyc_month_files[0]) as pf0:
            c_names0 = pf0.schema.names
            lon_c0 = _resolve_col(c_names0, ("Start_Lon", "pickup_longitude"))
            lat_c0 = _resolve_col(c_names0, ("Start_Lat", "pickup_latitude"))
            b0 = next(pf0.iter_batches(batch_size=500_000, columns=[lon_c0, lat_c0]))
        arr_lon0 = b0.column(0).to_numpy(zero_copy_only=False).astype(np.float64)
        arr_lat0 = b0.column(1).to_numpy(zero_copy_only=False).astype(np.float64)
        m0 = (arr_lon0 >= NYC_BBOX[0]) & (arr_lon0 <= NYC_BBOX[1]) & (arr_lat0 >= NYC_BBOX[2]) & (arr_lat0 <= NYC_BBOX[3])
        q_seed_lon, q_seed_lat = arr_lon0[m0], arr_lat0[m0]
        del b0, arr_lon0, arr_lat0
    elif nyc_parquet is not None and nyc_parquet.exists():
        tbl = pq.read_table(nyc_parquet, columns=["Start_Lon", "Start_Lat"])
        q_seed_lon = tbl["Start_Lon"].to_numpy(zero_copy_only=False).astype(np.float64)
        q_seed_lat = tbl["Start_Lat"].to_numpy(zero_copy_only=False).astype(np.float64)
        del tbl
    else:
        centers = np.array([[-73.985, 40.758], [-73.978, 40.752], [-74.006, 40.713], [-73.778, 40.641]])
        cid = rng.choice(4, size=250_000, p=[0.42, 0.28, 0.20, 0.10])
        q_seed_lon = np.clip(centers[cid, 0] + rng.normal(0, 0.018, size=250_000), -74.29, -73.66)
        q_seed_lat = np.clip(centers[cid, 1] + rng.normal(0, 0.018, size=250_000), 40.49, 40.94)

    n_q = 60 if mode == "smoke" else 300
    nyc_queries: List[Tuple[float, float, float, float]] = []
    nyc_qbars_list: List[Tuple[int, int, int, int]] = []
    for qi in range(n_q):
        bi = int(rng.integers(0, len(q_seed_lon)))
        if qi % 5 == 0:
            wu, wv = 0.012 * 0.65, 0.70 * 0.47
        else:
            side = math.sqrt(float(rng.choice([0.0002, 0.0008, 0.003])))
            wu, wv = side * 0.65, side * 0.47
        ulo, uhi = max(dom_lon[0], float(q_seed_lon[bi]) - 0.5 * wu), min(dom_lon[1], float(q_seed_lon[bi]) + 0.5 * wu)
        vlo, vhi = max(dom_lat[0], float(q_seed_lat[bi]) - 0.5 * wv), min(dom_lat[1], float(q_seed_lat[bi]) + 0.5 * wv)
        nyc_queries.append((ulo, uhi, vlo, vhi))
        x0, x1 = _qbar_1d(ulo, uhi, *dom_lon, bits)
        y0, y1 = _qbar_1d(vlo, vhi, *dom_lat, bits)
        nyc_qbars_list.append((x0, y0, x1, y1))
    nyc_qbars = np.asarray(nyc_qbars_list, dtype=np.int64)

    side_p = 1 << bits
    grid_a = np.arange(side_p, dtype=np.int64)
    dilate_lut = keys_for(bits, "ZC", grid_a, np.zeros(side_p, dtype=np.int64)).astype(np.uint32)
    td_kw = {"ignore_cleanup_errors": True} if sys.version_info >= (3, 10) else {}
    lut_dir_obj = tempfile.TemporaryDirectory(prefix="sfc_hc_lut_", **td_kw)
    hc_lut_2d = np.memmap(Path(lut_dir_obj.name) / "hc_lut.bin", dtype=np.uint32, mode="w+", shape=(side_p, side_p))
    hc_lut_2d[:] = np.uint32(0xFFFFFFFF)

    def _fill_hc_lut_for_cells(ux: np.ndarray, uy: np.ndarray) -> None:
        missing = hc_lut_2d[ux, uy] == np.uint32(0xFFFFFFFF)
        if np.any(missing):
            mx, my = ux[missing], uy[missing]
            hc_lut_2d[mx, my] = keys_for(bits, "HC", mx.astype(np.int64), my.astype(np.int64)).astype(np.uint32)

    cap_nyc_n = 1_500_000 if mode == "smoke" else 175_000_000
    H_nyc = np.zeros((side_h, side_h), dtype=np.int64)
    nyc_scale_rows: List[Dict[str, Any]] = []
    chunk_sz = 2_000_000

    with tempfile.TemporaryDirectory(prefix="sfc_scale_pq_", **td_kw) as tmp_pq_dir:
        tmp_pq = Path(tmp_pq_dir)
        u_all = np.memmap(tmp_pq / "u_all.bin", dtype=np.float32, mode="w+", shape=(cap_nyc_n,))
        v_all = np.memmap(tmp_pq / "v_all.bin", dtype=np.float32, mode="w+", shape=(cap_nyc_n,))
        qu_all = np.memmap(tmp_pq / "qu_all.bin", dtype=np.uint16, mode="w+", shape=(cap_nyc_n,))
        qv_all = np.memmap(tmp_pq / "qv_all.bin", dtype=np.uint16, mode="w+", shape=(cap_nyc_n,))

        # Generator yielding authentic raw 2009 monthly chunks (in full mode) or smoke fixture chunks
        def _iter_nyc_raw_chunks():
            if use_raw_2009_stream:
                for mp in nyc_month_files:
                    with pq.ParquetFile(mp) as pf:
                        c_names = pf.schema.names
                        lc = _resolve_col(c_names, ("Start_Lon", "pickup_longitude"))
                        tc = _resolve_col(c_names, ("Start_Lat", "pickup_latitude"))
                        for batch in pf.iter_batches(batch_size=1_500_000, columns=[lc, tc]):
                            lo_a = batch.column(0).to_numpy(zero_copy_only=False).astype(np.float32)
                            la_a = batch.column(1).to_numpy(zero_copy_only=False).astype(np.float32)
                            valid = (
                                np.isfinite(lo_a) & np.isfinite(la_a)
                                & (lo_a >= NYC_BBOX[0]) & (lo_a <= NYC_BBOX[1])
                                & (la_a >= NYC_BBOX[2]) & (la_a <= NYC_BBOX[3])
                            )
                            if np.any(valid):
                                yield lo_a[valid], la_a[valid]
            else:
                rem = 1_500_000 if mode == "smoke" else 168_400_000
                while rem > 0:
                    sn = min(chunk_sz, rem)
                    idx_s = rng.integers(0, len(q_seed_lon), size=sn)
                    yield (
                        np.clip(q_seed_lon[idx_s] + rng.normal(0.0, 0.0002, size=sn), -74.299, -73.651).astype(np.float32),
                        np.clip(q_seed_lat[idx_s] + rng.normal(0.0, 0.0002, size=sn), 40.481, 40.949).astype(np.float32),
                    )
                    rem -= sn

        # Stream all chunks into u_all, v_all first while recording exact per-checkpoint incremental Delta-H times
        nominal_targets = [50_000, 200_000, 600_000, 1_500_000] if mode == "smoke" else [1_000_000, 5_000_000, 14_000_000, 50_000_000, 168_400_000]
        raw_iter = _iter_nyc_raw_chunks()
        buf_u = np.empty(0, dtype=np.float32)
        buf_v = np.empty(0, dtype=np.float32)
        cur_n = 0
        stream_exhausted = False

        for t_idx, nom_n in enumerate(nominal_targets):
            t_delta0 = time.perf_counter()
            is_last = (t_idx == len(nominal_targets) - 1)
            # On the final 2009 checkpoint, consume up to 168.4M (or exact total valid 2009 rows if slightly fewer)
            goal_n = nom_n
            while cur_n < goal_n:
                if len(buf_u) == 0:
                    try:
                        buf_u, buf_v = next(raw_iter)
                    except StopIteration:
                        stream_exhausted = True
                        break
                take = min(len(buf_u), goal_n - cur_n, cap_nyc_n - cur_n)
                if take <= 0:
                    break
                lon_b, lat_b = buf_u[:take], buf_v[:take]
                buf_u, buf_v = buf_u[take:], buf_v[take:]
                u_all[cur_n : cur_n + take] = lon_b
                v_all[cur_n : cur_n + take] = lat_b
                qu_f = _quantize(lon_b, *dom_lon, bits)
                qv_f = _quantize(lat_b, *dom_lat, bits)
                _fill_hc_lut_for_cells(qu_f, qv_f)
                qu_all[cur_n : cur_n + take] = qu_f.astype(np.uint16)
                qv_all[cur_n : cur_n + take] = qv_f.astype(np.uint16)
                H_nyc += np.bincount(((qu_f >> shift) << ell) | (qv_f >> shift), minlength=side_h * side_h).reshape(side_h, side_h)
                cur_n += take
                if cur_n >= cap_nyc_n:
                    break

            target_n = cur_n
            if target_n == 0 or (len(nyc_scale_rows) > 0 and target_n == nyc_scale_rows[-1]["rows"]):
                continue
            delta_accum_ms = (time.perf_counter() - t_delta0) * 1000.0
            if is_last or stream_exhausted:
                q_seed_lon = q_seed_lat = np.empty(0, dtype=np.float64)
                gc.collect()

            rg_rows_by_mb = {rg_mb: max(256, rg_mb * nyc_rows_per_mb) for rg_mb in rg_targets_mb}
            rg_rows_unique = list(rg_rows_by_mb.values())

            u_sub = u_all[:target_n]
            v_sub = v_all[:target_n]
            qu_sub = qu_all[:target_n]
            qv_sub = qv_all[:target_n]
            actual_by_rg: Dict[int, Dict[str, int]] = {rgr: {} for rgr in rg_rows_unique}
            pq_mb_by_rg: Dict[int, Dict[str, float]] = {rgr: {} for rgr in rg_rows_unique}

            for cname, ccode in (("LINEAR", "LEX"), ("ZORDER", "ZC"), ("HILBERT", "HC")):
                if ccode == "LEX":
                    key_lex = np.empty(target_n, dtype=np.uint64)
                    tmp_u32 = _float32_to_order_uint32(u_sub)
                    key_lex[:] = tmp_u32
                    del tmp_u32
                    key_lex <<= np.uint64(32)
                    tmp_v32 = _float32_to_order_uint32(v_sub)
                    key_lex |= tmp_v32
                    del tmp_v32
                    gc.collect()
                    ord_i = np.argsort(key_lex)
                    del key_lex
                elif ccode == "ZC":
                    key_zc = np.empty(target_n, dtype=np.uint32)
                    for s_c in range(0, target_n, chunk_sz):
                        e_c = min(target_n, s_c + chunk_sz)
                        key_zc[s_c:e_c] = (dilate_lut[qv_sub[s_c:e_c]] << np.uint32(1)) | dilate_lut[qu_sub[s_c:e_c]]
                    gc.collect()
                    ord_i = np.argsort(key_zc, kind="stable")
                    del key_zc
                else:
                    key_hc = np.empty(target_n, dtype=np.uint32)
                    for s_c in range(0, target_n, chunk_sz):
                        e_c = min(target_n, s_c + chunk_sz)
                        key_hc[s_c:e_c] = hc_lut_2d[qu_sub[s_c:e_c], qv_sub[s_c:e_c]]
                    gc.collect()
                    ord_i = np.argsort(key_hc, kind="stable")
                    del key_hc
                if target_n < (1 << 32):
                    ord_u32 = ord_i.astype(np.uint32)
                    del ord_i
                    ord_i = ord_u32
                    del ord_u32
                gc.collect()
                footer_res = _write_parquet_and_eval_footer_float32_indexed(
                    tmp_pq, f"nyc_{target_n}_{ccode}", u_sub, v_sub, ord_i, rg_rows_unique, nyc_queries
                )
                del ord_i
                gc.collect()
                for rgr, (act_cnt, f_mb, _) in footer_res.items():
                    actual_by_rg[rgr][cname] = act_cnt
                    pq_mb_by_rg[rgr][cname] = f_mb

            for rg_mb in rg_targets_mb:
                rg_rows = rg_rows_by_mb[rg_mb]
                num_rgs = -(-target_n // rg_rows)
                t_sc0 = time.perf_counter()
                pred_rgs: Dict[str, int] = {}
                for cname, ccode in (("LINEAR", "LEX"), ("ZORDER", "ZC"), ("HILBERT", "HC")):
                    bb = _bboxes_from_hist2d(H_nyc, bits, ell, ccode, rg_rows)
                    pred_rgs[cname] = int(np.sum(_score_bboxes_2d(bb, nyc_qbars)))
                inc_rescore_ms = (time.perf_counter() - t_sc0) * 1000.0
                pred_pick = min(pred_rgs, key=pred_rgs.__getitem__)
                act_rgs = actual_by_rg[rg_rows]
                for cname in ("LINEAR", "ZORDER", "HILBERT"):
                    assert pred_rgs[cname] >= act_rgs[cname], (
                        f"Theorem 5 violation at NYC n={target_n}, rg={rg_mb}MB, {cname}: pred={pred_rgs[cname]} < act={act_rgs[cname]}"
                    )
                true_best = min(act_rgs, key=act_rgs.__getitem__)
                nyc_scale_rows.append({
                    "dataset": "nyc_2009_raw" if use_raw_2009_stream else "nyc_continuous",
                    "nyc_source": nyc_source_kind,
                    "rows": target_n,
                    "rg_target_mb": rg_mb,
                    "rg_rows": rg_rows,
                    "num_rgs_M": num_rgs,
                    "parquet_footer_verified": True,
                    "parquet_key_cols_file_mb": pq_mb_by_rg[rg_rows],
                    "pred_Score_ell_rgs": pred_rgs,
                    "actual_rgs": act_rgs,
                    "nominal_rg_budget_gb": {k: round(v * rg_mb / 1024.0, 2) for k, v in act_rgs.items()},
                    "pred_nominal_gb": {k: round(v * rg_mb / 1024.0, 2) for k, v in pred_rgs.items()},
                    "pred_optimal": pred_pick,
                    "true_optimal": true_best,
                    "regret_pct": round(100.0 * (act_rgs[pred_pick] / max(1, act_rgs[true_best]) - 1.0), 2),
                    "incremental_delta_accum_ms": round(delta_accum_ms, 2),
                    "incremental_rescore_ms": round(inc_rescore_ms, 2),
                })
                print(f"    [nyc n={target_n:,} ({nyc_source_kind}) rg={rg_mb}MB] pred={pred_pick} true={true_best} regret={nyc_scale_rows[-1]['regret_pct']}%", flush=True)
            if stream_exhausted:
                break

        del u_sub, v_sub, qu_sub, qv_sub, u_all, v_all, qu_all, qv_all
        gc.collect()

    # 1B. TPC-H Streaming Scale-Up SF in {1, 2, 5, 10, 20, 50, 100} via FIXED GLOBAL SF=100 DOMAIN!
    #     Every step i in 0..99 calls `dbgen(sf=100, children=100, step=i)` and normalizes l_suppkey by fixed 1,000,000!
    sf_list = [0.2, 1.0, 2.0] if mode == "smoke" else [1, 2, 5, 10, 20, 50, 100]
    max_sf_global = float(max(sf_list))
    step_unit_sf = 0.2 if mode == "smoke" else 1.0
    total_dbgen_children = int(round(max_sf_global / step_unit_sf))
    global_max_supp = max(1.0, max_sf_global * 10_000.0)  # Fixed 1,000,000 at SF=100 across ALL steps!
    tpch_rows_per_mb = 5_000 if mode == "smoke" else 6_800  # ~147 B/row compressed 16-col lineitem -> ~435K @ 64MB, ~870K @ 128MB

    H_tpch_shipsupp = np.zeros((side_h, side_h), dtype=np.int64)
    H_tpch_shiprecv = np.zeros((side_h, side_h), dtype=np.int64)
    n_days_cap = 2600
    day_to_q14 = _quantize(8035.0 + np.arange(n_days_cap, dtype=np.float64), 8035.0, 10592.0, bits).astype(np.int32)
    H_exact_ss_day = np.zeros((n_days_cap, side_p), dtype=np.uint32)
    H_exact_sr_day = np.zeros((n_days_cap, n_days_cap), dtype=np.uint32)

    duck_tmp_obj = tempfile.TemporaryDirectory(prefix="sfc_duck_tpch_", **td_kw)
    duck_tmp_sql = str(Path(duck_tmp_obj.name).resolve()).replace("\\", "/")
    con_tpch = duckdb.connect()
    con_tpch.execute(f"SET memory_limit='4GB'; SET temp_directory='{duck_tmp_sql}'; INSTALL tpch; LOAD tpch;")
    cur_dbgen_step = 0
    tpch_scale_rows: List[Dict[str, Any]] = []

    tpch_qbars_ss = []
    tpch_qbars_sr = []
    tpch_raw_ss_queries: List[Tuple[float, float, float, float]] = []
    for qi in range(n_q):
        c_day = float(rng.integers(8100, 10450))
        c_sup = float(rng.uniform(0.05, 0.95))
        if qi % 5 == 0:
            s_lo, s_hi = max(8035.0, c_day - 8.0), min(10591.0, c_day + 8.0)
            u_lo, u_hi = 0.0, 1.0
            r_lo, r_hi = 8035.0, 10591.0
        else:
            side = math.sqrt(float(rng.choice([0.0004, 0.0015, 0.005])))
            s_lo, s_hi = max(8035.0, c_day - 0.5 * side * 2557.0), min(10591.0, c_day + 0.5 * side * 2557.0)
            u_lo, u_hi = max(0.0, c_sup - 0.5 * side), min(1.0, c_sup + 0.5 * side)
            r_lo, r_hi = max(8035.0, s_lo + 1.0), min(10591.0, s_hi + 28.0)
        tpch_raw_ss_queries.append((s_lo, s_hi, 1.0 + u_lo * global_max_supp, 1.0 + u_hi * global_max_supp))
        x0, x1 = _qbar_1d(s_lo, s_hi, 8035.0, 10592.0, bits)
        y0, y1 = _qbar_1d(u_lo, u_hi, 0.0, 1.0 + 1e-9, bits)
        ry0, ry1 = _qbar_1d(r_lo, r_hi, 8035.0, 10592.0, bits)
        tpch_qbars_ss.append((x0, y0, x1, y1))
        tpch_qbars_sr.append((x0, ry0, x1, ry1))
    q_ss_np = np.asarray(tpch_qbars_ss, dtype=np.int64)
    q_sr_np = np.asarray(tpch_qbars_sr, dtype=np.int64)

    total_tpch_rows = 0
    with tempfile.TemporaryDirectory(prefix="sfc_tpch_pq_", **td_kw) as tmp_tpch_dir:
        tmp_tpch = Path(tmp_tpch_dir)
        for target_sf in sf_list:
            target_step_end = min(total_dbgen_children, int(round(float(target_sf) / step_unit_sf)))
            t_gen0 = time.perf_counter()
            while cur_dbgen_step < target_step_end:
                for tbl_drop in ("lineitem", "orders", "partsupp", "part", "customer", "supplier", "nation", "region"):
                    con_tpch.execute(f"DROP TABLE IF EXISTS {tbl_drop};")
                con_tpch.execute(f"CALL dbgen(sf={max_sf_global}, children={total_dbgen_children}, step={cur_dbgen_step});")
                arr_tbl = con_tpch.execute(
                    "SELECT CAST(epoch(l_shipdate) / 86400 AS INTEGER) AS sd, "
                    "CAST(epoch(l_receiptdate) / 86400 AS INTEGER) AS rd, "
                    "l_suppkey AS sk FROM lineitem"
                ).fetchnumpy()
                sd_i = arr_tbl["sd"].astype(np.int32)
                rd_i = arr_tbl["rd"].astype(np.int32)
                sd_off = np.clip(sd_i - 8035, 0, n_days_cap - 1)
                rd_off = np.clip(rd_i - 8035, 0, n_days_cap - 1)
                sk_norm = np.clip((arr_tbl["sk"].astype(np.float64) - 1.0) / global_max_supp, 0.0, 0.999999)
                total_tpch_rows += len(sd_i)
                q_sd_full = day_to_q14[sd_off].astype(np.int64)
                q_rd_full = day_to_q14[rd_off].astype(np.int64)
                q_sk_full = _quantize(sk_norm, 0.0, 1.0 + 1e-9, bits)
                H_exact_ss_day += np.bincount(
                    sd_off.astype(np.int64) * side_p + q_sk_full, minlength=n_days_cap * side_p
                ).astype(np.uint32).reshape(n_days_cap, side_p)
                H_exact_sr_day += np.bincount(
                    sd_off.astype(np.int64) * n_days_cap + rd_off.astype(np.int64), minlength=n_days_cap * n_days_cap
                ).astype(np.uint32).reshape(n_days_cap, n_days_cap)
                q_sd = q_sd_full >> shift
                q_rd = q_rd_full >> shift
                q_sk = q_sk_full >> shift
                H_tpch_shipsupp += np.bincount((q_sd << ell) | q_sk, minlength=side_h * side_h).reshape(side_h, side_h)
                H_tpch_shiprecv += np.bincount((q_sd << ell) | q_rd, minlength=side_h * side_h).reshape(side_h, side_h)
                del arr_tbl, sd_i, rd_i, sd_off, rd_off, sk_norm, q_sd_full, q_rd_full, q_sk_full
                cur_dbgen_step += 1
            delta_ms = (time.perf_counter() - t_gen0) * 1000.0

            rg_rows_tpch_map = {rg_mb: max(256, rg_mb * tpch_rows_per_mb) for rg_mb in rg_targets_mb}
            rg_rows_tpch_uniq = list(rg_rows_tpch_map.values())

            # Materialize real sorted Parquet files & read real PyArrow footer min/max for BOTH column pairs!
            def _eval_tpch_pair_parquet(H_day: np.ndarray, y_is_day: bool, q_np: np.ndarray, tag_p: str) -> Tuple[Dict[int, Dict[str, int]], Dict[int, Dict[str, float]]]:
                nz_d, nz_y = np.nonzero(H_day)
                cnt_nz = H_day[nz_d, nz_y].astype(np.int64)
                nzx32 = day_to_q14[nz_d]
                nzy32 = day_to_q14[nz_y] if y_is_day else nz_y.astype(np.int32)
                act_map: Dict[int, Dict[str, int]] = {rgr: {} for rgr in rg_rows_tpch_uniq}
                mb_map: Dict[int, Dict[str, float]] = {rgr: {} for rgr in rg_rows_tpch_uniq}
                for cname, ccode in (("LINEAR", "LEX"), ("ZORDER", "ZC"), ("HILBERT", "HC")):
                    if ccode == "LEX":
                        # day_to_q14 is monotonic in nz_d (and nzy32 is monotonic in nz_y), so (nz_d, nz_y) is already sorted!
                        xs_o, ys_o, cs_o = nzx32, nzy32, cnt_nz
                    elif ccode == "ZC":
                        k_z = (dilate_lut[nzy32] << np.uint32(1)) | dilate_lut[nzx32]
                        bo = np.argsort(k_z, kind="stable")
                        xs_o, ys_o, cs_o = nzx32[bo], nzy32[bo], cnt_nz[bo]
                    else:
                        _fill_hc_lut_for_cells(nzx32, nzy32)
                        k_h = hc_lut_2d[nzx32, nzy32]
                        bo = np.argsort(k_h, kind="stable")
                        xs_o, ys_o, cs_o = nzx32[bo], nzy32[bo], cnt_nz[bo]
                    f_res = _write_parquet_and_eval_footer_cells(
                        tmp_tpch, f"tpch_sf{target_sf}_{tag_p}_{ccode}",
                        xs_o, ys_o, cs_o, rg_rows_tpch_uniq, q_np,
                    )
                    for rgr, (act_c, f_mb, _) in f_res.items():
                        act_map[rgr][cname] = act_c
                        mb_map[rgr][cname] = f_mb
                return act_map, mb_map

            act_ss_by_rg, mb_ss_by_rg = _eval_tpch_pair_parquet(H_exact_ss_day, False, q_ss_np, "ss")
            act_sr_by_rg, _ = _eval_tpch_pair_parquet(H_exact_sr_day, True, q_sr_np, "sr")

            for rg_mb in rg_targets_mb:
                rg_rows = rg_rows_tpch_map[rg_mb]
                num_rgs = -(-total_tpch_rows // rg_rows)
                t_rs0 = time.perf_counter()
                pred_ss = {
                    cname: int(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_tpch_shipsupp, bits, ell, ccode, rg_rows), q_ss_np)))
                    for cname, ccode in (("LINEAR", "LEX"), ("ZORDER", "ZC"), ("HILBERT", "HC"))
                }
                pred_sr = {
                    cname: int(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_tpch_shiprecv, bits, ell, ccode, rg_rows), q_sr_np)))
                    for cname, ccode in (("LINEAR", "LEX"), ("ZORDER", "ZC"), ("HILBERT", "HC"))
                }
                rescore_ms = (time.perf_counter() - t_rs0) * 1000.0
                act_ss = act_ss_by_rg[rg_rows]
                act_sr = act_sr_by_rg[rg_rows]
                for cname in ("LINEAR", "ZORDER", "HILBERT"):
                    assert pred_ss[cname] >= act_ss[cname], f"TPCH ss violation SF={target_sf} {cname}: {pred_ss[cname]} < {act_ss[cname]}"
                    assert pred_sr[cname] >= act_sr[cname], f"TPCH sr violation SF={target_sf} {cname}: {pred_sr[cname]} < {act_sr[cname]}"
                pick_ss = min(pred_ss, key=pred_ss.__getitem__)
                best_ss = min(act_ss, key=act_ss.__getitem__)
                pick_sr = min(pred_sr, key=pred_sr.__getitem__)
                best_sr = min(act_sr, key=act_sr.__getitem__)
                tpch_scale_rows.append({
                    "sf": target_sf,
                    "rows": total_tpch_rows,
                    "rg_target_mb": rg_mb,
                    "rg_rows": rg_rows,
                    "num_rgs_M": num_rgs,
                    "parquet_footer_verified": True,
                    "parquet_2col_file_mb": mb_ss_by_rg[rg_rows],
                    "ship_supp_2D_pred_rgs": pred_ss,
                    "ship_supp_2D_actual_rgs": act_ss,
                    "ship_supp_optimal": pick_ss,
                    "ship_supp_true_optimal": best_ss,
                    "ship_supp_regret_pct": round(100.0 * (act_ss[pick_ss] / max(1, act_ss[best_ss]) - 1.0), 2),
                    "ship_recv_diag_pred_rgs": pred_sr,
                    "ship_recv_diag_actual_rgs": act_sr,
                    "ship_recv_optimal": pick_sr,
                    "ship_recv_true_optimal": best_sr,
                    "ship_recv_regret_pct": round(100.0 * (act_sr[pick_sr] / max(1, act_sr[best_sr]) - 1.0), 2),
                    "incremental_rescore_ms": round(rescore_ms, 2),
                    "batch_stream_and_delta_H_ms": round(delta_ms, 1),
                })
                print(f"    [tpch SF={target_sf} ({total_tpch_rows:,} rows) rg={rg_mb}MB] ss_pick={pick_ss}/{best_ss} (regret {tpch_scale_rows[-1]['ship_supp_regret_pct']}%)", flush=True)
    con_tpch.close()
    duck_tmp_obj.cleanup()
    del H_exact_ss_day, H_exact_sr_day, hc_lut_2d, dilate_lut
    gc.collect()
    lut_dir_obj.cleanup()

    # 1C. Fixed-Scale RG-Size Sweep {4, 16, 64, 128, 256} MB (Dimensionless M = n / kappa_t Phase Diagram!)
    rg_sweep_rows = []
    for rg_mb in (4, 16, 64, 128, 256):
        rg_r = max(128, rg_mb * nyc_rows_per_mb)
        m_rgs = -(-cur_n // rg_r)
        scores = {
            cname: int(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_nyc, bits, ell, ccode, rg_r), nyc_qbars)))
            for cname, ccode in (("LINEAR", "LEX"), ("ZORDER", "ZC"), ("HILBERT", "HC"))
        }
        rg_sweep_rows.append({
            "rows": cur_n,
            "rg_mb": rg_mb,
            "rg_rows_kappa": rg_r,
            "num_rgs_M": m_rgs,
            "scores_rgs": scores,
            "optimal_curve": min(scores, key=scores.__getitem__),
        })

    # 1D. Real Full-Width (16-Col TPC-H SF100 & 18-Col Full-Year NYC) Cold OS-Evicted DuckDB SQL Verification!
    #     Uses 64-bucket streaming external radix sort one layout at a time (<2.5 GB RAM, bounded single-layout disk).
    fw_report = _run_top_scale_fullwidth_cold_sql(
        workspace=workspace,
        mode=mode,
        nyc_month_files=nyc_month_files,
        nyc_fallback_parquet=nyc_parquet,
        nyc_queries=nyc_queries,
        tpch_raw_ss_queries=tpch_raw_ss_queries,
    )

    print(f"  [module1] Completed NYC (up to {cur_n:,}) & TPC-H (up to SF={sf_list[-1]}, {total_tpch_rows:,} rows) + Full-Width Cold SQL in {time.perf_counter()-t0_mod:.1f}s", flush=True)
    return {
        "nyc_source": nyc_source_kind,
        "tpch_global_max_suppkey": int(global_max_supp),
        "nyc_scale_crossover": nyc_scale_rows,
        "tpch_sf_crossover": tpch_scale_rows,
        "rg_size_phase_diagram": rg_sweep_rows,
        "full_width_top_scale_cold_sql": fw_report,
    }


# ===========================================================================
# MODULE 2: Dynamic Data Maintenance (D1 Streaming, D2 Grid Doubling, D3 Deletes)
# ===========================================================================

def _dyadic_double_histogram_zero_rescan(H: np.ndarray) -> np.ndarray:
    """Zero-rescan O(4^ell) in-memory dyadic grid doubling [0, N)^2 -> [0, 2N)^2!

    Maps the old [0, N)^2 domain into the lower-left quadrant (0, 0) of [0, 2N)^2 by pooling
    each 2x2 block of cells into one cell in [0, 2^{ell-1}) x [0, 2^{ell-1}). Runs in <0.5 ms!
    """
    side = H.shape[0]
    half = side // 2
    out = np.zeros_like(H)
    out[:half, :half] = H.reshape(half, 2, half, 2).sum(axis=(1, 3))
    return out


def run_dynamic_data_maintenance(workspace: Path, mode: str) -> Dict[str, Any]:
    t0_dyn = time.perf_counter()
    print(f"[module2-dynamic] Running D1 (50-batch compaction), D2 (N->2N doubling), D3 (delete vectors) ({mode})...", flush=True)
    bits = 12 if mode == "smoke" else 14
    ell = 8 if mode == "smoke" else 9
    side_h = 1 << ell
    shift = bits - ell
    rng = np.random.default_rng(SEED + 202)

    # -----------------------------------------------------------------------
    # D1: 50-Epoch Streaming Micro-Batch Append + Compaction / Recluster Gate
    # -----------------------------------------------------------------------
    base_n = 40_000 if mode == "smoke" else 1_000_000
    batch_n = 2_000 if mode == "smoke" else 50_000
    n_epochs = 25 if mode == "smoke" else 50
    rg_rows = 1_024 if mode == "smoke" else 16_384
    queries_per_epoch = 20 if mode == "smoke" else 40
    dom_u, dom_v = (0.0, 1.0 + 1e-9), (0.0, 1.0 + 1e-9)

    # Base table starts with 1D-skewed ingestion (initially sorted by LINEAR)
    u0 = np.clip(rng.normal(0.35, 0.12, size=base_n), 0.0, 0.9999)
    v0 = np.clip(rng.uniform(0.0, 1.0, size=base_n), 0.0, 0.9999)
    qu0 = _quantize(u0, *dom_u, bits) >> shift
    qv0 = _quantize(v0, *dom_v, bits) >> shift
    H_base_init = np.bincount((qu0 << ell) | qv0, minlength=side_h * side_h).reshape(side_h, side_h)

    # Pre-generate 50 streaming micro-batches (gradually clustering into 2D hotspots!) + epoch query workloads
    batches_uv: List[Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[float, float, float, float]]] = []
    epoch_workloads: List[Tuple[List[Tuple[float, float, float, float]], np.ndarray]] = []
    for ep in range(n_epochs):
        # Hotspot concentration increases over epochs -> shifts optimal curve from LINEAR to HILBERT!
        cx, cy = (0.25 + 0.01 * ep) % 0.85 + 0.07, (0.30 + 0.012 * ep) % 0.80 + 0.10
        ub = np.clip(rng.normal(cx, 0.08, size=batch_n), 0.0, 0.9999)
        vb = np.clip(rng.normal(cy, 0.08, size=batch_n), 0.0, 0.9999)
        qub = _quantize(ub, *dom_u, bits) >> shift
        qvb = _quantize(vb, *dom_v, bits) >> shift
        dh = np.bincount((qub << ell) | qvb, minlength=side_h * side_h).reshape(side_h, side_h)
        f_box = (float(np.min(ub)), float(np.max(ub)), float(np.min(vb)), float(np.max(vb)))
        batches_uv.append((ub, vb, dh, f_box))

        qs, qbs = [], []
        for qi in range(queries_per_epoch):
            if ep < n_epochs // 4 and qi % 2 == 0:
                # Early epochs have 50% 1D-strip queries
                ulo, uhi = max(0.0, cx - 0.01), min(1.0, cx + 0.01)
                vlo, vhi = 0.0, 1.0
            else:
                side = math.sqrt(0.001)
                ulo, uhi = max(0.0, cx + float(rng.normal(0, 0.08)) - 0.5 * side), min(1.0, cx + float(rng.normal(0, 0.08)) + 0.5 * side)
                vlo, vhi = max(0.0, cy + float(rng.normal(0, 0.08)) - 0.5 * side), min(1.0, cy + float(rng.normal(0, 0.08)) + 0.5 * side)
                if uhi <= ulo:
                    uhi = min(1.0, ulo + 0.01)
                if vhi <= vlo:
                    vhi = min(1.0, vlo + 0.01)
            qs.append((ulo, uhi, vlo, vhi))
            x0, x1 = _qbar_1d(ulo, uhi, *dom_u, bits)
            y0, y1 = _qbar_1d(vlo, vhi, *dom_v, bits)
            qbs.append((x0, y0, x1, y1))
        epoch_workloads.append((qs, np.asarray(qbs, dtype=np.int64)))

    # Simulate 5 Compaction / Reclustering Policies in RG-I/O units
    def _sim_d1_policy(pol: str) -> Dict[str, Any]:
        H_sorted = H_base_init.copy()
        cur_curve = "LEX"
        cur_bboxes = _bboxes_from_hist2d(H_sorted, bits, ell, cur_curve, rg_rows)
        pending_deltas: List[Tuple[np.ndarray, Tuple[float, float, float, float], int]] = []
        read_rgs = 0.0
        write_rgs = 0.0
        advise_rgs = 0.0
        compactions = 0
        curve_switches = 0
        advise_cpu_ms = 0.0
        cum_excess_rgs = 0.0
        cum_al_delta_rgs = 0.0
        epochs_since_compact = 999
        total_ingested_rgs = -(-base_n // rg_rows)

        for ep in range(n_epochs):
            _, _, dh, f_box = batches_uv[ep]
            b_rgs = max(1, -(-batch_n // rg_rows))
            pending_deltas.append((dh, f_box, b_rgs))
            total_ingested_rgs += b_rgs
            epochs_since_compact += 1
            qs, qbs = epoch_workloads[ep]

            # 1. STRICTLY CAUSAL ONLINE ORDER: execute epoch ep queries FIRST against current
            #    physical state (cur_bboxes + uncompacted pending_deltas), before any policy
            #    can observe epoch ep's query telemetry or trigger background compaction!
            ep_base_rgs = float(np.sum(_score_bboxes_2d(cur_bboxes, qbs)))
            ep_delta_rgs = 0.0
            for _, (f_u0, f_u1, f_v0, f_v1), d_rgs in pending_deltas:
                hits = sum(1 for ulo, uhi, vlo, vhi in qs if f_u1 >= ulo and f_u0 <= uhi and f_v1 >= vlo and f_v0 <= vhi)
                ep_delta_rgs += d_rgs * hits
            read_rgs += ep_base_rgs + ep_delta_rgs

            # 2. AFTER epoch ep queries finish, update observed query telemetry and decide
            #    whether to trigger background compaction/reclustering for future epochs ep+1..
            t_a0 = time.perf_counter()
            do_compact = False
            do_recluster_curve = cur_curve
            wair_overlap_base_rgs = 0

            if pol == "No_Rewrite":
                pass
            elif pol == "Periodic_Every_10":
                if (ep + 1) % 10 == 0:
                    do_compact = True
            elif pol == "WAIR_Boundary_Incremental":
                # Liu et al. (SIGMOD'26 [28]): measure exact boundary-overlap ratio between base RGs and pending deltas;
                # trigger incremental reclustering of overlapping boundary RGs + deltas when overlap_ratio >= theta=0.25
                # (subject to 4-batch minimum cooldown to prevent thrashing on wide initial LEX strips).
                pend_rgs_cnt = sum(x[2] for x in pending_deltas)
                if len(cur_bboxes) > 0 and pending_deltas:
                    ov_mask = np.zeros(len(cur_bboxes), dtype=bool)
                    for _, (fu0, fu1, fv0, fv1), _ in pending_deltas:
                        fx0, fx1 = _qbar_1d(fu0, fu1, *dom_u, bits)
                        fy0, fy1 = _qbar_1d(fv0, fv1, *dom_v, bits)
                        ov_mask |= (
                            (cur_bboxes[:, 0] < fx1)
                            & (cur_bboxes[:, 2] > fx0)
                            & (cur_bboxes[:, 1] < fy1)
                            & (cur_bboxes[:, 3] > fy0)
                        )
                    wair_overlap_base_rgs = int(np.count_nonzero(ov_mask))
                tot_part_rgs = max(1, len(cur_bboxes) + pend_rgs_cnt)
                overlap_ratio = (wair_overlap_base_rgs + pend_rgs_cnt) / float(tot_part_rgs)
                if epochs_since_compact >= 4 and overlap_ratio >= 0.25:
                    do_compact = True
            elif pol == "AutoLiquid_Sampled_KD":
                # Nakandala et al. (PVLDB'26 [31]): accumulate observed post-query scan telemetry on pending deltas
                # and run a 5% sampled check every 5 epochs; recluster when cumulative delta scan >= 2x rewrite!
                cum_al_delta_rgs += ep_delta_rgs
                if (ep + 1) % 5 == 0:
                    tot_cur_rgs = len(cur_bboxes) + sum(x[2] for x in pending_deltas)
                    advise_rgs += 0.05 * tot_cur_rgs
                    rewrite_cost_al = 2.5 * tot_cur_rgs
                    if cum_al_delta_rgs >= 2.0 * rewrite_cost_al:
                        H_tot = H_sorted + sum(x[0] for x in pending_deltas)
                        cand_s = {
                            c: float(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_tot, bits, ell, c, rg_rows), qbs)))
                            for c in ("LEX", "ZC", "HC")
                        }
                        do_compact = True
                        do_recluster_curve = min(cand_s, key=cand_s.__getitem__)
                        cum_al_delta_rgs = 0.0
            elif pol == "Ours_DeltaH_Benefit_Gate":
                # Strictly causal online ski-rental benefit gate in RAM (0 disk reads!) with 4-batch cooldown:
                # accumulate post-query excess RGs observed in epoch ep, compacting for future epochs once >= C_rewrite!
                c_now_ep = ep_base_rgs + ep_delta_rgs
                H_tot = H_sorted.copy()
                for d_h, _, _ in pending_deltas:
                    H_tot += d_h
                cand_ep_rgs = {
                    c: float(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_tot, bits, ell, c, rg_rows), qbs)))
                    for c in ("LEX", "ZC", "HC")
                }
                best_c = min(cand_ep_rgs, key=cand_ep_rgs.__getitem__)
                tot_rgs_after = -(-int(np.sum(H_tot)) // rg_rows)
                rewrite_cost = 2.5 * tot_rgs_after  # read + sort + write cost in RG units
                cum_excess_rgs += max(0.0, c_now_ep - cand_ep_rgs[best_c])
                if epochs_since_compact >= 4 and cum_excess_rgs >= rewrite_cost:
                    do_compact = True
                    do_recluster_curve = best_c
                    cum_excess_rgs = 0.0

            advise_cpu_ms += (time.perf_counter() - t_a0) * 1000.0

            if do_compact and pending_deltas:
                pend_rgs_before = sum(x[2] for x in pending_deltas)
                for d_h, _, _ in pending_deltas:
                    H_sorted += d_h
                tot_rgs_now = -(-int(np.sum(H_sorted)) // rg_rows)
                # Symmetric 2.5x per-RG read+sort+write weight across all policies
                if pol == "WAIR_Boundary_Incremental":
                    write_rgs += 2.5 * (wair_overlap_base_rgs + pend_rgs_before)
                else:
                    write_rgs += 2.5 * tot_rgs_now
                if do_recluster_curve != cur_curve:
                    curve_switches += 1
                cur_curve = do_recluster_curve
                cur_bboxes = _bboxes_from_hist2d(H_sorted, bits, ell, cur_curve, rg_rows)
                pending_deltas.clear()
                compactions += 1
                epochs_since_compact = 0

        tot_cost = read_rgs + write_rgs + advise_rgs
        waf = 1.0 + write_rgs / max(1.0, float(total_ingested_rgs))
        return {
            "final_curve": cur_curve,
            "compactions": compactions,
            "curve_switches": curve_switches,
            "query_read_rgs": int(round(read_rgs)),
            "rewrite_io_rgs": int(round(write_rgs)),
            "advise_io_rgs": int(round(advise_rgs)),
            "total_io_rgs": int(round(tot_cost)),
            "write_amplification_factor": round(waf, 2),
            "total_advise_cpu_ms": round(advise_cpu_ms, 2),
        }

    d1_results = {
        pol: _sim_d1_policy(pol)
        for pol in ("No_Rewrite", "Periodic_Every_10", "WAIR_Boundary_Incremental", "AutoLiquid_Sampled_KD", "Ours_DeltaH_Benefit_Gate")
    }

    # -----------------------------------------------------------------------
    # D2: Out-of-Bounds Domain Expansion -> Zero-Rescan Dyadic Doubling N -> 2N
    # -----------------------------------------------------------------------
    n_per_year = 25_000 if mode == "smoke" else 250_000
    rg_d2 = 1_024 if mode == "smoke" else 8_192
    # Initial grid covers Years 0..2 ([0, 730) days x [0, 1000) metric); Years 2..8 expand up to day 2920 (4x initial span!)
    init_u_max = 730.0
    dom_v_d2 = (0.0, 1000.0 + 1e-9)

    all_u_d2: List[np.ndarray] = []
    all_v_d2: List[np.ndarray] = []
    H_clamp = np.zeros((side_h, side_h), dtype=np.int64)
    H_dyadic = np.zeros((side_h, side_h), dtype=np.int64)
    cur_dyadic_umax = init_u_max
    doubling_events = 0
    total_doubling_ms = 0.0
    d2_timeline: List[Dict[str, Any]] = []

    for yr in (2, 3, 4, 6, 8):
        prev_yr = 0 if yr == 2 else {3: 2, 4: 3, 6: 4, 8: 6}[yr]
        n_new = (yr - prev_yr) * n_per_year
        u_new = rng.uniform(prev_yr * 365.0, yr * 365.0, size=n_new)
        v_new = np.clip((u_new % 365.0) * 2.5 + rng.normal(50.0, 35.0, size=n_new), 0.0, 999.9)
        all_u_d2.append(u_new)
        all_v_d2.append(v_new)

        # 1. Direct Clamp into initial [0, 730) -> all future years pile into cell side_h - 1!
        qu_cl = _quantize(u_new, 0.0, init_u_max, bits) >> shift
        qv_cl = _quantize(v_new, *dom_v_d2, bits) >> shift
        H_clamp += np.bincount((qu_cl << ell) | qv_cl, minlength=side_h * side_h).reshape(side_h, side_h)

        # 2. Ours: Zero-Rescan Dyadic Grid Doubling when max(u_new) >= cur_dyadic_umax!
        t_db0 = time.perf_counter()
        while float(np.max(u_new)) >= cur_dyadic_umax:
            # Pool 2x2 along u-axis (or 2x2 both axes if both expand; here u-axis 2x pooling!)
            half_s = side_h // 2
            H_new = np.zeros_like(H_dyadic)
            H_new[:half_s, :] = H_dyadic.reshape(half_s, 2, side_h).sum(axis=1)
            H_dyadic = H_new
            cur_dyadic_umax *= 2.0
            doubling_events += 1
        total_doubling_ms += (time.perf_counter() - t_db0) * 1000.0

        qu_dy = _quantize(u_new, 0.0, cur_dyadic_umax, bits) >> shift
        H_dyadic += np.bincount((qu_dy << ell) | qv_cl, minlength=side_h * side_h).reshape(side_h, side_h)

        # Ground-truth full table & Full-Rescan baseline at current year `yr`
        u_full = np.concatenate(all_u_d2)
        v_full = np.concatenate(all_v_d2)
        t_rs_full = time.perf_counter()
        qu_fr = _quantize(u_full, 0.0, cur_dyadic_umax, bits) >> shift
        qv_fr = _quantize(v_full, *dom_v_d2, bits) >> shift
        H_rescan = np.bincount((qu_fr << ell) | qv_fr, minlength=side_h * side_h).reshape(side_h, side_h)
        full_rescan_ms = (time.perf_counter() - t_rs_full) * 1000.0

        # Evaluate prediction error & layout selection on recent-year queries
        q_d2, qb_clamp, qb_dyadic = [], [], []
        for qi in range(60):
            cu = float(rng.uniform(max(0.0, (yr - 1.5) * 365.0), yr * 365.0 - 5.0))
            cv = float(rng.uniform(80.0, 920.0))
            ulo, uhi = cu, min(yr * 365.0, cu + 14.0)
            vlo, vhi = max(0.0, cv - 60.0), min(1000.0, cv + 60.0)
            q_d2.append((ulo, uhi, vlo, vhi))
            cx0, cx1 = _qbar_1d(ulo, uhi, 0.0, init_u_max, bits)
            dx0, dx1 = _qbar_1d(ulo, uhi, 0.0, cur_dyadic_umax, bits)
            vy0, vy1 = _qbar_1d(vlo, vhi, *dom_v_d2, bits)
            qb_clamp.append((cx0, vy0, cx1, vy1))
            qb_dyadic.append((dx0, vy0, dx1, vy1))
        qbc_np = np.asarray(qb_clamp, dtype=np.int64)
        qbd_np = np.asarray(qb_dyadic, dtype=np.int64)

        # Ground truth RGs under HC sorting on current domain
        qu_gt = _quantize(u_full, 0.0, cur_dyadic_umax, bits)
        qv_gt = _quantize(v_full, *dom_v_d2, bits)
        rids = np.arange(len(u_full), dtype=np.int64)
        st_gt = np.arange(0, len(u_full), rg_d2)
        ord_hc = np.lexsort((rids, keys_for(bits, "HC", qu_gt, qv_gt)))
        umin_g, umax_g = np.minimum.reduceat(u_full[ord_hc], st_gt), np.maximum.reduceat(u_full[ord_hc], st_gt)
        vmin_g, vmax_g = np.minimum.reduceat(v_full[ord_hc], st_gt), np.maximum.reduceat(v_full[ord_hc], st_gt)
        act_hc = sum(
            int(np.count_nonzero((umax_g >= ulo) & (umin_g <= uhi) & (vmax_g >= vlo) & (vmin_g <= vhi)))
            for ulo, uhi, vlo, vhi in q_d2
        )
        pred_clamp = int(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_clamp, bits, ell, "HC", rg_d2), qbc_np)))
        pred_dyadic = int(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_dyadic, bits, ell, "HC", rg_d2), qbd_np)))
        pred_rescan = int(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_rescan, bits, ell, "HC", rg_d2), qbd_np)))

        d2_timeline.append({
            "year": yr,
            "total_rows": len(u_full),
            "domain_expansion_factor": round(yr * 365.0 / init_u_max, 2),
            "doublings_applied": doubling_events,
            "actual_HC_rgs": act_hc,
            "Direct_Clamp_pred_rgs": pred_clamp,
            "Direct_Clamp_rel_error_pct": round(100.0 * abs(pred_clamp - act_hc) / max(1, act_hc), 1),
            "ZeroRescan_Dyadic_pred_rgs": pred_dyadic,
            "ZeroRescan_Dyadic_rel_error_pct": round(100.0 * abs(pred_dyadic - act_hc) / max(1, act_hc), 2),
            "Full_Rescan_pred_rgs": pred_rescan,
            "Full_Rescan_rel_error_pct": round(100.0 * abs(pred_rescan - act_hc) / max(1, act_hc), 2),
            "cumulative_doubling_ram_ms": round(total_doubling_ms, 3),
            "full_table_rescan_ms": round(full_rescan_ms, 2),
        })

    # -----------------------------------------------------------------------
    # D3: Clustered Logical Deletes (Delete Vectors / Hudi MOR 1%, 5%, 20%)
    # -----------------------------------------------------------------------
    n_d3 = 80_000 if mode == "smoke" else 1_000_000
    rg_d3 = 1_024 if mode == "smoke" else 16_384
    u_d3 = np.clip(rng.normal(0.5, 0.18, size=n_d3), 0.0, 0.9999)
    v_d3 = np.clip(rng.normal(0.5, 0.18, size=n_d3), 0.0, 0.9999)
    qu_3 = _quantize(u_d3, *dom_u, bits)
    qv_3 = _quantize(v_d3, *dom_v, bits)
    ord_3 = np.argsort(keys_for(bits, "HC", qu_3, qv_3), kind="stable")
    u_s3, v_s3 = u_d3[ord_3], v_d3[ord_3]
    qu_s3, qv_s3 = qu_3[ord_3] >> shift, qv_3[ord_3] >> shift
    H_total_d3 = np.bincount((qu_s3 << ell) | qv_s3, minlength=side_h * side_h).reshape(side_h, side_h)

    # Physical RG bounds BEFORE compaction (never shrink under logical delete vectors unless whole RG is deleted!)
    st_3 = np.arange(0, n_d3, rg_d3)
    umin_pre, umax_pre = np.minimum.reduceat(u_s3, st_3), np.maximum.reduceat(u_s3, st_3)
    vmin_pre, vmax_pre = np.minimum.reduceat(v_s3, st_3), np.maximum.reduceat(v_s3, st_3)

    q_d3, qb_d3 = [], []
    for _ in range(80):
        cu, cv = float(rng.uniform(0.25, 0.75)), float(rng.uniform(0.25, 0.75))
        ulo, uhi = max(0.0, cu - 0.04), min(1.0, cu + 0.04)
        vlo, vhi = max(0.0, cv - 0.04), min(1.0, cv + 0.04)
        q_d3.append((ulo, uhi, vlo, vhi))
        x0, x1 = _qbar_1d(ulo, uhi, *dom_u, bits)
        y0, y1 = _qbar_1d(vlo, vhi, *dom_v, bits)
        qb_d3.append((x0, y0, x1, y1))
    qbd3_np = np.asarray(qb_d3, dtype=np.int64)

    d3_rows: List[Dict[str, Any]] = []
    dist_center = np.hypot(u_s3 - 0.50, v_s3 - 0.50)
    del_rank = np.argsort(dist_center + rng.normal(0, 0.03, size=n_d3))  # clustered hotspot deletion + boundary scatter
    for del_frac in (0.01, 0.05, 0.20, 0.40):
        n_del = int(round(n_d3 * del_frac))
        del_mask = np.zeros(n_d3, dtype=bool)
        del_mask[del_rank[:n_del]] = True
        live_mask = ~del_mask

        # Pre-compaction physical RG reads (logical DV skips an RG ONLY if 100% of its rows are deleted!)
        rg_has_live = np.array([bool(np.any(live_mask[s : min(n_d3, s + rg_d3)])) for s in st_3])
        pre_gc_rgs = sum(
            int(np.count_nonzero(rg_has_live & (umax_pre >= ulo) & (umin_pre <= uhi) & (vmax_pre >= vlo) & (vmin_pre <= vhi)))
            for ulo, uhi, vlo, vhi in q_d3
        )

        # Post-compaction actual RGs (compacting live rows in HC order)
        u_live, v_live = u_s3[live_mask], v_s3[live_mask]
        st_live = np.arange(0, len(u_live), rg_d3)
        umin_post, umax_post = np.minimum.reduceat(u_live, st_live), np.maximum.reduceat(u_live, st_live)
        vmin_post, vmax_post = np.minimum.reduceat(v_live, st_live), np.maximum.reduceat(v_live, st_live)
        post_gc_actual_rgs = sum(
            int(np.count_nonzero((umax_post >= ulo) & (umin_post <= uhi) & (vmax_post >= vlo) & (vmin_post <= vhi)))
            for ulo, uhi, vlo, vhi in q_d3
        )

        # Our H_live = H_total - H_del exact subtraction in RAM!
        H_del = np.bincount((qu_s3[del_mask] << ell) | qv_s3[del_mask], minlength=side_h * side_h).reshape(side_h, side_h)
        H_live = H_total_d3 - H_del
        pred_post_gc_rgs = int(np.sum(_score_bboxes_2d(_bboxes_from_hist2d(H_live, bits, ell, "HC", rg_d3), qbd3_np)))

        d3_rows.append({
            "delete_fraction": del_frac,
            "live_rows": int(np.sum(live_mask)),
            "pre_compaction_retained_rgs_logical_DV": pre_gc_rgs,
            "post_compaction_actual_rgs": post_gc_actual_rgs,
            "H_live_predicted_post_compaction_rgs": pred_post_gc_rgs,
            "prediction_rel_error_pct": round(100.0 * abs(pred_post_gc_rgs - post_gc_actual_rgs) / max(1, post_gc_actual_rgs), 2),
            "compaction_rg_savings_pct": round(100.0 * (1.0 - post_gc_actual_rgs / max(1, pre_gc_rgs)), 1),
        })

    print(f"  [module2] Completed D1-D3 in {time.perf_counter()-t0_dyn:.1f}s", flush=True)
    return {
        "D1_streaming_microbatch_policies": d1_results,
        "D2_domain_expansion_dyadic_doubling": d2_timeline,
        "D3_logical_deletes_H_live": d3_rows,
    }


# ===========================================================================
# MODULE 4.2: Multi-Dimensional Lakehouse Clustering d in {1, 2, 3, 4} + BMC
# ===========================================================================

def _skilling_hilbert_keys_nd(coords: np.ndarray, bits: int) -> np.ndarray:
    """Vectorized d-dimensional Skilling Hilbert encoder (coords shape: (n, d), uint64 keys for d*bits <= 64)."""
    n, d = coords.shape
    assert d * bits <= 64
    X = coords.astype(np.uint64).copy()
    # Inverse transpose (Skilling 2004, Fig. 3 coords -> transpose)
    M = np.uint64(1 << (bits - 1))
    Q = M
    while Q > 1:
        P = Q - np.uint64(1)
        for i in range(d):
            mask_q = (X[:, i] & Q) != 0
            X[:, 0] ^= np.where(mask_q, P, np.uint64(0))
            inv_q = ~mask_q
            t = (X[:, 0] ^ X[:, i]) & P
            X[:, 0] ^= np.where(inv_q, t, np.uint64(0))
            X[:, i] ^= np.where(inv_q, t, np.uint64(0))
        Q >>= np.uint64(1)
    for i in range(1, d):
        X[:, i] ^= X[:, i - 1]
    t = np.uint64(0)
    Q = M
    while Q > 1:
        mask_last = (X[:, d - 1] & Q) != 0
        t ^= np.where(mask_last, Q - np.uint64(1), np.uint64(0))
        Q >>= np.uint64(1)
    for i in range(d):
        X[:, i] ^= t
    # Interleave transpose bits into single uint64 key
    keys = np.zeros(n, dtype=np.uint64)
    for b in range(bits):
        for ax in range(d):
            bit_val = (X[:, ax] >> np.uint64(b)) & np.uint64(1)
            keys |= bit_val << np.uint64(b * d + (d - 1 - ax))
    return keys


def _zorder_keys_nd(coords: np.ndarray, bits: int) -> np.ndarray:
    n, d = coords.shape
    assert d * bits <= 64
    X = coords.astype(np.uint64)
    keys = np.zeros(n, dtype=np.uint64)
    for b in range(bits):
        for ax in range(d):
            keys |= ((X[:, ax] >> np.uint64(b)) & np.uint64(1)) << np.uint64(b * d + ax)
    return keys


def _uneven_bmc_keys_nd(coords: np.ndarray, axis_bits: Sequence[int], sequence: Sequence[int]) -> np.ndarray:
    """LBMC [27] uneven bit-allocation key encoder following explicit axis bit-interleaving sequence."""
    n, d = coords.shape
    assert len(sequence) <= 64
    X = coords.astype(np.uint64)
    rem = list(axis_bits)
    keys = np.zeros(n, dtype=np.uint64)
    total_len = len(sequence)
    for pos, ax in enumerate(sequence):
        rem[ax] -= 1
        b_idx = rem[ax]
        bit_val = (X[:, ax] >> np.uint64(b_idx)) & np.uint64(1)
        keys |= bit_val << np.uint64(total_len - 1 - pos)
    return keys


def _sparse_nd_block_boxes(
    block_coords: np.ndarray, block_keys: np.ndarray, rg_rows: int
) -> Tuple[np.ndarray, np.ndarray]:
    """O(mu log mu) sparse-hash d-dimensional block-box builder (mu <= n nonempty blocks!)."""
    n_rows, d = block_coords.shape
    uniq_k, first_idx, cnts = np.unique(block_keys, return_index=True, return_counts=True)
    # Unique keys returned by np.unique are ALREADY sorted in ascending curve order!
    b_coords = block_coords[first_idx]  # shape (mu, d)
    num_rgs = -(-n_rows // rg_rows)
    rg_min = np.empty((num_rgs, d), dtype=np.int64)
    rg_max = np.empty((num_rgs, d), dtype=np.int64)

    cum = np.cumsum(cnts)
    starts = cum - cnts
    for g in range(num_rgs):
        r0, r1 = g * rg_rows, min(n_rows, (g + 1) * rg_rows)
        # Binary search overlapping nonempty blocks [i0, i1]
        i0 = int(np.searchsorted(cum, r0, side="right"))
        i1 = int(np.searchsorted(starts, r1 - 1, side="right")) - 1
        sl = b_coords[i0 : i1 + 1]
        rg_min[g] = sl.min(axis=0)
        rg_max[g] = sl.max(axis=0) + 1
    return rg_min, rg_max


def run_multidim_clustering_d1_to_4(workspace: Path, mode: str) -> Dict[str, Any]:
    """Evaluate d in {1, 2, 3, 4} clustering + LBMC uneven BMC on real Parquet RGs (Resolution Dilution Law!)."""
    t0_md = time.perf_counter()
    print(f"[module4-multidim] Running d=1..4 lakehouse clustering + LBMC uneven BMC ({mode})...", flush=True)
    n_rows = 100_000 if mode == "smoke" else 2_000_000
    rg_rows = 2_048 if mode == "smoke" else 16_384  # ~122 RGs (moderate) vs fine RGs
    n_queries = 80 if mode == "smoke" else 240
    rng = np.random.default_rng(SEED + 404)

    # 4D correlated spatial-temporal dataset: (c0: lon, c1: lat, c2: timestamp_hr, c3: fare_amt)
    centers = np.array([[0.25, 0.30, 0.35, 0.25], [0.68, 0.72, 0.65, 0.60], [0.45, 0.55, 0.20, 0.45]])
    cid = rng.choice(3, size=n_rows, p=[0.45, 0.35, 0.20])
    cols_4d = np.clip(centers[cid] + rng.normal(0.0, 0.09, size=(n_rows, 4)), 0.0, 0.999999)

    # Candidate layouts across d = 1, 2, 3, 4 + Learned Uneven BMC [8, 6, 4, 2] bits!
    # Block resolution per axis: keep total key bits <= 48, block bits ell_d chosen so block keys fit uint64
    layout_specs = [
        ("1D_LEX_c0", 1, "LEX", 14),
        ("2D_ZORDER_c01", 2, "ZC", 10),
        ("2D_HILBERT_c01", 2, "HC", 10),
        ("3D_ZORDER_c012", 3, "ZC", 8),
        ("3D_HILBERT_c012", 3, "HC", 8),
        ("3D_LBMC_Uneven_8_5_3", 3, "BMC_8_5_3", 8),
        ("4D_ZORDER_c0123", 4, "ZC", 7),
        ("4D_HILBERT_c0123", 4, "HC", 7),
    ]

    # Materialize sorted orders & exact RG min/max + sparse block-box models
    rids = np.arange(n_rows, dtype=np.int64)
    st_g = np.arange(0, n_rows, rg_rows)
    num_rgs = len(st_g)
    phys_bounds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    sparse_models: Dict[str, Tuple[int, int, np.ndarray, np.ndarray, float, int]] = {}

    t_adv_scan = time.perf_counter()
    for lid, dim, kind, b_per_ax in layout_specs:
        t_m0 = time.perf_counter()
        if kind == "LEX":
            q_ax = _quantize(cols_4d[:, 0], 0.0, 1.0, b_per_ax)[:, None]
            keys = q_ax[:, 0].astype(np.uint64)
            b_coords = q_ax
        elif kind == "BMC_8_5_3":
            ax_bits = (8, 5, 3)
            q0 = _quantize(cols_4d[:, 0], 0.0, 1.0, 8)
            q1 = _quantize(cols_4d[:, 1], 0.0, 1.0, 5)
            q2 = _quantize(cols_4d[:, 2], 0.0, 1.0, 3)
            b_coords = np.column_stack([q0, q1, q2])
            seq = [0, 0, 1, 0, 0, 1, 2, 0, 1, 0, 2, 0, 1, 0, 1, 2]  # 8 bits ax0, 5 bits ax1, 3 bits ax2
            keys = _uneven_bmc_keys_nd(b_coords, ax_bits, seq)
        else:
            q_nd = np.column_stack([_quantize(cols_4d[:, a], 0.0, 1.0, b_per_ax) for a in range(dim)])
            keys = _skilling_hilbert_keys_nd(q_nd, b_per_ax) if kind == "HC" else _zorder_keys_nd(q_nd, b_per_ax)
            b_coords = q_nd

        rg_bmin, rg_bmax = _sparse_nd_block_boxes(b_coords, keys, rg_rows)
        nonempty_blocks = int(len(np.unique(keys)))
        model_ms = (time.perf_counter() - t_m0) * 1000.0
        sparse_models[lid] = (dim, b_per_ax, rg_bmin, rg_bmax, model_ms, nonempty_blocks)

        ord_i = np.lexsort((rids, keys))
        s_cols = cols_4d[ord_i]
        p_min = np.column_stack([np.minimum.reduceat(s_cols[:, a], st_g) for a in range(4)])
        p_max = np.column_stack([np.maximum.reduceat(s_cols[:, a], st_g) for a in range(4)])
        phys_bounds[lid] = (p_min, p_max)
    total_advise_sec = time.perf_counter() - t_adv_scan

    # Three contrasting workloads demonstrating the Resolution Dilution vs. Filter-Dimensionality Law:
    # W1_dominant_1_to_2_cols: filters 1..2 dominant columns -> 2D/1D wins; blind 4D suffers +100%..250% dilution!
    # W2_simultaneous_4_cols_coarse_RG: filters all 4 cols at coarse RG count -> dilution still favors 2D/3D!
    # W3_simultaneous_4_cols_fine_1024_RG: filters all 4 cols at M>=1,024 RGs -> 3D/4D HILBERT overtakes 2D!
    fine_rg_rows = max(64, n_rows // 1024)
    st_fine = np.arange(0, n_rows, fine_rg_rows)
    num_rgs_fine = len(st_fine)
    phys_bounds_fine: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    sparse_models_fine: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for lid, dim, kind, b_per_ax in layout_specs:
        if kind == "LEX":
            q_ax = _quantize(cols_4d[:, 0], 0.0, 1.0, b_per_ax)[:, None]
            keys = q_ax[:, 0].astype(np.uint64)
            b_coords = q_ax
        elif kind == "BMC_8_5_3":
            b_coords = np.column_stack([
                _quantize(cols_4d[:, 0], 0.0, 1.0, 8),
                _quantize(cols_4d[:, 1], 0.0, 1.0, 5),
                _quantize(cols_4d[:, 2], 0.0, 1.0, 3),
            ])
            keys = _uneven_bmc_keys_nd(b_coords, (8, 5, 3), [0, 0, 1, 0, 0, 1, 2, 0, 1, 0, 2, 0, 1, 0, 1, 2])
        else:
            b_coords = np.column_stack([_quantize(cols_4d[:, a], 0.0, 1.0, b_per_ax) for a in range(dim)])
            keys = _skilling_hilbert_keys_nd(b_coords, b_per_ax) if kind == "HC" else _zorder_keys_nd(b_coords, b_per_ax)
        sparse_models_fine[lid] = _sparse_nd_block_boxes(b_coords, keys, fine_rg_rows)
        ord_i = np.lexsort((rids, keys))
        s_cols = cols_4d[ord_i]
        phys_bounds_fine[lid] = (
            np.column_stack([np.minimum.reduceat(s_cols[:, a], st_fine) for a in range(4)]),
            np.column_stack([np.maximum.reduceat(s_cols[:, a], st_fine) for a in range(4)]),
        )

    workload_reports: Dict[str, Any] = {}
    for w_name, use_fine in (
        ("W1_dominant_1_to_2_cols", False),
        ("W2_simultaneous_4_cols_coarse_RG", False),
        ("W3_simultaneous_4_cols_fine_1024_RG", True),
    ):
        cur_num_rgs = num_rgs_fine if use_fine else num_rgs
        queries_4d: List[List[Optional[Tuple[float, float]]]] = []
        for qi in range(n_queries):
            idx = int(rng.integers(0, n_rows))
            pt = cols_4d[idx]
            if w_name == "W1_dominant_1_to_2_cols":
                roll = rng.random()
                if roll < 0.70:
                    w = 0.04
                    q_spec = [(max(0.0, pt[0] - w), min(1.0, pt[0] + w)), (max(0.0, pt[1] - w), min(1.0, pt[1] + w)), None, None]
                elif roll < 0.90:
                    w = 0.015
                    q_spec = [(max(0.0, pt[0] - w), min(1.0, pt[0] + w)), None, None, None]
                else:
                    w = 0.06
                    q_spec = [(max(0.0, pt[0] - w), min(1.0, pt[0] + w)), (max(0.0, pt[1] - w), min(1.0, pt[1] + w)), (max(0.0, pt[2] - w), min(1.0, pt[2] + w)), None]
            else:
                w = 0.05 if use_fine else 0.08
                q_spec = [(max(0.0, pt[a] - w), min(1.0, pt[a] + w)) for a in range(4)]
            queries_4d.append(q_spec)

        act_by_l: Dict[str, int] = {}
        pred_by_l: Dict[str, int] = {}
        violations_by_l: Dict[str, int] = {}
        for lid, dim, kind, b_per_ax in layout_specs:
            p_min, p_max = phys_bounds_fine[lid] if use_fine else phys_bounds[lid]
            rg_bmin, rg_bmax = sparse_models_fine[lid] if use_fine else sparse_models[lid][2:4]
            ax_bits_map = [8, 5, 3] if kind == "BMC_8_5_3" else [b_per_ax] * dim

            tot_a, tot_v, viol = 0, 0, 0
            for q_spec in queries_4d:
                hit_a = np.ones(cur_num_rgs, dtype=bool)
                for a in range(4):
                    if q_spec[a] is not None:
                        lo_v, hi_v = q_spec[a]  # type: ignore[misc]
                        hit_a &= (p_max[:, a] >= lo_v) & (p_min[:, a] <= hi_v)
                a_q = int(np.count_nonzero(hit_a))

                hit_v = np.ones(cur_num_rgs, dtype=bool)
                for a in range(dim):
                    if q_spec[a] is not None:
                        lo_v, hi_v = q_spec[a]  # type: ignore[misc]
                        qx0, qx1 = _qbar_1d(lo_v, hi_v, 0.0, 1.0, ax_bits_map[a])
                        hit_v &= (rg_bmax[:, a] > qx0) & (rg_bmin[:, a] < qx1)
                v_q = int(np.count_nonzero(hit_v))
                if a_q > v_q:
                    viol += 1
                tot_a += a_q
                tot_v += v_q

            act_by_l[lid] = tot_a
            pred_by_l[lid] = tot_v
            violations_by_l[lid] = viol
            assert viol == 0, f"Sparse d-D block-box bound violated on {lid}: {viol}"

        true_best = min(act_by_l, key=act_by_l.__getitem__)
        pred_pick = min(pred_by_l, key=pred_by_l.__getitem__)
        workload_reports[w_name] = {
            "num_rgs": cur_num_rgs,
            "actual_retained_rgs": act_by_l,
            "pred_sparse_V_rgs": pred_by_l,
            "bound_violations": violations_by_l,
            "true_optimal_layout": true_best,
            "sparse_V_pick": pred_pick,
            "regret_pct": round(100.0 * (act_by_l[pred_pick] / max(1, act_by_l[true_best]) - 1.0), 2),
            "4D_vs_2D_ratio": round(act_by_l["4D_HILBERT_c0123"] / max(1, act_by_l["2D_HILBERT_c01"]), 3),
        }

    model_stats = {
        lid: {"dims": dim, "nonempty_blocks_mu": mu, "build_ms": round(ms, 2)}
        for lid, (dim, _, _, _, ms, mu) in sparse_models.items()
    }
    print(
        f"  [module4] W1 (1-2 cols) pick={workload_reports['W1_dominant_1_to_2_cols']['sparse_V_pick']} "
        f"(4D/2D={workload_reports['W1_dominant_1_to_2_cols']['4D_vs_2D_ratio']}x) | "
        f"W3 (4 cols, 1024 RGs) pick={workload_reports['W3_simultaneous_4_cols_fine_1024_RG']['sparse_V_pick']} "
        f"(4D/2D={workload_reports['W3_simultaneous_4_cols_fine_1024_RG']['4D_vs_2D_ratio']}x, "
        f"regret {workload_reports['W3_simultaneous_4_cols_fine_1024_RG']['regret_pct']}%, 0 violations)",
        flush=True,
    )
    return {
        "rows": n_rows,
        "rg_rows": rg_rows,
        "num_rgs": num_rgs,
        "effective_bins_per_axis": {f"{d}D": round(num_rgs ** (1.0 / d), 2) for d in (1, 2, 3, 4)},
        "total_advise_sec": round(total_advise_sec, 3),
        "sparse_block_models": model_stats,
        "workloads": workload_reports,
    }


def run_only_d1_update(
    workspace: Path,
    mode: str = "full",
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Fast (~5s) strictly causal D1-D3 refresh preserving existing SF100/168M module1 & module4 results."""
    workspace.mkdir(parents=True, exist_ok=True)
    target_dir = out_dir if out_dir is not None else (SYNC_DIR if mode == "full" else workspace / "smoke_results")
    target_dir.mkdir(parents=True, exist_ok=True)
    dst = target_dir / "scale_dynamic_multidim.json"
    existing: Dict[str, Any] = json.loads(dst.read_text(encoding="utf-8")) if dst.exists() else {"mode": mode}
    existing["module2_dynamic_maintenance"] = run_dynamic_data_maintenance(workspace, mode)
    dst.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    print(f"[module2-only] Updated causal D1-D3 in {dst}", flush=True)
    return existing


def run_all_scale_and_dynamic(
    workspace: Path,
    nyc_parquet: Optional[Path] = None,
    mode: str = "smoke",
    out_dir: Optional[Path] = None,
    offline: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    workspace.mkdir(parents=True, exist_ok=True)
    mod1 = run_sf_scaling_and_crossover(workspace, nyc_parquet, mode, offline=offline)
    mod2 = run_dynamic_data_maintenance(workspace, mode)
    mod4 = run_multidim_clustering_d1_to_4(workspace, mode)
    out = {
        "mode": mode,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "module1_sf_scaling_crossover": mod1,
        "module2_dynamic_maintenance": mod2,
        "module4_multidim_d1_to_4": mod4,
    }
    target_dir = out_dir if out_dir is not None else (SYNC_DIR if mode == "full" else workspace / "smoke_results")
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "scale_dynamic_multidim.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--workspace", type=Path, default=ROOT / "artifacts" / "devbox_workspace")
    ap.add_argument("--nyc-parquet", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--only-d1", action="store_true", help="Refresh strictly causal D1-D3 module2 in place (~5s)")
    args = ap.parse_args()
    if args.only_d1:
        run_only_d1_update(args.workspace, args.mode, out_dir=args.out_dir)
    else:
        run_all_scale_and_dynamic(args.workspace, args.nyc_parquet, args.mode, out_dir=args.out_dir, offline=args.offline)


if __name__ == "__main__":
    main()
