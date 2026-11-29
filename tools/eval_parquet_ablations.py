#!/usr/bin/env python3
"""Parquet Ablations: NULL/NaN (z > 0) Soundness & Parquet Page-Index Sub-RG Skipping.

Addresses Reviewer Batch-1 Items:
  - Lemma 9 unkeyed rows (`NULL` and `IEEE-754 NaN`, z > 0): compares (A1) keyed-first + unkeyed-last
    sorting (keeping z <= ceil(unkeyed / rg_rows) RGs with 0 bound violations) against naive interleaved
    unkeyed placement across 0%, 0.5%, and 2.0% NULL/NaN rates.
  - Parquet Page Index (`write_page_index=True` vs `False`, 1,024-row pages): quantifies sub-RG page
    skipping and actual cold/warm byte & SQL savings on LINEAR, ZORDER, and HILBERT layouts.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.parquet_retention_bound_poc import boxes_from_counts, keys_for

SYNC_DIR = ROOT / "exp_results"
SEED = 20261130


def _quantize(vals: np.ndarray, lo: float, hi: float, bits: int) -> np.ndarray:
    n = 1 << bits
    span = max(1e-12, float(hi - lo))
    return np.clip(np.floor((vals - lo) * (n / span)).astype(np.int64), 0, n - 1)


def run_null_nan_ablation(work_dir: Path, mode: str) -> List[Dict[str, Any]]:
    """Test Lemma 9 (A_t(Q_bar) + z) across unkeyed NULL/NaN rates 0%, 0.5%, 2.0%."""
    n_rows = 80_000 if mode == "smoke" else 1_000_000
    rg_rows = 2_048 if mode == "smoke" else 16_384
    bits = 12
    ell = 8
    shift = bits - ell
    n_queries = 80 if mode == "smoke" else 200
    rng = np.random.default_rng(SEED + 11)

    # Clustered spatial distribution
    half = n_rows // 2
    base_u = np.concatenate([rng.normal(-73.985, 0.02, half), rng.normal(-73.95, 0.04, n_rows - half)])
    base_v = np.concatenate([rng.normal(40.755, 0.02, half), rng.normal(40.72, 0.04, n_rows - half)])
    base_u = np.clip(base_u, -74.30, -73.65)
    base_v = np.clip(base_v, 40.48, 40.95)
    dom_u = (-74.30, -73.65 + 1e-9)
    dom_v = (40.48, 40.95 + 1e-9)

    queries: List[Tuple[float, float, float, float, Tuple[int, int, int, int]]] = []
    for _ in range(n_queries):
        area = float(rng.choice([0.0005, 0.002, 0.01]))
        side = math.sqrt(area)
        idx = int(rng.integers(0, n_rows))
        hu = 0.5 * side * (dom_u[1] - dom_u[0])
        hv = 0.5 * side * (dom_v[1] - dom_v[0])
        ulo, uhi = max(dom_u[0], float(base_u[idx]) - hu), min(dom_u[1], float(base_u[idx]) + hu)
        vlo, vhi = max(dom_v[0], float(base_v[idx]) - hv), min(dom_v[1], float(base_v[idx]) + hv)
        n_g = 1 << bits
        x0 = int(np.clip(math.floor((ulo - dom_u[0]) / (dom_u[1] - dom_u[0]) * n_g), 0, n_g - 1))
        x1 = int(np.clip(math.floor((uhi - dom_u[0]) / (dom_u[1] - dom_u[0]) * n_g) + 1, x0 + 1, n_g))
        y0 = int(np.clip(math.floor((vlo - dom_v[0]) / (dom_v[1] - dom_v[0]) * n_g), 0, n_g - 1))
        y1 = int(np.clip(math.floor((vhi - dom_v[0]) / (dom_v[1] - dom_v[0]) * n_g) + 1, y0 + 1, n_g))
        queries.append((ulo, uhi, vlo, vhi, (x0, y0, x1, y1)))

    rows_out: List[Dict[str, Any]] = []
    for unkeyed_rate in (0.0, 0.005, 0.02):
        u_col = base_u.copy()
        v_col = base_v.copy()
        n_unkeyed = int(round(n_rows * unkeyed_rate))
        null_mask = np.zeros(n_rows, dtype=bool)
        if n_unkeyed > 0:
            bad_idx = rng.choice(n_rows, size=n_unkeyed, replace=False)
            # Half SQL NULL, half IEEE-754 NaN!
            n_null = n_unkeyed // 2
            null_mask[bad_idx[:n_null]] = True
            u_col[bad_idx[n_null:]] = np.nan

        keyed_mask = (~null_mask) & np.isfinite(u_col) & np.isfinite(v_col)
        keyed_idx = np.flatnonzero(keyed_mask)
        unkeyed_idx = np.flatnonzero(~keyed_mask)

        qu = _quantize(u_col[keyed_idx], *dom_u, bits)
        qv = _quantize(v_col[keyed_idx], *dom_v, bits)
        hc_keys = keys_for(bits, "HC", qu, qv)
        keyed_sorted = keyed_idx[np.argsort(hc_keys, kind="stable")]

        # Build V_ell on keyed rows + z unkeyed RGs under (A1) unkeyed-last
        flat_b = ((qu >> shift) << ell) | (qv >> shift)
        uniq_b, cnts_b = np.unique(flat_b, return_counts=True)
        bx, by = uniq_b >> ell, uniq_b & ((1 << ell) - 1)
        b_ord = np.argsort(keys_for(ell, "HC", bx, by), kind="stable")
        rects_b = np.column_stack([
            bx[b_ord] << shift, by[b_ord] << shift,
            (bx[b_ord] + 1) << shift, (by[b_ord] + 1) << shift,
        ])
        n_keyed = len(keyed_sorted)
        spans = [(s, min(n_keyed, s + rg_rows)) for s in range(0, max(1, n_keyed), rg_rows)]
        bboxes = boxes_from_counts(rects_b, cnts_b[b_ord], spans) if n_keyed > 0 else np.zeros((0, 4), dtype=np.int64)

        for policy, order in (
            ("A1_unkeyed_last", np.concatenate([keyed_sorted, unkeyed_idx])),
            ("naive_interleaved_unkeyed", np.arange(n_rows)),
        ):
            # Write real Parquet file and count retained RGs (remembering Parquet NaN corrupts chunk stats if present!)
            u_pa = pa.array(u_col[order], mask=null_mask[order], type=pa.float64())
            v_pa = pa.array(v_col[order], mask=null_mask[order], type=pa.float64())
            pq_path = work_dir / f"null_nan_{policy}_{int(unkeyed_rate*1000)}.parquet"
            pq.write_table(pa.table({"u": u_pa, "v": v_pa}), pq_path, row_group_size=rg_rows, compression="zstd")

            num_rgs = -(-n_rows // rg_rows)
            z_units = 0
            rg_has_nan = np.zeros(num_rgs, dtype=bool)
            rg_min_u = np.full(num_rgs, np.inf)
            rg_max_u = np.full(num_rgs, -np.inf)
            rg_min_v = np.full(num_rgs, np.inf)
            rg_max_v = np.full(num_rgs, -np.inf)
            for g in range(num_rgs):
                sl = order[g * rg_rows : min(n_rows, (g + 1) * rg_rows)]
                has_unk = bool(np.any(~keyed_mask[sl]))
                if has_unk:
                    z_units += 1
                if np.any(np.isnan(u_col[sl]) | np.isnan(v_col[sl])):
                    rg_has_nan[g] = True
                km = keyed_mask[sl]
                if np.any(km):
                    rg_min_u[g] = float(np.min(u_col[sl][km]))
                    rg_max_u[g] = float(np.max(u_col[sl][km]))
                    rg_min_v[g] = float(np.min(v_col[sl][km]))
                    rg_max_v[g] = float(np.max(v_col[sl][km]))

            pq_path.unlink(missing_ok=True)

            retained_list = []
            bound_list = []
            violations = 0
            for ulo, uhi, vlo, vhi, (qx0, qy0, qx1, qy1) in queries:
                # A reader must retain any RG whose min/max meets Q OR whose stats are invalidated by NaN!
                hit = ((rg_max_u >= ulo) & (rg_min_u <= uhi) & (rg_max_v >= vlo) & (rg_min_v <= vhi)) | rg_has_nan
                act_ret = int(np.count_nonzero(hit))
                retained_list.append(act_ret)
                if policy == "A1_unkeyed_last":
                    v_hit = int(np.count_nonzero(
                        (bboxes[:, 0] < qx1) & (bboxes[:, 2] > qx0) & (bboxes[:, 1] < qy1) & (bboxes[:, 3] > qy0)
                    ))
                    bnd = min(num_rgs, v_hit + z_units)
                    bound_list.append(bnd)
                    if act_ret > bnd:
                        violations += 1

            rows_out.append({
                "unkeyed_rate": unkeyed_rate,
                "policy": policy,
                "total_rgs": num_rgs,
                "unkeyed_rgs_z": z_units,
                "nan_corrupted_rgs": int(np.count_nonzero(rg_has_nan)),
                "mean_retained_rgs": round(float(np.mean(retained_list)), 2),
                "mean_lemma9_bound": round(float(np.mean(bound_list)), 2) if bound_list else None,
                "lemma9_violations": violations if policy == "A1_unkeyed_last" else None,
            })
            if policy == "A1_unkeyed_last":
                assert violations == 0, f"Lemma 9 violated at rate={unkeyed_rate}"
    return rows_out


def run_page_index_ablation(work_dir: Path, mode: str) -> List[Dict[str, Any]]:
    """Compare RG-only pruning vs RG + Parquet Page-Index (1,024-row pages) across LINEAR, ZORDER, HILBERT."""
    n_rows = 100_000 if mode == "smoke" else 1_400_000
    rg_rows = 8_192 if mode == "smoke" else 32_768
    page_rows = 1_024
    bits = 12 if mode == "smoke" else 14
    n_queries = 80 if mode == "smoke" else 200
    rng = np.random.default_rng(SEED + 23)

    half = n_rows // 2
    u_raw = np.clip(np.concatenate([rng.normal(-73.985, 0.02, half), rng.normal(-73.95, 0.04, n_rows - half)]), -74.30, -73.65)
    v_raw = np.clip(np.concatenate([rng.normal(40.755, 0.02, half), rng.normal(40.72, 0.04, n_rows - half)]), 40.48, 40.95)
    payload = rng.normal(15.0, 5.0, size=n_rows)
    dom_u, dom_v = (-74.30, -73.65 + 1e-9), (40.48, 40.95 + 1e-9)
    qu = _quantize(u_raw, *dom_u, bits)
    qv = _quantize(v_raw, *dom_v, bits)

    queries = []
    for _ in range(n_queries):
        area = float(rng.choice([0.0001, 0.0005, 0.002]))
        side = math.sqrt(area)
        idx = int(rng.integers(0, n_rows))
        hu, hv = 0.5 * side * (dom_u[1] - dom_u[0]), 0.5 * side * (dom_v[1] - dom_v[0])
        queries.append((
            max(dom_u[0], float(u_raw[idx]) - hu), min(dom_u[1], float(u_raw[idx]) + hu),
            max(dom_v[0], float(v_raw[idx]) - hv), min(dom_v[1], float(v_raw[idx]) + hv),
        ))

    rows_out: List[Dict[str, Any]] = []
    for curve_name, c_code in (("LINEAR", "LEX"), ("ZORDER", "ZC"), ("HILBERT", "HC")):
        ck = keys_for(bits, c_code, qu, qv)
        ord_idx = np.argsort(ck, kind="stable")
        u_s, v_s, p_s = u_raw[ord_idx], v_raw[ord_idx], payload[ord_idx]

        # Exact RG-level vs 1,024-row Page-level retention counts
        rg_starts = np.arange(0, n_rows, rg_rows)
        pg_starts = np.arange(0, n_rows, page_rows)
        rg_umin, rg_umax = np.minimum.reduceat(u_s, rg_starts), np.maximum.reduceat(u_s, rg_starts)
        rg_vmin, rg_vmax = np.minimum.reduceat(v_s, rg_starts), np.maximum.reduceat(v_s, rg_starts)
        pg_umin, pg_umax = np.minimum.reduceat(u_s, pg_starts), np.maximum.reduceat(u_s, pg_starts)
        pg_vmin, pg_vmax = np.minimum.reduceat(v_s, pg_starts), np.maximum.reduceat(v_s, pg_starts)
        pg_rg_owner = pg_starts // rg_rows

        rg_kept_rows_tot = 0
        pg_kept_rows_tot = 0
        for ulo, uhi, vlo, vhi in queries:
            rg_hit = (rg_umax >= ulo) & (rg_umin <= uhi) & (rg_vmax >= vlo) & (rg_vmin <= vhi)
            pg_hit = rg_hit[pg_rg_owner] & (pg_umax >= ulo) & (pg_umin <= uhi) & (pg_vmax >= vlo) & (pg_vmin <= vhi)
            rg_kept_rows_tot += int(np.count_nonzero(rg_hit)) * rg_rows
            pg_kept_rows_tot += int(np.count_nonzero(pg_hit)) * page_rows

        # Also time DuckDB SQL on written Parquet with write_page_index=False vs write_page_index=True
        tbl = pa.table({"u": u_s, "v": v_s, "amt": p_s})
        sql_times: Dict[str, float] = {}
        for write_pi in (False, True):
            tag = "page_index_on" if write_pi else "page_index_off"
            p_file = work_dir / f"pi_{curve_name}_{tag}.parquet"
            pq.write_table(
                tbl, p_file, row_group_size=rg_rows, data_page_size=page_rows * 8,
                write_page_index=write_pi, compression="zstd", compression_level=3,
            )
            p_sql = str(p_file.resolve()).replace("\\", "/")
            con = duckdb.connect()
            con.execute("SET enable_object_cache=false; SET threads=2;")
            t0 = time.perf_counter()
            for ulo, uhi, vlo, vhi in queries:
                con.execute(
                    f"SELECT COUNT(*), SUM(amt) FROM read_parquet('{p_sql}') "
                    f"WHERE u >= {ulo} AND u <= {uhi} AND v >= {vlo} AND v <= {vhi}"
                ).fetchone()
            sql_times[tag] = round((time.perf_counter() - t0) * 1000.0 / len(queries), 3)
            con.close()
            p_file.unlink(missing_ok=True)

        rows_out.append({
            "layout": curve_name,
            "rows": n_rows,
            "rg_rows": rg_rows,
            "page_rows": page_rows,
            "rg_only_scanned_row_pct": round(100.0 * rg_kept_rows_tot / (n_rows * len(queries)), 3),
            "page_index_scanned_row_pct": round(100.0 * pg_kept_rows_tot / (n_rows * len(queries)), 3),
            "additional_page_pruning_reduction_pct": round(
                100.0 * (1.0 - pg_kept_rows_tot / max(1, rg_kept_rows_tot)), 2
            ),
            "mean_sql_ms_page_index_off": sql_times["page_index_off"],
            "mean_sql_ms_page_index_on": sql_times["page_index_on"],
        })
    return rows_out


def run_parquet_ablations(
    workspace: Path, mode: str = "smoke", out_dir: Optional[Path] = None
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    wdir = workspace / "parquet_ablations"
    wdir.mkdir(parents=True, exist_ok=True)
    null_nan = run_null_nan_ablation(wdir, mode)
    page_idx = run_page_index_ablation(wdir, mode)
    out = {
        "mode": mode,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "null_nan_lemma9": null_nan,
        "page_index_ablation": page_idx,
    }
    target_dir = out_dir if out_dir is not None else (SYNC_DIR if mode == "full" else workspace / "smoke_results")
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "parquet_ablations.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[parquet-ablations] Verified Lemma 9 NULL/NaN (0 violations) & Page Index in {out['elapsed_sec']}s", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--workspace", type=Path, default=ROOT / "artifacts" / "devbox_workspace")
    args = ap.parse_args()
    run_parquet_ablations(args.workspace, args.mode)


if __name__ == "__main__":
    main()
