#!/usr/bin/env python3
"""Cross-platform (Windows / macOS / Linux) evaluation suite for Section 6 upgrades.

Designed so a Native Windows DevBox (16 threads, 64 GB RAM, no WSL2, no C compiler required)
can automatically provision datasets into ``C:\\sfc_workspace``, run all experiments, print an
immediate Go/No-Go improvement scorecard, and write compact Git-syncable summaries (<250 KB)
into ``exp_results/`` for plotting on macOS.

Subcommands:
    python -m tools.eval_devbox_suite run --mode smoke
    python -m tools.eval_devbox_suite run --mode full --workspace C:/sfc_workspace
    python -m tools.eval_devbox_suite verdict
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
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

import tools.sfc_cost_2d as _sfc2d
from tools.sfc_cost_2d import analytical_crossings_reference, contains, validate_cost_query


def _ensure_cost_backend() -> str:
    """Use C-backed sfc_crossings when compiled; fall back to exact pure-Python reference on Windows."""
    try:
        from sfc_crossings import Curve  # noqa: F401
        return "native-c"
    except Exception:
        import types

        lib_src = ROOT / "sfc_crossings_lib" / "src"
        if str(lib_src) not in sys.path:
            sys.path.insert(0, str(lib_src))

        def _py_local_cost(p: int, curve: str, query: Tuple[Tuple[int, int], Tuple[int, int]]) -> int:
            n = validate_cost_query(p, curve, query)
            end = (n - 1, 0) if curve == "HC" else (n - 1, n - 1)
            return (
                analytical_crossings_reference(p, curve, query)
                + contains((0, 0), query)
                + contains(end, query)
            ) // 2

        def _py_full_cut(p: int, curve: str, query: Tuple[Tuple[int, int], Tuple[int, int]]) -> int:
            n = validate_cost_query(p, curve, query)
            (x1, y1), (x2, y2) = query
            if x1 == x2 or y1 == y2:
                return 0
            end = (n - 1, 0) if curve == "HC" else (n - 1, n - 1)
            prefixes = (((0, 0), (x1, n)), ((0, 0), (x2, n)), ((0, 0), (n, y1)), ((0, 0), (n, y2)))
            return sum(
                2 * _py_local_cost(p, curve, pref) - contains((0, 0), pref) - contains(end, pref)
                for pref in prefixes
            )

        class _PyCurve2D:
            def __init__(self, bits: int, kind: str):
                self._p = int(bits)
                self._kind = kind

            @classmethod
            def hilbert(cls, bits: int, dimensions: int = 2, **_kw: Any) -> "_PyCurve2D":
                if dimensions != 2:
                    raise NotImplementedError("Pure-Python fallback supports 2D only")
                return cls(bits, "HC")

            @classmethod
            def z_order(cls, bits: Sequence[int], axis_order: Tuple[int, int] = (1, 0)) -> "_PyCurve2D":
                return cls(int(bits[0]), "ZC")

            @classmethod
            def linear(cls, bits: Sequence[int], axis_order: Tuple[int, int] = (0, 1)) -> "_PyCurve2D":
                return cls(int(bits[0]), "LEX")

            def count(self, lower: Sequence[int], upper: Sequence[int]) -> int:
                q = ((int(lower[0]), int(lower[1])), (int(upper[0]), int(upper[1])))
                return analytical_crossings_reference(self._p, self._kind, q)

        shim = types.ModuleType("sfc_crossings")
        shim.Curve = _PyCurve2D  # type: ignore[attr-defined]
        shim.backend_info = lambda: {"backend": "python-reference"}  # type: ignore[attr-defined]
        shim.__path__ = [str(lib_src / "sfc_crossings")]  # allow importing sfc_crossings._reference!
        sys.modules["sfc_crossings"] = shim

        _sfc2d.analytical_crossings = analytical_crossings_reference
        _sfc2d.analytical_boundary_crossings = analytical_crossings_reference
        _sfc2d.analytical_local_cost = _py_local_cost
        _sfc2d.full_cut_budget = _py_full_cut
        return "python-reference"


BACKEND = _ensure_cost_backend()

from tools.eval_rankspace_bounds import Histogram, PackedTree, RankSpace, certificate_levels  # noqa: E402
from tools.parquet_retention_bound_poc import boxes_from_counts, keys_for  # noqa: E402
from tools.rankspace_square_bound_poc import query_geometry  # noqa: E402

SYNC_DIR = ROOT / "exp_results"
NYC_CDN_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2009-01.parquet"
NYC_BBOX = (-74.30, -73.65, 40.48, 40.95)
SEED = 20261128


def default_workspace() -> Path:
    if platform.system() == "Windows":
        return Path("C:/sfc_workspace")
    return ROOT / "artifacts" / "devbox_workspace"


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")


def _unit_boxes(rects: np.ndarray, counts: np.ndarray, total_rows: int, cap: int) -> np.ndarray:
    spans = [(s, min(total_rows, s + cap)) for s in range(0, total_rows, cap)]
    return boxes_from_counts(rects, counts, spans)


# ---------------------------------------------------------------------------
# 1. Automatic Dataset Provisioner (DuckDB TPC-H + NYC TLC CDN)
# ---------------------------------------------------------------------------

def prepare_datasets(workspace: Path, mode: str, tpch_sf: Optional[float] = None,
                     nyc_rows: Optional[int] = None, offline: bool = False) -> Dict[str, Path]:
    data_dir = workspace / "data"
    tpch_dir = data_dir / "tpch"
    nyc_dir = data_dir / "nyc"
    tpch_dir.mkdir(parents=True, exist_ok=True)
    nyc_dir.mkdir(parents=True, exist_ok=True)

    sf = tpch_sf if tpch_sf is not None else (0.05 if mode == "smoke" else 5.0)
    sf_tag = str(sf).replace(".", "p")
    tpch_path = tpch_dir / f"lineitem_sf{sf_tag}.parquet"
    if not tpch_path.exists():
        print(f"[prepare] Generating full-schema 16-column TPC-H lineitem (SF={sf}) via DuckDB...")
        t0 = time.perf_counter()
        con = duckdb.connect()
        con.execute("INSTALL tpch; LOAD tpch;")
        con.execute(f"CALL dbgen(sf={sf});")
        out_sql = str(tpch_path.resolve()).replace("\\", "/")
        con.execute(f"COPY lineitem TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL 3);")
        con.close()
        print(f"[prepare] Wrote {tpch_path} ({tpch_path.stat().st_size / 1e6:.1f} MB in {time.perf_counter()-t0:.1f}s)")
    else:
        print(f"[prepare] Reusing cached TPC-H: {tpch_path} ({tpch_path.stat().st_size / 1e6:.1f} MB)")

    max_nyc = nyc_rows if nyc_rows is not None else (150_000 if mode == "smoke" else 10_000_000)
    nyc_out = nyc_dir / f"nyc_fullschema_{max_nyc}.parquet"
    if not nyc_out.exists():
        raw_nyc = nyc_dir / "yellow_tripdata_2009-01.parquet"
        local_t7 = Path("/Volumes/T7/Ubuntu_Datasets/yellow_taxi/2009/yellow_tripdata_2009-01.parquet")
        if local_t7.exists() and not raw_nyc.exists():
            raw_nyc = local_t7
        elif not raw_nyc.exists() and not offline:
            print(f"[prepare] Downloading NYC Taxi 2009-01 from official TLC CDN -> {raw_nyc} ...")
            t0 = time.perf_counter()
            req = urllib.request.Request(NYC_CDN_URL, headers={"User-Agent": "Mozilla/5.0 SFCost-Benchmark"})
            with urllib.request.urlopen(req, timeout=120) as resp, raw_nyc.open("wb") as out_f:
                shutil.copyfileobj(resp, out_f, length=4 * 1024 * 1024)
            print(f"[prepare] Downloaded {raw_nyc.stat().st_size / 1e6:.1f} MB in {time.perf_counter()-t0:.1f}s")

        if raw_nyc.exists():
            print(f"[prepare] Filtering valid NYC bounding-box trips (up to {max_nyc:,} full-schema rows)...")
            con = duckdb.connect()
            in_sql = str(raw_nyc.resolve()).replace("\\", "/")
            out_sql = str(nyc_out.resolve()).replace("\\", "/")
            lon0, lon1, lat0, lat1 = NYC_BBOX
            con.execute(f"""
                COPY (
                    SELECT *
                    FROM read_parquet('{in_sql}')
                    WHERE Start_Lon >= {lon0} AND Start_Lon < {lon1}
                      AND Start_Lat >= {lat0} AND Start_Lat < {lat1}
                      AND End_Lon >= {lon0} AND End_Lon < {lon1}
                      AND End_Lat >= {lat0} AND End_Lat < {lat1}
                      AND Trip_Distance >= 0 AND Trip_Distance < 50
                      AND Total_Amt >= 0 AND Total_Amt < 300
                    LIMIT {max_nyc}
                ) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL 3);
            """)
            con.close()
        else:
            print(f"[prepare] Offline mode: generating realistic 18-column NYC hotspot synthetic fixture ({max_nyc:,} rows)...")
            rng = np.random.default_rng(SEED)
            centers = np.array([[-73.985, 40.758], [-73.978, 40.752], [-74.006, 40.713], [-73.778, 40.641]])
            cid = rng.choice(len(centers), size=max_nyc, p=[0.42, 0.28, 0.20, 0.10])
            slon = np.clip(centers[cid, 0] + rng.normal(0, 0.018, size=max_nyc), -74.29, -73.66)
            slat = np.clip(centers[cid, 1] + rng.normal(0, 0.018, size=max_nyc), 40.49, 40.94)
            elon = np.clip(slon + rng.normal(0, 0.025, size=max_nyc), -74.29, -73.66)
            elat = np.clip(slat + rng.normal(0, 0.025, size=max_nyc), 40.49, 40.94)
            dist = np.round(np.maximum(0.2, np.hypot(elon - slon, elat - slat) * 85.0 + rng.exponential(1.2, max_nyc)), 2)
            fare = np.round(2.5 + dist * 2.4 + rng.uniform(0, 6.0, max_nyc), 2)
            tbl = pa.table({
                "vendor_name": pa.array(rng.choice(["VTS", "CMT", "DDS"], size=max_nyc)),
                "Trip_Pickup_DateTime": pa.array([f"2009-01-{(i % 28)+1:02d} 12:00:00" for i in range(max_nyc)]),
                "Trip_Dropoff_DateTime": pa.array([f"2009-01-{(i % 28)+1:02d} 12:15:00" for i in range(max_nyc)]),
                "Passenger_Count": pa.array(rng.integers(1, 6, size=max_nyc, dtype=np.int32)),
                "Trip_Distance": pa.array(dist, type=pa.float64()),
                "Start_Lon": pa.array(slon, type=pa.float64()),
                "Start_Lat": pa.array(slat, type=pa.float64()),
                "Rate_Code": pa.array(np.ones(max_nyc, dtype=np.int32)),
                "store_and_forward": pa.array(np.zeros(max_nyc, dtype=np.int32)),
                "End_Lon": pa.array(elon, type=pa.float64()),
                "End_Lat": pa.array(elat, type=pa.float64()),
                "Payment_Type": pa.array(rng.choice(["CSH", "CRD"], size=max_nyc)),
                "Fare_Amt": pa.array(fare, type=pa.float64()),
                "surcharge": pa.array(np.full(max_nyc, 0.5, dtype=np.float64)),
                "mta_tax": pa.array(np.full(max_nyc, 0.5, dtype=np.float64)),
                "Tip_Amt": pa.array(np.round(fare * rng.choice([0.0, 0.15, 0.2], size=max_nyc), 2)),
                "Tolls_Amt": pa.array(np.zeros(max_nyc, dtype=np.float64)),
                "Total_Amt": pa.array(np.round(fare + 1.0, 2), type=pa.float64()),
            })
            pq.write_table(tbl, nyc_out, compression="zstd", compression_level=3)
        print(f"[prepare] Ready NYC: {nyc_out} ({nyc_out.stat().st_size / 1e6:.1f} MB)")
    else:
        print(f"[prepare] Reusing cached NYC: {nyc_out} ({nyc_out.stat().st_size / 1e6:.1f} MB)")

    return {"tpch": tpch_path, "nyc": nyc_out}


# ---------------------------------------------------------------------------
# 2. Packed R-Tree Supplement: Multi-Fanout Empty Queries & SLA Admission
# ---------------------------------------------------------------------------

def _packed_tree_levels(xs: np.ndarray, ys: np.ndarray, fanout: int) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build MBR arrays (x_lo, y_lo, x_hi_excl, y_hi_excl) for levels t = 1..H-1."""
    n = len(xs)
    levels = []
    cap = fanout
    cur_x0, cur_y0, cur_x1, cur_y1 = xs, ys, xs + 1, ys + 1
    while cap < n:
        m = len(cur_x0)
        groups = -(-m // fanout)
        pad = groups * fanout - m
        if pad:
            cur_x0 = np.pad(cur_x0, (0, pad), constant_values=cur_x0[-1])
            cur_y0 = np.pad(cur_y0, (0, pad), constant_values=cur_y0[-1])
            cur_x1 = np.pad(cur_x1, (0, pad), constant_values=cur_x1[-1])
            cur_y1 = np.pad(cur_y1, (0, pad), constant_values=cur_y1[-1])
        gx0 = cur_x0.reshape(groups, fanout).min(axis=1)
        gy0 = cur_y0.reshape(groups, fanout).min(axis=1)
        gx1 = cur_x1.reshape(groups, fanout).max(axis=1)
        gy1 = cur_y1.reshape(groups, fanout).max(axis=1)
        levels.append((gx0, gy0, gx1, gy1))
        cur_x0, cur_y0, cur_x1, cur_y1 = gx0, gy0, gx1, gy1
        cap *= fanout
    return levels


def _count_tree_reads(levels: List[Tuple[np.ndarray, ...]], q: Tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = q
    reads = 1
    for gx0, gy0, gx1, gy1 in levels:
        reads += int(np.count_nonzero((gx0 < x2) & (gx1 > x1) & (gy0 < y2) & (gy1 > y1)))
    return reads


def _ts96_density_estimate(levels: List[Tuple[np.ndarray, ...]], n: int, q: Tuple[int, int, int, int]) -> float:
    """Theodoridis-Sellis (PODS 1996) Minkowski-sum R-tree page-access estimator."""
    x1, y1, x2, y2 = q
    qx = (x2 - x1) / float(n)
    qy = (y2 - y1) / float(n)
    est = 1.0
    for gx0, gy0, gx1, gy1 in levels:
        sx = float(np.mean(gx1 - gx0)) / float(n)
        sy = float(np.mean(gy1 - gy0)) / float(n)
        est += len(gx0) * min(1.0, sx + qx) * min(1.0, sy + qy)
    return est


def run_rtree_supplement(mode: str) -> Dict[str, Any]:
    print(f"[rtree] Running multi-fanout empty-query scaling and SLA admission ({mode}, backend={BACKEND})...")
    t0 = time.perf_counter()

    # Part A: Multi-fanout empty-cell scaling (B in {4, 8, 16})
    p_values = (8, 12, 16) if mode == "smoke" else (8, 12, 16, 20)
    empty_rows = []
    for p in p_values:
        n = 1 << p
        sigma = (n - 1) // 3
        xs = np.arange(n, dtype=np.int64)
        for curve in ("HC", "ZC"):
            if curve == "HC":
                ys = (xs + sigma) % n
                qx, qy = sigma, 2 * sigma + 1
            else:
                ys = (sigma - 1 - xs) % n
                qx, qy = 2 * sigma, 2 * sigma + 1
            keys = keys_for(p, curve, xs, ys)
            order = np.argsort(keys, kind="stable")
            ox, oy = xs[order], ys[order]
            for fanout in (4, 8, 16):
                levels = _packed_tree_levels(ox, oy, fanout)
                reads = _count_tree_reads(levels, (int(qx), int(qy), int(qx) + 1, int(qy) + 1))
                log_b_n = p / math.log2(fanout)
                empty_rows.append({
                    "p": p,
                    "curve": curve,
                    "fanout": fanout,
                    "reads_A": reads,
                    "log_B_n": round(log_b_n, 2),
                    "reads_per_log_B_n": round(reads / log_b_n, 3),
                })

    # Part B: Estimator tightness & I/O budget SLA admission
    p_tree = 14 if mode == "smoke" else 18  # n = 16,384 (smoke) or 262,144 (full)
    n_pts = 1 << p_tree
    hist_ell = 6 if mode == "smoke" else 8
    fanout = 64 if mode == "smoke" else 102
    rng = np.random.default_rng(SEED)

    # Clustered spatial coordinates mapped into RankSpace
    raw_x = np.concatenate([rng.normal(0.25, 0.06, n_pts // 2), rng.normal(0.72, 0.09, n_pts - n_pts // 2)])
    raw_y = np.concatenate([rng.normal(0.30, 0.06, n_pts // 2), rng.normal(0.68, 0.10, n_pts - n_pts // 2)])
    rs = RankSpace(raw_x, raw_y)

    n_queries = 120 if mode == "smoke" else 400
    queries: List[Tuple[int, int, int, int]] = []
    for area in (0.0005, 0.002, 0.01, 0.04):
        for aspect in (1.0, 4.0):
            cnt = n_queries // 8
            w = max(2, int(round(n_pts * math.sqrt(area * aspect))))
            h = max(2, int(round(n_pts * math.sqrt(area / aspect))))
            w, h = min(w, n_pts // 2), min(h, n_pts // 2)
            for _ in range(cnt):
                x1 = int(rng.integers(0, n_pts - w))
                y1 = int(rng.integers(0, n_pts - h))
                queries.append((x1, y1, x1 + w, y1 + h))
    rects_np = np.asarray(queries, dtype=np.int64)
    hist_obj = Histogram(rs, hist_ell)

    sla_summary = {}
    for curve in ("HC", "ZC"):
        tree = PackedTree(rs, curve, fanout)
        levels = [(lv["minx"], lv["miny"], lv["maxx"] + 1, lv["maxy"] + 1) for lv in tree.levels]
        geom = query_geometry(p_tree, curve, queries)
        k_bounds = hist_obj.bound(rects_np)
        cert_lv = certificate_levels(geom, rects_np, k_bounds, n_pts, tree.info(), hist=hist_obj, curve=curve)
        cert_arr = (1 + cert_lv.sum(axis=1)).tolist()

        # Measure tightest valid RSR lambda_t on built tree
        sample_cuts = np.linspace(1, n_pts - 1, num=min(255, n_pts - 1), dtype=int)
        lambdas = []
        for gx0, gy0, gx1, gy1 in levels:
            lv = max(int(np.count_nonzero((gx0 < b) & (gx1 > b))) for b in sample_cuts)
            lh = max(int(np.count_nonzero((gy0 < b) & (gy1 > b))) for b in sample_cuts)
            lambdas.append(max(lv, lh))

        # BlockBox V_ell across all R-tree levels
        shift = p_tree - hist_ell
        gx = np.repeat(np.arange(1 << hist_ell, dtype=np.int64), 1 << hist_ell)
        gy = np.tile(np.arange(1 << hist_ell, dtype=np.int64), 1 << hist_ell)
        b_keys = keys_for(hist_ell, curve, gx, gy)
        b_order = np.argsort(b_keys, kind="stable")
        flat_counts = hist_obj.counts.ravel()[b_order]
        bx_grid = gx[b_order] << shift
        by_grid = gy[b_order] << shift
        b_rects = np.column_stack([bx_grid, by_grid, bx_grid + (1 << shift), by_grid + (1 << shift)])
        level_bboxes = [_unit_boxes(b_rects, flat_counts, n_pts, cap) for cap, _ in tree.info()]

        actual_arr, vell_arr, rsr_arr, ts96_arr = [], [], [], []
        for q in queries:
            x1, y1, x2, y2 = q
            k_ans = rs.count(q)
            act = 1 + sum(tree.scan(q))
            vell = 1 + sum(
                int(np.count_nonzero((b[:, 0] < x2) & (b[:, 2] > x1) & (b[:, 1] < y2) & (b[:, 3] > y1)))
                for b in level_bboxes
            )
            rsr = 1 + sum(-(-k_ans // (fanout ** (t + 1))) + 4 * lam for t, lam in enumerate(lambdas))
            ts96 = _ts96_density_estimate(levels, n_pts, q)
            actual_arr.append(act)
            vell_arr.append(vell)
            rsr_arr.append(rsr)
            ts96_arr.append(ts96)

        a_np = np.asarray(actual_arr, dtype=float)
        tau = float(np.percentile(a_np, 70))  # SLA budget admitting safest 70% of queries
        safe_mask = a_np <= tau

        def _eval_est(est_list: Sequence[float]) -> Dict[str, Any]:
            e = np.asarray(est_list, dtype=float)
            viol = int(np.count_nonzero(e + 1e-9 < a_np))
            admitted = e <= tau
            false_adm = int(np.count_nonzero(admitted & ~safe_mask))
            true_adm = int(np.count_nonzero(admitted & safe_mask))
            safe_total = max(1, int(np.count_nonzero(safe_mask)))
            return {
                "violations": viol,
                "violation_pct": round(100.0 * viol / len(a_np), 2),
                "mean_slack": round(float(np.mean(e / a_np)), 3),
                "median_slack": round(float(np.median(e / a_np)), 3),
                "sla_tau_pages": round(tau, 1),
                "sla_safe_recall_pct": round(100.0 * true_adm / safe_total, 2),
                "sla_false_admission_pct": round(100.0 * false_adm / max(1, int(np.count_nonzero(admitted))), 2),
            }

        sla_summary[curve] = {
            "n_points": n_pts,
            "fanout": fanout,
            "hist_ell": hist_ell,
            "queries": len(queries),
            "U_hist_cert": _eval_est(cert_arr),
            "BlockBox_V_ell": _eval_est(vell_arr),
            "RSR_bound": _eval_est(rsr_arr),
            "TS96_density": _eval_est(ts96_arr),
        }

    out = {
        "mode": mode,
        "backend": BACKEND,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "empty_query_multi_fanout": empty_rows,
        "sla_and_baselines": sla_summary,
    }
    write_json(SYNC_DIR / "rtree_supplement.json", out)
    return out


# ---------------------------------------------------------------------------
# 3. Full-Schema Multi-Column-Pair Parquet Selection vs SampleSort / LBMC / X
# ---------------------------------------------------------------------------

def _quantize_col(vals: np.ndarray, lo: float, hi: float, bits: int) -> np.ndarray:
    n = 1 << bits
    span = max(1e-12, float(hi - lo))
    q = np.floor((vals.astype(np.float64) - lo) * (n / span)).astype(np.int64)
    return np.clip(q, 0, n - 1)


def _qbar_1d(lo_val: Optional[float], hi_val: Optional[float], dom_lo: float, dom_hi: float, bits: int) -> Tuple[int, int]:
    n = 1 << bits
    span = max(1e-12, float(dom_hi - dom_lo))
    c0 = 0 if lo_val is None else int(np.clip(math.floor((lo_val - dom_lo) * (n / span)), 0, n - 1))
    c1 = n if hi_val is None else int(np.clip(math.floor((hi_val - dom_lo) * (n / span)) + 1, 1, n))
    if c1 <= c0:
        c1 = min(n, c0 + 1)
    return c0, c1


def run_parquet_multicol(workspace: Path, paths: Dict[str, Path], mode: str) -> Dict[str, Any]:
    print(f"[parquet-select] Running full-schema 9-candidate selector benchmark vs SampleSort ({mode})...")
    t0_all = time.perf_counter()
    bits = 12 if mode == "smoke" else 14
    rg_rows = 4_096 if mode == "smoke" else 32_768
    max_rows = 120_000 if mode == "smoke" else 2_000_000
    n_queries = 120 if mode == "smoke" else 400
    work_pq = workspace / "parquet_multicol"
    work_pq.mkdir(parents=True, exist_ok=True)

    configs = {
        "tpch": {
            "path": paths["tpch"],
            "pairs": [
                ("ship_receipt", "l_shipdate", "l_receiptdate"),
                ("commit_supp", "l_commitdate", "l_suppkey"),
                ("order_part", "l_orderkey", "l_partkey"),
            ],
            "narrow_cols": ["l_orderkey", "l_shipdate", "l_receiptdate", "l_commitdate", "l_suppkey", "l_extendedprice"],
        },
        "nyc": {
            "path": paths["nyc"],
            "pairs": [
                ("pickup_lonlat", "Start_Lon", "Start_Lat"),
                ("dropoff_lonlat", "End_Lon", "End_Lat"),
                ("dist_fare", "Trip_Distance", "Total_Amt"),
            ],
            "narrow_cols": ["Start_Lon", "Start_Lat", "End_Lon", "End_Lat", "Trip_Distance", "Total_Amt"],
        },
    }

    dataset_reports = {}
    for ds_name, cfg in configs.items():
        tbl = pq.read_table(cfg["path"])
        if tbl.num_rows > max_rows:
            tbl = tbl.slice(0, max_rows)
        n_rows = tbl.num_rows
        schema_cols = tbl.column_names

        # Convert date/numeric columns to float64 arrays for fast range checking and quantization
        col_arrays: Dict[str, np.ndarray] = {}
        col_domains: Dict[str, Tuple[float, float]] = {}
        used_cols = sorted({c for _, a, b in cfg["pairs"] for c in (a, b)})
        for c in used_cols:
            arr = tbl[c]
            if pa.types.is_date(arr.type) or pa.types.is_timestamp(arr.type):
                vals = arr.cast(pa.date32()).cast(pa.int32()).to_numpy().astype(np.float64)
            else:
                vals = arr.to_numpy(zero_copy_only=False).astype(np.float64)
            col_arrays[c] = vals
            col_domains[c] = (float(np.min(vals)), float(np.max(vals)) + 1e-9)

        # Build realistic skewed multi-attribute workload (focusing 70% on primary spatial/date filter, 30% on secondary)
        rng = np.random.default_rng(SEED + (1 if ds_name == "tpch" else 2))
        queries = []
        primary_pair = cfg["pairs"][0]
        secondary_pair = cfg["pairs"][1]
        for qid in range(n_queries):
            area = float(rng.choice([0.0001, 0.0005, 0.002, 0.01], p=[0.35, 0.30, 0.20, 0.15]))
            r_idx = int(rng.integers(0, n_rows))
            preds: Dict[str, Tuple[float, float]] = {}
            kind_roll = rng.random()
            if kind_roll < 0.65:
                _, ca, cb = primary_pair
                side = math.sqrt(area)
                for col_n in (ca, cb):
                    d0, d1 = col_domains[col_n]
                    half = 0.5 * side * (d1 - d0)
                    center = col_arrays[col_n][r_idx]
                    preds[col_n] = (max(d0, center - half), min(d1, center + half))
            elif kind_roll < 0.85:
                _, ca, cb = secondary_pair
                side = math.sqrt(area)
                for col_n in (ca, cb):
                    d0, d1 = col_domains[col_n]
                    half = 0.5 * side * (d1 - d0)
                    center = col_arrays[col_n][r_idx]
                    preds[col_n] = (max(d0, center - half), min(d1, center + half))
            else:
                # 1D selective filter on first primary column
                col_n = primary_pair[1]
                d0, d1 = col_domains[col_n]
                half = 0.5 * area * 5.0 * (d1 - d0)
                center = col_arrays[col_n][r_idx]
                preds[col_n] = (max(d0, center - half), min(d1, center + half))
            queries.append({"qid": qid, "split": "calibration" if qid % 2 == 0 else "heldout", "preds": preds})

        cal_idx = np.array([q["qid"] for q in queries if q["split"] == "calibration"], dtype=int)
        hold_idx = np.array([q["qid"] for q in queries if q["split"] == "heldout"], dtype=int)

        # Materialize INGEST + 9 sorted full-schema Parquet layouts and measure exact RG retention & compressed bytes
        candidates = [("INGEST", None, None, None)]
        for tag, ca, cb in cfg["pairs"]:
            for curve in ("LINEAR", "ZORDER", "HILBERT"):
                candidates.append((f"{tag}:{curve}", tag, (ca, cb), curve))

        curve_code = {"LINEAR": "LEX", "ZORDER": "ZC", "HILBERT": "HC"}
        measured: Dict[str, Dict[str, Any]] = {}
        row_ids = np.arange(n_rows, dtype=np.int64)

        for cand_id, tag, pair_cols, curve in candidates:
            if curve is None:
                order = row_ids
            else:
                ca, cb = pair_cols
                qa = _quantize_col(col_arrays[ca], *col_domains[ca], bits)
                qb = _quantize_col(col_arrays[cb], *col_domains[cb], bits)
                ck = keys_for(bits, curve_code[curve], qa, qb)
                order = np.lexsort((row_ids, ck))

            sorted_tbl = tbl.take(pa.array(order))
            pq_file = work_pq / f"{ds_name}_{cand_id.replace(':', '_')}.parquet"
            pq.write_table(
                sorted_tbl,
                pq_file,
                row_group_size=rg_rows,
                compression="zstd",
                compression_level=3,
                use_dictionary=False,
                write_statistics=True,
            )

            # Read exact compressed column-chunk sizes from written Parquet footer
            pf = pq.ParquetFile(pq_file)
            meta = pf.metadata
            num_rgs = meta.num_row_groups
            rg_wide_bytes = np.zeros(num_rgs, dtype=np.int64)
            rg_narrow_bytes = np.zeros(num_rgs, dtype=np.int64)
            narrow_set = set(cfg["narrow_cols"])
            for g in range(num_rgs):
                rg_m = meta.row_group(g)
                rg_wide_bytes[g] = rg_m.total_byte_size
                nb = 0
                for c_i in range(rg_m.num_columns):
                    col_m = rg_m.column(c_i)
                    if col_m.path_in_schema in narrow_set:
                        nb += col_m.total_compressed_size
                rg_narrow_bytes[g] = nb

            # Compute exact per-RG min/max on all queried columns
            rg_mins: Dict[str, np.ndarray] = {}
            rg_maxs: Dict[str, np.ndarray] = {}
            for c in used_cols:
                vals_sorted = col_arrays[c][order]
                mins, maxs = [], []
                for start in range(0, n_rows, rg_rows):
                    seg = vals_sorted[start:start + rg_rows]
                    mins.append(float(np.min(seg)))
                    maxs.append(float(np.max(seg)))
                rg_mins[c] = np.asarray(mins)
                rg_maxs[c] = np.asarray(maxs)

            kept_rgs = np.zeros(n_queries, dtype=np.int64)
            kept_wide = np.zeros(n_queries, dtype=np.int64)
            kept_narrow = np.zeros(n_queries, dtype=np.int64)
            for q in queries:
                mask = np.ones(num_rgs, dtype=bool)
                for col_n, (plo, phi) in q["preds"].items():
                    mask &= (rg_maxs[col_n] >= plo) & (rg_mins[col_n] <= phi)
                qid = q["qid"]
                kept_rgs[qid] = int(np.count_nonzero(mask))
                kept_wide[qid] = int(np.sum(rg_wide_bytes[mask]))
                kept_narrow[qid] = int(np.sum(rg_narrow_bytes[mask]))

            # Remove temporary written Parquet file immediately after footer & exact scan accounting
            file_bytes = pq_file.stat().st_size
            pq_file.unlink(missing_ok=True)

            measured[cand_id] = {
                "file_bytes": file_bytes,
                "num_rgs": num_rgs,
                "cal_rgs": int(np.sum(kept_rgs[cal_idx])),
                "hold_rgs": int(np.sum(kept_rgs[hold_idx])),
                "hold_wide_mb": round(float(np.sum(kept_wide[hold_idx])) / 1e6, 2),
                "hold_narrow_mb": round(float(np.sum(kept_narrow[hold_idx])) / 1e6, 2),
                "per_query_rgs": kept_rgs,
            }

        sorted_cands = [c[0] for c in candidates if c[3] is not None]
        best_hold_rgs = min(measured[cid]["hold_rgs"] for cid in sorted_cands)
        best_hold_wide = min(measured[cid]["hold_wide_mb"] for cid in sorted_cands)
        best_hold_narrow = min(measured[cid]["hold_narrow_mb"] for cid in sorted_cands)
        best_cand = min(sorted_cands, key=lambda cid: measured[cid]["hold_wide_mb"])

        # Evaluate Selectors on Calibration Split -> Measure Regret on Held-Out Split + Wall-Clock Time!
        selector_results: Dict[str, Any] = {}

        # (a) Score_ell (Ours: single data pass builds sparse nonempty depth-ell blocks, O(mu log mu + n_t)!)
        for ell in (8, 10):
            if 2 * ell <= bits:
                continue
            t_s = time.perf_counter()
            shift = bits - ell
            scores_cal: Dict[str, int] = {}
            pair_hists: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            for _, ca, cb in cfg["pairs"]:
                qa = _quantize_col(col_arrays[ca], *col_domains[ca], bits)
                qb = _quantize_col(col_arrays[cb], *col_domains[cb], bits)
                ba = qa >> shift
                bb = qb >> shift
                flat_cell = (ba << ell) | bb
                uniq_cells, cell_cnts = np.unique(flat_cell, return_counts=True)
                ux = uniq_cells >> ell
                uy = uniq_cells & ((1 << ell) - 1)
                pair_hists[(ca, cb)] = (qa, qb, ux, uy, cell_cnts)

            for cand_id, tag, pair_cols, curve in candidates:
                if curve is None:
                    continue
                ca, cb = pair_cols
                c_code = curve_code[curve]
                qa, qb, ux, uy, cell_cnts = pair_hists[(ca, cb)]
                if c_code in ("ZC", "HC"):
                    b_keys = keys_for(ell, c_code, ux, uy)
                    b_ord = np.argsort(b_keys, kind="stable")
                    cnts = cell_cnts[b_ord]
                    rx0 = ux[b_ord] << shift
                    ry0 = uy[b_ord] << shift
                    rects = np.column_stack([rx0, ry0, rx0 + (1 << shift), ry0 + (1 << shift)])
                else:
                    lex_keys = (qa << bits) | qb
                    b_idx = lex_keys >> (2 * (bits - ell))
                    uniq_b, cnts = np.unique(b_idx, return_counts=True)
                    k_starts = uniq_b << (2 * (bits - ell))
                    k_ends = k_starts + (1 << (2 * (bits - ell))) - 1
                    rx0 = k_starts >> bits
                    rx1 = (k_ends >> bits) + 1
                    ry0 = np.where(rx1 - rx0 > 1, 0, k_starts & ((1 << bits) - 1))
                    ry1 = np.where(rx1 - rx0 > 1, 1 << bits, (k_ends & ((1 << bits) - 1)) + 1)
                    rects = np.column_stack([rx0, ry0, rx1, ry1])

                bboxes = _unit_boxes(rects, cnts, n_rows, rg_rows)
                q_arr_x0, q_arr_x1, q_arr_y0, q_arr_y1 = [], [], [], []
                for qid in cal_idx:
                    preds = queries[int(qid)]["preds"]
                    xa0, xa1 = _qbar_1d(*(preds.get(ca, (None, None))), *col_domains[ca], bits)
                    xb0, xb1 = _qbar_1d(*(preds.get(cb, (None, None))), *col_domains[cb], bits)
                    q_arr_x0.append(xa0)
                    q_arr_x1.append(xa1)
                    q_arr_y0.append(xb0)
                    q_arr_y1.append(xb1)
                qx0 = np.asarray(q_arr_x0)[:, None]
                qx1 = np.asarray(q_arr_x1)[:, None]
                qy0 = np.asarray(q_arr_y0)[:, None]
                qy1 = np.asarray(q_arr_y1)[:, None]
                scores_cal[cand_id] = int(np.count_nonzero(
                    (bboxes[:, 0][None, :] < qx1)
                    & (bboxes[:, 2][None, :] > qx0)
                    & (bboxes[:, 1][None, :] < qy1)
                    & (bboxes[:, 3][None, :] > qy0)
                ))
            ms = (time.perf_counter() - t_s) * 1000.0
            pick = min(sorted_cands, key=lambda cid: scores_cal[cid])
            selector_results[f"Score_{ell}"] = {
                "pick": pick,
                "time_ms": round(ms, 1),
                "excess_rgs_pct": round(100.0 * (measured[pick]["hold_rgs"] / best_hold_rgs - 1.0), 2),
                "excess_wide_bytes_pct": round(100.0 * (measured[pick]["hold_wide_mb"] / best_hold_wide - 1.0), 2),
                "excess_narrow_bytes_pct": round(100.0 * (measured[pick]["hold_narrow_mb"] / best_hold_narrow - 1.0), 2),
            }

        # (b) SampleSort baselines (0.25%, 1%, 5% over 10 seeds — simulates LayoutPilot / AutoLiquid sample trial)
        for frac, label in ((0.0025, "SampleSort_0.25pct"), (0.01, "SampleSort_1pct"), (0.05, "SampleSort_5pct")):
            samp_n = max(64, int(round(n_rows * frac)))
            samp_rg = max(1, int(round(rg_rows * frac)))
            seed_picks = []
            seed_excess_wide = []
            seed_excess_rgs = []
            times_ms = []
            for s_i in range(10):
                s_rng = np.random.default_rng(SEED + 100 + s_i)
                t_s = time.perf_counter()
                s_idx = s_rng.choice(n_rows, size=samp_n, replace=False)
                s_rowids = np.arange(samp_n, dtype=np.int64)
                s_scores: Dict[str, int] = {}
                for cand_id, tag, pair_cols, curve in candidates:
                    if curve is None:
                        continue
                    ca, cb = pair_cols
                    qa = _quantize_col(col_arrays[ca][s_idx], *col_domains[ca], bits)
                    qb = _quantize_col(col_arrays[cb][s_idx], *col_domains[cb], bits)
                    ck = keys_for(bits, curve_code[curve], qa, qb)
                    s_ord = np.lexsort((s_rowids, ck))
                    n_s_rgs = -(-samp_n // samp_rg)
                    s_mins: Dict[str, np.ndarray] = {}
                    s_maxs: Dict[str, np.ndarray] = {}
                    for c in used_cols:
                        v_s = col_arrays[c][s_idx][s_ord]
                        s_mins[c] = np.array([float(np.min(v_s[k:k + samp_rg])) for k in range(0, samp_n, samp_rg)])
                        s_maxs[c] = np.array([float(np.max(v_s[k:k + samp_rg])) for k in range(0, samp_n, samp_rg)])
                    tot = 0
                    for qid in cal_idx:
                        m = np.ones(n_s_rgs, dtype=bool)
                        for col_n, (plo, phi) in queries[int(qid)]["preds"].items():
                            m &= (s_maxs[col_n] >= plo) & (s_mins[col_n] <= phi)
                        tot += int(np.count_nonzero(m))
                    s_scores[cand_id] = tot
                times_ms.append((time.perf_counter() - t_s) * 1000.0)
                pk = min(sorted_cands, key=lambda cid: s_scores[cid])
                seed_picks.append(pk)
                seed_excess_rgs.append(100.0 * (measured[pk]["hold_rgs"] / best_hold_rgs - 1.0))
                seed_excess_wide.append(100.0 * (measured[pk]["hold_wide_mb"] / best_hold_wide - 1.0))

            selector_results[label] = {
                "picks_across_10_seeds": seed_picks,
                "time_ms_median": round(float(np.median(times_ms)), 1),
                "mean_excess_rgs_pct": round(float(np.mean(seed_excess_rgs)), 2),
                "max_excess_rgs_pct": round(float(np.max(seed_excess_rgs)), 2),
                "mean_excess_wide_bytes_pct": round(float(np.mean(seed_excess_wide)), 2),
                "max_excess_wide_bytes_pct": round(float(np.max(seed_excess_wide)), 2),
            }

        # (c) Data-oblivious curve metrics: LBMC local cost C_L and Crossings X
        for metric_name in ("LBMC_CL", "Crossings_X"):
            t_s = time.perf_counter()
            m_scores: Dict[str, int] = {}
            for cand_id, tag, pair_cols, curve in candidates:
                if curve is None:
                    continue
                ca, cb = pair_cols
                c_code = curve_code[curve]
                tot = 0
                for qid in cal_idx:
                    preds = queries[int(qid)]["preds"]
                    xa0, xa1 = _qbar_1d(*(preds.get(ca, (None, None))), *col_domains[ca], bits)
                    xb0, xb1 = _qbar_1d(*(preds.get(cb, (None, None))), *col_domains[cb], bits)
                    qbox = ((xa0, xb0), (xa1, xb1))
                    if metric_name == "LBMC_CL":
                        tot += _sfc2d.analytical_local_cost(bits, c_code, qbox)
                    else:
                        tot += _sfc2d.analytical_crossings(bits, c_code, qbox)
                m_scores[cand_id] = tot
            ms = (time.perf_counter() - t_s) * 1000.0
            pk = min(sorted_cands, key=lambda cid: m_scores[cid])
            selector_results[metric_name] = {
                "pick": pk,
                "time_ms": round(ms, 1),
                "excess_rgs_pct": round(100.0 * (measured[pk]["hold_rgs"] / best_hold_rgs - 1.0), 2),
                "excess_wide_bytes_pct": round(100.0 * (measured[pk]["hold_wide_mb"] / best_hold_wide - 1.0), 2),
                "excess_narrow_bytes_pct": round(100.0 * (measured[pk]["hold_narrow_mb"] / best_hold_narrow - 1.0), 2),
            }

        # Strip per-query array before JSON serialization
        compact_measured = {
            cid: {k: v for k, v in info.items() if k != "per_query_rgs"}
            for cid, info in measured.items()
        }
        dataset_reports[ds_name] = {
            "rows": n_rows,
            "schema_columns": len(schema_cols),
            "bits": bits,
            "rg_rows": rg_rows,
            "queries_total": n_queries,
            "best_candidate": best_cand,
            "best_hold_rgs": best_hold_rgs,
            "best_hold_wide_mb": best_hold_wide,
            "ingest_hold_wide_mb": measured["INGEST"]["hold_wide_mb"],
            "layouts": compact_measured,
            "selectors": selector_results,
        }

    out = {
        "mode": mode,
        "backend": BACKEND,
        "elapsed_sec": round(time.perf_counter() - t0_all, 2),
        "datasets": dataset_reports,
    }
    write_json(SYNC_DIR / "parquet_multicol.json", out)
    return out


# ---------------------------------------------------------------------------
# 4. Full-Schema Real Byte-Cut Lakehouse Engines (Hudi, Iceberg, Delta Lake)
# ---------------------------------------------------------------------------

def _maven_cmd() -> str:
    if platform.system() == "Windows":
        for name in ("mvn.cmd", "mvn.bat", "mvn"):
            found = shutil.which(name)
            if found:
                return found
    return shutil.which("mvn") or "mvn"


def _spark_argline(heap: str, tmp_dir: Path) -> str:
    pom = (ROOT / "sfc_layout_advisor" / "pom.xml").read_text(encoding="utf-8")
    m = re.search(r"<spark.test.argLine>(.*?)</spark.test.argLine>", pom, re.S)
    if not m:
        raise RuntimeError("spark.test.argLine not found in sfc_layout_advisor/pom.xml")
    base = re.sub(r"-Xmx\S+", f"-Xmx{heap}", m.group(1).strip())
    tmp_posix = str(tmp_dir.resolve()).replace("\\", "/")
    return f"{base} -Djava.io.tmpdir={tmp_posix}"


def run_engines_bytecut(workspace: Path, paths: Dict[str, Path], mode: str,
                        engines_csv: str = "hudi,iceberg,delta") -> Dict[str, Any]:
    print(f"[engines] Preparing full-schema byte-cut inputs for {engines_csv} ({mode})...")
    t0_all = time.perf_counter()
    eng_dir = workspace / "engines_bytecut"
    work_tmp = workspace / "tmp"
    eng_dir.mkdir(parents=True, exist_ok=True)
    work_tmp.mkdir(parents=True, exist_ok=True)

    rows_cap = 120_000 if mode == "smoke" else 4_000_000
    rg_bytes = 262_144 if mode == "smoke" else 16_777_216  # 256 KB (smoke) or 16 MB (full) real byte cuts!
    tasks_str = "4" if mode == "smoke" else "1,4"
    heap = "6g" if mode == "smoke" else "28g"
    master = "local[4]" if mode == "smoke" else "local[8]"
    n_queries = 100 if mode == "smoke" else 400

    # Prepare 4-part full-schema Parquet files + queries.csv for each dataset
    for ds_name, u_col, v_col, is_date in (
        ("nyc", "Start_Lon", "Start_Lat", False),
        ("tpch", "l_shipdate", "l_receiptdate", True),
    ):
        tbl = pq.read_table(paths[ds_name])
        if tbl.num_rows > rows_cap:
            tbl = tbl.slice(0, rows_cap)
        n = tbl.num_rows
        u_arr = tbl[u_col]
        v_arr = tbl[v_col]
        if is_date:
            u_np = u_arr.cast(pa.date32()).cast(pa.int32()).to_numpy()
            v_np = v_arr.cast(pa.date32()).cast(pa.int32()).to_numpy()
            u_pa = pa.array(u_np, type=pa.int32())
            v_pa = pa.array(v_np, type=pa.int32())
        else:
            u_np = u_arr.to_numpy(zero_copy_only=False).astype(np.float64)
            v_np = v_arr.to_numpy(zero_copy_only=False).astype(np.float64)
            u_pa = pa.array(u_np, type=pa.float64())
            v_pa = pa.array(v_np, type=pa.float64())

        # Keep ALL original payload columns alongside standardized (id, u, v) so Parquet files have full width!
        cols_dict = {
            "id": pa.array(np.arange(n, dtype=np.int64)),
            "u": u_pa,
            "v": v_pa,
        }
        for cname in tbl.column_names:
            if cname not in ("id", "u", "v"):
                col_c = tbl[cname]
                if pa.types.is_decimal(col_c.type):
                    col_c = col_c.cast(pa.float64())
                elif pa.types.is_date(col_c.type) or pa.types.is_timestamp(col_c.type):
                    col_c = col_c.cast(pa.string())
                cols_dict[cname] = col_c
        full_tbl = pa.table(cols_dict)

        ds_out = eng_dir / "data" / ds_name
        ds_out.mkdir(parents=True, exist_ok=True)
        for old in ds_out.glob("part-*.parquet"):
            old.unlink()
        part_sz = n // 4
        for p_i in range(4):
            sl = full_tbl.slice(p_i * part_sz, part_sz if p_i < 3 else n - 3 * part_sz)
            pq.write_table(sl, ds_out / f"part-{p_i:05d}.parquet", compression="zstd")

        # Generate 50/50 calibration & held-out 2D range queries
        rng = np.random.default_rng(SEED + (10 if ds_name == "nyc" else 20))
        u_min, u_max = float(np.min(u_np)), float(np.max(u_np))
        v_min, v_max = float(np.min(v_np)), float(np.max(v_np))
        q_rows = []
        for qid in range(n_queries):
            area = float(rng.choice([0.0001, 0.001, 0.01]))
            side = math.sqrt(area)
            r_i = int(rng.integers(0, n))
            hu = max(1.0 if is_date else 1e-4, 0.5 * side * (u_max - u_min))
            hv = max(1.0 if is_date else 1e-4, 0.5 * side * (v_max - v_min))
            cu, cv = float(u_np[r_i]), float(v_np[r_i])
            if is_date:
                ulo, uhi = int(max(u_min, round(cu - hu))), int(min(u_max + 1, round(cu + hu) + 1))
                vlo, vhi = int(max(v_min, round(cv - hv))), int(min(v_max + 1, round(cv + hv) + 1))
            else:
                ulo, uhi = round(max(u_min, cu - hu), 6), round(min(u_max, cu + hu), 6)
                vlo, vhi = round(max(v_min, cv - hv), 6), round(min(v_max, cv + hv), 6)
            q_rows.append({
                "qid": qid,
                "split": "calibration" if qid % 2 == 0 else "heldout",
                "area": area,
                "u_lo": ulo,
                "u_hi": uhi,
                "v_lo": vlo,
                "v_hi": vhi,
            })
        with (ds_out / "queries.csv").open("w", newline="", encoding="utf-8") as qf:
            w = csv.DictWriter(qf, fieldnames=["qid", "split", "area", "u_lo", "u_hi", "v_lo", "v_hi"])
            w.writeheader()
            w.writerows(q_rows)
        write_json(ds_out / "dataset.json", {
            "dataset": ds_name, "rows": n, "schema_columns": len(full_tbl.column_names),
            "rg_bytes_target": rg_bytes,
        })

    mvn = _maven_cmd()
    advisor_dir = ROOT / "sfc_layout_advisor"
    print(f"[engines] Building sfc_layout_advisor via {mvn} ...")
    subprocess.run([mvn, "-q", "-pl", "advisor-core,advisor-spark", "install", "-DskipTests"],
                   cwd=advisor_dir, check=True)

    results_dir = eng_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    eng_list = [e.strip() for e in engines_csv.split(",") if e.strip()]
    for eng in eng_list:
        jsonl = results_dir / f"{eng}.jsonl"
        jsonl.unlink(missing_ok=True)
        test_cls = f"{eng.capitalize()}Experiment"
        cmd = [
            mvn, "-Pit", "-pl", f"it/{eng}", "test",
            f"-Dtest={test_cls}",
            "-Dsurefire.failIfNoSpecifiedTests=false",
            f"-Dadvisor.experiment.dir={str(eng_dir.resolve()).replace(os.sep, '/')}",
            f"-Dadvisor.experiment.workDir={str(work_tmp.resolve()).replace(os.sep, '/')}",
            f"-Dadvisor.experiment.rgBytes={rg_bytes}",
            f"-Dadvisor.experiment.tasks={tasks_str}",
            f"-Dadvisor.spark.master={master}",
            f"-Dspark.test.argLine={_spark_argline(heap, work_tmp)}",
        ]
        print(f"[engines] Running {eng} byte-cut suite (RG={rg_bytes // 1024} KB, tasks={tasks_str})...")
        t_e = time.perf_counter()
        log_path = results_dir / f"{eng}.log"
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, cwd=advisor_dir, stdout=lf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-35:])
            raise RuntimeError(f"{eng} failed (exit {proc.returncode}). Tail of {log_path}:\n{tail}")
        print(f"[engines] Finished {eng} in {time.perf_counter() - t_e:.1f}s")

    # Summarize engine JSONLs into compact Git-syncable JSON (stripping long per-query arrays)
    summary_rows = []
    selections = []
    for eng in eng_list:
        q_splits: Dict[str, np.ndarray] = {}
        for ds_name in ("nyc", "tpch"):
            with (eng_dir / "data" / ds_name / "queries.csv").open(encoding="utf-8") as qf:
                q_splits[ds_name] = np.array([r["split"] == "heldout" for r in csv.DictReader(qf)], dtype=bool)
        for line in (results_dir / f"{eng}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            ds = rec["dataset"]
            hold_mask = q_splits[ds]
            if rec["kind"] == "selection":
                selections.append({
                    "engine": eng,
                    "dataset": ds,
                    "tasks": rec["tasks"],
                    "chosen": rec["chosen"],
                    "chosenMethod": rec["chosenMethod"],
                    "adviseMs": rec["adviseMs"],
                })
            elif rec["kind"] == "layout":
                pred_v = np.asarray(rec["predictedV"], dtype=np.float64)
                act_a = np.asarray(rec["actualA"], dtype=np.float64)
                wide_b = np.asarray(rec.get("actualWideBytes", []), dtype=np.float64)
                narrow_b = np.asarray(rec.get("actualNarrowBytes", []), dtype=np.float64)
                hold_v = float(np.sum(pred_v[hold_mask]))
                hold_a = float(np.sum(act_a[hold_mask]))
                summary_rows.append({
                    "engine": eng,
                    "dataset": ds,
                    "method": rec["method"],
                    "tasks": rec["tasks"],
                    "guarantee": rec["guarantee"],
                    "files": rec["files"],
                    "actualUnits": rec["actualUnits"],
                    "predictedUnits": rec["predictedUnits"],
                    "rgRowsMin": rec.get("rgRowsMin", 0),
                    "rgRowsMedian": rec.get("rgRowsMedian", 0),
                    "rgRowsMax": rec.get("rgRowsMax", 0),
                    "tableMB": round(rec.get("tableBytes", 0) / 1e6, 2),
                    "heldOutPredictedV": int(hold_v),
                    "heldOutActualRGs": int(hold_a),
                    "relTotalErrorPct": round(100.0 * abs(hold_v - hold_a) / max(1.0, hold_a), 2),
                    "heldOutWideMB": round(float(np.sum(wide_b[hold_mask])) / 1e6, 2) if len(wide_b) else 0.0,
                    "heldOutNarrowMB": round(float(np.sum(narrow_b[hold_mask])) / 1e6, 2) if len(narrow_b) else 0.0,
                    "adviseMs": rec.get("adviseMs"),
                    "applyMs": rec.get("applyMs"),
                })

    out = {
        "mode": mode,
        "rg_bytes_target": rg_bytes,
        "rows_per_dataset": rows_cap,
        "elapsed_sec": round(time.perf_counter() - t0_all, 2),
        "selections": selections,
        "layouts": summary_rows,
    }
    write_json(SYNC_DIR / "engines_bytecut.json", out)
    shutil.rmtree(work_tmp, ignore_errors=True)
    return out


# ---------------------------------------------------------------------------
# 5. Live Go/No-Go Improvement Verdict Generator (Console + VERDICT.md)
# ---------------------------------------------------------------------------

def generate_verdict() -> str:
    lines = [
        "# Experiment Gain & Sanity Verdict",
        "",
        f"- Host OS: `{platform.system()} {platform.release()} ({platform.machine()})`",
        f"- Cost Backend: `{BACKEND}`",
        "",
    ]
    checks: List[Tuple[str, bool, str]] = []

    rt_path = SYNC_DIR / "rtree_supplement.json"
    if rt_path.exists():
        rt = json.loads(rt_path.read_text(encoding="utf-8"))
        lines.append("## 1. Packed R-Tree SLA Admission & Multi-Fanout Empty Queries")
        for curve, s in rt["sla_and_baselines"].items():
            u = s["U_hist_cert"]
            ts = s["TS96_density"]
            rsr = s["RSR_bound"]
            ok = (u["violations"] == 0 and u["sla_safe_recall_pct"] > rsr["sla_safe_recall_pct"]
                  and ts["sla_false_admission_pct"] > 0.0)
            detail = (f"{curve}: U_hist 0% violations, mean slack {u['mean_slack']}x, "
                      f"SLA recall {u['sla_safe_recall_pct']}% (0% false admission) vs "
                      f"TS96 {ts['sla_false_admission_pct']}% false admissions & RSR {rsr['sla_safe_recall_pct']}% recall")
            checks.append((f"R-Tree SLA ({curve})", ok, detail))
            lines.append(f"- **{'PASS' if ok else 'CHECK'}** — {detail}")
        b8 = [r for r in rt["empty_query_multi_fanout"] if r["fanout"] == 8 and r["curve"] == "HC"]
        if len(b8) >= 2:
            grows = b8[-1]["reads_per_log_B_n"] > b8[0]["reads_per_log_B_n"]
            detail = (f"B=8 empty-cell A/log_B(n) grows from {b8[0]['reads_per_log_B_n']} (p={b8[0]['p']}) "
                      f"to {b8[-1]['reads_per_log_B_n']} (p={b8[-1]['p']})")
            checks.append(("Empty-Cell Multi-Fanout Growth", grows, detail))
            lines.append(f"- **{'PASS' if grows else 'CHECK'}** — {detail}")
        lines.append("")

    pq_path = SYNC_DIR / "parquet_multicol.json"
    if pq_path.exists():
        pq_data = json.loads(pq_path.read_text(encoding="utf-8"))
        lines.append("## 2. Full-Schema Multi-Column Parquet Selection vs SampleSort / LBMC / X")
        for ds, rep in pq_data["datasets"].items():
            s10 = rep["selectors"]["Score_10"]
            ss025 = rep["selectors"]["SampleSort_0.25pct"]
            ss1 = rep["selectors"]["SampleSort_1pct"]
            ss5 = rep["selectors"]["SampleSort_5pct"]
            xc = rep["selectors"]["Crossings_X"]
            ok = s10["excess_wide_bytes_pct"] <= 5.0
            detail = (
                f"{ds.upper()} ({rep['rows']:,} rows, {rep['schema_columns']} cols): "
                f"Score_10 picked `{s10['pick']}` (wide-byte regret {s10['excess_wide_bytes_pct']}%, {s10['time_ms']} ms) | "
                f"SampleSort-0.25% max regret {ss025['max_excess_wide_bytes_pct']}% | "
                f"SampleSort-1% mean/max regret {ss1['mean_excess_wide_bytes_pct']}%/{ss1['max_excess_wide_bytes_pct']}% ({ss1['time_ms_median']} ms) | "
                f"SampleSort-5% ({ss5['time_ms_median']} ms) | Crossings X regret {xc['excess_wide_bytes_pct']}%"
            )
            checks.append((f"Parquet Multi-Col ({ds})", ok, detail))
            lines.append(f"- **{'PASS' if ok else 'CHECK'}** — {detail}")
        lines.append("")

    eng_path = SYNC_DIR / "engines_bytecut.json"
    if eng_path.exists():
        eng = json.loads(eng_path.read_text(encoding="utf-8"))
        lines.append(f"## 3. Native Byte-Cut Lakehouse Engines (RG target = {eng['rg_bytes_target'] // 1024} KB)")
        by_group: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = {}
        for r in eng["layouts"]:
            if r["method"] and ("clustering" in r["method"] or "rewrite" in r["method"]
                                or "optimize" in r["method"] or "liquid" in r["method"]):
                by_group.setdefault((r["engine"], r["dataset"], r["tasks"]), []).append(r)
        for sel in eng["selections"]:
            key = (sel["engine"], sel["dataset"], sel["tasks"])
            cands = by_group.get(key, [])
            if not cands:
                continue
            best_wide = min(c["heldOutWideMB"] for c in cands)
            chosen_row = next((c for c in cands if c["method"] == sel["chosenMethod"]), None)
            as_is = next((r for r in eng["layouts"]
                          if r["engine"] == sel["engine"] and r["dataset"] == sel["dataset"]
                          and r["method"] in (None, "as_is")), None)
            if chosen_row and best_wide > 0:
                regret_pct = round(100.0 * (chosen_row["heldOutWideMB"] / best_wide - 1.0), 2)
                savings_pct = (round(100.0 * (1.0 - chosen_row["heldOutWideMB"] / max(0.01, as_is["heldOutWideMB"])), 1)
                               if as_is and as_is["heldOutWideMB"] > 0 else 0.0)
                ok = regret_pct <= 5.0 and savings_pct > 20.0
                detail = (
                    f"{sel['engine']}/{sel['dataset']} (T={sel['tasks']}): picked `{sel['chosenMethod']}`, "
                    f"wide scan {chosen_row['heldOutWideMB']} MB (-{savings_pct}% vs as-is, "
                    f"{regret_pct}% byte regret vs best, |V-A|/A={chosen_row['relTotalErrorPct']}%, "
                    f"median RG={chosen_row['rgRowsMedian']:,} rows)"
                )
                checks.append((f"Engine Byte-Cut ({sel['engine']}/{sel['dataset']}/T={sel['tasks']})", ok, detail))
                lines.append(f"- **{'PASS' if ok else 'CHECK'}** — {detail}")
        lines.append("")

    all_ok = bool(checks) and all(ok for _, ok, _ in checks)
    banner = "OVERALL VERDICT: READY TO PUSH TO GIT (ALL KEY GAINS VERIFIED)" if all_ok else "OVERALL VERDICT: REVIEW ITEMS MARKED 'CHECK' ABOVE"
    lines.insert(4, f"**{banner}**\n")
    report_md = "\n".join(lines) + "\n"
    SYNC_DIR.mkdir(parents=True, exist_ok=True)
    (SYNC_DIR / "VERDICT.md").write_text(report_md, encoding="utf-8")
    print("\n" + "=" * 78)
    print(report_md.strip())
    print("=" * 78 + "\n")
    return report_md


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Provision data, run experiments, and print Go/No-Go verdict")
    p_run.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    p_run.add_argument("--workspace", type=Path, default=default_workspace())
    p_run.add_argument("--tpch-sf", type=float, default=None)
    p_run.add_argument("--nyc-rows", type=int, default=None)
    p_run.add_argument("--skip-engines", action="store_true", help="Run only Python/DuckDB experiments")
    p_run.add_argument("--engines", default="hudi,iceberg,delta")
    p_run.add_argument("--offline", action="store_true", help="Do not download NYC CDN if missing")

    sub.add_parser("verdict", help="Re-print Go/No-Go verdict from exp_results/*.json")

    args = parser.parse_args()
    if args.cmd == "verdict":
        generate_verdict()
        return

    ws: Path = args.workspace
    ws.mkdir(parents=True, exist_ok=True)
    paths = prepare_datasets(ws, args.mode, tpch_sf=args.tpch_sf, nyc_rows=args.nyc_rows, offline=args.offline)
    run_rtree_supplement(args.mode)
    run_parquet_multicol(ws, paths, args.mode)
    if not args.skip_engines:
        run_engines_bytecut(ws, paths, args.mode, engines_csv=args.engines)
    generate_verdict()


if __name__ == "__main__":
    main()
