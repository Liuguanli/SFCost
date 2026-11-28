#!/usr/bin/env python3
"""Section 6.3 Parquet I/O experiment harness.

Creates SFC-sorted Parquet layouts for NYC taxi and TPC-H lineitem, measures
min/max-retained files/RGs/pages and DuckDB traced file-interface bytes, and
checks the retention certificates from tools.parquet_retention_bound_poc.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import struct
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import duckdb
import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.parquet_range_layout.demo import TraceFS, read_summary, sql_literal
from tools.parquet_retention_bound_poc import (
    block_rects,
    box_count,
    boxes_from_counts,
    keys_for,
    meets,
    prefix_counts,
    rect_costs,
    theorem_r,
)

SEED = 20261017
LAYOUTS = ("INGEST", "LINEAR", "ZORDER", "HILBERT")
CERT_LAYOUTS = {"LINEAR": "LEX", "ZORDER": "ZC", "HILBERT": "HC"}
CURVE_FOR_LAYOUT = {**CERT_LAYOUTS, "INGEST": None}
AREAS = (0.00001, 0.0001, 0.001, 0.01)
AREA_LABELS = {0.00001: "0.001%", 0.0001: "0.01%", 0.001: "0.1%", 0.01: "1%"}
DEFAULT_SOURCES = {
    "nyc": Path("/Volumes/T7/Ubuntu_Datasets/yellow_taxi/2009/yellow_tripdata_2009-01.parquet"),
    "tpch": Path("/Volumes/T7/Ubuntu_Datasets/tpch/tpch_1.parquet"),
}
NYC_BBOX = (-74.30, -73.65, 40.48, 40.95)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = []
        for row in rows:
            for key in row.keys():
                if key not in fieldnames:
                    fieldnames.append(key)
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def array_sha256(values: np.ndarray) -> str:
    arr = np.asarray(values)
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest()


def rowid_checksum(rowids: np.ndarray) -> str:
    return hashlib.sha256(np.sort(np.asarray(rowids, dtype=np.int64)).astype("<i8").tobytes()).hexdigest()


def date32_to_days(arr: pa.ChunkedArray | pa.Array) -> np.ndarray:
    npv = arr.to_numpy(zero_copy_only=False)
    if np.issubdtype(npv.dtype, np.datetime64):
        return npv.astype("datetime64[D]").astype(np.int32)
    if npv.dtype == object:
        out = []
        epoch = date(1970, 1, 1)
        for v in npv:
            if isinstance(v, date):
                out.append((v - epoch).days)
            else:
                out.append(int(v))
        return np.asarray(out, dtype=np.int32)
    return npv.astype(np.int32)


def days_to_iso(day: int) -> str:
    return str(date.fromordinal(date(1970, 1, 1).toordinal() + int(day)))


@dataclass
class Physical:
    file_rows: int
    row_group_rows: int
    page_rows: int


@dataclass
class DatasetSpec:
    dataset: str
    source: str
    rows_requested: int | None
    rows_input: int
    rows_after_cleaning: int
    rows_written: int
    dropped_rows: int
    bits: int
    u_col: str
    v_col: str
    u_min: float | int
    u_max: float | int
    v_min: float | int
    v_max: float | int
    u_cell_lo: int
    u_cell_hi: int
    v_cell_lo: int
    v_cell_hi: int
    rowid_checksum: str


def choose_indices(total: int, rows: int | None, rng: np.random.Generator) -> np.ndarray:
    if rows is None or rows <= 0 or rows >= total:
        return np.arange(total, dtype=np.int64)
    return np.sort(rng.choice(total, int(rows), replace=False).astype(np.int64))


def single_chunk(table: pa.Table) -> pa.Table:
    """One chunk per column, combined one column at a time to bound peak memory;
    a take on a multi-chunk string column re-concatenates the column on every call."""
    for i in range(table.num_columns):
        if table.column(i).num_chunks > 1:
            table = table.set_column(i, table.field(i), table.column(i).combine_chunks())
    return table


def load_dataset(name: str, rows: int | None, out_data: Path, source: Path | None = None) -> Tuple[pa.Table, np.ndarray, np.ndarray, np.ndarray, DatasetSpec]:
    rng = np.random.default_rng(SEED)
    source = source or DEFAULT_SOURCES[name]
    if not source.exists():
        raise FileNotFoundError(source)
    if name == "nyc":
        coord = pq.read_table(source, columns=["Start_Lon", "Start_Lat"])
        lon = coord["Start_Lon"].to_numpy(zero_copy_only=False).astype(np.float64)
        lat = coord["Start_Lat"].to_numpy(zero_copy_only=False).astype(np.float64)
        finite = np.isfinite(lon) & np.isfinite(lat)
        mask = finite & (lon >= NYC_BBOX[0]) & (lon <= NYC_BBOX[1]) & (lat >= NYC_BBOX[2]) & (lat <= NYC_BBOX[3])
        kept = np.flatnonzero(mask)
        chosen_clean = choose_indices(len(kept), rows, rng)
        chosen_source = kept[chosen_clean]
        full = pq.read_table(source)
        table = full.take(pa.array(chosen_source))
        del full
        rowid = chosen_source.astype(np.int64)
        u = lon[chosen_source].astype(np.float64)
        v = lat[chosen_source].astype(np.float64)
        bits = 16
        u_min, u_max, v_min, v_max = NYC_BBOX
        n = 1 << bits
        xs = np.floor(n * (u - u_min) / (u_max - u_min)).astype(np.int64)
        ys = np.floor(n * (v - v_min) / (v_max - v_min)).astype(np.int64)
        xs = np.clip(xs, 0, n - 1).astype(np.int64)
        ys = np.clip(ys, 0, n - 1).astype(np.int64)
        spec = DatasetSpec(name, str(source), rows, int(len(lon)), int(len(kept)), int(len(rowid)),
                           int(len(lon) - len(kept)), bits, "Start_Lon", "Start_Lat",
                           float(u_min), float(u_max), float(v_min), float(v_max),
                           0, n - 1, 0, n - 1, rowid_checksum(rowid))
    else:
        full = pq.read_table(source)
        total = full.num_rows
        chosen = choose_indices(total, rows, rng)
        table = full if len(chosen) == total else full.take(pa.array(chosen))
        del full
        rowid = chosen.astype(np.int64)
        ship = date32_to_days(table["l_shipdate"])
        receipt = date32_to_days(table["l_receiptdate"])
        u_min, v_min = int(ship.min()), int(receipt.min())
        xs = (ship - u_min).astype(np.int64)
        ys = (receipt - v_min).astype(np.int64)
        if int(xs.max()) >= 4096 or int(ys.max()) >= 4096:
            raise AssertionError("TPC-H date span does not fit p=12 cell map")
        bits = 12
        spec = DatasetSpec(name, str(source), rows, int(total), int(total), int(len(rowid)), 0,
                           bits, "l_shipdate", "l_receiptdate", int(u_min), int(ship.max()),
                           int(v_min), int(receipt.max()), 0, int(xs.max()), 0, int(ys.max()),
                           rowid_checksum(rowid))
        u, v = ship, receipt
    table = table.append_column("__rowid", pa.array(rowid, type=pa.int64()))
    table = table.append_column("__cell_u", pa.array(xs, type=pa.int32()))
    table = table.append_column("__cell_v", pa.array(ys, type=pa.int32()))
    out_data.mkdir(parents=True, exist_ok=True)
    table = single_chunk(table)
    pq.write_table(table, out_data / f"{name}_{len(rowid)}_prepared.parquet", compression="zstd", use_dictionary=False)
    return table, np.asarray(u), np.asarray(v), np.asarray(rowid, dtype=np.int64), spec


def layout_order(layout: str, xs: np.ndarray, ys: np.ndarray, rowid: np.ndarray, bits: int) -> np.ndarray:
    if layout == "INGEST":
        return np.arange(len(rowid), dtype=np.int64)
    curve = CURVE_FOR_LAYOUT[layout]
    keys = keys_for(bits, curve, xs, ys)
    return np.lexsort((rowid, keys)).astype(np.int64)


def parquet_footer_start(path: Path) -> int:
    with path.open("rb") as f:
        f.seek(-8, os.SEEK_END)
        footer_size, magic = struct.unpack("<I4s", f.read(8))
        if magic != b"PAR1":
            raise AssertionError(f"bad parquet trailer: {path}")
        return path.stat().st_size - footer_size - 8


def minmax_np(a: np.ndarray) -> Tuple[Any, Any]:
    return a.min().item(), a.max().item()


def write_layout(table: pa.Table, layout: str, order: np.ndarray, physical: Physical, out_dir: Path) -> Dict[str, Any]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    files = []
    schema = table.schema
    rows = len(order)
    # One file's rows at a time, so the reordered table is never held in memory.
    for fidx, start in enumerate(range(0, rows, physical.file_rows)):
        end = min(rows, start + physical.file_rows)
        ordered = table.take(pa.array(order[start:end]))
        part = out_dir / f"part-{fidx:05d}.parquet"
        writer = pq.ParquetWriter(part, schema, compression="zstd", compression_level=3,
                                  use_dictionary=False, write_statistics=True, write_page_index=True,
                                  data_page_size=1, write_batch_size=physical.page_rows, store_schema=True)
        for rg_start in range(start, end, physical.row_group_rows):
            rg_end = min(end, rg_start + physical.row_group_rows)
            writer.write_table(ordered.slice(rg_start - start, rg_end - rg_start), row_group_size=physical.row_group_rows)
        writer.close()
        files.append(part)
    return {"layout": layout, "path": str(out_dir), "files": [str(p) for p in files]}


def inspect_layout(paths: List[Path], physical: Physical, u_col: str, v_col: str, ordered_cells: Tuple[np.ndarray, np.ndarray], ordered_values: Tuple[np.ndarray, np.ndarray], ordered_rowid: np.ndarray, schema_names: List[str]) -> Dict[str, Any]:
    cx, cy = ordered_cells
    uval, vval = ordered_values
    inventory_files = []
    global_rg_index = 0
    global_page_index = 0
    seen_rowids = []
    for path in paths:
        pf = pq.ParquetFile(path)
        names = pf.schema_arrow.names
        positions = {name: i for i, name in enumerate(names)}
        if names != schema_names:
            raise AssertionError(f"schema mismatch in {path}")
        file_start = sum(len(x) for x in seen_rowids)
        file_rows = pf.metadata.num_rows
        file_cx = cx[file_start:file_start + file_rows]
        file_cy = cy[file_start:file_start + file_rows]
        file_u = uval[file_start:file_start + file_rows]
        file_v = vval[file_start:file_start + file_rows]
        file_rowid = ordered_rowid[file_start:file_start + file_rows]
        seen_rowids.append(file_rowid)
        row_groups = []
        pages = []
        rg_offset = 0
        for rgi in range(pf.num_row_groups):
            rg = pf.metadata.row_group(rgi)
            expected = min(physical.row_group_rows, file_rows - rg_offset)
            if rg.num_rows != expected:
                raise AssertionError(f"unexpected row-group size in {path}: {rg.num_rows} != {expected}")
            rg_cx, rg_cy = file_cx[rg_offset:rg_offset + rg.num_rows], file_cy[rg_offset:rg_offset + rg.num_rows]
            rg_u, rg_v = file_u[rg_offset:rg_offset + rg.num_rows], file_v[rg_offset:rg_offset + rg.num_rows]
            colmeta = {}
            compressed = 0
            for j, name in enumerate(names):
                col = rg.column(j)
                compressed += int(col.total_compressed_size)
                st = col.statistics
                colmeta[name] = {"bytes": int(col.total_compressed_size), "compression": col.compression,
                                 "has_min_max": bool(st is not None and st.has_min_max),
                                 "null_count": None if st is None else st.null_count,
                                 "min": None if st is None or not st.has_min_max else st.min,
                                 "max": None if st is None or not st.has_min_max else st.max}
            for cname, arr in ((u_col, rg_u), (v_col, rg_v), ("__cell_u", rg_cx), ("__cell_v", rg_cy)):
                st = colmeta[cname]
                if not st["has_min_max"]:
                    raise AssertionError(f"missing stats for {cname} in {path} rg {rgi}")
                mn, mx = minmax_np(arr)
                if cname.startswith("__cell"):
                    if int(st["min"]) != int(mn) or int(st["max"]) != int(mx):
                        raise AssertionError(f"inexact cell stats for {cname} in {path} rg {rgi}")
            rg_pages = []
            for pstart in range(rg_offset, rg_offset + rg.num_rows, physical.page_rows):
                pend = min(rg_offset + rg.num_rows, pstart + physical.page_rows)
                page = {"global_page_index": global_page_index, "file_page_index": len(pages),
                        "row_group_index": global_rg_index, "file_row_group_index": rgi,
                        "start": int(pstart), "end": int(pend), "rows": int(pend - pstart),
                        "cell_box": [int(file_cx[pstart:pend].min()), int(file_cy[pstart:pend].min()),
                                     int(file_cx[pstart:pend].max()) + 1, int(file_cy[pstart:pend].max()) + 1],
                        "u_min": file_u[pstart:pend].min().item(), "u_max": file_u[pstart:pend].max().item(),
                        "v_min": file_v[pstart:pend].min().item(), "v_max": file_v[pstart:pend].max().item()}
                pages.append(page); rg_pages.append(page); global_page_index += 1
            row_groups.append({"global_rg_index": global_rg_index, "file_row_group_index": rgi,
                               "start": int(rg_offset), "end": int(rg_offset + rg.num_rows), "rows": int(rg.num_rows),
                               "cell_box": [int(rg_cx.min()), int(rg_cy.min()), int(rg_cx.max()) + 1, int(rg_cy.max()) + 1],
                               "u_min": rg_u.min().item(), "u_max": rg_u.max().item(),
                               "v_min": rg_v.min().item(), "v_max": rg_v.max().item(),
                               "compressed_bytes": compressed, "columns": colmeta,
                               "page_start": rg_pages[0]["global_page_index"], "page_count": len(rg_pages)})
            rg_offset += rg.num_rows; global_rg_index += 1
        inventory_files.append({"file": path.name, "path": str(path), "rows": int(file_rows), "bytes": int(path.stat().st_size),
                                "sha256": sha256_file(path), "footer_start": parquet_footer_start(path),
                                "row_groups": row_groups, "pages": pages,
                                "cell_box": [int(file_cx.min()), int(file_cy.min()), int(file_cx.max()) + 1, int(file_cy.max()) + 1],
                                "u_min": file_u.min().item(), "u_max": file_u.max().item(),
                                "v_min": file_v.min().item(), "v_max": file_v.max().item()})
    all_seen = np.concatenate(seen_rowids) if seen_rowids else np.array([], dtype=np.int64)
    if rowid_checksum(all_seen) != rowid_checksum(ordered_rowid):
        raise AssertionError("layout row-id multiset changed")
    return {"files": inventory_files, "rowid_checksum": rowid_checksum(all_seen),
            "page_boundary_verification": "Page min/max use P-row slabs (write_batch_size=P, data_page_size=1); tools/verify_parquet_pages.py checks the slabs against the page headers."}


def gen_queries(name: str, u: np.ndarray, v: np.ndarray, spec: DatasetSpec, per_kind: int) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(SEED + (0 if name == "nyc" else 1000))
    queries = []
    if name == "nyc":
        u0, u1, v0, v1 = map(float, (spec.u_min, spec.u_max, spec.v_min, spec.v_max))
    else:
        u0, u1, v0, v1 = int(spec.u_min), int(spec.u_max) + 1, int(spec.v_min), int(spec.v_max) + 1
    span_u, span_v = u1 - u0, v1 - v0
    qid = 0
    row_centres = rng.choice(len(u), size=min(len(u), len(AREAS) * per_kind), replace=False)
    row_pos = 0
    for area in AREAS:
        su, sv = math.sqrt(area) * span_u, math.sqrt(area) * span_v
        for kind in ("data", "uniform"):
            for _ in range(per_kind):
                if kind == "data":
                    if row_pos >= len(row_centres):
                        center_u = float(u[int(rng.integers(len(u)))])
                        center_v = float(v[int(rng.integers(len(v)))])
                    else:
                        idx = int(row_centres[row_pos]); row_pos += 1
                        center_u, center_v = float(u[idx]), float(v[idx])
                else:
                    center_u = float(rng.uniform(u0, u1)); center_v = float(rng.uniform(v0, v1))
                a, b = max(u0, center_u - su / 2), min(u1, center_u + su / 2)
                c, d = max(v0, center_v - sv / 2), min(v1, center_v + sv / 2)
                if name == "tpch":
                    a, c = math.floor(a), math.floor(c)
                    b, d = math.ceil(b), math.ceil(d)
                    if b <= a: b = a + 1
                    if d <= c: d = c + 1
                    b, d = min(int(u1), int(b)), min(int(v1), int(d))
                    a, c = max(int(u0), int(a)), max(int(v0), int(c))
                    if b <= a: a = max(int(u0), b - 1)
                    if d <= c: c = max(int(v0), d - 1)
                queries.append({"query_id": f"Q{qid:04d}", "split": "calibration" if qid % 2 == 0 else "heldout",
                                "area_fraction": area, "area_label": AREA_LABELS[area], "kind": kind,
                                "u_lo": a, "u_hi": b, "v_lo": c, "v_hi": d})
                qid += 1
    return queries


def qbar_for(query: Dict[str, Any], spec: DatasetSpec) -> Tuple[int, int, int, int]:
    n = 1 << spec.bits
    if spec.dataset == "nyc":
        def cell(val, lo, hi):
            return int(np.clip(math.floor(n * (float(val) - float(lo)) / (float(hi) - float(lo))), 0, n - 1))
        x1 = cell(query["u_lo"], spec.u_min, spec.u_max)
        x2 = cell(np.nextafter(float(query["u_hi"]), -np.inf), spec.u_min, spec.u_max) + 1
        y1 = cell(query["v_lo"], spec.v_min, spec.v_max)
        y2 = cell(np.nextafter(float(query["v_hi"]), -np.inf), spec.v_min, spec.v_max) + 1
    else:
        x1 = max(0, int(query["u_lo"]) - int(spec.u_min))
        x2 = min(n, int(query["u_hi"]) - int(spec.u_min))
        y1 = max(0, int(query["v_lo"]) - int(spec.v_min))
        y2 = min(n, int(query["v_hi"]) - int(spec.v_min))
    x1, y1 = max(0, min(n - 1, x1)), max(0, min(n - 1, y1))
    x2, y2 = max(x1 + 1, min(n, x2)), max(y1 + 1, min(n, y2))
    return (x1, y1, x2, y2)


def ref_mask(query: Dict[str, Any], u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return (u >= query["u_lo"]) & (u < query["u_hi"]) & (v >= query["v_lo"]) & (v < query["v_hi"])


def sql_value(val: Any, is_date: bool) -> str:
    if is_date:
        return "DATE " + sql_literal(days_to_iso(int(val)))
    return repr(float(val))


def query_sql(paths: List[Path], query: Dict[str, Any], spec: DatasetSpec, trace: bool) -> str:
    names = ["trace://" + p.name for p in paths] if trace else [str(p) for p in paths]
    src = "[" + ", ".join(sql_literal(x) for x in names) + "]"
    is_date = spec.dataset == "tpch"
    return (f"SELECT * FROM read_parquet({src}) WHERE {spec.u_col} >= {sql_value(query['u_lo'], is_date)} "
            f"AND {spec.u_col} < {sql_value(query['u_hi'], is_date)} "
            f"AND {spec.v_col} >= {sql_value(query['v_lo'], is_date)} "
            f"AND {spec.v_col} < {sql_value(query['v_hi'], is_date)}")


def connect(memory_limit: str = "8GiB") -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET threads=1")
    con.execute("SET memory_limit=" + sql_literal(memory_limit))
    con.execute("SET enable_external_file_cache=false")
    con.execute("SET parquet_metadata_cache=false")
    return con


def check_result(result: pa.Table, expected_count: int, expected_checksum: str) -> None:
    ids = result.column("__rowid").to_numpy()
    if len(ids) != expected_count:
        raise AssertionError(f"SQL row count {len(ids)} != reference {expected_count}")
    if rowid_checksum(ids) != expected_checksum:
        raise AssertionError("SQL row-id checksum differs from numpy reference")


def traced_query(paths: List[Path], query: Dict[str, Any], spec: DatasetSpec, expected_count: int, expected_checksum: str) -> Dict[str, Any]:
    fs = TraceFS({p.name: p for p in paths})
    con = connect()
    try:
        con.register_filesystem(fs)
        fs.phase = "query"
        # Arrow output keeps the scan of SELECT * but avoids one Python object per value.
        result = con.execute(query_sql(paths, query, spec, trace=True)).fetch_arrow_table()
    finally:
        con.close()
    check_result(result, expected_count, expected_checksum)
    events = [e for e in fs.events if e["phase"] == "query"]
    footer_starts = {p.name: parquet_footer_start(p) for p in paths}
    body = 0
    for e in events:
        footer = footer_starts[e["file"]]
        body += max(0, min(e["offset"] + e["returned"], footer) - max(4, e["offset"]))
    summary = read_summary(events)
    return {"duckdb_returned_bytes": int(summary["returned_bytes"]),
            "duckdb_unique_bytes": int(summary["unique_bytes"]),
            "duckdb_body_bytes": int(body),
            "duckdb_metadata_bytes": int(summary["returned_bytes"] - body),
            "duckdb_read_calls": int(summary["read_calls"])}


def stats_possible(lo: Any, hi: Any, qlo: Any, qhi: Any) -> bool:
    return lo < qhi and hi >= qlo


def metadata_metrics(inv: Dict[str, Any], query: Dict[str, Any]) -> Dict[str, Any]:
    files_retained = rgs_retained = pages_retained = 0
    rg_rows = page_rows = rg_bytes = 0
    for f in inv["files"]:
        fkeep = stats_possible(f["u_min"], f["u_max"], query["u_lo"], query["u_hi"]) and stats_possible(f["v_min"], f["v_max"], query["v_lo"], query["v_hi"])
        files_retained += int(fkeep)
        for rg in f["row_groups"]:
            keep = stats_possible(rg["u_min"], rg["u_max"], query["u_lo"], query["u_hi"]) and stats_possible(rg["v_min"], rg["v_max"], query["v_lo"], query["v_hi"])
            if keep:
                rgs_retained += 1; rg_rows += rg["rows"]; rg_bytes += rg["compressed_bytes"]
        for pg in f["pages"]:
            keep = stats_possible(pg["u_min"], pg["u_max"], query["u_lo"], query["u_hi"]) and stats_possible(pg["v_min"], pg["v_max"], query["v_lo"], query["v_hi"])
            if keep:
                pages_retained += 1; page_rows += pg["rows"]
    return {"files_retained": files_retained, "rgs_retained": rgs_retained, "pages_retained": pages_retained,
            "rows_in_retained_rgs": rg_rows, "rows_in_retained_pages": page_rows,
            "compressed_bytes_retained_rgs": rg_bytes}


class SparseCounter:
    def __init__(self, xs: np.ndarray, ys: np.ndarray, bits: int):
        self.bits = bits
        groups: Dict[int, List[int]] = defaultdict(list)
        for x, y in zip(xs.astype(np.int64), ys.astype(np.int64)):
            groups[int(x)].append(int(y))
        self.xs = np.asarray(sorted(groups), dtype=np.int64)
        self.ys = {x: np.asarray(sorted(vals), dtype=np.int32) for x, vals in groups.items()}
        self.cache: Dict[Tuple[int, int, int, int], int] = {}
    def count(self, rect: Tuple[int, int, int, int]) -> int:
        if rect in self.cache: return self.cache[rect]
        x1, y1, x2, y2 = rect
        lo, hi = bisect_left(self.xs, x1), bisect_left(self.xs, x2)
        total = 0
        for x in self.xs[lo:hi]:
            arr = self.ys[int(x)]
            total += bisect_left(arr, y2) - bisect_left(arr, y1)
        self.cache[rect] = int(total)
        return int(total)


def build_block_boxes(bits: int, curve: str, level: int, keys: np.ndarray, spans: List[Tuple[int, int]]) -> np.ndarray:
    counts = np.bincount(keys >> (2 * (bits - level)), minlength=1 << (2 * level))
    return boxes_from_counts(block_rects(bits, curve, level), counts, spans)


def endpoint_crossings(bits: int, curve: str, qbar: Tuple[int, int, int, int]) -> int:
    cl = rect_costs(bits, curve, qbar)[0]
    n = 1 << bits
    end = (n - 1, 0) if curve == "HC" else (n - 1, n - 1)
    starts = [(0, 0), end]
    inside_ends = sum(qbar[0] <= x < qbar[2] and qbar[1] <= y < qbar[3] for x, y in starts)
    return int(2 * cl - inside_ends)


def summarize(rows: List[Dict[str, Any]], selectors: Dict[str, Any], violations: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"retention_violations": violations, "retention_violation_count": len(violations), "selectors": selectors, "by_area_layout": []}
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(r["area_label"], r["layout"])].append(r)
    metrics = ["files_retained", "rgs_retained", "pages_retained", "rows_in_retained_rgs", "rows_in_retained_pages", "compressed_bytes_retained_rgs", "duckdb_returned_bytes", "duckdb_body_bytes", "duckdb_metadata_bytes", "duckdb_read_calls"]
    for (area, layout), vals in sorted(groups.items()):
        rec = {"area_label": area, "layout": layout, "queries": len(vals)}
        for m in metrics:
            arr = np.asarray([v[m] for v in vals], dtype=float)
            rec[m + "_mean"] = float(arr.mean()); rec[m + "_median"] = float(np.median(arr))
        out["by_area_layout"].append(rec)
    slack_groups: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for r in rows:
        if r["layout"] in CERT_LAYOUTS and r["rgs_retained"] > 0 and r.get("theorem_rg_exact") is not None:
            slack_groups[(r["area_label"], r["layout"])].append(r["theorem_rg_exact"] / r["rgs_retained"])
    out["retention_slack"] = []
    for (area, layout), vals in sorted(slack_groups.items()):
        arr = np.asarray(vals, dtype=float)
        out["retention_slack"].append({"area_label": area, "layout": layout, "mean": float(arr.mean()), "p95": float(np.percentile(arr, 95)), "max": float(arr.max()), "n_nonzero": int(len(arr))})
    return out


def selector_report(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pick one layout per method on calibration queries; regret is measured on
    held-out queries against the best single candidate layout (the measured-best
    layout among LINEAR/ZORDER/HILBERT), as in the pilot.  The per-query minimum
    is reported for information only: no single physical layout attains it."""
    present = [l for l in LAYOUTS if any(r["layout"] == l for r in rows)]
    layouts = tuple(l for l in CERT_LAYOUTS if l in present)
    report: Dict[str, Any] = {}
    held = [r for r in rows if r["split"] == "heldout"]
    cal = [r for r in rows if r["split"] == "calibration"]
    for target in ("rgs_retained", "duckdb_returned_bytes"):
        heldout_totals = {l: sum(r[target] for r in held if r["layout"] == l) for l in present}
        best_layout = min(layouts, key=lambda l: (heldout_totals[l], l))
        best = heldout_totals[best_layout]
        per_query_min = 0
        for qid in sorted({r["query_id"] for r in held}):
            per_query_min += min(r[target] for r in held if r["query_id"] == qid and r["layout"] in layouts)
        def entry(pick: str) -> Dict[str, Any]:
            val = heldout_totals[pick]
            return {"selected_layout": pick, "heldout_value": val, "regret_abs": val - best, "regret_rel": None if best == 0 else (val - best) / best}
        methods = {}
        for method in ["score_l6", "score_l8", "score_l10", "crossing_x"]:
            totals = {l: sum(r[method] for r in cal if r["layout"] == l) for l in layouts}
            pick = min(totals, key=lambda l: (totals[l], l))
            methods[method] = {**entry(pick), "calibration_scores": totals}
        for l in present:
            methods["fixed_" + l] = entry(l)
        report[target] = {"best_candidate_layout": best_layout, "best_candidate_value": best, "per_query_min_heldout_value": per_query_min, "heldout_totals": heldout_totals, "methods": methods}
    return report


def resummarize(run_dir: Path) -> None:
    """Recompute selectors and summaries from per_query.csv without rerunning queries."""
    numeric = {"rgs_retained", "duckdb_returned_bytes", "score_l6", "score_l8", "score_l10", "crossing_x", "theorem_rg_exact",
               "files_retained", "pages_retained", "rows_in_retained_rgs", "rows_in_retained_pages", "compressed_bytes_retained_rgs",
               "duckdb_body_bytes", "duckdb_metadata_bytes", "duckdb_read_calls"}
    with (run_dir / "per_query.csv").open(newline="", encoding="utf-8") as handle:
        rows = []
        for raw in csv.DictReader(handle):
            rows.append({k: (None if v == "" else int(float(v))) if k in numeric else v for k, v in raw.items()})
    old = json.loads((run_dir / "summary.json").read_text())
    violations = old.get("retention_violations", [])
    summary = summarize(rows, selector_report(rows), violations)
    for key in ("dataset", "rows", "layouts", "physical", "queries", "answers_verified", "datafusion", "created_utc"):
        if key in old:
            summary[key] = old[key]
    summary["resummarized_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(run_dir / "summary.json", summary)
    print(f"Resummarized {run_dir}", flush=True)


def run(args: argparse.Namespace) -> None:
    physical = Physical(*( (8192, 1024, 128) if args.tiny else (args.file_rows, args.row_group_rows, args.page_rows) ))
    out_root = Path(args.output).resolve()
    data_dir = out_root / "data"
    run_dir = out_root / (args.tag or f"{args.dataset}_{args.rows if args.rows else 'full'}")
    if run_dir.exists() and args.force:
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=not args.no_fail_existing)
    table, u, v, rowid, spec = load_dataset(args.dataset, args.rows, data_dir, args.source)
    cx = table["__cell_u"].to_numpy(zero_copy_only=False).astype(np.int64)
    cy = table["__cell_v"].to_numpy(zero_copy_only=False).astype(np.int64)
    queries = gen_queries(args.dataset, u, v, spec, args.queries_per_kind)
    write_json(run_dir / "dataset.json", asdict(spec))
    write_csv(run_dir / "queries.csv", queries)
    inventories: Dict[str, Any] = {"dataset": asdict(spec), "physical": asdict(physical), "layouts": {}, "page_boundary_note": "Page counts use intended P-row slabs; see each layout inventory note."}
    observations: List[Dict[str, Any]] = []
    violations: List[Dict[str, Any]] = []
    expected: Dict[str, Tuple[int, str]] = {}
    for q in queries:
        m = ref_mask(q, u, v)
        ids = rowid[m]
        expected[q["query_id"]] = (int(ids.size), rowid_checksum(ids))
    schema_names = table.schema.names
    layouts = [l for l in LAYOUTS if l in args.layouts]
    for layout in layouts:
        print(f"Preparing {args.dataset}/{layout} ({spec.rows_written} rows)", flush=True)
        order = layout_order(layout, cx, cy, rowid, spec.bits)
        layout_dir = run_dir / "parquet" / layout
        write_layout(table, layout, order, physical, layout_dir)
        ordered_cells = (cx[order], cy[order]); ordered_values = (u[order], v[order]); ordered_rowid = rowid[order]
        inv = inspect_layout(sorted(layout_dir.glob("*.parquet")), physical, spec.u_col, spec.v_col, ordered_cells, ordered_values, ordered_rowid, schema_names)
        inv["layout"] = layout
        inv["sorted_run"] = layout != "INGEST"
        inventories["layouts"][layout] = inv
        paths = [Path(f["path"]) for f in inv["files"]]
        curve = CURVE_FOR_LAYOUT[layout]
        keys = keys_for(spec.bits, curve, ordered_cells[0], ordered_cells[1]) if curve else None
        spans_rg = []
        rg_boxes = []
        for f in inv["files"]:
            base = sum(prev["rows"] for prev in inv["files"][:inv["files"].index(f)])
            for rg in f["row_groups"]:
                spans_rg.append((base + rg["start"], base + rg["end"]))
                rg_boxes.append(rg["cell_box"])
        rg_boxes_np = np.asarray(rg_boxes, dtype=np.int64)
        block_boxes = {}
        if curve:
            for level in (6, 8, 10):
                if level <= spec.bits:
                    block_boxes[level] = build_block_boxes(spec.bits, curve, level, keys, spans_rg)
            sparse = SparseCounter(ordered_cells[0], ordered_cells[1], spec.bits)
            coarse_level = min(10, spec.bits)
            coarse_prefix = prefix_counts(ordered_cells[0], ordered_cells[1], coarse_level, spec.bits)
        for qi, q in enumerate(queries):
            mm = metadata_metrics(inv, q)
            count, checksum = expected[q["query_id"]]
            trace = traced_query(paths, q, spec, count, checksum) if not args.skip_trace else {"duckdb_returned_bytes": 0, "duckdb_unique_bytes": 0, "duckdb_body_bytes": 0, "duckdb_metadata_bytes": 0, "duckdb_read_calls": 0}
            qbar = qbar_for(q, spec)
            rec = {"dataset": args.dataset, "rows": spec.rows_written, "layout": layout, **q, "qbar_x1": qbar[0], "qbar_y1": qbar[1], "qbar_x2": qbar[2], "qbar_y2": qbar[3], "result_rows": count, **mm, **trace}
            if curve:
                actual_a = int(meets(rg_boxes_np, qbar).sum())
                if mm["rgs_retained"] > actual_a:
                    violations.append({"layout": layout, "query_id": q["query_id"], "kind": "lemma_sql_sound", "actual_a": actual_a, "retained": mm["rgs_retained"]})
                exact_bound, est, argmin = theorem_r(spec.bits, curve, qbar, physical.row_group_rows, len(spans_rg), sparse.count)
                coarse_bound, _, _ = theorem_r(spec.bits, curve, qbar, physical.row_group_rows, len(spans_rg), lambda r: box_count(coarse_prefix, r, spec.bits - coarse_level))
                rec.update({"theorem_rg_exact": int(exact_bound), "theorem_rg_coarse_l10": int(coarse_bound), "theorem_rg_estimate": float(est), "theorem_argmin": str(argmin), "crossing_x": endpoint_crossings(spec.bits, curve, qbar)})
                if mm["rgs_retained"] > exact_bound:
                    violations.append({"layout": layout, "query_id": q["query_id"], "kind": "retention_exact", "retained": mm["rgs_retained"], "bound": int(exact_bound)})
                if mm["rgs_retained"] > coarse_bound:
                    violations.append({"layout": layout, "query_id": q["query_id"], "kind": "retention_coarse", "retained": mm["rgs_retained"], "bound": int(coarse_bound)})
                for level, boxes in block_boxes.items():
                    val = int(meets(boxes, qbar).sum())
                    rec[f"score_l{level}"] = val
                    if val < mm["rgs_retained"]:
                        violations.append({"layout": layout, "query_id": q["query_id"], "kind": f"block_box_l{level}", "retained": mm["rgs_retained"], "bound": val})
                rec["vp_equals_a_t_checked"] = False
            else:
                rec.update({"theorem_rg_exact": None, "theorem_rg_coarse_l10": None, "theorem_rg_estimate": None, "theorem_argmin": None, "crossing_x": None, "vp_equals_a_t_checked": False})
            observations.append(rec)
            if (qi + 1) % 100 == 0:
                print(f"  {layout}: {qi+1}/{len(queries)} queries", flush=True)
    write_json(run_dir / "layout_inventory.json", inventories)
    write_csv(run_dir / "per_query.csv", observations)
    selectors = selector_report(observations)
    summary = summarize(observations, selectors, violations)
    summary.update({"dataset": args.dataset, "rows": spec.rows_written, "layouts": layouts, "physical": asdict(physical), "queries": len(queries), "answers_verified": len(observations), "datafusion": "skipped: optional engine not installed/run by default", "created_utc": datetime.now(timezone.utc).isoformat()})
    write_json(run_dir / "summary.json", summary)
    if violations:
        raise AssertionError(f"retention/block-box violations: {len(violations)}; see summary.json")
    if args.delete_parquet:
        shutil.rmtree(run_dir / "parquet")
    print(f"Wrote {run_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resummarize", type=Path, help="recompute summary.json selectors for an existing run directory and exit")
    p.add_argument("--dataset", choices=("nyc", "tpch"))
    p.add_argument("--source", type=Path, help="source Parquet instead of the dataset default (e.g. tpch_10.parquet)")
    p.add_argument("--tag", help="run directory name under --output (default DATASET_ROWS, or DATASET_full)")
    p.add_argument("--layouts", nargs="+", choices=LAYOUTS, default=list(LAYOUTS),
                   help="layouts to write and query; INGEST retains almost every row group and dominates run time")
    p.add_argument("--rows", type=int, default=1_000_000, help="sample rows; <=0 means full")
    p.add_argument("--tiny", action="store_true", help="use tiny physical parameters F=8192,R=1024,P=128")
    p.add_argument("--queries-per-kind", type=int, default=50, help="per area and per center kind; default gives 400 queries")
    p.add_argument("--file-rows", type=int, default=262_144)
    p.add_argument("--row-group-rows", type=int, default=16_384)
    p.add_argument("--page-rows", type=int, default=1_024)
    p.add_argument("--output", default="artifacts/eval-parquet")
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-fail-existing", action="store_true")
    p.add_argument("--skip-trace", action="store_true", help="debug only: skip DuckDB traced reads")
    p.add_argument("--delete-parquet", action="store_true", help="delete generated Parquet after metrics/inventory")
    args = p.parse_args()
    if args.resummarize:
        resummarize(args.resummarize)
        return
    if not args.dataset:
        p.error("--dataset is required unless --resummarize is given")
    if args.rows is not None and args.rows <= 0:
        args.rows = None
    run(args)


if __name__ == "__main__":
    main()
