#!/usr/bin/env python3
"""Check the page boundaries of the Parquet files written by tools.eval_parquet_layouts.

The harness computes page-level min/max over P-row slabs of each row group.
This script parses every page header (Thrift compact protocol) of every
column chunk and checks that each data page holds exactly the rows of its
slab: P rows, except a shorter last page in a row group. If this holds,
the slab statistics are the statistics a page index records. All-null
chunks, written as one page without min/max, are counted separately.

Usage:
  python -m tools.verify_parquet_pages artifacts/eval-parquet/nyc_1000000 [--page-rows 1024]
Writes page_check.json into the run directory.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

STOP, TRUE, FALSE, BYTE, I16, I32, I64, DOUBLE, BINARY, LIST, SET, MAP, STRUCT = range(13)
DATA_PAGE, INDEX_PAGE, DICTIONARY_PAGE, DATA_PAGE_V2 = range(4)


class Reader:
    def __init__(self, buf: bytes, pos: int = 0):
        self.buf, self.pos = buf, pos

    def byte(self) -> int:
        b = self.buf[self.pos]
        self.pos += 1
        return b

    def varint(self) -> int:
        shift = result = 0
        while True:
            b = self.byte()
            result |= (b & 0x7F) << shift
            if not b & 0x80:
                return result
            shift += 7

    def zigzag(self) -> int:
        n = self.varint()
        return (n >> 1) ^ -(n & 1)

    def skip(self, ftype: int) -> None:
        if ftype in (TRUE, FALSE):
            return
        if ftype == BYTE:
            self.pos += 1
        elif ftype in (I16, I32, I64):
            self.varint()
        elif ftype == DOUBLE:
            self.pos += 8
        elif ftype == BINARY:
            self.pos += self.varint()
        elif ftype in (LIST, SET):
            head = self.byte()
            size, etype = head >> 4, head & 0x0F
            if size == 15:
                size = self.varint()
            for _ in range(size):
                if etype in (TRUE, FALSE):
                    self.pos += 1
                else:
                    self.skip(etype)
        elif ftype == MAP:
            size = self.varint()
            if size:
                kv = self.byte()
                for _ in range(size):
                    self.skip(kv >> 4)
                    self.skip(kv & 0x0F)
        elif ftype == STRUCT:
            self.struct(lambda fid, t: self.skip(t))
        else:
            raise ValueError(f"unknown Thrift compact type {ftype}")

    def struct(self, on_field) -> None:
        last = 0
        while True:
            head = self.byte()
            ftype = head & 0x0F
            if ftype == STOP:
                return
            delta = head >> 4
            fid = last + delta if delta else self.zigzag()
            last = fid
            on_field(fid, ftype)


def page_header(r: Reader) -> dict:
    """Parse one PageHeader; returns type, compressed size, and value/row counts."""
    out = {"type": None, "compressed": None, "num_values": None, "num_rows": None}

    def data_v1(fid, t):
        if fid == 1 and t == I32:
            out["num_values"] = r.zigzag()
        else:
            r.skip(t)

    def data_v2(fid, t):
        if fid == 1 and t == I32:
            out["num_values"] = r.zigzag()
        elif fid == 3 and t == I32:
            out["num_rows"] = r.zigzag()
        else:
            r.skip(t)

    def top(fid, t):
        if fid == 1 and t == I32:
            out["type"] = r.zigzag()
        elif fid == 3 and t == I32:
            out["compressed"] = r.zigzag()
        elif fid == 5 and t == STRUCT:
            r.struct(data_v1)
        elif fid == 8 and t == STRUCT:
            r.struct(data_v2)
        else:
            r.skip(t)

    r.struct(top)
    return out


def chunk_page_rows(buf: bytes, start: int, length: int) -> list:
    """Row counts of the data pages of one flat column chunk."""
    r = Reader(buf, start)
    end = start + length
    rows = []
    while r.pos < end:
        h = page_header(r)
        if h["compressed"] is None or h["type"] is None:
            raise ValueError(f"incomplete page header at byte {r.pos}")
        if h["type"] == DATA_PAGE:
            rows.append(h["num_values"])
        elif h["type"] == DATA_PAGE_V2:
            rows.append(h["num_rows"])
        r.pos += h["compressed"]
    if r.pos != end:
        raise ValueError(f"page headers end at {r.pos}, chunk ends at {end}")
    return rows


def check_file(path: Path, page_rows: int) -> dict:
    """Per column: chunks, pages, all-null single-page chunks, and other mismatches."""
    meta = pq.ParquetFile(path).metadata
    buf = path.read_bytes()
    for i in range(meta.num_columns):
        if meta.schema.column(i).max_repetition_level:
            raise ValueError(f"{path}: nested column {meta.schema.column(i).path}")
    cols = {}
    for g in range(meta.num_row_groups):
        rg = meta.row_group(g)
        n = rg.num_rows
        expected = [page_rows] * (n // page_rows) + ([n % page_rows] if n % page_rows else [])
        for c in range(rg.num_columns):
            col = rg.column(c)
            start = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
            got = chunk_page_rows(buf, start, col.total_compressed_size)
            rec = cols.setdefault(col.path_in_schema, {"chunks": 0, "pages": 0, "all_null": 0, "mismatched": 0})
            rec["chunks"] += 1
            rec["pages"] += len(got)
            if got == expected:
                continue
            nulls = col.statistics.null_count if col.statistics is not None else None
            # Writers emit an all-null chunk as one page; it has no min/max to prune with.
            if nulls == n and got == [n]:
                rec["all_null"] += 1
            else:
                rec["mismatched"] += 1
    return cols


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--page-rows", type=int, default=1024)
    ap.add_argument("--columns", nargs="*", help="columns whose pages must match (default: the layout "
                    "columns and cell columns from dataset.json)")
    args = ap.parse_args()
    required = args.columns
    if not required:
        spec = json.loads((args.run_dir / "dataset.json").read_text())
        required = [spec["u_col"], spec["v_col"], "__cell_u", "__cell_v"]
    layouts = sorted(p for p in (args.run_dir / "parquet").iterdir() if p.is_dir())
    if not layouts:
        sys.exit(f"no layouts under {args.run_dir / 'parquet'}")
    report = {"page_rows": args.page_rows, "required_columns": required, "layouts": {}}
    required_bad = 0
    for layout in layouts:
        total = {}
        for path in sorted(layout.glob("*.parquet")):
            for name, rec in check_file(path, args.page_rows).items():
                acc = total.setdefault(name, {"chunks": 0, "pages": 0, "all_null": 0, "mismatched": 0})
                for key, val in rec.items():
                    acc[key] += val
        missing = [c for c in required if c not in total]
        if missing:
            sys.exit(f"{layout.name}: required columns not found: {missing}")
        bad = sum(total[c]["mismatched"] + total[c]["all_null"] for c in required)
        required_bad += bad
        others = {c: r for c, r in total.items() if c not in required and (r["mismatched"] or r["all_null"])}
        report["layouts"][layout.name] = {
            "chunks": sum(r["chunks"] for r in total.values()),
            "pages": sum(r["pages"] for r in total.values()),
            "required_pages": sum(total[c]["pages"] for c in required),
            "required_mismatched_chunks": bad,
            "other_columns_not_matching": others}
        print(layout.name, report["layouts"][layout.name], flush=True)
    report["required_pages_match_slabs"] = required_bad == 0
    (args.run_dir / "page_check.json").write_text(json.dumps(report, indent=2) + "\n")
    if required_bad:
        sys.exit(f"{required_bad} chunks of {required} differ from the {args.page_rows}-row slabs")


if __name__ == "__main__":
    main()
