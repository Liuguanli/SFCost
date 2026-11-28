#!/usr/bin/env python3
"""Which SQL predicate forms do Parquet readers prune, and does the retention bound hold for them?

For each predicate form (half-open, BETWEEN, strict, =, one-sided, IN, OR, residual,
empty, out-of-domain, TPC-H date predicates) this compares, per layout and query:

- ``model``:   RGs an ideal min/max reader keeps when it refutes conjuncts and, within
               a disjunction, each disjunct (the reader model of Section 5),
- ``duckdb``:  RGs with at least one column-chunk byte read by DuckDB (traced),
- ``pyarrow``: RGs kept by ``ParquetFileFragment.split_by_row_group``,
- ``bound``:   z plus the sum of A_t over the disjunct rectangles (Lemma S, union form),
- ``hull``:    z plus A_t of the hull rectangle.

Answers are checked against numpy.  Inputs are the harness Parquet files (kappa=16K);
``--nulls`` also writes a copy of one layout with unkeyed rows in a trailing segment.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.parquet_range_layout.demo import TraceFS, sql_literal  # noqa: E402
from tools.eval_parquet_layouts import (DatasetSpec, Physical, connect, date32_to_days, days_to_iso,  # noqa: E402
                                        layout_order, rowid_checksum, sha256_file, write_layout)
from tools.eval_parquet_regimes import DATASETS, HARNESS, OUT, chunk_ranges, touched_row_groups  # noqa: E402

LAYOUTS = ("LINEAR", "ZORDER", "HILBERT")
SEED = 20261019


# ---------------------------------------------------------------------------
# Predicate trees


@dataclass
class Rng:
    col: str
    lo: Any = None
    hi: Any = None
    lo_strict: bool = False
    hi_strict: bool = False


@dataclass
class In:
    col: str
    values: List[Any]


@dataclass
class And:
    kids: List[Any]


@dataclass
class Or:
    kids: List[Any]


@dataclass
class Res:
    """A conjunct a min/max reader cannot refute (e.g. a column-to-column comparison)."""
    sql: str
    expr: Any
    mask: Callable[[Dict[str, np.ndarray]], np.ndarray]


@dataclass
class Ctx:
    spec: DatasetSpec
    dates: set = field(default_factory=set)

    def sql_value(self, col: str, val: Any) -> str:
        if col in self.dates:
            return "DATE " + sql_literal(days_to_iso(int(val)))
        if isinstance(val, str):
            return sql_literal(val)
        return repr(float(val)) if isinstance(val, float) else str(int(val))

    def pa_value(self, col: str, val: Any):
        if col in self.dates:
            return pa.scalar(int(val), pa.int32()).cast(pa.date32())
        return pa.scalar(val)


def to_sql(node, ctx: Ctx) -> str:
    if isinstance(node, Rng):
        parts = []
        if node.lo is not None and node.hi is not None and node.lo == node.hi and not node.lo_strict and not node.hi_strict:
            return f"{node.col} = {ctx.sql_value(node.col, node.lo)}"
        if node.lo is not None and node.hi is not None and not node.lo_strict and not node.hi_strict:
            return f"{node.col} BETWEEN {ctx.sql_value(node.col, node.lo)} AND {ctx.sql_value(node.col, node.hi)}"
        if node.lo is not None:
            parts.append(f"{node.col} {'>' if node.lo_strict else '>='} {ctx.sql_value(node.col, node.lo)}")
        if node.hi is not None:
            parts.append(f"{node.col} {'<' if node.hi_strict else '<='} {ctx.sql_value(node.col, node.hi)}")
        return " AND ".join(parts)
    if isinstance(node, In):
        return f"{node.col} IN (" + ", ".join(ctx.sql_value(node.col, v) for v in node.values) + ")"
    if isinstance(node, And):
        return " AND ".join(f"({to_sql(k, ctx)})" for k in node.kids)
    if isinstance(node, Or):
        return " OR ".join(f"({to_sql(k, ctx)})" for k in node.kids)
    return node.sql


def to_expr(node, ctx: Ctx):
    if isinstance(node, Rng):
        f, out = ds.field(node.col), None
        if node.lo is not None:
            out = (f > ctx.pa_value(node.col, node.lo)) if node.lo_strict else (f >= ctx.pa_value(node.col, node.lo))
        if node.hi is not None:
            e = (f < ctx.pa_value(node.col, node.hi)) if node.hi_strict else (f <= ctx.pa_value(node.col, node.hi))
            out = e if out is None else out & e
        return out
    if isinstance(node, In):
        typ = pa.date32() if node.col in ctx.dates else None
        vals = pa.array([int(v) for v in node.values], pa.int32()).cast(pa.date32()) if typ else pa.array(node.values)
        return ds.field(node.col).isin(vals)
    if isinstance(node, (And, Or)):
        out = to_expr(node.kids[0], ctx)
        for k in node.kids[1:]:
            out = (out & to_expr(k, ctx)) if isinstance(node, And) else (out | to_expr(k, ctx))
        return out
    return node.expr


def to_mask(node, cols: Dict[str, np.ndarray]) -> np.ndarray:
    if isinstance(node, Rng):
        a = cols[node.col]
        m = np.ones(len(a), dtype=bool)
        if node.lo is not None:
            m &= (a > node.lo) if node.lo_strict else (a >= node.lo)
        if node.hi is not None:
            m &= (a < node.hi) if node.hi_strict else (a <= node.hi)
        return m
    if isinstance(node, In):
        return np.isin(cols[node.col], np.asarray(node.values, dtype=cols[node.col].dtype))
    if isinstance(node, (And, Or)):
        ms = [to_mask(k, cols) for k in node.kids]
        return np.logical_and.reduce(ms) if isinstance(node, And) else np.logical_or.reduce(ms)
    return node.mask(cols)


def possible(node, st: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> np.ndarray:
    """Units an ideal min/max reader keeps: it refutes each range bound, IN value, and disjunct.

    ``st[col] = (min, max, has_stats)``; units without statistics are kept.
    """
    if isinstance(node, Rng):
        mn, mx, ok = st[node.col]
        m = np.ones(len(mn), dtype=bool)
        if node.lo is not None:
            m &= (mx > node.lo) if node.lo_strict else (mx >= node.lo)
        if node.hi is not None:
            m &= (mn < node.hi) if node.hi_strict else (mn <= node.hi)
        return m | ~ok
    if isinstance(node, In):
        mn, mx, ok = st[node.col]
        m = np.zeros(len(mn), dtype=bool)
        for v in node.values:
            m |= (mn <= v) & (v <= mx)
        return m | ~ok
    if isinstance(node, (And, Or)):
        ms = [possible(k, st) for k in node.kids]
        return np.logical_and.reduce(ms) if isinstance(node, And) else np.logical_or.reduce(ms)
    return np.ones(len(next(iter(st.values()))[0]), dtype=bool)


def dnf(node, spatial: Tuple[str, str]) -> List[List[Rng]]:
    """Disjunctive normal form over the spatial range conjuncts (other conjuncts dropped)."""
    if isinstance(node, Rng):
        return [[node]] if node.col in spatial else [[]]
    if isinstance(node, In):
        return [[Rng(node.col, v, v)] for v in node.values] if node.col in spatial else [[]]
    if isinstance(node, Or):
        return [t for k in node.kids for t in dnf(k, spatial)]
    if isinstance(node, And):
        out: List[List[Rng]] = [[]]
        for k in node.kids:
            out = [a + b for a, b in product(out, dnf(k, spatial))]
        return out
    return [[]]


def make_cell(spec: DatasetSpec, col: str) -> Tuple[Callable[[Any], int], Callable[[Any, int], Any]]:
    """The writer's cell map g (clamped) and the nearest representable value in a direction."""
    n = 1 << spec.bits
    lo, hi = (spec.u_min, spec.u_max) if col == spec.u_col else (spec.v_min, spec.v_max)
    if spec.dataset == "nyc":
        def g(x):
            return int(np.clip(math.floor(n * (float(x) - float(lo)) / (float(hi) - float(lo))), 0, n - 1))

        def step(x, d):
            return float(np.nextafter(float(x), np.inf if d > 0 else -np.inf))
    else:
        def g(x):
            return int(np.clip(int(x) - int(lo), 0, n - 1))

        def step(x, d):
            return int(x) + d
    return g, step


def qbar_rects(node, spec: DatasetSpec) -> List[Tuple[int, int, int, int]]:
    """Outward-quantized rectangles of the DNF terms, as in Section 5 (strict bounds tightened)."""
    n = 1 << spec.bits
    out = []
    for term in dnf(node, (spec.u_col, spec.v_col)):
        iv = []
        for col in (spec.u_col, spec.v_col):
            g, step = make_cell(spec, col)
            lo, hi = 0, n - 1
            for r in term:
                if r.col != col:
                    continue
                if r.lo is not None:
                    lo = max(lo, g(step(r.lo, +1) if r.lo_strict else r.lo))
                if r.hi is not None:
                    hi = min(hi, g(step(r.hi, -1) if r.hi_strict else r.hi))
            iv.append((lo, hi + 1) if lo <= hi else (hi, hi + 1))
        out.append((iv[0][0], iv[1][0], iv[0][1], iv[1][1]))
    return out


def meets(boxes: np.ndarray, r: Tuple[int, int, int, int]) -> np.ndarray:
    return (boxes[:, 0] < r[2]) & (boxes[:, 2] > r[0]) & (boxes[:, 1] < r[3]) & (boxes[:, 3] > r[1])


# ---------------------------------------------------------------------------
# Forms


def rect(spec, a, b, c, d, closed=False, strict=False):
    """[a,b) x [c,d) as a predicate tree in one of three equivalent spellings (integers for closed/strict)."""
    u, v = spec.u_col, spec.v_col
    if closed:
        return And([Rng(u, a, b - 1), Rng(v, c, d - 1)])
    if strict:
        return And([Rng(u, a - 1, b, True, True), Rng(v, c - 1, d, True, True)])
    return And([Rng(u, a, b, False, True), Rng(v, c, d, False, True)])


def forms_for(spec: DatasetSpec, queries: List[Dict[str, Any]], rng: np.random.Generator) -> List[Tuple[str, str, Any]]:
    """(family, query id, predicate tree) triples."""
    u, v = spec.u_col, spec.v_col
    nyc = spec.dataset == "nyc"
    out = []
    qs = list(queries)
    for i, q in enumerate(qs):
        a, b, c, d = q["u_lo"], q["u_hi"], q["v_lo"], q["v_hi"]
        w, h = b - a, d - c
        o = qs[(i + 7) % len(qs)]
        out.append(("half-open", q["query_id"], rect(spec, a, b, c, d)))
        if nyc:
            out.append(("BETWEEN", q["query_id"], And([Rng(u, a, b), Rng(v, c, d)])))
            out.append(("strict", q["query_id"], And([Rng(u, a, b, True, True), Rng(v, c, d, True, True)])))
        else:
            out.append(("BETWEEN", q["query_id"], rect(spec, a, b, c, d, closed=True)))
            out.append(("strict", q["query_id"], rect(spec, a, b, c, d, strict=True)))
            out.append(("u = const", q["query_id"], And([Rng(u, a, a), Rng(v, c, d, False, True)])))
            vals = sorted({a + int(k) for k in rng.integers(0, max(1, w), size=3)} | {a + 3 * max(1, w)})
            out.append(("IN list", q["query_id"], And([In(u, vals), Rng(v, c, d, False, True)])))
        out.append(("one-sided", q["query_id"], And([Rng(u, a), Rng(v, None, d, False, True)])))
        out.append(("OR same col", q["query_id"], And([Or([Rng(u, a, b, False, True), Rng(u, o["u_lo"], o["u_hi"], False, True)]),
                                                      Rng(v, c, d, False, True)])))
        out.append(("OR rects", q["query_id"], Or([rect(spec, a, b, c, d), rect(spec, o["u_lo"], o["u_hi"], o["v_lo"], o["v_hi"])])))
        out.append(("OR one-sided", q["query_id"], And([Or([Rng(u, None, a, False, True), Rng(u, b)]), Rng(v, c, d, False, True)])))
        if not nyc:
            out.append(("OR equalities", q["query_id"], And([Or([Rng(u, a, a), Rng(u, o["u_lo"], o["u_lo"])]), Rng(v, c, d, False, True)])))
        out.append(("empty", q["query_id"], And([Rng(u, b, a, False, True), Rng(v, c, d, False, True)])))
        if nyc:
            res = Rng("Passenger_Count", 1, 1)
            res2 = Res("End_Lon < Start_Lon", ds.field("End_Lon") < ds.field("Start_Lon"), lambda cols: cols["End_Lon"] < cols["Start_Lon"])
        else:
            res = Rng("l_quantity", None, 5.0, False, True)
            res2 = Res("l_commitdate < l_receiptdate", ds.field("l_commitdate") < ds.field("l_receiptdate"),
                       lambda cols: cols["l_commitdate"] < cols["l_receiptdate"])
        out.append(("residual stat", q["query_id"], And([rect(spec, a, b, c, d), res])))
        out.append(("residual col-col", q["query_id"], And([rect(spec, a, b, c, d), res2])))
    hi_u = spec.u_max + (1.0 if nyc else 400)
    out.append(("out of domain", "OOD1", And([Rng(u, hi_u)])))
    out.append(("out of domain", "OOD2", And([Rng(u, None, spec.u_min - (1.0 if nyc else 400), False, True)])))
    if not nyc:
        d = lambda s: int((np.datetime64(s) - np.datetime64("1970-01-01")).astype(int))  # noqa: E731
        out.append(("TPC-H Q1", "Q1", And([Rng(u, None, d("1998-12-01") - 90)])))
        out.append(("TPC-H Q3", "Q3", And([Rng(u, d("1995-03-15"), None, True)])))
        out.append(("TPC-H Q6", "Q6", And([Rng(u, d("1994-01-01"), d("1995-01-01"), False, True),
                                           Rng("l_discount", 0.05, 0.07), Rng("l_quantity", None, 24.0, False, True)])))
        out.append(("TPC-H Q12", "Q12", And([Rng(v, d("1994-01-01"), d("1995-01-01"), False, True),
                                             Res("l_shipmode IN ('MAIL', 'SHIP')", ds.field("l_shipmode").isin(pa.array(["MAIL", "SHIP"])),
                                                 lambda cols: np.isin(cols["l_shipmode"], ["MAIL", "SHIP"])),
                                             Res("l_commitdate < l_receiptdate", ds.field("l_commitdate") < ds.field("l_receiptdate"),
                                                 lambda cols: cols["l_commitdate"] < cols["l_receiptdate"]),
                                             Res("l_shipdate < l_commitdate", ds.field("l_shipdate") < ds.field("l_commitdate"),
                                                 lambda cols: cols["l_shipdate"] < cols["l_commitdate"])])))
        out.append(("TPC-H Q14", "Q14", And([Rng(u, d("1995-09-01"), d("1995-10-01"), False, True)])))
    return out


# ---------------------------------------------------------------------------
# Running


def rg_stats(paths: List[Path], cols: Sequence[str]) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]], np.ndarray, List[Tuple[str, int]]]:
    """Footer statistics per RG: {col: (min, max, has_min_max)}, cell boxes, and (file, rg) ids."""
    st: Dict[str, List[List[Any]]] = {c: [[], [], []] for c in cols}
    boxes, ids = [], []
    for p in paths:
        md = pq.ParquetFile(p).metadata
        names = [md.schema.column(j).name for j in range(md.num_columns)]
        for i in range(md.num_row_groups):
            g = md.row_group(i)
            for c in cols:
                s = g.column(names.index(c)).statistics
                ok = s is not None and s.has_min_max
                mn, mx = (s.min, s.max) if ok else (0, 0)
                if hasattr(mn, "toordinal"):
                    mn, mx = (np.datetime64(mn) - np.datetime64("1970-01-01")).astype(int), (np.datetime64(mx) - np.datetime64("1970-01-01")).astype(int)
                st[c][0].append(mn); st[c][1].append(mx); st[c][2].append(ok)
            cu = g.column(names.index("__cell_u")).statistics
            cv = g.column(names.index("__cell_v")).statistics
            boxes.append((cu.min, cv.min, cu.max + 1, cv.max + 1) if cu.has_min_max and cv.has_min_max else (-1, -1, -1, -1))
            ids.append((p.name, i))
    out = {c: (np.asarray(a), np.asarray(b), np.asarray(k, dtype=bool)) for c, (a, b, k) in st.items()}
    return out, np.asarray(boxes, dtype=np.int64), ids


def load_columns(path: Path, spec: DatasetSpec, cols: Sequence[str], dates: set) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    t = pq.read_table(path, columns=[*cols, "__rowid"])
    out = {}
    for c in cols:
        if c in dates and t[c].null_count:
            days = t[c].combine_chunks().cast(pa.int32())
            out[c] = days.fill_null(0).to_numpy().astype(np.float64)
            out[c][days.is_null().to_numpy(zero_copy_only=False)] = np.nan
        elif c in dates:
            out[c] = date32_to_days(t[c]).astype(np.int64)
        elif pa.types.is_string(t[c].type):
            out[c] = np.asarray(t[c].to_pylist(), dtype=object)
        else:
            out[c] = t[c].to_numpy(zero_copy_only=False)
    return out, t["__rowid"].to_numpy()


def run(name: str, per: int, out_root: Path, nulls: float) -> Dict[str, Any]:
    prepared, run_dir = DATASETS[name]
    spec = DatasetSpec(**json.loads((HARNESS / run_dir / "dataset.json").read_text()))
    nyc = spec.dataset == "nyc"
    dates = set() if nyc else {"l_shipdate", "l_commitdate", "l_receiptdate"}
    ctx = Ctx(spec, dates)
    stat_cols = [spec.u_col, spec.v_col] + (["Passenger_Count", "End_Lon"] if nyc else ["l_quantity", "l_discount", "l_commitdate"])
    data_cols = list(dict.fromkeys(stat_cols + (["Passenger_Count", "End_Lon"] if nyc else ["l_shipmode"])))
    cols, rowid = load_columns(HARNESS / "data" / prepared, spec, data_cols, dates)
    conv = float if nyc else int
    with (OUT / name / "queries.csv").open(newline="") as handle:
        allq = [q for q in csv.DictReader(handle) if q["split"] == "heldout"]
    rng = np.random.default_rng(SEED)
    picked: List[Dict[str, Any]] = []
    for q in allq:
        if int(q["area_index"]) >= 1 and sum(p["aspect"] == q["aspect"] and p["area_index"] == q["area_index"] for p in picked) < per:
            picked.append({**q, **{k: conv(q[k]) for k in ("u_lo", "u_hi", "v_lo", "v_hi")}})
    forms = forms_for(spec, picked, rng)
    inventory = json.loads((HARNESS / run_dir / "layout_inventory.json").read_text())["layouts"]
    out_dir = out_root / name / "sqlforms"
    out_dir.mkdir(parents=True, exist_ok=True)
    layouts: List[Tuple[str, List[Path]]] = []
    for layout in LAYOUTS:
        paths = sorted((HARNESS / run_dir / "parquet" / layout).glob("part-*.parquet"))
        want = [f["sha256"] for f in inventory[layout]["files"]]
        if [sha256_file(p) for p in paths] != want:
            raise AssertionError(f"{name}/{layout}: Parquet files differ from the harness inventory")
        layouts.append((layout, paths))
    if nulls > 0:
        layouts.append(("HILBERT+NULL", write_null_layout(name, spec, nulls, out_dir)))
    rows = []
    for layout, paths in layouts:
        st, boxes, ids = rg_stats(paths, stat_cols)
        unkeyed = ~(st[spec.u_col][2] & st[spec.v_col][2])
        if layout.endswith("+NULL"):
            md_nulls = [pq.ParquetFile(p).metadata for p in paths]
            unkeyed = np.asarray([md.row_group(i).column(md.schema.names.index(spec.v_col)).statistics.null_count > 0
                                  for md in md_nulls for i in range(md.num_row_groups)])
            lay_cols, lay_rowid = load_columns(paths[0].parent / "_source.parquet", spec, data_cols, dates)
        else:
            lay_cols, lay_rowid = cols, rowid
        z = int(unkeyed.sum())
        keyed_boxes = boxes[~unkeyed]
        ranges = {p.name: chunk_ranges(p) for p in paths}
        fragments = list(ds.dataset([str(p) for p in paths], format="parquet").get_fragments())
        for family, qid, node in forms:
            mask = to_mask(node, lay_cols)
            ids_expected = lay_rowid[mask]
            model = int(possible(node, st).sum())
            rects = qbar_rects(node, spec)
            bound = z + sum(int(meets(keyed_boxes, r).sum()) for r in rects)
            union = z + int(np.logical_or.reduce([meets(keyed_boxes, r) for r in rects]).sum())
            hull = (min(r[0] for r in rects), min(r[1] for r in rects), max(r[2] for r in rects), max(r[3] for r in rects))
            hull_bound = z + int(meets(keyed_boxes, hull).sum())
            sql = f"SELECT __rowid FROM read_parquet([{', '.join(sql_literal('trace://' + p.name) for p in paths)}]) WHERE {to_sql(node, ctx)}"
            fs = TraceFS({p.name: p for p in paths})
            con = connect()
            try:
                con.register_filesystem(fs)
                fs.phase = "query"
                got = con.execute(sql).fetch_arrow_table()
            finally:
                con.close()
            got_ids = got.column("__rowid").to_numpy()
            if len(got_ids) != len(ids_expected) or rowid_checksum(got_ids) != rowid_checksum(ids_expected):
                raise AssertionError(f"{layout} {family} {qid}: DuckDB answer differs from numpy")
            touched = touched_row_groups([e for e in fs.events if e["phase"] == "query"], ranges)
            expr = to_expr(node, ctx)
            kept = sum(len(f.split_by_row_group(expr)) for f in fragments)
            rows.append({"layout": layout, "family": family, "query_id": qid, "result_rows": int(mask.sum()),
                         "rgs_total": len(ids), "z": z, "model": model, "duckdb": len(touched), "pyarrow": kept,
                         "bound": bound, "union": union, "hull": hull_bound, "disjuncts": len(rects)})
        print(f"  {name}/{layout}: {len(forms)} predicates", flush=True)
    with (out_dir / "per_query.csv").open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    summary = summarize(rows)
    summary.update({"dataset": name, "duckdb": __import__("duckdb").__version__, "pyarrow": pa.__version__,
                    "queries_per_family": per * 3 * 7, "null_fraction": nulls})
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print_summary(summary)
    return summary


def write_null_layout(name: str, spec: DatasetSpec, frac: float, out_dir: Path) -> List[Path]:
    """HILBERT layout of a copy whose v is NULL on a random fraction of rows, placed in a trailing segment."""
    prepared, run_dir = DATASETS[name]
    table = pq.read_table(HARNESS / "data" / prepared)
    n = table.num_rows
    rng = np.random.default_rng(SEED + 1)
    null = rng.random(n) < frac
    days = date32_to_days(table[spec.v_col]).astype(np.int32)
    table = table.set_column(table.schema.get_field_index(spec.v_col), spec.v_col,
                             pa.array(days, pa.int32(), mask=null).cast(pa.date32()))
    rowid = table["__rowid"].to_numpy()
    cx, cy = table["__cell_u"].to_numpy().astype(np.int64), table["__cell_v"].to_numpy().astype(np.int64)
    order = layout_order("HILBERT", cx, cy, rowid, spec.bits)
    order = np.concatenate([order[~null[order]], order[null[order]]])
    pdir = out_dir / "parquet_nulls"
    write_layout(table, "HILBERT+NULL", order, Physical(262144, 16384, 1024), pdir)
    pq.write_table(table, pdir / "_source.parquet")
    return sorted(pdir.glob("part-*.parquet"))


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"families": {}}
    keys = sorted({(r["layout"], r["family"]) for r in rows}, key=lambda t: (t[1], t[0]))
    for layout, fam in keys:
        sel = [r for r in rows if r["layout"] == layout and r["family"] == fam]
        tot = {m: sum(r[m] for r in sel) for m in ("model", "duckdb", "pyarrow", "bound", "union", "hull", "rgs_total")}
        out["families"].setdefault(fam, {})[layout] = {
            "queries": len(sel), **tot,
            "duckdb_eq_model": sum(r["duckdb"] == r["model"] for r in sel),
            "duckdb_gt_model": sum(r["duckdb"] > r["model"] for r in sel),
            "duckdb_lt_model": sum(r["duckdb"] < r["model"] for r in sel),
            "pyarrow_eq_model": sum(r["pyarrow"] == r["model"] for r in sel),
            "pyarrow_gt_model": sum(r["pyarrow"] > r["model"] for r in sel),
            "pyarrow_lt_model": sum(r["pyarrow"] < r["model"] for r in sel),
            "model_gt_bound": sum(r["model"] > r["bound"] for r in sel),
            "duckdb_gt_bound": sum(r["duckdb"] > r["bound"] for r in sel),
            "pyarrow_gt_bound": sum(r["pyarrow"] > r["bound"] for r in sel),
            "duckdb_gt_hull": sum(r["duckdb"] > r["hull"] for r in sel),
            "duckdb_all": sum(r["duckdb"] == r["rgs_total"] for r in sel),
        }
    return out


def print_summary(s: Dict[str, Any]) -> None:
    print(f"# {s['dataset']}: DuckDB {s['duckdb']}, PyArrow {s['pyarrow']}")
    print(f"{'family':18s} {'layout':13s} {'n':>4s} {'model':>7s} {'duckdb':>7s} {'pyarrow':>7s} {'bound':>7s} {'hull':>7s} "
          f"{'D=M':>4s} {'D>M':>4s} {'P=M':>4s} {'P>M':>4s} {'M>B':>4s} {'D>B':>4s} {'P>B':>4s} {'D>H':>4s} {'Dall':>4s}")
    for fam, by in s["families"].items():
        for layout, t in by.items():
            print(f"{fam:18s} {layout:13s} {t['queries']:4d} {t['model']:7d} {t['duckdb']:7d} {t['pyarrow']:7d} {t['bound']:7d} {t['hull']:7d} "
                  f"{t['duckdb_eq_model']:4d} {t['duckdb_gt_model']:4d} {t['pyarrow_eq_model']:4d} {t['pyarrow_gt_model']:4d} "
                  f"{t['model_gt_bound']:4d} {t['duckdb_gt_bound']:4d} {t['pyarrow_gt_bound']:4d} {t['duckdb_gt_hull']:4d} {t['duckdb_all']:4d}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("datasets", nargs="+", choices=("tpch", "nyc"))
    p.add_argument("--per", type=int, default=1, help="held-out queries per (aspect, area>=1e-4) cell")
    p.add_argument("--nulls", type=float, default=0.0, help="also test a HILBERT copy with this fraction of NULL v values")
    p.add_argument("--output", type=Path, default=OUT)
    args = p.parse_args()
    for name in args.datasets:
        run(name, args.per, args.output, args.nulls)


if __name__ == "__main__":
    main()
