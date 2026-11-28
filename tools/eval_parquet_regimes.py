#!/usr/bin/env python3
"""Section 6.3 regime experiments: when does the best SFC layout change, and do
the layout selectors of Section 5 follow it?

For a row-count writer, the row groups (RGs) that a min/max reader retains
depend only on the row order and the RG size kappa.  Rows are sorted by curve
key (ties by row id, as in tools/eval_parquet_layouts.py) and cut every kappa
rows; an RG is retained iff the min/max of its raw spatial values pass every
range conjunct (the harness's metadata_metrics).  `simulate` computes this for
several RG sizes and query shapes without writing Parquet, evaluates the
selectors on the same queries, and checks the bounds; `analyze` summarizes;
`runs` repeats the computation for appends (one sorted run per batch);
`confirm` writes chosen configurations with the harness writer and checks the
computed retention against the Parquet footers, DuckDB's traced reads, and
PyArrow's row-group pruning.

Selectors (all scored on calibration queries, judged on held-out queries):
  score_l<L>  Score_L of Theorem B from a sparse depth-L block histogram;
  ut          the retention certificate U_t of Theorem R (exact K_R);
  sa          the local-cost estimate min_R min(K_R, K_R/kappa + C_L(R));
  x           the crossing count X of the quantized query;
  sample      virtual RGs of the writer simulated on a uniform row sample;
  oracle      all layouts written and measured on the calibration queries.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.eval_parquet_layouts import DatasetSpec, date32_to_days, qbar_for  # noqa: E402
from tools.parquet_retention_bound_poc import (  # noqa: E402
    block_rects,
    boxes_from_counts,
    keys_for,
    prefix_counts,
    rect_costs,
    rounding_family,
)
from tools.rankspace_square_bound_poc import curve_keys  # noqa: E402

HARNESS = ROOT / "artifacts" / "eval-parquet"
OUT = ROOT / "artifacts" / "eval-parquet-regimes"
CURVES = ("LEX", "ZC", "HC")
LAYOUT = {"LEX": "LINEAR", "ZC": "ZORDER", "HC": "HILBERT"}
ASPECTS = (1 / 64, 1 / 16, 1 / 4, 1, 4, 16, 64)
ASPECT_LABELS = ("1/64", "1/16", "1/4", "1", "4", "16", "64")
AREAS = (1e-5, 1e-4, 1e-3, 1e-2)
KINDS = ("data", "uniform")
PER_STRATUM = 50
KAPPAS = (4096, 16384, 65536, 122880, 1048576)
RATES = (0.001, 0.01, 0.1)
SEEDS = (1, 2, 3)
SEED = 20261018
MIXES = 2000
MIX_ALPHA = 0.2
DATASETS = {
    "nyc": ("nyc_13846744_prepared.parquet", "nyc_full"),
    "tpch": ("tpch_6001215_prepared.parquet", "tpch_full"),
    "tpch_sf10": ("tpch_59986052_prepared.parquet", "tpch_sf10_full"),
}
LEVELS = {"nyc": (6, 8, 10, 11, 12, 13, 14, 15, 16), "tpch": (6, 8, 10, 11, 12), "tpch_sf10": (6, 8, 10, 11, 12)}


def now() -> float:
    return time.perf_counter()


# ---------------------------------------------------------------------------
# Data and queries


def load(name: str, extra: Sequence[str] = ()) -> Tuple[DatasetSpec, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Raw spatial values and cells of a prepared harness table, in row-id order."""
    prepared, run = DATASETS[name]
    spec = DatasetSpec(**json.loads((HARNESS / run / "dataset.json").read_text()))
    table = pq.read_table(HARNESS / "data" / prepared,
                          columns=[spec.u_col, spec.v_col, "__rowid", "__cell_u", "__cell_v", *extra])
    rowid = table["__rowid"].to_numpy()
    if len(rowid) != spec.rows_written or not np.all(rowid[1:] > rowid[:-1]):
        raise AssertionError("prepared rows are not the harness rows in row-id order")
    cx = table["__cell_u"].to_numpy().astype(np.int64)
    cy = table["__cell_v"].to_numpy().astype(np.int64)
    if spec.dataset == "nyc":
        u = table[spec.u_col].to_numpy(zero_copy_only=False).astype(np.float64)
        v = table[spec.v_col].to_numpy(zero_copy_only=False).astype(np.float64)
    else:
        u = date32_to_days(table[spec.u_col]).astype(np.int64)
        v = date32_to_days(table[spec.v_col]).astype(np.int64)
    return spec, u, v, cx, cy, {c: table[c] for c in extra}


def make_queries(spec: DatasetSpec, u: np.ndarray, v: np.ndarray) -> List[Dict[str, Any]]:
    """Half-open range queries over aspect ratio (width/height in units of the
    bounding box), area fraction, and centre kind; shifted, not clipped, into
    the bounding box so that every query keeps its shape.  Within each stratum,
    even positions calibrate and odd positions are held out."""
    nyc = spec.dataset == "nyc"
    rng = np.random.default_rng(SEED + (0 if nyc else 1000))
    if nyc:
        u0, u1, v0, v1 = float(spec.u_min), float(spec.u_max), float(spec.v_min), float(spec.v_max)
    else:
        u0, u1, v0, v1 = int(spec.u_min), int(spec.u_max) + 1, int(spec.v_min), int(spec.v_max) + 1
    su, sv = u1 - u0, v1 - v0
    centres = rng.choice(len(u), size=len(ASPECTS) * len(AREAS) * PER_STRATUM, replace=False)
    queries: List[Dict[str, Any]] = []
    ci = 0
    for ai, aspect in enumerate(ASPECTS):
        for bi, area in enumerate(AREAS):
            w, h = math.sqrt(area * aspect) * su, math.sqrt(area / aspect) * sv
            if nyc:
                w, h = min(w, su), min(h, sv)
            else:
                w, h = int(min(su, max(1, round(w)))), int(min(sv, max(1, round(h))))
            for ki, kind in enumerate(KINDS):
                for i in range(PER_STRATUM):
                    if kind == "data":
                        r = int(centres[ci]); ci += 1
                        cu, cv = float(u[r]), float(v[r])
                    else:
                        cu, cv = float(rng.uniform(u0, u1)), float(rng.uniform(v0, v1))
                    if nyc:
                        lo_u = min(max(u0, cu - w / 2), u1 - w)
                        lo_v = min(max(v0, cv - h / 2), v1 - h)
                        hi_u, hi_v = min(u1, lo_u + w), min(v1, lo_v + h)
                    else:
                        lo_u = int(min(max(u0, math.floor(cu - w / 2)), u1 - w))
                        lo_v = int(min(max(v0, math.floor(cv - h / 2)), v1 - h))
                        hi_u, hi_v = lo_u + w, lo_v + h
                    queries.append({"query_id": f"R{len(queries):05d}",
                                    "split": "calibration" if i % 2 == 0 else "heldout",
                                    "aspect": ASPECT_LABELS[ai], "aspect_index": ai,
                                    "area_fraction": area, "area_index": bi,
                                    "kind": kind, "kind_index": ki,
                                    "u_lo": lo_u, "u_hi": hi_u, "v_lo": lo_v, "v_hi": hi_v})
    for q in queries:
        q["qbar_x1"], q["qbar_y1"], q["qbar_x2"], q["qbar_y2"] = qbar_for(q, spec)
    return queries


def query_arrays(queries: List[Dict[str, Any]], nyc: bool) -> Dict[str, np.ndarray]:
    dt = np.float64 if nyc else np.int64
    arr = {k: np.asarray([q[k] for q in queries], dtype=dt) for k in ("u_lo", "u_hi", "v_lo", "v_hi")}
    arr["qbar"] = np.asarray([[q["qbar_x1"], q["qbar_y1"], q["qbar_x2"], q["qbar_y2"]] for q in queries], dtype=np.int64)
    return arr


# ---------------------------------------------------------------------------
# Retention of contiguous units


def unit_stats(values: np.ndarray, starts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return np.minimum.reduceat(values, starts), np.maximum.reduceat(values, starts)


def retained_counts(lo_u, hi_u, lo_v, hi_v, q: Dict[str, np.ndarray], chunk: int = 128) -> np.ndarray:
    """Units that a min/max reader retains for u >= u_lo AND u < u_hi AND v >= v_lo AND v < v_hi."""
    nq = len(q["u_lo"])
    out = np.empty(nq, dtype=np.int64)
    for s in range(0, nq, chunk):
        e = min(nq, s + chunk)
        m = (lo_u[None, :] < q["u_hi"][s:e, None]) & (hi_u[None, :] >= q["u_lo"][s:e, None])
        m &= (lo_v[None, :] < q["v_hi"][s:e, None]) & (hi_v[None, :] >= q["v_lo"][s:e, None])
        out[s:e] = m.sum(axis=1)
    return out


def meet_counts(boxes: np.ndarray, qbar: np.ndarray, chunk: int = 128) -> np.ndarray:
    """Half-open boxes that meet each half-open query rectangle."""
    out = np.empty(len(qbar), dtype=np.int64)
    for s in range(0, len(qbar), chunk):
        q = qbar[s:s + chunk]
        m = ((boxes[None, :, 0] < q[:, None, 2]) & (q[:, None, 0] < boxes[None, :, 2])
             & (boxes[None, :, 1] < q[:, None, 3]) & (q[:, None, 1] < boxes[None, :, 3]))
        out[s:s + chunk] = m.sum(axis=1)
    return out


def cell_boxes(cx: np.ndarray, cy: np.ndarray, starts: np.ndarray) -> np.ndarray:
    return np.stack([np.minimum.reduceat(cx, starts), np.minimum.reduceat(cy, starts),
                     np.maximum.reduceat(cx, starts) + 1, np.maximum.reduceat(cy, starts) + 1], axis=1)


# ---------------------------------------------------------------------------
# Score_l from a sparse block histogram (the selection algorithm of Section 5)


def _sparse_count(code: np.ndarray, buckets: int) -> Tuple[np.ndarray, np.ndarray]:
    if buckets <= 1 << 24:
        cnt = np.bincount(code, minlength=buckets)
        nz = np.flatnonzero(cnt)
        return nz, cnt[nz]
    return np.unique(code, return_counts=True)


def square_histogram(cx, cy, bits: int, level: int) -> Tuple[np.ndarray, np.ndarray]:
    """Nonempty depth-level dyadic squares (shared by ZC and HC) and their counts."""
    s = bits - level
    return _sparse_count(((cx >> s) << level) | (cy >> s), 1 << (2 * level))


def lex_histogram(cx, cy, bits: int, level: int) -> Tuple[np.ndarray, np.ndarray]:
    """Nonempty depth-level LEX blocks (column segments or bands of columns)."""
    s2 = 2 * (bits - level)
    code = (cx >> (s2 - bits)) if s2 >= bits else ((cx << (bits - s2)) | (cy >> s2))
    return _sparse_count(code, 1 << (2 * level))


def blocks_in_key_order(curve: str, bits: int, level: int, nz: np.ndarray, cnt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Rectangles and counts of the nonempty depth-level blocks of a curve, in key order."""
    n = 1 << bits
    if curve == "LEX":
        s2 = 2 * (bits - level)
        lo, hi = nz << s2, ((nz + 1) << s2) - 1
        return np.stack([lo // n, lo % n, hi // n + 1, hi % n + 1], axis=1), cnt
    s = bits - level
    bx, by = nz >> level, nz & ((1 << level) - 1)
    order = np.argsort(curve_keys(level, curve, bx, by), kind="stable")
    bx, by = bx[order], by[order]
    return np.stack([bx << s, by << s, (bx + 1) << s, (by + 1) << s], axis=1), cnt[order]


def unit_block_boxes(rects: np.ndarray, counts: np.ndarray, n_rows: int, kappa: int) -> np.ndarray:
    """Block box of every unit of kappa consecutive rows (Theorem B), from block counts only."""
    ends = np.cumsum(counts)
    if int(ends[-1]) != n_rows:
        raise AssertionError("block counts do not cover the run")
    first, last = (ends - counts) // kappa, (ends - 1) // kappa
    reps = last - first + 1
    total = int(reps.sum())
    blk = np.repeat(np.arange(len(counts)), reps)
    unit = np.repeat(first, reps) + (np.arange(total) - np.repeat(np.cumsum(reps) - reps, reps))
    cut = np.flatnonzero(np.r_[True, unit[1:] != unit[:-1]])
    n_units = -(-n_rows // kappa)
    if len(cut) != n_units or not np.array_equal(unit[cut], np.arange(n_units)):
        raise AssertionError("unit/block expansion is not contiguous")
    r = rects[blk]
    return np.stack([np.minimum.reduceat(r[:, 0], cut), np.minimum.reduceat(r[:, 1], cut),
                     np.maximum.reduceat(r[:, 2], cut), np.maximum.reduceat(r[:, 3], cut)], axis=1)


# ---------------------------------------------------------------------------
# Certificate terms (Theorem R), the local-cost estimate S_A, and X


class ExactCounter:
    """Exact keyed-row counts K_R of cell rectangles: prefix sums over a
    2^level grid for the aligned core; for the fringe (fewer than 2^(p-level)
    columns or rows per strip), binary search in the sorted keys x*N+y and y*N+x."""

    def __init__(self, cx: np.ndarray, cy: np.ndarray, bits: int, level: int = 12):
        level = min(level, bits)
        self.bits, self.shift = bits, bits - level
        self.prefix = prefix_counts(cx, cy, level, bits)
        if self.shift:
            self.kxy = np.sort(cx * (1 << bits) + cy)
            self.kyx = np.sort(cy * (1 << bits) + cx)

    def _core(self, x1, y1, x2, y2) -> int:
        s, p = self.shift, self.prefix
        a, b, c, d = x1 >> s, y1 >> s, x2 >> s, y2 >> s
        return int(p[c, d] - p[a, d] - p[c, b] + p[a, b])

    def _strip(self, keys: np.ndarray, a1, a2, b1, b2) -> int:
        """Rows with primary coordinate in [a1, a2) and secondary in [b1, b2)."""
        if a1 >= a2 or b1 >= b2:
            return 0
        base = np.arange(a1, a2, dtype=np.int64) << self.bits
        return int((np.searchsorted(keys, base + b2) - np.searchsorted(keys, base + b1)).sum())

    def count(self, rect: Tuple[int, int, int, int]) -> int:
        x1, y1, x2, y2 = (int(t) for t in rect)
        if not self.shift:
            return self._core(x1, y1, x2, y2)
        m = 1 << self.shift
        X1, X2, Y1, Y2 = -(-x1 // m) * m, (x2 // m) * m, -(-y1 // m) * m, (y2 // m) * m
        if X1 >= X2:
            return self._strip(self.kxy, x1, x2, y1, y2)
        if Y1 >= Y2:
            return self._strip(self.kyx, y1, y2, x1, x2)
        return (self._core(X1, Y1, X2, Y2)
                + self._strip(self.kxy, x1, X1, y1, y2) + self._strip(self.kxy, X2, x2, y1, y2)
                + self._strip(self.kyx, y1, Y1, X1, X2) + self._strip(self.kyx, Y2, y2, X1, X2))


def family_terms(bits: int, curve: str, qbar: np.ndarray, counter) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray]:
    """Per query: rectangles and (K_R, C_L, E_pi, T_pi) of the rounding family, and X(Qbar)."""
    n = 1 << bits
    end = (n - 1, 0) if curve == "HC" else (n - 1, n - 1)
    rects, terms, xs = [], [], np.empty(len(qbar), dtype=np.int64)
    for i, q in enumerate(qbar):
        q = tuple(int(t) for t in q)
        rs, rows = [], []
        for _, _, rect, _ in rounding_family(bits, curve, q):
            cl, cuts, crossings = rect_costs(bits, curve, rect)
            rs.append(rect)
            rows.append((counter(rect), cl, cuts, crossings))
        rects.append(np.asarray(rs, dtype=np.int64))
        terms.append(np.asarray(rows, dtype=np.int64))
        inside = sum(q[0] <= x < q[2] and q[1] <= y < q[3] for x, y in ((0, 0), end))
        xs[i] = 2 * rect_costs(bits, curve, q)[0] - inside
    return rects, terms, xs


def certificate_values(terms: List[np.ndarray], counts: List[np.ndarray] | None, units: int, kappa: int) -> Tuple[np.ndarray, np.ndarray]:
    """U_t (Theorem thm:retention) and S_A for each query; counts overrides the stored K_R."""
    ut, sa = np.empty(len(terms)), np.empty(len(terms))
    for i, a in enumerate(terms):
        k = a[:, 0] if counts is None else counts[i]
        cl, cuts, crossings = a[:, 1], a[:, 2], a[:, 3]
        full = int((-(-k // kappa) + crossings).min())
        local = int((k // kappa + 2 * cl + cuts).min())
        ut[i] = min(units, full, local)
        sa[i] = float(np.minimum(k, k / kappa + cl).min())
    return ut, sa


# ---------------------------------------------------------------------------
# Simulation


def simulate(name: str, kappas: Sequence[int], levels: Sequence[int], rates: Sequence[float],
             seeds: Sequence[int], out_root: Path, certificates: bool = True) -> Path:
    t_start = now()
    spec, u, v, cx, cy, _ = load(name)
    bits, n = spec.bits, len(u)
    nyc = spec.dataset == "nyc"
    queries = make_queries(spec, u, v)
    q = query_arrays(queries, nyc)
    nq, nc = len(queries), len(CURVES)
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {}
    timing: Dict[str, float] = {}
    entries: Dict[str, int] = {}
    validation: List[str] = []
    print(f"[{name}] {n} rows, p={bits}, {nq} queries", flush=True)

    # Exact retention of the sorted layouts (and of INGEST order) for each RG size.
    for k in kappas:
        arrays[f"actual_k{k}"] = np.zeros((nq, nc), dtype=np.int64)
        arrays[f"acell_k{k}"] = np.zeros((nq, nc), dtype=np.int64)
    for ci, c in enumerate(CURVES):
        t0 = now(); keys = keys_for(bits, c, cx, cy); t1 = now()
        order = np.argsort(keys, kind="stable"); t2 = now()
        timing[f"full_keys_{c}_s"], timing[f"full_sort_{c}_s"] = t1 - t0, t2 - t1
        su, sv, scx, scy = u[order], v[order], cx[order], cy[order]
        for k in kappas:
            starts = np.arange(0, n, k)
            lo_u, hi_u = unit_stats(su, starts)
            lo_v, hi_v = unit_stats(sv, starts)
            arrays[f"actual_k{k}"][:, ci] = retained_counts(lo_u, hi_u, lo_v, hi_v, q)
            arrays[f"acell_k{k}"][:, ci] = meet_counts(cell_boxes(scx, scy, starts), q["qbar"])
        # The sparse block boxes equal boxes_from_counts (dense histogram of key prefixes).
        for lv in (6, 8):
            kk = 16384
            spans = [(int(s), int(min(n, s + kk))) for s in range(0, n, kk)]
            dense = boxes_from_counts(block_rects(bits, c, lv), np.bincount(keys >> (2 * (bits - lv)), minlength=1 << (2 * lv)), spans)
            nz, cnt = (lex_histogram if c == "LEX" else square_histogram)(cx, cy, bits, lv)
            rects, counts = blocks_in_key_order(c, bits, lv, nz, cnt)
            if not np.array_equal(dense, unit_block_boxes(rects, counts, n, kk)):
                raise AssertionError(f"sparse block boxes differ from boxes_from_counts: {c} l={lv}")
        validation.append(f"{c}: sparse block boxes == boxes_from_counts at l=6,8 (kappa=16384)")
        del keys, order, su, sv, scx, scy
        print(f"  {c}: exact retention done ({now() - t_start:.0f}s)", flush=True)

    # Score_l from sparse histograms; timed as the selection procedure runs it.
    for lv in levels:
        t0 = now(); sq = square_histogram(cx, cy, bits, lv); timing[f"hist_square_l{lv}_s"] = now() - t0
        t0 = now(); lx = lex_histogram(cx, cy, bits, lv); timing[f"hist_lex_l{lv}_s"] = now() - t0
        entries[f"square_l{lv}"], entries[f"lex_l{lv}"] = int(len(sq[0])), int(len(lx[0]))
        for ci, c in enumerate(CURVES):
            t0 = now(); rects, counts = blocks_in_key_order(c, bits, lv, *(lx if c == "LEX" else sq))
            timing[f"blocks_{c}_l{lv}_s"] = now() - t0
            for k in kappas:
                t0 = now(); boxes = unit_block_boxes(rects, counts, n, k); timing[f"boxes_{c}_l{lv}_k{k}_s"] = now() - t0
                t0 = now(); vals = meet_counts(boxes, q["qbar"]); timing[f"score_{c}_l{lv}_k{k}_s"] = now() - t0
                arrays.setdefault(f"score_l{lv}_k{k}", np.zeros((nq, nc), dtype=np.int64))[:, ci] = vals
    print(f"  Score_l done ({now() - t_start:.0f}s)", flush=True)

    # Samples: the writer simulated on a uniform row sample (virtual RGs).
    for rate in rates:
        for seed in seeds:
            t0 = now()
            idx = np.sort(np.random.default_rng(seed).choice(n, size=int(round(rate * n)), replace=False))
            timing[f"sample_draw_r{rate}_s{seed}_s"] = now() - t0
            m = len(idx)
            for ci, c in enumerate(CURVES):
                t0 = now()
                ks = keys_for(bits, c, cx[idx], cy[idx])
                o = np.argsort(ks, kind="stable")
                su, sv = u[idx][o], v[idx][o]
                timing[f"sample_sort_{c}_r{rate}_s{seed}_s"] = now() - t0
                for k in kappas:
                    units = -(-n // k)
                    vst = np.unique(np.minimum(m - 1, np.round(np.arange(units) * k * rate).astype(np.int64)))
                    lo_u, hi_u = unit_stats(su, vst)
                    lo_v, hi_v = unit_stats(sv, vst)
                    arrays.setdefault(f"sample_r{rate}_s{seed}_k{k}", np.zeros((nq, nc), dtype=np.int64))[:, ci] = \
                        retained_counts(lo_u, hi_u, lo_v, hi_v, q)
    print(f"  samples done ({now() - t_start:.0f}s)", flush=True)

    # Certificates U_t, the estimate S_A, and crossings X.
    if certificates:
        t0 = now(); counter = ExactCounter(cx, cy, bits); timing["counter_build_s"] = now() - t0
        rng = np.random.default_rng(5)
        for _ in range(40):  # exact counts against a full scan
            x1, x2 = sorted(int(t) for t in rng.integers(0, 1 << bits, 2)); y1, y2 = sorted(int(t) for t in rng.integers(0, 1 << bits, 2))
            x2, y2 = max(x2, x1 + 1), max(y2, y1 + 1)
            ref = int(np.count_nonzero((cx >= x1) & (cx < x2) & (cy >= y1) & (cy < y2)))
            if counter.count((x1, y1, x2, y2)) != ref:
                raise AssertionError("ExactCounter mismatch")
        validation.append("ExactCounter == full scan on 40 random rectangles")
        arrays["x"] = np.zeros((nq, nc), dtype=np.int64)
        fam: Dict[str, Any] = {}
        for ci, c in enumerate(CURVES):
            t0 = now()
            rects, terms, xs = family_terms(bits, c, q["qbar"], counter.count)
            timing[f"family_{c}_s"] = now() - t0
            arrays["x"][:, ci] = xs
            fam[c] = (rects, terms)
            for k in kappas:
                ut, sa = certificate_values(terms, None, -(-n // k), k)
                arrays.setdefault(f"ut_k{k}", np.zeros((nq, nc)))[:, ci] = ut
                arrays.setdefault(f"sa_k{k}", np.zeros((nq, nc)))[:, ci] = sa
            print(f"  {c}: certificates done ({now() - t_start:.0f}s)", flush=True)
        # Keep the family (rectangles and cost terms) for the runs experiment.
        for c in CURVES:
            rects, terms = fam[c]
            sizes = np.asarray([len(r) for r in rects])
            arrays[f"fam_size_{c}"] = sizes
            arrays[f"fam_rect_{c}"] = np.concatenate(rects)
            arrays[f"fam_terms_{c}"] = np.concatenate(terms)

    meta = np.asarray([[qq["aspect_index"], qq["area_index"], qq["kind_index"], int(qq["split"] == "heldout")] for qq in queries], dtype=np.int64)
    arrays["meta"] = meta
    np.savez_compressed(out_dir / "sim.npz", **arrays)
    with (out_dir / "queries.csv").open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(queries[0]))
        w.writeheader(); w.writerows(queries)
    info = {"dataset": name, "rows": n, "bits": bits, "queries": nq, "kappas": list(kappas), "levels": list(levels),
            "rates": list(rates), "seeds": list(seeds), "aspects": list(ASPECT_LABELS), "areas": list(AREAS),
            "kinds": list(KINDS), "per_stratum": PER_STRATUM, "entries": entries, "timing": timing,
            "validation": validation, "wall_s": now() - t_start}
    (out_dir / "sim_info.json").write_text(json.dumps(info, indent=1))
    print(f"[{name}] wrote {out_dir} ({now() - t_start:.0f}s)", flush=True)
    return out_dir


# ---------------------------------------------------------------------------
# Analysis


def tie_aware(sel: np.ndarray, act: np.ndarray) -> Tuple[float, float]:
    """Expected hit and relative regret of picking argmin(sel), ties broken uniformly."""
    picks = np.flatnonzero(sel <= sel.min() + 1e-9 * max(1.0, abs(float(sel.min()))))
    best = act.min()
    regrets = (act[picks] / best - 1) if best > 0 else np.zeros(len(picks))
    hits = act[picks] <= best + 1e-9 * max(1.0, abs(float(best)))
    return float(hits.mean()), float(regrets.mean())


def selector_matrices(z: Any, info: Dict[str, Any], k: int) -> Dict[str, List[np.ndarray]]:
    sels: Dict[str, List[np.ndarray]] = {}
    for lv in info["levels"]:
        sels[f"score_l{lv}"] = [z[f"score_l{lv}_k{k}"].astype(float)]
    if f"ut_k{k}" in z:
        sels["ut"] = [z[f"ut_k{k}"]]
        sels["sa"] = [z[f"sa_k{k}"]]
        sels["x"] = [z["x"].astype(float)]
    for rate in info["rates"]:
        sels[f"sample_{rate}"] = [z[f"sample_r{rate}_s{s}_k{k}"].astype(float) for s in info["seeds"]]
    sels["oracle"] = [z[f"actual_k{k}"].astype(float)]
    for ci, c in enumerate(CURVES):
        fixed = np.full((len(z["meta"]), len(CURVES)), 1.0)
        fixed[:, ci] = 0.0
        sels[f"fixed_{LAYOUT[c]}"] = [fixed]
    return sels


def evaluate_weights(sels, actual, wc, wh) -> Dict[str, Tuple[float, float]]:
    act = wh @ actual
    out = {}
    for name, mats in sels.items():
        hs, rs = zip(*(tie_aware(wc @ m, act) for m in mats))
        out[name] = (float(np.mean(hs)), float(np.mean(rs)))
    return out


def analyze(name: str, out_root: Path, mixes: int = MIXES) -> Dict[str, Any]:
    out_dir = out_root / name
    info = json.loads((out_dir / "sim_info.json").read_text())
    z = dict(np.load(out_dir / "sim.npz"))
    meta = z["meta"]
    aspect, area, kind, held = meta[:, 0], meta[:, 1], meta[:, 2], meta[:, 3] == 1
    stratum = aspect * 100 + area * 10 + kind
    uk, kidx = np.unique(stratum, return_inverse=True)
    ccnt = np.bincount(kidx[~held], minlength=len(uk)).astype(float)
    hcnt = np.bincount(kidx[held], minlength=len(uk)).astype(float)
    report: Dict[str, Any] = {"dataset": name, "rows": info["rows"], "bits": info["bits"], "kappas": info["kappas"],
                              "violations": {}, "per_aspect": {}, "per_cell": {}, "mixes": {}, "uniform_mix": {},
                              "sample_undercount": {}, "totals": {}}
    viol = report["violations"]
    for k in info["kappas"]:
        actual = z[f"actual_k{k}"].astype(float)
        acell = z[f"acell_k{k}"]
        viol[f"lemma_sql_sound_k{k}"] = int((z[f"actual_k{k}"] > acell).sum())
        for lv in info["levels"]:
            viol[f"score_l{lv}_k{k}"] = int((z[f"score_l{lv}_k{k}"] < acell).sum())
            if lv < max(info["levels"]):
                nxt = info["levels"][info["levels"].index(lv) + 1]
                viol[f"monotone_l{lv}_k{k}"] = int((z[f"score_l{nxt}_k{k}"] > z[f"score_l{lv}_k{k}"]).sum())
        if info["bits"] in info["levels"]:
            viol[f"score_lp_equals_acell_k{k}"] = int((z[f"score_l{info['bits']}_k{k}"] != acell).sum())
        if f"ut_k{k}" in z:
            viol[f"ut_k{k}"] = int((z[f"ut_k{k}"] < acell).sum())
        under = {}
        for rate in info["rates"]:
            under[str(rate)] = float(np.mean([(z[f"sample_r{rate}_s{s}_k{k}"] < z[f"actual_k{k}"]).mean() for s in info["seeds"]]))
        report["sample_undercount"][str(k)] = under
        report["totals"][str(k)] = {LAYOUT[c]: float(actual[held, ci].sum()) for ci, c in enumerate(CURVES)}
        sels = selector_matrices(z, info, k)
        # Per aspect (equal weight per area/kind stratum) and per aspect x area cell.
        pa = {}
        for a in range(len(info["aspects"])):
            w = (aspect == a).astype(float)
            wc = np.where(~held, w / ccnt[kidx], 0.0)
            wh = np.where(held, w / hcnt[kidx], 0.0)
            tot = wh @ actual
            order = np.argsort(tot)
            ev = evaluate_weights(sels, actual, wc, wh)
            pa[info["aspects"][a]] = {"winner": LAYOUT[CURVES[order[0]]], "margin": float(tot[order[1]] / tot[order[0]] - 1),
                                      "totals": {LAYOUT[c]: float(tot[ci]) for ci, c in enumerate(CURVES)},
                                      "selectors": {s: {"hit": h, "regret": r} for s, (h, r) in ev.items()}}
            for b in range(len(AREAS)):
                w2 = ((aspect == a) & (area == b)).astype(float)
                wh2 = np.where(held, w2 / hcnt[kidx], 0.0)
                tot2 = wh2 @ actual
                o2 = np.argsort(tot2)
                report["per_cell"][f"{k}|{info['aspects'][a]}|{b}"] = {"winner": LAYOUT[CURVES[o2[0]]],
                                                                       "margin": float(tot2[o2[1]] / max(tot2[o2[0]], 1e-12) - 1)}
        report["per_aspect"][str(k)] = pa
        wc = np.where(~held, 1.0 / ccnt[kidx], 0.0)
        wh = np.where(held, 1.0 / hcnt[kidx], 0.0)
        report["uniform_mix"][str(k)] = {s: {"hit": h, "regret": r} for s, (h, r) in evaluate_weights(sels, actual, wc, wh).items()}
        # Random workload mixes.
        rng = np.random.default_rng(7)
        acc = {s: ([], []) for s in sels}
        winners = []
        for _ in range(mixes):
            w = rng.dirichlet(np.full(len(uk), MIX_ALPHA))
            wc = np.where(~held, w[kidx] / ccnt[kidx], 0.0)
            wh = np.where(held, w[kidx] / hcnt[kidx], 0.0)
            winners.append(int(np.argmin(wh @ actual)))
            for s, (h, r) in evaluate_weights(sels, actual, wc, wh).items():
                acc[s][0].append(h); acc[s][1].append(r)
        report["mixes"][str(k)] = {"winner_share": {LAYOUT[c]: float(np.mean(np.asarray(winners) == ci)) for ci, c in enumerate(CURVES)},
                                   "selectors": {s: {"hit": float(np.mean(h)), "regret_mean": float(np.mean(r)),
                                                     "regret_p95": float(np.quantile(r, 0.95)), "regret_max": float(np.max(r))}
                                                 for s, (h, r) in acc.items()}}
    report["entries"] = info["entries"]
    report["timing"] = info["timing"]
    (out_dir / "analysis.json").write_text(json.dumps(report, indent=1))
    write_text_report(out_dir, info, report)
    return report


def write_text_report(out_dir: Path, info: Dict[str, Any], rep: Dict[str, Any]) -> None:
    lines = [f"# {info['dataset']}: {info['rows']} rows, p={info['bits']}, {info['queries']} queries"]
    bad = {k: v for k, v in rep["violations"].items() if v and not k.startswith("score_lp_equals")}
    lines.append(f"bound violations: {bad if bad else 'none'}; Score_p != A_t: "
                 f"{ {k: v for k, v in rep['violations'].items() if k.startswith('score_lp_equals')} }")
    lines.append("entries: " + json.dumps(info["entries"]))
    for k in info["kappas"]:
        lines.append(f"\n## kappa={k}: held-out totals {rep['totals'][str(k)]}")
        lines.append("aspect  winner(margin)   " + "  ".join(f"{s}" for s in ("score_l10", f"score_l{max(info['levels'])}", "ut", "sa", "x", "sample_0.01")))
        for a, rec in rep["per_aspect"][str(k)].items():
            sel = rec["selectors"]
            cells = []
            for s in ("score_l10", f"score_l{max(info['levels'])}", "ut", "sa", "x", "sample_0.01"):
                if s in sel:
                    cells.append(f"{100 * sel[s]['regret']:6.1f}%")
            lines.append(f"{a:>5}  {rec['winner']:>7}({100 * rec['margin']:5.1f}%)  " + "  ".join(cells))
        mx = rep["mixes"][str(k)]
        lines.append(f"mixes: winners {mx['winner_share']}")
        for s, r in mx["selectors"].items():
            lines.append(f"  {s:>14}: hit {100 * r['hit']:5.1f}%  mean {100 * r['regret_mean']:6.2f}%  p95 {100 * r['regret_p95']:6.2f}%  max {100 * r['regret_max']:6.1f}%")
        lines.append(f"sample under-count share: {rep['sample_undercount'][str(k)]}")
    (out_dir / "report.txt").write_text("\n".join(lines))
    print("\n".join(lines))


# ---------------------------------------------------------------------------
# Appends: one sorted run per ingestion batch


def run_ids(name: str, extra: Dict[str, Any], u: np.ndarray) -> np.ndarray:
    """NYC: pickup day (31 daily batches); TPC-H: ship month (one batch per month)."""
    if name == "nyc":
        import pyarrow.compute as pc
        day = pc.utf8_slice_codeunits(extra["Trip_Pickup_DateTime"], 0, 10)
        _, ids = np.unique(day.to_numpy(zero_copy_only=False).astype(str), return_inverse=True)
        return ids.astype(np.int64)
    months = u.astype("datetime64[D]").astype("datetime64[M]").astype(np.int64)
    return months - months.min()


def runs(name: str, out_root: Path, levels: Sequence[int], rates: Sequence[float] = (0.01,)) -> Path:
    """Retention, Score_l, U_t, S_A, and sample estimates when every batch is
    sorted and cut on its own; all of them add over runs (Section 5)."""
    t_start = now()
    extra_cols = ["Trip_Pickup_DateTime"] if name == "nyc" else []
    spec, u, v, cx, cy, extra = load(name, extra_cols)
    bits, n, nyc = spec.bits, len(u), spec.dataset == "nyc"
    base = out_root / name
    info0 = json.loads((base / "sim_info.json").read_text())
    z0 = np.load(base / "sim.npz")
    with (base / "queries.csv").open(newline="") as handle:
        queries = list(csv.DictReader(handle))
    conv = float if nyc else int
    for qq in queries:
        for c in ("u_lo", "u_hi", "v_lo", "v_hi"):
            qq[c] = conv(qq[c])
        for c in ("qbar_x1", "qbar_y1", "qbar_x2", "qbar_y2"):
            qq[c] = int(qq[c])
    q = query_arrays(queries, nyc)
    kappas = info0["kappas"]
    nq, nc = len(queries), len(CURVES)
    fam = {}
    for c in CURVES:
        sizes = z0[f"fam_size_{c}"]
        fam[c] = (np.split(z0[f"fam_rect_{c}"], np.cumsum(sizes)[:-1]), np.split(z0[f"fam_terms_{c}"], np.cumsum(sizes)[:-1]))
    rid = run_ids(name, extra, u)
    order_runs = np.argsort(rid, kind="stable")
    bounds = np.flatnonzero(np.r_[True, rid[order_runs][1:] != rid[order_runs][:-1], True])
    arrays: Dict[str, np.ndarray] = {}

    def acc(key: str, ci: int, vals: np.ndarray) -> None:
        arrays.setdefault(key, np.zeros((nq, nc)))[:, ci] += vals

    sizes_run = []
    for r in range(len(bounds) - 1):
        idx = order_runs[bounds[r]:bounds[r + 1]]
        m = len(idx)
        sizes_run.append(m)
        ru, rv, rcx, rcy = u[idx], v[idx], cx[idx], cy[idx]
        counter = ExactCounter(rcx, rcy, bits)
        for ci, c in enumerate(CURVES):
            o = np.argsort(keys_for(bits, c, rcx, rcy), kind="stable")
            su, sv, scx, scy = ru[o], rv[o], rcx[o], rcy[o]
            rects, terms = fam[c]
            counts = [np.asarray([counter.count(tuple(rr)) for rr in rs], dtype=np.int64) for rs in rects]
            for k in kappas:
                starts = np.arange(0, m, k)
                acc(f"actual_k{k}", ci, retained_counts(*unit_stats(su, starts), *unit_stats(sv, starts), q))
                acc(f"acell_k{k}", ci, meet_counts(cell_boxes(scx, scy, starts), q["qbar"]))
                ut, sa = certificate_values(terms, counts, -(-m // k), k)
                acc(f"ut_k{k}", ci, ut)
                acc(f"sa_k{k}", ci, sa)
            for lv in levels:
                nz, cnt = (lex_histogram if c == "LEX" else square_histogram)(rcx, rcy, bits, lv)
                br, bc = blocks_in_key_order(c, bits, lv, nz, cnt)
                for k in kappas:
                    acc(f"score_l{lv}_k{k}", ci, meet_counts(unit_block_boxes(br, bc, m, k), q["qbar"]))
            for rate in rates:
                for seed in SEEDS:
                    rng = np.random.default_rng(seed * 1000 + r)
                    pick = np.sort(rng.choice(m, size=max(1, int(round(rate * m))), replace=False))
                    os_ = np.argsort(keys_for(bits, c, rcx[pick], rcy[pick]), kind="stable")
                    pu, pv = ru[pick][os_], rv[pick][os_]
                    for k in kappas:
                        vst = np.unique(np.minimum(len(pick) - 1, np.round(np.arange(-(-m // k)) * k * rate).astype(np.int64)))
                        acc(f"sample_r{rate}_s{seed}_k{k}", ci, retained_counts(*unit_stats(pu, vst), *unit_stats(pv, vst), q))
        print(f"  run {r + 1}/{len(bounds) - 1}: {m} rows ({now() - t_start:.0f}s)", flush=True)
    arrays["x"] = z0["x"].astype(float)
    arrays["meta"] = z0["meta"]
    out_dir = out_root / f"{name}_runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "sim.npz", **arrays)
    info = {**info0, "dataset": f"{name}_runs", "levels": list(levels), "rates": list(rates), "seeds": list(SEEDS),
            "runs": len(sizes_run), "run_rows_min": int(min(sizes_run)), "run_rows_max": int(max(sizes_run)),
            "run_key": "pickup day" if nyc else "ship month", "timing": {}, "validation": [], "wall_s": now() - t_start}
    (out_dir / "sim_info.json").write_text(json.dumps(info, indent=1))
    print(f"[{name}_runs] {len(sizes_run)} runs ({min(sizes_run)}..{max(sizes_run)} rows), wrote {out_dir} ({now() - t_start:.0f}s)", flush=True)
    return out_dir


# ---------------------------------------------------------------------------
# Confirmation on written Parquet files


def chunk_ranges(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Byte ranges [start, end) of all column chunks in a file, sorted, with their row group."""
    md = pq.ParquetFile(path).metadata
    rows = []
    for i in range(md.num_row_groups):
        g = md.row_group(i)
        for j in range(g.num_columns):
            c = g.column(j)
            s = c.dictionary_page_offset if c.has_dictionary_page and c.dictionary_page_offset else c.data_page_offset
            rows.append((int(s), int(s + c.total_compressed_size), i))
    rows.sort()
    a = np.asarray(rows, dtype=np.int64)
    if np.any(a[1:, 0] < a[:-1, 1]):
        raise AssertionError(f"overlapping column chunks in {path}")
    return a[:, 0], a[:, 1], a[:, 2]


def touched_row_groups(events: List[Dict[str, Any]], ranges: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> set:
    """(file, row group) pairs with at least one column-chunk byte in a traced read."""
    out = set()
    for e in events:
        st, en, rg = ranges[e["file"]]
        a, b = e["offset"], e["offset"] + e["returned"]
        for i in range(int(np.searchsorted(en, a, side="right")), int(np.searchsorted(st, b, side="left"))):
            out.add((e["file"], int(rg[i])))
    return out


def pyarrow_row_groups(fragments, expr) -> int:
    return sum(len(f.split_by_row_group(expr)) for f in fragments)


def confirm(name: str, kappa: int, aspects: Sequence[str], per: int, out_root: Path, file_rows: int | None = None,
            sim_root: Path = OUT) -> Dict[str, Any]:
    import pyarrow as pa
    import pyarrow.dataset as ds
    from examples.parquet_range_layout.demo import TraceFS
    from tools.eval_parquet_layouts import (Physical, check_result, connect, inspect_layout, layout_order,
                                            metadata_metrics, parquet_footer_start, query_sql, ref_mask,
                                            rowid_checksum, write_layout)
    t_start = now()
    prepared, run = DATASETS[name]
    spec = DatasetSpec(**json.loads((HARNESS / run / "dataset.json").read_text()))
    nyc, bits = spec.dataset == "nyc", spec.bits
    table = pq.read_table(HARNESS / "data" / prepared)
    rowid = table["__rowid"].to_numpy()
    cx = table["__cell_u"].to_numpy().astype(np.int64)
    cy = table["__cell_v"].to_numpy().astype(np.int64)
    if nyc:
        u = table[spec.u_col].to_numpy().astype(np.float64)
        v = table[spec.v_col].to_numpy().astype(np.float64)
    else:
        u = date32_to_days(table[spec.u_col]).astype(np.int64)
        v = date32_to_days(table[spec.v_col]).astype(np.int64)
    z = np.load(sim_root / name / "sim.npz")
    sim = z[f"actual_k{kappa}"]
    with (sim_root / name / "queries.csv").open(newline="") as handle:
        allq = list(csv.DictReader(handle))
    conv = float if nyc else int
    chosen, taken = [], {}
    for i, qq in enumerate(allq):
        key = (qq["aspect"], qq["area_index"], qq["kind"])
        if qq["split"] != "heldout" or qq["aspect"] not in aspects or taken.get(key, 0) >= per:
            continue
        taken[key] = taken.get(key, 0) + 1
        for c in ("u_lo", "u_hi", "v_lo", "v_hi"):
            qq[c] = conv(qq[c])
        qq["index"] = i
        chosen.append(qq)
    reuse = kappa == 16384 and file_rows is None
    physical = Physical(file_rows or (262144 if reuse else 16 * kappa), kappa, 1024)
    out_dir = out_root / name / f"confirm_k{kappa}"
    out_dir.mkdir(parents=True, exist_ok=True)
    lit = (lambda x: pa.scalar(float(x), pa.float64())) if nyc else (lambda d: pa.scalar(int(d), pa.int32()).cast(pa.date32()))
    expected = {}
    for qq in chosen:
        mask = ref_mask(qq, u, v)
        expected[qq["query_id"]] = (int(mask.sum()), rowid_checksum(rowid[mask]))
    rows, notes = [], {"physical": {"file_rows": physical.file_rows, "row_group_rows": kappa, "page_rows": 1024},
                       "reused_harness_files": reuse}
    for ci, c in enumerate(CURVES):
        layout = LAYOUT[c]
        order = layout_order(layout, cx, cy, rowid, bits)
        if reuse:
            pdir = HARNESS / run / "parquet" / layout
        else:
            pdir = out_dir / "parquet" / layout
            t0 = now(); write_layout(table, layout, order, physical, pdir); notes[f"write_{layout}_s"] = now() - t0
        paths = sorted(pdir.glob("part-*.parquet"))
        inv = inspect_layout(paths, physical, spec.u_col, spec.v_col, (cx[order], cy[order]), (u[order], v[order]),
                             rowid[order], table.schema.names)
        if reuse:
            old = json.loads((HARNESS / run / "layout_inventory.json").read_text())["layouts"][layout]
            notes[f"{layout}_sha256_matches_harness"] = [f["sha256"] for f in inv["files"]] == [f["sha256"] for f in old["inventory"]["files"]] \
                if "inventory" in old else [f["sha256"] for f in inv["files"]] == [f["sha256"] for f in old["files"]]
        ranges = {p.name: chunk_ranges(p) for p in paths}
        footers = {p.name: parquet_footer_start(p) for p in paths}
        fragments = list(ds.dataset([str(p) for p in paths], format="parquet").get_fragments())
        for qq in chosen:
            meta = metadata_metrics(inv, qq)
            retained = {(f["file"], g["file_row_group_index"]) for f in inv["files"] for g in f["row_groups"]
                        if g["u_min"] < qq["u_hi"] and g["u_max"] >= qq["u_lo"] and g["v_min"] < qq["v_hi"] and g["v_max"] >= qq["v_lo"]}
            fs = TraceFS({p.name: p for p in paths})
            con = connect()
            try:
                con.register_filesystem(fs)
                fs.phase = "query"
                t0 = now()
                result = con.execute(query_sql(paths, qq, spec, trace=True)).fetch_arrow_table()
                elapsed = now() - t0
            finally:
                con.close()
            check_result(result, *expected[qq["query_id"]])
            plain = []
            con = connect()
            try:
                sql = query_sql(paths, qq, spec, trace=False)
                for _ in range(3):
                    t0 = now(); con.execute(sql).fetch_arrow_table(); plain.append(now() - t0)
            finally:
                con.close()
            events = [e for e in fs.events if e["phase"] == "query"]
            body = sum(max(0, min(e["offset"] + e["returned"], footers[e["file"]]) - max(4, e["offset"])) for e in events)
            touched = touched_row_groups(events, ranges)
            expr = ((ds.field(spec.u_col) >= lit(qq["u_lo"])) & (ds.field(spec.u_col) < lit(qq["u_hi"]))
                    & (ds.field(spec.v_col) >= lit(qq["v_lo"])) & (ds.field(spec.v_col) < lit(qq["v_hi"])))
            rows.append({"layout": layout, "query_id": qq["query_id"], "aspect": qq["aspect"], "area_index": qq["area_index"],
                         "kind": qq["kind"], "result_rows": expected[qq["query_id"]][0],
                         "rgs_footer": meta["rgs_retained"], "rgs_sim": int(sim[qq["index"], ci]),
                         "rgs_pyarrow": pyarrow_row_groups(fragments, expr), "rgs_duckdb_touched": len(touched),
                         "duckdb_touched_not_retained": len(touched - retained),
                         "bytes_retained_rgs": meta["compressed_bytes_retained_rgs"], "duckdb_body_bytes": int(body),
                         "duckdb_traced_ms": 1000 * elapsed, "duckdb_ms": 1000 * float(np.median(plain)),
                         "files_footer": meta["files_retained"], "pages_footer": meta["pages_retained"]})
        print(f"  {layout}: {len(chosen)} queries ({now() - t_start:.0f}s)", flush=True)
    with (out_dir / "per_query.csv").open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    summary: Dict[str, Any] = {"dataset": name, "kappa": kappa, "queries_per_layout": len(chosen), **notes,
                               "checks": {"footer_ne_sim": sum(r["rgs_footer"] != r["rgs_sim"] for r in rows),
                                          "pyarrow_ne_footer": sum(r["rgs_pyarrow"] != r["rgs_footer"] for r in rows),
                                          "duckdb_touched_gt_footer": sum(r["rgs_duckdb_touched"] > r["rgs_footer"] for r in rows),
                                          "duckdb_touched_not_retained": sum(r["duckdb_touched_not_retained"] for r in rows),
                                          "duckdb_body_gt_retained_bytes": sum(r["duckdb_body_bytes"] > r["bytes_retained_rgs"] for r in rows)},
                               "per_aspect": {}}
    for a in aspects:
        sel = [r for r in rows if r["aspect"] == a]
        tot = {m: {LAYOUT[c]: sum(r[m] for r in sel if r["layout"] == LAYOUT[c]) for c in CURVES}
               for m in ("rgs_footer", "rgs_pyarrow", "rgs_duckdb_touched", "duckdb_body_bytes", "bytes_retained_rgs", "duckdb_ms")}
        summary["per_aspect"][a] = {"totals": tot, "winner": {m: min(t, key=t.get) for m, t in tot.items()}}
    summary["wall_s"] = now() - t_start
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("checks", "per_aspect")}, indent=1), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Cross-check against the harness, which wrote and inspected real Parquet files


def validate(name: str, out_root: Path) -> Dict[str, Any]:
    """On the harness's own queries, the global-cut simulation must reproduce the
    files, RGs, and pages that the harness counted from the written footers and
    page indexes (F=262,144, R=16,384, P=1,024 rows), and the Score_l, X, and
    U_t columns that it computed per query."""
    t_start = now()
    spec, u, v, cx, cy, _ = load(name)
    bits, n, nyc = spec.bits, len(u), spec.dataset == "nyc"
    run = HARNESS / DATASETS[name][1]
    conv = float if nyc else int
    with (run / "queries.csv").open(newline="") as handle:
        qs = [{"query_id": r["query_id"], **{c: conv(r[c]) for c in ("u_lo", "u_hi", "v_lo", "v_hi")}} for r in csv.DictReader(handle)]
    for qq in qs:
        qq["qbar_x1"], qq["qbar_y1"], qq["qbar_x2"], qq["qbar_y2"] = qbar_for(qq, spec)
    with (run / "per_query.csv").open(newline="") as handle:
        ref = {(r["layout"], r["query_id"]): r for r in csv.DictReader(handle)}
    q = query_arrays(qs, nyc)
    counter = ExactCounter(cx, cy, bits)
    checks: Dict[str, Any] = {}

    def column(layout: str, col: str) -> np.ndarray:
        return np.asarray([int(float(ref[(layout, qq["query_id"])][col])) for qq in qs])

    for layout in ("INGEST", "LINEAR", "ZORDER", "HILBERT"):
        if not any(key[0] == layout for key in ref):
            continue
        curve = {v_: k_ for k_, v_ in LAYOUT.items()}.get(layout)
        keys = None if curve is None else keys_for(bits, curve, cx, cy)
        order = np.arange(n) if curve is None else np.argsort(keys, kind="stable")
        su, sv = u[order], v[order]
        for col, k in (("files_retained", 262144), ("rgs_retained", 16384), ("pages_retained", 1024)):
            starts = np.arange(0, n, k)
            sim = retained_counts(*unit_stats(su, starts), *unit_stats(sv, starts), q)
            checks[f"{layout}.{col}"] = int((sim != column(layout, col)).sum())
        if curve is None:
            continue
        for lv in (6, 8, 10):
            nz, cnt = (lex_histogram if curve == "LEX" else square_histogram)(cx, cy, bits, lv)
            boxes = unit_block_boxes(*blocks_in_key_order(curve, bits, lv, nz, cnt), n, 16384)
            checks[f"{layout}.score_l{lv}"] = int((meet_counts(boxes, q["qbar"]) != column(layout, f"score_l{lv}")).sum())
        _, terms, xs = family_terms(bits, curve, q["qbar"], counter.count)
        ut, _ = certificate_values(terms, None, -(-n // 16384), 16384)
        checks[f"{layout}.crossing_x"] = int((xs != column(layout, "crossing_x")).sum())
        checks[f"{layout}.theorem_rg_exact"] = int((ut != column(layout, "theorem_rg_exact")).sum())
        del keys, order, su, sv
    checks["queries"] = len(qs)
    checks["wall_s"] = now() - t_start
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "validate_harness.json").write_text(json.dumps(checks, indent=1))
    print(json.dumps(checks), flush=True)
    return checks


# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("datasets", nargs="+", choices=sorted(DATASETS))
    s.add_argument("--kappas", nargs="+", type=int, default=list(KAPPAS))
    s.add_argument("--levels", nargs="+", type=int)
    s.add_argument("--no-certificates", action="store_true")
    s.add_argument("--output", type=Path, default=OUT)
    a = sub.add_parser("analyze")
    a.add_argument("datasets", nargs="+", choices=sorted(DATASETS))
    a.add_argument("--output", type=Path, default=OUT)
    a.add_argument("--mixes", type=int, default=MIXES)
    v = sub.add_parser("validate")
    v.add_argument("datasets", nargs="+", choices=sorted(DATASETS))
    v.add_argument("--output", type=Path, default=OUT)
    r = sub.add_parser("runs")
    r.add_argument("datasets", nargs="+", choices=sorted(DATASETS))
    r.add_argument("--levels", nargs="+", type=int)
    r.add_argument("--output", type=Path, default=OUT)
    c = sub.add_parser("confirm")
    c.add_argument("dataset", choices=sorted(DATASETS))
    c.add_argument("--kappa", type=int, required=True)
    c.add_argument("--aspects", nargs="+", required=True, choices=ASPECT_LABELS)
    c.add_argument("--per", type=int, default=25, help="held-out queries per (aspect, area, kind) stratum")
    c.add_argument("--file-rows", type=int)
    c.add_argument("--output", type=Path, default=OUT)
    args = p.parse_args()
    if args.cmd == "confirm":
        confirm(args.dataset, args.kappa, args.aspects, args.per, args.output, args.file_rows)
    elif args.cmd == "runs":
        for name in args.datasets:
            runs(name, args.output, args.levels or LEVELS[name])
            analyze(f"{name}_runs", args.output)
    elif args.cmd == "validate":
        for name in args.datasets:
            validate(name, args.output)
    elif args.cmd == "simulate":
        for name in args.datasets:
            simulate(name, args.kappas, args.levels or LEVELS[name], RATES, SEEDS, args.output, not args.no_certificates)
            analyze(name, args.output)
    elif args.cmd == "analyze":
        for name in args.datasets:
            analyze(name, args.output, args.mixes)


if __name__ == "__main__":
    main()
