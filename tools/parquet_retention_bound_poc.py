"""Finite checks for retention bounds of SFC-sorted Parquet tables.

Covers docs/parquet-retention-bound.md:
- Lemma S (SQL to grid);
- Lemmas U1-U4 and Theorem R (retention certificate);
- Lemma L (LEX closed forms);
- Lemma B0 and Theorem B (prefix-block box bound);
- Lemma A (random phase);
- the selection procedure.

Synthetic tables exercise duplicate keys, arbitrary tie order, variable unit
sizes, NULL/NaN rows, monotone cell maps, and typed predicates. The Parquet
pilot under parquet_layout_pilot/results/main is only read. Finite checks
test the statements on the enumerated cases; they do not replace the proofs.
"""

import argparse
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from tools.rankspace_square_bound_poc import curve_keys
from tools.rankspace_worstcase_poc import ceil_div, require, write_csv
from tools.sfc_cost_2d import analytical_local_cost, full_cut_budget
from tools.sfc_mbr_partition_poc import safe_partition

CURVES = ("HC", "ZC", "LEX")
PILOT = Path(__file__).resolve().parents[1] / "parquet_layout_pilot" / "results" / "main"
ALL_HALFSPACES = 15


def keys_for(bits, curve, xs, ys):
    """Curve keys of cells; LEX is x-primary (key = x*N + y), as in the pilot."""
    xs = np.asarray(xs, dtype=np.int64)
    ys = np.asarray(ys, dtype=np.int64)
    if curve == "LEX":
        return xs * (1 << bits) + ys
    return curve_keys(bits, curve, xs, ys)


@lru_cache(maxsize=None)
def grid_sequence(bits, curve):
    """All cells of the 2^bits grid in curve order."""
    n = 1 << bits
    xs, ys = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    xs, ys = xs.ravel(), ys.ravel()
    keys = keys_for(bits, curve, xs, ys)
    order = np.argsort(keys, kind="stable")
    require(np.array_equal(keys[order], np.arange(n * n)), "curve keys are not a bijection")
    return xs[order], ys[order]


def brute_costs(seq_x, seq_y, rect):
    """Enumerate (C_L, E_C, T_C) on an explicit curve order."""
    x1, y1, x2, y2 = rect
    inside = (seq_x >= x1) & (seq_x < x2) & (seq_y >= y1) & (seq_y < y2)
    local = int(inside[0]) + int(np.count_nonzero(inside[1:] & ~inside[:-1]))
    crossings = 0
    for coord, cut in ((seq_x, x1), (seq_x, x2), (seq_y, y1), (seq_y, y2)):
        side = coord < cut
        crossings += int(np.count_nonzero(side[1:] != side[:-1]))
    masks = ((seq_x < x1).astype(np.int64) | ((seq_x >= x2).astype(np.int64) << 1)
             | ((seq_y < y1).astype(np.int64) << 2) | ((seq_y >= y2).astype(np.int64) << 3))[~inside]
    cuts = 0
    if masks.size:
        change = np.flatnonzero(masks[1:] != masks[:-1]) + 1
        state = ALL_HALFSPACES
        for mask in masks[np.concatenate(([0], change))].tolist():
            if state & mask:
                state &= mask
            else:
                cuts, state = cuts + 1, mask
    return local, cuts, crossings


def lex_costs(bits, rect):
    """Lemma L: closed forms of (C_L, E, T) for x-primary LEX."""
    n = 1 << bits
    x1, y1, x2, y2 = rect
    require(x1 < x2 and y1 < y2, "Lemma L needs a nonempty rectangle")
    width = x2 - x1
    full = y1 == 0 and y2 == n
    local = 1 if full else width
    crossings = int(x1 > 0) + int(x2 < n) + (2 * n - 1) * (int(y1 > 0) + int(y2 < n))
    if full:
        cuts = int(x1 > 0 and x2 < n)
    else:
        cuts = int(x1 > 0) + int(x2 < n) + (2 * width - 1 if y1 > 0 and y2 < n else 0)
    return local, cuts, crossings


@lru_cache(maxsize=None)
def rect_costs(bits, curve, rect):
    """(C_L, E_C, T_C) of a nonempty cell rectangle (x1, y1, x2, y2)."""
    if curve == "LEX":
        return lex_costs(bits, rect)
    x1, y1, x2, y2 = rect
    query = ((x1, y1), (x2, y2))
    return (analytical_local_cost(bits, curve, query),
            safe_partition(bits, curve, query, exterior_only=True)["cuts"],
            full_cut_budget(bits, curve, query))


def all_rectangles(n):
    spans = [(a, b) for a in range(n) for b in range(a + 1, n + 1)]
    return [(x1, y1, x2, y2) for x1, x2 in spans for y1, y2 in spans]


def random_rectangle(rng, n):
    x1, x2 = sorted(int(v) for v in rng.choice(n + 1, 2, replace=False))
    y1, y2 = sorted(int(v) for v in rng.choice(n + 1, 2, replace=False))
    return x1, y1, x2, y2


def verify_rect_costs(max_bits=4, sample_bits=(5, 6), samples=300,
                      native_bits=(8, 10, 16, 24), native_samples=2000, seed=20261016):
    """Lemma L and the HC/ZC cost routines against enumeration.

    LEX C_L and T are also checked against the native kernel at large p.
    """
    rng = np.random.default_rng(seed)
    rows, checks = [], Counter()
    for bits in range(1, max_bits + 1):
        rects = all_rectangles(1 << bits)
        for curve in CURVES:
            seq_x, seq_y = grid_sequence(bits, curve)
            for rect in rects:
                expected = brute_costs(seq_x, seq_y, rect)
                got = rect_costs(bits, curve, rect)
                require(got == expected, f"{curve} p={bits} {rect}: {got} != enumeration {expected}")
            checks[f"exhaustive_{curve}"] += len(rects)
            rows.append(dict(check="exhaustive_enumeration", curve=curve, bits=bits,
                             rectangles=len(rects), mismatches=0))
    for bits in sample_bits:
        for curve in CURVES:
            seq_x, seq_y = grid_sequence(bits, curve)
            for _ in range(samples):
                rect = random_rectangle(rng, 1 << bits)
                expected = brute_costs(seq_x, seq_y, rect)
                require(rect_costs(bits, curve, rect) == expected,
                        f"{curve} p={bits} {rect}: cost mismatch")
            checks[f"sampled_{curve}"] += samples
            rows.append(dict(check="sampled_enumeration", curve=curve, bits=bits,
                             rectangles=samples, mismatches=0))
    for bits in native_bits:
        for _ in range(native_samples):
            rect = random_rectangle(rng, 1 << bits)
            local, _, crossings = lex_costs(bits, rect)
            query = (rect[:2], rect[2:])
            require(local == analytical_local_cost(bits, "LEX", query), f"LEX C_L p={bits} {rect}")
            require(crossings == full_cut_budget(bits, "LEX", query), f"LEX T p={bits} {rect}")
        checks["native_LEX"] += native_samples
        rows.append(dict(check="lex_closed_form_vs_native", curve="LEX", bits=bits,
                         rectangles=native_samples, mismatches=0))
    return dict(checks), rows


# ---------------------------------------------------------------------------
# Rounding families (Section 5) and prefix blocks (Section 6)


def rounding_family(bits, curve, rect):
    """Rset(Qbar) as (kind, scale, rectangle, prefix_blocks); duplicates keep the coarsest scale."""
    n = 1 << bits
    x1, y1, x2, y2 = rect
    members = [("cell", 1, rect, (x2 - x1) * (y2 - y1))]
    for j in range(1, bits + 1):
        m = 1 << j
        lo_y, hi_y = (y1 // m) * m, ceil_div(y2, m) * m
        if curve == "LEX":
            members.append(("segment", m, (x1, lo_y, x2, hi_y), (x2 - x1) * (hi_y - lo_y) // m))
        else:
            lo_x, hi_x = (x1 // m) * m, ceil_div(x2, m) * m
            members.append(("square", m, (lo_x, lo_y, hi_x, hi_y),
                            (hi_x - lo_x) * (hi_y - lo_y) // (m * m)))
    if curve == "LEX":
        for j in range(bits + 1):
            m = 1 << j
            lo_x, hi_x = (x1 // m) * m, ceil_div(x2, m) * m
            members.append(("band", m, (lo_x, 0, hi_x, n), (hi_x - lo_x) // m))
    by_rect = {}
    for member in members:
        by_rect[member[2]] = member
    return list(by_rect.values())


@lru_cache(maxsize=None)
def block_rects(bits, curve, h):
    """Half-open cell rectangles of the 4^h key-prefix blocks, by block id."""
    n = 1 << bits
    count = 1 << (2 * h)
    ids = np.arange(count, dtype=np.int64)
    if curve == "LEX":
        shift = 2 * (bits - h)
        lo, hi = ids << shift, ((ids + 1) << shift) - 1
        return np.stack([lo // n, lo % n, hi // n + 1, hi % n + 1], axis=1)
    side = 1 << (bits - h)
    gx, gy = np.meshgrid(np.arange(1 << h), np.arange(1 << h), indexing="ij")
    gx, gy = gx.ravel(), gy.ravel()
    owner = np.empty(count, dtype=np.int64)
    owner[curve_keys(h, curve, gx, gy)] = np.arange(count)
    x0, y0 = gx[owner] * side, gy[owner] * side
    return np.stack([x0, y0, x0 + side, y0 + side], axis=1)


def verify_block_rects(max_bits=6):
    """Every cell lies in the rectangle of its key-prefix block, for every h."""
    checked = 0
    for bits in range(1, max_bits + 1):
        n = 1 << bits
        xs, ys = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        xs, ys = xs.ravel(), ys.ravel()
        for curve in CURVES:
            keys = keys_for(bits, curve, xs, ys)
            for h in range(bits + 1):
                rects = block_rects(bits, curve, h)
                own = rects[keys >> (2 * (bits - h))]
                require(np.all((own[:, 0] <= xs) & (xs < own[:, 2]) & (own[:, 1] <= ys) & (ys < own[:, 3])),
                        f"{curve} p={bits} h={h}: a cell lies outside its prefix block")
                area = (rects[:, 2] - rects[:, 0]) * (rects[:, 3] - rects[:, 1])
                require(np.all(area == 1 << (2 * (bits - h))), f"{curve} p={bits} h={h}: block area")
                checked += 1
    return checked


def boxes_from_counts(rects, counts, spans):
    """Box_i of Theorem B: union box of the nonempty blocks whose positions meet [s, e).

    Exact integer counts give a valid bound; scaled sample counts give an estimate.
    """
    nonempty = np.flatnonzero(counts > 0)
    ends = np.cumsum(counts[nonempty])
    last = len(nonempty) - 1
    boxes = np.empty((len(spans), 4), dtype=np.int64)
    for index, (start, end) in enumerate(spans):
        first = min(int(np.searchsorted(ends, start, side="right")), last)
        stop = min(int(np.searchsorted(ends, end - 1, side="right")), last)
        chosen = rects[nonempty[first:stop + 1]]
        boxes[index] = (chosen[:, 0].min(), chosen[:, 1].min(), chosen[:, 2].max(), chosen[:, 3].max())
    return boxes


def meets(boxes, rect):
    """Boolean mask of half-open boxes that meet a half-open rectangle."""
    x1, y1, x2, y2 = rect
    return (boxes[:, 0] < x2) & (x1 < boxes[:, 2]) & (boxes[:, 1] < y2) & (y1 < boxes[:, 3])


# ---------------------------------------------------------------------------
# Synthetic tables: Lemma S, Lemmas U1-U4, Theorem R, Theorem B

OPS = (">=", ">", "<=", "<", "=")


class Column:
    """A spatial column: values, validity, and the monotone map g(t) = #{breakpoints <= t}."""

    def __init__(self, values, valid, breakpoints, integer):
        self.values, self.valid = values, valid
        self.breakpoints, self.integer = breakpoints, integer

    def cell(self, value):
        return int(np.searchsorted(self.breakpoints, value, side="right"))

    def cells(self, values):
        return np.searchsorted(self.breakpoints, values, side="right").astype(np.int64)

    def pred(self, value):
        """Largest domain value below `value` (domain: all integers or all doubles)."""
        return value - 1 if self.integer else float(np.nextafter(value, -np.inf))

    def succ(self, value):
        return value + 1 if self.integer else float(np.nextafter(value, np.inf))


def random_column(rng, bits, integer, rows):
    """Values with many duplicates, some placed on breakpoints, some outside the map's range."""
    n = 1 << bits
    pool_size = max(1, rows // int(rng.choice([1, 2, 4])))
    if integer:
        span = int(rng.integers(n, 4 * n + 1))
        breakpoints = np.sort(rng.choice(np.arange(1, span + 1), n - 1, replace=False)).astype(np.int64)
        values = rng.choice(rng.integers(-2, span + 3, size=pool_size), rows).astype(np.int64)
    else:
        breakpoints = np.sort(rng.random(n - 1))
        if rng.random() < 0.5:
            breakpoints[int(rng.integers(n - 1))] = 0.0
            breakpoints.sort()
        values = rng.choice(rng.uniform(-0.1, 1.1, size=pool_size), rows)
        signed_zero = rng.random(rows) < 0.05
        values[signed_zero] = rng.choice([-0.0, 0.0], int(signed_zero.sum()))
    snap = rng.random(rows) < 0.2
    values[snap] = rng.choice(breakpoints, int(snap.sum()))
    return Column(values, np.ones(rows, dtype=bool), breakpoints, integer)


def synthetic_table(rng, bits, curve, integer):
    """Rows sorted per (A1) in 1-3 runs, split into units that satisfy (A4)."""
    rows = int(rng.integers(1, 10 * (1 << bits) + 1))
    capacity = int(rng.choice([1, 2, 3, 4, 7]))
    u, v = random_column(rng, bits, integer, rows), random_column(rng, bits, integer, rows)
    if rng.random() < 0.5:
        bad = rng.random(rows) < 0.3 * rng.random()
        kind = rng.integers(0, 3, rows)
        u.valid &= ~(bad & (kind != 1))
        v.valid &= ~(bad & (kind != 0))
        if not integer:
            u.values[~u.valid] = np.nan
            v.values[~v.valid] = np.nan
    keyed = u.valid & v.valid
    cx, cy = u.cells(u.values), v.cells(v.values)
    keys = keys_for(bits, curve, cx, cy)
    splits = rng.choice(np.arange(1, rows), size=min(rows - 1, int(rng.integers(0, 3))), replace=False)
    runs = []
    for part in np.split(rng.permutation(rows), np.sort(splits)):
        keyed_part = part[keyed[part]]
        keyed_part = keyed_part[np.argsort(keys[keyed_part], kind="stable")]
        order = np.concatenate([keyed_part, rng.permutation(part[~keyed[part]])]).astype(np.int64)
        sizes, total = [], 0
        while total < len(order):
            size = capacity if rng.random() < 0.5 else int(rng.integers(capacity, 2 * capacity + 4))
            sizes.append(min(size, len(order) - total))
            total += sizes[-1]
        bounds = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        runs.append(prepare_run(bits, curve, u, v, cx, cy, keys, order, len(keyed_part), bounds))
    return dict(bits=bits, curve=curve, capacity=capacity, u=u, v=v, runs=runs, integer=integer)


def column_stats(column, rows):
    ok = column.valid[rows]
    if not ok.any():
        return None
    values = column.values[rows][ok]
    return values.min().item(), values.max().item()


def prepare_run(bits, curve, u, v, cx, cy, keys, order, keyed_count, bounds):
    """Per-run unit spans, statistics, cell boxes, and Theorem B boxes for every h."""
    units = list(zip(bounds[:-1].tolist(), bounds[1:].tolist()))
    kx, ky, kk = cx[order[:keyed_count]], cy[order[:keyed_count]], keys[order[:keyed_count]]
    spans = [(s, min(e, keyed_count)) for s, e in units if s < keyed_count]
    cell_boxes = np.array([(kx[s:e].min(), ky[s:e].min(), kx[s:e].max() + 1, ky[s:e].max() + 1)
                           for s, e in spans], dtype=np.int64).reshape(-1, 4)
    run = dict(units=units, keyed=keyed_count, kx=kx, ky=ky, spans=spans, cell_boxes=cell_boxes,
               nonkeyed=np.array([e > keyed_count for _, e in units], dtype=bool),
               stats_u=[column_stats(u, order[s:e]) for s, e in units],
               stats_v=[column_stats(v, order[s:e]) for s, e in units])
    for index, (s, e) in enumerate(units):
        if e <= keyed_count:
            su, sv = run["stats_u"][index], run["stats_v"][index]
            stat_box = (u.cell(su[0]), v.cell(sv[0]), u.cell(su[1]) + 1, v.cell(sv[1]) + 1)
            require(stat_box == tuple(cell_boxes[index]), "Lemma S: statistics box != cell box")
    run["block_boxes"] = []
    for h in range(bits + 1):
        counts = np.bincount(kk >> (2 * (bits - h)), minlength=1 << (2 * h))
        boxes = boxes_from_counts(block_rects(bits, curve, h), counts, spans)
        inside = ((boxes[:, 0] <= cell_boxes[:, 0]) & (boxes[:, 1] <= cell_boxes[:, 1])
                  & (cell_boxes[:, 2] <= boxes[:, 2]) & (cell_boxes[:, 3] <= boxes[:, 3]))
        require(bool(np.all(inside)), f"Theorem B: cell box outside Box_i at h={h}")
        if h == bits:
            require(np.array_equal(boxes, cell_boxes), "Theorem B: Box_i != cell box at h=p")
        run["block_boxes"].append(boxes)
    return run


def refuted(op, value, low, high):
    """Per-conjunct min/max test of Section 2; `in`/`hull` model the two IN-list readers."""
    if op == ">=":
        return high < value
    if op == ">":
        return high <= value
    if op == "<=":
        return low > value
    if op == "<":
        return low >= value
    if op == "=":
        return value < low or value > high
    if op == "in":
        return not any(low <= item <= high for item in value)
    require(op == "hull", f"unknown operator {op}")
    return max(value) < low or min(value) > high


def retained(run, predicate, null_aware):
    """Units kept by the reader; a null-aware reader also drops all-null chunks."""
    keep = np.ones(len(run["units"]), dtype=bool)
    for name in ("u", "v"):
        conjuncts = predicate[name]
        if not conjuncts:
            continue
        for index, stats in enumerate(run["stats_" + name]):
            if stats is None:
                keep[index] &= not null_aware
            elif any(refuted(op, value, *stats) for op, value in conjuncts):
                keep[index] = False
    return keep


def quantize(column, conjuncts, n):
    """Lemma S: half-open cell interval [lo, hi+1), or [hi, hi+1) when lo > hi."""
    lo, hi, tightened = 0, n - 1, 0
    for op, value in conjuncts:
        cell = column.cell(value)
        if op in (">=", ">", "="):
            bound = cell
            if op == ">" and column.cell(column.succ(value)) > cell:
                bound, tightened = cell + 1, tightened + 1
            lo = max(lo, bound)
        if op in ("<=", "<", "="):
            bound = cell
            if op == "<" and column.cell(column.pred(value)) < cell:
                bound, tightened = cell - 1, tightened + 1
            hi = min(hi, bound)
    return ((hi, hi + 1) if lo > hi else (lo, hi + 1)), lo > hi, tightened


def endpoint(rng, column):
    """A comparison constant: a data value, a breakpoint or its neighbour, or an outside value."""
    roll = rng.random()
    finite = column.values[column.valid]
    top = column.breakpoints[-1].item()
    if roll < 0.3 and finite.size:
        return finite[int(rng.integers(finite.size))].item()
    if roll < 0.65:
        cut = column.breakpoints[int(rng.integers(column.breakpoints.size))].item()
        return (cut, column.pred(cut), column.succ(cut))[int(rng.integers(3))]
    if roll < 0.75:
        return (-5, top + 5)[int(rng.integers(2))] if column.integer else (-1.0, 2.0)[int(rng.integers(2))]
    return int(rng.integers(-2, top + 3)) if column.integer else float(rng.uniform(-0.1, 1.1))


def random_conjuncts(rng, column):
    roll = rng.random()
    if roll < 0.1:
        return []
    if roll < 0.55:
        low, high = endpoint(rng, column), endpoint(rng, column)
        if rng.random() < 0.85 and low > high:
            low, high = high, low
        return [(str(rng.choice([">=", ">"])), low), (str(rng.choice(["<=", "<"])), high)]
    if roll < 0.7:
        return [(str(rng.choice(OPS[:4])), endpoint(rng, column))]
    if roll < 0.8:
        return [("=", endpoint(rng, column))]
    return [(str(rng.choice(OPS)), endpoint(rng, column)) for _ in range(int(rng.integers(2, 4)))]


def run_bounds(table, run, qbar, counters):
    """A(Qbar), Theorem R, and B_h for one run, checking Lemmas U1-U4 on every R."""
    bits, curve, capacity = table["bits"], table["curve"], table["capacity"]
    boxes, kx, ky = run["cell_boxes"], run["kx"], run["ky"]
    spans = np.array(run["spans"], dtype=np.int64).reshape(-1, 2)
    keyed_units = len(spans)
    a_q = int(meets(boxes, qbar).sum())
    full_bound = local_bound = keyed_units
    for _, _, rect, _ in rounding_family(bits, curve, qbar):
        x1, y1, x2, y2 = rect
        inside = (kx >= x1) & (kx < x2) & (ky >= y1) & (ky < y2)
        count = int(inside.sum())
        row_runs = int(inside[:1].sum()) + int(np.count_nonzero(inside[1:] & ~inside[:-1]))
        local, cuts, crossings = rect_costs(bits, curve, rect)
        prefix = np.concatenate([[0], np.cumsum(inside)])
        in_count = prefix[spans[:, 1]] - prefix[spans[:, 0]]
        meet_r = meets(boxes, rect)
        with_rows, all_in = in_count > 0, in_count == spans[:, 1] - spans[:, 0]
        require(row_runs <= min(count, local), f"Lemma U1 {curve} {rect}")
        require(int(with_rows.sum()) <= min(count, count // capacity + 2 * row_runs), f"Lemma U2 {curve} {rect}")
        require(int((~with_rows & meet_r).sum()) <= cuts, f"Lemma U3 {curve} {rect}")
        require(int(all_in.sum()) <= ceil_div(count, capacity), f"Lemma U4 first group {curve} {rect}")
        require(int((~all_in & meet_r).sum()) <= crossings, f"Lemma U4 second group {curve} {rect}")
        full_bound = min(full_bound, ceil_div(count, capacity) + crossings)
        local_bound = min(local_bound, count // capacity + 2 * local + cuts)
        counters["rectangles"] += 1
    theorem_r = min(keyed_units, full_bound, local_bound)
    require(a_q <= theorem_r, f"Theorem R: A(Qbar)={a_q} > {theorem_r}")
    block = [int(meets(level, qbar).sum()) for level in run["block_boxes"]]
    require(all(a_q <= b for b in block), "Theorem B: B_h < A(Qbar)")
    require(all(b2 <= b1 for b1, b2 in zip(block, block[1:])), "Theorem B: B_h not monotone in h")
    require(block[-1] == a_q, "Theorem B: B_p != A(Qbar)")
    counters["theorem_b_levels"] += len(block)
    return a_q, theorem_r, block


def check_retention(table, run, predicate, qbar, bounds, counters):
    """Lemma S and |Ret| <= z + bound for both reader variants."""
    a_q, theorem_r, block = bounds
    keyed_units = len(run["spans"])
    meet_q = meets(run["cell_boxes"], qbar)
    for null_aware in (False, True):
        keep = retained(run, predicate, null_aware)
        z = int(np.count_nonzero(keep & run["nonkeyed"]))
        only_keyed = keep[:keyed_units] & ~run["nonkeyed"][:keyed_units]
        require(bool(np.all(meet_q[only_keyed])), "Lemma S: a retained all-keyed unit misses Qbar")
        total = int(keep.sum())
        require(total <= a_q + z, "Lemma S: |Ret| > A(Qbar) + z")
        require(total <= z + min(theorem_r, min(block)), "Theorem R or B violated")
        counters["retained_units"] += total
        counters["z_units"] += z
        counters["lemma_s_tight"] += int(total == a_q + z)


def check_predicate(table, predicate, counters):
    n = 1 << table["bits"]
    (ux1, ux2), empty_u, tight_u = quantize(table["u"], predicate["u"], n)
    (vy1, vy2), empty_v, tight_v = quantize(table["v"], predicate["v"], n)
    qbar = (ux1, vy1, ux2, vy2)
    counters["predicates"] += 1
    counters["empty_range_predicates"] += int(empty_u or empty_v)
    counters["tightened_ends"] += tight_u + tight_v
    for run in table["runs"]:
        check_retention(table, run, predicate, qbar, run_bounds(table, run, qbar, counters), counters)


def check_in_list(table, values, v_conjuncts, counters):
    """IN on u: the disjunct reader obeys the union bound; the hull reader obeys the hull bound."""
    n = 1 << table["bits"]
    (vy1, vy2), _, _ = quantize(table["v"], v_conjuncts, n)
    hull_u, _, _ = quantize(table["u"], [(">=", min(values)), ("<=", max(values))], n)
    hull = (hull_u[0], vy1, hull_u[1], vy2)
    points = [quantize(table["u"], [("=", value)], n)[0] for value in values]
    for run in table["runs"]:
        a_hull = int(meets(run["cell_boxes"], hull).sum())
        a_union = sum(int(meets(run["cell_boxes"], (x1, vy1, x2, vy2)).sum()) for x1, x2 in points)
        for op, bound in (("in", min(a_union, a_hull)), ("hull", a_hull)):
            keep = retained(run, dict(u=[(op, values)], v=v_conjuncts), null_aware=False)
            z = int(np.count_nonzero(keep & run["nonkeyed"]))
            require(int(keep.sum()) <= bound + z, f"Lemma S IN-list ({op}) bound violated")
    counters["in_lists"] += 1


SYNTHETIC_COUNTERS = ("tables", "multi_run_tables", "tables_with_nonkeyed_rows", "predicates",
                      "empty_range_predicates", "tightened_ends", "in_lists", "rectangles",
                      "theorem_b_levels", "retained_units", "z_units", "lemma_s_tight")


def verify_synthetic(bits_range=(2, 3, 4, 5), tables=30, predicates=12, seed=20261017):
    """Zero-violation checks on random tables; any violation raises AssertionError."""
    rng = np.random.default_rng(seed)
    totals, rows = Counter(), []
    for bits in bits_range:
        for curve in CURVES:
            for integer in (True, False):
                local = Counter()
                for _ in range(tables):
                    table = synthetic_table(rng, bits, curve, integer)
                    local["tables"] += 1
                    local["multi_run_tables"] += int(len(table["runs"]) > 1)
                    local["tables_with_nonkeyed_rows"] += int(any(run["nonkeyed"].any() for run in table["runs"]))
                    for _ in range(predicates):
                        predicate = dict(u=random_conjuncts(rng, table["u"]), v=random_conjuncts(rng, table["v"]))
                        check_predicate(table, predicate, local)
                    values = tuple(endpoint(rng, table["u"]) for _ in range(int(rng.integers(1, 5))))
                    check_in_list(table, values, random_conjuncts(rng, table["v"]), local)
                rows.append(dict(bits=bits, curve=curve, domain="integer" if integer else "double",
                                 **{name: local[name] for name in SYNTHETIC_COUNTERS}, violations=0))
                totals.update(local)
    return {name: totals[name] for name in SYNTHETIC_COUNTERS}, rows


# ---------------------------------------------------------------------------
# Lemma A (random phase), with exact sums over every phase


def verify_random_phase(bits_range=(2, 3, 4), trials=40, seed=20261018):
    """Lemma A per rounding rectangle, and the S_A bound on the expected units with a query row."""
    rng = np.random.default_rng(seed)
    checks = Counter()
    for bits in bits_range:
        n = 1 << bits
        for curve in CURVES:
            for _ in range(trials):
                rows = int(rng.integers(1, 4 * n * n + 1))
                xs, ys = rng.integers(0, n, rows), rng.integers(0, n, rows)
                order = np.argsort(keys_for(bits, curve, xs, ys), kind="stable")
                xs, ys = xs[order], ys[order]
                capacity = int(rng.choice([1, 2, 3, 5, 8]))
                query = random_rectangle(rng, n)
                touched, estimate = {}, None
                for _, _, rect, _ in rounding_family(bits, curve, query):
                    x1, y1, x2, y2 = rect
                    where = np.flatnonzero((xs >= x1) & (xs < x2) & (ys >= y1) & (ys < y2))
                    total = 0
                    for phase in range(capacity):
                        units = (where + capacity - phase) // capacity
                        total += int(units.size > 0) + int(np.count_nonzero(np.diff(units)))
                    count, local = int(where.size), rect_costs(bits, curve, rect)[0]
                    scaled = min(capacity * count, count + capacity * local)  # c times the Lemma A bound
                    require(total <= scaled, f"Lemma A {curve} p={bits} {rect}")
                    touched[rect] = total
                    estimate = scaled if estimate is None else min(estimate, scaled)
                    checks["lemma_a_rectangles"] += 1
                require(touched[query] <= estimate, f"S_A expectation bound {curve} p={bits} {query}")
                checks["s_a_queries"] += 1
    return dict(checks)


# ---------------------------------------------------------------------------
# Parquet pilot (read-only): validity, Theorems R and B, Lemma A, selection

PILOT_DATASETS = ("uniform", "clustered")
WORKLOADS = ("W1", "W2", "W3", "W4", "W5")
PILOT_LEVELS = (3, 4, 5, 6, 7, 8, 9)
SELECT_LEVEL = 5
COARSE_LEVEL = 6
SAMPLE_RATES = (0.001, 0.01, 0.1)
SAMPLE_SEEDS = 5
OBSERVED = ("candidate_row_groups", "grid_crossings", "grid_local_cost", "grid_key_span",
            "candidate_chunk_bytes_model", "trace_returned_bytes", "result_rows")
TARGETS = ("actual_rgs", "model_bytes", "trace_bytes")


def read_csv_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def integer_field(text):
    if text in ("", "None"):
        return None
    value = float(text)
    require(value == int(value), f"non-integral value {text}")
    return int(value)


def load_pilot_inputs(pilot):
    queries = [dict(query_id=row["query_id"], workload=row["workload"],
                    rect=tuple(int(row[name]) for name in ("x1", "y1", "x2", "y2")))
               for row in read_csv_rows(pilot / "queries.csv")]
    observations = {}
    for row in read_csv_rows(pilot / "observations.csv"):
        key = (row["dataset"], row["layout"], row["query_id"])
        require(key not in observations, f"duplicate observation {key}")
        observations[key] = {name: integer_field(row[name]) for name in OBSERVED}
    inventories = {item["file"]: item for item in json.loads((pilot / "files.json").read_text(encoding="utf-8"))}
    datasets = {item["dataset"]: item for item in json.loads((pilot / "datasets.json").read_text(encoding="utf-8"))}
    return queries, observations, inventories, datasets


def load_pilot_file(pilot, dataset, layout, bits, inventory):
    """Coordinates and footer statistics of one pilot file, checked against (A1)-(A4) and z = 0."""
    import pyarrow.parquet as pq

    path = pilot / "parquet" / f"{dataset}_{layout}.parquet"
    require(hashlib.sha256(path.read_bytes()).hexdigest() == inventory["sha256"], f"{path.name}: sha256 differs")
    parquet = pq.ParquetFile(path)
    meta = parquet.metadata
    first = meta.row_group(0)
    position = {first.column(j).path_in_schema: j for j in range(meta.num_columns)}
    table = parquet.read(columns=["x", "y"])
    coordinates = []
    for name in ("x", "y"):
        column = table.column(name)
        require(column.null_count == 0, f"{path.name}: NULL in {name}, so z may be positive")
        coordinates.append(column.to_numpy().astype(np.int64))
    x, y = coordinates
    n = 1 << bits
    require(bool(np.all((x >= 0) & (x < n) & (y >= 0) & (y < n))), f"{path.name}: value outside the grid")
    sizes = np.array([meta.row_group(i).num_rows for i in range(meta.num_row_groups)], dtype=np.int64)
    capacity = int(sizes[0])
    require(bool(np.all(sizes[:-1] == capacity)) and sizes[-1] <= capacity, f"{path.name}: (A4)")
    require(int(sizes.sum()) == x.size == inventory["rows"], f"{path.name}: row count")
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    stats = np.empty((meta.num_row_groups, 4), dtype=np.int64)
    for index in range(meta.num_row_groups):
        group = meta.row_group(index)
        for k, name in enumerate(("x", "y")):
            statistics = group.column(position[name]).statistics
            require(statistics is not None and statistics.has_min_max and statistics.null_count == 0,
                    f"{path.name}: row group {index} has no usable {name} statistics")
            recorded = inventory["row_groups"][index]["columns"][name]
            require((statistics.min, statistics.max) == (recorded["min"], recorded["max"]),
                    f"{path.name}: footer statistics differ from files.json")
            stats[index, k], stats[index, 2 + k] = statistics.min, statistics.max
    exact = np.stack([np.minimum.reduceat(x, starts), np.minimum.reduceat(y, starts),
                      np.maximum.reduceat(x, starts), np.maximum.reduceat(y, starts)], axis=1)
    require(np.array_equal(stats, exact), f"{path.name}: (A3) statistics are not the exact min/max")
    run = dict(x=x, y=y, stats=stats, capacity=capacity, row_groups=int(sizes.size),
               spans=[(int(s), int(s + size)) for s, size in zip(starts, sizes)],
               cell_boxes=np.stack([stats[:, 0], stats[:, 1], stats[:, 2] + 1, stats[:, 3] + 1], axis=1))
    if layout in CURVES:
        keys = keys_for(bits, layout, x, y)
        require(bool(np.all(keys[1:] >= keys[:-1])), f"{path.name}: (A1) rows are not sorted by key")
        run["keys"] = keys
    return run


def prefix_counts(xs, ys, level, bits):
    """2D prefix sums of the histogram over the 2^level x 2^level coarse cells."""
    shift, side = bits - level, 1 << level
    hist = np.bincount((xs >> shift) * side + (ys >> shift), minlength=side * side).reshape(side, side)
    prefix = np.zeros((side + 1, side + 1), dtype=np.int64)
    prefix[1:, 1:] = hist.cumsum(0).cumsum(1)
    return prefix


def box_count(prefix, rect, shift):
    """Rows in the coarse cells that meet rect: exact for shift 0, an upper bound otherwise."""
    x1, y1, x2, y2 = rect
    a, b, c, d = x1 >> shift, y1 >> shift, -((-x2) >> shift), -((-y2) >> shift)
    return int(prefix[c, d] - prefix[a, d] - prefix[c, b] + prefix[a, b])


def theorem_r(bits, curve, qbar, capacity, units, count_rows):
    """Theorem thm:retention, min over the rounding family of min{n_t, floor(K_R/kappa)+2C_L+E,
    ceil(K_R/kappa)+T}, and the local-cost estimate S_A for one run; count_rows(R) returns K_R."""
    full = local = units
    estimate, argmin = float("inf"), None
    for kind, scale, rect, blocks in rounding_family(bits, curve, qbar):
        count = count_rows(rect)
        cl, cuts, crossings = rect_costs(bits, curve, rect)
        full = min(full, ceil_div(count, capacity) + crossings)
        local = min(local, count // capacity + 2 * cl + cuts)
        value = min(count, count / capacity + cl)
        if value < estimate:
            estimate, argmin = value, (kind, scale, count, blocks)
    return min(units, full, local), estimate, argmin


@lru_cache(maxsize=None)
def curve_ends(bits, curve):
    seq_x, seq_y = grid_sequence(bits, curve)
    return (int(seq_x[0]), int(seq_y[0])), (int(seq_x[-1]), int(seq_y[-1]))


def pilot_retained(stats, rect):
    """Per-conjunct reader of Section 2 for x >= x1, x < x2, y >= y1, y < y2."""
    x1, y1, x2, y2 = rect
    conjuncts = (((">=", x1), ("<", x2)), ((">=", y1), ("<", y2)))
    return np.array([not any(refuted(op, value, unit[k], unit[2 + k])
                             for k in (0, 1) for op, value in conjuncts[k])
                     for unit in stats.tolist()], dtype=bool)


def contains(outer, inner):
    return bool(np.all((outer[:, :2] <= inner[:, :2]) & (inner[:, 2:] <= outer[:, 2:])))


def pilot_query_subset(queries, per_workload):
    if per_workload is None:
        return queries
    kept, subset = Counter(), []
    for query in queries:
        if kept[query["workload"]] < per_workload:
            kept[query["workload"]] += 1
            subset.append(query)
    return subset


def evaluate_pilot(pilot=PILOT, levels=PILOT_LEVELS, rates=SAMPLE_RATES, seeds=SAMPLE_SEEDS,
                   queries_per_workload=None, seed=20261019):
    """Theorems R and B, S_A, and baselines on the pilot files; any violation raises AssertionError."""
    queries, observations, inventories, datasets = load_pilot_inputs(pilot)
    queries = pilot_query_subset(queries, queries_per_workload)
    rect_costs.cache_clear()
    rows, scores, checks, timings = [], {}, Counter(), defaultdict(list)
    random_layout = Counter()
    for dataset_index, dataset in enumerate(PILOT_DATASETS):
        bits = int(datasets[dataset]["bits"])
        n = 1 << bits
        all_levels = tuple(sorted(set(levels) | {bits}))
        files = {layout: load_pilot_file(pilot, dataset, layout, bits, inventories[f"{dataset}_{layout}.parquet"])
                 for layout in CURVES + ("RANDOM",)}
        base = files["HC"]
        cells = np.sort(base["x"] * n + base["y"])
        for layout, run in files.items():
            require(np.array_equal(np.sort(run["x"] * n + run["y"]), cells), f"{dataset}/{layout}: other rows")
        checks["pilot_files"] += len(files)
        start = time.perf_counter()
        exact = prefix_counts(base["x"], base["y"], bits, bits)
        coarse = prefix_counts(base["x"], base["y"], COARSE_LEVEL, bits)
        timings["histograms_s"].append(time.perf_counter() - start)
        identity = Column(None, None, np.arange(1, n), True)
        for query in queries:
            x1, y1, x2, y2 = query["rect"]
            (qx1, qx2), empty_x, _ = quantize(identity, [(">=", x1), ("<", x2)], n)
            (qy1, qy2), empty_y, _ = quantize(identity, [(">=", y1), ("<", y2)], n)
            require(not (empty_x or empty_y) and (qx1, qy1, qx2, qy2) == query["rect"], "Lemma S, identity map")
            require(box_count(exact, query["rect"], 0) == observations[dataset, "HC", query["query_id"]]["result_rows"],
                    "histogram count differs from the pilot's result rows")
            observed = observations[dataset, "RANDOM", query["query_id"]]
            kept = int(pilot_retained(files["RANDOM"]["stats"], query["rect"]).sum())
            require(kept == observed["candidate_row_groups"], "RANDOM: retained row groups differ from the pilot")
            random_layout[dataset, query["workload"]] += kept
            random_layout[dataset, "ALL"] += kept
        total_rows = int(base["x"].size)
        rng = np.random.default_rng([seed, dataset_index])
        samples = {(rate, s): rng.choice(total_rows, max(1, round(rate * total_rows)), replace=False)
                   for rate in rates for s in range(seeds)}
        for layout in CURVES:
            run = files[layout]
            boxes = {}
            for h in all_levels:
                rects = block_rects(bits, layout, h)  # data-independent geometry, built before timing
                start = time.perf_counter()
                counts = np.bincount(run["keys"] >> (2 * (bits - h)), minlength=1 << (2 * h))
                boxes[h] = boxes_from_counts(rects, counts, run["spans"])
                timings[f"theorem_b_boxes_h{h}_ms"].append(1e3 * (time.perf_counter() - start))
                require(contains(boxes[h], run["cell_boxes"]), f"Theorem B: statistics box outside Box_i, h={h}")
            for coarser, finer in zip(all_levels, all_levels[1:]):
                require(contains(boxes[coarser], boxes[finer]), "Theorem B: boxes are not nested in h")
            require(np.array_equal(boxes[bits], run["cell_boxes"]), "Theorem B: Box_i != statistics box at h=p")
            estimated = {}
            for (rate, s), index in samples.items():
                sample_keys = keys_for(bits, layout, base["x"][index], base["y"][index])
                for h in (SELECT_LEVEL, bits):
                    rects = block_rects(bits, layout, h)
                    start = time.perf_counter()
                    counts = np.bincount(sample_keys >> (2 * (bits - h)), minlength=1 << (2 * h))
                    estimated[rate, s, h] = boxes_from_counts(rects, counts * (total_rows / index.size), run["spans"])
                    timings[f"sample_boxes_h{h}_ms"].append(1e3 * (time.perf_counter() - start))
            start_cell, end_cell = curve_ends(bits, layout)
            for query in queries:
                qbar, query_id = query["rect"], query["query_id"]
                observed = observations[dataset, layout, query_id]
                actual = int(pilot_retained(run["stats"], qbar).sum())
                require(actual == observed["candidate_row_groups"], "retained row groups differ from the pilot")
                require(int(meets(run["cell_boxes"], qbar).sum()) == actual, "Lemma S with z=0: A(Qbar) != retained")
                start = time.perf_counter()
                bound, estimate, argmin = theorem_r(bits, layout, qbar, run["capacity"], run["row_groups"],
                                                    lambda rect: box_count(exact, rect, 0))
                timings["theorem_r_ms_" + ("cold" if dataset_index == 0 else "warm")].append(
                    1e3 * (time.perf_counter() - start))
                coarse_bound, _, _ = theorem_r(bits, layout, qbar, run["capacity"], run["row_groups"],
                                               lambda rect: box_count(coarse, rect, bits - COARSE_LEVEL))
                require(actual <= bound <= coarse_bound, f"Theorem R violated: {actual} > {bound}")
                start = time.perf_counter()
                block = {h: int(meets(boxes[h], qbar).sum()) for h in all_levels}
                timings["theorem_b_query_us"].append(1e6 * (time.perf_counter() - start) / len(all_levels))
                require(all(actual <= block[h] for h in all_levels), "Theorem B violated")
                require(all(block[f] <= block[c] for c, f in zip(all_levels, all_levels[1:])), "B_h not monotone")
                require(block[bits] == actual, "Theorem B: B_p != retained")
                sampled = {key: int(meets(value, qbar).sum()) for key, value in estimated.items()}
                local = rect_costs(bits, layout, qbar)[0]
                require(local == observed["grid_local_cost"], "C_L(Qbar) differs from the pilot's grid_local_cost")
                ends = sum(int(qbar[0] <= cx < qbar[2] and qbar[1] <= cy < qbar[3]) for cx, cy in (start_cell, end_cell))
                require(observed["grid_crossings"] == 2 * local - ends, "endpoint relation X = 2 C_L - in(s) - in(e)")
                values = dict(actual_rgs=actual, model_bytes=observed["candidate_chunk_bytes_model"],
                              trace_bytes=observed["trace_returned_bytes"], random_pick=0,
                              **{f"theorem_b_h{h}": block[h] for h in all_levels},
                              theorem_r_exact_k=bound, theorem_r_coarse_k=coarse_bound, local_cost_estimate=estimate,
                              crossings_x=observed["grid_crossings"], cell_local_cost=local,
                              global_key_span=observed["grid_key_span"],
                              **{f"sample_{rate}_h{h}_seed{s}": v for (rate, s, h), v in sorted(sampled.items())})
                scores.setdefault((dataset, query["workload"], query_id), {})[layout] = values
                rows.append(dict(
                    dataset=dataset, workload=query["workload"], query_id=query_id, layout=layout,
                    x1=qbar[0], y1=qbar[1], x2=qbar[2], y2=qbar[3], result_rows=observed["result_rows"],
                    retained_rgs=actual, z=0, theorem_r_exact_k=bound, theorem_r_coarse_k=coarse_bound,
                    **{f"b_h{h}": block[h] for h in all_levels},
                    **{f"sample_{rate}_h{h}_mean": float(np.mean([sampled[rate, s, h] for s in range(seeds)]))
                       for rate in rates for h in (SELECT_LEVEL, bits)},
                    s_a=round(estimate, 6), s_a_kind=argmin[0], s_a_scale=argmin[1], s_a_k=argmin[2],
                    s_a_blocks=argmin[3], capacity=run["capacity"], cell_local_cost=local,
                    crossings_x=observed["grid_crossings"], global_key_span=observed["grid_key_span"],
                    model_bytes=observed["candidate_chunk_bytes_model"], trace_bytes=observed["trace_returned_bytes"]))
                checks["pilot_query_layouts"] += 1
    return rows, scores, dict(checks), timings, random_layout


def minimizers(values):
    low = min(values.values())
    return [name for name, value in values.items() if value <= low + 1e-9 * max(1.0, abs(low))]


def order_string(values):
    ranked = sorted(values, key=lambda name: (values[name], CURVES.index(name)))
    text = ranked[0]
    for previous, name in zip(ranked, ranked[1:]):
        tie = values[name] <= values[previous] + 1e-9 * max(1.0, abs(values[previous]))
        text += ("=" if tie else "<") + name
    return text


def pairs_agree(score, actual):
    """Layout pairs (of 3) whose score order, ties included, matches the actual order."""
    def sign(a, b):
        return 0 if abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b)) else (1 if a > b else -1)
    pairs = ((CURVES[0], CURVES[1]), (CURVES[0], CURVES[2]), (CURVES[1], CURVES[2]))
    return sum(sign(score[a], score[b]) == sign(actual[a], actual[b]) for a, b in pairs)


def selection_tables(scores):
    """Workload-level and per-query selection quality; ties are broken uniformly at random (expectation)."""
    methods = [key for key in next(iter(scores.values()))[CURVES[0]] if key not in TARGETS]
    workload_rows, query_rows = [], []
    for dataset in PILOT_DATASETS:
        for workload in WORKLOADS + ("ALL",):
            members = [layouts for (name, group, _), layouts in sorted(scores.items())
                       if name == dataset and workload in (group, "ALL")]
            if not members:
                continue
            totals = {layout: {key: sum(m[layout][key] for m in members) for key in methods + list(TARGETS)}
                      for layout in CURVES}
            best = {t: min(totals[layout][t] for layout in CURVES) for t in TARGETS}
            actual = {layout: totals[layout]["actual_rgs"] for layout in CURVES}
            lows = [{t: min(m[layout][t] for layout in CURVES) for t in TARGETS} for m in members]
            for method in methods:
                score = {layout: totals[layout][method] for layout in CURVES}
                picks = minimizers(score)
                workload_rows.append(dict(
                    dataset=dataset, workload=workload, method=method, queries=len(members),
                    order=order_string(score), actual_order=order_string(actual),
                    pairs_agree=pairs_agree(score, actual), picks="|".join(picks),
                    **{f"regret_{t}": float(np.mean([totals[p][t] - best[t] for p in picks])) for t in TARGETS},
                    **{f"total_{layout}": round(float(score[layout]), 3) for layout in CURVES}))
                hits, regret = 0.0, Counter()
                for m, low in zip(members, lows):
                    picks = minimizers({layout: m[layout][method] for layout in CURVES})
                    hits += float(np.mean([m[p]["actual_rgs"] == low["actual_rgs"] for p in picks]))
                    for t in TARGETS:
                        regret[t] += float(np.mean([m[p][t] - low[t] for p in picks]))
                query_rows.append(dict(dataset=dataset, workload=workload, method=method, queries=len(members),
                                       expected_hits=round(hits, 3),
                                       **{f"regret_{t}": round(regret[t], 3) for t in TARGETS}))
    return workload_rows, query_rows


def occupancy_rows(rows):
    """Where S_A's minimizing rounding falls: log2 of (K_R / blocks) / c, by dataset, workload, layout."""
    groups = defaultdict(list)
    for row in rows:
        for workload in (row["workload"], "ALL"):
            groups[row["dataset"], workload, row["layout"]].append(row)
    out = []
    for (dataset, workload, layout), members in sorted(groups.items()):
        ratios = [np.log2(r["s_a_k"] / r["s_a_blocks"] / r["capacity"]) for r in members if r["s_a_k"] > 0]
        kinds = Counter(f"{r['s_a_kind']}" for r in members)
        quartiles = np.percentile(ratios, (25, 50, 75)) if ratios else (np.nan,) * 3
        out.append(dict(dataset=dataset, workload=workload, layout=layout, queries=len(members),
                        empty_k=len(members) - len(ratios),
                        log2_rows_per_block_over_c_q1=round(float(quartiles[0]), 3),
                        log2_rows_per_block_over_c_median=round(float(quartiles[1]), 3),
                        log2_rows_per_block_over_c_q3=round(float(quartiles[2]), 3),
                        argmin_kinds="|".join(f"{k}:{v}" for k, v in sorted(kinds.items()))))
    return out


# ---------------------------------------------------------------------------
# Command line

SOURCES = ("tools/parquet_retention_bound_poc.py", "docs/parquet-retention-bound.md")


def at_all(table, dataset, method):
    return next(r for r in table if r["dataset"] == dataset and r["workload"] == "ALL" and r["method"] == method)


def sample_summary(workload_rows, query_rows, rates, seeds, levels):
    out = {}
    for dataset in PILOT_DATASETS:
        for rate in rates:
            for h in levels:
                names = {f"sample_{rate}_h{h}_seed{s}" for s in range(seeds)}
                wl = [r for r in workload_rows if r["dataset"] == dataset and r["workload"] == "ALL" and r["method"] in names]
                ql = [r for r in query_rows if r["dataset"] == dataset and r["workload"] == "ALL" and r["method"] in names]
                out[f"{dataset}|rate={rate}|h={h}"] = dict(
                    seeds=len(wl), workload_pairs_agree_min=min(r["pairs_agree"] for r in wl),
                    workload_regret_rgs_max=max(r["regret_actual_rgs"] for r in wl),
                    per_query_hits_mean=round(float(np.mean([r["expected_hits"] for r in ql])), 2),
                    per_query_hits_min=min(r["expected_hits"] for r in ql),
                    per_query_regret_rgs_mean=round(float(np.mean([r["regret_actual_rgs"] for r in ql])), 2),
                    per_query_regret_rgs_max=max(r["regret_actual_rgs"] for r in ql),
                    per_query_regret_trace_bytes_mean=round(float(np.mean([r["regret_trace_bytes"] for r in ql])), 1))
    return out


def pilot_summary(rows, workload_rows, query_rows, timings, random_layout, rates, seeds):
    bits = max(int(key[len("b_h"):]) for key in rows[0] if key.startswith("b_h"))
    levels = sorted(int(key[len("b_h"):]) for key in rows[0] if key.startswith("b_h"))
    methods = ([f"theorem_b_h{h}" for h in levels]
               + ["theorem_r_exact_k", "theorem_r_coarse_k", "local_cost_estimate", "crossings_x",
                  "cell_local_cost", "global_key_span", "random_pick"])
    out = dict(datasets={}, timings_median={name: round(float(np.median(values)), 4)
                                            for name, values in sorted(timings.items())})
    for dataset in PILOT_DATASETS:
        mine = [r for r in rows if r["dataset"] == dataset]
        totals = {layout: {name: int(sum(r[name] for r in mine if r["layout"] == layout))
                           for name in ("retained_rgs", "model_bytes", "trace_bytes", f"b_h{SELECT_LEVEL}",
                                        "theorem_r_exact_k")}
                  for layout in CURVES}
        out["datasets"][dataset] = dict(
            queries=len(mine) // len(CURVES), actual_order=at_all(workload_rows, dataset, "random_pick")["actual_order"],
            totals=totals, random_layout_retained_rgs=random_layout[dataset, "ALL"],
            methods={m: dict(order=(w := at_all(workload_rows, dataset, m))["order"], pairs_agree=w["pairs_agree"],
                             picks=w["picks"], workload_regret_rgs=w["regret_actual_rgs"],
                             workload_regret_trace_bytes=w["regret_trace_bytes"],
                             workloads_with_correct_order=sum(
                                 r["pairs_agree"] == 3 for r in workload_rows
                                 if r["dataset"] == dataset and r["workload"] != "ALL" and r["method"] == m),
                             per_query_expected_hits=(q := at_all(query_rows, dataset, m))["expected_hits"],
                             per_query_regret_rgs=q["regret_actual_rgs"],
                             per_query_regret_trace_bytes=q["regret_trace_bytes"])
                     for m in methods})
    out["samples"] = sample_summary(workload_rows, query_rows, rates, seeds, (SELECT_LEVEL, bits))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, default=PILOT)
    parser.add_argument("--quick", action="store_true", help="reduced sweep for smoke runs")
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("choose a new or empty output directory")
    quick, phases = args.quick, {}
    start = time.perf_counter()
    checks, cost_rows = verify_rect_costs(**(dict(max_bits=3, sample_bits=(5,), samples=100, native_bits=(10, 16),
                                                  native_samples=300) if quick else {}))
    checks = dict(checks, block_rect_levels=verify_block_rects(max_bits=4 if quick else 6))
    phases["cost_checks_s"] = time.perf_counter() - start
    start = time.perf_counter()
    synthetic, synthetic_rows = verify_synthetic(**(dict(bits_range=(2, 3, 4), tables=10, predicates=8) if quick else
                                                    dict(bits_range=(2, 3, 4, 5, 6), tables=100, predicates=16)))
    checks.update({f"synthetic_{name}": value for name, value in synthetic.items()})
    phases["synthetic_s"] = time.perf_counter() - start
    start = time.perf_counter()
    checks.update(verify_random_phase(**(dict(trials=10) if quick else dict(bits_range=(2, 3, 4, 5), trials=60))))
    phases["random_phase_s"] = time.perf_counter() - start
    start = time.perf_counter()
    rates, seeds = ((0.01,), 2) if quick else (SAMPLE_RATES, SAMPLE_SEEDS)
    rows, scores, pilot_checks, timings, random_layout = evaluate_pilot(
        args.pilot, rates=rates, seeds=seeds, queries_per_workload=10 if quick else None)
    checks.update(pilot_checks)
    workload_rows, query_rows = selection_tables(scores)
    phases["pilot_s"] = time.perf_counter() - start
    args.output.mkdir(parents=True, exist_ok=True)
    tables = {
        "cost_checks.csv": cost_rows,
        "synthetic_checks.csv": synthetic_rows,
        "pilot_queries.csv": rows,
        "pilot_selection_workload.csv": workload_rows,
        "pilot_selection_query.csv": query_rows,
        "pilot_occupancy.csv": occupancy_rows(rows),
    }
    for name, table in tables.items():
        write_csv(args.output / name, table)
    root = Path(__file__).resolve().parents[1]
    summary = {
        "claim": "docs/parquet-retention-bound.md: Lemma S, Lemmas U1-U4, Theorem R, Lemma L, Lemma B0, "
                 "Theorem B, and Lemma A hold on every finite case checked; pilot selection quality is measured",
        "mode": "quick" if quick else "full",
        "violations": 0,
        "checks": checks,
        "phase_seconds": {name: round(value, 2) for name, value in phases.items()},
        "pilot": pilot_summary(rows, workload_rows, query_rows, timings, random_layout, rates, seeds),
        "selection_level": SELECT_LEVEL,
        "coarse_histogram_level": COARSE_LEVEL,
        "not_claimed": "finite checks do not prove the lemmas; the pilot has one sorted run, row-count units, "
                       "integer identity maps, and no NULL/NaN (z=0); sample-based boxes are estimates; "
                       "selection quality on two synthetic datasets does not generalize by itself; "
                       "timings are single-machine medians, not a performance claim",
        "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in SOURCES},
        "result_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sorted(args.output.iterdir()) if path.is_file()},
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "phase_seconds": summary["phase_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
