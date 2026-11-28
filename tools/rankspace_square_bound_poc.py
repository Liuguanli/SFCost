"""Finite checks for the run-charging square theorem.

Covers docs/rankspace-square-bound.md: Lemma 1 (run charging), Corollary 1,
Lemma 2 (enlargement and rank-space shell), Lemma 3 (aligned rounding is the
coarse curve), Lemma 4 (rectangle local-cost bounds), the computable
certificate (Section 3), and Theorems 1-2. Packed trees are materialized and
traversed independently of every bound. Finite checks test the statements on
the enumerated cases; they do not replace the proofs.
"""

import argparse
import hashlib
import itertools
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
from random import Random

import numpy as np

from tools.cost_derived_bounds_poc import cost_derived_bound
from tools.exterior_cost_bound_poc import decoded_exterior_cuts, square_cut_upper
from tools.hc_zc_bound_comparison_poc import explicit_reads, family_parameters, materialized_family
from tools.hilbert_cost_2d_reference import hilbert_index_2d
from tools.rankspace_worstcase_poc import ceil_div, require, write_csv
from tools.sfc_cost_2d import analytical_local_cost, full_cut_budget, morton_key
from tools.sfc_mbr_partition_poc import safe_partition

CURVES = ("HC", "ZC")
SQUARE_SLOPE = {"HC": 2, "ZC": 4}
ALPHA = {"HC": 6 * math.sqrt(2), "ZC": 12.0}
BETA = {"HC": 1, "ZC": 9}
TOLERANCE = 1e-9
INFINITE = 1 << 60


def rectangle_local_cost_upper(curve, width_x, width_y):
    """Lemma 4: HC w_x+w_y+1 and ZC 2(w_x+w_y)+1 at any position."""
    return width_x + width_y + 1 if curve == "HC" else 2 * (width_x + width_y) + 1


def square_local_cost_upper(curve, side):
    return SQUARE_SLOPE[curve] * side + 1


def curve_keys(bits, curve, xs, ys):
    """Vectorized keys; checked against the scalar reference implementations."""
    x = np.asarray(xs, dtype=np.int64).copy()
    y = np.asarray(ys, dtype=np.int64).copy()
    key = np.zeros_like(x)
    if curve == "ZC":
        for bit in range(bits):
            key |= ((x >> bit) & 1) << (2 * bit)
            key |= ((y >> bit) & 1) << (2 * bit + 1)
        return key
    require(curve == "HC", "expected HC or ZC")
    side = 1 << (bits - 1) if bits else 0
    while side:
        rx = ((x & side) > 0).astype(np.int64)
        ry = ((y & side) > 0).astype(np.int64)
        key += side * side * ((3 * rx) ^ ry)
        flip = (ry == 0) & (rx == 1)
        x = np.where(flip, side - 1 - x, x)
        y = np.where(flip, side - 1 - y, y)
        swap = ry == 0
        x, y = np.where(swap, y, x), np.where(swap, x, y)
        side >>= 1
    return key


def grid_order(bits, curve):
    n = 1 << bits
    xs, ys = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    xs, ys = xs.ravel(), ys.ravel()
    keys = curve_keys(bits, curve, xs, ys)
    order = np.argsort(keys, kind="stable")
    require(np.array_equal(keys[order], np.arange(n * n)), "curve keys are not a bijection")
    return xs[order], ys[order]


def verify_keys(max_bits=6, sample_bits=(10, 16, 24, 31), samples=2000, seed=20261017):
    """Vectorized keys equal the scalar references; HC is a unit-step path."""
    checks, rng = 0, Random(seed)
    for bits in range(1, max_bits + 1):
        n = 1 << bits
        for curve in CURVES:
            ox, oy = grid_order(bits, curve)
            scalar = ((lambda p: hilbert_index_2d(bits, *p)) if curve == "HC"
                      else (lambda p: morton_key(bits, p)))
            require(all(scalar((int(x), int(y))) == i for i, (x, y) in enumerate(zip(ox, oy))),
                    "vectorized order differs from the scalar reference")
            checks += n * n
            if curve == "HC":
                require((ox[0], oy[0]) == (0, 0) and (ox[-1], oy[-1]) == (n - 1, 0),
                        "unexpected HC endpoints")
                require(np.all(np.abs(np.diff(ox)) + np.abs(np.diff(oy)) == 1),
                        "HC is not a unit-step path")
    for bits in sample_bits:
        n = 1 << bits
        pts = [(rng.randrange(n), rng.randrange(n)) for _ in range(samples)]
        xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
        for curve in CURVES:
            keys = curve_keys(bits, curve, xs, ys)
            scalar = ((lambda p: hilbert_index_2d(bits, *p)) if curve == "HC"
                      else (lambda p: morton_key(bits, p)))
            require(all(int(k) == scalar(p) for k, p in zip(keys, pts)),
                    "sampled vectorized key differs from the scalar reference")
            checks += samples
    return {"key_checks": checks}


def _local_costs_by_enumeration(order_x, order_y, n):
    """C_L for every rectangle, from run starts along the enumerated order."""
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n + 1)]
    in_y = np.stack([(order_y >= a) & (order_y < b) for a, b in pairs])
    for x1, x2 in pairs:
        inside = in_y & ((order_x >= x1) & (order_x < x2))[None, :]
        starts = inside[:, 0].astype(np.int64) + (inside[:, 1:] & ~inside[:, :-1]).sum(1)
        for (y1, y2), cost in zip(pairs, starts):
            yield (x1, y1, x2, y2), int(cost)


def verify_rectangle_local_cost(max_bits=5, native_bits=3, native_samples=400, seed=20261018):
    """Lemma 4 over every rectangle of every grid up to max_bits."""
    rng, checks, native_checks, square_rows = Random(seed), 0, 0, []
    for bits in range(1, max_bits + 1):
        n = 1 << bits
        for curve in CURVES:
            ox, oy = grid_order(bits, curve)
            maxima, sampled = {}, []
            for rect, cost in _local_costs_by_enumeration(ox, oy, n):
                x1, y1, x2, y2 = rect
                require(cost <= rectangle_local_cost_upper(curve, x2 - x1, y2 - y1),
                        f"Lemma 4 fails for {curve} {rect} at p={bits}: {cost}")
                checks += 1
                if x2 - x1 == y2 - y1:
                    maxima[x2 - x1] = max(maxima.get(x2 - x1, 0), cost)
                if bits <= native_bits or rng.random() < native_samples / (n * n * n * n / 4):
                    sampled.append((rect, cost))
            for (x1, y1, x2, y2), cost in sampled:
                require(analytical_local_cost(bits, curve, ((x1, y1), (x2, y2))) == cost,
                        "native local cost differs from enumeration")
                native_checks += 1
            square_rows.extend({
                "bits": bits, "curve": curve, "side": side, "max_local_cost": value,
                "lemma4_upper": square_local_cost_upper(curve, side), "source": "enumeration",
            } for side, value in sorted(maxima.items()))
    return {"rectangle_checks": checks, "native_crosschecks": native_checks}, square_rows


def square_maxima_native(bits):
    """Maximum C_L over all positions of each square side (native counter)."""
    n, rows = 1 << bits, []
    for curve in CURVES:
        for side in range(1, n + 1):
            best = max(analytical_local_cost(bits, curve, ((x, y), (x + side, y + side)))
                       for x in range(n - side + 1) for y in range(n - side + 1))
            require(best <= square_local_cost_upper(curve, side), "Lemma 4 square bound fails")
            rows.append({"bits": bits, "curve": curve, "side": side, "max_local_cost": best,
                         "lemma4_upper": square_local_cost_upper(curve, side), "source": "native"})
    return rows


def verify_random_rectangles(sample_bits=(8, 12, 16, 24, 32), samples=4000, seed=20261019):
    rng, checks, worst = Random(seed), 0, {}
    for bits in sample_bits:
        n = 1 << bits
        for curve in CURVES:
            for _ in range(samples):
                scale = 1 << rng.randrange(bits + 1)
                wx, wy = rng.randint(1, scale), rng.randint(1, scale)
                if rng.random() < 0.5:
                    wy = wx
                x, y = rng.randint(0, n - wx), rng.randint(0, n - wy)
                cost = analytical_local_cost(bits, curve, ((x, y), (x + wx, y + wy)))
                upper = rectangle_local_cost_upper(curve, wx, wy)
                require(cost <= upper, f"Lemma 4 fails for {curve} at p={bits}")
                worst[curve] = max(worst.get(curve, 0.0), cost / upper)
                checks += 1
    return {"random_rectangle_checks": checks,
            "max_observed_fraction_of_lemma4": {c: round(v, 4) for c, v in worst.items()}}


@lru_cache(maxsize=None)
def rect_costs(bits, curve, rect):
    """(C_L, E_C, T_C) of a nonempty rectangle (x1, y1, x2, y2)."""
    if bits == 0:
        return 1, 0, 0
    query = (rect[:2], rect[2:])
    return (analytical_local_cost(bits, curve, query),
            safe_partition(bits, curve, query, exterior_only=True)["cuts"],
            full_cut_budget(bits, curve, query))


def _coarse_rectangles(bits):
    n = 1 << bits
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n + 1)]
    return [(x1, y1, x2, y2) for x1, x2 in pairs for y1, y2 in pairs]


def verify_coarse_equivalence(max_bits=4, sample_bits=(6, 8, 10, 12), samples=60,
                              seed=20261020):
    """Lemma 3: aligned rectangles have the coarse curve's C_L, E_C and T_C."""
    rng, checks, independent = Random(seed), 0, 0
    for bits in range(1, max_bits + 1):
        orders = {c: list(zip(*map(lambda a: a.tolist(), grid_order(bits, c)))) for c in CURVES}
        for shift in range(1, bits + 1):
            m = 1 << shift
            for coarse in _coarse_rectangles(bits - shift):
                fine = tuple(v * m for v in coarse)
                for curve in CURVES:
                    fine_costs = rect_costs(bits, curve, fine)
                    require(fine_costs == rect_costs(bits - shift, curve, coarse),
                            f"Lemma 3 fails for {curve} {fine} at p={bits}, m={m}")
                    query = (fine[:2], fine[2:])
                    require(decoded_exterior_cuts(orders[curve], query) == fine_costs[1],
                            "transducer E_C differs from the enumerated greedy")
                    checks, independent = checks + 1, independent + 1
    for bits in sample_bits:
        for curve in CURVES:
            for _ in range(samples):
                shift = rng.randint(1, bits)
                q = 1 << (bits - shift)
                x1, y1 = rng.randrange(q), rng.randrange(q)
                coarse = (x1, y1, rng.randint(x1 + 1, q), rng.randint(y1 + 1, q))
                fine = tuple(v << shift for v in coarse)
                require(rect_costs(bits, curve, fine) == rect_costs(bits - shift, curve, coarse),
                        f"Lemma 3 fails for {curve} {fine} at p={bits}")
                checks += 1
    return {"aligned_rectangle_checks": checks, "independent_exterior_checks": independent}


def square_scale_blocks(bits, side, shift):
    """a_j = min(N/m, ceil((w-1)/m)+1): blocks per axis after outward rounding."""
    m = 1 << shift
    return min((1 << bits) >> shift, ceil_div(side - 1, m) + 1)


def rounding_slots(bits, rect):
    """Slot 2j: outward rounding at m=2**j; slot 2j+1: its square completion.

    Each slot is returned as a rectangle of the 2**(bits-j) coarse grid.
    """
    x1, y1, x2, y2 = rect
    square, slots = x2 - x1 == y2 - y1, []
    for shift in range(bits + 1):
        m, top = 1 << shift, (1 << bits) >> shift
        coarse = (x1 >> shift, y1 >> shift, ceil_div(x2, m), ceil_div(y2, m))
        slots.append(("rect", shift, coarse))
        if square:
            side = max(coarse[2] - coarse[0], coarse[3] - coarse[1])
            hx, hy = min(top, coarse[0] + side), min(top, coarse[1] + side)
            slots.append(("square", shift, (hx - side, hy - side, hx, hy)))
        else:
            slots.append(None)
    return slots


def query_geometry(bits, curve, queries):
    """Data-free certificate inputs, plus the Lemma 3/4 and rounding facts."""
    n, count, width = 1 << bits, len(queries), 2 * (bits + 1)
    names = ("rx1", "ry1", "rx2", "ry2", "cl", "ext", "cut")
    geometry = {name: np.zeros((count, width), dtype=np.int64) for name in names}
    geometry["valid"] = np.zeros((count, width), dtype=bool)
    checks = Counter()
    for qi, rect in enumerate(queries):
        x1, y1, x2, y2 = rect
        require(0 <= x1 < x2 <= n and 0 <= y1 < y2 <= n, "expected a nonempty query")
        side = x2 - x1 if x2 - x1 == y2 - y1 else None
        for si, slot in enumerate(rounding_slots(bits, rect)):
            if slot is None:
                continue
            kind, shift, coarse = slot
            m = 1 << shift
            cl, ext, cut = rect_costs(bits - shift, curve, coarse)
            fine = tuple(v * m for v in coarse)
            require(fine[0] <= x1 and fine[1] <= y1 and fine[2] >= x2 and fine[3] >= y2
                    and fine[2] <= n and fine[3] <= n, "rounding is not an enclosing rectangle")
            cw = (coarse[2] - coarse[0], coarse[3] - coarse[1])
            require(cl <= rectangle_local_cost_upper(curve, *cw), "Lemma 4 fails on a slot")
            checks["slot_lemma4"] += 1
            if side is not None:
                blocks = square_scale_blocks(bits, side, shift)
                require(max(cw) <= blocks, "rounded side exceeds a_j")
                if kind == "square":
                    require(cw[0] == cw[1], "square completion is not square")
                    require(cl <= square_local_cost_upper(curve, blocks), "C_L(R_j) > Lambda(a_j)")
                    require(ext <= square_cut_upper(bits - shift), "E_C(R_j) > G(p-j)")
                    checks["square_rounding"] += 1
            for name, value in zip(names, (*fine, cl, ext, cut)):
                geometry[name][qi, si] = value
            geometry["valid"][qi, si] = True
    q = np.array(queries, dtype=np.int64).reshape(-1, 4)
    geometry.update(x1=q[:, 0], y1=q[:, 1], x2=q[:, 2], y2=q[:, 3],
                    wx=q[:, 2] - q[:, 0], wy=q[:, 3] - q[:, 1],
                    square=(q[:, 2] - q[:, 0]) == (q[:, 3] - q[:, 1]),
                    bits=bits, curve=curve, queries=list(queries), checks=checks)
    return geometry


def packed_levels(bits, curve, xs, ys, fanout):
    """Key-sorted records and the MBRs of every non-root level (c=B**t<M)."""
    keys = curve_keys(bits, curve, xs, ys)
    order = np.argsort(keys, kind="stable")
    px, py = np.asarray(xs, dtype=np.int64)[order], np.asarray(ys, dtype=np.int64)[order]
    levels, capacity = [], fanout
    while capacity < len(px):
        starts = np.arange(0, len(px), capacity)
        levels.append({
            "capacity": capacity, "starts": starts,
            "minx": np.minimum.reduceat(px, starts), "maxx": np.maximum.reduceat(px, starts),
            "miny": np.minimum.reduceat(py, starts), "maxy": np.maximum.reduceat(py, starts),
        })
        capacity *= fanout
    return px, py, levels


def theorem_level_bounds(bits, curve, side, answers, records, capacity):
    """Theorem 1 level term (with node cap) and Theorem 2 level term."""
    n = 1 << bits
    side = np.asarray(side, dtype=np.int64)
    answers = np.asarray(answers, dtype=np.int64)
    best = np.full(side.shape, INFINITE, dtype=np.int64)
    for shift in range(bits + 1):
        m = 1 << shift
        blocks = np.minimum(n >> shift, -(-(side - 1) // m) + 1)
        k_j = np.minimum(np.minimum(records, blocks * m), answers + 2 * (blocks * m - side))
        value = (np.minimum(k_j, k_j // capacity + 2 * (SQUARE_SLOPE[curve] * blocks + 1))
                 + square_cut_upper(bits - shift))
        best = np.minimum(best, value)
    finite = np.minimum(ceil_div(records, capacity), best)
    closed = (12 * bits + BETA[curve]
              + np.minimum(answers, answers / capacity + ALPHA[curve] * np.sqrt(side / capacity)))
    return finite, closed


def theorem2_total(bits, curve, side, answers, records, fanout):
    height = 1
    while fanout ** height < records:
        height += 1
    root_free = height - 1
    s = math.sqrt(fanout)
    tail = np.minimum(root_free * np.asarray(answers, dtype=float),
                      np.asarray(answers) / (fanout - 1)
                      + ALPHA[curve] * s / (s - 1) * np.sqrt(np.asarray(side) / fanout))
    return 1 + root_free * (12 * bits + BETA[curve]) + tail


def _previous_levels(geometry, index, answers, fanout, records):
    """Earlier certificate per level: multiscale full-cut/halfspace and k+E_C(Q)."""
    bits, curve = geometry["bits"], geometry["curve"]
    x1, y1, x2, y2 = geometry["queries"][index]
    old = cost_derived_bound(bits, curve, ((x1, y1), (x2, y2)), fanout, int(answers))
    exterior = int(answers) + int(geometry["ext"][index, 0])
    return [min(level["upper"], exterior) for level in old["levels"]]


def evaluate_dataset(geometry, xs, ys, fanout, *, per_rect=False, previous=False,
                     chunk_cells=1 << 22):
    """Actual node reads versus every component bound, for all queries.

    Returns per-query totals and a Counter of violations, which must be empty.
    """
    bits, curve = geometry["bits"], geometry["curve"]
    px, py, levels = packed_levels(bits, curve, xs, ys, fanout)
    records, count = len(px), len(geometry["x1"])
    require(records >= 2 and len(set(px.tolist())) == records == len(set(py.tolist())),
            "expected at least two records with distinct x and distinct y")
    if previous:
        require(records == 1 << bits, "the earlier certificate assumes M=N")
    out = {name: np.ones(count, dtype=np.int64)
           for name in ("reads", "upper_new", "upper_previous", "upper_combined", "theorem1")}
    out["answers"] = np.zeros(count, dtype=np.int64)
    out["theorem2_levels"] = np.ones(count, dtype=float)
    out["bridge_wins"] = np.zeros(count, dtype=np.int64)
    violations, checks = Counter(), Counter()
    step = max(1, chunk_cells // records)
    for lo in range(0, count, step):
        sl = slice(lo, min(count, lo + step))
        x1, y1 = geometry["x1"][sl, None], geometry["y1"][sl, None]
        x2, y2 = geometry["x2"][sl, None], geometry["y2"][sl, None]
        inside = (px >= x1) & (px < x2) & (py >= y1) & (py < y2)
        k = inside.sum(1)
        runs = inside[:, 0].astype(np.int64) + (inside[:, 1:] & ~inside[:, :-1]).sum(1)
        cl, ext, cut = geometry["cl"][sl], geometry["ext"][sl], geometry["cut"][sl]
        valid, square = geometry["valid"][sl], geometry["square"][sl]
        violations["record_runs_exceed_min_k_local_cost"] += int(np.sum(runs > np.minimum(k, cl[:, 0])))
        width_x = geometry["rx2"][sl] - geometry["rx1"][sl]
        width_y = geometry["ry2"][sl] - geometry["ry1"][sl]
        shell = (width_x - geometry["wx"][sl, None]) + (width_y - geometry["wy"][sl, None])
        k_r = np.minimum(np.minimum(records, np.minimum(width_x, width_y)), k[:, None] + shell)
        prev = ([_previous_levels(geometry, i, a, fanout, records)
                 for i, a in zip(range(sl.start, sl.stop), k)] if previous else None)
        level_reads = []
        for t, level in enumerate(levels):
            c, nodes = level["capacity"], len(level["starts"])
            meets = ((level["minx"] < x2) & (level["maxx"] >= x1)
                     & (level["miny"] < y2) & (level["maxy"] >= y1))
            reads = meets.sum(1)
            level_reads.append(reads)
            carrying = np.logical_or.reduceat(inside, level["starts"], axis=1).sum(1)
            violations["lemma1_answer_nodes"] += int(np.sum(carrying > np.minimum(k, k // c + 2 * runs)))
            violations["charging_zero_answer_nodes"] += int(np.sum(reads - carrying > ext[:, 0]))
            full = np.where(valid, -(-k_r // c) + cut, INFINITE).min(1)
            bridge = np.where(valid, np.minimum(k_r, k_r // c + 2 * cl) + ext, INFINITE).min(1)
            upper = np.minimum(nodes, np.minimum(full, bridge))
            violations["certificate_level"] += int(np.sum(reads > upper))
            out["bridge_wins"][sl] += (bridge < np.minimum(nodes, full)).astype(np.int64)
            combined = upper
            if previous:
                old = np.array([row[t] for row in prev], dtype=np.int64)
                violations["previous_certificate_level"] += int(np.sum(reads > old))
                combined = np.minimum(upper, old)
                out["upper_previous"][sl] += old
            out["upper_combined"][sl] += combined
            finite, closed = theorem_level_bounds(bits, curve, geometry["wx"][sl], k, records, c)
            violations["certificate_exceeds_theorem1"] += int(np.sum(square & (upper > finite)))
            violations["theorem1_exceeds_theorem2"] += int(np.sum(square & (finite > closed + TOLERANCE)))
            violations["reads_exceed_theorem2_level"] += int(np.sum(square & (reads > closed + TOLERANCE)))
            out["reads"][sl] += reads
            out["upper_new"][sl] += upper
            out["theorem1"][sl] += finite
            out["theorem2_levels"][sl] += closed
            checks["query_levels"] += len(k)
        if per_rect:
            for s in range(valid.shape[1]):
                live = valid[:, s]
                if not live.any():
                    continue
                inside_r = ((px >= geometry["rx1"][sl, s, None]) & (px < geometry["rx2"][sl, s, None])
                            & (py >= geometry["ry1"][sl, s, None]) & (py < geometry["ry2"][sl, s, None]))
                n_r = inside_r.sum(1)
                runs_r = inside_r[:, 0].astype(np.int64) + (inside_r[:, 1:] & ~inside_r[:, :-1]).sum(1)
                violations["lemma2_shell"] += int(np.sum(live & (n_r > k_r[:, s])))
                violations["record_runs_exceed_slot_local_cost"] += int(np.sum(live & (runs_r > cl[:, s])))
                for level, reads in zip(levels, level_reads):
                    c = level["capacity"]
                    meets = ((level["minx"] < geometry["rx2"][sl, s, None])
                             & (level["maxx"] >= geometry["rx1"][sl, s, None])
                             & (level["miny"] < geometry["ry2"][sl, s, None])
                             & (level["maxy"] >= geometry["ry1"][sl, s, None]))
                    reads_r = meets.sum(1)
                    carrying = np.logical_or.reduceat(inside_r, level["starts"], axis=1).sum(1)
                    violations["lemma2_monotone"] += int(np.sum(live & (reads > reads_r)))
                    violations["corollary1"] += int(np.sum(
                        live & (reads_r > np.minimum(n_r, n_r // c + 2 * cl[:, s]) + ext[:, s])))
                    violations["slot_zero_answer_nodes"] += int(np.sum(live & (reads_r - carrying > ext[:, s])))
                    violations["slot_full_cut"] += int(np.sum(live & (reads_r > -(-n_r // c) + cut[:, s])))
                    checks["slot_levels"] += int(live.sum())
        out["answers"][sl] = k
    totals_new = out["upper_new"]
    violations["total_reads_exceed_certificate"] += int(np.sum(out["reads"] > totals_new))
    sq = geometry["square"]
    total2 = theorem2_total(bits, curve, geometry["wx"], out["answers"], records, fanout)
    violations["theorem2_levels_exceed_closed"] += int(np.sum(sq & (out["theorem2_levels"] > total2 + TOLERANCE)))
    out["theorem2"] = total2
    out["records"], out["levels"] = records, len(levels)
    if not previous:
        out["upper_previous"] = None
    return out, +violations, checks


def _close_enough(lower, upper):
    return lower <= upper + TOLERANCE + 1e-12 * np.abs(upper)


def verify_closed_form_algebra(exhaustive_bits=9, sample_bits=(12, 16, 20, 24, 32, 40),
                               samples=2000, fanouts=(2, 3, 4, 8, 16, 64), seed=20261023):
    """Theorem 1 <= Theorem 2 per level and in total, with no data (pure algebra)."""
    rng = np.random.default_rng(seed)
    checks, tightest = Counter(), {curve: 0.0 for curve in CURVES}
    for bits in (*range(1, exhaustive_bits + 1), *sample_bits):
        n = 1 << bits
        if bits <= exhaustive_bits:
            sides = np.arange(1, n + 1, dtype=np.int64)
        else:
            special = [v for i in range(bits + 1)
                       for v in ((1 << i) - 1, 1 << i, (1 << i) + 1, 3 << i) if 1 <= v <= n]
            sides = np.unique(np.concatenate([np.array(special, dtype=np.int64),
                                              rng.integers(1, n + 1, samples, dtype=np.int64)]))
        for records in sorted({r for r in (2, 3, n // 2 + 1, n) if 2 <= r <= n}):
            cap = np.minimum(sides, records)
            answers = np.concatenate([np.zeros_like(cap), np.minimum(cap, 1), cap, cap // 2,
                                      (rng.random(len(cap)) * (cap + 1)).astype(np.int64)])
            side = np.tile(sides, 5)
            for curve in CURVES:
                for fanout in fanouts:
                    finite_total = np.ones(len(side), dtype=np.int64)
                    closed_total = np.ones(len(side), dtype=float)
                    capacity = fanout
                    while capacity < records:
                        finite, closed = theorem_level_bounds(bits, curve, side, answers,
                                                              records, capacity)
                        require(bool(np.all(_close_enough(finite, closed))),
                                f"Theorem 1 level exceeds Theorem 2 ({curve}, p={bits}, B={fanout})")
                        tightest[curve] = max(tightest[curve], float(np.max(finite / closed)))
                        finite_total += finite
                        closed_total += closed
                        checks["level_checks"] += len(side)
                        capacity *= fanout
                    total = theorem2_total(bits, curve, side, answers, records, fanout)
                    require(bool(np.all(_close_enough(closed_total, total))),
                            f"level sum exceeds the closed form ({curve}, p={bits}, B={fanout})")
                    checks["total_checks"] += len(side)
    return {"closed_form_level_checks": checks["level_checks"],
            "closed_form_total_checks": checks["total_checks"],
            "max_theorem1_over_theorem2_level": {c: round(v, 9) for c, v in tightest.items()}}


FAMILY_READS = {"HC": (2, 4, 8, 14, 21, 29, 41), "ZC": (3, 8, 16, 27, 43, 63, 86)}
FAMILY_NAMES = {"HC": "positive_shift", "ZC": "reflected_shift"}


def family_lower_bound(curve, exponent):
    """Proved read lower bound of the constructive families (exponent h >= 3)."""
    h = exponent
    return 1 + (3 * (h - 3) * (h - 2) / 8 if curve == "HC" else (h - 3) * (h - 2) / 4)


def verify_lower_bound_families(max_exponent=8, explicit_exponent=6):
    """Empty one-cell queries with Theta(h^2) reads; certificates must stay valid."""
    rows = []
    for curve in CURVES:
        for exponent in range(2, max_exponent + 1):
            n, slope, shift, point, family_curve = family_parameters(exponent, FAMILY_NAMES[curve])
            require(family_curve == curve, "family/curve mismatch")
            xs = np.arange(n, dtype=np.int64)
            ys = (slope * xs + shift) % n
            query = (point[0], point[1], point[0] + 1, point[1] + 1)
            geometry = query_geometry(2 * exponent, curve, [query])
            out, violations, _ = evaluate_dataset(geometry, xs, ys, 4, previous=True)
            require(not violations, f"family violation {dict(violations)}")
            reads = int(out["reads"][0])
            require(int(out["answers"][0]) == 0, "family query is not empty")
            require(reads == FAMILY_READS[curve][exponent - 2], "family reads changed")
            if exponent >= 3:
                require(reads >= family_lower_bound(curve, exponent), "family lower bound fails")
            explicit = None
            if exponent <= explicit_exponent:
                _, explicit_query, root = materialized_family(exponent, FAMILY_NAMES[curve], curve)
                require(explicit_query == (point, (point[0] + 1, point[1] + 1)), "query mismatch")
                explicit = explicit_reads(root, explicit_query)
                require(explicit == reads, "explicit FIFO tree disagrees with the evaluator")
            rows.append({
                "curve": curve, "exponent_h": exponent, "bits": 2 * exponent, "records": n,
                "fanout": 4, "query_x": point[0], "query_y": point[1], "answers": 0,
                "actual_reads": reads, "explicit_tree_reads": explicit,
                "proved_lower": (round(family_lower_bound(curve, exponent), 3)
                                 if exponent >= 3 else None),
                "certificate_upper": int(out["upper_new"][0]),
                "previous_certificate_upper": int(out["upper_previous"][0]),
                "theorem1_upper": int(out["theorem1"][0]),
                "theorem2_upper": round(float(out["theorem2"][0]), 3),
            })
    return rows


def _partial_permutations(n, records):
    for columns in itertools.combinations(range(n), records):
        for rows in itertools.combinations(range(n), records):
            for perm in itertools.permutations(rows):
                yield np.array(columns, dtype=np.int64), np.array(perm, dtype=np.int64)


def _random_partial(n, records, rng):
    columns = np.sort(rng.choice(n, records, replace=False))
    return columns.astype(np.int64), rng.choice(n, records, replace=False).astype(np.int64)


def small_dataset_plan(quick=False, seed=20261021):
    """(bits, family, records, xs, ys, per_rect) for the small-grid sweep."""
    rng = np.random.default_rng(seed)
    scale = 0.1 if quick else 1.0
    take = lambda count: max(2, int(count * scale))
    plan = []
    for records in (2, 3, 4):
        for xs, ys in _partial_permutations(4, records):
            plan.append((2, "partial_all", records, xs, ys, True))
    for records in (5, 6):
        perms = list(itertools.permutations(range(records)))
        if quick:
            perms = [perms[i] for i in rng.choice(len(perms), take(60), replace=False)]
        for perm in perms:
            plan.append((3, "rank_all", records, np.arange(records), np.array(perm), True))
    for records in (7, 8):
        for _ in range(take(150)):
            plan.append((3, "rank_sampled", records, np.arange(records), rng.permutation(records), True))
    for records in range(2, 8):
        for _ in range(take(40)):
            plan.append((3, "partial_sampled", records, *_random_partial(8, records, rng), True))
    for records, family in ((16, "rank_sampled"), (12, "rank_sampled"), (11, "partial_sampled")):
        for index in range(take(6) if not quick else 1):
            if family == "rank_sampled":
                xs, ys = np.arange(records), rng.permutation(records)
            else:
                xs, ys = _random_partial(16, records, rng)
            plan.append((4, family, records, xs, ys, index < 2))
    return plan


def verify_small_datasets(quick=False, fanouts=(2, 3, 4)):
    """All rectangles of the 2**p grid, p<=4, on exhaustive and sampled datasets."""
    plan = small_dataset_plan(quick)
    geometry = {(bits, curve): query_geometry(bits, curve, _coarse_rectangles(bits))
                for bits in sorted({row[0] for row in plan}) for curve in CURVES}
    groups, totals, checks = {}, Counter(), Counter()
    for bits, family, records, xs, ys, per_rect in plan:
        previous = records == 1 << bits
        for curve in CURVES:
            for fanout in fanouts:
                out, violations, ck = evaluate_dataset(geometry[bits, curve], xs, ys, fanout,
                                                       per_rect=per_rect, previous=previous)
                totals.update(violations)
                checks.update(ck)
                key = (bits, family, records, curve, fanout)
                row = groups.setdefault(key, {
                    "bits": bits, "family": family, "records": records, "curve": curve,
                    "fanout": fanout, "datasets": 0, "queries": 0, "violations": 0,
                    "bridge_win_levels": 0, "max_reads": 0, "max_reads_over_certificate": 0.0,
                    "strictly_below_previous": 0, "above_previous": 0})
                row["datasets"] += 1
                row["queries"] += len(out["reads"])
                row["violations"] += sum(violations.values())
                row["bridge_win_levels"] += int(out["bridge_wins"].sum())
                row["max_reads"] = max(row["max_reads"], int(out["reads"].max()))
                row["max_reads_over_certificate"] = max(
                    row["max_reads_over_certificate"],
                    round(float((out["reads"] / out["upper_new"]).max()), 6))
                if previous:
                    row["strictly_below_previous"] += int(np.sum(out["upper_new"] < out["upper_previous"]))
                    row["above_previous"] += int(np.sum(out["upper_new"] > out["upper_previous"]))
    require(not totals, f"small-dataset violations: {dict(totals)}")
    summary = {"small_datasets": len(plan), "small_query_levels": checks["query_levels"],
               "small_slot_levels": checks["slot_levels"],
               "small_tree_evaluations": len(plan) * len(CURVES) * len(fanouts)}
    return summary, list(groups.values())


STUDY_DATA = ("uniform", "clustered", "correlated", "rank_three_quarters")


def _ranks(values):
    ranks = np.empty(len(values), dtype=np.int64)
    ranks[np.argsort(values, kind="stable")] = np.arange(len(values))
    return ranks


def make_dataset(name, bits, rng):
    """Rank-space records: distinct x and distinct y on the 2**bits grid."""
    n = 1 << bits
    if name == "uniform":
        return np.arange(n, dtype=np.int64), rng.permutation(n).astype(np.int64)
    if name == "rank_three_quarters":
        m = 3 * n // 4
        return np.arange(m, dtype=np.int64), rng.permutation(m).astype(np.int64)
    if name == "clustered":
        centers, spread = rng.random((8, 2)), rng.uniform(0.01, 0.05, 8)
        label = rng.integers(0, 8, n)
        points = centers[label] + rng.normal(size=(n, 2)) * spread[label, None]
    elif name == "correlated":
        base = rng.random(n)
        points = np.column_stack([base, base + 0.05 * rng.normal(size=n)])
    else:
        raise ValueError(f"unknown dataset {name}")
    return _ranks(points[:, 0]), _ranks(points[:, 1])


def study_queries(bits, rng, positions=3, rectangles=200):
    """Squares of every size class at adversarial and random positions, plus rectangles."""
    n, queries, tags, seen = 1 << bits, [], [], set()

    def add(query, tag):
        if query not in seen:
            seen.add(query)
            queries.append(query)
            tags.append(tag)

    sides = sorted({v for i in range(bits + 1)
                    for v in ((1 << i) - 1, 1 << i, (1 << i) + 1, 3 << i) if 1 <= v <= n})
    for w in sides:
        top, aligned = n - w, 1 << max(0, (w - 1).bit_length())
        for tag, corner in (("origin", 0), ("center", min(top, max(0, n // 2 - w // 2))),
                            ("straddle", min(top, aligned - 1))):
            add((corner, corner, corner + w, corner + w), tag)
        for x, y in rng.integers(0, top + 1, size=(positions, 2)):
            add((int(x), int(y), int(x) + w, int(y) + w), "random")
    for _ in range(rectangles):
        wx, wy = (int(min(n, max(1, round(2 ** rng.uniform(0, bits))))) for _ in range(2))
        if wx == wy:
            continue
        x, y = int(rng.integers(0, n - wx + 1)), int(rng.integers(0, n - wy + 1))
        add((x, y, x + wx, y + wy), "rectangle")
    return queries, tags


def side_bucket(bits, side):
    if side * side * side * side <= 1 << bits:
        return "w<=N^(1/4)"
    if side * side <= 1 << bits:
        return "N^(1/4)<w<=N^(1/2)"
    return "N^(1/2)<w<=N/4" if 4 * side <= 1 << bits else "w>N/4"


def seeded_study(bits_list=(10, 12, 14, 16), data=STUDY_DATA, fanouts=(2, 4, 8, 16),
                 seed=20261022, positions=3, rectangles=200):
    rows, totals = [], Counter()
    for bits in bits_list:
        queries, tags = study_queries(bits, np.random.default_rng([seed, bits]), positions, rectangles)
        geometry = {curve: query_geometry(bits, curve, queries) for curve in CURVES}
        for name in data:
            xs, ys = make_dataset(name, bits, np.random.default_rng([seed, bits, STUDY_DATA.index(name)]))
            previous = len(xs) == 1 << bits
            for curve in CURVES:
                for fanout in fanouts:
                    out, violations, _ = evaluate_dataset(geometry[curve], xs, ys, fanout,
                                                          previous=previous)
                    totals.update(violations)
                    for i, ((x1, y1, x2, y2), tag) in enumerate(zip(queries, tags)):
                        square = x2 - x1 == y2 - y1
                        rows.append({
                            "bits": bits, "data": name, "records": len(xs), "curve": curve,
                            "fanout": fanout, "levels": out["levels"],
                            "kind": "square" if square else "rectangle", "position": tag,
                            "side_bucket": side_bucket(bits, x2 - x1) if square else "",
                            "x1": x1, "y1": y1, "width_x": x2 - x1, "width_y": y2 - y1,
                            "answers": int(out["answers"][i]), "actual_reads": int(out["reads"][i]),
                            "certificate_upper": int(out["upper_new"][i]),
                            "previous_upper": int(out["upper_previous"][i]) if previous else "",
                            "combined_upper": int(out["upper_combined"][i]),
                            "theorem1_upper": int(out["theorem1"][i]) if square else "",
                            "theorem2_upper": round(float(out["theorem2"][i]), 3) if square else "",
                            "bridge_win_levels": int(out["bridge_wins"][i]),
                        })
    require(not totals, f"seeded-study violations: {dict(totals)}")
    return rows


def _ratio_stats(prefix, values):
    return {f"{prefix}_median": round(float(np.median(values)), 4),
            f"{prefix}_p95": round(float(np.quantile(values, 0.95)), 4),
            f"{prefix}_max": round(float(np.max(values)), 4)}


def summarize_study(rows, keys):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    table = []
    for key, items in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        entry = dict(zip(keys, key))
        entry.update(queries=len(items), median_answers=float(np.median([r["answers"] for r in items])))
        for name in ("certificate_upper", "combined_upper", "theorem1_upper", "theorem2_upper"):
            have = [r for r in items if r[name] != ""]
            if have:
                entry.update(_ratio_stats(name.replace("_upper", "_over_reads"), np.array(
                    [r[name] / r["actual_reads"] for r in have], dtype=float)))
        have = [r for r in items if r["previous_upper"] != ""]
        if have:
            reads = np.array([r["actual_reads"] for r in have], dtype=float)
            new = np.array([r["certificate_upper"] for r in have], dtype=float)
            old = np.array([r["previous_upper"] for r in have], dtype=float)
            comb = np.array([r["combined_upper"] for r in have], dtype=float)
            entry.update(_ratio_stats("previous_over_reads", old / reads))
            entry.update(fraction_new_below_previous=round(float(np.mean(new < old)), 4),
                         fraction_new_above_previous=round(float(np.mean(new > old)), 4),
                         **_ratio_stats("combined_over_previous", comb / old))
        entry["fraction_with_bridge_win"] = round(
            float(np.mean([r["bridge_win_levels"] > 0 for r in items])), 4)
        table.append(entry)
    fields = list(dict.fromkeys(key for entry in table for key in entry))
    return [{key: entry.get(key, "") for key in fields} for entry in table]


SOURCES = (
    "tools/rankspace_square_bound_poc.py", "tests/test_rankspace_square_bound_poc.py",
    "docs/rankspace-square-bound.md", "tools/cost_derived_bounds_poc.py",
    "tools/exterior_cost_bound_poc.py", "tools/hc_zc_bound_comparison_poc.py",
    "tools/hilbert_cost_2d_reference.py", "tools/rankspace_worstcase_poc.py",
    "tools/sfc_cost_2d.py", "tools/sfc_mbr_partition_poc.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quick", action="store_true", help="reduced sweep for smoke runs")
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("choose a new or empty output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    quick = args.quick
    checks = dict(verify_keys(**({"max_bits": 4, "samples": 300} if quick else {})))
    lemma4, square_rows = verify_rectangle_local_cost(max_bits=4 if quick else 5)
    checks.update(lemma4)
    if not quick:
        square_rows.extend(square_maxima_native(7))
    checks.update(verify_random_rectangles(samples=500 if quick else 4000))
    checks.update(verify_coarse_equivalence(max_bits=3 if quick else 4))
    checks.update(verify_closed_form_algebra(**(
        {"exhaustive_bits": 6, "sample_bits": (12, 20, 40), "samples": 300} if quick else {})))
    families = verify_lower_bound_families(max_exponent=6 if quick else 8,
                                           explicit_exponent=5 if quick else 6)
    small, small_rows = verify_small_datasets(quick=quick)
    checks.update(small)
    study = seeded_study(**({"bits_list": (10, 12), "fanouts": (2, 4), "positions": 1,
                             "rectangles": 40} if quick else {}))
    checks["seeded_query_trees"] = len(study)
    tables = {
        "square_local_cost_maxima.csv": square_rows,
        "lower_bound_families.csv": families,
        "small_datasets.csv": small_rows,
        "study_queries.csv": study,
        "study_summary.csv": summarize_study(study, ("bits", "data", "curve", "fanout", "kind")),
        "study_by_side.csv": summarize_study(study, ("curve", "fanout", "kind", "side_bucket")),
    }
    for name, rows in tables.items():
        write_csv(args.output / name, rows)
    summary = {
        "claim": "docs/rankspace-square-bound.md: Lemmas 1-4, Corollary 1, the computable "
                 "certificate, and Theorems 1-2 hold on every finite case checked",
        "mode": "quick" if quick else "full",
        "model": "rank-space records (distinct x and y) on the 2**p grid; consecutive key-order "
                 "packing with B**t records per level-t node; reads = 1 + non-root nodes whose "
                 "MBR meets the half-open query",
        "constants": {"alpha": ALPHA, "beta": BETA, "square_local_cost_slope": SQUARE_SLOPE,
                      "exterior_square_upper": "G(p)=max(0,12p-9)"},
        "violations": 0,
        "checks": checks,
        "previous_certificate": "cost_derived_bound levels capped by k+E_C(Q); M=N only. "
                                "It is lower than the new certificate only on its "
                                "half-space special cases, so eq:refined_bound keeps the minimum",
        "not_claimed": "finite checks do not prove the theorems; constants are proof constants, "
                       "not fitted or sharp; no runtime or physical-I/O claim",
        "source_sha256": {name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                          for name in SOURCES},
        "result_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sorted(args.output.iterdir()) if path.is_file()},
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), **checks}, indent=2))


if __name__ == "__main__":
    main()
