"""Verified exact cost formulas for LEX, Morton (ZC), and Hilbert curves.

This module is intentionally small and test-oriented.  It implements the
closed forms and exact algorithms used in docs/sfc-costs-nd.md, plus brute-force
oracles that enumerate curve orders for small grids.
"""

from __future__ import annotations

import argparse
import itertools
import random
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.hilbert_cost_2d_reference import hilbert_index_2d
from tools.hilbert_cost_nd_reference import (
    HilbertAnalyticalPatternND,
    _reference_child_rules,
    reference_crossings,
    reference_point,
)
from tools.sfc_cost_2d import analytical_cost_pair as analytical_cost_pair_2d
from tools.sfc_cost_2d import analytical_crossings_reference as analytical_crossings_2d
from tools.sfc_cost_2d import morton_key as morton_key_2d

Point = Tuple[int, ...]
Box = Tuple[Point, Point]
Curve = str

CURVES = ("LEX", "ZC", "HC")


def side(p: int) -> int:
    return 1 << p


def volume(box: Box) -> int:
    result = 1
    for lo, hi in zip(*box):
        result *= hi - lo
    return result


def contains(box: Box, point: Point) -> bool:
    return all(lo <= value < hi for lo, hi, value in zip(*box, point))


def boxes(p: int, d: int) -> Iterable[Box]:
    n = side(p)
    intervals = [(lo, hi) for lo in range(n + 1) for hi in range(lo + 1, n + 1)]
    for axes in itertools.product(intervals, repeat=d):
        yield tuple(lo for lo, _ in axes), tuple(hi for _, hi in axes)


def lex_key(p: int, point: Point) -> int:
    n = side(p)
    result = 0
    for value in point:
        result = result * n + value
    return result


def morton_key(p: int, point: Point) -> int:
    result = 0
    d = len(point)
    for bit in range(p):
        for axis, value in enumerate(point):
            result |= ((value >> bit) & 1) << (bit * d + axis)
    return result


def hilbert_key(p: int, point: Point) -> int:
    d = len(point)
    if d == 2:
        return hilbert_index_2d(p, point[0], point[1])
    # Small-grid inverse table, used only by brute-force checks.
    return _hilbert_rank_table(p, d)[point]


@lru_cache(maxsize=None)
def _hilbert_rank_table(p: int, d: int) -> dict[Point, int]:
    return {reference_point(p, d, dist): dist for dist in range(1 << (p * d))}


@lru_cache(maxsize=None)
def order(p: int, d: int, curve: Curve) -> Tuple[Point, ...]:
    pts = tuple(itertools.product(range(side(p)), repeat=d))
    if curve == "LEX":
        return pts
    if curve == "ZC":
        return tuple(sorted(pts, key=lambda pt: morton_key(p, pt)))
    if curve == "HC":
        return tuple(reference_point(p, d, dist) for dist in range(1 << (p * d)))
    raise ValueError(curve)


@dataclass(frozen=True)
class Costs:
    x: int
    local: int
    global_span: int
    key_min: int | None
    key_max: int | None


def brute_costs(p: int, d: int, curve: Curve, box: Box) -> Costs:
    seq = order(p, d, curve)
    inside = [contains(box, pt) for pt in seq]
    keys = [idx for idx, flag in enumerate(inside) if flag]
    x_count = sum(a != b for a, b in zip(inside, inside[1:]))
    runs = 0
    previous = None
    for key in keys:
        if previous is None or key != previous + 1:
            runs += 1
        previous = key
    return Costs(x_count, runs, keys[-1] - keys[0] + 1 if keys else 0, keys[0] if keys else None, keys[-1] if keys else None)


def brute_cut(p: int, d: int, curve: Curve, axis: int, boundary: int) -> int:
    seq = order(p, d, curve)
    return sum((a[axis] < boundary) != (b[axis] < boundary) for a, b in zip(seq, seq[1:]))


def endpoint_relation(x_count: int, p: int, d: int, curve: Curve, box: Box) -> int:
    seq = order(p, d, curve)
    return (x_count + int(contains(box, seq[0])) + int(contains(box, seq[-1]))) // 2


# LEX -----------------------------------------------------------------------


def lex_cut(p: int, d: int, axis: int, boundary: int) -> int:
    if boundary <= 0 or boundary >= side(p):
        return 0
    return 2 * (side(p) ** axis) - 1


def lex_local(p: int, d: int, box: Box) -> int:
    if volume(box) == 0:
        return 0
    n = side(p)
    lo, hi = box
    last_nonfull = -1
    for axis in range(d - 1, -1, -1):
        if not (lo[axis] == 0 and hi[axis] == n):
            last_nonfull = axis
            break
    if last_nonfull == -1:
        return 1
    result = 1
    for axis in range(last_nonfull):
        result *= hi[axis] - lo[axis]
    return result


def lex_global(p: int, box: Box) -> int:
    if volume(box) == 0:
        return 0
    lo, hi = box
    return lex_key(p, tuple(value - 1 for value in hi)) - lex_key(p, lo) + 1


def lex_costs(p: int, d: int, box: Box) -> Costs:
    if volume(box) == 0:
        return Costs(0, 0, 0, None, None)
    local = lex_local(p, d, box)
    seq = order(p, d, "LEX")
    x_count = 2 * local - int(contains(box, seq[0])) - int(contains(box, seq[-1]))
    key_min = lex_key(p, box[0])
    key_max = lex_key(p, tuple(value - 1 for value in box[1]))
    return Costs(x_count, local, key_max - key_min + 1, key_min, key_max)


# ZC ------------------------------------------------------------------------


def _ap_bounds(low: int, high: int, step: int, offset: int, count: int) -> tuple[int, int]:
    first = max(0, (low - offset + step - 1) // step)
    last = min(count - 1, (high - 1 - offset) // step)
    return first, last


def _ap_count(low: int, high: int, step: int, offset: int, count: int) -> int:
    first, last = _ap_bounds(low, high, step, offset, count)
    return max(0, last - first + 1)


def _ap_pair_count(low: int, high: int, step: int, off_a: int, off_b: int, count: int) -> int:
    a0, a1 = _ap_bounds(low, high, step, off_a, count)
    b0, b1 = _ap_bounds(low, high, step, off_b, count)
    return max(0, min(a1, b1) - max(a0, b0) + 1)


def zc_cut(p: int, d: int, axis: int, boundary: int) -> int:
    n = side(p)
    if boundary <= 0 or boundary >= n:
        return 0
    rho = (boundary & -boundary).bit_length() - 1
    total = n ** (d - 1) // (1 << (rho * (d - 1) + axis))
    for mover in range(axis + 1, d):
        for bit in range(rho, p):
            total += n ** (d - 1) // (1 << (bit * (d - 1) + mover))
    for mover in range(axis):
        for bit in range(rho + 1, p):
            total += n ** (d - 1) // (1 << (bit * (d - 1) + mover + 1))
    return total


def zc_total_cuts(p: int, d: int) -> int:
    n = side(p)
    total = 0
    for mover in range(d):
        for bit in range(p):
            steps = n ** d // (1 << (bit * d + mover + 1))
            distance = 1 + mover * ((1 << (bit + 1)) - 1) + (d - mover - 1) * ((1 << bit) - 1)
            total += steps * distance
    return total


def zc_crossings(p: int, d: int, box: Box) -> int:
    if volume(box) == 0:
        return 0
    n = side(p)
    lo, hi = box
    total = 0
    for bit in range(p):
        for mover in range(d):
            end_counts = []
            start_counts = []
            both_counts = []
            for axis in range(d):
                if axis < mover:
                    step = 1 << (bit + 1)
                    start_off, end_off = step - 1, 0
                elif axis == mover:
                    step = 1 << (bit + 1)
                    start_off, end_off = (1 << bit) - 1, 1 << bit
                else:
                    step = 1 << bit
                    start_off, end_off = step - 1, 0
                count = n // step
                end_counts.append(_ap_count(lo[axis], hi[axis], step, end_off, count))
                start_counts.append(_ap_count(lo[axis], hi[axis], step, start_off, count))
                both_counts.append(_ap_pair_count(lo[axis], hi[axis], step, start_off, end_off, count))
            end_in = start_in = both_in = 1
            for a, b, c in zip(end_counts, start_counts, both_counts):
                end_in *= a
                start_in *= b
                both_in *= c
            total += end_in + start_in - 2 * both_in
    return total


def zc_global(p: int, box: Box) -> int:
    if volume(box) == 0:
        return 0
    return morton_key(p, tuple(value - 1 for value in box[1])) - morton_key(p, box[0]) + 1


def zc_costs(p: int, d: int, box: Box) -> Costs:
    if volume(box) == 0:
        return Costs(0, 0, 0, None, None)
    x_count = zc_crossings(p, d, box)
    local = endpoint_relation(x_count, p, d, "ZC", box)
    key_min = morton_key(p, box[0])
    key_max = morton_key(p, tuple(value - 1 for value in box[1]))
    return Costs(x_count, local, key_max - key_min + 1, key_min, key_max)


# HC ------------------------------------------------------------------------


def hc_crossings(p: int, d: int, box: Box) -> int:
    if volume(box) == 0:
        return 0
    return HilbertAnalyticalPatternND(p, d).count(box)


def hc_cut(p: int, d: int, axis: int, boundary: int) -> int:
    n = side(p)
    if boundary <= 0 or boundary >= n:
        return 0
    lo = [0] * d
    hi = [n] * d
    hi[axis] = boundary
    return hc_crossings(p, d, (tuple(lo), tuple(hi)))


def _child_intersection_to_local(box: Box, quadrant: Point, rule, half: int) -> Box | None:
    lo, hi = box
    child_lo = [0] * len(lo)
    child_hi = [0] * len(lo)
    for axis, source in enumerate(rule.permutation):
        a = max(lo[axis], quadrant[axis] * half) - quadrant[axis] * half
        b = min(hi[axis], (quadrant[axis] + 1) * half) - quadrant[axis] * half
        if a >= b:
            return None
        if (rule.flips >> axis) & 1:
            child_lo[source], child_hi[source] = half - b, half - a
        else:
            child_lo[source], child_hi[source] = a, b
    return tuple(child_lo), tuple(child_hi)


def hc_extreme(p: int, d: int, box: Box, find_min: bool) -> int:
    if volume(box) == 0:
        raise ValueError("empty box")
    rules = _reference_child_rules(d)
    current = box
    result = 0
    side_len = side(p)
    for _level in range(p, 0, -1):
        half = side_len // 2
        child_volume = half ** d
        ranks = range(1 << d) if find_min else range((1 << d) - 1, -1, -1)
        for rank in ranks:
            quadrant, rule = rules[rank]
            child = _child_intersection_to_local(current, quadrant, rule, half)
            if child is not None:
                result += rank * child_volume
                current = child
                side_len = half
                break
        else:  # pragma: no cover
            raise AssertionError("intersecting parent has no intersecting child")
    return result


def hc_costs(p: int, d: int, box: Box) -> Costs:
    if volume(box) == 0:
        return Costs(0, 0, 0, None, None)
    x_count = hc_crossings(p, d, box)
    local = endpoint_relation(x_count, p, d, "HC", box)
    key_min = hc_extreme(p, d, box, True)
    key_max = hc_extreme(p, d, box, False)
    return Costs(x_count, local, key_max - key_min + 1, key_min, key_max)


def analytical_costs(p: int, d: int, curve: Curve, box: Box) -> Costs:
    if curve == "LEX":
        return lex_costs(p, d, box)
    if curve == "ZC":
        return zc_costs(p, d, box)
    if curve == "HC":
        return hc_costs(p, d, box)
    raise ValueError(curve)


def analytical_cut(p: int, d: int, curve: Curve, axis: int, boundary: int) -> int:
    if curve == "LEX":
        return lex_cut(p, d, axis, boundary)
    if curve == "ZC":
        return zc_cut(p, d, axis, boundary)
    if curve == "HC":
        return hc_cut(p, d, axis, boundary)
    raise ValueError(curve)


def check_case(p: int, d: int, curve: Curve, box: Box) -> None:
    actual = analytical_costs(p, d, curve, box)
    expected = brute_costs(p, d, curve, box)
    if actual != expected:
        raise AssertionError((p, d, curve, box, actual, expected))
    if curve == "HC":
        ref_x = reference_crossings(p, d, box)
        if actual.x != ref_x:
            raise AssertionError(("hc-ref", p, d, box, actual.x, ref_x))
    if d == 2:
        q2 = ((box[0][0], box[0][1]), (box[1][0], box[1][1]))
        if curve == "ZC":
            if morton_key(p, box[0]) != morton_key_2d(p, q2[0]):
                raise AssertionError("2D Morton convention mismatch")
        if curve in {"LEX", "ZC", "HC"}:
            local2, global2 = analytical_cost_pair_2d(p, curve, q2)
            if (actual.local, actual.global_span) != (local2, global2):
                raise AssertionError(("2d-cost", p, curve, box, actual, (local2, global2)))
            x2 = analytical_crossings_2d(p, curve, q2)
            if actual.x != x2:
                raise AssertionError(("2d-x", p, curve, box, actual.x, x2))


def check_cut(p: int, d: int, curve: Curve, axis: int, boundary: int) -> None:
    actual = analytical_cut(p, d, curve, axis, boundary)
    expected = brute_cut(p, d, curve, axis, boundary)
    if actual != expected:
        raise AssertionError(("cut", p, d, curve, axis, boundary, actual, expected))


def run_verification() -> list[tuple[str, int]]:
    summary: list[tuple[str, int]] = []
    for d, max_p in ((2, 4), (3, 3), (4, 2)):
        box_cases = 0
        cut_cases = 0
        for p in range(1, max_p + 1):
            for curve in CURVES:
                for box in boxes(p, d):
                    check_case(p, d, curve, box)
                    box_cases += 1
                cut_sum = 0
                for axis in range(d):
                    for boundary in range(side(p) + 1):
                        check_cut(p, d, curve, axis, boundary)
                        cut_sum += analytical_cut(p, d, curve, axis, boundary)
                        cut_cases += 1
                if curve == "ZC" and cut_sum != zc_total_cuts(p, d):
                    raise AssertionError(("zc-total", p, d, cut_sum, zc_total_cuts(p, d)))
                if curve == "HC" and cut_sum != side(p) ** d - 1:
                    raise AssertionError(("hc-total", p, d, cut_sum, side(p) ** d - 1))
        summary.append((f"exhaustive d={d} p<= {max_p} box-cost curve-cases", box_cases))
        summary.append((f"exhaustive d={d} p<= {max_p} cut curve-cases", cut_cases))
    rng = random.Random(20261016)
    random_cases = 0
    random_cut_checks = 0
    for d, p, repeats in ((3, 5, 200), (4, 3, 200), (5, 2, 200)):
        n = side(p)
        for curve in CURVES:
            for _ in range(repeats):
                lows = []
                highs = []
                for _axis in range(d):
                    a = rng.randrange(n)
                    b = rng.randrange(a + 1, n + 1)
                    lows.append(a)
                    highs.append(b)
                check_case(p, d, curve, (tuple(lows), tuple(highs)))
                for axis in range(d):
                    check_cut(p, d, curve, axis, rng.randrange(n + 1))
                    random_cut_checks += 1
                random_cases += 1
    summary.append(("seeded random box-cost curve-cases", random_cases))
    summary.append(("seeded random cut checks", random_cut_checks))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        for name, count in run_verification():
            print(f"{name}: {count}")
        print("mismatches: 0")


if __name__ == "__main__":
    main()
