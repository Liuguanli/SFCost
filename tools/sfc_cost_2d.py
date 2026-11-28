"""Shared exact 2D grid costs and an explicit ordered-record reference.

The local/global helpers were extracted from paper/generate_demos.py.
They count grid structure, not records, row groups, or physical I/O.
``summarize`` instead scans the supplied sequence and is a reference method.

``analytical_crossings`` and ``analytical_boundary_crossings`` count endpoint
membership changes (X). An outside-to-outside passage contributes zero.
``analytical_boundary_intersections`` is a separate geometric diagnostic that
includes such passages. It must not be used as a crossing or local-run count.
Production crossings use sfc_crossings' C core. The independently callable
``*_reference`` functions retain the original Python algorithms.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Sequence, Tuple

from tools.hilbert_cost_2d_reference import (
    CANONICAL_CHILDREN,
    D4_NAMES,
    HILBERT_CHILD_STATES,
    HilbertAnalyticalPattern2D,
    _transform_point,
)


Point = Tuple[int, int]
Query = Tuple[Point, Point]


@dataclass(frozen=True)
class Costs:
    keys: Tuple[int, ...]
    intervals: Tuple[Tuple[int, int], ...]
    crossings: int

    @property
    def local(self) -> int:
        return len(self.intervals)

    @property
    def global_span(self) -> int:
        return self.keys[-1] - self.keys[0] + 1 if self.keys else 0

    def record(self) -> Dict[str, object]:
        return {
            "volume": len(self.keys),
            "crossings": self.crossings,
            "local_cost": self.local,
            "global_cost": self.global_span,
            "key_min": self.keys[0] if self.keys else None,
            "key_max": self.keys[-1] if self.keys else None,
            "intervals": self.intervals,
        }


def contains(point: Point, query: Query) -> bool:
    (x1, y1), (x2, y2) = query
    return x1 <= point[0] < x2 and y1 <= point[1] < y2


def overlaps(left: Query, right: Query) -> bool:
    return all(
        left[0][axis] < right[1][axis]
        and right[0][axis] < left[1][axis]
        for axis in range(2)
    )


def morton_key(p: int, point: Point) -> int:
    x, y = point
    return sum(
        (((x >> bit) & 1) << (2 * bit))
        | (((y >> bit) & 1) << (2 * bit + 1))
        for bit in range(p)
    )


def summarize(order: Sequence[Point], query: Query) -> Costs:
    """Summarize endpoint membership transitions and runs, not geometric crossings."""
    membership = [contains(point, query) for point in order]
    keys = tuple(index for index, matched in enumerate(membership) if matched)
    intervals: List[Tuple[int, int]] = []
    for key in keys:
        if intervals and key == intervals[-1][1] + 1:
            intervals[-1] = (intervals[-1][0], key)
        else:
            intervals.append((key, key))
    crossings = sum(a != b for a, b in zip(membership, membership[1:]))
    result = Costs(keys, tuple(intervals), crossings)
    assert 2 * result.local == crossings + membership[0] + membership[-1]
    return result


def global_extreme(p: int, query: Query, find_min: bool) -> int:
    """Follow one intersecting child per level; used to check the paper algorithm."""
    n = 1 << p
    (x1, y1), (x2, y2) = query
    if not (0 <= x1 < x2 <= n and 0 <= y1 < y2 <= n):
        raise ValueError("expected a nonempty half-open query inside the grid")
    origin = (0, 0)
    size = n
    state = "I"
    base = 0
    while size > 1:
        half = size // 2
        ranks = range(4) if find_min else range(3, -1, -1)
        for rank in ranks:
            canonical_quadrant = CANONICAL_CHILDREN[rank][0]
            qx, qy = _transform_point(state, 2, canonical_quadrant)
            child_origin = (origin[0] + qx * half, origin[1] + qy * half)
            child_box = (
                child_origin,
                (child_origin[0] + half, child_origin[1] + half),
            )
            if overlaps(query, child_box):
                child = HILBERT_CHILD_STATES[D4_NAMES.index(state)][2 * qy + qx]
                state = D4_NAMES[child]
                origin = child_origin
                base += rank * half * half
                size = half
                break
        else:
            raise AssertionError("a selected parent must have an intersecting child")
    return base


def validate_cost_query(p: int, curve: str, query: Query) -> int:
    if type(p) is not int or p < 0:
        raise ValueError("p must be a non-negative integer")
    if curve not in ("HC", "ZC", "LEX"):
        raise ValueError("unknown curve: " + curve)
    (x1, y1), (x2, y2) = query
    if any(type(value) is not int for value in (x1, y1, x2, y2)):
        raise ValueError("query coordinates must be integers")
    n = 1 << p
    if not (0 <= x1 <= x2 <= n and 0 <= y1 <= y2 <= n):
        raise ValueError("expected ordered half-open query bounds inside the grid")
    return n


def _rise_count(lower: int, upper: int, scale: int) -> int:
    half = scale // 2
    return max(0, (upper - 1 - half) // scale - (lower - half) // scale)


def analytical_local_cost_reference(p: int, curve: str, query: Query) -> int:
    n = validate_cost_query(p, curve, query)
    (x1, y1), (x2, y2) = query
    width, height = x2 - x1, y2 - y1
    if not width or not height:
        return 0
    if curve == "LEX":
        return 1 if height == n else width
    if curve == "HC":
        crossings = HilbertAnalyticalPattern2D(p).count(query)
        return (crossings + contains((0, 0), query) + contains((n - 1, 0), query)) // 2

    internal = 0
    for level in range(1, p + 1):
        scale = 1 << level
        half = scale // 2
        rise_x = _rise_count(x1, x2, scale)
        rise_y = _rise_count(y1, y2, scale)
        drop_y = max(0, y2 // half - (y1 + half - 1) // half)
        drop_x = max(0, x2 // scale - (x1 + scale - 1) // scale)
        internal += rise_x * drop_y + drop_x * rise_y
    return width * height - internal


def analytical_cost_pair(p: int, curve: str, query: Query) -> Tuple[int, int]:
    """The common local/global contract; no cell or interval enumeration."""
    n = validate_cost_query(p, curve, query)
    (x1, y1), (x2, y2) = query
    if x1 == x2 or y1 == y2:
        return 0, 0
    local = analytical_local_cost(p, curve, query)
    if curve == "HC":
        span = global_extreme(p, query, False) - global_extreme(p, query, True) + 1
    elif curve == "ZC":
        span = morton_key(p, (x2 - 1, y2 - 1)) - morton_key(p, (x1, y1)) + 1
    else:
        span = (x2 - x1 - 1) * n + y2 - y1
    return local, span


def analytical_crossings_reference(p: int, curve: str, query: Query) -> int:
    """Return independent endpoint crossings X, not boundary intersections."""
    n = validate_cost_query(p, curve, query)
    end = (n - 1, 0) if curve == "HC" else (n - 1, n - 1)
    return (
        2 * analytical_local_cost_reference(p, curve, query)
        - contains((0, 0), query) - contains(end, query)
    )


def _reset_overlap_count(
    lower: int, upper: int, length: int, low2: int, high2: int, n: int,
) -> int:
    # Twice-coordinate offsets keep midpoint/corner tests exact. Strict overlap
    # excludes a segment that only touches a query corner.
    first = max(0, (2 * lower - high2) // (2 * length) + 1)
    last = min(n // length - 1, (2 * upper - low2 - 1) // (2 * length))
    return max(0, last - first + 1)


def _rise_reset_hits(
    rise_low: int, rise_high: int, reset_low: int, reset_high: int,
    scale: int, length: int, n: int,
) -> int:
    hits = _rise_count(rise_low, rise_high, scale) * _reset_overlap_count(
        reset_low, reset_high, length, 1, 2 * length - 1, n,
    )
    # A unit rise crosses an integer query boundary at t=1/2. On entry only
    # the lower half of the descending reset is visible; on exit, the upper.
    if rise_low % scale == scale // 2:
        hits += _reset_overlap_count(reset_low, reset_high, length, 1, length, n)
    if rise_high % scale == scale // 2:
        hits += _reset_overlap_count(reset_low, reset_high, length, length, 2 * length - 1, n)
    return hits


def analytical_boundary_intersections_reference(p: int, curve: str, query: Query) -> int:
    """Retained geometric-intersection diagnostic, not a crossing count.

    Cell (x, y) is placed at (x+1/2, y+1/2); query boundaries are integers.
    An outside-to-outside passage through the open interior counts twice.
    Corner tangency counts zero; entering/exiting through a corner counts once.
    No grid enumeration or data-dependent preprocessing is used: ZC and HC
    take O(p) word operations, Linear O(1), with constant working storage.
    """
    n = validate_cost_query(p, curve, query)
    (x1, y1), (x2, y2) = query
    width, height = x2 - x1, y2 - y1
    if not width or not height:
        return 0
    if curve == "HC":
        return HilbertAnalyticalPattern2D(p).count(query)
    if curve == "LEX":
        hits = width * (height - 1 + (y1 > 0) + (y2 < n))
        hits += width - 1
        hits += int(x1 > 0 and 2 * y1 < n)
        hits += int(x2 < n and 2 * y2 > n)
    else:
        hits = 0
        for level in range(1, p + 1):
            scale = 1 << level
            hits += _rise_reset_hits(x1, x2, y1, y2, scale, scale // 2, n)
            hits += _rise_reset_hits(y1, y2, x1, x2, scale, scale, n)
    # Each segment meeting the interior contributes 2 minus its inside endpoints.
    endpoints = contains((0, 0), query) + contains((n - 1, n - 1), query)
    return 2 * (hits - width * height) + endpoints


@lru_cache(maxsize=128)
def _native_curve(p: int, curve: str):
    from sfc_crossings import Curve

    if curve == "HC":
        return Curve.hilbert(bits=p, dimensions=2)
    if curve == "ZC":
        return Curve.z_order(bits=(p, p), axis_order=(1, 0))
    if curve == "LEX":
        return Curve.linear(bits=(p, p), axis_order=(0, 1))
    raise ValueError("unknown curve: " + curve)


def analytical_crossings(p: int, curve: str, query: Query) -> int:
    """Return C-backed crossings X; outside-to-outside passages contribute zero."""
    validate_cost_query(p, curve, query)
    return _native_curve(p, curve).count(*query)


def analytical_boundary_crossings(p: int, curve: str, query: Query) -> int:
    """Compatibility name for crossings, excluding outside-to-outside passages."""
    return analytical_crossings(p, curve, query)


def analytical_boundary_crossings_reference(p: int, curve: str, query: Query) -> int:
    """Independent endpoint-based reference for the corrected crossing contract."""
    return analytical_crossings_reference(p, curve, query)


def analytical_boundary_intersections(p: int, curve: str, query: Query) -> int:
    """Return geometric boundary intersections as a separately named diagnostic."""
    validate_cost_query(p, curve, query)
    return _native_curve(p, curve).boundary_intersections(*query)


def analytical_local_cost(p: int, curve: str, query: Query) -> int:
    """Derive local runs from native crossings X, never from boundary intersections."""
    n = validate_cost_query(p, curve, query)
    end = (n - 1, 0) if curve == "HC" else (n - 1, n - 1)
    return (
        analytical_crossings(p, curve, query)
        + contains((0, 0), query) + contains(end, query)
    ) // 2


def full_cut_budget(p: int, curve: str, query: Query) -> int:
    n = validate_cost_query(p, curve, query)
    (x1, y1), (x2, y2) = query
    if x1 == x2 or y1 == y2:
        return 0
    end = (n - 1, 0) if curve == "HC" else (n - 1, n - 1)
    prefixes = (
        ((0, 0), (x1, n)), ((0, 0), (x2, n)),
        ((0, 0), (n, y1)), ((0, 0), (n, y2)),
    )
    return sum(
        2 * analytical_local_cost(p, curve, prefix)
        - contains((0, 0), prefix) - contains(end, prefix)
        for prefix in prefixes
    )


def rankspace_access_bounds(
    p: int, curve: str, query: Query, records: int, fanout: int,
) -> Dict[str, int]:
    """Query-only bounds for rank-mapped, SFC-packed fixed-fanout R-trees."""
    n = validate_cost_query(p, curve, query)
    if type(records) is not int or not 1 <= records <= n:
        raise ValueError("record count must be an integer in [1, 2**p]")
    if type(fanout) is not int or fanout < 2:
        raise ValueError("tree fanout must be an integer of at least two")
    (x1, y1), (x2, y2) = query
    if x2 > records or y2 > records:
        raise ValueError("rank-space query bounds must not exceed the record count")
    cardinality = min(x2 - x1, y2 - y1)
    budget = full_cut_budget(p, curve, query)
    if not cardinality:
        return {"cardinality_upper": 0, "cut_budget": 0, "leaf_upper": 0, "tree_upper": 0}
    leaves = (records + fanout - 1) // fanout
    leaf_upper = min(leaves, (cardinality + fanout - 1) // fanout + budget)
    tree_upper = 1
    capacity = fanout
    while capacity < records:
        nodes = (records + capacity - 1) // capacity
        tree_upper += min(nodes, (cardinality + capacity - 1) // capacity + budget)
        capacity *= fanout
    return {
        "cardinality_upper": cardinality, "cut_budget": budget,
        "leaf_upper": leaf_upper, "tree_upper": tree_upper,
    }
