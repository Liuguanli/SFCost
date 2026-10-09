"""
Exact 2D Hilbert range-query boundary crossing cost.

This file is a correctness reference for the Hilbert cost calculation used in
the paper/code project. It intentionally avoids pandas, notebooks, and the
external hilbertcurve package so it can be run as a small verifier:

    python3 tools/hilbert_cost_2d_reference.py

Coordinate convention
---------------------
Let p be the Hilbert order and N = 2**p. The grid cells are

    (x, y), where 0 <= x < N and 0 <= y < N.

A query is a half-open rectangle

    ((x1, y1), (x2, y2))

and contains exactly the cells

    x1 <= x < x2 and y1 <= y < y2.

This is the same convention used by Python range loops and is the least
ambiguous convention for boundary counting. If another part of the code uses
inclusive upper bounds, convert it before calling these functions.

Cost definition
---------------
For this reference, the Hilbert in/out cost is the number of Hilbert curve
edges that cross the query boundary. A curve edge is the segment between two
consecutive Hilbert cells. A boundary crossing happens exactly when one
endpoint is inside the rectangle and the other endpoint is outside.

Correctness proof
-----------------
The Hilbert curve is a Hamiltonian path over all N*N grid cells, so every
curve edge connects two adjacent cells. In a 2D grid, two adjacent cells can
differ only horizontally or vertically.

Consider a rectangle Q = [x1, x2) x [y1, y2). If a Hilbert edge crosses from
inside Q to outside Q, its endpoints are adjacent cells separated by one of
the four rectangle boundaries:

1. bottom boundary:  (x, y1 - 1) <-> (x, y1), for x in [x1, x2)
2. top boundary:     (x, y2 - 1) <-> (x, y2), for x in [x1, x2)
3. left boundary:    (x1 - 1, y) <-> (x1, y), for y in [y1, y2)
4. right boundary:   (x2 - 1, y) <-> (x2, y), for y in [y1, y2)

No other adjacent-cell edge can change membership in Q: interior edges have
both endpoints inside Q, exterior edges have both endpoints outside Q, and
grid-adjacent edges cannot jump over a boundary.

Therefore counting consecutive Hilbert-cell pairs across these four boundary
sets counts every in/out crossing. The four boundary sets are disjoint as
cell-pair edges, so no crossing edge is double-counted. This proves
count_hilbert_crossings_2d_exact.

The legacy pattern implementation discovers and caches a repeated crossing
bitmap for each boundary line. Its constant-time lookups exclude that scan.
HilbertAnalyticalPattern2D instead derives connector patterns and counts their
orientations directly from coordinate bits, including on unseen boundaries.
Both methods rotate the curve together with vertical boundaries.

Analytical pattern proof
------------------------
For an interior horizontal boundary b, let k be its number of trailing zero
bits and S = 2**(k+1). The cells (x, b-1) and (x, b) have a unique smallest
common dyadic tile of side S. Within this tile they belong to different
children. Each child's Hilbert traversal is contiguous, so an edge between
these cells exists exactly when it is one of the tile's child connectors.
No connector from another scale can cross this boundary.

Writing h = S//2, the canonical tile's three connectors are:

    (0, h-1)   <-> (0, h)
    (h-1, h)   <-> (h, h)
    (S-1, h)   <-> (S-1, h-1)

Apply the eight square symmetries to these edges. Their horizontal-midpoint
crossing offsets are {0, S-1} for I/R180/MX/MY, {h} for R90/MD, and {h-1}
for R270/MA. These formulas also hold for S=2. Tiles have disjoint x ranges,
so summing their connector counts neither omits nor duplicates an edge.

For the prefix [0,a), write a = t*S + u. Count orientations of whole tiles
with column j < t on row b//S, then count the at-most-two connector offsets
below u in tile t. Tile orientations follow a fixed transition table indexed
by the parent orientation and the next x/y coordinate bits.

An iterative digit counter reads the p-log2(S) tile-coordinate bits. Its
invariant is that each of eight counters counts column prefixes already
smaller than the bound with that orientation; one further state follows the
prefix still equal to the bound. Appending x=0 or x=1 applies the child
transition and adds multiplicities. Equal prefixes enter the smaller set
only when choosing 0 against a bound bit of 1. Thus the final counters count
exactly j < t, while the equal state gives the partial tile's orientation.
The full-width prefix uses all column prefixes and has no partial tile.

Subtract two prefix counts per side. For vertical sides, clockwise rotation
maps boundary x=b to y'=N-b and range [y1,y2) to x' in [y1,y2); the root
orientation changes to R90. This rotates the curve order, not just the query.

There are at most eight prefixes, p bit steps per prefix, and a fixed number
of states/transitions per step. The query takes O(p) word operations and
O(1) scratch words, with fixed-size shared tables and no boundary caches.
These are word-operation bounds, not constant time in arbitrary integer
bit-complexity; the requested p <= 32 uses at most 64-bit curve keys.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import tracemalloc
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter, perf_counter_ns
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple

Point = Tuple[int, int]
Query = Tuple[Point, Point]
IndexFn = Callable[[int, int, int], int]

D4_NAMES = ("I", "R90", "R180", "R270", "MX", "MY", "MD", "MA")


def _transform_point(name: str, n: int, point: Point) -> Point:
    """Apply a square symmetry to a point in an n x n grid."""
    x, y = point
    if name == "I":
        return x, y
    if name == "R90":
        return y, n - 1 - x
    if name == "R180":
        return n - 1 - x, n - 1 - y
    if name == "R270":
        return n - 1 - y, x
    if name == "MX":
        return n - 1 - x, y
    if name == "MY":
        return x, n - 1 - y
    if name == "MD":
        return y, x
    if name == "MA":
        return n - 1 - y, n - 1 - x
    raise ValueError(f"unknown transform {name}")


def _compose_transform_uncached(outer: str, inner: str) -> str:
    """Return outer(inner(point)) as one D4 transform."""
    n = 5
    samples = [(0, 0), (1, 0), (0, 1), (3, 4)]
    target = [
        _transform_point(outer, n, _transform_point(inner, n, point))
        for point in samples
    ]
    for name in D4_NAMES:
        if [_transform_point(name, n, point) for point in samples] == target:
            return name
    raise AssertionError(f"could not compose {outer} after {inner}")


COMPOSE_TRANSFORM = {
    (outer, inner): _compose_transform_uncached(outer, inner)
    for outer in D4_NAMES
    for inner in D4_NAMES
}


def _compose_transform(outer: str, inner: str) -> str:
    return COMPOSE_TRANSFORM[(outer, inner)]


CANONICAL_CHILDREN = (
    ((0, 0), "MD"),
    ((0, 1), "I"),
    ((1, 1), "I"),
    ((1, 0), "MA"),
)


def _build_orientation_transitions(orientation: str) -> Tuple[int, ...]:
    children = {
        _transform_point(orientation, 2, quadrant): D4_NAMES.index(
            _compose_transform(orientation, child_orientation)
        )
        for quadrant, child_orientation in CANONICAL_CHILDREN
    }
    return tuple(children[(x, y)] for y in range(2) for x in range(2))


HILBERT_CHILD_STATES = tuple(
    _build_orientation_transitions(orientation) for orientation in D4_NAMES
)

# Each connector offset is multiplier * (S//2) + correction, in D4_NAMES order.
HILBERT_MIDPOINT_PATTERNS = (
    ((0, 0), (2, -1)),  # I
    ((1, 0),),         # R90
    ((0, 0), (2, -1)),  # R180
    ((1, -1),),        # R270
    ((0, 0), (2, -1)),  # MX
    ((0, 0), (2, -1)),  # MY
    ((1, 0),),         # MD
    ((1, -1),),        # MA
)


def _rot(s: int, x: int, y: int, rx: int, ry: int) -> Point:
    """Rotate/flip one Hilbert quadrant."""
    if ry == 0:
        if rx == 1:
            x = s - 1 - x
            y = s - 1 - y
        x, y = y, x
    return x, y


def hilbert_index_2d(p: int, x: int, y: int) -> int:
    """Return the standard 2D Hilbert distance for cell (x, y)."""
    n = 1 << p
    if not (0 <= x < n and 0 <= y < n):
        raise ValueError(f"point {(x, y)} is outside {n}x{n} grid")

    d = 0
    s = n // 2
    while s > 0:
        rx = 1 if (x & s) else 0
        ry = 1 if (y & s) else 0
        d += s * s * ((3 * rx) ^ ry)
        x, y = _rot(s, x, y, rx, ry)
        s //= 2
    return d


def _validate_query(p: int, query: Query) -> None:
    n = 1 << p
    (x1, y1), (x2, y2) = query
    if not (0 <= x1 < x2 <= n and 0 <= y1 < y2 <= n):
        raise ValueError(
            f"query {query} must satisfy 0 <= x1 < x2 <= {n} "
            f"and 0 <= y1 < y2 <= {n}"
        )


def _are_hilbert_neighbors(p: int, a: Point, b: Point) -> bool:
    return abs(hilbert_index_2d(p, *a) - hilbert_index_2d(p, *b)) == 1


def count_hilbert_crossings_2d_exact(p: int, query: Query) -> int:
    """
    Count Hilbert curve edges crossing a half-open query rectangle.

    This is the direct, proof-matching implementation. It scans the four
    rectangle boundaries and is useful as ground truth for optimized code.
    """
    _validate_query(p, query)
    n = 1 << p
    (x1, y1), (x2, y2) = query

    count = 0

    for x in range(x1, x2):
        if y1 > 0 and _are_hilbert_neighbors(p, (x, y1 - 1), (x, y1)):
            count += 1
        if y2 < n and _are_hilbert_neighbors(p, (x, y2 - 1), (x, y2)):
            count += 1

    for y in range(y1, y2):
        if x1 > 0 and _are_hilbert_neighbors(p, (x1 - 1, y), (x1, y)):
            count += 1
        if x2 < n and _are_hilbert_neighbors(p, (x2 - 1, y), (x2, y)):
            count += 1

    return count


def _rotate_clockwise(p: int, point: Point) -> Point:
    """Rotate a point 90 degrees clockwise around an N x N grid."""
    n = 1 << p
    x, y = point
    return y, n - 1 - x


def _rotate_counterclockwise(p: int, point: Point) -> Point:
    """Inverse of _rotate_clockwise."""
    n = 1 << p
    x, y = point
    return n - 1 - y, x


def _rotated_hilbert_index_2d(p: int, x: int, y: int) -> int:
    """
    Hilbert index in the clockwise-rotated coordinate system.

    This is not the same as hilbert_index_2d(p, x, y). It means:

        rotate the coordinates back to the original grid, then evaluate the
        original Hilbert order.

    This distinction matters. Rotating the query boundary is only equivalent
    if the curve is rotated with the coordinate system.
    """
    original = _rotate_counterclockwise(p, (x, y))
    return hilbert_index_2d(p, *original)


def _minimal_period(bits: List[int]) -> List[int]:
    """Return the shortest period whose repetition exactly produces bits."""
    if not bits:
        return []

    # KMP prefix function. If the full sequence is periodic, the minimal period
    # length is len(bits) - prefix[-1].
    prefix = [0] * len(bits)
    j = 0
    for i in range(1, len(bits)):
        while j > 0 and bits[i] != bits[j]:
            j = prefix[j - 1]
        if bits[i] == bits[j]:
            j += 1
            prefix[i] = j

    period_len = len(bits) - prefix[-1]
    if len(bits) % period_len == 0:
        return bits[:period_len]
    return bits


@dataclass(frozen=True)
class PeriodicBitPattern:
    """A 0/1 periodic sequence with O(1) range-count queries."""

    period: Tuple[int, ...]
    prefix: Tuple[int, ...]

    @classmethod
    def from_bits(cls, bits: List[int]) -> "PeriodicBitPattern":
        period = tuple(_minimal_period(bits))
        prefix = [0]
        total = 0
        for bit in period:
            total += bit
            prefix.append(total)
        return cls(period=period, prefix=tuple(prefix))

    @classmethod
    def from_period(cls, period: List[int]) -> "PeriodicBitPattern":
        prefix = [0]
        total = 0
        for bit in period:
            total += bit
            prefix.append(total)
        return cls(period=tuple(period), prefix=tuple(prefix))

    def to_json_dict(self) -> Dict[str, List[int]]:
        return {"period": list(self.period)}

    @property
    def length(self) -> int:
        return len(self.period)

    @property
    def ones_per_period(self) -> int:
        return self.prefix[-1]

    def count_prefix(self, length: int) -> int:
        """Count ones in positions [0, length) of the infinite repetition."""
        if length <= 0:
            return 0
        full, rem = divmod(length, self.length)
        return full * self.ones_per_period + self.prefix[rem]

    def count_range(self, start: int, end: int) -> int:
        """Count ones in positions [start, end) of the infinite repetition."""
        if end < start:
            raise ValueError(f"invalid range [{start}, {end})")
        return self.count_prefix(end) - self.count_prefix(start)


@dataclass
class HorizontalPatternCounter:
    """
    Pattern counter for horizontal boundary crossings.

    The expensive part is discovering the boundary pattern. The query operation
    itself is O(1) in query width.
    """

    p: int
    index_fn: IndexFn
    namespace: str = "standard"
    cache_dir: Optional[Path] = None
    _patterns: Dict[int, PeriodicBitPattern] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return 1 << self.p

    def pattern(self, y: int) -> PeriodicBitPattern:
        if not (1 <= y < self.n):
            raise ValueError(f"horizontal boundary y={y} must be in [1, {self.n})")
        if y not in self._patterns:
            cached = self._load_pattern(y)
            if cached is not None:
                self._patterns[y] = cached
                return cached

            bits = [
                int(
                    abs(
                        self.index_fn(self.p, x, y - 1)
                        - self.index_fn(self.p, x, y)
                    )
                    == 1
                )
                for x in range(self.n)
            ]
            pattern = PeriodicBitPattern.from_bits(bits)
            self._patterns[y] = pattern
            self._save_pattern(y, pattern)
        return self._patterns[y]

    def precompute_all(self) -> None:
        """Compute/cache every horizontal boundary pattern for this p."""
        for y in range(1, self.n):
            self.pattern(y)

    def _pattern_path(self, y: int) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"p{self.p}" / self.namespace / f"y{y}.json"

    def _load_pattern(self, y: int) -> Optional[PeriodicBitPattern]:
        path = self._pattern_path(y)
        if path is None or not path.exists():
            return None
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return PeriodicBitPattern.from_period(payload["period"])

    def _save_pattern(self, y: int, pattern: PeriodicBitPattern) -> None:
        path = self._pattern_path(y)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(pattern.to_json_dict(), f, separators=(",", ":"))

    def count(self, y: int, x_range: Tuple[int, int]) -> int:
        x1, x2 = x_range
        if not (0 <= x1 <= x2 <= self.n):
            raise ValueError(f"x range {(x1, x2)} must be inside [0, {self.n}]")
        return self.pattern(y).count_range(x1, x2)


@dataclass
class HilbertRotationPattern2D:
    """
    O(1)-per-side Hilbert crossing counter using your method.

    It only knows how to count horizontal boundaries. Left/right sides are
    rotated into horizontal boundaries and counted with the rotated curve
    order. Once a boundary pattern is cached, each side is counted with:

        complete_periods * ones_per_period + prefix(remainder)

    so it does not scan x1..x2.
    """

    p: int
    cache_dir: Optional[Path | str] = None
    _original_horizontal: HorizontalPatternCounter = field(init=False)
    _rotated_horizontal: HorizontalPatternCounter = field(init=False)

    def __post_init__(self) -> None:
        cache_dir = Path(self.cache_dir) if self.cache_dir is not None else None
        self._original_horizontal = HorizontalPatternCounter(
            self.p,
            hilbert_index_2d,
            namespace="standard",
            cache_dir=cache_dir,
        )
        self._rotated_horizontal = HorizontalPatternCounter(
            self.p,
            _rotated_hilbert_index_2d,
            namespace="rotated_clockwise",
            cache_dir=cache_dir,
        )

    @property
    def n(self) -> int:
        return 1 << self.p

    def count(self, query: Query) -> int:
        _validate_query(self.p, query)
        (x1, y1), (x2, y2) = query

        count = 0

        if y1 > 0:
            count += self._original_horizontal.count(y1, (x1, x2))
        if y2 < self.n:
            count += self._original_horizontal.count(y2, (x1, x2))

        if x1 > 0:
            count += self._rotated_horizontal.count(self.n - x1, (y1, y2))
        if x2 < self.n:
            count += self._rotated_horizontal.count(self.n - x2, (y1, y2))

        return count

    def precompute_all(self) -> None:
        """Precompute all standard and rotated horizontal boundary patterns."""
        self._original_horizontal.precompute_all()
        self._rotated_horizontal.precompute_all()


def count_hilbert_crossings_2d_by_rotation(p: int, query: Query) -> int:
    """
    Count crossings using the one-dimension-then-rotate method.

    Step 1: Count bottom/top directly as horizontal boundaries in the original
    coordinate system.

    Step 2: Rotate the coordinate system clockwise. A vertical boundary x=b in
    the original grid becomes the horizontal boundary y'=N-b in the rotated
    grid, over x' in the original y range. The curve order must be rotated too,
    so the rotated boundary uses _rotated_hilbert_index_2d.

    Under the half-open query convention:

        left boundary  x=x1  -> rotated horizontal boundary y'=N-x1
        right boundary x=x2  -> rotated horizontal boundary y'=N-x2

    This fixes the common off-by-one/swap error where the left side is counted
    with N-x2 and the right side with N-x1.
    """
    _validate_query(p, query)
    n = 1 << p
    (x1, y1), (x2, y2) = query

    return HilbertRotationPattern2D(p).count(query)


@dataclass(frozen=True)
class HilbertAnalyticalPattern2D:
    """Exact non-recursive O(p) counting, without discovering boundary patterns."""

    p: int

    def __post_init__(self) -> None:
        if type(self.p) is not int or self.p < 0:
            raise ValueError("p must be a non-negative integer")

    @property
    def n(self) -> int:
        return 1 << self.p

    def count(self, query: Query) -> int:
        _validate_query(self.p, query)
        (x1, y1), (x2, y2) = query
        return (
            self.count_horizontal(y1, (x1, x2))
            + self.count_horizontal(y2, (x1, x2))
            + self.count_horizontal(self.n - x1, (y1, y2), "R90")
            + self.count_horizontal(self.n - x2, (y1, y2), "R90")
        )

    def count_horizontal(
        self, boundary: int, x_range: Tuple[int, int], orientation: str = "I"
    ) -> int:
        """Count a horizontal side of the specified oriented curve."""
        x1, x2 = x_range
        if any(type(value) is not int for value in (boundary, x1, x2)):
            raise ValueError("boundary and range coordinates must be integers")
        if not (0 <= boundary <= self.n and 0 <= x1 <= x2 <= self.n):
            raise ValueError(
                f"boundary {boundary} and range {x_range} must be inside [0, {self.n}]"
            )
        if orientation not in D4_NAMES:
            raise ValueError(f"unknown transform {orientation}")
        if boundary in (0, self.n) or x1 == x2:
            return 0
        state = D4_NAMES.index(orientation)
        return self._prefix(boundary, x2, state) - self._prefix(boundary, x1, state)

    def _prefix(self, boundary: int, length: int, orientation: int) -> int:
        if length == 0:
            return 0
        tile_shift = (boundary & -boundary).bit_length()
        size = 1 << tile_shift
        depth = self.p - tile_shift
        row = boundary >> tile_shift
        limit, partial = divmod(length, size)

        smaller = [0] * len(D4_NAMES)
        tight = orientation
        if limit == 1 << depth:
            smaller[orientation] = 1
            tight = -1

        for bit in range(depth - 1, -1, -1):
            row_bit = ((row >> bit) & 1) << 1
            following = [0] * len(D4_NAMES)
            for state, multiplicity in enumerate(smaller):
                if multiplicity:
                    children = HILBERT_CHILD_STATES[state]
                    following[children[row_bit]] += multiplicity
                    following[children[row_bit + 1]] += multiplicity
            if tight >= 0:
                bound_bit = (limit >> bit) & 1
                children = HILBERT_CHILD_STATES[tight]
                if bound_bit:
                    following[children[row_bit]] += 1
                tight = children[row_bit + bound_bit]
            smaller = following

        total = sum(
            multiplicity * len(HILBERT_MIDPOINT_PATTERNS[state])
            for state, multiplicity in enumerate(smaller)
        )
        if partial:
            total += sum(
                multiplier * (size // 2) + correction < partial
                for multiplier, correction in HILBERT_MIDPOINT_PATTERNS[tight]
            )
        return total


@lru_cache(maxsize=None)
def _oriented_child_specs(p: int, orientation: str):
    """Yield child origin/orientation specs for an oriented Hilbert shape."""
    n = 1 << p
    h = n >> 1
    specs = []
    for (qx, qy), child_orientation in CANONICAL_CHILDREN:
        base_origin = (qx * h, qy * h)
        corners = [
            base_origin,
            (base_origin[0] + h - 1, base_origin[1]),
            (base_origin[0], base_origin[1] + h - 1),
            (base_origin[0] + h - 1, base_origin[1] + h - 1),
        ]
        transformed = [_transform_point(orientation, n, point) for point in corners]
        ox = min(point[0] for point in transformed)
        oy = min(point[1] for point in transformed)
        specs.append(((ox, oy), _compose_transform(orientation, child_orientation)))
    return tuple(specs)


@lru_cache(maxsize=None)
def _shape_endpoint(origin: Point, orientation: str, size: int, is_end: bool) -> Point:
    """
    Start/end point of an oriented Hilbert sub-shape.

    Canonical H starts at (0, 0) and ends at (size-1, 0).
    """
    local = (size - 1, 0) if is_end else (0, 0)
    tx, ty = _transform_point(orientation, size, local)
    return origin[0] + tx, origin[1] + ty


@dataclass
class HilbertShapePattern2D:
    """
    Hilbert shape-recursion counter.

    This follows the notebook/paper idea more closely than boundary-bit
    caching. It treats H as a recursive shape made of four oriented child
    shapes, and it counts boundary crossings by descending only into child
    shapes whose square intersects the target boundary. Connectors between
    child shapes are handled at the current recursion level.

    This is not yet the final O(1) closed form, but it is a useful bridge:
    the computation is expressed in terms of Hilbert curve shape patterns,
    and it is verified against the direct boundary traversal method.
    """

    p: int
    _memo_horizontal: Dict[Tuple[int, str, int, int, int], int] = field(
        default_factory=dict
    )

    @property
    def n(self) -> int:
        return 1 << self.p

    def count(self, query: Query) -> int:
        _validate_query(self.p, query)
        (x1, y1), (x2, y2) = query

        count = 0
        if y1 > 0:
            count += self._count_horizontal(self.p, "I", y1, x1, x2)
        if y2 < self.n:
            count += self._count_horizontal(self.p, "I", y2, x1, x2)
        if x1 > 0:
            count += self._count_horizontal(self.p, "R90", self.n - x1, y1, y2)
        if x2 < self.n:
            count += self._count_horizontal(self.p, "R90", self.n - x2, y1, y2)
        return count

    def _count_horizontal(
        self,
        p: int,
        orientation: str,
        y: int,
        x1: int,
        x2: int,
    ) -> int:
        key = (p, orientation, y, x1, x2)
        if key in self._memo_horizontal:
            return self._memo_horizontal[key]

        n = 1 << p
        if x1 >= x2 or not (0 < y < n):
            return 0
        if p == 0:
            return 0

        h = n >> 1
        children = list(_oriented_child_specs(p, orientation))
        count = 0

        for (ox, oy), child_orientation in children:
            child_x1 = ox
            child_x2 = ox + h
            child_y1 = oy
            child_y2 = oy + h

            if child_y1 < y < child_y2:
                overlap_x1 = max(x1, child_x1)
                overlap_x2 = min(x2, child_x2)
                if overlap_x1 < overlap_x2:
                    count += self._count_horizontal(
                        p - 1,
                        child_orientation,
                        y - child_y1,
                        overlap_x1 - child_x1,
                        overlap_x2 - child_x1,
                    )

        for idx in range(3):
            first_origin, first_orientation = children[idx]
            second_origin, second_orientation = children[idx + 1]
            a = _shape_endpoint(first_origin, first_orientation, h, is_end=True)
            b = _shape_endpoint(second_origin, second_orientation, h, is_end=False)
            if a[0] == b[0] and {a[1], b[1]} == {y - 1, y}:
                if x1 <= a[0] < x2:
                    count += 1

        self._memo_horizontal[key] = count
        return count


@dataclass
class HilbertCost2D:
    """
    Exact cached counter.

    For repeated queries at the same p, this computes each distinct boundary
    line once and then answers each side of each query with a prefix-sum range
    query.
    """

    p: int
    _horizontal_prefix: Dict[int, List[int]] = field(default_factory=dict)
    _vertical_prefix: Dict[int, List[int]] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return 1 << self.p

    def _horizontal(self, y: int) -> List[int]:
        if not (1 <= y < self.n):
            raise ValueError(f"horizontal boundary y={y} must be in [1, {self.n})")
        if y not in self._horizontal_prefix:
            prefix = [0]
            total = 0
            for x in range(self.n):
                total += int(_are_hilbert_neighbors(self.p, (x, y - 1), (x, y)))
                prefix.append(total)
            self._horizontal_prefix[y] = prefix
        return self._horizontal_prefix[y]

    def _vertical(self, x: int) -> List[int]:
        if not (1 <= x < self.n):
            raise ValueError(f"vertical boundary x={x} must be in [1, {self.n})")
        if x not in self._vertical_prefix:
            prefix = [0]
            total = 0
            for y in range(self.n):
                total += int(_are_hilbert_neighbors(self.p, (x - 1, y), (x, y)))
                prefix.append(total)
            self._vertical_prefix[x] = prefix
        return self._vertical_prefix[x]

    def count(self, query: Query) -> int:
        _validate_query(self.p, query)
        (x1, y1), (x2, y2) = query
        count = 0

        if y1 > 0:
            prefix = self._horizontal(y1)
            count += prefix[x2] - prefix[x1]
        if y2 < self.n:
            prefix = self._horizontal(y2)
            count += prefix[x2] - prefix[x1]
        if x1 > 0:
            prefix = self._vertical(x1)
            count += prefix[y2] - prefix[y1]
        if x2 < self.n:
            prefix = self._vertical(x2)
            count += prefix[y2] - prefix[y1]

        return count


def verify(max_p: int = 5, random_trials: int = 5000) -> None:
    """
    Verify cached counting against the direct proof implementation.

    Exhaustive checking is used for p <= 4. Random checking is used beyond
    that so the script remains quick.
    """
    rng = Random(20260624)

    for p in range(1, max_p + 1):
        n = 1 << p
        counter = HilbertCost2D(p)
        rotation_counter = HilbertRotationPattern2D(p)
        shape_counter = HilbertShapePattern2D(p)
        analytical_counter = HilbertAnalyticalPattern2D(p)
        checked = 0

        if p <= 4:
            queries = (
                ((x1, y1), (x2, y2))
                for x1 in range(n)
                for x2 in range(x1 + 1, n + 1)
                for y1 in range(n)
                for y2 in range(y1 + 1, n + 1)
            )
        else:
            queries = []
            for _ in range(random_trials):
                x1 = rng.randrange(0, n)
                x2 = rng.randrange(x1 + 1, n + 1)
                y1 = rng.randrange(0, n)
                y2 = rng.randrange(y1 + 1, n + 1)
                queries.append(((x1, y1), (x2, y2)))

        for query in queries:
            exact = count_hilbert_crossings_2d_exact(p, query)
            cached = counter.count(query)
            rotated = rotation_counter.count(query)
            shape = shape_counter.count(query)
            analytical = analytical_counter.count(query)
            if exact != cached:
                raise AssertionError(
                    f"mismatch at p={p}, query={query}: "
                    f"exact={exact}, cached={cached}"
                )
            if exact != rotated:
                raise AssertionError(
                    f"rotation mismatch at p={p}, query={query}: "
                    f"exact={exact}, rotated={rotated}"
                )
            if exact != shape:
                raise AssertionError(
                    f"shape mismatch at p={p}, query={query}: "
                    f"exact={exact}, shape={shape}"
                )
            if exact != analytical:
                raise AssertionError(
                    f"analytical mismatch at p={p}, query={query}: "
                    f"exact={exact}, analytical={analytical}"
                )
            checked += 1

        print(f"p={p}: verified {checked} queries")


def _random_queries(p: int, count: int, seed: int) -> List[Query]:
    n = 1 << p
    rng = Random(seed)
    queries = []
    for _ in range(count):
        x1 = rng.randrange(0, n)
        x2 = rng.randrange(x1 + 1, n + 1)
        y1 = rng.randrange(0, n)
        y2 = rng.randrange(y1 + 1, n + 1)
        queries.append(((x1, y1), (x2, y2)))
    return queries


DEFAULT_COMPARISON_BITS = (4, 8, 16, 17, 18, 19, 20, 32)


@dataclass(frozen=True)
class QueryCase:
    query_id: int
    category: str
    query: Query


def _random_interval(rng: Random, n: int) -> Tuple[int, int]:
    low = rng.randrange(n)
    return low, rng.randrange(low + 1, n + 1)


def _position_rectangle(rng: Random, n: int, width: int, height: int) -> Query:
    x1 = rng.randrange(n - width + 1)
    y1 = rng.randrange(n - height + 1)
    return (x1, y1), (x1 + width, y1 + height)


def generate_query_workload(
    p: int, query_count: int = 1000, base_seed: int = 20260624
) -> List[QueryCase]:
    """Generate new, unique 60% random / 40% targeted cases using seed+p."""
    HilbertAnalyticalPattern2D(p)
    n = 1 << p
    possible = (n * (n + 1) // 2) ** 2
    if type(query_count) is not int or not (1 <= query_count <= possible):
        raise ValueError(
            f"query_count must be an integer in [1, {possible}] for p={p}"
        )
    rng = Random(base_seed + p)
    random_count = 3 * query_count // 5
    targeted_count = query_count - random_count
    categories = ("small", "strip", "edge", "dyadic")
    quotas = {
        category: targeted_count // 4 + int(index < targeted_count % 4)
        for index, category in enumerate(categories)
    }
    entries: List[Tuple[str, Query]] = []
    seen = set()

    def add(category: str, query: Query) -> bool:
        _validate_query(p, query)
        if query in seen:
            return False
        entries.append((category, query))
        seen.add(query)
        return True

    required: Dict[str, List[Query]] = {
        "small": [
            ((0, 0), (1, 1)),
            ((n - 1, 0), (n, 1)),
            ((0, n - 1), (1, n)),
            ((n - 1, n - 1), (n, n)),
        ],
        "strip": [
            ((0, 0), (n, 1)),
            ((0, n - 1), (n, n)),
            ((0, 0), (1, n)),
            ((n - 1, 0), (n, n)),
        ],
        "edge": [((0, 0), (n, n))],
        "dyadic": (
            [
                ((0, 0), (n // 2, n)),
                ((n // 2, 0), (n, n)),
                ((0, 0), (n, n // 2)),
                ((0, n // 2), (n, n)),
            ]
            if n > 1 else []
        ),
    }
    for category in categories:
        remaining = quotas[category]
        for query in required[category]:
            if remaining and add(category, query):
                remaining -= 1
        attempts = 0
        while remaining:
            attempts += 1
            if attempts > 1000 + 100 * query_count:
                raise RuntimeError(
                    f"cannot generate {quotas[category]} unique {category} cases at p={p}"
                )
            if category == "small":
                query = _position_rectangle(
                    rng, n, rng.randint(1, min(n, 8)), rng.randint(1, min(n, 8))
                )
            elif category == "strip":
                narrow = rng.randint(1, min(n, 2))
                long = rng.randint(max(1, n // 2), n)
                width, height = (narrow, long) if rng.randrange(2) else (long, narrow)
                query = _position_rectangle(rng, n, width, height)
            else:
                x1, x2 = _random_interval(rng, n)
                y1, y2 = _random_interval(rng, n)
                side = rng.randrange(4)
                if category == "edge":
                    if side == 0:
                        x1 = 0
                    elif side == 1:
                        x2 = n
                    elif side == 2:
                        y1 = 0
                    else:
                        y2 = n
                else:
                    boundary = max(
                        1, min(n - 1, (1 << ((attempts - 1) % p)) + rng.choice((-1, 0, 1)))
                    )
                    if side == 0:
                        x1, x2 = boundary, rng.randrange(boundary + 1, n + 1)
                    elif side == 1:
                        x1, x2 = rng.randrange(boundary), boundary
                    elif side == 2:
                        y1, y2 = boundary, rng.randrange(boundary + 1, n + 1)
                    else:
                        y1, y2 = rng.randrange(boundary), boundary
                query = (x1, y1), (x2, y2)
            if add(category, query):
                remaining -= 1

    remaining = random_count
    attempts = 0
    while remaining:
        attempts += 1
        if attempts > 1000 + 100 * query_count:
            raise RuntimeError(f"cannot generate {query_count} unique cases at p={p}")
        kind = remaining % 3
        if kind == 0:
            query = _position_rectangle(
                rng, n, rng.randint(max(1, n // 4), n), rng.randint(max(1, n // 4), n)
            )
        elif kind == 1:
            query = _position_rectangle(
                rng, n, rng.randint(1, 1 << rng.randrange(p + 1)),
                rng.randint(1, 1 << rng.randrange(p + 1)),
            )
        else:
            x1, x2 = _random_interval(rng, n)
            y1, y2 = _random_interval(rng, n)
            query = (x1, y1), (x2, y2)
        if add("random", query):
            remaining -= 1

    rng.shuffle(entries)
    return [
        QueryCase(query_id, category, query)
        for query_id, (category, query) in enumerate(entries)
    ]


def workload_digest(cases: Sequence[QueryCase]) -> str:
    payload = json.dumps(
        [asdict(case) for case in cases], sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def precompute_common_pattern_cache(
    p_values: List[int],
    cache_dir: Path | str = "cache/hilbert_patterns",
) -> None:
    """
    Persist patterns for common p/N values.

    This precomputes every horizontal boundary for both the original and
    rotated curve order. Storage is roughly O(N^2) in the worst case, so use it
    for common small/medium N values. For large N, prefer lazy on-demand disk
    caching by constructing HilbertRotationPattern2D(p, cache_dir=...).
    """
    cache_path = Path(cache_dir)
    for p in p_values:
        start = perf_counter()
        counter = HilbertRotationPattern2D(p, cache_dir=cache_path)
        counter.precompute_all()
        seconds = perf_counter() - start
        print(f"precomputed p={p}, N={1 << p} in {seconds:.6f}s at {cache_path}")


def benchmark(
    p: int = 10,
    query_count: int = 2000,
    seed: int = 20260624,
    cache_dir: Optional[Path | str] = None,
) -> None:
    """
    Compare direct boundary traversal against pattern+rotation counting.

    The pattern counter has two timings:

    1. cold: includes discovering/caching boundary patterns for the generated
       queries.
    2. warm: reuses cached boundary patterns and measures query-time only.

    The direct method traverses each query boundary every time.
    """
    queries = _random_queries(p, query_count, seed)

    start = perf_counter()
    direct_results = [count_hilbert_crossings_2d_exact(p, query) for query in queries]
    direct_seconds = perf_counter() - start

    pattern_counter = HilbertRotationPattern2D(p, cache_dir=cache_dir)
    start = perf_counter()
    pattern_cold_results = [pattern_counter.count(query) for query in queries]
    pattern_cold_seconds = perf_counter() - start

    start = perf_counter()
    pattern_warm_results = [pattern_counter.count(query) for query in queries]
    pattern_warm_seconds = perf_counter() - start

    if direct_results != pattern_cold_results:
        for idx, (query, direct, pattern) in enumerate(
            zip(queries, direct_results, pattern_cold_results)
        ):
            if direct != pattern:
                raise AssertionError(
                    f"benchmark mismatch at query {idx}: {query}, "
                    f"direct={direct}, pattern={pattern}"
                )

    if direct_results != pattern_warm_results:
        raise AssertionError("warm pattern results differ from direct results")

    print(f"benchmark p={p}, N={1 << p}, queries={query_count}")
    print(f"  direct boundary traversal: {direct_seconds:.6f}s")
    print(f"  pattern+rotation cold:     {pattern_cold_seconds:.6f}s")
    print(f"  pattern+rotation warm:     {pattern_warm_seconds:.6f}s")
    if pattern_warm_seconds > 0:
        print(f"  warm speedup vs direct:    {direct_seconds / pattern_warm_seconds:.2f}x")

    shape_counter = HilbertShapePattern2D(p)
    start = perf_counter()
    shape_results = [shape_counter.count(query) for query in queries]
    shape_seconds = perf_counter() - start
    if direct_results != shape_results:
        for idx, (query, direct, shape) in enumerate(
            zip(queries, direct_results, shape_results)
        ):
            if direct != shape:
                raise AssertionError(
                    f"shape benchmark mismatch at query {idx}: {query}, "
                    f"direct={direct}, shape={shape}"
                )
    print(f"  shape-recursion:           {shape_seconds:.6f}s")
    if shape_seconds > 0:
        print(f"  shape speedup vs direct:   {direct_seconds / shape_seconds:.2f}x")

    for name, counter in (
        ("cached prefix", HilbertCost2D(p)),
        ("analytical+rotation", HilbertAnalyticalPattern2D(p)),
    ):
        for phase in ("first", "warm"):
            start = perf_counter()
            results = [counter.count(query) for query in queries]
            seconds = perf_counter() - start
            if results != direct_results:
                raise AssertionError(f"{name} {phase} results differ from direct results")
            print(f"  {name} {phase}: {seconds:.6f}s")


def benchmark_shape_scaling(
    p_values: List[int] | None = None,
    query_count: int = 5000,
    check_count: int = 50,
    seed: int = 20260624,
) -> None:
    """
    Benchmark only the shape-recursion method across larger p values.

    Direct boundary traversal is used only for the first check_count queries,
    because it becomes too slow for large N.
    """
    if p_values is None:
        p_values = [8, 10, 12, 14, 16, 18]

    for p in p_values:
        queries = _random_queries(p, query_count, seed + p)
        counter = HilbertShapePattern2D(p)

        start = perf_counter()
        shape_results = [counter.count(query) for query in queries]
        shape_seconds = perf_counter() - start

        start = perf_counter()
        direct_results = [
            count_hilbert_crossings_2d_exact(p, query)
            for query in queries[:check_count]
        ]
        direct_seconds = perf_counter() - start
        if direct_results != shape_results[:check_count]:
            for idx, (query, direct, shape) in enumerate(
                zip(queries[:check_count], direct_results, shape_results[:check_count])
            ):
                if direct != shape:
                    raise AssertionError(
                        f"shape scaling mismatch at p={p}, query {idx}: {query}, "
                        f"direct={direct}, shape={shape}"
                    )

        print(
            f"shape scaling p={p}, N={1 << p}, queries={query_count}: "
            f"shape={shape_seconds:.6f}s, "
            f"direct_check_{check_count}={direct_seconds:.6f}s"
        )


class _CrossingCounter(Protocol):
    def count(self, query: Query) -> int:
        ...


@dataclass
class _DirectBoundaryCounter:
    p: int

    def count(self, query: Query) -> int:
        return count_hilbert_crossings_2d_exact(self.p, query)


COUNTER_FACTORIES: Dict[str, Callable[[int], _CrossingCounter]] = {
    "B1_direct": _DirectBoundaryCounter,
    "B2_prefix": HilbertCost2D,
    "B3_scanned_rotation": HilbertRotationPattern2D,
    "B4_recursive": HilbertShapePattern2D,
    "analytical_rotation": HilbertAnalyticalPattern2D,
}
COMPARISON_BATCH_SIZE = 32
COMPARISON_WARM_PASSES = 3
REFERENCE_LIMITS = {
    "full_coverage_max_p": 8,
    "direct_query_work": 100_000,
    "direct_total_work": 20_000_000,
    "line_total_work": 5_000_000,
    "cache_bytes": 64 * 1024 * 1024,
}


@dataclass(frozen=True)
class TimingSummary:
    calls: int
    total_ns: int
    median_ns: float
    p95_ns: int


@dataclass(frozen=True)
class ComparisonMismatch:
    method: str
    phase: str
    p: int
    query_id: int
    query: Query
    expected: int
    actual: int
    reference_and_analytical_sides: Dict[str, Tuple[int, int]]


@dataclass
class MethodComparison:
    method: str
    query_ids: List[int]
    skipped: Dict[int, str]
    status: str = "incomplete"
    counts: List[int] = field(default_factory=list)
    verified: List[bool] = field(default_factory=list)
    mismatches: List[ComparisonMismatch] = field(default_factory=list)
    construction_ns: Optional[int] = None
    first: Optional[TimingSummary] = None
    warm: Optional[TimingSummary] = None
    peak_python_bytes: Optional[int] = None
    peak_retained_entries: Optional[int] = None


@dataclass
class PrecisionComparison:
    p: int
    n: int
    seed: int
    workload_digest: str
    cases: List[QueryCase]
    expected_counts: List[int] = field(default_factory=list)
    methods: List[MethodComparison] = field(default_factory=list)


@dataclass
class ComparisonReport:
    bits: List[int]
    queries_per_precision: int
    base_seed: int
    environment: Dict[str, str]
    reference_limits: Dict[str, int]
    schema_version: int = 1
    status: str = "incomplete"
    verified_queries: int = 0
    batch_size: int = COMPARISON_BATCH_SIZE
    warm_passes: int = COMPARISON_WARM_PASSES
    precisions: List[PrecisionComparison] = field(default_factory=list)


def _clear_shape_caches() -> None:
    _oriented_child_specs.cache_clear()
    _shape_endpoint.cache_clear()


def _new_counter(method: str, p: int) -> _CrossingCounter:
    if method not in COUNTER_FACTORIES:
        raise ValueError(f"unknown comparison method {method}")
    if method == "B4_recursive":
        _clear_shape_caches()
    return COUNTER_FACTORIES[method](p)


def _select_comparison_queries(
    method: str, p: int, cases: Sequence[QueryCase]
) -> Tuple[List[int], Dict[int, str]]:
    """Preflight scans before running them; limits are per measured pass."""
    if method not in COUNTER_FACTORIES:
        raise ValueError(f"unknown comparison method {method}")
    if p <= REFERENCE_LIMITS["full_coverage_max_p"]:
        return list(range(len(cases))), {}
    selected: List[int] = []
    skipped: Dict[int, str] = {}
    cached_lines = set()
    work = 0
    n = 1 << p
    for index, case in enumerate(cases):
        (x1, y1), (x2, y2) = case.query
        reason = None
        added_work = 0
        lines = set()
        if method == "B1_direct":
            added_work = 4 * max(1, p) * (x2 - x1 + y2 - y1)
            if added_work > REFERENCE_LIMITS["direct_query_work"]:
                reason = "direct per-query scan-work limit"
            elif work + added_work > REFERENCE_LIMITS["direct_total_work"]:
                reason = "direct total scan-work limit"
        elif method in ("B2_prefix", "B3_scanned_rotation"):
            if len(selected) % COMPARISON_BATCH_SIZE == 0:
                cached_lines.clear()
            lines = {
                (axis, coordinate)
                for axis, coordinates in (("x", (x1, x2)), ("y", (y1, y2)))
                for coordinate in coordinates
                if 0 < coordinate < n
            }
            missing = lines - cached_lines
            added_work = len(missing) * n * (2 * max(1, p) + 4)
            # Conservative Python-list/tuple storage, including discovery scratch.
            cache_bytes = len(lines | cached_lines) * (n + 1) * 80
            if missing:
                cache_bytes += 96 * n
            if work + added_work > REFERENCE_LIMITS["line_total_work"]:
                reason = "complete-line scan-work limit"
            elif cache_bytes > REFERENCE_LIMITS["cache_bytes"]:
                reason = "complete-line cache-memory limit"
        if reason is not None:
            skipped[index] = reason
        else:
            selected.append(index)
            work += added_work
            cached_lines.update(lines)
    return selected, skipped


def _timing_summary(samples: Sequence[int]) -> TimingSummary:
    ordered = sorted(samples)
    return TimingSummary(
        len(ordered), sum(ordered), float(median(ordered)),
        ordered[(95 * len(ordered) + 99) // 100 - 1],
    )


def _retained_entries(counter: _CrossingCounter) -> int:
    if isinstance(counter, HilbertCost2D):
        return sum(
            len(prefix)
            for cache in (counter._horizontal_prefix, counter._vertical_prefix)
            for prefix in cache.values()
        )
    if isinstance(counter, HilbertRotationPattern2D):
        return sum(
            len(pattern.period) + len(pattern.prefix)
            for cache in (counter._original_horizontal, counter._rotated_horizontal)
            for pattern in cache._patterns.values()
        )
    if isinstance(counter, HilbertShapePattern2D):
        return (
            len(counter._memo_horizontal)
            + _oriented_child_specs.cache_info().currsize
            + _shape_endpoint.cache_info().currsize
        )
    return 0


def _measure_memory(
    method: str, p: int, cases: Sequence[QueryCase], query_ids: Sequence[int],
    expected: Sequence[int],
) -> Tuple[int, int]:
    retained = 0
    _clear_shape_caches()
    tracemalloc.start()
    try:
        for offset in range(0, len(query_ids), COMPARISON_BATCH_SIZE):
            counter = _new_counter(method, p)
            for query_id in query_ids[offset:offset + COMPARISON_BATCH_SIZE]:
                case = cases[query_id]
                actual = counter.count(case.query)
                if actual != expected[query_id]:
                    raise AssertionError(
                        f"memory-pass mismatch: {method}, p={p}, query_id={query_id}, "
                        f"query={case.query}, expected={expected[query_id]}, actual={actual}"
                    )
            retained = max(retained, _retained_entries(counter))
            del counter
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
        _clear_shape_caches()
    return peak, retained


def _mismatch(
    method: str, phase: str, p: int, case: QueryCase, expected: int, actual: int,
) -> ComparisonMismatch:
    (x1, y1), (x2, y2) = case.query
    n = 1 << p
    reference = HilbertShapePattern2D(p)
    analytical = HilbertAnalyticalPattern2D(p)
    details = {}
    for side, boundary, low, high, orientation in (
        ("bottom", y1, x1, x2, "I"),
        ("top", y2, x1, x2, "I"),
        ("left", n - x1, y1, y2, "R90"),
        ("right", n - x2, y1, y2, "R90"),
    ):
        details[side] = (
            reference._count_horizontal(p, orientation, boundary, low, high),
            analytical.count_horizontal(boundary, (low, high), orientation),
        )
    return ComparisonMismatch(
        method, phase, p, case.query_id, case.query, expected, actual, details
    )


def _measure_method(
    result: MethodComparison, p: int, cases: Sequence[QueryCase],
    expected: Sequence[int],
) -> None:
    if not result.query_ids:
        result.status = "skipped"
        return
    first_times = []
    warm_times = []
    construction = 0
    for offset in range(0, len(result.query_ids), COMPARISON_BATCH_SIZE):
        batch = result.query_ids[offset:offset + COMPARISON_BATCH_SIZE]
        start = perf_counter_ns()
        counter = _new_counter(result.method, p)
        construction += perf_counter_ns() - start
        for phase in range(COMPARISON_WARM_PASSES + 1):
            for position, query_id in enumerate(batch):
                case = cases[query_id]
                start = perf_counter_ns()
                actual = counter.count(case.query)
                elapsed = perf_counter_ns() - start
                matches = actual == expected[query_id]
                if phase == 0:
                    result.counts.append(actual)
                    result.verified.append(matches)
                    first_times.append(elapsed)
                else:
                    result.verified[offset + position] &= matches
                    warm_times.append(elapsed)
                if not matches:
                    result.mismatches.append(
                        _mismatch(
                            result.method, "first" if phase == 0 else f"warm_{phase}",
                            p, case, expected[query_id], actual,
                        )
                    )
        del counter
    result.construction_ns = construction
    result.first = _timing_summary(first_times)
    result.warm = _timing_summary(warm_times)
    if result.mismatches:
        result.status = "failed"
        return
    result.peak_python_bytes, result.peak_retained_entries = _measure_memory(
        result.method, p, cases, result.query_ids, expected
    )
    result.status = "partial" if result.skipped else "complete"


def _validate_comparison_request(bits: Sequence[int], query_count: int) -> None:
    if not bits or any(type(p) is not int or not (0 <= p <= 32) for p in bits):
        raise ValueError("comparison bits must be integers in [0, 32]")
    if len(set(bits)) != len(bits):
        raise ValueError("comparison bit values must be distinct")
    if type(query_count) is not int or query_count < 1:
        raise ValueError("query count must be a positive integer")
    for p in bits:
        n = 1 << p
        if query_count > (n * (n + 1) // 2) ** 2:
            raise ValueError(f"p={p} has fewer than {query_count} distinct rectangles")


def compare_methods(
    bits: Sequence[int], query_count: int, base_seed: int, output: Path,
) -> ComparisonReport:
    """Verify every proposed result; persist exact coverage even on interruption."""
    _validate_comparison_request(bits, query_count)
    report = ComparisonReport(
        list(bits), query_count, base_seed,
        {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        dict(REFERENCE_LIMITS),
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    def persist() -> None:
        with output.open("w", encoding="utf-8") as stream:
            json.dump(asdict(report), stream, indent=2)
            stream.write("\n")

    persist()
    try:
        for p in bits:
            cases = generate_query_workload(p, query_count, base_seed)
            precision = PrecisionComparison(
                p, 1 << p, base_seed + p, workload_digest(cases), cases
            )
            report.precisions.append(precision)
            for offset in range(0, len(cases), COMPARISON_BATCH_SIZE):
                reference = _new_counter("B4_recursive", p)
                precision.expected_counts.extend(
                    reference.count(case.query)
                    for case in cases[offset:offset + COMPARISON_BATCH_SIZE]
                )
                del reference
            _clear_shape_caches()
            print(f"p={p}, N={1 << p}: {len(cases)} exact reference counts", flush=True)
            for method in COUNTER_FACTORIES:
                selected, skipped = _select_comparison_queries(method, p, cases)
                result = MethodComparison(method, selected, skipped)
                precision.methods.append(result)
                _measure_method(result, p, cases, precision.expected_counts)
                if method == "analytical_rotation":
                    report.verified_queries += sum(result.verified)
                persist()
                print(
                    f"  {method}: {result.status}, "
                    f"{sum(result.verified)}/{len(cases)} verified, "
                    f"{len(result.mismatches)} mismatches",
                    flush=True,
                )
            if any(result.mismatches for result in precision.methods):
                report.status = "failed"
                break
        else:
            report.status = "complete"
    finally:
        _clear_shape_caches()
        persist()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--compare", action="store_true", help="run the precision matrix")
    parser.add_argument("--bits", nargs="+", type=int, help="bits per coordinate")
    parser.add_argument("--queries", type=int, help="unique queries per precision (1000)")
    parser.add_argument("--seed", type=int, help="base seed (20260624); each p uses seed+p")
    parser.add_argument("--output", type=Path, help="JSON report path; required with --compare")
    args = parser.parse_args()
    if args.compare:
        bits = args.bits if args.bits is not None else DEFAULT_COMPARISON_BITS
        query_count = args.queries if args.queries is not None else 1000
        base_seed = args.seed if args.seed is not None else 20260624
        if args.output is None:
            parser.error("--compare requires --output")
        try:
            _validate_comparison_request(bits, query_count)
        except ValueError as error:
            parser.error(str(error))
        report = compare_methods(bits, query_count, base_seed, args.output)
        if report.status != "complete":
            raise SystemExit(f"Comparison failed; see {args.output}")
        print(f"Verified {report.verified_queries} proposed results; report: {args.output}")
    elif any(value is not None for value in (args.bits, args.queries, args.seed, args.output)):
        parser.error("--bits, --queries, --seed and --output require --compare")
    else:
        verify(max_p=6, random_trials=5000)
        benchmark(p=10, query_count=2000)


if __name__ == "__main__":
    main()
