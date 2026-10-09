"""Exact, iterative Skilling Hilbert crossings in dimensions 2 through 6.

Queries are half-open boxes. The result counts consecutive curve cells with
different query membership, not elapsed time, pages, or contiguous intervals.

Each Hilbert edge is either inside a child or connects consecutive children.
At each bit level, the counter adds the inter-child crossings and replaces
each partially intersected child by its clipped box in canonical Hilbert
coordinates. Identical normalized boxes are merged with integer tile
multiplicities BEFORE advancing a level. No spatial origins are retained.

For a fixed original interval [L,U) and current side s, clipped intervals
have lower endpoint 0 or L%s and upper endpoint s or U%s. Axis permutations
and reflections give at most K(d)=d!*8**d different normalized shapes per
level, independent of N=2**p, volume, and face area. There are at most p
levels and 2**d children per shape. Expected dictionary work is bounded by
O((p+1)*d*2**d*K(d)); a conservative worst-case dictionary-collision factor
K(d) still gives O((p+1)*F(d)). This is NOT an O(d*p) claim.

An interval catalogue has at most 6*d+1 distinct entries. A packed state is
only a d-tuple of catalogue IDs; each child still requires O(d) work. Two
frontiers need O(K(d)) weighted states, plus O(d**2+d*2**d) level metadata.
Shared tables use O(d*2**d+11**d) entries. The 11**d table stores analytically
derived LOCAL connector counts for four-position membership masks, not
complete query answers. It never grows with p or the number of queries.

The bounds count integer arithmetic operations. Coordinates and weights
need O(d*p) bits; packed shape IDs need O(d*log(d)) bits. Integer bit work
and bytes must not be mistaken for fixed-cost arbitrary-precision words.
Even accounting for these widths leaves only d,p factors, not a grid scan:
O((p+1)**2*G(d)) elementary bit work is a conservative bound. Reflection of
canonical axis 0 reverses the path, so the counter also merges those two
equivalent query shapes.

Local connector formula:
With h=s/2, each normal-j connector joins h-1 to h. Its first j tangential coordinates
belong to Pj, with P0={()}, P1={(0,),(s-1,)}, and the disjoint grammar
Pj = P(j-1) x {0} union P(j-2) x {h-1,h} x {h}, for j>=2. Coordinate j+1, if present,
is h; later coordinates are zero. These are the 2**j normal-j connectors
between successive Gray-code children; all normals total 2**d-1 edges.
Let a,b,c,z indicate membership at 0,h-1,h,s-1 on each axis.
The tangential prefix patterns have weight W0=1, W1=a0+z0, and
Wj=W(j-1)*a(j-1)+W(j-2)*(b(j-2)+c(j-2))*c(j-1).
For normal j, multiply Wj by c(j+1) and the later a's, when present.
Multiplication by b_j+c_j-2*b_j*c_j counts membership-changing connectors.
Prefix and suffix passes evaluate all normals in O(d), without visiting
2**d-1 connectors. Reflection reverses the four flags.

Child rules:
Spatial quadrant q is the Gray code of its child-order index. Gray
decoding's carry reverses the local curve when parity(q)=1; reversal of a
Skilling curve is reflection of canonical axis 0. The final inverse
exchange pass, from axis d-1 down to 0, flips coordinate 0 for q_i=1 and
swaps coordinates 0 and i for q_i=0. These signed permutations are
independent of p and are generated analytically below.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from math import factorial
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple


Point = Tuple[int, ...]
Box = Tuple[Point, Point]
SUPPORTED_DIMENSIONS = (2, 3, 4, 5, 6)
DEFAULT_BITS = (4, 8, 16, 17, 18, 19, 20, 32)
FLAG_MASKS = (0, 1, 2, 3, 4, 6, 7, 8, 12, 14, 15)
FLAG_CODES = {mask: code for code, mask in enumerate(FLAG_MASKS)}
UNCOMPUTED = 255


def _validate_dimension(d: int) -> None:
    if type(d) is not int or d not in SUPPORTED_DIMENSIONS:
        raise ValueError("d must be an integer in [2, 6]")


def _validate_precision(p: int) -> None:
    if type(p) is not int or p < 0:
        raise ValueError("p must be a non-negative integer")


def _validate_box(p: int, d: int, query: Box) -> Box:
    if not isinstance(query, (tuple, list)) or len(query) != 2:
        raise ValueError("query must contain lower and upper coordinate sequences")
    low, high = query
    if any(not isinstance(bound, (tuple, list)) or len(bound) != d for bound in (low, high)):
        raise ValueError(f"query bounds must each contain {d} coordinates")
    if any(type(value) is not int for bound in (low, high) for value in bound):
        raise ValueError("query coordinates must be integers")
    side = 1 << p
    if any(not 0 <= a < b <= side for a, b in zip(low, high)):
        raise ValueError(f"query must satisfy 0 <= low[i] < high[i] <= {side}")
    return tuple(low), tuple(high)


@dataclass(frozen=True)
class HilbertTransform:
    """Target axis i receives source axis permutation[i], optionally reflected."""

    permutation: Point
    flips: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.permutation, (tuple, list)):
            raise ValueError("permutation must be an axis sequence")
        d = len(self.permutation)
        _validate_dimension(d)
        seen = 0
        for axis in self.permutation:
            if type(axis) is not int or not 0 <= axis < d or seen & (1 << axis):
                raise ValueError("permutation must contain every axis exactly once")
            seen |= 1 << axis
        if type(self.flips) is not int or not 0 <= self.flips < 1 << d:
            raise ValueError("flips must be a non-negative d-bit integer")
        object.__setattr__(self, "permutation", tuple(self.permutation))


def _inverse_box(query: Box, side: int, transform: HilbertTransform) -> Box:
    low, high = query
    result_low = [0] * len(low)
    result_high = [0] * len(low)
    for target, source in enumerate(transform.permutation):
        if (transform.flips >> target) & 1:
            result_low[source] = side - high[target]
            result_high[source] = side - low[target]
        else:
            result_low[source] = low[target]
            result_high[source] = high[target]
    return tuple(result_low), tuple(result_high)


class ChildRule(NamedTuple):
    permutation: Point
    flips: int


def _analytical_child_rules(d: int) -> Tuple[ChildRule, ...]:
    rules = []
    for quadrant in range(1 << d):
        permutation = list(range(d))
        flips = bin(quadrant).count("1") % 2
        for axis in range(d - 1, -1, -1):
            if (quadrant >> axis) & 1:
                flips ^= 1
            else:
                permutation[0], permutation[axis] = permutation[axis], permutation[0]
                difference = (flips ^ (flips >> axis)) & 1
                flips ^= difference | (difference << axis)
        rules.append(ChildRule(tuple(permutation), flips))
    return tuple(rules)


def _local_crossings(masks: Sequence[int]) -> int:
    flags = [
        (mask & 1, (mask >> 1) & 1, (mask >> 2) & 1, (mask >> 3) & 1)
        for mask in masks
    ]
    d = len(flags)
    prefix = [1, flags[0][0] + flags[0][3]]
    for length in range(2, d + 1):
        previous = flags[length - 2]
        current = flags[length - 1]
        prefix.append(
            prefix[-1] * current[0]
            + prefix[-2] * (previous[1] + previous[2]) * current[2]
        )
    suffix = [1] * (d + 1)
    for axis in range(d - 1, -1, -1):
        suffix[axis] = flags[axis][0] * suffix[axis + 1]
    result = 0
    for normal in range(d):
        tangent = prefix[normal]
        if normal + 1 < d:
            tangent *= flags[normal + 1][2] * suffix[normal + 2]
        b, c = flags[normal][1:3]
        result += (b + c - 2 * b * c) * tangent
    return result


@dataclass
class _DimensionRules:
    children: Tuple[ChildRule, ...]
    field_bits: int
    shifts: Point
    profile_powers: Point
    child_masks: Tuple[Tuple[int, int], ...]
    local_patterns: bytearray


@lru_cache(maxsize=len(SUPPORTED_DIMENSIONS))
def _dimension_rules(d: int) -> _DimensionRules:
    _validate_dimension(d)
    field_bits = (6 * d).bit_length()
    all_children = (1 << (1 << d)) - 1
    child_masks = []
    for axis in range(d):
        zero = sum(1 << q for q in range(1 << d) if not (q >> axis) & 1)
        child_masks.append((zero, all_children ^ zero))
    return _DimensionRules(
        _analytical_child_rules(d),
        field_bits,
        tuple(axis * field_bits for axis in range(d)),
        tuple(11 ** axis for axis in range(d)),
        tuple(child_masks),
        bytearray([UNCOMPUTED]) * (11 ** d),
    )


class _Catalogue(NamedTuple):
    intervals: Tuple[Tuple[int, int], ...]
    indices: Dict[Tuple[int, int], int]
    flags: Tuple[int, ...]
    reflected: Tuple[int, ...]


def _interval_catalogue(query: Box, side: int) -> _Catalogue:
    intervals = [(0, side)]
    indices = {(0, side): 0}
    for low, high in zip(*query):
        lower = low & (side - 1)
        upper = high & (side - 1)
        for a, b in ((lower, side), (0, upper), (lower, upper)):
            if a < b:
                for interval in ((a, b), (side - b, side - a)):
                    if interval not in indices:
                        indices[interval] = len(intervals)
                        intervals.append(interval)
    half = side // 2
    markers = (0, half - 1, half, side - 1)
    flags = tuple(
        sum(int(low <= marker < high) << bit for bit, marker in enumerate(markers))
        for low, high in intervals
    )
    reflected = tuple(indices[(side - high, side - low)] for low, high in intervals)
    return _Catalogue(tuple(intervals), indices, flags, reflected)


class _LevelRules(NamedTuple):
    profiles: Tuple[Tuple[int, ...], ...]
    allowed_children: Tuple[Tuple[int, ...], ...]
    child_rows: Tuple[Tuple[Tuple[int, ...], ...], ...]


def _level_rules(
    rules: _DimensionRules, current: _Catalogue, following: Optional[_Catalogue], side: int
) -> _LevelRules:
    d = len(rules.children[0].permutation)
    half = side // 2
    profiles = tuple(
        tuple(FLAG_CODES[mask] * power for mask in current.flags)
        for power in rules.profile_powers
    )
    if following is None:
        return _LevelRules(profiles, (), ())
    all_children = (1 << (1 << d)) - 1
    allowed = tuple(
        tuple(
            zero if high <= half else one if low >= half else all_children
            for low, high in current.intervals
        )
        for zero, one in rules.child_masks
    )
    split_ids = {}
    for quadrant in (0, 1):
        for flip in (0, 1):
            entries = []
            for low, high in current.intervals:
                a = max(0, low - quadrant * half)
                b = min(half, high - quadrant * half)
                if a >= b:
                    entries.append(-1)
                else:
                    interval = (half - b, half - a) if flip else (a, b)
                    entries.append(following.indices[interval])
            split_ids[quadrant, flip] = entries
    rows = {
        (quadrant, flip, target): tuple(
            value << shift if value >= 0 else -1
            for value in split_ids[quadrant, flip]
        )
        for quadrant in (0, 1)
        for flip in (0, 1)
        for target, shift in enumerate(rules.shifts)
    }
    child_rows = tuple(
        tuple(
            rows[(quadrant >> axis) & 1, (child.flips >> axis) & 1, child.permutation[axis]]
            for axis in range(d)
        )
        for quadrant, child in enumerate(rules.children)
    )
    return _LevelRules(profiles, allowed, child_rows)


@dataclass
class CountingStats:
    levels: int = 0
    states: int = 0
    child_transitions: int = 0
    merged_children: int = 0
    peak_states: int = 0
    level_states: List[int] = field(default_factory=list)


class StateLimitExceeded(RuntimeError):
    def __init__(self, p: int, d: int, level: int, limit: int):
        self.p, self.d, self.level, self.limit = p, d, level, limit
        super().__init__(f"p={p}, d={d}: state limit {limit} exceeded at remaining bits={level}")


@dataclass(frozen=True)
class HilbertAnalyticalPatternND:
    p: int
    d: int

    def __post_init__(self) -> None:
        _validate_precision(self.p)
        _validate_dimension(self.d)

    @property
    def n(self) -> int:
        return 1 << self.p

    @property
    def shape_bound(self) -> int:
        return factorial(self.d) * 8 ** self.d

    def count(
        self,
        query: Box,
        transform: Optional[HilbertTransform] = None,
        stats: Optional[CountingStats] = None,
        max_states: Optional[int] = None,
    ) -> int:
        query = _validate_box(self.p, self.d, query)
        if transform is not None:
            if not isinstance(transform, HilbertTransform) or len(transform.permutation) != self.d:
                raise ValueError("transform must be a HilbertTransform of the same dimension")
            query = _inverse_box(query, self.n, transform)
        if max_states is not None and (type(max_states) is not int or max_states < 1):
            raise ValueError("max_states must be a positive integer or None")
        if stats is not None and not isinstance(stats, CountingStats):
            raise ValueError("stats must be CountingStats or None")
        if stats is not None:
            stats.levels = stats.states = stats.child_transitions = 0
            stats.merged_children = stats.peak_states = 0
            stats.level_states.clear()
        if self.p == 0 or query == ((0,) * self.d, (self.n,) * self.d):
            return 0

        rules = _dimension_rules(self.d)
        shifts = rules.shifts
        field_mask = (1 << rules.field_bits) - 1
        all_children = (1 << (1 << self.d)) - 1
        patterns = rules.local_patterns
        catalogue = _interval_catalogue(query, self.n)
        initial = sum(
            catalogue.indices[interval] << shift
            for interval, shift in zip(zip(*query), shifts)
        )
        first = initial & field_mask
        initial += min(first, catalogue.reflected[first]) - first
        frontier = {initial: 1}
        result = 0
        for level in range(self.p, 0, -1):
            if not frontier:
                break
            side = 1 << level
            following_catalogue = _interval_catalogue(query, side // 2) if level > 1 else None
            following_reflections = following_catalogue.reflected if following_catalogue is not None else ()
            level_rules = _level_rules(rules, catalogue, following_catalogue, side)
            following: Dict[int, int] = {}
            if stats is not None:
                stats.levels += 1
                stats.states += len(frontier)
                stats.peak_states = max(stats.peak_states, len(frontier))
                stats.level_states.append(len(frontier))
            for state, multiplicity in frontier.items():
                identifiers = tuple((state >> shift) & field_mask for shift in shifts)
                profile = sum(
                    entries[identifier]
                    for entries, identifier in zip(level_rules.profiles, identifiers)
                )
                local = patterns[profile]
                if local == UNCOMPUTED:
                    local = _local_crossings(tuple(catalogue.flags[i] for i in identifiers))
                    patterns[profile] = local
                result += multiplicity * local
                if level == 1:
                    continue
                allowed = all_children
                for entries, identifier in zip(level_rules.allowed_children, identifiers):
                    allowed &= entries[identifier]
                while allowed:
                    bit = allowed & -allowed
                    allowed ^= bit
                    rows = level_rules.child_rows[bit.bit_length() - 1]
                    child_state = sum(row[i] for row, i in zip(rows, identifiers))
                    if stats is not None:
                        stats.child_transitions += 1
                    if child_state == 0:
                        continue
                    # Reversing a Skilling path reflects canonical axis 0.
                    first = child_state & field_mask
                    reflected = following_reflections[first]
                    if reflected < first:
                        child_state += reflected - first
                    previous = following.get(child_state)
                    if previous is None:
                        if max_states is not None and len(following) >= max_states:
                            if stats is not None:
                                stats.peak_states = max(stats.peak_states, len(following))
                            raise StateLimitExceeded(self.p, self.d, level - 1, max_states)
                        following[child_state] = multiplicity
                    else:
                        following[child_state] = previous + multiplicity
                        if stats is not None:
                            stats.merged_children += 1
            frontier = following
            if following_catalogue is not None:
                catalogue = following_catalogue
        return result


def reference_point(p: int, d: int, distance: int) -> Point:
    """Independent inverse Skilling mapping; never used by the analytical counter."""
    _validate_precision(p)
    _validate_dimension(d)
    if type(distance) is not int or not 0 <= distance < 1 << (p * d):
        raise ValueError("distance must be an integer inside the curve")
    coordinates = [
        sum(((distance >> (bit * d + d - axis - 1)) & 1) << bit for bit in range(p))
        for axis in range(d)
    ]
    correction = coordinates[-1] >> 1
    for axis in range(d - 1, 0, -1):
        coordinates[axis] ^= coordinates[axis - 1]
    coordinates[0] ^= correction
    for bit in range(1, p):
        flag = 1 << bit
        mask = flag - 1
        for axis in range(d - 1, -1, -1):
            if coordinates[axis] & flag:
                coordinates[0] ^= mask
            else:
                exchange = (coordinates[0] ^ coordinates[axis]) & mask
                coordinates[0] ^= exchange
                coordinates[axis] ^= exchange
    return tuple(coordinates)


@lru_cache(maxsize=len(SUPPORTED_DIMENSIONS))
def _reference_child_rules(d: int) -> Tuple[Tuple[Point, ChildRule], ...]:
    unit = [reference_point(1, d, h) for h in range(1 << d)]
    larger = [reference_point(2, d, h) for h in range(1 << (2 * d))]
    result = []
    for start in range(0, len(larger), len(unit)):
        segment = larger[start:start + len(unit)]
        quadrant = tuple(value // 2 for value in segment[0])
        local = [
            tuple(value - 2 * q for value, q in zip(point, quadrant))
            for point in segment
        ]
        flips = sum(value << axis for axis, value in enumerate(local[0]))
        permutation = [-1] * d
        for (a, b), (c, e) in zip(zip(unit, unit[1:]), zip(local, local[1:])):
            source = next(axis for axis in range(d) if a[axis] != b[axis])
            target = next(axis for axis in range(d) if c[axis] != e[axis])
            if permutation[target] not in (-1, source):
                raise ArithmeticError("inconsistent reference child permutation")
            permutation[target] = source
        if sorted(permutation) != list(range(d)):
            raise ArithmeticError("incomplete reference child permutation")
        rule = ChildRule(tuple(permutation), flips)
        for point, expected in zip(unit, local):
            actual = tuple(
                1 - point[source] if (flips >> axis) & 1 else point[source]
                for axis, source in enumerate(rule.permutation)
            )
            if actual != expected:
                raise ArithmeticError("reference child transform does not match its path")
        result.append((quadrant, rule))
    return tuple(result)


@lru_cache(maxsize=256)
def _reference_connectors(p: int, d: int) -> Tuple[Tuple[Point, Point], ...]:
    length = 1 << (d * (p - 1))
    return tuple(
        (reference_point(p, d, child * length - 1), reference_point(p, d, child * length))
        for child in range(1, 1 << d)
    )


def _inside(query: Box, point: Point) -> bool:
    return all(low <= value < high for low, high, value in zip(*query, point))


def reference_crossings(
    p: int,
    d: int,
    query: Box,
    transform: Optional[HilbertTransform] = None,
    max_states: Optional[int] = None,
) -> int:
    """Recursive internal-edge oracle with a fresh cache for each query.

    Child transforms are inferred from independent inverse paths. Connector
    endpoints are decoded, not calculated by the analytical local recurrence.
    """
    _validate_precision(p)
    _validate_dimension(d)
    query = _validate_box(p, d, query)
    if transform is not None:
        if not isinstance(transform, HilbertTransform) or len(transform.permutation) != d:
            raise ValueError("transform must be a HilbertTransform of the same dimension")
        query = _inverse_box(query, 1 << p, transform)
    if max_states is not None and (type(max_states) is not int or max_states < 1):
        raise ValueError("max_states must be a positive integer or None")
    if p == 0:
        return 0
    children = _reference_child_rules(d)
    memo: Dict[Tuple[int, Box], int] = {}
    evaluated = 0

    def internal_edges(bits: int, box: Box) -> int:
        nonlocal evaluated
        side = 1 << bits
        low, high = box
        if box == ((0,) * d, (side,) * d):
            return (1 << (d * bits)) - 1
        if all(b - a == 1 for a, b in zip(low, high)):
            return 0
        if side - high[0] < low[0]:
            low = (side - high[0],) + low[1:]
            high = (side - box[0][0],) + high[1:]
            box = low, high
        key = bits, box
        if key in memo:
            return memo[key]
        if max_states is not None and evaluated >= max_states:
            raise StateLimitExceeded(p, d, bits, max_states)
        evaluated += 1
        half = side // 2
        total = 0
        for quadrant, rule in children:
            child_low = [0] * d
            child_high = [0] * d
            for axis, source in enumerate(rule.permutation):
                a = max(low[axis], quadrant[axis] * half) - quadrant[axis] * half
                b = min(high[axis], (quadrant[axis] + 1) * half) - quadrant[axis] * half
                if a >= b:
                    break
                if (rule.flips >> axis) & 1:
                    child_low[source], child_high[source] = half - b, half - a
                else:
                    child_low[source], child_high[source] = a, b
            else:
                total += internal_edges(bits - 1, (tuple(child_low), tuple(child_high)))
        total += sum(
            _inside(box, first) and _inside(box, second)
            for first, second in _reference_connectors(bits, d)
        )
        memo[key] = total
        return total

    volume = 1
    for low, high in zip(*query):
        volume *= high - low
    start = (0,) * d
    end = ((1 << p) - 1,) + (0,) * (d - 1)
    try:
        edges = internal_edges(p, query)
        return 2 * (volume - edges) - _inside(query, start) - _inside(query, end)
    finally:
        memo.clear()


class _ReferenceMasks(NamedTuple):
    edge_masks: Tuple[Tuple[int, ...], ...]
    child_masks: Tuple[Tuple[int, int], ...]


@lru_cache(maxsize=len(SUPPORTED_DIMENSIONS))
def _reference_masks(d: int) -> _ReferenceMasks:
    """Decode dimension-only connector masks independently of the analytical formula."""
    connectors = _reference_connectors(2, d)
    children = _reference_child_rules(d)
    edge_masks = tuple(
        tuple(
            sum(
                1 << index
                for index, (first, second) in enumerate(connectors)
                if (profile >> first[axis]) & 1 and (profile >> second[axis]) & 1
            )
            for profile in range(16)
        )
        for axis in range(d)
    )
    all_children = (1 << len(children)) - 1
    child_masks = []
    for axis in range(d):
        zero = sum(
            1 << index for index, (quadrant, _) in enumerate(children) if quadrant[axis] == 0
        )
        child_masks.append((zero, all_children ^ zero))
    return _ReferenceMasks(edge_masks, tuple(child_masks))


def iterative_reference_crossings(
    p: int,
    d: int,
    query: Box,
    transform: Optional[HilbertTransform] = None,
    max_states: Optional[int] = None,
    stats: Optional[CountingStats] = None,
) -> int:
    """Independent internal-edge oracle retaining only two weighted frontiers.

    Unlike the analytical counter, keys encode literal inclusive coordinates,
    not interval-catalogue IDs. Child transforms come from decoded order-two
    paths. The order-two connector coordinates 0,1,2,3 represent
    0,half-1,half,side-1 at every level, including the aliases at p=1.
    Axis membership selects decoded connectors by bitmask intersection.
    Masks have at most 63 edge bits for d<=6; their general-d width is 2**d,
    not an arbitrarily large vector hidden in a constant-cost scalar.

    Summing inter-child internal edges and fully included child paths gives
    E. The result is then 2*(V-E)-start_inside-end_inside. No analytical
    child rules, connector recurrence, interval catalogue, or counter is used.
    max_states limits one frontier, rather than all states across p levels.
    """
    _validate_precision(p)
    _validate_dimension(d)
    query = _validate_box(p, d, query)
    side = 1 << p
    if transform is not None:
        if not isinstance(transform, HilbertTransform) or len(transform.permutation) != d:
            raise ValueError("transform must be a HilbertTransform of the same dimension")
        query = _inverse_box(query, side, transform)
    if max_states is not None and (type(max_states) is not int or max_states < 1):
        raise ValueError("max_states must be a positive integer or None")
    if stats is not None and not isinstance(stats, CountingStats):
        raise ValueError("stats must be CountingStats or None")
    if stats is not None:
        stats.levels = stats.states = stats.child_transitions = 0
        stats.merged_children = stats.peak_states = 0
        stats.level_states.clear()
    if p == 0 or query == ((0,) * d, (side,) * d):
        return 0
    volume = 1
    for low, high in zip(*query):
        volume *= high - low
    endpoint_hits = _inside(query, (0,) * d) + _inside(query, (side - 1,) + (0,) * (d - 1))
    if volume == 1:
        return 2 - endpoint_hits

    children = _reference_child_rules(d)
    masks = _reference_masks(d)
    all_children = (1 << len(children)) - 1
    all_edges = (1 << (len(children) - 1)) - 1
    initial = 0
    for axis, (low, high) in enumerate(zip(*query)):
        initial |= (low | ((high - 1) << p)) << (2 * axis * p)
    frontier = {initial: 1}
    edges = 0
    for level in range(p, 0, -1):
        if not frontier:
            break
        half = 1 << (level - 1)
        coordinate_mask = (half << 1) - 1
        child_bits = level - 1
        child_max = half - 1
        full_child = sum(child_max << ((2 * axis + 1) * child_bits) for axis in range(d))
        full_child_edges = (1 << (d * child_bits)) - 1
        child_rows = tuple(
            tuple(
                (axis, quadrant[axis] * half, 2 * source * child_bits, (rule.flips >> axis) & 1)
                for axis, source in enumerate(rule.permutation)
            )
            for quadrant, rule in children
        ) if level > 1 else ()
        following: Dict[int, int] = {}
        if stats is not None:
            stats.levels += 1
            stats.states += len(frontier)
            stats.peak_states = max(stats.peak_states, len(frontier))
            stats.level_states.append(len(frontier))
        for state, multiplicity in frontier.items():
            low = [0] * d
            high = [0] * d
            remaining = state
            edge_choices = all_edges
            child_choices = all_children
            for axis in range(d):
                a = remaining & coordinate_mask
                remaining >>= level
                b = remaining & coordinate_mask
                remaining >>= level
                if a > b:
                    raise ArithmeticError("invalid packed reference interval")
                low[axis], high[axis] = a, b
                profile = (
                    int(a == 0) | (int(a <= child_max <= b) << 1)
                    | (int(a <= half <= b) << 2) | (int(b == coordinate_mask) << 3)
                )
                edge_choices &= masks.edge_masks[axis][profile]
                if b < half:
                    child_choices &= masks.child_masks[axis][0]
                elif a >= half:
                    child_choices &= masks.child_masks[axis][1]
            if remaining or not child_choices:
                raise ArithmeticError("invalid packed reference shape or child mask")
            edges += multiplicity * bin(edge_choices).count("1")
            if level == 1:
                continue
            while child_choices:
                bit = child_choices & -child_choices
                child_choices ^= bit
                child_state = 0
                singleton = True
                for axis, origin, shift, flip in child_rows[bit.bit_length() - 1]:
                    a = max(0, low[axis] - origin)
                    b = min(child_max, high[axis] - origin)
                    if a > b:
                        raise ArithmeticError("reference child mask selected an empty intersection")
                    if flip:
                        a, b = child_max - b, child_max - a
                    child_state |= (a | (b << child_bits)) << shift
                    if a != b:
                        singleton = False
                if stats is not None:
                    stats.child_transitions += 1
                if singleton:
                    continue
                if child_state == full_child:
                    edges += multiplicity * full_child_edges
                    continue
                a = child_state & child_max
                b = (child_state >> child_bits) & child_max
                if child_max - b < a:
                    child_state += (
                        (child_max - b) | ((child_max - a) << child_bits)
                    ) - (a | (b << child_bits))
                previous = following.get(child_state)
                if previous is None:
                    if max_states is not None and len(following) >= max_states:
                        if stats is not None:
                            stats.peak_states = max(stats.peak_states, len(following))
                        raise StateLimitExceeded(p, d, level - 1, max_states)
                    following[child_state] = multiplicity
                else:
                    following[child_state] = previous + multiplicity
                    if stats is not None:
                        stats.merged_children += 1
        frontier = following
    return 2 * (volume - edges) - endpoint_hits


class QueryCase(NamedTuple):
    query_id: int
    category: str
    bounds: Box


def workload_seed(base_seed: int, d: int, p: int) -> int:
    digest = hashlib.sha256(f"{base_seed}:{d}:{p}".encode("ascii")).digest()
    return int.from_bytes(digest[:16], "big")


def generate_workload(p: int, d: int, count: int = 1000, seed: int = 20260624) -> List[QueryCase]:
    """Generate distinct mixed boxes; each (seed,d,p) uses a different random stream."""
    _validate_precision(p)
    _validate_dimension(d)
    if p < 2:
        raise ValueError("mixed workloads require p >= 2; use explicit boxes at p=0 or p=1")
    side = 1 << p
    possible = (side * (side + 1) // 2) ** d
    if type(count) is not int or not 1 <= count <= possible:
        raise ValueError(f"count must be an integer in [1, {possible}]")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    rng = Random(workload_seed(seed, d, p))
    quotas = [count * 6 // 10] + [count // 10] * 4
    for index in range(count - sum(quotas)):
        quotas[index % len(quotas)] += 1
    categories = ("random", "small", "strip", "edge", "dyadic")
    seen = set()
    cases: List[QueryCase] = []

    def placed(widths: Sequence[int]) -> Box:
        low = tuple(rng.randrange(side - width + 1) for width in widths)
        return low, tuple(a + width for a, width in zip(low, widths))

    def varied() -> Box:
        low = tuple(rng.randrange(side) for _ in range(d))
        return low, tuple(rng.randrange(a + 1, side + 1) for a in low)

    for category, quota in zip(categories, quotas):
        required: List[Box] = []
        if category == "small":
            required = [
                (tuple((side - 1) * bit for bit in corner),
                 tuple((side - 1) * bit + 1 for bit in corner))
                for corner in itertools.product((0, 1), repeat=d)
            ]
        elif category == "strip":
            for axis in range(d):
                for boundary in (0, side - 1):
                    low = [0] * d
                    high = [side] * d
                    low[axis], high[axis] = boundary, boundary + 1
                    required.append((tuple(low), tuple(high)))
        elif category == "edge":
            required = [((0,) * d, (side,) * d)]
        elif category == "dyadic":
            for axis in range(d):
                low = [0] * d
                high = [side] * d
                high[axis] = side // 2
                required.append((tuple(low), tuple(high)))
                low[axis], high[axis] = side // 2, side
                required.append((tuple(low), tuple(high)))
        added = 0
        attempts = 0
        while added < quota:
            attempts += 1
            if attempts > max(10000, 100 * count):
                raise RuntimeError(f"cannot generate {quota} distinct {category} boxes at p={p},d={d}")
            if required:
                query = required.pop(0)
            elif category == "random":
                choice = rng.randrange(4)
                if choice == 0:
                    query = placed([rng.randrange(max(1, side // 4), side + 1) for _ in range(d)])
                elif choice == 1:
                    query = placed([rng.randrange(1, (1 << rng.randrange(1, p + 1)) + 1) for _ in range(d)])
                else:
                    query = varied()
            elif category == "small":
                query = placed([rng.randrange(1, min(side, 8) + 1) for _ in range(d)])
            elif category == "strip":
                narrow = rng.randrange(d)
                widths = [rng.randrange(max(1, side // 2), side + 1) for _ in range(d)]
                if rng.randrange(2):
                    widths[narrow] = rng.randrange(1, min(side, 2) + 1)
                else:
                    widths = [
                        width if axis == narrow else rng.randrange(1, min(side, 2) + 1)
                        for axis, width in enumerate(widths)
                    ]
                query = placed(widths)
            elif category == "edge":
                low, high = varied()
                low, high = list(low), list(high)
                for axis in rng.sample(range(d), rng.randrange(1, d + 1)):
                    if rng.randrange(2):
                        low[axis] = 0
                    else:
                        high[axis] = side
                query = tuple(low), tuple(high)
            else:
                intervals = []
                for _ in range(d):
                    width = 1 << rng.randrange(p + 1)
                    start = rng.randrange(side // width) * width
                    end = start + width
                    start = max(0, min(end - 1, start + rng.choice((-1, 0, 1))))
                    end = min(side, max(start + 1, end + rng.choice((-1, 0, 1))))
                    intervals.append((start, end))
                query = tuple(pair[0] for pair in intervals), tuple(pair[1] for pair in intervals)
            if query not in seen:
                seen.add(query)
                cases.append(QueryCase(len(cases), category, query))
                added += 1
    return cases


def _stats_record(stats: CountingStats) -> Dict[str, object]:
    return {
        "levels": str(stats.levels),
        "states": str(stats.states),
        "child_transitions": str(stats.child_transitions),
        "merged_children": str(stats.merged_children),
        "peak_states": str(stats.peak_states),
        "level_states": [str(value) for value in stats.level_states],
    }


def _atomic_json(path: Path, report: Dict[str, object]) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, separators=(",", ":"), ensure_ascii=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _two_dimensional_reference(p: int):
    if __package__:
        from .hilbert_cost_2d_reference import HilbertAnalyticalPattern2D
    else:
        from hilbert_cost_2d_reference import HilbertAnalyticalPattern2D
    return HilbertAnalyticalPattern2D(p)


def verify_workloads(
    output: Path,
    dimensions: Sequence[int] = SUPPORTED_DIMENSIONS,
    bits: Sequence[int] = DEFAULT_BITS,
    queries: int = 1000,
    seed: int = 20260624,
    max_states: Optional[int] = 200000,
    max_reference_states: Optional[int] = 500000,
    resume: bool = False,
    stop_after: Optional[int] = None,
) -> Dict[str, object]:
    """Verify individual canonical-root costs and persist an append-only journal.

    Resource limits stop the run explicitly. Resume skips only exact matches;
    a previously limited query is retried, and limits may be raised. The main
    JSON report is a snapshot; its JSONL journal preserves flushed progress.
    stop_after limits new query attempts in this invocation, not the workload.
    """
    if not dimensions or not bits:
        raise ValueError("dimensions and bits must be nonempty")
    if len(set(dimensions)) != len(dimensions) or len(set(bits)) != len(bits):
        raise ValueError("dimensions and bits must not contain duplicates")
    for d in dimensions:
        _validate_dimension(d)
    for p in bits:
        _validate_precision(p)
        if p < 2:
            raise ValueError("mixed verification workloads require p >= 2")
    if type(queries) is not int or queries < 1 or type(seed) is not int:
        raise ValueError("queries must be positive and queries/seed must be integers")
    smallest = 1 << min(bits)
    possible = (smallest * (smallest + 1) // 2) ** min(dimensions)
    if queries > possible:
        raise ValueError("requested queries exceed the number of distinct boxes")
    for limit in (max_states, max_reference_states, stop_after):
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("state and attempt limits must be positive integers or None")
    output = Path(output)
    journal = output.with_name(output.name + ".jsonl")
    source_files = (Path(__file__), Path(__file__).with_name("hilbert_cost_2d_reference.py"))
    configuration = {
        "dimensions": list(dimensions), "bits": list(bits), "queries": queries,
        "seed": str(seed), "curve": "canonical Skilling",
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files
        },
    }
    records: Dict[Tuple[int, int, int], Dict[str, object]] = {}
    if resume:
        if not output.is_file() or not journal.is_file():
            raise ValueError("resume requires both the JSON report and its JSONL journal")
        previous = json.loads(output.read_text(encoding="utf-8"))
        if previous.get("configuration") != configuration:
            raise ValueError("configuration or source changed; use a new output path")
        with journal.open("r+b") as stream:
            offset = 0
            for line_number, line in enumerate(stream, 1):
                if not line.endswith(b"\n"):
                    print(f"Discarding interrupted journal tail at line {line_number}; retrying it.",
                          file=sys.stderr, flush=True)
                    stream.truncate(offset)
                    break
                record = json.loads(line)
                d, p, query_id = record["d"], record["p"], record["query_id"]
                if d not in dimensions or p not in bits or not 0 <= query_id < queries:
                    raise ValueError(f"journal record {line_number} is outside this workload")
                if record["status"] not in ("matched", "mismatch", "resource_limit"):
                    raise ValueError(f"invalid journal status at line {line_number}")
                if record["status"] == "matched" and (
                    not isinstance(record["analytical"], str)
                    or record["analytical"] != record["reference"]
                ):
                    raise ValueError(f"invalid matched costs at journal line {line_number}")
                records[d, p, query_id] = record
                offset += len(line)
    else:
        if output.exists() or journal.exists():
            raise FileExistsError("report or journal already exists; use --resume or a new output path")
        output.parent.mkdir(parents=True, exist_ok=True)
        with journal.open("x", encoding="utf-8"):
            pass

    expected = len(dimensions) * len(bits) * queries
    attempts = 0
    stop_reason = None

    def snapshot(status: str) -> Dict[str, object]:
        matched = sum(record["status"] == "matched" for record in records.values())
        return {
            "schema_version": 2,
            "configuration": configuration,
            "status": status,
            "stop_reason": stop_reason,
            "complete": status == "complete" and matched == expected,
            "expected_queries": expected,
            "matched_queries": matched,
            "recorded_queries": len(records),
            "journal": journal.name,
            "metric": "consecutive Hilbert cells with different half-open-box membership",
            "complexity": {
                "expected_word_work": "O((p+1)*d*2^d*(d!*8^d)) plus dimension-only setup",
                "worst_hash_collision_work": "O((p+1)*F(d)); not an O(d*p) claim",
                "query_workspace_words": "O(d!*8^d+d^2+d*2^d), plus optional O(p) statistics",
                "shared_local_pattern_bytes": {str(d): str(11 ** d) for d in dimensions},
                "shape_bounds": {str(d): str(factorial(d) * 8 ** d) for d in dimensions},
                "integer_bit_width": "O(d*p) for coordinates and weights",
            },
            "workloads": [
                {
                    "d": d, "p": p, "seed": str(workload_seed(seed, d, p)),
                    "expected_queries": queries,
                    "matched_queries": sum(
                        record["status"] == "matched"
                        for key, record in records.items() if key[:2] == (d, p)
                    ),
                }
                for d in dimensions for p in bits
            ],
            "results": [records[key] for key in sorted(records)],
        }

    _atomic_json(output, snapshot("running"))
    finished = False
    try:
        with journal.open("a", encoding="utf-8") as stream:
            for p in bits:
                for d in dimensions:
                    counter = HilbertAnalyticalPatternND(p, d)
                    reference_2d = _two_dimensional_reference(p) if d == 2 else None
                    cases = generate_workload(p, d, queries, seed)
                    for case in cases:
                        low = [str(value) for value in case.bounds[0]]
                        high = [str(value) for value in case.bounds[1]]
                        old = records.get((d, p, case.query_id))
                        if old is not None:
                            if old["low"] != low or old["high"] != high or old["category"] != case.category:
                                raise ValueError("journal query does not match the generated workload")
                            if old["status"] == "matched":
                                continue
                        if stop_after is not None and attempts >= stop_after:
                            stop_reason = f"attempt limit {stop_after} reached; remaining queries are unverified"
                            print(stop_reason, flush=True)
                            return snapshot("incomplete")
                        stats = CountingStats()
                        reference_stats = CountingStats()
                        actual = expected_cost = None
                        error = None
                        phase = "analytical"
                        try:
                            actual = counter.count(case.bounds, stats=stats, max_states=max_states)
                            phase = "reference"
                            expected_cost = (
                                reference_2d.count(case.bounds) if reference_2d is not None else
                                iterative_reference_crossings(
                                    p, d, case.bounds, max_states=max_reference_states, stats=reference_stats,
                                )
                            )
                            status = "matched" if actual == expected_cost else "mismatch"
                            if status == "mismatch":
                                error = f"analytical={actual}, reference={expected_cost}"
                        except (StateLimitExceeded, RecursionError) as failure:
                            status = "resource_limit"
                            error = f"{phase}: {failure}"
                        record = {
                            "d": d, "p": p, "query_id": case.query_id, "category": case.category,
                            "low": low, "high": high,
                            "analytical": None if actual is None else str(actual),
                            "reference": None if expected_cost is None else str(expected_cost),
                            "reference_method": "established_2d_patterns" if d == 2 else "iterative_internal_edges",
                            "reference_stats": None if d == 2 else _stats_record(reference_stats),
                            "reference_state_limit_kind": None if d == 2 else "frontier",
                            "status": status, "error": error, "stats": _stats_record(stats),
                            "max_states": max_states, "max_reference_states": max_reference_states,
                        }
                        records[d, p, case.query_id] = record
                        attempts += 1
                        stream.write(json.dumps(record, separators=(",", ":"), ensure_ascii=True) + "\n")
                        stream.flush()
                        if status != "matched":
                            stop_reason = f"d={d},p={p},query={case.query_id}: {status}: {error}"
                            print(f"d={d},p={p},query={case.query_id}: {status}: {error}",
                                  file=sys.stderr, flush=True)
                            return snapshot("incomplete")
                        if (case.query_id + 1) % 100 == 0 or case.query_id + 1 == queries:
                            print(f"d={d},p={p}: {case.query_id + 1}/{queries} exact matches", flush=True)
                    _atomic_json(output, snapshot("running"))
        finished = True
        return snapshot("complete")
    finally:
        _atomic_json(output, snapshot("complete" if finished else "incomplete"))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--verify", action="store_true", help="verify reproducible mixed query workloads")
    parser.add_argument("--dimensions", type=int, nargs="+", default=SUPPORTED_DIMENSIONS)
    parser.add_argument("--bits", type=int, nargs="+", default=DEFAULT_BITS)
    parser.add_argument("--queries", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260624)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-states", type=int, default=200000,
                        help="maximum analytical frontier size per query (default: 200000)")
    parser.add_argument("--max-reference-states", type=int, default=500000,
                        help="maximum independent-reference frontier size per query (default: 500000)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int,
                        help="stop after this many new query attempts; omitted queries stay unverified")
    args = parser.parse_args(argv)
    if not args.verify:
        if args.output is not None or args.resume:
            parser.error("--output and --resume require --verify")
        query = ((1, 2, 3), (5, 7, 8))
        value = HilbertAnalyticalPatternND(4, 3).count(query)
        print(f"p=4,d=3,query={query}: crossings={value}")
        print("Exact iterative calculation: O((p+1)*F(d)), with no grid-sized scan.")
        return 0
    if args.output is None:
        parser.error("--verify requires --output")
    try:
        report = verify_workloads(
            args.output, args.dimensions, args.bits, args.queries, args.seed,
            args.max_states, args.max_reference_states, args.resume, args.stop_after,
        )
    except (ValueError, FileExistsError) as failure:
        parser.error(str(failure))
    print(f"{report['status']}: {report['matched_queries']}/{report['expected_queries']} exact matches")
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
