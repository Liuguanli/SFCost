"""Independent exact enumeration for diagnostics, never the production counter."""

from dataclasses import dataclass
from fractions import Fraction


DEFAULT_MAX_CELLS = 65536


@dataclass(frozen=True)
class Crossing:
    segment: int
    parameter: Fraction
    point: tuple
    kind: str
    faces: tuple


def validate_query(curve, lower, upper):
    if any(not isinstance(bound, (tuple, list)) or len(bound) != curve.dimensions
           for bound in (lower, upper)):
        raise ValueError("lower and upper must have one coordinate per dimension")
    if any(type(value) is not int for bound in (lower, upper) for value in bound):
        raise ValueError("boundary coordinates must be integers")
    if any(not 0 <= low <= high <= 1 << bits
           for low, high, bits in zip(lower, upper, curve.bits)):
        raise ValueError("expected 0 <= lower <= upper <= axis size")
    return tuple(lower), tuple(upper)


def decode(curve, key):
    if type(key) is not int or not 0 <= key < 1 << sum(curve.bits):
        raise ValueError("key is outside the curve")
    if curve.kind != "hilbert":
        coordinates = [0] * curve.dimensions
        for position, axis in enumerate(curve.sequence):
            coordinates[axis] = (coordinates[axis] << 1) | (
                (key >> (len(curve.sequence) - 1 - position)) & 1
            )
        return tuple(coordinates)
    p, d = curve.bits[0], curve.dimensions
    coordinates = [
        sum(((key >> (bit * d + d - axis - 1)) & 1) << bit for bit in range(p))
        for axis in range(d)
    ]
    correction = coordinates[-1] >> 1
    for axis in range(d - 1, 0, -1):
        coordinates[axis] ^= coordinates[axis - 1]
    coordinates[0] ^= correction
    for bit in range(1, p):
        flag, mask = 1 << bit, (1 << bit) - 1
        for axis in range(d - 1, -1, -1):
            if coordinates[axis] & flag:
                coordinates[0] ^= mask
            else:
                exchange = (coordinates[0] ^ coordinates[axis]) & mask
                coordinates[0] ^= exchange
                coordinates[axis] ^= exchange
    return tuple(
        (1 << p) - 1 - coordinates[source] if curve.flips & (1 << target)
        else coordinates[source]
        for target, source in enumerate(curve.permutation)
    )


def path(curve, max_cells=DEFAULT_MAX_CELLS):
    if type(max_cells) is not int or max_cells < 1:
        raise ValueError("max_cells must be a positive integer")
    cells = 1 << sum(curve.bits)
    if cells > max_cells:
        raise ValueError(f"exact path needs {cells} cells, exceeding max_cells={max_cells}")
    return [decode(curve, key) for key in range(cells)]


def clip_segment(first, last, lower, upper):
    if any(low == high for low, high in zip(lower, upper)):
        return ()
    entry, leave = Fraction(0), Fraction(1)
    for a, b, low, high in zip(first, last, lower, upper):
        start, delta = 2 * a + 1, 2 * (b - a)
        if not delta:
            if not 2 * low < start < 2 * high:
                return ()
            continue
        lo, hi = sorted((Fraction(2 * low - start, delta), Fraction(2 * high - start, delta)))
        entry, leave = max(entry, lo), min(leave, hi)
        if entry >= leave:
            return ()
    return tuple((parameter, kind) for parameter, kind in ((entry, "entry"), (leave, "exit"))
                 if 0 < parameter < 1)


def contains(point, lower, upper):
    return all(low <= coordinate < high for coordinate, low, high in zip(point, lower, upper))


def _events(curve, lower, upper, crossings_only, max_cells, points):
    lower, upper = validate_query(curve, lower, upper)
    if points is None:
        points = path(curve, max_cells)
    events = []
    for segment, (first, last) in enumerate(zip(points, points[1:])):
        if crossings_only and contains(first, lower, upper) == contains(last, lower, upper):
            continue
        for parameter, kind in clip_segment(first, last, lower, upper):
            point = tuple(Fraction(2 * a + 1, 2) + parameter * (b - a)
                          for a, b in zip(first, last))
            faces = tuple((axis, side) for axis in range(curve.dimensions)
                          for side, boundary in (("lower", lower[axis]), ("upper", upper[axis]))
                          if point[axis] == boundary)
            events.append(Crossing(segment, parameter, point, kind, faces))
    return events


def crossing_events(curve, lower, upper, *, max_cells=DEFAULT_MAX_CELLS, points=None):
    """Locate only segments with exactly one endpoint in the query."""
    return _events(curve, lower, upper, True, max_cells, points)


def boundary_intersection_events(curve, lower, upper, *, max_cells=DEFAULT_MAX_CELLS, points=None):
    """Locate all geometric entries/exits, including excluded outside passages."""
    return _events(curve, lower, upper, False, max_cells, points)


def geometric_count(curve, lower, upper, *, max_cells=DEFAULT_MAX_CELLS, points=None):
    return len(boundary_intersection_events(curve, lower, upper, max_cells=max_cells, points=points))


def endpoint_count(curve, lower, upper, *, max_cells=DEFAULT_MAX_CELLS, points=None):
    lower, upper = validate_query(curve, lower, upper)
    if points is None:
        points = path(curve, max_cells)
    membership = [contains(point, lower, upper) for point in points]
    return sum(a != b for a, b in zip(membership, membership[1:]))


def structural_count(curve, lower, upper, *, metric="crossings", max_states=100000):
    """Independent binary-prefix decomposition, including each child connector.

    Unlike the native carry families, this clips normalized boxes into the two
    children selected by the next MSB. It never calls a native counting helper.
    """
    lower, upper = validate_query(curve, lower, upper)
    if curve.kind == "hilbert":
        raise ValueError("this structural reference is for bit-sequence curves")
    if metric not in ("crossings", "boundary_intersections", "geometric", "endpoint"):
        raise ValueError("unknown reference metric")
    if type(max_states) is not int or max_states < 1:
        raise ValueError("max_states must be a positive integer")
    if any(a == b for a, b in zip(lower, upper)):
        return 0
    sides = [1 << bits for bits in curve.bits]
    frontier = {(lower, upper): 1}
    total = 0
    for axis in curve.sequence:
        half = sides[axis] // 2
        first = [side - 1 for side in sides]
        first[axis] = half - 1
        last = [0] * curve.dimensions
        last[axis] = half
        following = {}
        child_sides = sides.copy()
        child_sides[axis] = half
        for (low, high), weight in frontier.items():
            if metric in ("boundary_intersections", "geometric"):
                total += weight * len(clip_segment(first, last, low, high))
            else:
                a = all(lo <= value < hi for value, lo, hi in zip(first, low, high))
                b = all(lo <= value < hi for value, lo, hi in zip(last, low, high))
                total += weight * (a != b)
            for origin in (0, half):
                lo, hi = list(low), list(high)
                lo[axis], hi[axis] = max(0, lo[axis] - origin), min(half, hi[axis] - origin)
                if lo[axis] >= hi[axis] or (not any(lo) and hi == child_sides):
                    continue
                shape = tuple(lo), tuple(hi)
                if shape not in following and len(following) >= max_states:
                    raise RuntimeError(f"structural reference state limit {max_states} exceeded")
                following[shape] = following.get(shape, 0) + weight
        sides = child_sides
        frontier = following
        if not frontier:
            break
    return total
