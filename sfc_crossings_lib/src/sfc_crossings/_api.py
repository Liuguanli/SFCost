from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

try:
    from . import _native
except ImportError as exc:
    raise ImportError(
        "The sfc-crossings C extension is not installed. "
        "Build it with: python -m pip install -e ./sfc_crossings_lib"
    ) from exc

if _native.build_info()["api_version"] != 2:
    raise ImportError(
        "The sfc-crossings C extension uses an older API. "
        "Rebuild with: python -m pip install -e ./sfc_crossings_lib"
    )


StateLimitExceeded = _native.StateLimitExceeded
Axis = Union[int, str]
AXES = "XYZUVW"


def inclusive_cell_bounds(lower, upper):
    """Explicitly convert legacy inclusive cell indices to geometric boundaries."""
    if (not isinstance(lower, (tuple, list)) or not isinstance(upper, (tuple, list))
            or len(lower) != len(upper) or not 2 <= len(lower) <= 6):
        raise ValueError("inclusive cell bounds must have the same dimension in [2, 6]")
    if any(type(value) is not int for bound in (lower, upper) for value in bound):
        raise ValueError("inclusive cell coordinates must be integers")
    if any(not 0 <= low <= high for low, high in zip(lower, upper)):
        raise ValueError("expected ordered nonnegative inclusive cell bounds")
    return tuple(lower), tuple(value + 1 for value in upper)


def _axis(value: Axis) -> int:
    if type(value) is int:
        return value
    if type(value) is str and len(value) == 1 and value.upper() in AXES:
        return AXES.index(value.upper())
    raise ValueError("axes must be integer IDs or X/Y/Z/U/V/W")


def _bits(values: Sequence[int]) -> Tuple[int, ...]:
    if not isinstance(values, (tuple, list)) or not 2 <= len(values) <= 6:
        raise ValueError("bits must contain 2 through 6 per-axis precisions")
    if any(type(value) is not int or not 0 <= value <= 64 for value in values):
        raise ValueError("each axis precision must be an integer in [0, 64]")
    return tuple(values)


def _order(values: Optional[Sequence[Axis]], d: int, reverse=False) -> Tuple[int, ...]:
    order = tuple(range(d - 1, -1, -1) if reverse else range(d)) if values is None else tuple(
        _axis(value) for value in values
    )
    if sorted(order) != list(range(d)):
        raise ValueError("axis order must contain every axis exactly once")
    return order


@dataclass
class CountingStats:
    levels: int = 0
    states: int = 0
    child_transitions: int = 0
    merged_children: int = 0
    peak_states: int = 0
    families: int = 0
    level_states: list = field(default_factory=list)


@dataclass(frozen=True)
class Curve:
    kind: str
    bits: Tuple[int, ...]
    sequence: Tuple[int, ...] = ()
    permutation: Tuple[int, ...] = ()
    flips: int = 0
    _handle: object = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        bits = _bits(self.bits)
        order = _order(self.permutation or None, len(bits))
        sequence = tuple(_axis(value) for value in self.sequence)
        object.__setattr__(self, "bits", bits)
        object.__setattr__(self, "permutation", order)
        object.__setattr__(self, "sequence", sequence)
        object.__setattr__(self, "_handle", _native.create(
            self.kind, bits, sequence, order, self.flips,
        ))

    @classmethod
    def bmc(cls, bits: Sequence[int], sequence: Sequence[Axis]):
        return cls("bmc", _bits(bits), tuple(_axis(value) for value in sequence))

    @classmethod
    def z_order(cls, bits: Sequence[int], axis_order: Optional[Sequence[Axis]] = None):
        bits = _bits(bits)
        order = _order(axis_order, len(bits), reverse=True)
        sequence = tuple(
            axis for bit in range(max(bits) - 1, -1, -1)
            for axis in order if bit < bits[axis]
        )
        return cls("zc", bits, sequence, order)

    @classmethod
    def linear(cls, bits: Sequence[int], axis_order: Optional[Sequence[Axis]] = None):
        bits = _bits(bits)
        order = _order(axis_order, len(bits))
        return cls("linear", bits, tuple(axis for axis in order for _ in range(bits[axis])), order)

    @classmethod
    def hilbert(cls, bits: int, dimensions: int, permutation=None, flips: int = 0):
        if type(dimensions) is not int or not 2 <= dimensions <= 6:
            raise ValueError("dimensions must be an integer in [2, 6]")
        return cls("hilbert", (bits,) * dimensions, (), _order(permutation, dimensions), flips)

    @property
    def dimensions(self):
        return len(self.bits)

    def count(self, lower, upper, *, max_states=None, stats=None) -> int:
        """Count adjacent endpoint membership changes; outside-through-outside is 0."""
        return self._count(lower, upper, "crossings", max_states, stats)

    def endpoint_transitions(self, lower, upper, *, max_states=None, stats=None) -> int:
        """Explicit synonym for count."""
        return self.count(lower, upper, max_states=max_states, stats=stats)

    def boundary_intersections(self, lower, upper, *, max_states=None, stats=None) -> int:
        """Geometric diagnostic, not crossings: an outside passage contributes 2."""
        return self._count(lower, upper, "boundary_intersections", max_states, stats)

    def _count(self, lower, upper, metric, max_states, stats):
        if stats is not None and not isinstance(stats, CountingStats):
            raise ValueError("stats must be CountingStats or None")
        value, measured = _native.count(self._handle, lower, upper, metric, max_states)
        if stats is not None:
            for name, result in measured.items():
                setattr(stats, name, result)
        return value

    def count_many(self, queries, *, max_states=None):
        return _native.count_many(self._handle, queries, "crossings", max_states)

    def endpoint_transitions_many(self, queries, *, max_states=None):
        return self.count_many(queries, max_states=max_states)

    def boundary_intersections_many(self, queries, *, max_states=None):
        return _native.count_many(self._handle, queries, "boundary_intersections", max_states)

    def configuration(self):
        return {
            "kind": self.kind, "bits": self.bits, "sequence_msb": self.sequence,
            "permutation": self.permutation, "flips": self.flips,
        }


def backend_info():
    info = _native.build_info()
    info["extension_sha256"] = sha256(Path(_native.__file__).read_bytes()).hexdigest()
    return info
