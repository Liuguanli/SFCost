[← Back to Root README](../README.md) · [AI Agent Guide (`AGENTS.md`)](../AGENTS.md) · [`sfc_crossings` Package](../sfc_crossings_lib/README.md)

# Detailed Python API, Plotting, and Compatibility Guide

This document covers curve configuration options, batching, resource limits,
visualization, verification harnesses, and legacy caller adapters for
[`sfc_crossings`](../sfc_crossings_lib/README.md).

## Counting Contract

Each query consists of integer lower and upper coordinate vectors:

```text
0 <= lower[i] <= upper[i] <= 2**bits[i]
```

Queries use half-open cell membership `[lower, upper)`. **Do not add 1 to the
upper bound.**

| Segment behavior | Crossing count |
|---|---:|
| Outside to inside | 1 |
| Inside to outside | 1 |
| Both endpoints outside, even when passing through the interior | 0 |
| Both endpoints inside | 0 |
| Tangency without entering the interior | 0 |
| Corner entry/exit with exactly one endpoint inside | 1, not per incident face |

A 2D query has four finite sides; a $d$-dimensional query has $2d$ faces. Empty
queries and whole-grid queries return `0`. Malformed, reversed, non-integer, or
out-of-domain bounds raise exceptions.

### Crossings, local runs, and geometric intersections

`count()` and `endpoint_transitions()` both count changes in membership between
consecutive endpoints. Crossings `X` determine contiguous local runs `C_L`:

```text
2 * C_L = X + inside(first_cell) + inside(last_cell)
```

To inspect straight-segment boundary hits (which add `2` per outside-to-outside
passage and must **never** be substituted into the run identity), call
`boundary_intersections()` explicitly:

```python
from sfc_crossings import Curve

linear = Curve.linear(bits=(3, 3))
assert linear.count((2, 2), (4, 5)) == 4
assert linear.endpoint_transitions((2, 2), (4, 5)) == 4
assert linear.boundary_intersections((2, 2), (4, 5)) == 10
```

See [`geometric-crossings.md`](geometric-crossings.md) for full derivations.

## Curve Configuration

Axis IDs `0, 1, 2, ...` correspond to `x, y, z, ...`. BMC sequences also accept
case-insensitive `X/Y/Z/U/V/W` shorthands.

### Z-order (`Curve.z_order`)

```python
from sfc_crossings import Curve

xy = Curve.z_order(bits=(3, 3), axis_order=(0, 1))
yx = Curve.z_order(bits=(3, 3), axis_order=(1, 0))  # default: reversed axis IDs (x in low bit)

assert xy.count((2, 2), (4, 5)) == 6  # XYXYXY, MSB first
assert yx.count((2, 2), (4, 5)) == 4  # YXYXYX, MSB first
```

### Bit-Merging Curves (`Curve.bmc`)

```python
from sfc_crossings import Curve

bmc = Curve.bmc(bits=(3, 2), sequence="XXYXY")  # MSB first; exact bit count per axis
count = bmc.count((1, 1), (6, 3))
```

### Linear / Lexicographical (`Curve.linear`)

```python
from sfc_crossings import Curve

x_major = Curve.linear(bits=(3, 3), axis_order=(0, 1))
y_major = Curve.linear(bits=(3, 3), axis_order=(1, 0))
```

### Hilbert (`Curve.hilbert`)

```python
from sfc_crossings import Curve

hilbert = Curve.hilbert(bits=2, dimensions=3)
assert hilbert.count((1, 1, 1), (3, 3, 3)) == 12

transformed = Curve.hilbert(bits=8, dimensions=3, permutation=(2, 0, 1), flips=0b101)
count = transformed.count((1, 2, 3), (100, 150, 200))
```

Hilbert uses the Skilling convention with equal precision across axes. Target
axis `i` receives source axis `permutation[i]`; bit `i` in `flips` reflects
that target coordinate.

## Batching, High Precision, and State Limits

`count_many()` evaluates a list of queries against one reusable curve handle
and raises with the failing query index on invalid input:

```python
from sfc_crossings import CountingStats, Curve

curve = Curve.hilbert(bits=64, dimensions=6)
stats = CountingStats()
count = curve.count(
    lower=(0, 0, 0, 0, 0, 1),
    upper=(2**64, 2**64, 2**64, 2**64, 2**64, 2),
    max_states=10_000,
    stats=stats,
)
assert count.bit_length() == 319
```

Exceeding `max_states` raises `sfc_crossings.StateLimitExceeded` rather than
returning an approximation.

## Visualization

With `pip install -e "./sfc_crossings_lib[plot]"`:

```python
from pathlib import Path
from sfc_crossings import Curve
from sfc_crossings.plotting import plot_crossings

curve = Curve.z_order(bits=(3, 3), axis_order=(1, 0))
fig = plot_crossings(curve, (2, 2), (4, 5))
Path("artifacts").mkdir(exist_ok=True)
fig.savefig("artifacts/crossings.png", dpi=170)
```

Plots enumerate small paths (guarded by a default **65,536-cell** limit) to
place exact entry/exit markers while omitting markers on outside-to-outside
passages. Generate ten verified 2D/3D examples via:

```bash
python -B sfc_crossings_lib/examples/plot_crossings.py --output artifacts/crossing-images
```

## Verification and Independent References

- **Cross-check C core against Python references:**
  ```bash
  python -B sfc_crossings_lib/examples/verify_crossings.py \
    --repository . --output artifacts/crossing-verification
  ```
- **Standalone 2D Hilbert reference:** [`tools/hilbert_cost_2d_reference.py`](../tools/hilbert_cost_2d_reference.py) and [`hilbert-patterns.html`](hilbert-patterns.html).
- **Standalone ND Hilbert reference:** [`tools/hilbert_cost_nd_reference.py`](../tools/hilbert_cost_nd_reference.py) and [`hilbert-nd-crossings.html`](hilbert-nd-crossings.html).

## Compatibility with Legacy Callers

- `tools.sfc_cost_2d.analytical_crossings` and `analytical_boundary_crossings`
  both return endpoint crossings `X`; `analytical_boundary_intersections`
  computes the geometric diagnostic.
- Legacy `tools.cost_function.calculate_in_out_zc` and `calculate_in_out_lc`
  accept **inclusive** upper cell indices and emit a `FutureWarning`. Convert
  legacy inclusive bounds explicitly with `inclusive_cell_bounds`:
  ```python
  from sfc_crossings import Curve, inclusive_cell_bounds

  curve = Curve.linear((3, 3))
  assert curve.count(*inclusive_cell_bounds((2, 2), (3, 4))) == 4
  ```
