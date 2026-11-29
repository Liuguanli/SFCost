[← Back to Root README](../README.md) · [AI Agent Guide (`AGENTS.md`)](../AGENTS.md) · [Detailed Python Usage](../docs/usage-and-compatibility.md)

# `sfc-crossings` — Standalone C11 Core & Python Package

![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![C11 Core](https://img.shields.io/badge/ABI-C11%20(416--bit%20exact)-00599C?logo=c&logoColor=white)
![Dimensions 2–6D](https://img.shields.io/badge/Dimensions-2--6D%20(0--64%20bits%2Faxis)-0F766E)

An independently installable Python library backed by a zero-dependency C11 counting core (`csrc/sfc_crossings.h`).
It counts consecutive full-grid **cell centers** whose query membership differs: **exactly one endpoint inside** contributes `1` crossing; two endpoints outside contribute `0`, even when their straight segment passes through the query.

```bash
python -m pip install --upgrade pip
python -m pip install -e ./sfc_crossings_lib
# Optional 2D/3D Matplotlib visualizations:
python -m pip install -e "./sfc_crossings_lib[plot]"
```

A GCC/Clang-compatible C11 compiler with 128-bit integer support is required.
Counts use checked 416-bit multiword arithmetic. Rational comparisons use
continued fractions, avoiding overflowing products of 65-bit numerators.
Reinstall after editing C sources. Imports never compile code or silently
substitute a Python counting implementation.

```python
from sfc_crossings import Curve

zc = Curve.z_order(bits=(3, 3), axis_order=(1, 0))
bmc = Curve.bmc(bits=(3, 3), sequence="YXYXYX")
linear = Curve.linear(bits=(3, 3), axis_order=(0, 1))
hc = Curve.hilbert(bits=3, dimensions=2)

assert zc.count((2, 2), (4, 5)) == bmc.count((2, 2), (4, 5)) == 4
assert linear.count((2, 2), (4, 5)) == 4
assert hc.count((2, 2), (4, 5)) == 4
assert zc.count_many([((2, 2), (4, 5)), ((0, 0), (8, 8))]) == [4, 0]
```

## Semantic correction in 0.2.0

The former default counted geometric boundary intersections, including two
for an outside-to-outside passage. That is **not** the crossing definition:
such a passage does not cut a run of selected cells. In 0.2.0, `count` and
`count_many` use endpoint membership changes for every curve family.
ZC, BMC, and Linear results can decrease; Hilbert's unit-neighbor steps are
unchanged. No bounds or encoder conventions have changed.

`endpoint_transitions` and `endpoint_transitions_many` are now synonyms for
the corresponding crossing operations. To reproduce the former diagnostic,
request it explicitly:

```python
assert zc.boundary_intersections((2, 2), (4, 5)) == 6
assert linear.boundary_intersections((2, 2), (4, 5)) == 10
assert zc.boundary_intersections_many([((2, 2), (4, 5))]) == [6]
```

The C API is version 2: use `SFC_CROSSINGS` for crossings and
`SFC_BOUNDARY_INTERSECTIONS` only for diagnostics. The old enum names
`SFC_ENDPOINT` and `SFC_GEOMETRIC` retain their numeric meanings as aliases.
`backend_info()` records `crossing_semantics="endpoint-membership-v1"`;
reinstall the package after upgrading, because an old native extension is
explicitly rejected.

## Contract

- Counting supports 2-6 dimensions and 0-64 bits **per axis**. Each query
  consists of integer `lower` and `upper` vectors within
  `0 <= lower[i] <= upper[i] <= 2**bits[i]`. Bounds are literal geometric
  positions, with no implicit `+1`.
- A 2D box has four finite sides; a 3D box has six faces; a d-dimensional
  box has `2*d` faces.
- An outside-through-outside passage contributes **0**, as do tangency and
  inside-to-inside steps. A segment with exactly one endpoint inside contributes
  **1**, including a corner entry/exit, not one per incident face.
  Repeated coordinates on different qualifying segments are separate events.
- Empty and full-grid boxes return 0. Reversed, noninteger, out-of-domain,
  or incorrectly shaped bounds raise an exception.
- Results are exact Python integers. The full-domain bound `2**64` and
  counts exceeding 64 or 128 bits are supported.
- BMC sequences are **MSB first**, with exactly `bits[i]` occurrences of axis
  `i`. Integer axis IDs work in all dimensions; X/Y/Z/U/V/W are shorthands.
  Within an axis, bits are consumed most-significant first.
- Z-order traverses bit planes from high to low in its explicit axis order,
  skipping exhausted axes when precisions differ. Its default order is
  reversed axis IDs, matching the repository's `morton_key` convention.
  Linear concatenates axis bits in major-to-minor order (default x, y, z, ...).
- Hilbert uses the repository's Skilling convention, equal bits per axis,
  and optional axis permutations/reflections. Target axis `i` receives source
  axis `permutation[i]`; bit `i` in `flips` reflects the target coordinate.
- Crossings `X` satisfy `2*local_runs = X + inside(first) + inside(last)`.
  A full-grid query has zero crossings but one selected run. The separate
  boundary-intersection diagnostic is `X + 2*outside_passages`; it must not
  be substituted in the run identity.
- Batches return one count per query, not a union count or an implicit sum.
  A failed batch raises with the failing query index.

The counting path uses analytical carry families or Hilbert state merging.
It does not visit grid cells, scan query faces, or retain query-answer caches.
Higher-dimensional Hilbert can have a large dimension-dependent state factor;
its optional `max_states` limit raises explicitly rather than returning an
approximation.

## Images and independent verification

`sfc_crossings.plotting.plot_crossings` returns a Matplotlib Figure. It uses a
separate exact, enumerating oracle to locate events only on mixed-membership
edges and checks that its total agrees with the native counter. Outside
passages remain visible in the full path but have no crossing markers.
The default limit is **65,536 cells**,
checked before path allocation; only 2D and 3D can be plotted. This limit does
not apply to analytical counting.

Repository full-grid counting entry points now use this package, while the
old implementations remain independently callable `*_reference` functions.
Record-order scans, block intersections, and page/I/O heuristics remain
separate quantities; they are not replaced with full-grid counts.

```bash
python -B sfc_crossings_lib/examples/plot_crossings.py --output /tmp/sfc-images
python -B sfc_crossings_lib/examples/verify_crossings.py \
  --repository . --output /tmp/sfc-verification
python -B -m unittest discover -s sfc_crossings_lib/tests
```

The verification report includes paired exact counts, configurations, native
and reference fingerprints, and explicitly skipped cases. The retained ND
Python reference has an 8,192-state verification budget; exceeding it is recorded
as a skip, never an agreement. The production native API has no such default
cap; callers may set `max_states` themselves.

```python
from sfc_crossings import CountingStats, StateLimitExceeded, backend_info

curve = Curve.hilbert(bits=64, dimensions=6)
stats = CountingStats()
count = curve.count((0, 0, 0, 0, 0, 1), (2**64,) * 5 + (2,),
                    max_states=10000, stats=stats)
assert count.bit_length() == 319
print(stats.peak_states, backend_info())
```

The C ABI is declared in `csrc/sfc_crossings.h`. Compile `wideint.c`,
`sfc_crossings.c`, `bmc.c`, `hilbert_2d.c`, and `hilbert_nd.c` to use it without
Python; `python_module.c` is only the CPython binding. `sfc_count` reports errors
by status and leaves its count output unchanged on failure. C batches report
the failing index; earlier output slots are unspecified after any batch error.

## Existing-caller migration

`tools.sfc_cost_2d` delegates `analytical_crossings` and its compatibility name
`analytical_boundary_crossings` to native endpoint crossings. The optional
diagnostic is `analytical_boundary_intersections`. Local cost still derives from X;
global spans and record-order references retain their original meanings.
The independent crossing/local references are `analytical_boundary_crossings_reference`,
`analytical_crossings_reference`, and `analytical_local_cost_reference`.
The original geometric body is retained as `analytical_boundary_intersections_reference`.
They remain available beyond the native 64-bit-per-axis domain.

The older `tools.cost_function.calculate_in_out_zc` and `calculate_in_out_lc`
adapters still accept **inclusive cell indices**, explicitly converting the
upper indices with `inclusive_cell_bounds`. They now return exact endpoint
counts rather than the old FV/BV or minimum-side estimates and emit a
`FutureWarning` announcing this change. The prior functions remain under
`*_reference`. Hilbert adapters accept literal boundary positions and use the
native counter; finite horizontal sides use a cut identity evaluated in C.

```python
from sfc_crossings import Curve, inclusive_cell_bounds

curve = Curve.linear((3, 3))
assert curve.count(*inclusive_cell_bounds((2, 2), (3, 4))) == 4
# Do not add 1 when the input already specifies boundary positions:
assert curve.count((2, 2), (4, 5)) == 4
```

The legacy dataset encoder `tools.ordering.ZCOrdering` uses MSB axis order
`(x,y)`, whereas the paper/pilot uses `(y,x)`. The theory experiment's ZC
adapter now declares `(x,y)` explicitly; the shared paper/pilot adapter keeps
its original `(y,x)` convention. No record keys or stored datasets are changed.
The old page-scaling models remain 2D heuristics, not ND crossing APIs.

Notebook crossing entry points use the installed package. Their prior
formula/plot routines remain named references, and saved notebook outputs are
historical rather than regenerated evidence. Use the example scripts above
for current checked images.

Future pilot runs and independent audits snapshot the C and Python sources and
record the loaded extension's fingerprint. `sfc_crossings.provenance` rejects a
stale build rather than attributing its counts to different source code.

## Why the multidimensional BMC count is analytical

Let B be the total number of bits. Every successor segment belongs to exactly
one of B carry families, identified by the key bit changing from 0 to 1. That
axis rises by one cell; lower bits on all other axes reset. Higher-bit
translations on different axes are independent.

### Primary crossing count

Count only families' **internal successor pairs**, whose two endpoints are
inside the query. For each family, multiply the number of fully selected
rises on its rising axis by the number of fully selected reset blocks on
every other axis. Sum these products to obtain `I`. If `V` is the selected
cell volume and `e0/e1` indicate whether the full path's endpoints are inside:

```text
local_runs = V - I
crossings = 2*(V - I) - e0 - e1
```

The path induced by selected cells consists of disjoint runs, so each
internal pair removes one run boundary. Outside-to-outside segments never
contribute. This takes `O(B*d)` integer operations, without enumerating cells.
The [2D derivation](../docs/geometric-crossings.md#counting-crossings-from-internal-pairs)
gives explicit rise/reset formulas.

### Optional boundary-intersection diagnostic

Only the diagnostic additionally counts outside passages. It uses the
following interval-overlap calculation; this is not the primary crossing formula.

For a resetting axis with block length L, all fully included blocks have
parameter interval `(0,1)` and an analytically calculated multiplicity.
Only the blocks containing the lower/upper query boundary can be partial:
at most two additional intervals. A rising axis also has at most three
classes: fully inside, entry at `t=1/2`, or exit at `t=1/2`.

For each distinct class entry parameter t, let A_i(t) be the total weight of
axis-i intervals with `entry <= t < exit`, and B_i(t) the weight with
`entry < t < exit`. Then

```text
family interior-meeting segments = sum_t (product_i A_i(t) - product_i B_i(t))
```

Every combination with positive common interior is assigned exactly once to
its latest entry parameter. Simultaneous entries on multiple faces do not
duplicate the segment, and strict exit comparisons exclude tangency.
Sum these family counts to get H. For V interior cell centers and endpoint
indicators e0/e1, the diagnostic is `2*H - 2*V + e0 + e1`.

The class construction and latest-entry aggregation use `O(B*d*d)` interval
comparisons/products, with no loop over translations, cells, or face area.
Exact ratio comparison can require `O(p)` Euclidean steps at p bits per axis;
multiword arithmetic also depends on integer width. The native API bounds
p by 64 and d by 6 rather than assuming arbitrary integers have constant cost.
The 2D Linear specialization takes constant work. Hilbert instead uses an
`O(p)` 2D orientation-prefix method or iterative ND normalized-state merging,
with a potentially large dimension-dependent factor; it is not an `O(d*p)`
claim.

Verification uses a different binary-prefix decomposition, direct endpoint
membership, and exact rational clipping, as well as full-path enumeration on small grids. Finite comparisons
test the implementation and do not by themselves prove every input correct.
