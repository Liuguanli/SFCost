# sfc-crossings

An independently installable Python library with a standalone C counting core.
It counts entries and exits of straight segments connecting consecutive
full-grid **cell centers** across a query's **finite** boundary.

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

assert zc.count((2, 2), (4, 5)) == bmc.count((2, 2), (4, 5)) == 6
assert linear.count((2, 2), (4, 5)) == 10
assert hc.count((2, 2), (4, 5)) == 4
assert zc.count_many([((2, 2), (4, 5)), ((0, 0), (8, 8))]) == [6, 0]
```

## Contract

- Counting supports 2-6 dimensions and 0-64 bits **per axis**. Each query
  consists of integer `lower` and `upper` vectors within
  `0 <= lower[i] <= upper[i] <= 2**bits[i]`. Bounds are literal geometric
  positions, with no implicit `+1`.
- A 2D box has four finite sides; a 3D box has six faces; a d-dimensional
  box has `2*d` faces.
- An outside-through-outside passage contributes **2**, a tangent contributes
  **0**, and a corner entry/exit contributes **1**, not one per incident face.
  Repeated coordinates on different successor segments are separate events.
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
- `endpoint_transitions` is a separately named compatibility metric. It
  ignores outside-through-outside passages. Only this metric, not geometric
  crossings, determines local runs by endpoint correction.
- Batches return one count per query, not a union count or an implicit sum.
  A failed batch raises with the failing query index.

The counting path uses analytical carry families or Hilbert state merging.
It does not visit grid cells, scan query faces, or retain query-answer caches.
Higher-dimensional Hilbert can have a large dimension-dependent state factor;
its optional `max_states` limit raises explicitly rather than returning an
approximation.

## Images and independent verification

`sfc_crossings.plotting.plot_crossings` returns a Matplotlib Figure. It uses a
separate exact, enumerating diagnostic to locate events and checks that its
total agrees with the native counter. The default limit is **65,536 cells**,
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

`tools.sfc_cost_2d` delegates geometric crossings and endpoint transitions to
separately named native operations. Local cost still derives from endpoint X;
global spans and record-order references retain their original meanings.
The old Python calculations are `analytical_boundary_crossings_reference`,
`analytical_crossings_reference`, and `analytical_local_cost_reference`.
They remain available beyond the native 64-bit-per-axis domain.

The older `tools.cost_function.calculate_in_out_zc` and `calculate_in_out_lc`
adapters still accept **inclusive cell indices**, explicitly converting the
upper indices with `inclusive_cell_bounds`. They now return exact geometric
counts rather than the old FV/BV or minimum-side estimates and emit a
`FutureWarning` announcing this change. The prior functions remain under
`*_reference`. Hilbert adapters accept literal boundary positions and use the
native counter; finite horizontal sides use a cut identity evaluated in C.

```python
from sfc_crossings import Curve, inclusive_cell_bounds

curve = Curve.linear((3, 3))
assert curve.count(*inclusive_cell_bounds((2, 2), (3, 4))) == 10
# Do not add 1 when the input already specifies boundary positions:
assert curve.count((2, 2), (4, 5)) == 10
```

The legacy dataset encoder `tools.ordering.ZCOrdering` uses MSB axis order
`(x,y)`, whereas the paper/pilot uses `(y,x)`. The theory experiment's ZC
adapter now declares `(x,y)` explicitly; the shared paper/pilot adapter keeps
its original `(y,x)` convention. No record keys or stored datasets are changed.
The old page-scaling models remain 2D heuristics, not ND geometric APIs.

Notebook crossing entry points use the installed package. Their prior
formula/plot routines remain named references, and saved notebook outputs are
historical rather than regenerated evidence. Use the example scripts above
for current checked images.

Future pilot runs and geometric audits snapshot the C and Python sources and
record the loaded extension's fingerprint. `sfc_crossings.provenance` rejects a
stale build rather than attributing its counts to different source code.

## Why the multidimensional BMC count is analytical

Let B be the total number of bits. Every successor segment belongs to exactly
one of B carry families, identified by the key bit changing from 0 to 1. That
axis rises by one cell; lower bits on all other axes reset. Higher-bit
translations on different axes are independent.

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
indicators e0/e1, the answer is `2*H - 2*V + e0 + e1`.

The class construction and latest-entry aggregation use `O(B*d*d)` interval
comparisons/products, with no loop over translations, cells, or face area.
Exact ratio comparison can require `O(p)` Euclidean steps at p bits per axis;
multiword arithmetic also depends on integer width. The native API bounds
p by 64 and d by 6 rather than assuming arbitrary integers have constant cost.
The 2D Linear specialization takes constant work. Hilbert instead uses an
`O(p)` 2D orientation-prefix method or iterative ND normalized-state merging,
with a potentially large dimension-dependent factor; it is not an `O(d*p)`
claim.

Verification uses a different binary-prefix decomposition and exact rational
clipping, as well as full-path enumeration on small grids. Finite comparisons
test the implementation and do not by themselves prove every input correct.
