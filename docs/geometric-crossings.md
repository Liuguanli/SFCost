# Exact crossings of finite query boundaries

`tools.sfc_cost_2d.analytical_boundary_crossings(p, curve, query)` counts
straight-segment entries and exits for the declared 2D HC, ZC and Linear
orders. It does not require data sampling, materialized layouts, boundary
scans, or grid-sized preprocessing.

The production API now delegates to the C core in
[`sfc_crossings_lib`](../sfc_crossings_lib/README.md). Install from the repository
root with `python -m pip install -e ./sfc_crossings_lib`. Its `Curve` API adds
explicit MSB-first bit sequences, unequal BMC/Linear axis precisions, 2--6D
boxes, and up to 64 bits per axis. The Python derivations below remain
independently callable as `analytical_boundary_crossings_reference` and
`analytical_crossings_reference`; no oracle has been replaced by a native call.

## Geometric contract

The full grid contains cells `(x,y)` for `0 <= x,y < N = 2**p`. Place each
cell at its center `(x+1/2,y+1/2)` and connect **consecutive keys** by straight
segments. The query has integer, half-open bounds
`((x1,y1),(x2,y2))`; its open geometric interior is
`(x1,x2) x (y1,y2)`. Cell centers never lie on these boundaries.

Count actual transitions across the four **finite** sides:

- Outside to inside, or inside to outside: one crossing.
- Outside to outside through a positive-length part of the interior: two.
- Inside to inside: zero.
- Touching a corner without entering: zero.
- Entering or exiting through a corner: one per entry/exit, not one per side.
- An empty rectangle: zero.

This is a convention for the drawn full-grid curve. Connecting only occupied
cells or actual records produces a different path. The random record
permutation in the pilot does not define a random full-grid curve.

## Three different quantities

| Quantity | Meaning | API |
|---|---|---|
| `C_boundary` | The finite-side geometric count above | `analytical_boundary_crossings` |
| `X` | Changes of the whole-query membership bit at consecutive endpoints | `analytical_crossings` (legacy name) |
| `T` | Sum of endpoint transitions across the four complete axis cuts | `full_cut_budget` |

Only `X` satisfies `2*C_local = X + inside(first) + inside(last)`.
Do not substitute `C_boundary` or `T` in that local-run identity.
For Hilbert, grid-neighbor steps give `C_boundary = X`. For ZC and Linear,
outside-to-outside passages can give `C_boundary > X`.

For example, with Linear order, `p=3`, `Q=[2,4) x [2,5)`:

```python
from tools.sfc_cost_2d import analytical_boundary_crossings, analytical_crossings

query = ((2, 2), (4, 5))
assert analytical_crossings(3, "LEX", query) == 4
assert analytical_boundary_crossings(3, "LEX", query) == 10
```

The wrap `(2,7) -> (3,0)` has both endpoints outside but its center-to-center
segment crosses the query twice. It contributes zero to `X` and two to
`C_boundary`. Extending the four sides to complete cuts would instead give
`T=32` for this query; that is not the finite-side metric.

The original FV/BV accumulator is retained as
`tools.cost_function.calculate_in_out_zc_reference`, not treated as an exact
geometric oracle. The active `calculate_in_out_zc` adapter now returns C-backed
geometric counts and emits a migration warning; it explicitly converts that
legacy API's inclusive cell bounds. The direct library and shared 2D API use
literal boundary positions without adding 1. For `p=3`,
`Q=[1,2) x [2,3)`, the original FV/BV result is 2 but the verified geometric
count is 4. The old Linear minimum-side estimate similarly remains
`calculate_in_out_lc_reference`, not an exact crossing counter.

## Counting segments that meet the interior

Let `H` count successor segments meeting the open query interior, and let
`V=(x2-x1)*(y2-y1)` be the number of grid cells in the query. Convexity gives
the exact identity

```text
C_boundary = 2*H - 2*V + inside(first) + inside(last).
```

A segment meeting the interior contributes `2 - inside(a) - inside(b)`.
A segment missing the interior has neither endpoint inside. Summing endpoint
incidences counts every interior grid cell twice, except the full curve's
first and last cells. Tangencies are excluded from `H`.

Equivalently, `C_boundary = X + 2*P`, where `P` counts segments with both
endpoints outside that pass through the interior.

### ZC: two rise/reset families per level

Use the existing Morton convention: x bits occupy even key positions.
At level `k`, let `S=2**k`. Each successor step belongs to exactly one family:

| Family | Increasing coordinate | Reset length `L` |
|---|---|---:|
| x rise | `t*S + S/2 - 1 -> t*S + S/2` | y resets `j*L+L-1 -> j*L`, `L=S/2` |
| y rise | `t*S + S/2 - 1 -> t*S + S/2` | x resets `j*L+L-1 -> j*L`, `L=S` |

The independent translations range over the finite grid. `L=1` denotes a
constant reset coordinate, not a missing segment.

The increasing coordinate moves by one. Relative to its query interval
`I=[a,b)`, there are only three possible cases:

1. Both forward endpoints are inside `I`. The whole reset is visible.
2. The forward step crosses `a`. Only the second half of the reset is visible.
3. The forward step crosses `b`. Only the first half is visible.

Every other step misses the query in this coordinate. The number in case 1 is

```text
R(I,S) = max(0, floor((b-1-S/2)/S) - floor((a-S/2)/S)).
```

Case 2 exists exactly when `a mod S = S/2`; case 3 uses the same test for `b`.
Each selects one forward step, not a scan. A forward step reaches an integer
boundary at `t=1/2`.

Let the reset query interval be `J=[l,u)`. Express visible reset positions
in twice-coordinate units as `2*j*L + [A,B]`:

| Visible part | `A` | `B` |
|---|---:|---:|
| Whole reset | 1 | `2*L-1` |
| Second half, after forward entry | 1 | `L` |
| First half, before forward exit | `L` | `2*L-1` |

Positive interior intersection requires the strict inequalities

```text
2*j*L + B > 2*l
2*j*L + A < 2*u.
```

Thus the exact translation count is

```text
first = max(0, floor((2*l-B)/(2*L)) + 1)
last  = min(N/L-1, floor((2*u-A-1)/(2*L)))
D(J,L,A,B) = max(0, last-first+1).
```

Strict inequalities handle corner tangencies without floating-point tests,
epsilon tolerances, or duplicate corner counting. The formula also handles
the constant reset `L=1`.

One family's contribution to `H` is

```text
F(I,J,S,L) =
    R(I,S) * D(J,L,1,2*L-1)
  + [a mod S = S/2] * D(J,L,1,L)
  + [b mod S = S/2] * D(J,L,L,2*L-1).
```

Sum `F(Ix,Iy,S,S/2) + F(Iy,Ix,S,S)` over `k=1..p`.
Each step has a unique incremented key bit, so the families neither omit nor
double-count successor segments. Each family takes constant integer work.

### Linear: within-column steps and wraps

For `h=x*N+y`, write `w=x2-x1`, `h=y2-y1` for a nonempty query.
The number of interior-meeting segments is

```text
H = w * (h-1 + [y1>0] + [y2<N])
  + (w-1)
  + [x1>0 and 2*y1<N]
  + [x2<N and 2*y2>N].
```

The first line counts unit within-column steps. The second counts full
wraps between selected x columns. The final two terms count partial wraps
across the left/right query sides; a wrap reaches its midpoint at `y=N/2`.
The same strict tests exclude corner-only contact.

For a query strictly inside all four domain boundaries this simplifies to

```text
C_boundary = 4*w - 2 + 2*[2*y1<N] + 2*[2*y2>N],
```

not the old membership count `X=2*w`.

### Hilbert and complexity

Consecutive Hilbert centers are unit grid neighbors, so no step can pass
through a nonempty integer-grid rectangle with both endpoints outside.
The existing analytical Hilbert boundary counter therefore returns
`C_boundary` unchanged.

ZC and HC take `O(p)` word operations; Linear takes `O(1)`. Working storage
is a constant number of integer words, with no query-history caches.
These are word-operation bounds, not constant bit complexity for arbitrary
precision. Python's exact integers also represent full-grid endpoints.

## Why Linear can cross less often than ZC

Spatial locality does not guarantee fewer crossings for every rectangle.
For an `8 x 8` grid and `Q=[1,3) x [1,3)`, the four interior cells have
Linear keys `9,10,17,18`, but ZC keys `3,6,9,12`. Linear visits them in
two consecutive pairs; ZC visits each separately.

Counting **all** geometric crossings, including outside-to-outside passages:

| Order | Segments crossing once | Segments crossing twice | Total crossings |
|---|---:|---:|---:|
| Linear | 4 | 2 | 8 |
| ZC | 8 | 1 | 10 |

Linear's two pass-throughs are `(0,7)->(1,0)` and `(1,7)->(2,0)`;
ZC's is `(3,1)->(0,2)`. These coordinates denote cells; the actual line
endpoints are their centers. Thus Linear's long wraps are not omitted.
A long jump contributes zero, one or two crossings, not a cost proportional
to its length. ZC's greater number of separate entries/exits outweighs its
smaller pass-through contribution in this example.

Translate the same `2 x 2` square to `Q=[2,4) x [2,4)`, which covers the
consecutive ZC keys `12,13,14,15`, and the ranking reverses: ZC has 2
crossings while Linear still has 8. Window size is unchanged; its placement changes the
grouping of interior points and the intersecting jumps. For the earlier
rectangular query `Q=[2,4) x [2,5)`, ZC has 6 and Linear has 10.
All three examples are covered by the
[independent regression tests](../tests/test_sfc_cost_2d.py).
Detailed per-segment pilot evidence is kept in local run artifacts, which are
not included in the source checkout.

## Verification and existing experiment

```bash
python3 -B -m unittest discover -s tests -p 'test_sfc_cost_2d.py'
```

The independent reference decodes curve orders and clips each segment using
exact rational arithmetic. The tests include all 19,902 nonempty rectangles
through `p=4` for all three orders, corner/empty/full-grid cases, additional
queries through `p=6`, and bounded-work/high-precision checks through `p=32`.
The finite checks support the derivation; they are not a substitute for it.

An additional independent integer line-side oracle audits generated pilot
queries without using the analytical families or the local-run identity.
First create a run using the [pilot instructions](../parquet_layout_pilot/README.md),
then audit its saved values:

```bash
parquet_layout_pilot/.venv/bin/python -B parquet_layout_pilot/verify_geometry.py \
  parquet_layout_pilot/results/local-run
```

It first checks its decoding and counts against rational clipping on all
4,218 layout/rectangle pairs through `p=3`, plus 256 arbitrary directed
segments exercising corner cases. In the previously recorded local reference
run, it then checked all 250 queries
on each complete `1024 x 1024` HC/ZC/Linear path: 1,048,575 segments per
curve, 750 query/layout comparisons, and zero mismatches with either the
saved features or the analytical API. Each run's
`geometric/verification/full_curve_audit.json` records hashes and coverage;
its adjacent CSV records every compared value. Run artifacts are ignored by
Git and must be generated locally or obtained separately.
Enumeration is verification-only and explicitly limited to `p <= 10`.

The independently counted totals are HC 84,238, ZC 168,136 and Linear
165,400. Linear includes 41,150 outside-to-outside passages contributing
82,300 crossings, in addition to 83,100 single-crossing segments. ZC has
392 such passages contributing 784 crossings, plus 167,352 single-crossing
segments. Linear is therefore only 1.63% lower than ZC on this particular
workload, not universally better. Removing the three domain-edge queries
still leaves Linear lower (163,162 versus 165,122), so the sign is not solely
an outer-boundary effect.

The [pilot's geometric reanalysis](../parquet_layout_pilot/README.md#reproduce)
reuses the original queries and physical read measurements. It separately
reports geometric and membership metrics, and distinguishes choosing one
layout for an entire workload from routing each query among existing layouts.
An exact crossing count is not itself a proof of accurate Parquet byte prediction.
