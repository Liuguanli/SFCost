# Small Parquet layout-estimation pilot

This directory contains a real DuckDB/Parquet experiment, separate from the
paper's retained legacy experiments. It tests correlation, not a pre-trained
physical cost predictor.

**Source-only checkout:** the runner, analysis, independent audit, and tests
are versioned. The entire `results/` directory is ignored: datasets, raw
measurements, plots, and frozen run snapshots stay local. The commands below
produce a new `REPORT.md`, `summary.csv`, and `observations.csv`.

The previously recorded local reference run has 40 configurations, 2,000
observations, and 6,000 native timing samples; its eight main Parquet files
total 9.161 MiB. Those run artifacts are not bundled with this repository.

**Crossing definition:** `grid_crossings` already measures the correct quantity:
whole-query endpoint membership changes. An outside-to-outside passage counts
zero, even when its drawn segment passes through the query. These values and
all physical measurements are preserved. The previously named
`grid_boundary_crossings` instead contains geometric intersections and must
not be interpreted as crossings; new outputs call it `grid_boundary_intersections`.

For the same 250 retained queries, crossing totals are HC 84,238, ZC 167,352,
and LEX 83,100. They select LEX, not HC, whereas the geometric diagnostic
selected HC. The best fixed measured layout was HC on both datasets, so the
diagnostic's layout-choice conclusion must not be attributed to crossings.
Neither quantity is a validated general byte predictor.

## Platform choice

Use **DuckDB 1.4.5 + PyArrow 21.0.0** for the first pilot. DuckDB executes SQL
directly over the eight Parquet files; nothing is imported into its internal
table storage. This isolates ordering, row-group statistics, and reader behavior.
Hudi, Iceberg, and Delta are table-management formats/layers, not interchangeable
query engines; they would additionally require an engine and introduce
file-level/transactional behavior. A later lakehouse experiment can test those
effects after this smaller measurement contract is established.

## Design

| Factor | Default |
|---|---|
| Data | Uniform IID coordinates; skewed correlated two-component Gaussian mixture |
| Rows | 131,072 per dataset |
| Grid | 1,024 x 1,024; 10 bits per coordinate; half-open integer rectangles |
| Query workloads | Five nominal grid-area fractions: 0.01%, 0.1%, 1%, 5%, 20% |
| Queries | 50 distinct placements per workload, reused across both datasets and all layouts |
| Layouts | ZC, HC, Linear (`LEX`, x primary), seeded random record permutation |
| Parquet | One file per dataset/layout, 2,048 rows per group, ZSTD level 3 |
| Schema | Non-null `id:int64`, `x:int32`, `y:int32`, `value:int64` |
| Encoding | No dictionary encoding or page indexes; min/max statistics enabled |
| SQL | `SELECT id, value ... WHERE x >= x1 AND x < x2 AND y >= y1 AND y < y2` |
| Execution | One query thread; fresh connection per query; 512 MiB DuckDB memory limit |
| Native repeats | Three, with separately shuffled global execution order per repetition |

This gives **2 x 5 x 4 = 40 configurations**, **2,000 query/layout
observations**, 2,000 traced SELECTs, and 6,000 native timed SELECTs. The
preflight and eight untimed warm-up scans are additional controls, not matrix
observations. Exact rounded query widths and data selectivities are recorded,
not assumed equal to the nominal area fractions.

The two datasets share their ID/value vectors. Only coordinates differ.
The random layout uses the same seeded ID permutation on both datasets.
Every layout reorders complete records, never individual columns. The written
records are independently read back and checked.

## Existing code reused

- [`tools/sfc_cost_2d.py`](../tools/sfc_cost_2d.py): the existing paper's
  exact HC/ZC/LEX contracts, now backed by `sfc_crossings` for endpoint crossings
  and separately named boundary intersections; original Python algorithms remain references.
- [`tools/hilbert_cost_2d_reference.py`](../tools/hilbert_cost_2d_reference.py):
  the established analytical Hilbert counter and compatible point encoder.
- [`examples/parquet_range_layout/demo.py`](../examples/parquet_range_layout/demo.py):
  `TraceFS`, `profile_query`, byte-accounting and min/max helpers.

The paper generator re-exports the shared cost functions, preserving its API.
The ND Python reference and ordered-record oracle remain independent.
Future runs/audits snapshot the C library and Python binding sources, record
the loaded extension's fingerprint, and reject stale builds. Existing
measurement-time source snapshots and raw results are not rewritten.

## Crossings and geometric diagnostics, kept separate

**Grid crossings X** (`grid_crossings`) count changes of the whole-query
endpoint membership bit. Exactly one endpoint inside contributes one;
both outside contributes zero. The local-run identity is
`2*local_runs = X + inside(first) + inside(last)`.

**Geometric boundary intersections** (`grid_boundary_intersections`) are a
separate diagnostic of the drawn straight segments. They include two for an
outside passage and zero for tangency. Sides are finite, not complete axis
cuts. The diagnostic equals `X + 2*outside_passages`, not the crossing count.
Both quantities are available for HC/ZC/LEX independently of the dataset.
The [definitions and derivations](../docs/geometric-crossings.md) give exact
O(p) HC/ZC and O(1) Linear calculations, without sampling or grid enumeration.

**Record-order membership transitions** (`record_crossings`) scan the actual sorted/shuffled record sequence
using the existing `summarize` reference. It is available for all four layouts,
but costs O(M) and requires that order. It is a post-layout diagnostic, not the
cheap pre-layout predictor. Empty grid cells and duplicates can make it differ
from X. The checked inequality `record_crossings <= grid_crossings` concerns
membership transitions only; it is not a geometric subsequence identity.
Random record order has no analytical full-grid crossing here: its analytical
entries are not applicable, never zero-filled or pooled with record-order values.

New runs record both grid metrics separately and identify their crossing
contract as `endpoint-membership-v1`. Readers explicitly warn when mapping
historical `grid_boundary_crossings` to the diagnostic column, and reject
conflicting old/new values instead of silently relabeling data. For the local reference run,
`results/main/geometric/` is a post-hoc sidecar containing 750 query/structured-layout
feature pairs, correlations, per-query diagnostics, and whole-workload choices.
It preserves the original source snapshots and measurement-time timings;
none of those timings are relabeled as timings of the new counter.

The earlier audit in the local reference run checked the geometric diagnostic.
The current verifier checks crossings independently by endpoint membership
and checks intersections separately by integer line-side arithmetic.
Linear's 41,150 outside passages contribute **zero crossings**; its crossing
total is 83,100, not the diagnostic 165,400. A
[small, fully enumerated example](../docs/geometric-crossings.md#why-linear-can-cross-less-often-than-zc)
shows how grouping the selected cells determines the crossing count.

## Actual query cost and controls

The primary cost is **bytes returned at the unbuffered Python file interface**
while DuckDB binds and executes the SELECT. Read ranges, repeated reads and
full profiles are saved. This is real reader demand at that interface, **not
physical SSD traffic**, decoded bytes, or network request count.

Native local-file execute-plus-`fetchall` wall time is measured separately,
without Python tracing or profiling. The result is fully consumed; there is no
`LIMIT`, `COUNT(*)` substitution, or extra SQL `ORDER BY`. Every returned ID and
value is checked against an independent NumPy predicate result outside timing.
The traced and native backends need not have identical I/O scheduling.

Engine external-file and Parquet metadata caches are disabled. OS caches are
not cleared on this shared host; an untimed full scan of every file precedes
native timings. These are best-effort warm-file measurements, not cold-disk or
dedicated-host benchmarks.

The preflight establishes visible read reduction for a known one-row-group
query versus a full-file query. It also retains an empty-result query that still
reads metadata. `cumulative_rows_scanned` is archived but **not interpreted as
actual rows decoded or row groups read**: the pinned reader reports the full
file's row count even in the selective preflight.

## Reproduce

From the root of a Git checkout, with Python 3.9+ and a GCC/Clang-compatible
C11 compiler with 128-bit integer support for the local counting library.
Git metadata is required because each run records its source revision:

```bash
python3 -m venv parquet_layout_pilot/.venv
parquet_layout_pilot/.venv/bin/python -m pip install --upgrade pip
parquet_layout_pilot/.venv/bin/python -m pip install -r parquet_layout_pilot/requirements.txt
MPLCONFIGDIR=parquet_layout_pilot/.matplotlib \
  parquet_layout_pilot/.venv/bin/python -B -m unittest discover \
  -s parquet_layout_pilot -p 'test_*.py'
MPLCONFIGDIR=parquet_layout_pilot/.matplotlib \
  parquet_layout_pilot/.venv/bin/python -B parquet_layout_pilot/run.py \
  --output parquet_layout_pilot/results/local-run
```

Use a **new** output directory for each run; existing directories are never
overwritten. A smoke run can use `--rows 4096 --queries-per-workload 3
--repetitions 1 --row-group-rows 256`; it is not the full experiment.

Recompute analysis without rerunning queries:

```bash
MPLCONFIGDIR=parquet_layout_pilot/.matplotlib \
  parquet_layout_pilot/.venv/bin/python -B parquet_layout_pilot/analyze.py \
  parquet_layout_pilot/results/local-run
```

To compute only the separate intersection diagnostic while preserving the
main derived tables and plots (the CLI flag retains its historical name):

```bash
parquet_layout_pilot/.venv/bin/python -B parquet_layout_pilot/analyze.py \
  parquet_layout_pilot/results/local-run --geometric-only
```

Independently audit both saved metrics without rerunning SQL:

```bash
parquet_layout_pilot/.venv/bin/python -B parquet_layout_pilot/verify_geometry.py \
  parquet_layout_pilot/results/local-run
```

This optional verifier enumerates full grids, supports at most 10 coordinate
bits, and writes only `geometric/verification/full_curve_counts.csv` and
`geometric/verification/full_curve_audit.json`. It is not the low-overhead
estimator. The CSV preserves crossing comparisons, diagnostic intersections,
and excluded outside-passage counts. The JSON records the semantic contract,
input/source hashes, independent endpoint/clipping preflight, and how many
recorded crossing values were available. Historical diagnostic-only records
are not presented as verified recorded crossings. Use a copy of the three
input files (`run.json`, `queries.csv`, `geometric/grid_features.csv`) when
auditing an archived run, so its earlier verification artifacts remain intact.

## Evidence and interpretation

Each run includes:

- `run.json`, `environment.json`, `requirements-lock.txt`: protocol, actual
  hardware/software settings, exact source hashes, completion status.
- `sources/`: frozen copies of the executed experiment, shared cost, and trace code.
- `datasets.json`, `queries.csv`, `files.json`, `parquet/`: seeds, distributions,
  all rectangles, row-group metadata and actual files.
- `features.csv`, `observations.csv`, `native_timings.csv`: all per-query
  quantities, paired measurements, and individual timing repetitions.
- `traces.jsonl.gz`, `profiles.jsonl.gz`, `preflight/report.json`: read events
  and full execution evidence.
- `summary.csv`: exactly 40 dataset/workload/layout rows.
- `correlations.csv`: within-configuration Pearson/Spearman, sample counts and
  explicit constant-series/not-applicable statuses.
- `pooled_correlations.csv`, `query_centered_correlations.csv`: distinguish
  query-size-driven correlation from matched-query layout differences. Record
  crossing is reported for both the same three analytical candidates and all four layouts.
- `selection_diagnostics.csv`: an exploratory crossing-only choice comparison
  with predicted ties preserved as a regret interval; no trained estimator.
- `fixed_layout_baselines.csv`: fixed HC/ZC/LEX references on the same query sets.
- `analysis_source.py`, `analysis.json`: the exact code and source hash for the
  latest derived analysis; original measurement-time snapshots stay unchanged.
- `integrity.json`: full-matrix read/profile/timing replay and an independent
  vectorized check of every record-order crossing against stored Parquet rows.
- `geometric/`: crossings and separate boundary-intersection diagnostics with independent
  raw-input hashes and current source snapshots; original raw files stay unchanged.
- `REPORT.md` and plots: measured environment, datasets, comparisons and caveats.

Undefined correlation is not a failed SQL run or a zero coefficient. In
particular, fixed-size square queries can have constant analytical LEX costs.
High pooled correlation alone does not establish that a predictor chooses the
best layout. The separate diagnostic analysis tests one layout per complete workload,
not just switching layouts per query. Record-order and metadata-based diagnostics use information that
is unavailable to a cheap pre-layout estimator; they must not be reported as its
performance. This small seeded synthetic-data study is not a claim about
production-scale Hudi/Iceberg/Delta behavior.

References: [DuckDB Parquet pushdown](https://duckdb.org/docs/current/data/parquet/overview),
[DuckDB profiling](https://duckdb.org/docs/current/dev/profiling),
[DuckDB fsspec interface](https://duckdb.org/docs/current/guides/python/filesystems),
and the repository's [existing read-accounting explanation](../docs/parquet-range-layout.md).
