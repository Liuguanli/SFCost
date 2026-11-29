[← Back to Root README](../README.md) · [AI Agent Guide (`AGENTS.md`)](../AGENTS.md) · [Benchmark Guide](../docs/reproducing-experiments.md)

# SFC Layout Advisor (Java / Spark)

![Java 11+ | JDK 17/21](https://img.shields.io/badge/Java-11%2B%20(core)%20%7C%20JDK%2017%2F21%20(Spark)-ED8B00?logo=openjdk&logoColor=white)
![Spark 4.1 | 3.5](https://img.shields.io/badge/Spark-4.1.3%20%7C%203.5.6-E25A1C?logo=apachespark&logoColor=white)
![Engines](https://img.shields.io/badge/Engines-Hudi%201.2.1%20%C2%B7%20Iceberg%201.12.0%20%C2%B7%20Delta%204.4.1-0F766E)

An engine-neutral layout advisor that selects a 2D space-filling-curve sort layout (`Linear`, `Z-Order`, or `Hilbert`) for **Apache Hudi**, **Apache Iceberg**, and **Delta Lake** tables without modifying engine internals or running trial rewrites.

<p align="center">
  <img src="../docs/assets/hudi-sfc-method.png" width="100%" alt="SFCost Two-Pass Layout Advisor in Apache Hudi">
</p>

```mermaid
flowchart LR
  Req["AdvisorRequest<br/>(engine, version, SQL workload, writer)"] --> Cap["Capability Registry<br/>(supported methods)"]
  Cap --> P1["Pass 1 Scan<br/>(domain & quantile intervals)"]
  P1 --> P2["Pass 2 Scan<br/>(exact block counts & min/max boxes)"]
  P2 --> Score["Block-Box Scorer<br/>Score = ∑ w_q · V_q"]
  Score --> Emit["Decision<br/>Native Engine Options/SQL + JSONL Log"]
```

## Modules

| Module | Contents | Needs |
|---|---|---|
| `advisor-core` | Request, capability map, key models, sketches, scorer, emitters, operation log, CLI | Java 11; no runtime dependencies |
| `advisor-spark` | `SparkLayoutAdvisor`: runs both passes as Spark jobs and applies a decision | Java 17; Spark 4.1 or 3.5 (`provided`) |
| `it/hudi`, `it/iceberg`, `it/delta` | Engine integration tests and the engine experiment of paper Section 6.4 (Maven profile `it`) | Spark 4.1.3 with Hudi 1.2.1, Iceberg 1.12.0, Delta 4.4.1 |
| `scripts/fetch_frameworks.sh` | Clones the pinned engine sources into `<repo>/frameworks/` | git |

The advisor never links against engine sources. The sources are read only to
check key encodings and configuration. `frameworks/` is git-ignored; never
commit it.

## Build and test

You need JDK 17 and Maven 3.9. `advisor-core` compiles for Java 11, and
`advisor-spark` compiles for Java 17 because Spark 4 requires it.

```bash
export JAVA_HOME="$(brew --prefix openjdk@17)/libexec/openjdk.jdk/Contents/Home"  # macOS/Homebrew
cd sfc_layout_advisor
mvn install                   # core and Spark adapter with unit tests
mvn -Pit verify               # also runs the Hudi, Iceberg and Delta integration tests
mvn -Pit -pl it/hudi test     # one engine, after mvn install
```

- The integration tests download Spark and the engine bundles. Hudi also needs
  `spark-hive` for its Hive input-format classes.
- The `it` profile declares all three test modules, so all three POMs must exist.
- Each integration test appends its predicted and measured per-query unit counts
  to `it/<engine>/target/layout-report.jsonl`.

**One Spark for all engines.** The parent POM sets one Spark and Scala version,
and every engine module uses the matching artifact:

| Profile | Spark / Scala | Hudi 1.2.1 | Iceberg 1.12.0 | Delta |
|---|---|---|---|---|
| default | 4.1.3 / 2.13 | `hudi-spark4.1-bundle_2.13` | `iceberg-spark-runtime-4.1_2.13` | `delta-spark_4.1_2.13` 4.4.1 |
| `spark35` | 3.5.6 / 2.12 | `hudi-spark3.5-bundle_2.12` | `iceberg-spark-runtime-3.5_2.12` | `delta-spark_2.12` 3.3.3 |

Spark 4.1 is the default for two reasons:

- Iceberg's `hilbert(...)` sort order exists only in its Spark 4.1+ runtime.
- Delta 4.x, which can sort rows inside OPTIMIZE files, does not run on Spark 3.5.

Under `spark35`, the tests of these methods are skipped. Run that profile on the
whole reactor with `mvn -Pit,spark35 verify`. Do not run `mvn -Pspark35 install`:
it writes to the same local-repository coordinates as the default build.

## Command line

```bash
JAR=advisor-core/target/sfc-layout-advisor-core-0.1.0-SNAPSHOT.jar
java -jar $JAR capabilities --system hudi --version 1.2.1 --spark 4.1.3
java -jar $JAR advise --request request.json --data rows.csv --tasks 4 --out decision.json
```

```json
{
  "system": "hudi", "systemVersion": "1.2.1", "sparkVersion": "4.1.3",
  "table": "db.trips",
  "columns": [{"name": "u", "type": "bigint"}, {"name": "v", "type": "double"}],
  "workload": [
    {"weight": 3, "where": "u BETWEEN 100 AND 199"},
    {"weight": 1, "where": "v >= 0.25 AND v < 0.30"},
    "u >= 500 AND u < 600 AND v < 0.5"
  ],
  "phase": "WRITE",
  "writer": {"tasks": 1, "rowsPerRowGroup": 100, "unitLevel": "ROW_GROUP", "rowsExact": true},
  "hudi": {"schemaPositions": [1, 2]},
  "log": {"file": "ops.jsonl"}
}
```

The CSV needs a header row. The advisor reads the two request columns by name;
an empty field or `null` means SQL NULL. `--tasks N` splits the rows into N
contiguous input tasks. On 3000 uniform rows (`id,u,v`), the command prints:

```text
hudi.bulk_insert.linear[u,v]: hudi.bulk_insert.linear[u,v] scores 46.0000 vs 160.000 as-is: 71.3% fewer kept units (threshold 5.0%).
```

`decision.json` contains:

- every ranked candidate with its per-query `V`, score, guarantee, and notes;
- the emitted configuration and the decision record;
- the capability resolution and the input statistics.

`capabilities` lists the supported methods, each with its `verified` range,
and gives the reason for each excluded method.

## Spark

Before a write (`advise`):

```java
String[] cols = {"u", "v"};
AdvisorRequest request = AdvisorRequest.builder()
    .system("hudi", "1.2.1")
    .sparkVersion(spark.version())
    .table("db.trips")
    .workload(Workload.parseText(queries, cols, SparkLayoutAdvisor.columnTypes(df.schema(), cols)))
    .phase(Phase.WRITE)
    .writer(new WriterSpec(4, 0, 1_000_000, UnitLevel.ROW_GROUP, false)) // estimated rows per row group
    .hudi(SparkLayoutAdvisor.hudiSchemaPositions(df.schema(), "u", "v"))
    .build();

try (OperationLog log = OperationLog.toFile(Paths.get("ops.jsonl"));
     AdviceSession session = LayoutAdvisor.open(request, log)) {
  Decision d = SparkLayoutAdvisor.advise(df, session);  // two Spark jobs, no writes
  try (SparkLayoutAdvisor.Applied applied = SparkLayoutAdvisor.apply(spark, session, d)) {
    df.write().format("hudi").options(hudiOptions).options(applied.writeOptions())
        .mode(SaveMode.Append).save(path);
  }
}
```

For maintenance (`adviseTable`), with a request whose phase is `MAINTENANCE`:

```java
Decision d = SparkLayoutAdvisor.adviseTable(spark.table("db.trips"), session);
SparkLayoutAdvisor.apply(spark, session, d).close();  // runs CALL run_clustering / rewrite_data_files / OPTIMIZE
```

What `apply` does:

- It sets the decision's Spark session settings and then runs its SQL statements.
- For a WRITE decision, keep the handle open during the write and pass
  `writeOptions()` to the writer. Closing the handle restores the previous
  settings.
- It logs success or failure.
- If the decision is to keep the data as it is, the configuration is empty and
  the write proceeds unchanged.

| | `advise(data, ...)` | `adviseTable(table, ...)` |
|---|---|---|
| For | a pending write of `data` | clustering, OPTIMIZE, or rewrite of existing files |
| As-is candidate | each input partition written in arrival order | the table's current files, found with `input_file_name()` |
| Input | any Dataset; its partitions are the write tasks | an unfiltered file scan, e.g. `spark.table("db.t")` |

- **File level.** The `adviseTable` as-is units are exact even when Spark packs
  several small files into one task or splits a large file.
- **Row-group level.** The as-is units assume `rowsPerRowGroup` rows per row
  group, so they are an estimate.
- **Re-execution.** Both passes re-run the Dataset's plan. Persist the Dataset
  if it is expensive or nondeterministic.
- **Iceberg scans.** Iceberg plans one split per row group and charges each
  split a 4 MB open cost, so with small row groups `spark.table` runs a task
  per few row groups (2,500 tasks for 10,000 row groups). Pass
  `spark.read().option("file-open-cost", "0").table("db.t")`, as Iceberg's own
  rewrite reads; on the engine experiment this cut a scan from 6 s to 0.4 s.

### Other engines

`advisor-core` does not depend on Spark. An adapter for another engine, such as
Flink, Trino, or a custom job, runs the same three steps:

1. Each task fills `session.newDomainStats()`. Merge them and call `session.plan(...)`.
2. Each task fills `plan.newTaskSketch()` and calls `finish()`. For maintenance,
   call `startFile(name)` whenever a new existing file starts. Merge the sketches.
3. Call `session.decide(merged)`.

Both summaries are `Serializable`. Their size is bounded by `sketch.sampleSize`
and `sketch.maxBlocks`.

## Request

`AdvisorRequest.builder()` or JSON (`AdvisorRequest.fromJson`, the CLI):

| Field | Meaning | Default |
|---|---|---|
| `system`, `systemVersion` | `hudi`, `iceberg`, or `delta`, and its release | required |
| `sparkVersion`, `components` | other component versions, e.g. `{"spark": "4.1.3"}` | none |
| `table`, `catalog` | table name used in emitted SQL; Iceberg catalog for `CALL` | `t` |
| `columns` | exactly two `{name, type}`; type `int`, `bigint`, `float`, or `double` | required |
| `workload` or `workloadText` | the query set (see below) | required |
| `phase` | `WRITE`, `MAINTENANCE`, or `ANY` | `ANY` |
| `writer` | `{tasks, rowsPerFile, rowsPerRowGroup, unitLevel, rowsExact}` | `{1, 0, 0, ROW_GROUP, false}` |
| `writerOverrides` | writer per method id | none |
| `hudi.schemaPositions` | positions of the two columns among the data columns; required for Hudi z-order and Hilbert | none |
| `hudi.allowOperationMetadataField` | the table sets `hoodie.allow.operation.metadata.field` | `false` |
| `delta.rangeIdMax`, `delta.sampleSizePerPartition` | Delta range-id settings that the key model replays | `1000`, `100` |
| `tableBytes` | data bytes of the table; used to pin the number of output files to T | none |
| `sketch.sampleSize`, `sketch.maxBlocks`, `sketch.seed` | pass-1 sample size and block budget | `100000`, `16384`, `42` |
| `selection.minImprovement` | a method must beat the as-is score by this fraction | `0.05` |
| `selection.allow`, `selection.deny` | method-id filters | none |
| `capabilities` | extra methods in the capability-map format; an existing id is replaced | none |
| `log.file` | JSONL file that the operation log is appended to | in memory |

**Workload.** Use either a JSON list of `"where"` strings or
`{"weight", "where"}` objects, or text with one `weight | where` per line.
Supported predicates are conjunctions of `>=`, `>`, `<=`, `<`, `=`, and
`BETWEEN` against numeric literals. The advisor keeps other predicates in the
query text but never uses them to rule out a unit, so the score remains an
upper bound.

**Writer.** The writer model has five parts:

- `tasks`: T output tasks.
- `rowsPerFile`: rows per file (0 means one file per task).
- `rowsPerRowGroup`: rows per row group (0 means one row group per file).
- `unitLevel`: whether `FILE` or `ROW_GROUP` units are counted.
- `rowsExact`: whether those row counts are the engine's real counts.

Engines cut files and row groups by bytes, so set `rowsExact` only when you
measured the counts or forced them.

## Capability map

`advisor-core/src/main/resources/.../capability/capabilities.json` maps a
system, its version, and its component versions to layout methods.

- `versions`: the releases in which the method exists.
- `verified`: the releases whose key encoding and emitted configuration were
  checked against the engine source and an integration test.

Outside `verified`, the advisor still offers the method, but its score is only
an `ESTIMATE`.

A range is a space-separated conjunction such as `>=4.0.0 <5`. Use `||` to
join alternatives, e.g. `=3.3.3 || =4.4.1`. A method may also require
component versions, e.g. `{"spark": ">=4.1"}`.

| Method | Phase | Emitted configuration | Exists | Verified |
|---|---|---|---|---|
| `hudi.bulk_insert.linear` | WRITE | bulk_insert with `RowCustomColumnsSortPartitioner` | >=0.12.0 | 1.2.1 |
| `hudi.bulk_insert.{zorder,hilbert}` | WRITE | bulk_insert with `RowSpatialCurveSortPartitioner`, direct build | >=0.12.1 | 1.2.1 |
| `hudi.clustering.{linear,zorder,hilbert}` | MAINTENANCE | `CALL run_clustering(order_strategy => ...)` | >=0.13.0 | 1.2.1 |
| `iceberg.write.ordered.linear` | WRITE | `ALTER TABLE ... WRITE ORDERED BY` | >=0.11.0 | 1.12.0 |
| `iceberg.write.locally_ordered.linear` | WRITE | `WRITE LOCALLY ORDERED BY`, distribution mode `none` | >=0.12.0 | 1.12.0 |
| `iceberg.rewrite.sort.linear` | MAINTENANCE | `rewrite_data_files(strategy => 'sort')` | >=0.13.0 | 1.12.0 |
| `iceberg.rewrite.zorder` | MAINTENANCE | `rewrite_data_files(sort_order => 'zorder(u,v)')` | >=0.14.0 | 1.12.0 |
| `iceberg.rewrite.hilbert` | MAINTENANCE | `rewrite_data_files(sort_order => 'hilbert(u,v)')`; requires Spark >=4.1 | >=1.12.0 | 1.12.0 |
| `delta.optimize.zorder` | MAINTENANCE | `OPTIMIZE ... ZORDER BY` | >=2.0.0 | 3.3.3, 4.4.1 |
| `delta.liquid.hilbert` | MAINTENANCE | `ALTER TABLE ... CLUSTER BY`, then `OPTIMIZE ... FULL` | >=3.3.0 | 3.3.3, 4.4.1 |
| `delta.optimize.zorder.sorted` | MAINTENANCE | as `delta.optimize.zorder`, with session conf `spark.databricks.io.skipping.mdc.sortWithinFiles=true` | >=4.0.0 | 4.4.1 |
| `delta.liquid.hilbert.sorted` | MAINTENANCE | as `delta.liquid.hilbert`, with the same session conf | >=4.0.0 | 4.4.1 |

## Score, guarantee, and choice

For each candidate `method[first,second]` and each query, `V` is the number of
units (files or row groups) whose block box intersects the query, and
`Score = sum of weight x V`. `as_is[u,v]` is always a candidate.

**Guarantee.** A candidate is an `UPPER_BOUND` only if all three conditions
hold:

1. the method is verified for this release;
2. its key order is modelled exactly;
3. its unit boundaries are exact: the row counts are exact, and either T = 1 or
   the candidate is evaluated per task.

Each `V` is then at least the number of units that the written layout keeps for
that query. Otherwise the candidate is an `ESTIMATE`, and its notes give the
reason: an unverified release, byte-sized units, range boundaries sampled when
T > 1, or Delta range ids from an incomplete sample.

The pass-1 sample only places block boundaries. Pass 2 counts every row, so
block counts and boxes are exact and the bound does not depend on the sample.

**Choice.** The lowest score wins. Ties are broken in this order:

1. upper bounds before estimates;
2. as-is, then write, then maintenance;
3. the simpler curve.

A method is chosen only if it improves on the as-is score by at least
`minImprovement`. Otherwise the decision is to keep the data as it is.
A negative value accepts a method that scores worse than as-is; with a
one-method `allow` list, a very negative value (`-1e9`, or
`Double.NEGATIVE_INFINITY` in Java) forces that method, as the engine
experiments do to measure every method.

## Operation log and decision record

The **operation log** holds one JSON object per line,
`{"ts", "seq", "session", "event", ...}`. Events appear in this order:

1. `session.open` (with the full request)
2. `capability.resolve`
3. `input` (Spark only)
4. `plan.domain`
5. `plan.model`
6. `plan.candidates`
7. `sketch.merge`
8. `score.candidate` (one per candidate)
9. `decision`
10. `emit` (configuration and record)
11. `apply` (statements run, with success or the error)

The **decision record** is a set of flat `sfc.layout.*` properties:

- `decision-id`, `timestamp`, `session`, `system`, `system-version`, `<component>-version`;
- `table`, `method`, `candidate`, `kind`, `columns`, `scope`;
- `score`, `as-is-score`, `improvement`, `guarantee`;
- `workload-sha256`, `queries`, `rows`, `units`, `writer`.

Keys are lower case because Spark passes write options through case-insensitive
maps.

| Method | Where the record is stored |
|---|---|
| Hudi bulk_insert | commit `extraMetadata` (`hoodie.datasource.write.commitmeta.key.prefix=sfc.layout.`); read it with `CALL show_commit_extra_metadata` |
| Hudi clustering | operation log only; `run_clustering` cannot attach commit metadata |
| Iceberg | table properties; ordered writes also put it in the snapshot summary |
| Delta | table properties and the commit's `userMetadata` |

## Engine notes

- **Output tasks.** The emitted settings pin T: `spark.sql.shuffle.partitions = T`
  and AQE partition coalescing is turned off. Iceberg ordered writes also turn
  off AQE skew splitting of rebalances. With `tableBytes`, the clustering,
  rewrite, and OPTIMIZE options are sized so that the output has T files.
- **Hudi z-order and Hilbert.** These order the curve dimensions by schema
  position and interleave the columns' raw 8-byte encodings. With narrow value
  ranges, the curve can behave like a linear order on one column. The advisor
  scores Hudi's actual keys, so this is reflected in the ranking: in the
  example above, both curves score the same as `linear[v,u]`.
- **Delta range ids.** Delta's curves sort by range ids, which it computes from
  Spark's range sampling. The key model replays this. It is exact only when
  the sample covers every row and each column has at most
  `min(sampleSizePerPartition x rangeIdMax, 10^6)` non-null values.
- **Delta row order.** By default, OPTIMIZE does not sort rows inside a file, so
  each unit of a Delta task gets the task's whole box. Delta 4.0 added the
  internal session conf `spark.databricks.io.skipping.mdc.sortWithinFiles`
  (default `false`). It sorts each file by the curve key. The `.sorted` methods
  set it only while their OPTIMIZE runs, so they are scored at row-group level.
  Because the conf is internal, a later Delta release may change or remove it.
- **Delta liquid clustering.** It clusters each ZCube separately. When
  `tableBytes` is known, the emitter makes one cube cover the whole table.
- **Not covered yet.**
  - Only `int`, `bigint`, `float`, and `double` columns are supported.
  - The integration tests use unpartitioned tables.

## Measured in the integration tests

Test setup:

- 3000 rows, written as 4 input partitions.
- `u` is an `int` in [0, 100) with about 1% NULLs.
- `v` is a `double` in [0, 50) with NULL, NaN, -0.0, and ±∞ values.
- Four queries with weights 1, 2, 1, and 1.
- Row groups are forced to 100 rows by a 1-byte row-group size. The two
  unsorted Delta methods are scored at file level.

The table shows the score (sum of weight x units kept) on Spark 4.1.3.

| Method | Level | T=1: predicted = measured | T=4 predicted | T=4 measured |
|---|---|---|---|---|
| `hudi.bulk_insert.linear` | row group | 39 | 44 | 44 |
| `hudi.bulk_insert.zorder` | row group | 82 | 84 | 86 |
| `hudi.bulk_insert.hilbert` | row group | 84 | 85 | 89 |
| `hudi.clustering.linear` | row group | 39 | 44 | 41 |
| `hudi.clustering.zorder` | row group | 82 | 84 | 84 |
| `hudi.clustering.hilbert` | row group | 84 | 85 | 89 |
| `iceberg.write.ordered.linear` | row group | 39 | 44 | 44 |
| `iceberg.write.locally_ordered.linear` | row group | n/a | 55 (bound) | 55 |
| `iceberg.rewrite.sort.linear` | row group | 39 | 44 | 44 |
| `iceberg.rewrite.zorder` | row group | 79 | 85 | 83 |
| `iceberg.rewrite.hilbert` | row group | 80 | 79 | 80 |
| `delta.optimize.zorder` | file | 5 | 13 | 13 |
| `delta.liquid.hilbert` | file | 5 | 12 | 12 |
| `delta.optimize.zorder.sorted` | row group | 41 | 44 | 44 |
| `delta.liquid.hilbert.sorted` | row group | 38 | 37 | 39 |

- **T = 1 rows and the locally ordered write.** These are upper bounds, and
  every per-query count measured from the Parquet footers equals the prediction.
- **T = 4 rows.** These are estimates. The engines sample their range
  boundaries, so measured counts can be above or below the prediction and
  change between runs. For example, `delta.liquid.hilbert` measured 12 in this
  run and 10 in the `spark35` run. Equal totals can hide per-query differences:
  `delta.optimize.zorder.sorted` predicted (9, 6, 16, 7) and measured
  (8, 5, 17, 9); both total 44.
- **`spark35` profile.** Every T = 1 value is the same as on Spark 4.1.3. The
  Iceberg Hilbert and Delta `.sorted` tests are skipped.
- **Maintenance tests.** The as-is units and `V` from `adviseTable` equal the
  footer values.

## Engine experiment (paper Section 6.4)

`HudiExperiment`, `IcebergExperiment`, and `DeltaExperiment` (in `it/<engine>`)
advise on 1M-row NYC and TPC-H samples and measure the files that each engine
writes. Run them from the repository root:

```bash
# needs the 1M-row runs: python -m tools.eval_parquet_layouts --dataset nyc (and tpch)
sfc_crossings_lib/.venv/bin/python -m tools.eval_engines prepare
sfc_crossings_lib/.venv/bin/python -m tools.eval_engines run          # about 10 min, JDK 17
sfc_crossings_lib/.venv/bin/python -m tools.eval_engines plot --paper
```

- `prepare` stores each sample in source order as four 250,000-row Parquet
  files, the table as is, with its 400 queries. Even query IDs are the
  calibration half (weight 1) and odd IDs the held-out half (weight 0).
- `run` installs `advisor-core` and `advisor-spark`, then runs the three classes
  with profile `it` on Spark 4.1.3 (`local[3]`). `--engines` and `--datasets`
  select a subset. Row groups hold 100 rows (1-byte row-group size). Each class:
  - advises on the table as is (`adviseTable`, maintenance phase, default
    `minImprovement`) with T = 1 and T = 4 and records the pick;
  - forces every method (one-method `allow` list), lets the engine write the
    same rows with the emitted configuration, reads every row group back, and
    counts per query the row groups whose min/max box meets it.
- Results go to `artifacts/eval-engines/results/<engine>.jsonl`, with logs next
  to them. `plot` writes `eval_engines.{pdf,png}` and `eval_engines_summary.json`
  (validity counts, picks, regrets, and per-query identity checks) to
  `artifacts/eval-engines/figs/`; `--paper` copies the PDF to `paper/figs/`.

Picks with T = 1 and the row groups they retain on the 200 held-out queries.
The table as is retains 1,170,395 (NYC) and 1,922,907 (TPC-H).

| Dataset | Hudi | Iceberg | Delta | Fewer than as is |
|---|---|---|---|---|
| NYC | `hudi.clustering.hilbert` 165,836 | `iceberg.rewrite.hilbert` 165,697 | `delta.liquid.hilbert.sorted` 166,939 | 85.7--85.8% |
| TPC-H | `hudi.clustering.zorder` 36,474 | `iceberg.rewrite.hilbert` 36,157 | `delta.liquid.hilbert.sorted` 36,548 | 98.1% |

- Every pick is the engine's best maintenance method except Hudi on TPC-H:
  Z-order scores 0.2% below Hilbert but retains 0.2% more (Hilbert: 36,394).
  The picks are the same with T = 4.
- No query retains more row groups than `V` on the 15 layouts per dataset
  reported as upper bounds: every T = 1 layout and
  `iceberg.write.locally_ordered.linear` with T = 4 (6,000 query-layout pairs
  per dataset). With sorted files, `V` totals at most 1.02 times the retained
  row groups.
- With T = 4, the engines range-partition at sampled bounds, so `V` is an
  estimate. For sorted files, it is below the measured count on up to 59 of
  400 queries, by at most 4 row groups.
- `adviseTable` took 1.5--5.3 s per table. One maintenance run with T = 1
  took 2.4--3.3 s on Iceberg, 4.8--6.4 s on Delta, and 8.2--12.7 s on Hudi.
