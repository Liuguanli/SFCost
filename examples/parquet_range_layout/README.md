# SQL range predicates, layouts, and real Parquet reads

说明文档：[SQL range 查询怎样访问 Parquet，以及怎样计算 cost](../../docs/parquet-range-layout.md)。

This is a correctness/mechanism demo, **not a latency benchmark**. It writes ten
real Parquet files, executes 27 SQL cases through DuckDB, and records byte offsets
at an unbuffered Python file interface registered through fsspec. It does not
measure physical disk traffic or clear the OS cache.

From the repository root (tested with Python 3.9.6):

```bash
python3 -m venv /tmp/sfc-parquet-demo-venv
/tmp/sfc-parquet-demo-venv/bin/python -m pip install -r examples/parquet_range_layout/requirements.txt
/tmp/sfc-parquet-demo-venv/bin/python examples/parquet_range_layout/demo.py --output /tmp/sfc-parquet-evidence
/tmp/sfc-parquet-demo-venv/bin/python -m unittest discover -s examples/parquet_range_layout -p 'test_*.py'
```

`evidence/` contains compact JSON/CSV/SVG fixtures used by the tests and
illustrated guide. Generated `*.parquet` files are intentionally ignored, so
a fresh checkout does not include the binary files. Tests recreate them in
temporary storage.

## Recreate local Parquet files

Use a different output directory for new runs; `--output` regenerates the
demo's named files in that directory. The command above creates the ten files
under `/tmp/sfc-parquet-evidence/parquet/`.

To intentionally refresh both local binary files and the versioned fixtures:

```bash
/tmp/sfc-parquet-demo-venv/bin/python examples/parquet_range_layout/demo.py --output examples/parquet_range_layout/evidence
```

Review fixture changes before committing them; the regenerated binary files
remain local.

Artifacts:

- `parquet/*.parquet`: actual files; all five main layouts contain the same rows.
- `rows.csv`: physical row order, coordinates, values, and payload lengths.
- `report.json`: versions, source/file hashes, decoded column values, min/max,
  exact chunk offsets/sizes, SQL, settings, results, read events, and full profiles.
- `summary.csv`: compact comparison; imported-table Parquet model fields are blank
  because that scan no longer uses Parquet.
- `layouts.svg`, `column-chunks.svg`, `read-ranges.svg`: generated from actual data.

Each case uses a fresh connection, then runs binding, an optional table import,
the first query, a repeated query, and finally `EXPLAIN`, with separate traces.
Every result is fully consumed and compared with both a Python reference and
DuckDB's native local-file reader. Payloads are compared as full bytes; only their
lengths and SHA-256 hashes are serialized into the report.

Tests regenerate evidence in a temporary directory, check metadata and read
accounting, compare deterministic results against the saved snapshot, and check
the document's main numerical table. Timings and platform-specific profile memory
metrics are intentionally not golden values. Pinned versions matter: a different
reader/writer version may legitimately produce different offsets or read patterns.
