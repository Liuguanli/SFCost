# SFCost

**Exact space-filling-curve crossings, with a C core and a Python interface.**

[![Tests](https://github.com/Liuguanli/SFCost/actions/workflows/tests.yml/badge.svg)](https://github.com/Liuguanli/SFCost/actions/workflows/tests.yml)
![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB)
![C11 (__int128)](https://img.shields.io/badge/Core-C11%20(__int128)-00599C)
![Java 11+ | JDK 17/21](https://img.shields.io/badge/Java-11%2B%20%7C%20JDK%2017%2F21%20(Spark)-ED8B00)
![Maven 3.9+](https://img.shields.io/badge/Maven-3.9%2B-C71A36)
![Spark 4.1 | Hudi · Iceberg · Delta](https://img.shields.io/badge/Lakehouse-Spark%204.1%20%7C%20Hudi%20%C2%B7%20Iceberg%20%C2%B7%20Delta-E25A1C)
![2 to 6 dimensions](https://img.shields.io/badge/Dimensions-2--6-0F766E)
![OS: macOS · Linux · Windows](https://img.shields.io/badge/OS-macOS%20%7C%20Linux%20%7C%20Windows-4B5563)

Configure an SFC once, submit multidimensional query boxes, and obtain exact
counts of adjacent cell pairs whose query membership changes. The
[`sfc_crossings`](sfc_crossings_lib/README.md) package handles the counting in C;
Python provides configuration, batching, independent references, and optional
Matplotlib visualizations.

The repository also includes analytical R-tree I/O bounds, reproducible Parquet
layout benchmarks, and an engine-neutral Java layout advisor for Apache Hudi,
Apache Iceberg, and Delta Lake. **A crossing count is not a disk-I/O count or a
query-time prediction.**

<p align="center">
  <img src="docs/assets/crossings-2d.png" width="49%" alt="2D Z-order: four endpoint-membership crossings of a finite rectangle">
  <img src="docs/assets/crossings-3d.png" width="49%" alt="3D Hilbert: twelve endpoint-membership crossings of a finite box">
</p>

The markers show entries and exits on segments with exactly one endpoint
inside, independently located by exact clipping and checked against the native
count. Left: an 8-by-8 Z-order grid, MSB sequence `YXYXYX`, with 4 crossings.
Right: a 4-by-4-by-4 Hilbert grid with 12 crossings. Outside-to-outside
passages have no crossing markers.

**0.2.0 correction:** `count()` and `count_many()` no longer count a straight
segment passing through a query when both endpoints are outside. The old
geometric quantity remains available only as `boundary_intersections()`.

**Contents:** [Agent & quick-run playbook](#agent--quick-run-playbook-macos--linux--windows) ·
[Quick start](#quick-start) · [Counting contract](#counting-contract) ·
[Curve configuration](#curve-configuration) · [Batching and large grids](#batching-and-large-grids) ·
[Visualization](#visualization) · [Verification](#verification) ·
[Reproducing experiments](#reproducing-experiments-macos-linux-and-windows) ·
[Repository layout](#repository-layout) · [GitHub contents](#github-contents)

## Agent & quick-run playbook (macOS / Linux / Windows)

If you (or an AI coding agent) just cloned this repository onto a new machine to run experiments, follow these **four steps in order**:

### 1. Check prerequisites for your OS
- **Native Windows (PowerShell, no WSL required):**
  Requires **Python 3.9+**, **JDK 17+** (Spark 4.1 requires Java 17 or 21), and **Maven 3.9+**. If missing, install via WinGet:
  ```powershell
  winget install -e --id Python.Python.3.11
  winget install -e --id Microsoft.OpenJDK.17
  winget install -e --id Apache.Maven
  ```
  *(No C compiler or manual Hadoop setup is needed: `scripts\run_windows_devbox.ps1` auto-discovers `JAVA_HOME`/`mvn`, auto-downloads Hadoop `winutils.exe` + `hadoop.dll` into `C:\sfc_workspace\hadoop\bin`, and uses exact pure-Python 2D counters if GCC/Clang `__int128` is unavailable.)*
- **macOS:**
  ```bash
  xcode-select --install 2>/dev/null || true
  brew install python openjdk@17 maven
  export JAVA_HOME="$(brew --prefix openjdk@17)/libexec/openjdk.jdk/Contents/Home"
  ```
- **Linux (Ubuntu / Debian):**
  ```bash
  sudo apt-get update && sudo apt-get install -y build-essential python3-venv python3-dev openjdk-17-jdk maven
  ```

### 2. Run the 2-minute `smoke` check FIRST (mandatory)
- **Native Windows (PowerShell):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\scripts\run_windows_devbox.ps1 -Mode smoke
  ```
- **macOS / Linux:**
  ```bash
  ./scripts/run_unix.sh smoke
  ```
Confirm that `exp_results/VERDICT.md` prints:
`OVERALL VERDICT: READY TO PUSH TO GIT (ALL KEY GAINS VERIFIED)`.

### 3. Run the `full` evaluation suite
- **Native Windows (stores all datasets, venv, and temp tables in `C:\sfc_workspace`):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\scripts\run_windows_devbox.ps1 -Mode full
  ```
- **macOS / Linux (stores temporary files in git-ignored `artifacts/devbox_workspace`):**
  ```bash
  ./scripts/run_unix.sh full
  ```

### 4. Inspect verdict & sync ONLY `exp_results/` via Git
1. Read `exp_results/VERDICT.md` (and `exp_results/*.json`) to verify that every benchmark row shows `PASS`.
2. Push **only** the compact JSON/Markdown summaries in `exp_results/` (`< 250 KB` total; **never** force-add `.parquet` datasets, `C:\sfc_workspace`, `artifacts/`, or Maven `target/`):
   ```bash
   git add exp_results
   git commit -m "Update full evaluation results"
   git push
   ```

## What is included

| Component | Capabilities |
|---|---|
| C-backed Python package | BMC, Z-order, Linear, and Hilbert; 2-6 dimensions; 0-64 bits per axis |
| Exact arithmetic | Python integer results backed by checked 416-bit C arithmetic; no floating-point crossing decisions |
| Configurable ordering | Explicit MSB-first BMC sequences, axis order, unequal BMC/Z-order/Linear precision, Hilbert permutations and reflections |
| Reusable API | Immutable curve configurations, individual queries, batches, and optional counting statistics |
| Diagnostic plots | 2D/3D cell-center paths, finite query boundaries, and entry/exit markers |
| Independent references | Exact rational clipping, binary-prefix decomposition, and retained Python Hilbert algorithms |
| Storage examples | Real DuckDB/Parquet queries with separate structural, byte-read, and timing measurements |
| Java layout advisor | Scores Hudi, Iceberg, and Delta layouts for a weighted query set, emits the engine configuration, and logs each decision ([guide](sfc_layout_advisor/README.md)) |

## Quick start

### Requirements

| Module / Workload | Required Toolchain & Versions | Runtime / Hardware Notes |
|---|---|---|
| **`sfc_crossings`** *(C11 + Python core)* | **Python 3.9+**, GCC/Clang-compatible **C11 compiler** with `unsigned __int128` (Xcode Command Line Tools on macOS; `gcc`/`clang` on Linux; WinLibs MinGW-w64 GCC, LLVM Clang, or WSL on Windows) | Counting has **zero** third-party Python runtime dependencies (`matplotlib` is optional for `[plot]`). Native MSVC (`cl.exe`) lacks `__int128`; `eval_devbox_suite.py` includes an exact pure-Python 2D fallback if no `__int128` compiler is present |
| **`advisor-core`** *(Standalone Java advisor)* | **Java 11+**, **Maven 3.9+** | Pure Java library (`sfc_layout_advisor/advisor-core`); zero Spark or Hadoop dependency |
| **`advisor-spark` & Engine ITs** | **JDK 17 or 21** (`JAVA_HOME` configured), **Maven 3.9+**; Maven profile `-Pit` resolves **Spark 4.1.3**, **Apache Hudi 1.2.1**, **Apache Iceberg 1.12.0**, and **Delta Lake 4.4.1** | On Native Windows, `scripts\run_windows_devbox.ps1` automatically downloads Hadoop `winutils.exe` and `hadoop.dll` into `C:\sfc_workspace\hadoop\bin` |
| **Paper Evaluation Suite** *(`tools/eval_devbox_suite.py`)* | Above + Python packages `numpy`, `pyarrow`, `duckdb`, `fsspec`, `matplotlib` | `smoke` mode: **>= 8 GB RAM**, **< 2 GB disk** (~2–3 min); `full` mode (`TPC-H SF10` ~60M rows + ~13.8M NYC + 10M-row Spark engine rewrites): **32–64 GB RAM**, **>= 20 GB free disk** recommended |

From a checkout:

```bash
git clone https://github.com/Liuguanli/SFCost.git
cd SFCost

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e "./sfc_crossings_lib[plot]"
```

For a count-only installation, omit the extra:

```bash
python -m pip install -e ./sfc_crossings_lib
```

Run installation commands **from the repository root**. Reinstall the package
after editing its C sources; importing it never compiles code or silently falls
back to a Python counter.

### Count a query

```python
from sfc_crossings import Curve

curve = Curve.bmc(bits=(3, 3), sequence="YXYXYX")
crossings = curve.count(lower=(2, 2), upper=(4, 5))
assert crossings == 4
```

This is an 8-by-8 grid. The curve connects consecutive cell centers, and the
query has literal boundaries `x=2`, `x=4`, `y=2`, and `y=5`.

## Counting contract

Each query consists of integer lower and upper vectors:

```text
0 <= lower[i] <= upper[i] <= 2**bits[i]
```

The query uses half-open cell membership, `[lower, upper)`. Its geometric
interior is open; integer query boundaries never contain a cell center.
**Do not add 1 to the upper bound.**

| Segment behavior | Crossing count |
|---|---:|
| Outside to inside | 1 |
| Inside to outside | 1 |
| Both endpoints outside, even when passing through the interior | 0 |
| Both endpoints inside | 0 |
| Tangency without entering the interior | 0 |
| Corner entry/exit with exactly one endpoint inside | 1, not per incident face |

A 2D query has four finite sides; a 3D query has six faces; a d-dimensional
query has `2*d` faces. Empty queries and whole-grid queries return zero.
Malformed, reversed, noninteger, or out-of-domain bounds raise errors.
Repeated crossings at the same coordinates on different qualifying segments are
separate events.

### Crossings, selected runs, and an optional geometric diagnostic

`count()` and `endpoint_transitions()` are synonyms. Both count changes in
membership between consecutive endpoints. A pass-through with both endpoints
outside does not interrupt any selected run, so contributes zero. To inspect
the separate straight-segment geometry, explicitly request the diagnostic:

```python
from sfc_crossings import Curve

linear = Curve.linear(bits=(3, 3))
assert linear.count((2, 2), (4, 5)) == 4
assert linear.endpoint_transitions((2, 2), (4, 5)) == 4
assert linear.boundary_intersections((2, 2), (4, 5)) == 10
```

Crossings `X` determine the number of contiguous selected runs:

```text
2 * local_runs = X + inside(first_cell) + inside(last_cell)
```

A whole-grid query has zero crossings but one selected run. Neither metric is
automatically the number of row groups, bytes read, or physical I/Os.
The diagnostic adds two intersections for each outside-to-outside passage;
never use it in the run identity. See the [definitions and derivations](docs/geometric-crossings.md).

## Curve configuration

Axis IDs `0, 1, 2, ...` correspond to `x, y, z, ...`. BMC sequences also accept
the letters `X/Y/Z/U/V/W`, case-insensitively.

### Z-order: axis order matters

```python
from sfc_crossings import Curve

xy = Curve.z_order(bits=(3, 3), axis_order=(0, 1))
yx = Curve.z_order(bits=(3, 3), axis_order=(1, 0))

assert xy.count((2, 2), (4, 5)) == 6  # XYXYXY, MSB first
assert yx.count((2, 2), (4, 5)) == 4  # YXYXYX, MSB first
```

The default Z-order reverses axis IDs, matching `tools.sfc_cost_2d.morton_key`:
x occupies the low key bits. Specify `axis_order` when integrating another
encoder. With unequal precision, Z-order processes descending bit planes and
skips axes that have no bit at that plane.

### BMC: specify the complete bit sequence

```python
from sfc_crossings import Curve

bmc = Curve.bmc(bits=(3, 2), sequence="XXYXY")
count = bmc.count((1, 1), (6, 3))
```

The sequence is **MSB first** and must contain exactly `bits[i]` occurrences
of each axis. Within an axis, coordinate bits are consumed most-significant
first.

### Linear: choose major-to-minor order

```python
from sfc_crossings import Curve

x_major = Curve.linear(bits=(3, 3), axis_order=(0, 1))
y_major = Curve.linear(bits=(3, 3), axis_order=(1, 0))
```

Linear concatenates coordinate bits. Its wraparound segments follow the same
endpoint rule as every other edge: one endpoint inside contributes one;
both outside contributes zero, regardless of the drawn line.

### Hilbert: dimensions, permutations, and reflections

```python
from sfc_crossings import Curve

hilbert = Curve.hilbert(bits=2, dimensions=3)
assert hilbert.count((1, 1, 1), (3, 3, 3)) == 12

transformed = Curve.hilbert(
    bits=8, dimensions=3, permutation=(2, 0, 1), flips=0b101
)
count = transformed.count((1, 2, 3), (100, 150, 200))
```

Hilbert uses the Skilling convention with equal precision on every axis.
Target axis `i` receives source axis `permutation[i]`; bit `i` in `flips`
reflects that target coordinate.

## Batching and large grids

Reuse a curve for a workload. A batch returns one exact count per query,
**not** a union count or an implicit sum:

```python
from sfc_crossings import Curve

curve = Curve.z_order(bits=(3, 3), axis_order=(1, 0))
queries = [((2, 2), (4, 5)), ((0, 0), (8, 8))]
assert curve.count_many(queries) == [4, 0]
assert curve.endpoint_transitions_many(queries) == [4, 0]
assert curve.boundary_intersections_many(queries) == [6, 0]
```

An invalid batch raises with the failing query index rather than returning
partial success.

Counting does not enumerate the grid or scan query faces. BMC/Z-order use
carry families; Hilbert uses a specialized 2D prefix counter or ND normalized
state merging. Higher-dimensional Hilbert can still require many states.
Set an explicit limit when bounding resource use:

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
print(stats.peak_states)
```

Exceeding `max_states` raises `sfc_crossings.StateLimitExceeded`; it never
returns an approximation. The native API has no default state cap.
See the [algorithm and complexity notes](sfc_crossings_lib/README.md#why-the-multidimensional-bmc-count-is-analytical)
for the distinction between operation counts and arbitrary-integer bit cost.

## Visualization

With the `[plot]` extra installed:

```python
from pathlib import Path
from sfc_crossings import Curve
from sfc_crossings.plotting import plot_crossings

output = Path("artifacts")
output.mkdir(exist_ok=True)
curve = Curve.z_order(bits=(3, 3), axis_order=(1, 0))
figure = plot_crossings(curve, (2, 2), (4, 5))
figure.savefig(output / "crossings.png", dpi=170)
```

Use a 3D curve and three-coordinate bounds for a 3D figure. Plotting returns a
Matplotlib `Figure` and can accept a matching existing axes object.

Plots deliberately enumerate small paths to locate exact crossing events.
They omit markers on every outside-to-outside passage, including long ZC,
BMC, and Linear jumps; the full path is still drawn.
The default **65,536-cell limit** is checked before allocation; larger plots
raise an error rather than silently sampling. This limit does not restrict
analytical counting.

Generate ten checked examples plus exact event tables:

```bash
python -B sfc_crossings_lib/examples/plot_crossings.py \
  --output artifacts/crossing-images
```

## Verification

Install all development dependencies from the repository root:

```bash
python -m pip install -r requirements-dev.txt
```

Run the same suites as [GitHub Actions](.github/workflows/tests.yml):

```bash
python -B -m unittest discover -s sfc_crossings_lib/tests
python -B -m unittest discover -s tests
python -B -m unittest discover -s examples/parquet_range_layout
python -B -m unittest discover -s parquet_layout_pilot
```

The library suite includes native AddressSanitizer/UndefinedBehaviorSanitizer
checks, wide-integer comparisons, short BMC sequences, axis orders, Hilbert
transforms, batch errors, high-precision cases, and plotting guards. Repository
tests also check independent references and migrated callers. CI runs on Linux
with Python 3.9 and 3.12.

Produce per-query native/reference evidence:

```bash
python -B sfc_crossings_lib/examples/verify_crossings.py \
  --repository . --output artifacts/crossing-verification
```

This writes exact paired counts to `counts.csv` and coverage, mismatches,
resource-limit skips, configurations, and source/build fingerprints to
`verification.json`. The configured matrix includes exhaustive retained 2D
comparisons through 4 bits and structured 32/64-bit cases through 6D.
Skipped cases are not passes, and finite comparisons are not a universal proof.

### Independent references

The original algorithms remain independently callable; they have not been
replaced with native calls or deleted.

#### Hilbert boundary-crossing reference

[`tools/hilbert_cost_2d_reference.py`](tools/hilbert_cost_2d_reference.py) provides
the standalone standard-library 2D reference, exact side counting, and comparison
runners. The self-contained [illustrated 2D guide](docs/hilbert-patterns.html)
explains connector patterns, orientation prefixes, and a complete 4-bit example.
Open the HTML locally in a browser to view its embedded diagrams.

#### Multidimensional Hilbert counting without grid-sized work

[`tools/hilbert_cost_nd_reference.py`](tools/hilbert_cost_nd_reference.py) retains
the Python ND counter, independent oracles, statistics, explicit state limits,
and resumable verification. The [illustrated ND guide](docs/hilbert-nd-crossings.html)
explains 3D geometry, signed permutations, weighted state merging, and the
potentially large dimension-dependent factor. Reference APIs can exceed the
native library's 64-bit-per-axis limit.

## Parquet examples and paper experiments

| Entry point | Purpose |
|---|---|
| [Parquet mechanism demo](examples/parquet_range_layout/README.md) | Small real files, row-group statistics, SQL results, and exact file-interface read ranges |
| [Layout-estimation pilot](parquet_layout_pilot/README.md) | Reproducible synthetic datasets, structured/random layouts, query workloads, and separate byte/timing measurements |
| [Parquet read-accounting guide](docs/parquet-range-layout.md) | Detailed explanation of the storage measurement boundary, with checked fixtures |
| `tools/eval_devbox_suite.py` | End-to-end cross-platform suite: auto-provisions TPC-H (`SF10`, ~60M rows) & NYC Taxi (~13.8M rows), runs R-tree SLA/empty-query ($B\in\{4,8,16\}, p\le 24$), 9-candidate full-schema Parquet selection + DuckDB SQL latency/break-even vs. `SampleSort`, Apache Hudi SFC-cost $\leftrightarrow$ physical layout correlation, and byte-cut Hudi/Iceberg/Delta Lake (`16 MB` RGs, `10M` wide rows) with a live Go/No-Go `VERDICT.md` |
| `tools/eval_cost_speed.py`, `tools/eval_rankspace_bounds.py`, `tools/eval_parquet_layouts.py`, `tools/eval_engines.py` | Dedicated paper harnesses and figure generators (`tools/plot_eval_*.py`) |

For the self-contained storage examples:

```bash
python -m pip install -r parquet_layout_pilot/requirements.txt
python -B examples/parquet_range_layout/demo.py --output artifacts/parquet-demo
python -B parquet_layout_pilot/run.py \
  --output parquet_layout_pilot/results/smoke \
  --rows 4096 --queries-per-workload 3 --repetitions 1 --row-group-rows 256
```

## Reproducing experiments (macOS, Linux, and Windows)

### Platform considerations

| OS | C/Python Counters | Lakehouse Engines (Spark 4.1 + Hudi 1.2.1 / Iceberg 1.12.0 / Delta 4.4.1) | Workspace & Storage Notes |
|---|---|---|---|
| **macOS** (Apple Silicon / Intel) | Xcode Command Line Tools (`clang` supports `__int128` natively) | `brew install openjdk@17 maven`; export `JAVA_HOME` to JDK 17 | Default workspace: `artifacts/devbox_workspace/` (git-ignored) |
| **Linux** (Ubuntu / Debian / RHEL) | `gcc` or `clang` (`build-essential`, `python3-dev`) | `openjdk-17-jdk` and `maven` (`mvn >= 3.9`) | Default workspace: `artifacts/devbox_workspace/` (git-ignored) |
| **Native Windows** (no WSL required) | Pure-Python exact 2D fallback works out of the box with zero C compiler; optional LLVM/MinGW Clang enables native C core | JDK 17 + Maven + Hadoop `winutils.exe` & `hadoop.dll` (auto-downloaded by `scripts\run_windows_devbox.ps1`); uses short `C:\sfc_workspace\tmp` to avoid Windows 260-char `MAX_PATH` limits and `local[8]` for 8-core hybrid CPUs | All downloaded datasets, venv, winutils, and temp tables live in `C:\sfc_workspace\` |

### Step 1 (First command after cloning): 2-minute smoke check

Always run the **`smoke`** check first to verify Python dependencies, dataset provisioning, JDK 17/Maven/Spark engine rewrites, and the `PASS` verdict scorecard:

- **macOS / Linux:**
  ```bash
  export JAVA_HOME="$(brew --prefix openjdk@17)/libexec/openjdk.jdk/Contents/Home"  # macOS Homebrew
  ./scripts/run_unix.sh smoke
  ```
- **Native Windows (PowerShell):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\scripts\run_windows_devbox.ps1 -Mode smoke
  ```
  *(To run only the Python/DuckDB R-tree and Parquet experiments without Java/Spark, append `--skip-engines` on Unix or `-SkipEngines` on Windows.)*

### Step 2: Full-scale evaluation & cross-machine result sync

Once `smoke` prints `OVERALL VERDICT: READY TO PUSH TO GIT (ALL KEY GAINS VERIFIED)`:

- **Native Windows DevBox (auto-downloads NYC TLC Parquet + generates full-schema TPC-H into `C:\sfc_workspace\data\`):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\scripts\run_windows_devbox.ps1 -Mode full
  ```
  Inspect the printed scorecard (also saved to `exp_results\VERDICT.md`). Only compact JSON/Markdown summaries (`< 250 KB`) are written to `exp_results\`. Upload them via:
  ```powershell
  git add exp_results
  git commit -m "Update full DevBox experiment results"
  git push
  ```
- **macOS / Linux (pulling results and plotting):**
  ```bash
  git pull
  python -B -m tools.eval_devbox_suite verdict
  ```

### Compatibility with older callers

`tools.sfc_cost_2d.analytical_crossings` and its compatibility name
`analytical_boundary_crossings` both return endpoint crossings from C.
`analytical_boundary_intersections` is the separate geometric diagnostic.
Local/global costs are unchanged; the original Python calculations remain
named `*_reference`.

Legacy `tools.cost_function.calculate_in_out_zc` and `calculate_in_out_lc`
still accept **inclusive cell indices**. They explicitly convert the upper
indices and emit a `FutureWarning` because the old estimates are not generally
equal to exact endpoint crossings. Use `inclusive_cell_bounds` only for such
legacy inputs:

```python
from sfc_crossings import Curve, inclusive_cell_bounds

curve = Curve.linear((3, 3))
assert curve.count(*inclusive_cell_bounds((2, 2), (3, 4))) == 4
```

The legacy `tools.ordering.ZCOrdering` encoder uses MSB `(x,y)` order; the shared
2D cost helper uses `(y,x)`. Their adapters preserve these conventions explicitly.
See the [migration notes](sfc_crossings_lib/README.md#existing-caller-migration).

## Repository layout

```text
SFC_Bound/
|-- sfc_crossings_lib/
|   |-- csrc/                  Standalone C11 core and CPython binding
|   |-- src/sfc_crossings/     Python API, plotting, references, provenance
|   |-- examples/             Verification and image-generation commands
|   `-- tests/                Python tests and standalone C harness
|-- sfc_layout_advisor/        Java layout advisor: core, Spark 4.1 adapter, Hudi/Iceberg/Delta ITs
|-- tools/                    Shared 2D/ND references, R-tree/Parquet/engine harnesses, and plotters
|-- scripts/                  One-command runners for macOS/Linux (run_unix.sh) and Windows (run_windows_devbox.ps1)
|-- exp_results/              Compact Git-synced JSON summaries and Go/No-Go VERDICT.md
|-- tests/                    Reference, bound, and caller-integration unit tests
|-- docs/                     Geometric/Parquet guides and curated illustrations
|-- examples/parquet_range_layout/
|                             Self-contained Parquet demo and compact fixtures
|-- parquet_layout_pilot/      Reproducible storage experiment source
|-- notebooks/                Retained exploratory and demonstration notebooks
|-- .github/workflows/        Automated CI test workflows
`-- requirements-dev.txt      Dependencies for all published Python test suites
```

For standalone C integration, start with
[`sfc_crossings.h`](sfc_crossings_lib/csrc/sfc_crossings.h). The core exposes
`sfc_create`, `sfc_count`, `sfc_count_many`, and `sfc_destroy`; only
`python_module.c` depends on CPython. The
[package README](sfc_crossings_lib/README.md) documents build files, checked
arithmetic, and error behavior.

## GitHub contents

This is a **source-focused repository**:

| Included | Kept local / ignored |
|---|---|
| C/Python/Java source, tests, scripts, notebooks | The entire `paper/` directory and local research-writing tooling |
| Documentation, two curated crossing images | Generated figure collections and gallery indexes |
| Compact deterministic test fixtures and `exp_results/` JSON/MD summaries | Raw/generated Parquet files, `C:\sfc_workspace\`, `artifacts/`, indexes, and databases |
| Build/dependency manifests and CI | Virtual environments, native binaries, caches, IDE settings, and `.env` files |
| Experiment runners and analysis code | Logs, raw traces, archived pilot runs, and generated result directories |
| Java advisor source, Maven POMs, and engine integration tests | Engine sources in `frameworks/` (from `sfc_layout_advisor/scripts/fetch_frameworks.sh`) and Maven `target/` output |

Put new generated artifacts under `artifacts/` or the pilot's `results/`;
both are ignored. Curated fixtures are intentional exceptions because tests
and documentation use them. Saved notebook outputs are historical examples,
not current validation reports.

Ignoring or untracking a file preserves its local copy. It does not erase
previously published Git history. Do not force-add manuscript files, secrets,
or machine-local results.

## Troubleshooting

| Symptom | Resolution |
|---|---|
| `sfc-crossings C extension is not installed` | Activate the intended environment and run `python -m pip install -e ./sfc_crossings_lib` from the root |
| Compiler or `__int128` errors on Windows MSVC | For `eval_devbox_suite.py`, no action needed (falls back automatically to exact pure-Python 2D counters). To compile the C extension on Windows, use LLVM/MinGW Clang or WSL |
| Spark / Hudi / Delta fails on Windows (`NativeIO` or path length) | Run via `scripts\run_windows_devbox.ps1`, which auto-installs `winutils.exe` + `hadoop.dll` and redirects temp/warehouse paths to short `C:\sfc_workspace\tmp` |
| Spark fails with `UnsupportedClassVersionError` or module access errors | Ensure `JAVA_HOME` points to **JDK 17 or JDK 21** (Spark 4.1 does not run on Java 8 or 11) |
| NYC TLC CDN download blocked by firewall/proxy | Re-run with `--offline` (uses a deterministic 18-column NYC hotspot fixture) or place `yellow_tripdata_2009-01.parquet` into `<workspace>/data/nyc/` |
| Missing Matplotlib | Install `-e "./sfc_crossings_lib[plot]"` |
| Plot exceeds `max_cells` | Use a smaller grid; counting large grids does not require plotting them |
| `StateLimitExceeded` | Increase an explicitly chosen cap if resources permit, or use a smaller diagnostic query; do not interpret the exception as a zero count |
| Pilot reports a stale native build | Reinstall after native edits so loaded code matches the recorded source fingerprint |
