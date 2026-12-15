[← Back to Root README](../README.md) · [AI Agent Guide (`AGENTS.md`)](../AGENTS.md) · [Synced Results (`exp_results/`)](../exp_results/README.md)

# Reproducing Paper Experiments, Platform Notes, and Troubleshooting

This guide documents cross-platform setup (`macOS`, `Linux`, and `Native Windows`),
individual benchmark harnesses, Git artifact hygiene, and troubleshooting.

## Cross-Platform Setup Matrix

| OS | C/Python Counters | Lakehouse Engines (`Spark 4.1.3` + `Hudi 1.2.1` / `Iceberg 1.12.0` / `Delta 4.4.1`) | Default Workspace |
|---|---|---|---|
| **macOS** | Xcode Command Line Tools (`clang` supports `unsigned __int128`) | `brew install openjdk@17 maven` and export `JAVA_HOME` to JDK 17 | `artifacts/devbox_workspace/` (git-ignored) |
| **Linux** | `gcc` or `clang` (`build-essential`, `python3-dev`) | `openjdk-17-jdk` and `maven` (`>= 3.9`) | `artifacts/devbox_workspace/` (git-ignored) |
| **Native Windows** *(no WSL required)* | Pure-Python exact 2D fallback works out of the box; install WinLibs MinGW-w64 GCC (`BrechtSanders.WinLibs.POSIX.UCRT`) or LLVM Clang for native C11 `__int128` speed benchmarks | JDK 17 + Maven + Hadoop `winutils.exe` & `hadoop.dll` (auto-downloaded by `scripts\run_windows_devbox.ps1`); uses short `C:\sfc_workspace\tmp` for Windows `MAX_PATH` safety | `C:\sfc_workspace\` |

## Step-by-Step Execution

### 1. Run the 2-minute `smoke` verification first
- **macOS / Linux:**
  ```bash
  ./scripts/run_unix.sh smoke
  ```
- **Native Windows (PowerShell):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\scripts\run_windows_devbox.ps1 -Mode smoke
  ```
Confirm `exp_results/VERDICT.md` reports `OVERALL VERDICT: READY TO PUSH TO GIT (ALL KEY GAINS VERIFIED)`.

### 2. Run the `full` benchmark suite
- **macOS / Linux:**
  ```bash
  ./scripts/run_unix.sh full
  ```
- **Native Windows DevBox:**
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\scripts\run_windows_devbox.ps1 -Mode full -GitPush
  ```
  `full` mode automatically generates `TPC-H SF10` (~60M rows, 16 columns) via DuckDB, downloads `NYC Taxi` (~13.8M rows, 18 columns) from the official TLC CDN, runs R-tree SLA admission & multi-fanout ($B\in\{4,8,16\}, p\le 24$) empty-query checks, evaluates 9-candidate full-schema Parquet selection + DuckDB SQL latency/break-even vs. `SampleSort`, runs 10M-row byte-cut (`16 MB` RG, $T\in\{1,4\}$) Hudi/Iceberg/Delta Lake benchmarks, and verifies SFC-cost positive correlations on Apache Hudi.

  Useful flags on `python -B -m tools.eval_devbox_suite run` (and `scripts\run_windows_devbox.ps1`):
  - `--batch {1,2,3,all}` (`-Batch` in PowerShell): run Batch 1 (all 5 foundation fixes: C `<0.3 ms` $U_\pi(Q;\mathcal H)$ + Moore [30] + $d=2..6$, virtual `Lemma 8` up to $p=36, B\le 256$ + `10M` SLA/NYC, `NULL/NaN` & `Page Index` ablations, OS-cache-evicted Cold DuckDB I/O with fair `60/25/15` 3-pair weights, and symmetric native Spark SQL + `16/64/128 MB` RGs across Hudi/Iceberg/Delta) or Batch 2/3 (`SF=1..100` & NYC `1M..168.4M` incremental $\Delta\mathcal H$ crossover, Hudi `Q1–Q6` query archetypes + `V_∪` OR + 4-phase workload shift, `D1–D3` streaming/doubling/delete-vector maintenance, and $d=1..4$ clustering + uneven BMC).
  - `--only <stages>` (`-Only` in PowerShell): run specific comma-separated stages from `c_cert_dims,rtree,parquet_ablations,parquet_multicol,engines,engines_rg_sweep,hudi_workloads,scale_dynamic,r2_proofs_str,r2_bmc_sla,accept_upgrades`.
  - `--preserve-existing` (`-PreserveExisting` in PowerShell): skip stages whose output JSON already exists in `exp_results/`.
  - `--rg-mb-list 64,128` (`-RgMbList` in PowerShell): production Parquet RG targets for `engines_rg_sweep`.
  - `--s3-endpoint <host:port>` (`-S3Endpoint` in PowerShell): benchmark cold S3/MinIO HTTP range-GET I/O alongside local NVMe cold I/O.
  - `--skip-engines` (or `-SkipEngines` in PowerShell): run only Python/C/DuckDB experiments without Spark/Maven.
  - `--engines hudi,iceberg,delta`: run a subset of Lakehouse engines.
  - `--tpch-sf <float>` / `--nyc-rows <int>` / `--engine-rows <int>`: customize dataset scales.
  - `--offline`: synthesize an 18-column NYC hotspot fixture when running without internet access.

## Individual Harnesses and Storage Demos

| Script / Directory | Purpose |
|---|---|
| `tools/eval_devbox_suite.py` | Turnkey cross-platform orchestrator (`--batch 1/2/3/all`, `--only`, `--preserve-existing`) producing `exp_results/*.json` and `exp_results/VERDICT.md` |
| `tools/eval_c_cert_and_dims.py` | Native C `<0.3 ms` $U_\pi(Q;\mathcal H)$ certificate, Doug Moore [30] box-extremes (`tools/csrc/cert_and_moore.c`), and $d=2..6$ counter selectivity sweep |
| `tools/eval_rtree_upgrades.py` | Exact $O(pH)$ virtual `Lemma 8` up to $p=36$ ($B\in\{4,16,64,102,256\}$), `10M` SLA admission with fair `H_Local_Uniform`, and `10M` NYC packed R-tree metrics |
| `tools/eval_parquet_ablations.py` | Lemma 9 `NULL/NaN` ($z>0$) soundness & Parquet `Page Index` (`1,024`-row pages) sub-RG skipping ablation |
| `tools/eval_hudi_workloads.py` | Apache Hudi `Q1–Q6` query archetypes (incl. disjunctive `V_∪`), native Spark Hudi `column_stats` (`HudiArchetypesExperiment.java`), and 4-phase workload shift |
| `tools/eval_scale_and_dynamic.py` | `SF=1..100` & NYC `1M..168.4M` incremental $\Delta\mathcal H$ crossover, `D1–D3` dynamic maintenance ($N\to 2N$ doubling, delete vectors), and $d=1..4$ clustering + uneven BMC |
| `tools/eval_r2_proofs_and_str.py` | Machine-checked `Lemma 7` 5-class bound, `Lemma 8` exact ZC cut formula $C'_j$, `1M` `STR` [24] vs. `HC`/`ZC` packed R-tree comparison, and $T\in\{1,4,8,16\}$ cold file skipping |
| `tools/eval_r2_bmc_pool_and_sla.py` | **60-candidate** multi-column uneven-LBMC pool (`<=0.014%` regret), `10M` `c × H-Unif / TS96` safety-multiplier calibration, and `0.33 ms` C-native lakehouse $U_t(Q;\mathcal H)$ online admission |
| `tools/eval_india_rtree.py` | Real India OpenStreetMap (`IND`, Geofabrik PBF) `10M` & `62.2M` packed R-tree benchmark (`Table 5`, `Figure 8` sweep, `Figure 9` sensitivity, `Figure 10a` ablation, and `62.2M` `ℓ=11` blind shuffle) |
| `tools/eval_accept_upgrades.py` | Pre-materialization & cold-start C-native $U_t(Q;\mathcal H)$ certification (vs. cold 64-file footers & `32 KB` warm RG cache) and C11 `Lean 2D Array-DP` / `Hash State-DP` vs. `Algorithm 1` (`p=8..32`) |
| `tools/plot_eval_devbox.py` | Publication-grade vector PDF & README PNG plotter (`eval_*.{pdf,png}`) with programmatic zero-overlap legend & tick assertions |
| `scripts/generate_readme_visuals.py` | Generates `docs/assets/{polyglot-architecture,rtree-sfc-method,hudi-sfc-method,key-results-overview}.png` directly from `exp_results/*.json` |
| `tools/os_cache.py` | Cross-platform OS page/standby cache eviction (Win32 `FILE_FLAG_NO_BUFFERING` + `NtSetSystemInformation`, Linux `POSIX_FADV_DONTNEED`, macOS `F_NOCACHE`, S3/MinIO) |
| `tools/eval_cost_speed.py` | Single-threaded C local-cost microbenchmark vs. quadtree/octree run enumeration (`tools/csrc/run_enum.c`) |
| `tools/eval_rankspace_bounds.py` | Packed R-tree node-read traversal and certificate/all-position bound evaluation (`tools/plot_eval_rankspace.py`) |
| `tools/eval_parquet_layouts.py` | Parquet file/RG/page pruning and DuckDB `TraceFS` byte-read harness (`tools/plot_eval_parquet.py`, `tools/eval_parquet_regimes.py`, `tools/eval_parquet_levels.py`) |
| `tools/eval_engines.py` | Controlled row-count Spark/Hudi/Iceberg/Delta harness |
| [`examples/parquet_range_layout/`](../examples/parquet_range_layout/README.md) | Self-contained Parquet min/max pruning mechanism demo |
| [`parquet_layout_pilot/`](../parquet_layout_pilot/README.md) | Controlled synthetic Parquet layout-estimation pilot |

## Repository Tracking Policy

Keep large data and build outputs out of Git:

| Tracked in Git | Ignored / Local Only |
|---|---|
| C, Python, and Java sources, unit tests, runner scripts, and CI workflows | Raw/generated `.parquet`, `.csv`, `.npz`, `.duckdb` files, `C:\sfc_workspace\`, and `artifacts/` |
| Compact result summaries in `exp_results/` (`VERDICT.md` + `< 250 KB` per JSON file) and small deterministic test fixtures | Virtual environments (`.venv/`), compiled C/Java binaries (`*.so`, `*.dll`, `*.pyd`, `target/`), and raw `.log` files |
| Documentation (`docs/`), package READMEs, and curated 2D/3D crossing illustrations | Local `paper/` symlink, research-writing skills, and third-party `frameworks/` checkouts |

## Troubleshooting

| Symptom | Resolution |
|---|---|
| `sfc-crossings C extension is not installed` | Activate your virtualenv and run `python -m pip install -e ./sfc_crossings_lib` from the repo root |
| Compiler or `__int128` errors on Windows MSVC | `eval_devbox_suite.py` automatically falls back to exact pure-Python 2D counters. For native C compilation on Windows, install WinLibs MinGW-w64 GCC or LLVM Clang |
| Spark / Hudi / Delta fails on Windows (`NativeIO` or `MAX_PATH`) | Launch via `scripts\run_windows_devbox.ps1`, which installs `winutils.exe` + `hadoop.dll` and points temp/warehouse paths to `C:\sfc_workspace\tmp` |
| Spark fails with `UnsupportedClassVersionError` or module errors | Point `JAVA_HOME` to **JDK 17 or JDK 21** (Spark 4.1 does not support Java 8 or 11) |
| NYC TLC CDN download blocked by proxy/firewall | Pass `--offline` or copy `yellow_tripdata_2009-01.parquet` into `<workspace>/data/nyc/` |
| `StateLimitExceeded` in high-dimensional Hilbert | Raise an explicit `max_states` cap if memory permits; never treat the exception as a zero count |
