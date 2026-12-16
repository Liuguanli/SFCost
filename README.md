<div align="center">

# SFCost

**Exact $O(p)$ Space-Filling Curve Costs, R-Tree & Parquet Access Bounds, and Lakehouse Layout Optimization**

[![Tests](https://github.com/Liuguanli/SFCost/actions/workflows/tests.yml/badge.svg)](https://github.com/Liuguanli/SFCost/actions/workflows/tests.yml)
![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![C11 Core](https://img.shields.io/badge/Core-C11%20(__int128)-00599C?logo=c&logoColor=white)
![Java 11+ | JDK 17/21](https://img.shields.io/badge/Java-11%2B%20%7C%20JDK%2017%2F21-ED8B00?logo=openjdk&logoColor=white)
![Maven 3.9+](https://img.shields.io/badge/Maven-3.9%2B-C71A36?logo=apachemaven&logoColor=white)<br>
![Spark 4.1 | Hudi · Iceberg · Delta](https://img.shields.io/badge/Lakehouse-Spark%204.1%20%7C%20Hudi%20%C2%B7%20Iceberg%20%C2%B7%20Delta-E25A1C?logo=apachespark&logoColor=white)
![Dimensions 2–6D](https://img.shields.io/badge/Dimensions-2--6D%20(64--bit%2Faxis)-0F766E)
![OS](https://img.shields.io/badge/OS-macOS%20%7C%20Linux%20%7C%20Windows-4B5563)
[![Agent Ready](https://img.shields.io/badge/AI%20Agent%20Ready-AGENTS.md-7C3AED)](AGENTS.md)

[**Highlights**](#at-a-glance) · [**How It Works**](#how-sfcost-works) · [**Key Results**](#key-experimental-results) · [**Architecture**](#architecture-why-three-languages) · [**Entrypoints**](#choose-your-entrypoint) · [**Quick Start**](#quick-start) · [**Benchmarks**](#reproducing-paper-experiments) · [**Docs**](#documentation-hub--repository-layout)

</div>

---

<a id="at-a-glance"></a>

<table>
  <tr>
    <td width="33%" valign="top">
      <b>⚡ Sub-Microsecond O(p) Core</b><br>
      <sub>Computes exact 2D Hilbert local cost via a single-scale closed-form 8-register walk in <b>1.1–5.0 µs</b> (<b>1.4–10.7× faster</b> than stack-array 2D quadtree state-DP [<b>4.0–10.7×</b> at <i>p</i>≥12], <b>6.8–23.4×</b> faster than hash state-DP, <b>1,240,000× faster</b> than Lawder–King enumeration at <i>p</i>=32, <b>843×</b> faster than Moore stepping, and practical up to <b>6D</b> via <b>&lt;0.009%</b> active-state sparsity).</sub>
    </td>
    <td width="33%" valign="top">
      <b>🛡️ Zero-I/O Certified Bounds</b><br>
      <sub>C-native <i>U</i><sub>π</sub>(<i>Q</i>; 𝓗) runs in <b>0.22–0.63 ms</b> with <b>0 violations across 351,360 R-tree searches</b> up to 62.2M records (<b>1.6–3.0×</b> mean slack vs. <b>96–691×</b> for RSR, <b>98.9%</b> SLA recall), while C <i>U</i><sub><i>t</i></sub>(<i>Q</i>; 𝓗) certifies unmaterialized &amp; cold-start 64-file Parquet scans in <b>0.25 ms</b> with <b>0 metadata I/Os</b> (<b>311× faster</b> than cold footers, <b>0%</b> SLA breaches).</sub>
    </td>
    <td width="34%" valign="top">
      <b>🚀 49%–93% Lakehouse Pruning</b><br>
      <sub>Cut-aware block boxes (<i>V</i><sub>ℓ</sub>, Boolean <i>V</i><sub>∪</sub>, incremental Δ𝓗, zero-rescan <i>N</i>→2<i>N</i> doubling) achieve <b>0% regret</b> across <b>1M–600M-row (SF1–SF100) Parquet</b> &amp; <b>all 12/12 16 MB (0% maintenance regret on 31/36 across 16–128 MB, 34/36 &lt;0.8%) Hudi, Iceberg, and Delta Lake</b> runs (<b>1.7–27.2×</b> cold DuckDB, <b>1.2–5.8×</b> Spark SQL, <b>1.1–3.9×</b> lower causal streaming RG I/O).</sub>
    </td>
  </tr>
</table>

## How `SFCost` Works

### 1. Position-Sensitive Node-Read Certificates in Packed R-Trees
<p align="center">
  <img src="docs/assets/rtree-sfc-method.png" width="100%" alt="SFCost in Packed R-Trees: Hilbert Rank-Space Packing, Localized Charging, and Position-Sweep Certificates">
</p>

### 2. Zero-Trial-Write Layout Advising & Pruning in Apache Hudi
<p align="center">
  <img src="docs/assets/hudi-sfc-method.png" width="100%" alt="SFCost in Apache Hudi: Two-Pass Layout Advising, Run Absorption, and Real Parquet Pruning">
</p>

<details>
<summary><b>View 2D Z-Order & 3D Hilbert Endpoint-Membership Crossing Primitives</b></summary>
<br>
<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/crossings-2d.png" width="96%" alt="2D Z-order crossings"><br>
      <sub><b>2D Z-Order (8×8, <code>YXYXYX</code>):</b> 4 endpoint crossings (outside-to-outside jumps unmarked)</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/crossings-3d.png" width="96%" alt="3D Hilbert crossings"><br>
      <sub><b>3D Hilbert (4×4×4):</b> 12 exact endpoint-membership crossings</sub>
    </td>
  </tr>
</table>
</details>

## Key Experimental Results

<p align="center">
  <img src="docs/assets/key-results-overview.png" width="100%" alt="SFCost Key Experimental Results: Speedup, R-Tree Bound Slack, and Lakehouse Byte Pruning">
</p>

<details open>
<summary><b>Full Benchmark Plots (C11 Counters, 10M R-Tree SLA, Cold Parquet, Hudi/Iceberg/Delta, SF1–SF100 Crossover & Dynamic Maintenance)</b></summary>
<br>
<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/eval_cost_speed.png" width="98%" alt="C O(p) Local-Cost Speed vs Run Enumeration and Moore"><br>
      <sub><b>C11 Cost Speed (<i>p</i>=8..32 & <i>d</i>=2..6):</b> Flat µs latency up to 1.24M× faster than enumeration</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/eval_rs_mechanisms.png" width="98%" alt="R-Tree Mechanisms: Ablation, 10M SLA Admit, and p=36 Empty-Cell Scaling"><br>
      <sub><b>Packed R-Tree Mechanisms:</b> 2.4–2.8× ablation slack (10M IND), 98.9% SLA recall, and Lemma 8 verified to <i>p</i>=36</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/eval_pq_multicol.png" width="98%" alt="14M NYC and 60M SF10 Cold Parquet Selection"><br>
      <sub><b>Cold Parquet Selection (14M NYC & 60M SF10):</b> 0% byte regret and ρ=0.999 cost tracking</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/eval_engines_bytecut.png" width="98%" alt="10M Hudi, Iceberg, and Delta Byte-Cut Layouts"><br>
      <sub><b>Hudi · Iceberg · Delta (16–128 MB RGs):</b> 0% maintenance regret on 12/12 16 MB (31/36 across 16–128 MB); Cold DuckDB & Spark SQL</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/eval_scale_dynamic.png" width="98%" alt="SF1-100 Scale Crossover and D1-D2 Dynamic Maintenance"><br>
      <sub><b>Scale Crossover &amp; Dynamic Maintenance:</b> Full-width 168.4M NYC (1.68× SQL) &amp; SF100 600M (2.23× SQL, 0% regret); 7%–74% lower causal stream I/O</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/eval_hudi_multidim.png" width="98%" alt="Hudi Q1-Q6 Archetypes, 4-Phase Shift, and d=1..6 Dilution"><br>
      <sub><b>Hudi Workloads & <i>d</i>=1..6 Scaling:</b> Boolean <i>V</i><sub>∪</sub> (0% regret), 6.8 ms shift rescore & <i>M</i><sup>1/<i>d</i></sup> dilution</sub>
    </td>
  </tr>
</table>
</details>

## Choose Your Entrypoint

| If you want to... | Go to | Quick Command / API |
|---|---|---|
| **Count exact SFC crossings / runs in Python** | [`sfc_crossings_lib/`](sfc_crossings_lib/README.md) | `pip install -e ./sfc_crossings_lib` → `Curve.hilbert(bits=16, dimensions=2).count(lo, hi)` |
| **Embed the zero-dependency C11 core** | [`sfc_crossings.h`](sfc_crossings_lib/csrc/sfc_crossings.h) | Compile `csrc/{wideint,bmc,hilbert_2d,hilbert_nd,sfc_crossings}.c` |
| **Recommend Hudi / Iceberg / Delta layouts** | [`sfc_layout_advisor/`](sfc_layout_advisor/README.md) | `SparkLayoutAdvisor.adviseTable(df, req, log)` (2 scans, zero trial writes) |
| **Reproduce paper benchmarks (`macOS/Linux/Win`)** | [`eval_devbox_suite.py`](docs/reproducing-experiments.md) | `./scripts/run_unix.sh smoke` or `.\scripts\run_windows_devbox.ps1 -Mode smoke` |
| **Use an AI coding agent on this repo** | [`AGENTS.md`](AGENTS.md) | Auto-loaded routing, invariants, and test commands |

## Architecture: Why Three Languages?

`SFCost` implements **one unified mathematical framework** across **three native runtimes**—not by accident, but so every target system runs at native speed with **zero cross-language serialization overhead**:

<p align="center">
  <img src="docs/assets/polyglot-architecture.png" width="100%" alt="Why SFCost Uses Three Languages: C11 for Storage Kernels, Python for Analytics & DuckDB, Java for Spark & JVM Lakehouses">
</p>

- **C11 (`sfc_crossings_lib/csrc/`) → Native Storage Engines & Spatial Indexes:** Exact $O(p)$ carry/mask automata and checked 416-bit integer arithmetic (`1.1–5.0 µs` 2D Hilbert, `1.4–10.7×` faster than 2D array-DP and `6.8–23.4×` faster than hash state-DP; `0.22–0.63 ms` zero-I/O certificates $U_\pi / U_t$, `311×` faster than cold 64-file Parquet footers) with zero runtime dependencies, ready to link directly into C/C++/Rust R-tree and B-tree kernels.
- **Python 3.9+ (`sfc_crossings` + `tools/`) → DuckDB, PyArrow & Data Science:** Binds the compiled C11 shared library via `ctypes` while exposing vectorized `count_many()` batches, direct Parquet footer inspection, cold OS-bypassed DuckDB SQL evaluation, and turnkey cross-OS benchmark suites.
- **Java 11/17 (`sfc_layout_advisor/`) → Production JVM Lakehouses (`Spark` · `Hudi` · `Iceberg` · `Delta`):** Because Apache Spark, Hudi 1.2, Iceberg 1.12, and Delta Lake 4.4 execute natively on the JVM, running the two-pass quantile sketch and block-box scorer ($V_\ell, V_\cup, \Delta\mathcal{H}$) directly inside Spark executors avoids Python/JNI bridge overhead and requires **zero engine source-code patches** (`advisor-core` also ships as a zero-dependency Java 11 CLI JAR).

## Requirements

| Component | Required Toolchain | Notes |
|---|---|---|
| **`sfc_crossings`** *(C11 + Python)* | **Python 3.9+**, C11 compiler with `unsigned __int128` (`clang` / `gcc`) | Zero runtime Python dependencies (`matplotlib` optional for `[plot]`); pure-Python 2D fallback on MSVC |
| **`advisor-core`** *(Java)* | **Java 11+**, **Maven 3.9+** | Pure Java layout advisor; no Spark/Hadoop dependency |
| **`advisor-spark` & Engine ITs** | **JDK 17 or 21** (`JAVA_HOME`), **Maven 3.9+** | Pulls Spark 4.1.3, Hudi 1.2.1, Iceberg 1.12.0, Delta 4.4.1 (`-Pit`) |
| **Paper Suite** *(`eval_devbox_suite.py`)* | Above + `numpy`, `pyarrow`, `duckdb`, `fsspec`, `matplotlib` | `smoke`: ≥8 GB RAM (~2 min); `full` (`TPC-H SF10` 60M + NYC 13.8M): **32–64 GB RAM**, ≥20 GB free disk |

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip && python -m pip install -e "./sfc_crossings_lib[plot]"
```

```python
from sfc_crossings import Curve

# Half-open grid box [lower, upper) on an 8x8 grid (0 <= lo <= hi <= 2**bits; do NOT add 1 to upper)
hc  = Curve.hilbert(bits=3, dimensions=2)
zc  = Curve.z_order(bits=(3, 3), axis_order=(1, 0))
bmc = Curve.bmc(bits=(3, 3), sequence="YXYXYX")

assert hc.count((2, 2), (4, 5)) == zc.count((2, 2), (4, 5)) == bmc.count((2, 2), (4, 5)) == 4
assert zc.count_many([((2, 2), (4, 5)), ((0, 0), (8, 8))]) == [4, 0]
```

> [!IMPORTANT]
> `count()` measures **endpoint-membership transitions** ($X$), where `2 * C_L = X + inside(start) + inside(end)`. Outside-to-outside jumps contribute `0` (use `boundary_intersections()` only for straight-segment diagnostics).

## Reproducing Paper Experiments

- **Native Windows (PowerShell — auto-provisions datasets, venv & Hadoop `winutils` in `C:\sfc_workspace`):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\scripts\run_windows_devbox.ps1 -Mode smoke
  powershell -ExecutionPolicy Bypass -File .\scripts\run_windows_devbox.ps1 -Mode full -GitPush
  ```
- **macOS / Linux (workspace in git-ignored `artifacts/devbox_workspace`):**
  ```bash
  ./scripts/run_unix.sh smoke
  ./scripts/run_unix.sh full
  ```

<details>
<summary><b>One-line OS prerequisite installers & test commands</b></summary>

- **Windows (WinGet):** `winget install -e --id Python.Python.3.11 && winget install -e --id Microsoft.OpenJDK.17 && winget install -e --id Apache.Maven`
- **macOS (Homebrew):** `xcode-select --install 2>/dev/null || true; brew install python openjdk@17 maven`
- **Ubuntu / Debian:** `sudo apt-get update && sudo apt-get install -y build-essential python3-venv python3-dev openjdk-17-jdk maven`
- **Run all unit test suites:**
  ```bash
  python -m pip install -r requirements-dev.txt
  python -B -m unittest discover -s sfc_crossings_lib/tests && python -B -m unittest discover -s tests
  (cd sfc_layout_advisor && mvn test)
  ```
</details>

## Documentation Hub & Repository Layout

| Guide | Topics Covered |
|---|---|
| [`docs/formal-proofs-and-operators.md`](docs/formal-proofs-and-operators.md) | Step-by-step expanded proofs (`Lemma 7`, `Lemma 8` ZC cut $C'_j$), summary-algebra operators ($V_\cup, V_\ell^{(d)}, \Delta\mathcal H, N{\to}2N, \mathcal H_{\mathrm{live}}$), and `WAIR`/`AutoLiquid` baseline specs |
| [`AGENTS.md`](AGENTS.md) | AI agent entrypoint routing, API invariants, and workspace rules |
| [`docs/usage-and-compatibility.md`](docs/usage-and-compatibility.md) | Curve axis/bit conventions, batching, `max_states`, 2D/3D plotting, and legacy callers |
| [`docs/reproducing-experiments.md`](docs/reproducing-experiments.md) | Cross-OS setup matrix, individual paper harnesses, artifact policy, and troubleshooting |
| [`sfc_crossings_lib/README.md`](sfc_crossings_lib/README.md) | Standalone C11 ABI (`sfc_crossings.h`), 416-bit arithmetic, and carry-family notes |
| [`sfc_layout_advisor/README.md`](sfc_layout_advisor/README.md) | Two-pass Spark/CLI advisor for Hudi, Iceberg, and Delta Lake |
| [`docs/geometric-crossings.md`](docs/geometric-crossings.md) · [`docs/parquet-range-layout.md`](docs/parquet-range-layout.md) | Mathematical derivations, Parquet read accounting, plus interactive [`2D`](docs/hilbert-patterns.html) & [`ND`](docs/hilbert-nd-crossings.html) HTML guides |

```text
SFCost/
├── AGENTS.md                 AI agent context, routing table, and API invariants
├── sfc_crossings_lib/        Standalone C11 core (csrc/) and Python package (sfc_crossings)
├── sfc_layout_advisor/       Java layout advisor (core, Spark 4.1 adapter, Hudi/Iceberg/Delta ITs)
├── tools/                    Turnkey benchmark suite (eval_devbox_suite.py), harnesses, and plotters
├── scripts/                  One-command runners & README visual generator
├── exp_results/              Git-tracked compact JSON summaries and 11-section VERDICT.md
├── docs/                     Proofs, API/benchmark guides, derivations, and interactive HTML visuals
├── examples/                 Self-contained Parquet min/max pruning mechanism demo
├── parquet_layout_pilot/     Controlled synthetic storage-layout pilot
├── notebooks/                Retained interactive exploration and prototype notebooks
└── tests/                    Unit tests for C11/Python counters, access bounds, and harnesses
```
