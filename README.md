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

[**Highlights**](#at-a-glance) · [**How It Works**](#how-sfcost-works) · [**Key Results**](#key-experimental-results) · [**Entrypoints**](#choose-your-entrypoint) · [**Quick Start**](#quick-start) · [**Benchmarks**](#reproducing-paper-experiments) · [**Docs**](#documentation-hub--repository-layout)

</div>

---

<a id="at-a-glance"></a>

<table>
  <tr>
    <td width="33%" valign="top">
      <b>⚡ Sub-Microsecond O(p) Core</b><br>
      <sub>Computes exact 2D Hilbert local cost in <b>1.2–3.2 µs</b> (up to <b>1,240,000× faster</b> than Lawder–King run enumeration at <i>p</i>=32, and <b>401×–6,121×</b> faster on 4D cubes) in checked 416-bit C11 arithmetic.</sub>
    </td>
    <td width="33%" valign="top">
      <b>🛡️ Certified R-Tree I/O Bounds</b><br>
      <sub>Replaces position-blind full-line bounds with localized runs and exterior separators: <b>0 violations across 312,320 searches</b> on up to 62.2M spatial records (<b>1.6–3.1×</b> mean slack vs. <b>96–691×</b> for RSR).</sub>
    </td>
    <td width="34%" valign="top">
      <b>🚀 74%–95% Lakehouse Pruning</b><br>
      <sub>Two-pass Java/Spark advisor models row-group <i>run absorption</i> to rank 10M–60M-row <b>Parquet</b>, <b>Apache Hudi</b>, <b>Iceberg</b>, and <b>Delta Lake</b> layouts without trial writes—achieving <b>0% byte regret</b> and <b>3.3–10.5× faster SQL</b>.</sub>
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

## Choose Your Entrypoint

| If you want to... | Go to | Quick Command / API |
|---|---|---|
| **Count exact SFC crossings / runs in Python** | [`sfc_crossings_lib/`](sfc_crossings_lib/README.md) | `pip install -e ./sfc_crossings_lib` → `Curve.hilbert(bits=16, dimensions=2).count(lo, hi)` |
| **Embed the zero-dependency C11 core** | [`sfc_crossings.h`](sfc_crossings_lib/csrc/sfc_crossings.h) | Compile `csrc/{wideint,bmc,hilbert_2d,hilbert_nd,sfc_crossings}.c` |
| **Recommend Hudi / Iceberg / Delta layouts** | [`sfc_layout_advisor/`](sfc_layout_advisor/README.md) | `SparkLayoutAdvisor.adviseTable(df, req, log)` (2 scans, zero trial writes) |
| **Reproduce paper benchmarks (`macOS/Linux/Win`)** | [`eval_devbox_suite.py`](docs/reproducing-experiments.md) | `./scripts/run_unix.sh smoke` or `.\scripts\run_windows_devbox.ps1 -Mode smoke` |
| **Use an AI coding agent on this repo** | [`AGENTS.md`](AGENTS.md) | Auto-loaded routing, invariants, and test commands |

## Architecture

```mermaid
flowchart LR
  subgraph Core["Exact SFC Primitives (C11 + Python)"]
    C["sfc_crossings C11 Core<br/>Hilbert · Z-Order · BMC · Linear"]
  end
  subgraph Bounds["Analytical Bounds & Scoring"]
    B1["R-Tree Certificates U_π(Q; H)<br/>& All-Position Bounds"]
    B2["Parquet RG Certificate U_t<br/>& Cut-Aware Block Boxes V_ℓ"]
  end
  subgraph Systems["Storage & Lakehouse Targets"]
    S1["Packed R-Trees & DuckDB/Parquet"]
    S2["Spark 4.1 Layout Advisor<br/>Hudi 1.2 · Iceberg 1.12 · Delta 4.4"]
  end
  C --> B1 & B2
  B1 --> S1
  B2 --> S1 & S2
```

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
├── scripts/                  One-command runners: run_windows_devbox.ps1 & run_unix.sh
├── exp_results/              Git-tracked compact JSON summaries and Go/No-Go VERDICT.md
├── docs/                     API/benchmark guides, derivations, and interactive HTML illustrations
├── examples/                 Self-contained Parquet min/max pruning mechanism demo
├── parquet_layout_pilot/     Controlled synthetic storage-layout pilot
└── tests/                    Unit tests for 2D/ND references, access bounds, and harnesses
```
