# SFCost

**Exact space-filling-curve crossings and layout optimization for R-trees, Parquet, and Lakehouses.**

[![Tests](https://github.com/Liuguanli/SFCost/actions/workflows/tests.yml/badge.svg)](https://github.com/Liuguanli/SFCost/actions/workflows/tests.yml)
![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB)
![C11 (__int128)](https://img.shields.io/badge/Core-C11%20(__int128)-00599C)
![Java 11+ | JDK 17/21](https://img.shields.io/badge/Java-11%2B%20%7C%20JDK%2017%2F21%20(Spark)-ED8B00)
![Maven 3.9+](https://img.shields.io/badge/Maven-3.9%2B-C71A36)
![Spark 4.1 | Hudi · Iceberg · Delta](https://img.shields.io/badge/Lakehouse-Spark%204.1%20%7C%20Hudi%20%C2%B7%20Iceberg%20%C2%B7%20Delta-E25A1C)
![2 to 6 dimensions](https://img.shields.io/badge/Dimensions-2--6-0F766E)
![OS: macOS · Linux · Windows](https://img.shields.io/badge/OS-macOS%20%7C%20Linux%20%7C%20Windows-4B5563)

`SFCost` computes exact $O(p)$ endpoint-membership crossings and local run counts for Hilbert, Z-order, Linear, and Bit-Merging Curves (2–6D, up to 64 bits/axis in checked 416-bit C11 arithmetic), together with certified R-tree/Parquet access bounds and an engine-neutral Java layout advisor for **Apache Hudi**, **Apache Iceberg**, and **Delta Lake**.

<p align="center">
  <img src="docs/assets/crossings-2d.png" width="49%" alt="2D Z-order: four endpoint-membership crossings of a finite rectangle">
  <img src="docs/assets/crossings-3d.png" width="49%" alt="3D Hilbert: twelve endpoint-membership crossings of a finite box">
</p>

## Requirements

| Module / Workload | Toolchain & Versions | Notes |
|---|---|---|
| **`sfc_crossings`** *(C11 + Python)* | **Python 3.9+**, GCC/Clang C11 compiler with `unsigned __int128` | Zero runtime Python dependencies (`matplotlib` optional for `[plot]`). Pure-Python 2D fallback included when MSVC lacks `__int128` |
| **`advisor-core`** *(Java library)* | **Java 11+**, **Maven 3.9+** | Standalone layout advisor (`sfc_layout_advisor/advisor-core`); no Spark dependency |
| **`advisor-spark` & Engine ITs** | **JDK 17 or 21** (`JAVA_HOME` set), **Maven 3.9+** | Pulls **Spark 4.1.3**, **Hudi 1.2.1**, **Iceberg 1.12.0**, **Delta Lake 4.4.1** (`-Pit`). Auto-provisions Hadoop `winutils.exe` on Windows |
| **Full Paper Suite** *(`eval_devbox_suite.py`)* | Above + `numpy`, `pyarrow`, `duckdb`, `fsspec`, `matplotlib` | `smoke`: >=8 GB RAM, <2 GB disk (~2 min); `full` (`TPC-H SF10` ~60M + NYC ~13.8M): **32–64 GB RAM**, >=20 GB free disk |

## Quick Start (`sfc_crossings`)

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e "./sfc_crossings_lib[plot]"   # omit [plot] for count-only install
```

```python
from sfc_crossings import Curve

# Half-open grid box [lower, upper) on an 8x8 grid (0 <= lo <= hi <= 2**bits; do NOT add 1 to upper)
hc  = Curve.hilbert(bits=3, dimensions=2)
zc  = Curve.z_order(bits=(3, 3), axis_order=(1, 0))
bmc = Curve.bmc(bits=(3, 3), sequence="YXYXYX")
lex = Curve.linear(bits=(3, 3), axis_order=(0, 1))

assert hc.count((2, 2), (4, 5)) == zc.count((2, 2), (4, 5)) == bmc.count((2, 2), (4, 5)) == 4
assert zc.count_many([((2, 2), (4, 5)), ((0, 0), (8, 8))]) == [4, 0]
```

- **Counting contract:** `count()` counts adjacent cell pairs with **one endpoint inside and one outside** (`2 * C_L = X + inside(start) + inside(end)`). Outside-to-outside passages contribute `0` (call `boundary_intersections()` only for the geometric diagnostic).

## Reproducing Paper Experiments (macOS / Linux / Windows)

Prerequisites: **Python 3.9+**, **JDK 17** (`JAVA_HOME` set), and **Maven 3.9+** (install commands and platform details in [`docs/reproducing-experiments.md`](docs/reproducing-experiments.md)).

- **Native Windows (PowerShell — stores datasets, venv, and temp files in `C:\sfc_workspace`):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\scripts\run_windows_devbox.ps1 -Mode smoke
  powershell -ExecutionPolicy Bypass -File .\scripts\run_windows_devbox.ps1 -Mode full -GitPush
  ```
- **macOS / Linux (stores workspace files in git-ignored `artifacts/devbox_workspace`):**
  ```bash
  ./scripts/run_unix.sh smoke
  ./scripts/run_unix.sh full
  ```

Check `exp_results/VERDICT.md` for `PASS` across all benchmarks, and commit **only** `exp_results/` (`< 250 KB`).

## Documentation & Guides

- **Python / C API, plotting & legacy adapters:** [`docs/usage-and-compatibility.md`](docs/usage-and-compatibility.md) · [`sfc_crossings_lib/README.md`](sfc_crossings_lib/README.md)
- **Cross-OS experiment reproduction & troubleshooting:** [`docs/reproducing-experiments.md`](docs/reproducing-experiments.md)
- **Java Lakehouse Layout Advisor (Hudi, Iceberg, Delta):** [`sfc_layout_advisor/README.md`](sfc_layout_advisor/README.md)
- **Theory & storage measurement notes:** [`docs/geometric-crossings.md`](docs/geometric-crossings.md) · [`docs/parquet-range-layout.md`](docs/parquet-range-layout.md) · [`docs/hilbert-patterns.html`](docs/hilbert-patterns.html) · [`docs/hilbert-nd-crossings.html`](docs/hilbert-nd-crossings.html)

## Verification & Repository Layout

```bash
python -m pip install -r requirements-dev.txt
python -B -m unittest discover -s sfc_crossings_lib/tests
python -B -m unittest discover -s tests
(cd sfc_layout_advisor && mvn test)
```

```text
SFCost/
|-- sfc_crossings_lib/        Standalone C11 core (csrc/) and Python package (sfc_crossings)
|-- sfc_layout_advisor/       Java layout advisor (core, Spark 4.1 adapter, Hudi/Iceberg/Delta ITs)
|-- tools/                    Evaluation suite (eval_devbox_suite.py), paper harnesses, and plotters
|-- scripts/                  Turnkey runners: run_windows_devbox.ps1 (Windows) and run_unix.sh (Unix)
|-- exp_results/              Git-tracked compact JSON summaries and Go/No-Go VERDICT.md
|-- docs/                     API/experiment guides, derivations, and interactive HTML illustrations
|-- examples/                 Self-contained Parquet range-pruning mechanism demo
|-- parquet_layout_pilot/     Controlled synthetic storage-layout pilot
`-- tests/                    Unit tests for 2D/ND references, access bounds, and harnesses
```
