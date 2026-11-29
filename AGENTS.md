# AGENTS.md — AI Agent & Developer Quick-Reference

> Auto-loaded context for AI coding and research agents (`GitHub Copilot CLI`, `Claude Code`, `Codex`, `Cursor`, etc.) exploring or operating on `Liuguanli/SFCost`.

## 1. Task-to-Entrypoint Routing

| Goal | Primary Entrypoint | Verification / Run Command |
|---|---|---|
| **Count exact SFC crossings / local runs in Python** | `sfc_crossings` (`sfc_crossings_lib/src/sfc_crossings/_api.py`) | `python -B -m unittest discover -s sfc_crossings_lib/tests` |
| **Embed standalone C11 counter (no Python)** | `sfc_crossings_lib/csrc/sfc_crossings.h` (`wideint.c`, `bmc.c`, `hilbert_2d.c`, `hilbert_nd.c`, `sfc_crossings.c`) | `python -B -m unittest discover -s sfc_crossings_lib/tests -p "test_c_*.py"` |
| **2D analytical local cost $C_L$ & exterior cuts $E_\pi$** | `tools/sfc_cost_2d.py`, `tools/parquet_retention_bound_poc.py` | `python -B -m unittest discover -s tests` |
| **Advise Apache Hudi / Iceberg / Delta Lake layouts** | `sfc_layout_advisor/` (`advisor-core` Java 11+, `advisor-spark` JDK 17/21 + Spark 4.1.3) | `(cd sfc_layout_advisor && mvn test)` or `mvn -Pit verify` |
| **Run cross-platform paper benchmarks (`smoke` / `full`)** | `tools/eval_devbox_suite.py`, `scripts/run_unix.sh`, `scripts/run_windows_devbox.ps1` | `./scripts/run_unix.sh smoke` or `.\scripts\run_windows_devbox.ps1 -Mode smoke` |

## 2. Critical API & Mathematical Invariants (Do Not Violate)

1. **Half-open grid boxes `[lower, upper)`:** Coordinates satisfy `0 <= lower[i] <= upper[i] <= 2**bits[i]`. **Never add `+1` to `upper`** unless converting legacy inclusive cell indices via `sfc_crossings.inclusive_cell_bounds`.
2. **Endpoint-membership crossings (`X`) vs. geometric hits:** `Curve.count()` and `Curve.count_many()` count adjacent curve steps where **exactly one endpoint lies inside the box** (an outside-to-outside jump contributes `0`). Only `X` satisfies the exact local-run identity:
   `2 * C_L = X + inside(first_cell) + inside(last_cell)`.
   Never substitute `Curve.boundary_intersections()` (the geometric diagnostic) into the `C_L` formula.
3. **Axis-order conventions:**
   - `Curve.z_order(bits)` defaults to `axis_order=(d-1, ..., 0)` (`x` in the lowest Morton bit, matching `tools.sfc_cost_2d.morton_key`). Pass `axis_order` explicitly when matching external encoders.
   - `Curve.linear(bits)` defaults to `axis_order=(0, ..., d-1)` (`x`-major).
   - `Curve.bmc(bits, sequence)` consumes `sequence` **MSB-first**.
   - `Curve.hilbert(bits, dimensions)` uses Skilling's convention with equal bits per axis.
4. **Java / Spark runtime:** `advisor-core` compiles on **Java 11+**. Spark 4.1.3 integration tests (`advisor-spark`, `it/hudi`, `it/iceberg`, `it/delta`) require **JDK 17 or JDK 21** (`JAVA_HOME` set) and **Maven 3.9+**.
5. **Windows C11 fallback:** Native MSVC (`cl.exe`) lacks `unsigned __int128`. Compile `sfc_crossings_lib` on Windows with WinLibs MinGW-w64 GCC or LLVM Clang; when unavailable, `tools/eval_devbox_suite.py` automatically falls back to exact pure-Python 2D counters.

## 3. Workspace & Git Hygiene

- Keep large generated datasets, virtualenvs, and temporary tables inside `artifacts/` (macOS/Linux) or `C:\sfc_workspace\` (Windows).
- **Never** force-add `.parquet`, `.csv`, `.npz`, `.log`, `artifacts/`, `C:\sfc_workspace\`, `frameworks/`, or Maven `target/` directories to Git.
- Only compact cross-platform benchmark summaries (`< 250 KB` JSONs and `VERDICT.md`) belong in `exp_results/`.

## 4. Documentation Map

- Root overview: [`README.md`](README.md)
- Detailed Python API, plotting & legacy callers: [`docs/usage-and-compatibility.md`](docs/usage-and-compatibility.md) and [`sfc_crossings_lib/README.md`](sfc_crossings_lib/README.md)
- Cross-OS benchmark guide & troubleshooting: [`docs/reproducing-experiments.md`](docs/reproducing-experiments.md)
- Java Lakehouse Advisor guide: [`sfc_layout_advisor/README.md`](sfc_layout_advisor/README.md)
- Crossing & Parquet pruning derivations: [`docs/geometric-crossings.md`](docs/geometric-crossings.md), [`docs/parquet-range-layout.md`](docs/parquet-range-layout.md)
