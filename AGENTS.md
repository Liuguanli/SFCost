# AGENTS.md — AI Agent & Developer Quick-Reference

> Auto-loaded context for AI coding and research agents (`GitHub Copilot CLI`, `Claude Code`, `Codex`, `Cursor`, etc.) exploring or operating on `Liuguanli/SFCost`.

## 1. Task-to-Entrypoint Routing

| Goal | Primary Entrypoint | Verification / Run Command |
|---|---|---|
| **Count exact SFC crossings / local runs in Python** | `sfc_crossings` (`sfc_crossings_lib/src/sfc_crossings/_api.py`) | `python -B -m unittest discover -s sfc_crossings_lib/tests` |
| **Embed standalone C11 counter (no Python)** | `sfc_crossings_lib/csrc/sfc_crossings.h` (`wideint.c`, `bmc.c`, `hilbert_2d.c`, `hilbert_nd.c`, `sfc_crossings.c`) | `python -B -m unittest discover -s sfc_crossings_lib/tests -p "test_native.py"` |
| **2D analytical local cost $C_L$ & exterior cuts $E_\pi$** | `tools/sfc_cost_2d.py`, `tools/parquet_retention_bound_poc.py` | `python -B -m unittest discover -s tests` |
| **Advise Apache Hudi / Iceberg / Delta Lake layouts** | `sfc_layout_advisor/` (`advisor-core` Java 11+, `advisor-spark` JDK 17/21 + Spark 4.1.3) | `(cd sfc_layout_advisor && mvn test)` or `mvn -Pit verify` |
| **Run cross-platform paper benchmarks (`smoke` / `full`)** | `tools/eval_devbox_suite.py`, `scripts/run_unix.sh`, `scripts/run_windows_devbox.ps1` | `./scripts/run_unix.sh smoke` or `.\scripts\run_windows_devbox.ps1 -Mode smoke` |
| **Regenerate paper & README benchmark visuals** | `tools/plot_eval_devbox.py`, `scripts/generate_readme_visuals.py` | `python -B tools/plot_eval_devbox.py` and `python -B scripts/generate_readme_visuals.py` |

## 1B. Native Windows DevBox Agent Runbook (`C:\sfc_workspace`)

When asked to run or update the full PVLDB benchmark suite on a Windows machine (`PowerShell`, 64 GB RAM, JDK 17+, Maven, WinLibs GCC/Clang):

1. **Pull latest code & run 2-minute smoke sanity check (isolated in `C:\sfc_workspace\smoke_results`, never overwrites `exp_results/`):**
   ```powershell
   git pull origin main
   powershell -ExecutionPolicy Bypass -File .\scripts\run_windows_devbox.ps1 -Mode smoke
   ```
2. **Run all full-scale benchmarks (keep valid existing files such as `hardware_env.json` & `cost_speed_windows.json`, re-run fixed stages, and execute all new expansion modules):**
   - **Option A — Run everything in one unattended command and auto-push `exp_results/`:**
     ```powershell
     powershell -ExecutionPolicy Bypass -File .\scripts\run_windows_devbox.ps1 -Mode full -GitPush
     ```
   - **Option B — Run in 2 resumable batches (recommended for progress inspection):**
     ```powershell
     # Batch 1: All 5 Reviewer Bug Fixes (C <0.3ms U_pi(Q;H) + Moore [30] + d=2..6,
     #          Virtual Lemma 8 up to p=36 & B<=256 + 10M NYC/SLA + H_Local_Uniform,
     #          Lemma 9 NULL/NaN + Page Index, Cold NTFS-evicted Parquet 60/25/15 weights,
     #          Symmetric Spark SQL on Hudi/Iceberg/Delta + 16/64/128 MB RGs)
     powershell -ExecutionPolicy Bypass -File .\scripts\run_windows_devbox.ps1 -Mode full -Batch 1

     # Batch 2 & 3: Scale-Up Crossover (SF=1..100 & NYC 1M..168.4M + Incremental Delta-H),
     #              Hudi Q1-Q6 Archetypes (incl. OR V_union & column_stats) + 4-Phase Shift,
     #              Dynamic Maintenance (D1 50-batch, D2 N->2N doubling, D3 Delete Vectors),
     #              and d=1..4 Multi-Dim Lakehouse Clustering + LBMC Uneven BMC
     powershell -ExecutionPolicy Bypass -File .\scripts\run_windows_devbox.ps1 -Mode full -Batch 2
     ```
   - **Re-run a single stage or resume interrupted work without repeating completed stages:**
     ```powershell
     # Resume skipping any stage whose JSON is already in .\exp_results\:
     powershell -ExecutionPolicy Bypass -File .\scripts\run_windows_devbox.ps1 -Mode full -PreserveExisting

     # Or target specific stage(s) from:
     #   c_cert_dims, rtree, parquet_ablations, parquet_multicol,
     #   engines, engines_rg_sweep, hudi_workloads, scale_dynamic,
     #   r2_proofs_str, r2_bmc_sla, accept_upgrades
     powershell -ExecutionPolicy Bypass -File .\scripts\run_windows_devbox.ps1 -Mode full -Only "c_cert_dims,rtree,parquet_ablations"
     ```
   - **Tip for Windows OS Standby Cache Purge:** Running PowerShell **As Administrator** additionally enables global `NtSetSystemInformation(MemoryPurgeStandbyList)` alongside per-file `FILE_FLAG_NO_BUFFERING` NTFS cache eviction.
3. **Commit & push compact summaries (`exp_results/*.json` + `exp_results/VERDICT.md`):**
   ```powershell
   git status -s exp_results
   git add exp_results
   git commit -m "Update full Windows DevBox PVLDB evaluation results"
   git push origin main
   ```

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
- Only compact cross-platform benchmark summaries (`< 250 KB` per JSON file and `VERDICT.md`) belong in `exp_results/`.

## 4. Documentation Map

- Root overview & polyglot architecture: [`README.md`](README.md)
- Expanded formal proofs (`Lemma 7`, `Lemma 8`), summary algebra & baseline specs: [`docs/formal-proofs-and-operators.md`](docs/formal-proofs-and-operators.md)
- Synced experiment result inventory: [`exp_results/README.md`](exp_results/README.md)
- Detailed Python API, plotting & legacy callers: [`docs/usage-and-compatibility.md`](docs/usage-and-compatibility.md) and [`sfc_crossings_lib/README.md`](sfc_crossings_lib/README.md)
- Cross-OS benchmark guide & troubleshooting: [`docs/reproducing-experiments.md`](docs/reproducing-experiments.md)
- Java Lakehouse Advisor guide: [`sfc_layout_advisor/README.md`](sfc_layout_advisor/README.md)
- Crossing & Parquet pruning derivations: [`docs/geometric-crossings.md`](docs/geometric-crossings.md), [`docs/parquet-range-layout.md`](docs/parquet-range-layout.md)
