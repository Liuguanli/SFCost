# Synced Experiment Summaries (`exp_results/`)

This directory stores **compact, Git-tracked JSON/Markdown summaries** (`< 250 KB` total) produced by `tools.eval_devbox_suite` (e.g., on a Windows DevBox or Linux/macOS runner) so results can be verified in `VERDICT.md`, pushed via Git, and plotted locally without committing large Parquet datasets or raw logs.

- `VERDICT.md`: Human-readable Go/No-Go pass/gain scorecard generated after each run.
- `rtree_supplement.json`: Multi-fanout empty-query scaling ($B\in\{4,8,16\}$, up to $p=24$) and R-tree SLA admission comparison.
- `parquet_multicol.json`: Full-schema (`SF10` ~60M TPC-H / ~13.8M NYC) multi-column-pair Parquet layout selection, DuckDB SQL latency, rewrite break-even queries, and SFC-cost $\leftrightarrow$ physical-cost correlation vs. `SampleSort` / `LBMC` / `X`.
- `hudi_sfc_correlation.json`: Dedicated Apache Hudi verification of positive correlation between theoretical SFC costs (`Fine C_L`, `RG-scale C_L`, `Cert U_t`, `BlockBox V_10`, `Hudi Advisor V`) and real Hudi retained RGs, scanned MB, DuckDB scan latency, and native Spark-Hudi query latency.
- `engines_bytecut.json`: Native byte-cut Hudi, Iceberg, and Delta Lake layout evaluation (`16 MB` RGs, `10M` wide rows, $T\in\{1,4\}$) with SQL speedup and break-even counts.
