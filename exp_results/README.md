# Synced Experiment Summaries (`exp_results/`)

This directory stores **compact, Git-tracked JSON/Markdown summaries** (`< 250 KB` total) produced by `tools.eval_devbox_suite` (e.g., on a Windows DevBox or Linux/macOS runner) so results can be verified in `VERDICT.md`, pushed via Git, and plotted locally without committing large Parquet datasets or raw logs.

- `VERDICT.md`: Human-readable Go/No-Go pass/gain scorecard generated after each run.
- `rtree_supplement.json`: Multi-fanout empty-query scaling and R-tree SLA admission comparison.
- `parquet_multicol.json`: Full-schema multi-column-pair Parquet layout selection vs. `SampleSort` / `LBMC` / `X`.
- `engines_bytecut.json`: Native byte-cut Hudi, Iceberg, and Delta Lake layout evaluation.
