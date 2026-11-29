[← Back to Root README](../README.md) · [Reproducing Experiments](../docs/reproducing-experiments.md)

# Synced Experiment Summaries (`exp_results/`)

> [!NOTE]
> Only compact, human/agent-verifiable summaries (`< 250 KB` total) are tracked here so cross-machine runs (e.g., Windows DevBox $\to$ macOS plotting) stay lightweight. Raw Parquet datasets and temporary tables remain git-ignored.

| File | Contents |
|---|---|
| [`VERDICT.md`](VERDICT.md) | Human- and AI-readable Go/No-Go pass/gain scorecard generated after each run |
| `rtree_supplement.json` | Multi-fanout empty-query scaling ($B\in\{4,8,16\}$, up to $p=24$) and R-tree SLA admission vs. `TS96` / `RSR` |
| `parquet_multicol.json` | Full-schema (`TPC-H SF10` ~60M / `NYC` ~13.8M) 9-candidate Parquet selection, DuckDB SQL latency, break-even queries, and bound/correlation metrics vs. `SampleSort` / `LBMC` / `X` |
| `hudi_sfc_correlation.json` | Dedicated **Apache Hudi** verification of positive correlation between SFC costs (`Fine C_L`, `RG-scale C_L`, `Cert U_t`, `BlockBox V_10`, `Advisor V`) and real Hudi RGs, Wide/Narrow MB, DuckDB scan time, and native Spark-Hudi latency |
| `engines_bytecut.json` | Native byte-cut (`16 MB` RG, `10M` wide rows, $T\in\{1,4\}$) Hudi, Iceberg, and Delta Lake evaluation |
