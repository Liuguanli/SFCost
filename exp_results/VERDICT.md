# Experiment Gain & Sanity Verdict

- Host OS: `Darwin 25.5.0 (arm64)`
- Cost Backend: `native-c`
**OVERALL VERDICT: READY TO PUSH TO GIT (ALL KEY GAINS VERIFIED)**


## 1. Packed R-Tree SLA Admission & Multi-Fanout Empty Queries
- **PASS** -- HC: U_hist 0% violations, mean slack 1.923x, SLA recall 67.82% (0% false admission) vs TS96 10.0% false admissions & RSR 0.0% recall
- **PASS** -- ZC: U_hist 0% violations, mean slack 1.98x, SLA recall 68.97% (0% false admission) vs TS96 11.11% false admissions & RSR 0.0% recall
- **PASS** -- B=8 empty-cell A/log_B(n) grows from 1.875 (p=8) to 5.062 (p=16)

## 2. Full-Schema Multi-Column Parquet Selection + SQL Speedup & Break-Even (E2 + E5)
- **PASS** -- TPCH (120,000 rows, 16 cols): Score_10 picked `ship_receipt:LINEAR` (wide-byte regret 0.0%, SQL speedup 1.85x vs INGEST, break-even 198 queries, advise 50.8 ms) | SampleSort-0.25% max regret 3.93% | SampleSort-1% mean/max 0.39%/3.93% (2.5 ms) | SampleSort-5% (5.3 ms) | Crossings X regret 1206.51%
- **PASS** -- NYC (120,000 rows, 18 cols): Score_10 picked `pickup_lonlat:LINEAR` (wide-byte regret 0.0%, SQL speedup 1.61x vs INGEST, break-even 181 queries, advise 44.0 ms) | SampleSort-0.25% max regret 21.85% | SampleSort-1% mean/max 0.0%/0.0% (2.5 ms) | SampleSort-5% (5.3 ms) | Crossings X regret 205.28%

## 3. Positive Correlation: SFC Cost Hierarchy vs Real Parquet & Apache Hudi Layouts (E6)
- **PASS** -- Parquet TPCH: 0 bound violations (1,080 pairs); 2D per-query Spearman rho vs Wide-MB on `ship_receipt:HILBERT`: Fine C_L=0.6348, Cert U_t=0.7066, V_10=0.9661; 9-candidate ranking rho vs RGs: U_t=0.9483, V_10=0.9483
- **PASS** -- Parquet NYC: 0 bound violations (1,080 pairs); 2D per-query Spearman rho vs Wide-MB on `pickup_lonlat:HILBERT`: Fine C_L=0.3124, Cert U_t=0.8329, V_10=0.9874; 9-candidate ranking rho vs RGs: U_t=0.9832, V_10=0.9662
- **PASS** -- Apache Hudi NYC (`hudi.clustering.hilbert_T4`): per-query Spearman rho vs Real Hudi Wide-MB: Fine C_L=0.7359, RG-scale C_L=0.5106, Cert U_t=0.8258, Hudi Advisor V=0.9775 (vs Native Spark-Hudi latency rho=0.5089); pooled (query x 6 Hudi SFC layouts) rho: U_t=0.7793, Advisor V=0.9885; cross-Hudi-layout rho vs Wide-MB=1.0
- **PASS** -- Apache Hudi TPCH (`hudi.clustering.hilbert_T4`): per-query Spearman rho vs Real Hudi Wide-MB: Fine C_L=0.9065, RG-scale C_L=0.367, Cert U_t=0.8457, Hudi Advisor V=0.9835 (vs Native Spark-Hudi latency rho=0.0075); pooled (query x 6 Hudi SFC layouts) rho: U_t=0.7692, Advisor V=0.9802; cross-Hudi-layout rho vs Wide-MB=0.8857

## 4. Native Byte-Cut Lakehouse Engines + SQL Speedup, Break-Even & Correlation (RG target = 256 KB)
- **PASS** -- hudi/nyc (T=4): picked `hudi.clustering.hilbert`, wide scan 29.25 MB (-92.1% vs as-is, 0.0% byte regret, |V-A|/A=0.88%, SQL speedup 1.81x, break-even 956 queries, per-query V-vs-MB rho=0.9775)
- **PASS** -- hudi/tpch (T=4): picked `hudi.clustering.linear`, wide scan 13.9 MB (-94.9% vs as-is, 0.0% byte regret, |V-A|/A=1.18%, SQL speedup 1.68x, break-even 908 queries, per-query V-vs-MB rho=0.9571)
- **PASS** -- iceberg/nyc (T=4): picked `iceberg.rewrite.hilbert`, wide scan 31.27 MB (-90.5% vs as-is, 0.0% byte regret, |V-A|/A=3.63%, SQL speedup 1.38x, break-even 1497 queries, per-query V-vs-MB rho=0.9758)
- **PASS** -- iceberg/tpch (T=4): picked `iceberg.rewrite.sort.linear`, wide scan 11.1 MB (-95.3% vs as-is, 0.0% byte regret, |V-A|/A=2.69%, SQL speedup 1.3x, break-even 1076 queries, per-query V-vs-MB rho=0.9425)
- **PASS** -- delta/nyc (T=4): picked `delta.liquid.hilbert.sorted`, wide scan 35.68 MB (-91.2% vs as-is, 0.0% byte regret, |V-A|/A=3.95%, SQL speedup 1.17x, break-even 11554 queries, per-query V-vs-MB rho=0.9708)
- **PASS** -- delta/tpch (T=4): picked `delta.optimize.zorder.sorted`, wide scan 16.28 MB (-95.2% vs as-is, 0.0% byte regret, |V-A|/A=0.73%, SQL speedup 1.3x, break-even 4363 queries, per-query V-vs-MB rho=0.9333)
- **Cross-Engine Correlation (NYC, 15 layouts)** -- Advisor V vs Wide-MB Spearman rho=0.8607, V vs Real SQL-Sec Spearman rho=0.3498
- **Cross-Engine Correlation (TPCH, 15 layouts)** -- Advisor V vs Wide-MB Spearman rho=0.8597, V vs Real SQL-Sec Spearman rho=0.5031

