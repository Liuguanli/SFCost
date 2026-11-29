# Experiment Gain & Sanity Verdict

- Host OS: `Windows 11 (AMD64)`
- Cost Backend: `native-c`
**OVERALL VERDICT: READY TO PUSH TO GIT (ALL KEY GAINS VERIFIED)**


## 1. Packed R-Tree SLA Admission & Multi-Fanout Empty Queries
- **PASS** -- HC: U_hist 0% violations, mean slack 1.842x, SLA recall 75.89% (0% false admission) vs TS96 (51.5% bound violations, 0.0% false admissions, 70.92% recall) & RSR 0.0% recall
- **PASS** -- ZC: U_hist 0% violations, mean slack 1.857x, SLA recall 77.5% (0% false admission) vs TS96 (51.25% bound violations, 1.5% false admissions, 70.36% recall) & RSR 0.0% recall
- **PASS** -- B=8 empty-cell A/log_B(n) grows from 1.875 (p=8) to 8.375 (p=24)

## 2. Full-Schema Multi-Column Parquet Selection + SQL Speedup & Break-Even (E2 + E5)
- **PASS** -- TPCH (59,986,052 rows, 16 cols): Score_10 picked `ship_receipt:LINEAR` (wide-byte regret 0.0%, SQL speedup 6.91x vs INGEST, break-even 267 queries, advise 7486.2 ms) | SampleSort-0.25% max regret 0.0% | SampleSort-1% mean/max 0.0%/0.0% (3337.8 ms) | SampleSort-5% (10078.8 ms) | Crossings X regret 2049.82%
- **PASS** -- NYC (14,000,000 rows, 18 cols): Score_10 picked `pickup_lonlat:HILBERT` (wide-byte regret 0.0%, SQL speedup 3.29x vs INGEST, break-even 99 queries, advise 4614.0 ms) | SampleSort-0.25% max regret 0.0% | SampleSort-1% mean/max 0.0%/0.0% (598.5 ms) | SampleSort-5% (3928.5 ms) | Crossings X regret 211.64%

## 3. Positive Correlation: SFC Cost Hierarchy vs Real Parquet & Apache Hudi Layouts (E6)
- **PASS** -- Parquet TPCH: 0 bound violations (3,600 pairs); 2D per-query Spearman rho vs Wide-MB on `ship_receipt:HILBERT`: Fine C_L=0.8464, Cert U_t=0.9475, V_10=0.999; 9-candidate ranking rho vs RGs: U_t=0.931, V_10=0.9483
- **PASS** -- Parquet NYC: 0 bound violations (3,600 pairs); 2D per-query Spearman rho vs Wide-MB on `pickup_lonlat:HILBERT`: Fine C_L=0.8066, Cert U_t=0.9775, V_10=0.9997; 9-candidate ranking rho vs RGs: U_t=0.9483, V_10=1.0
- **PASS** -- Apache Hudi NYC (`hudi.clustering.hilbert_T1`): per-query Spearman rho vs Real Hudi Wide-MB: Fine C_L=0.7556, RG-scale C_L=0.1055, Cert U_t=0.8716, V_10=0.949, Hudi Advisor V=0.9829 (vs Native Spark-Hudi latency rho=0.9032); pooled (query x 6 Hudi SFC layouts) rho: U_t=0.8605, Advisor V=0.9846; cross-Hudi-layout rho vs Wide-MB=0.9021
- **PASS** -- Apache Hudi TPCH (`hudi.clustering.hilbert_T1`): per-query Spearman rho vs Real Hudi Wide-MB: Fine C_L=0.6346, RG-scale C_L=0.2688, Cert U_t=0.6562, V_10=0.7242, Hudi Advisor V=0.9049 (vs Native Spark-Hudi latency rho=0.2489); pooled (query x 6 Hudi SFC layouts) rho: U_t=0.4113, Advisor V=0.9091; cross-Hudi-layout rho vs Wide-MB=0.7733

## 4. Native Byte-Cut Lakehouse Engines + SQL Speedup, Break-Even & Correlation (RG target = 16384 KB)
- **PASS** -- hudi/nyc (T=1): picked `hudi.clustering.linear`, wide scan 26880.64 MB (-74.4% vs as-is, 0.0% byte regret, |V-A|/A=15.24%, SQL speedup 6.67x, break-even 761 queries, per-query V-vs-MB rho=0.983)
- **PASS** -- hudi/nyc (T=4): picked `hudi.clustering.linear`, wide scan 26932.17 MB (-74.4% vs as-is, 0.0% byte regret, |V-A|/A=13.62%, SQL speedup 6.29x, break-even 320 queries, per-query V-vs-MB rho=0.9884)
- **PASS** -- hudi/tpch (T=1): picked `hudi.clustering.linear`, wide scan 6285.94 MB (-91.5% vs as-is, 0.0% byte regret, |V-A|/A=8.19%, SQL speedup 9.61x, break-even 956 queries, per-query V-vs-MB rho=0.7996)
- **PASS** -- hudi/tpch (T=4): picked `hudi.clustering.linear`, wide scan 6060.91 MB (-91.8% vs as-is, 0.0% byte regret, |V-A|/A=6.17%, SQL speedup 9.72x, break-even 472 queries, per-query V-vs-MB rho=0.8165)
- **PASS** -- iceberg/nyc (T=1): picked `iceberg.rewrite.sort.linear`, wide scan 21678.3 MB (-76.8% vs as-is, 0.0% byte regret, |V-A|/A=27.33%, SQL speedup 4.52x, break-even 605 queries, per-query V-vs-MB rho=0.9731)
- **PASS** -- iceberg/nyc (T=4): picked `iceberg.rewrite.sort.linear`, wide scan 21456.23 MB (-77.1% vs as-is, 0.0% byte regret, |V-A|/A=28.43%, SQL speedup 4.21x, break-even 252 queries, per-query V-vs-MB rho=0.9719)
- **PASS** -- iceberg/tpch (T=1): picked `iceberg.rewrite.sort.linear`, wide scan 5818.92 MB (-90.8% vs as-is, 0.0% byte regret, |V-A|/A=1.28%, SQL speedup 10.04x, break-even 548 queries, per-query V-vs-MB rho=0.7221)
- **PASS** -- iceberg/tpch (T=4): picked `iceberg.rewrite.sort.linear`, wide scan 5731.14 MB (-90.9% vs as-is, 0.0% byte regret, |V-A|/A=3.21%, SQL speedup 9.27x, break-even 280 queries, per-query V-vs-MB rho=0.769)
- **PASS** -- delta/nyc (T=1): picked `delta.liquid.hilbert.sorted`, wide scan 34586.46 MB (-75.8% vs as-is, 0.0% byte regret, |V-A|/A=27.93%, SQL speedup 4.12x, break-even 903 queries, per-query V-vs-MB rho=0.9837)
- **PASS** -- delta/nyc (T=4): picked `delta.liquid.hilbert.sorted`, wide scan 33845.03 MB (-76.3% vs as-is, 0.0% byte regret, |V-A|/A=27.6%, SQL speedup 3.94x, break-even 752 queries, per-query V-vs-MB rho=0.9832)
- **PASS** -- delta/tpch (T=1): picked `delta.optimize.zorder.sorted`, wide scan 7389.27 MB (-92.1% vs as-is, 0.0% byte regret, |V-A|/A=2.03%, SQL speedup 10.49x, break-even 948 queries, per-query V-vs-MB rho=0.7731)
- **PASS** -- delta/tpch (T=4): picked `delta.optimize.zorder.sorted`, wide scan 7030.69 MB (-92.5% vs as-is, 0.0% byte regret, |V-A|/A=1.01%, SQL speedup 9.53x, break-even 847 queries, per-query V-vs-MB rho=0.8686)
- **Cross-Engine Correlation (NYC, 29 layouts)** -- Advisor V vs Wide-MB Spearman rho=0.9882, V vs Real SQL-Sec Spearman rho=0.7672
- **Cross-Engine Correlation (TPCH, 29 layouts)** -- Advisor V vs Wide-MB Spearman rho=0.9793, V vs Real SQL-Sec Spearman rho=0.4225

