# Experiment Gain & Sanity Verdict

- Host OS: `Windows 11 (AMD64)`
- Cost Backend: `native-c`
**OVERALL VERDICT: READY TO PUSH TO GIT (ALL KEY GAINS VERIFIED)**


## 1. Packed R-Tree SLA Admission & Multi-Fanout Empty Queries
- **PASS** -- HC: U_hist 0% violations, mean slack 1.365x, SLA recall 98.93% (0% false admission) vs TS96 (42.5% bound violations, 11.33% false admissions, 95.0% recall) & RSR 0.0% recall
- **PASS** -- ZC: U_hist 0% violations, mean slack 1.292x, SLA recall 98.93% (0% false admission) vs TS96 (44.25% bound violations, 11.33% false admissions, 95.0% recall) & RSR 0.0% recall

## 2. Full-Schema Multi-Column Parquet Selection + SQL Speedup & Break-Even (E2 + E5)
- **PASS** -- TPCH (59,986,052 rows, 16 cols): Score_10 picked `ship_receipt:LINEAR` (wide-byte regret 0.0%, SQL speedup 1.74x vs INGEST, break-even 475 queries, advise 7165.9 ms) | SampleSort-0.25% max regret 0.0% | SampleSort-1% mean/max 0.0%/0.0% (2994.2 ms) | SampleSort-5% (9770.7 ms) | Crossings X regret 297.7%
- **PASS** -- NYC (14,000,000 rows, 18 cols): Score_10 picked `pickup_lonlat:HILBERT` (wide-byte regret 0.0%, SQL speedup 2.19x vs INGEST, break-even 139 queries, advise 3612.2 ms) | SampleSort-0.25% max regret 0.0% | SampleSort-1% mean/max 0.0%/0.0% (505.5 ms) | SampleSort-5% (3677.8 ms) | Crossings X regret 68.14%

## 3. Positive Correlation: SFC Cost Hierarchy vs Real Parquet & Apache Hudi Layouts (E6)
- **PASS** -- Parquet TPCH: 0 bound violations (3,600 pairs); 2D per-query Spearman rho vs Wide-MB on `ship_receipt:HILBERT`: Fine C_L=0.8282, Cert U_t=0.9439, V_10=0.9989; 9-candidate ranking rho vs RGs: U_t=0.9333, V_10=0.95
- **PASS** -- Parquet NYC: 0 bound violations (3,600 pairs); 2D per-query Spearman rho vs Wide-MB on `pickup_lonlat:HILBERT`: Fine C_L=0.8069, Cert U_t=0.9602, V_10=0.9996; 9-candidate ranking rho vs RGs: U_t=0.95, V_10=0.9833
- **PASS** -- Apache Hudi NYC (`hudi.clustering.hilbert_T1`): per-query Spearman rho vs Real Hudi Wide-MB: Fine C_L=0.7557, RG-scale C_L=0.1049, Cert U_t=0.8715, V_10=0.949, Hudi Advisor V=0.9829 (vs Native Spark-Hudi latency rho=0.9149); pooled (query x 6 Hudi SFC layouts) rho: U_t=0.8592, Advisor V=0.9846; cross-Hudi-layout rho vs Wide-MB=0.8811
- **PASS** -- Apache Hudi TPCH (`hudi.clustering.hilbert_T1`): per-query Spearman rho vs Real Hudi Wide-MB: Fine C_L=0.6344, RG-scale C_L=0.2688, Cert U_t=0.6563, V_10=0.724, Hudi Advisor V=0.9049 (vs Native Spark-Hudi latency rho=0.2504); pooled (query x 6 Hudi SFC layouts) rho: U_t=0.4031, Advisor V=0.9073; cross-Hudi-layout rho vs Wide-MB=0.709

## 4. Native Byte-Cut Lakehouse Engines + SQL Speedup, Break-Even & Correlation (RG target = 16384 KB)
- **PASS** -- hudi/nyc (T=1): picked `hudi.clustering.linear`, wide scan 26880.45 MB (-74.4% vs as-is, 0.0% byte regret, |V-A|/A=15.24%, V<A viol=1.5% [max +1 RGs], skip File=0.0%/RG=71.12%, ColdDuckDB=3.53x, NativeSpark=3.4x, break-even 81 queries, V-vs-MB rho=0.983)
- **PASS** -- hudi/nyc (T=4): picked `hudi.clustering.linear`, wide scan 26915.07 MB (-74.4% vs as-is, 0.0% byte regret, |V-A|/A=16.11%, V<A viol=3.5% [max +1 RGs], skip File=51.81%/RG=71.29%, ColdDuckDB=3.39x, NativeSpark=3.21x, break-even 40 queries, V-vs-MB rho=0.9856)
- **PASS** -- hudi/tpch (T=1): picked `hudi.clustering.linear`, wide scan 6245.37 MB (-91.5% vs as-is, 0.0% byte regret, |V-A|/A=7.61%, V<A viol=24.0% [max +2 RGs], skip File=0.0%/RG=91.83%, ColdDuckDB=20.65x, NativeSpark=5.82x, break-even 64 queries, V-vs-MB rho=0.7842)
- **PASS** -- hudi/tpch (T=4): picked `hudi.clustering.linear`, wide scan 6164.43 MB (-91.6% vs as-is, 0.0% byte regret, |V-A|/A=7.32%, V<A viol=28.0% [max +2 RGs], skip File=70.75%/RG=92.05%, ColdDuckDB=13.09x, NativeSpark=5.02x, break-even 33 queries, V-vs-MB rho=0.7974)
- **PASS** -- iceberg/nyc (T=1): picked `iceberg.rewrite.sort.linear`, wide scan 21678.3 MB (-76.8% vs as-is, 0.0% byte regret, |V-A|/A=27.33%, V<A viol=1.5% [max +1 RGs], skip File=0.0%/RG=69.95%, ColdDuckDB=3.97x, NativeSpark=1.61x, break-even 28 queries, V-vs-MB rho=0.9731)
- **PASS** -- iceberg/nyc (T=4): picked `iceberg.rewrite.sort.linear`, wide scan 21881.16 MB (-76.6% vs as-is, 0.0% byte regret, |V-A|/A=20.88%, V<A viol=3.5% [max +1 RGs], skip File=51.31%/RG=69.29%, ColdDuckDB=3.84x, NativeSpark=2.02x, break-even 13 queries, V-vs-MB rho=0.9731)
- **PASS** -- iceberg/tpch (T=1): picked `iceberg.rewrite.sort.linear`, wide scan 5818.92 MB (-90.8% vs as-is, 0.0% byte regret, |V-A|/A=1.28%, V<A viol=15.5% [max +1 RGs], skip File=0.0%/RG=90.05%, ColdDuckDB=26.25x, NativeSpark=1.76x, break-even 24 queries, V-vs-MB rho=0.7221)
- **PASS** -- iceberg/tpch (T=4): picked `iceberg.rewrite.sort.linear`, wide scan 5653.13 MB (-91.0% vs as-is, 0.0% byte regret, |V-A|/A=1.95%, V<A viol=13.0% [max +1 RGs], skip File=70.5%/RG=90.58%, ColdDuckDB=25.23x, NativeSpark=2.63x, break-even 12 queries, V-vs-MB rho=0.7877)
- **PASS** -- delta/nyc (T=1): picked `delta.liquid.hilbert.sorted`, wide scan 34360.31 MB (-76.0% vs as-is, 0.0% byte regret, |V-A|/A=28.63%, V<A viol=3.5% [max +2 RGs], skip File=0.0%/RG=67.79%, ColdDuckDB=4.0x, NativeSpark=1.51x, break-even 61 queries, V-vs-MB rho=0.9847)
- **PASS** -- delta/nyc (T=4): picked `delta.liquid.hilbert.sorted`, wide scan 34102.59 MB (-76.1% vs as-is, 0.0% byte regret, |V-A|/A=26.48%, V<A viol=5.0% [max +2 RGs], skip File=39.13%/RG=68.24%, ColdDuckDB=3.91x, NativeSpark=1.46x, break-even 51 queries, V-vs-MB rho=0.9758)
- **PASS** -- delta/tpch (T=1): picked `delta.optimize.zorder.sorted`, wide scan 7390.23 MB (-92.1% vs as-is, 0.0% byte regret, |V-A|/A=2.03%, V<A viol=15.5% [max +1 RGs], skip File=0.0%/RG=91.53%, ColdDuckDB=18.1x, NativeSpark=1.99x, break-even 61 queries, V-vs-MB rho=0.7804)
- **PASS** -- delta/tpch (T=4): picked `delta.optimize.zorder.sorted`, wide scan 7011.22 MB (-92.5% vs as-is, 0.0% byte regret, |V-A|/A=1.41%, V<A viol=11.5% [max +1 RGs], skip File=70.44%/RG=91.9%, ColdDuckDB=16.47x, NativeSpark=1.97x, break-even 47 queries, V-vs-MB rho=0.8744)
- **Cross-Engine Correlation (NYC, 29 layouts)** -- Advisor V vs Wide-MB Spearman rho=0.9793, V vs Real SQL-Sec Spearman rho=0.4765
- **Cross-Engine Correlation (TPCH, 29 layouts)** -- Advisor V vs Wide-MB Spearman rho=0.9714, V vs Real SQL-Sec Spearman rho=0.7284

## 4B. Production 64 MB & 128 MB Byte-Cut Engine Sweep (24 Settings)
- **PASS** -- 64MB (12 settings): 11/12 exact 0.0% regret (12/12 <1.0%; max 0.66% on iceberg/tpch/T=4 due to ZSTD byte-cut compression shift), ColdDuckDB=3.69x-27.19x, NativeSpark=1.56x-5.02x
- **PASS** -- 128MB (12 settings): 8/12 exact 0.0% regret (10/12 <1.0%; max 13.1% on delta/nyc/T=1 due to ZSTD byte-cut compression shift), ColdDuckDB=3.51x-23.13x, NativeSpark=1.17x-4.39x

## 5. Native C Certificate U_pi(Q;H), Doug Moore [30] Baseline & d=2..6 Counter Boundary
- **PASS** -- C U_pi(Q;H) (HC, p=24): median 630.7 us (0.6307 ms) vs Python 90.83 ms (144.0x faster, 0 mismatches across 144 queries)
- **PASS** -- C U_pi(Q;H) (ZC, p=24): median 219.45 us (0.2194 ms) vs Python 27.69 ms (126.2x faster, 0 mismatches across 144 queries)

## 6. Parquet Lemma-9 NULL/NaN (z > 0) Soundness & Page-Index Ablation
- **PASS** -- Lemma 9 (A1 unkeyed-last): 0 violations across NULL/NaN rates [0.0, 0.005, 0.02]

## 7. Apache Hudi Q1-Q6 Query Archetypes (incl. OR V_union) & 4-Phase Workload Shift
- **PASS** -- Q5 OR-Disjunction V_union regret=0.0%; 4-phase shift total RGs: Ours=63,305 (rescore 6.81 ms) vs Static=224,187 & LayoutPilot=63,605

## 8. SF=1->100 Crossover, Dynamic Maintenance (D1-D3) & d=1..4 Multi-Dimensional Clustering
- **PASS** -- D1 50-batch total I/O: Ours=37,490 vs NoRewrite=145,977 & WAIR=47,054; D2 4x domain expansion error: ZeroRescan=1.96% vs Clamp=966.0%; d=1..4 sparse V max regret=0.0%; Full-width Cold SQL: NYC 18-col HC/LEX=1.68x (-49.29% comp GB), TPC-H 16-col SF=100.0 HC/LEX=2.23x (-65.5% comp GB)

## 9. Formal Lemma 7/8 Verification, STR [24] Packed R-Tree & T=1..16 Parallelism
- **PASS** -- Lemma 7 5-class bound verified (max straddle configs/depth=16), Lemma 8 ZC cut formula verified across p=[8, 10, 12, 14, 16]; Clustered 16:1 R-tree reads HC=59.26 vs STR=70.83; T=1->16 file skip 0.0%->87.38%

## 10. 60-Candidate Uneven-LBMC Pool, Safety-Multiplier SLA & C-Native Lakehouse U_t
- **PASS** -- 60-candidate LBMC pool: 0 violations, max Score_10 regret=0.014% (Spearman rho>=0.9996); 10M HC SLA: U_pi recall=98.54% (0% breaches) vs zero-breach c*H-Unif recall=79.88% (c_min=5.04x); C-native lakehouse U_t: 0.334 ms/query, recall=88.32% (0 violations)

## 11. Zero-I/O Pre-Materialization & Cold-Start C U_t + 2D State-DP vs. Alg 1
- **PASS** -- 0-I/O C U_t certification: 0.2547 ms (310.8x faster than cold footers, 0% breaches, 94.29% recall); Alg1 vs Lean-2D-ArrayDP: 1.36x-10.65x, vs Hash-StateDP: 6.83x-23.41x (0 mismatches)

## 12. Real India OSM (IND) 10M & 62.2M Packed R-Tree Certification
- **PASS** -- IND (78080 searches, 0 violations): 10M HC U_H/A=2.7x vs RSR=171x (ZC U_H/A=2.4x vs RSR=208x); 62.2M ell=11 shuffle: 50.0% A changed (up to 9.0x), 0 violations

