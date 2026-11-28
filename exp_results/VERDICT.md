# Experiment Gain & Sanity Verdict

- Host OS: `Darwin 25.5.0 (arm64)`
- Cost Backend: `native-c`
**OVERALL VERDICT: READY TO PUSH TO GIT (ALL KEY GAINS VERIFIED)**


## 1. Packed R-Tree SLA Admission & Multi-Fanout Empty Queries
- **PASS** — HC: U_hist 0% violations, mean slack 1.923x, SLA recall 67.82% (0% false admission) vs TS96 10.0% false admissions & RSR 0.0% recall
- **PASS** — ZC: U_hist 0% violations, mean slack 1.98x, SLA recall 68.97% (0% false admission) vs TS96 11.11% false admissions & RSR 0.0% recall
- **PASS** — B=8 empty-cell A/log_B(n) grows from 1.875 (p=8) to 5.062 (p=16)

## 2. Full-Schema Multi-Column Parquet Selection vs SampleSort / LBMC / X
- **PASS** — TPCH (120,000 rows, 16 cols): Score_10 picked `ship_receipt:LINEAR` (wide-byte regret 0.0%, 54.9 ms) | SampleSort-0.25% max regret 3.22% | SampleSort-1% mean/max regret 0.32%/3.22% (6.3 ms) | SampleSort-5% (9.1 ms) | Crossings X regret 1032.02%
- **PASS** — NYC (120,000 rows, 18 cols): Score_10 picked `pickup_lonlat:LINEAR` (wide-byte regret 0.0%, 48.6 ms) | SampleSort-0.25% max regret 21.82% | SampleSort-1% mean/max regret 0.0%/0.0% (6.3 ms) | SampleSort-5% (9.2 ms) | Crossings X regret 306.3%

## 3. Native Byte-Cut Lakehouse Engines (RG target = 256 KB)
- **PASS** — hudi/nyc (T=4): picked `hudi.clustering.hilbert`, wide scan 28.21 MB (-92.3% vs as-is, 0.0% byte regret vs best, |V-A|/A=3.28%, median RG=802 rows)
- **PASS** — hudi/tpch (T=4): picked `hudi.clustering.linear`, wide scan 13.96 MB (-94.9% vs as-is, 0.0% byte regret vs best, |V-A|/A=0.23%, median RG=793 rows)
- **PASS** — iceberg/nyc (T=4): picked `iceberg.rewrite.hilbert`, wide scan 31.27 MB (-90.5% vs as-is, 0.0% byte regret vs best, |V-A|/A=3.63%, median RG=1,449 rows)
- **PASS** — iceberg/tpch (T=4): picked `iceberg.rewrite.sort.linear`, wide scan 11.1 MB (-95.3% vs as-is, 0.0% byte regret vs best, |V-A|/A=2.69%, median RG=1,430 rows)
- **PASS** — delta/nyc (T=4): picked `delta.liquid.hilbert.sorted`, wide scan 35.68 MB (-91.2% vs as-is, 0.0% byte regret vs best, |V-A|/A=3.95%, median RG=1,423 rows)
- **PASS** — delta/tpch (T=4): picked `delta.optimize.zorder.sorted`, wide scan 16.28 MB (-95.2% vs as-is, 0.0% byte regret vs best, |V-A|/A=0.73%, median RG=1,403 rows)

