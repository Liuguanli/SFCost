# Expanded Formal Proofs, Summary Algebra, and Baseline Specifications

This document provides step-by-step derivations of the compressed proofs in Section 4 (`Lemma 7`, `Theorem 3`, and both the HC and ZC branches of `Lemma 8`), formal definitions and soundness proofs of the summary-algebra operators in Section 5.3 (`V_∪`, `V_ℓ^(d)`, `ΔH`, `N → 2N` dyadic coarsening, and `H_live`), and exact reproducibility parameters for the dynamic maintenance baselines (`WAIR` and `AutoLiquid`) in Section 6.5. All algebraic identities are machine-checked in [`tools/eval_r2_proofs_and_str.py`](../tools/eval_r2_proofs_and_str.py) and [`tests/test_reviewer_upgrades.py`](../tests/test_reviewer_upgrades.py).

---

## 1. Expanded Proof of Lemma 7 (`O(p)` Exterior Separator Automaton)

**Statement.** At tree level $t$, at most $E_\pi(Q)$ nodes meet $Q=[x_1,x_2)\times[y_1,y_2)$ without containing an answer, and $E_\pi(Q)$ is computable in $O(p)$ word operations in 2D for $\pi\in\{\mathrm{ZC},\mathrm{HC}\}$.

### Step-by-step derivation of the $\le 8\times 5^2$ state bound
1. **Exterior half-plane masks.** Assign each grid cell $(x,y)\notin Q$ its non-empty 4-bit mask
   $$m(x,y)=\bigl(\mathbf{1}[x<x_1],\,\mathbf{1}[x\ge x_2],\,\mathbf{1}[y<y_1],\,\mathbf{1}[y\ge y_2]\bigr)\in\{0,1\}^4\setminus\{0000\}.$$
   Any contiguous key segment whose exterior cells share at least one `1`-bit lies wholly inside that exterior half-plane, so its MBR is disjoint from $Q$. Conversely, a greedy scan maintaining the running bitwise-AND mask $M\in\{0,\ldots,15\}$ (with $M=15$ representing "no exterior cell accumulated yet") and emitting a break whenever $M\mathbin{\&}m(x,y)=0$ (resetting $M\leftarrow m(x,y)$) achieves the minimum break count $E_\pi(Q)$ by the standard interval-scheduling exchange argument.
2. **Finite-state transducer per dyadic tile.** Because the greedy scan depends only on the incoming mask $M_{\mathrm{in}}\in\{0,\ldots,15\}$, any contiguous block of curve cells (in particular, any aligned dyadic tile $\mathsf T$ of side $S=2^{p-j}$ at depth $j\in\{0,\ldots,p\}$) induces a deterministic transition table
   $$\tau_{\mathsf T}:\{0,\ldots,15\}\to\{0,\ldots,15\}\times\mathbb{Z}_{\ge 0}, \qquad M_{\mathrm{in}}\mapsto(M_{\mathrm{out}},\,\Delta E),$$
   composable across the four ordered subtiles $\mathsf T_0,\mathsf T_1,\mathsf T_2,\mathsf T_3$ of $\mathsf T$ in $4\times 16=O(1)$ operations.
3. **Why at most $5$ relative interval classes exist per axis ($\le 8\times 5^2=200$ states per depth).**
   Project $\mathsf T=[u_x,u_x+S)\times[u_y,u_y+S)$ onto the $x$-axis relative to $[x_1,x_2)$:
   - **(C1) Wholly left:** $u_x+S\le x_1$ (every cell in $\mathsf T$ has bit $x<x_1$ set; $\tau_{\mathsf T}$ is a base case independent of $u_x$).
   - **(C2) Wholly right:** $u_x\ge x_2$ (every cell in $\mathsf T$ has bit $x\ge x_2$ set; base case).
   - **(C3) Wholly inside $[x_1,x_2)$:** $x_1\le u_x < u_x+S\le x_2$ (no $x$-bit is set anywhere in $\mathsf T$; shift-invariant in $u_x$).
   - **(C4) Left-endpoint straddle column:** $u_x=\lfloor x_1/S\rfloor\cdot S$ when $u_x < x_1 < u_x+S$.
   - **(C5) Right-endpoint straddle column:** $u_x=\lfloor(x_2-1)/S\rfloor\cdot S$ when $u_x\le x_2-1$ and $x_2 < u_x+S$ (which coincides with C4 when $\lfloor x_1/S\rfloor=\lfloor(x_2-1)/S\rfloor$, i.e., when $[u_x,u_x+S)$ strictly contains $[x_1,x_2)$).

   Because aligned tiles of side $S$ partition $[0,2^p)$ into disjoint intervals $[kS,(k+1)S)$, **at most two columns** ($k=\lfloor x_1/S\rfloor$ and $k=\lfloor(x_2-1)/S\rfloor$) can straddle $x_1$ or $x_2$, while every other column falls into C1, C2, or C3. By symmetry, the $y$-projection falls into at most $5$ classes, and combining with the $|D_4|=8$ Hilbert orientations yields at most $8\times 5^2=200$ distinct states per depth $j$. Memoizing across depths $j=0,\ldots,p$ (furthermore, C1/C2 on either axis and C3$\times$C3 inside $Q$ terminate immediately without recursion, leaving $\le 16$ spatial straddle configurations per depth) evaluates $E_\pi(Q)$ in $O(p)$ time. $\square$

---

## 2. Expanded Proof of the Z-Order Branch of Lemma 8 ($\Omega(\log_B n\log n)$ Empty-Cell Lower Bound)

**Statement.** Let $B=4^m$ ($m\ge1$), $n=N=2^p$ with even $p=2h\ge 2m+4$, and $\sigma=(N-1)/3=\sum_{r=0}^{h-1}4^r$. On the rank-space dataset
$$D_{\mathrm{ZC}}=\bigl\{\bigl(x,\,(\sigma-1-x)\bmod N\bigr):0\le x<N\bigr\}$$
and empty $1\times1$ query cell $Q=(2\sigma,\,2\sigma+1)$, standard MBR traversal reads at least $1+\frac{1}{2}S_{p,m}$ nodes, where $S_{p,m}=\sum_{t=1}^{\lfloor(h-3)/m\rfloor}(h-mt-2)$.

### Step-by-step derivation
1. **Query cell $Q$ is empty and lies recursively in subtile $(2,2)$.**
   At $x=2\sigma$, the point of $D_{\mathrm{ZC}}$ has $y=(\sigma-1-2\sigma)\bmod N=(N-1-\sigma)\bmod N=2\sigma\neq 2\sigma+1$, and $y=2\sigma+1$ occurs at $x=(N+\sigma-1-(2\sigma+1))\bmod N=2\sigma-1\neq 2\sigma$; hence $D_{\mathrm{ZC}}\cap Q=\emptyset$.
   Writing $N_j=N/4^j$ and $\sigma_j=(N_j-1)/3$, we have $2\sigma = \sum_{r=0}^{h-1}2\cdot 4^r$, so in base $4$ every digit of $2\sigma$ is `2`, and $2\sigma+1$ has base-$4$ digits `2,2,...,2,3`. Thus at every scale $0\le j\le h-2$, splitting the active side-$N_j$ tile $\mathsf T_j$ into $4\times4$ subtiles of side $S=N_{j+1}=4^{h-j-1}$ places $Q$ inside subtile $(2,2)$ (Z-order child index `12` out of `0..15`).
2. **Subtiles $(0,2),(1,2),(0,3)$ of $\mathsf T_j$ are empty, making $(3,1)$ and $(1,3)$ adjacent in Z-order.**
   Relative to $\mathsf T_j$'s origin $(x_0,y_0)$ (where $x_0=y_0=\sum_{i<j}2N_{i+1}=\frac{2}{3}(N-N_j)=2(\sigma-\sigma_j)$), a local point $(u,v)\in[0,N_j)^2$ lies in $D_{\mathrm{ZC}}$ iff
   $$x_0+u+y_0+v \equiv \sigma-1 \pmod N \iff u+v \equiv \sigma-1-4(\sigma-\sigma_j) = 4\sigma_j-3\sigma-1 = 4\sigma_j-N \pmod N.$$
   Since $N_j=3\sigma_j+1$, within $[0,2N_j-2]$ we evaluate $u+v$ directly at $N_j=4S=12\sigma_{j+1}+4$:
   $$\sigma_j = \frac{4S-1}{3} = S + \sigma_{j+1}, \qquad x_0+y_0 = 4(\sigma-\sigma_j) = \frac{4N-4N_j}{3} = N + \sigma - 1 - (S+\sigma_{j+1}) - N_j + 1,$$
   giving the exact local diagonal inside $\mathsf T_j$ ($j\ge1$):
   $$u + v = 5S + \sigma_{j+1} - 1 \quad (\text{since } x_0+y_0+(5S+\sigma_{j+1}-1) = \tfrac{4}{3}(N-4S)+5S+\tfrac{S-1}{3}-1 = N+\sigma-1 \equiv \sigma-1\pmod N).$$
   Check the $u+v$ ranges of subtiles of side $S$:
   - Subtile $(0,2)$ ($0\le u<S,\,2S\le v<3S$): $u+v\le 4S-2 < 5S+\sigma_{j+1}-1 \implies$ **0 points**.
   - Subtile $(1,2)$ ($S\le u<2S,\,2S\le v<3S$): $u+v\le 5S-2 < 5S+\sigma_{j+1}-1 \implies$ **0 points**.
   - Subtile $(0,3)$ ($0\le u<S,\,3S\le v<4S$): $u+v\le 4S+S-2 = 5S-2 < 5S+\sigma_{j+1}-1 \implies$ **0 points**.
   - Subtile $(3,1)$ ($3S\le u<4S,\,S\le v<2S$, Z-index `7`): $u+v=5S+\sigma_{j+1}-1$ holds for $u\in[3S+\sigma_{j+1},\,4S-1]$ ($v\in[S+\sigma_{j+1},\,2S-1]$), giving **$S-\sigma_{j+1}=2\sigma_{j+1}+1$ points**, all with $x\ge x_0+3S > 2\sigma$ and $y < y_0+2S \le 2\sigma+1$ (**bottom-right** of $Q$).
   - Subtile $(1,3)$ ($S\le u<2S,\,3S\le v<4S$, Z-index `11`): symmetric in $(u,v)$, giving **$2\sigma_{j+1}+1$ points**, all with $x < x_0+2S \le 2\sigma$ and $y\ge y_0+3S > 2\sigma+1$ (**top-left** of $Q$).

   Because Z-order visits $4\times4$ subtiles in order
   $$\underbrace{(0,0),(1,0),(0,1),(1,1)}_{0..3},\;\underbrace{(2,0),(3,0),(2,1),(3,1)}_{4..7},\;\underbrace{(0,2),(1,2),(0,3)}_{\text{8..10 (all empty!)}},\;\underbrace{(1,3)}_{11},\;\underbrace{(2,2)}_{12},\ldots,$$
   the last record of $(3,1)$ and the first record of $(1,3)$ are **strictly adjacent** in Z-order!
3. **Exact cut index $C'_j$ and divisibility mod $\kappa_t=4^{mt}$.**
   Summing the records preceding $(2,2)$ at scales $0,1,\ldots,j-1$ ($2\sigma_0+1$ at $i=0$, and $\sigma_i+1$ at each $1\le i\le j-1$) plus the $2\sigma_{j+1}+1$ records of Z-indices `0..7` in $\mathsf T_j$ yields the exact cut index between $(3,1)$ and $(1,3)$:
   $$C'_j = 2\sigma_0 + \sum_{i=1}^{j-1}\sigma_i + 2\sigma_{j+1} + j + 1.$$
   Multiplying by $3$ and substituting $3\sigma_r = N_r - 1$ (with $N_{j+1}=S$):
   $$3C'_j = 2(N_0-1) + \sum_{i=1}^{j-1}(N_i-1) + 2(S-1) + 3j + 3 = 2N_0 + \sum_{i=1}^{j-1}N_i + 2S + 2j.$$
   For every $1\le j\le h-mt-2$, we have $S=4^{h-j-1}\ge 4^{mt+1}>2\cdot 4^{mt}$, so $\kappa_t=4^{mt}$ divides $N_0,N_1,\ldots,N_{j-1}$ and $2S$, while $2\sigma_{j+1}+1\ge 2\cdot\frac{4^{mt+1}-1}{3}+1 > \kappa_t$. Hence
   $$3C'_j \equiv 2j \pmod{4^{mt}} \implies \kappa_t \mid C'_j \iff (4^{mt}/2)\mid j.$$
   Because $4^{mt}/2\ge 2$, at least $\frac{1}{2}$ of the scales $j\in\{1,\ldots,h-mt-2\}$ satisfy $(4^{mt}/2)\nmid j$; at each such $(t,j)$, a unique level-$t$ node straddles $(3,1)\mid(1,3)$, its MBR spans bottom-right to top-left across $Q$, and summing over $t$ yields $\ge 1+\frac{1}{2}S_{p,m}$. $\square$

---

## 3. Formal Definitions of Section 5.3 Block-Box & Summary Operators

Let a table batch contain $n_{\mathrm{key}}$ keyed rows partitioned into $M_t$ contiguous sorted units $u\in\{0,\ldots,M_t-1\}$ with row intervals $[r_u, r_{u+1})$, plus $z$ unkeyed-row units under `(A1)–(A3)`.

1. **$d$-Dimensional & Uneven-BMC Sparse Block Boxes $V_\ell^{(d)}(\bar Q)$.**
   For any $d$-dimensional SFC or BMC $\pi$ allocating bit budgets $(b_1,\ldots,b_d)$ per prefix (uniformly $b_a=\ell$ for depth-$\ell$ ZC/HC, giving $2^{d\ell}$ blocks), each block $\beta$ is a contiguous key interval corresponding to a $d$-dimensional dyadic cell box $\mathrm{Box}(\beta)\subseteq\prod_{a=1}^d[0,2^{p_a})$. Recording only the $\mu\le n_{\mathrm{key}}$ nonempty blocks in a hash map, sorting those $\mu$ blocks by key prefix in $O(\mu\log\mu)$ time, taking prefix sums, and sweeping unit cuts $[r_u,r_{u+1})$ assigns each unit $u$ its $d$-dimensional block box $B_u=\mathrm{MBR}\{\mathrm{Box}(\beta):\text{nonempty }\beta\text{ meets }[r_u,r_{u+1})\}$. By the exact same containment argument as Theorem 5, every keyed row in $u$ lies inside $B_u$, so $A_t(\bar Q)+z\le V_\ell^{(d)}(\bar Q)+z$ with **zero false negatives**.
2. **Disjunctive Boolean Union $V_\cup(\bigvee_{i=1}^r \varphi_i)$.**
   For a disjunction $\Phi=\bigvee_{i=1}^r \varphi_i$ with grid boxes $\bar Q_1,\ldots,\bar Q_r$, define
   $$V_\cup(\Phi) = \bigl|\bigl\{u\in\{0,\ldots,M_t-1\} : \exists\,i\in\{1,\ldots,r\}\text{ s.t. } B_u\cap\bar Q_i\neq\emptyset\bigr\}\bigr|.$$
   *Soundness:* Any keyed unit $u$ retained by Parquet min/max evaluation on $\Phi$ satisfies $\varphi_i$'s min/max test for at least one disjunct $i$, so its cell box meets $\bar Q_i$, hence $B_u\cap\bar Q_i\neq\emptyset$. Thus $A_t(\Phi)+z\le V_\cup(\Phi)+z\le \sum_{i=1}^r V_\ell(\bar Q_i)+z$, eliminating multi-disjunct double counting.
3. **Linear Summary Algebra (`ΔH`, `H_live`, and `N → 2N` Dyadic Coarsening).**
   Because the depth-$\ell$ block-count array $\mathcal H\in\mathbb{Z}_{\ge0}^{2^{d\ell}}$ is a linear count functional over fixed grid cells:
   - **Streaming Appends:** An incoming batch $B_{\mathrm{new}}$ updates $\mathcal H'=\mathcal H+\Delta\mathcal H(B_{\mathrm{new}})$ in $O(|B_{\mathrm{new}}|)$ single-pass time with zero historical rescans; for `[Sorted Base + Unsorted Deltas]`, pre-compaction reads equal $V_\ell(\bar Q;\mathcal H_{\mathrm{base}})+n_{\mathrm{delta\_rgs}}$ while post-compaction reads are predicted directly from $\mathcal H'$.
   - **Position-Delete / MOR Vectors:** Given a delete vector removing multi-set $D_{\mathrm{del}}$ of live rows, $\mathcal H_{\mathrm{live}}=\mathcal H-\mathcal H(D_{\mathrm{del}})$ equals the **exact** block-count histogram of surviving rows after physical compaction/GC.
   - **Zero-Rescan Domain Doubling ($N\to 2N$):** When an expanding attribute (e.g., timestamp or monotonically growing ID) exceeds $[u_{\min},u_{\max})$, doubling the domain span $[u_{\min}, u_{\min}+2(u_{\max}-u_{\min}))$ maps old depth-$\ell$ cell $(c_1,\ldots,c_d)$ into coarse cell $(\lfloor c_1/2\rfloor,\ldots,\lfloor c_d/2\rfloor)$ of the lower half-domain, folding $2^d$ sibling counts in $O(2^{d\ell})$ in-memory operations (`<3 ms` for $2^{10}\times2^{10}$) without rescanning historical Parquet files.
4. **Row-Cut Certificate vs. Byte-Cut Estimator.**
   When units are cut by row count $\kappa_t$ (or given exact unit row intervals $[r_u,r_{u+1})$ from footers), $V_\ell$ is a **strict upper-bound certificate** ($V_\ell\ge A_t$, Theorem 5). When predicting unwritten candidate layouts whose target is an uncompressed/compressed byte threshold (`parquet.block.size`), value clustering changes ZSTD/RLE compression ratios and shifts buffered page-flush row counts around calibrated $\kappa_t$; in that regime $V_\ell$ serves as a **cut-aware layout-ranking estimator** (`0.0%` selection regret on all `12/12` `16 MB` settings and `31/36` settings across `16–128 MB` [`34/36 < 0.8%`; `10.4%–13.1%` only on `2/36` `128 MB` `Delta/NYC` runs with `4–6` RGs], within 1–2 boundary RGs on single queries).

---

## 4. Reproducibility Details of Dynamic Maintenance Baselines (`Section 6.5`)

In `tools/eval_scale_and_dynamic.py` (`D1: 50-batch streaming micro-batches`, `40` queries/batch, symmetric `2.5×` RG read+sort+write rewrite weight, and `4`-batch minimum cooldown on online policies), all five policies start from the same initial sorted base table and process the exact same 50 micro-batches and query stream in **strictly causal order** (at each epoch $t$, incoming queries execute *first* against the current physical state; observed telemetry then updates counters and may trigger background compaction for future epochs $t+1,\ldots,49$):
- **`No_Rewrite`**: Appends each micro-batch as new unsorted delta RGs without reclustering (`146.0k` total RGs, `WAF = 1.0`).
- **`Periodic_Every_10`**: Runs full-table sort compaction every 10 micro-batches using the initial curve (`LEX`, `63.3k` total RGs).
- **`WAIR_Boundary_Incremental`** (rule-based emulation following Liu et al., SIGMOD'26 [28]): Measures exact micro-partition min/max boundary-overlap ratios between base RGs and pending deltas after each batch and incrementally reclusters only overlapping boundary RGs plus pending unsorted deltas whenever the boundary-overlap ratio exceeds $\theta_{\mathrm{overlap}}=0.25$ (`47.1k` total RGs).
- **`AutoLiquid_Sampled_KD`** (rule-based emulation following Nakandala et al., PVLDB'26 [31]): Maintains post-query scan telemetry and runs a `5%` sampled KD-tree / candidate layout check every 5 batches (`advise_io_rgs` charged for sample reads), triggering full reclustering (switching to `HC` when optimal) once accumulated delta scan overhead reaches $2\times$ single-compaction rewrite cost (`40.4k` total RGs).
- **`Ours_DeltaH_Benefit_Gate`**: Updates $\mathcal H_t = \mathcal H_{t-1} + \Delta\mathcal H_t$ in RAM (`0` advise disk reads), evaluates all candidate curves $(\mathrm{LEX},\mathrm{ZC},\mathrm{HC})$ via $V_\ell$, and uses a strictly causal online ski-rental gate that triggers background compaction for subsequent epochs once observed cumulative excess scan RGs exceed $C_{\mathrm{rewrite}}$ (`37.5k` total RGs, `13` compactions, `WAF = 18.5×`).

---

## 5. Extended Candidate Pools, Calibrated SLA Baselines, and Dual-Engine Lakehouse Certification

All three analyses below are implemented in [`tools/eval_r2_bmc_pool_and_sla.py`](../tools/eval_r2_bmc_pool_and_sla.py) with compact verified outputs in [`exp_results/r2_bmc_pool_and_sla.json`](../exp_results/r2_bmc_pool_and_sla.json):

1. **60-Candidate Multi-Column Uneven-LBMC Pool (`§6.3`).**
   Across $3$ column pairs $\times 20$ orderings per pair (`LINEAR`, `ZORDER`, `HILBERT`, plus $17$ uneven Bit-Merging Curves [27] spanning `X2_Y1`, `X3_Y1`, `X4_Y1`, `Y2_X1`, `Y3_X1`, `Y4_X1`, `HiX_LoZ`, `HiY_LoZ`, `Block4_XY`, and custom asymmetric bit schedules on $1.5\text{M}$ skewed/correlated rows), a single histogram scan (`18.8 ms`) lets `Score_10` evaluate all $60$ candidates with **`0` bound violations across all $60$ candidates**, **`0.0%` selection regret** across isotropic (`W1`), extreme `20:1` strip (`W2`), and moderate `6:1` asymmetric (`W3`) workloads, and Spearman $\rho = 0.9963\text{--}0.9999$ across the 60-layout pool.
2. **Safety-Multiplier Calibration (`c × H-Unif` and `c × TS96`, `§6.2.3`).**
   Multiplying expectation-oriented baselines by fixed safety factors $c\in\{1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 25.0\}$ on `10M` skewed spatial records (`3,904` queries, $B=102, \ell=10$) cannot replicate position-sensitive certification: at $c=3\times$, `3 × H-Unif` still underestimates $A(Q)$ on `6.0%–10.6%` of queries (`3 × TS96` on `18.4%`), whereas raising $c$ to the minimum oracle zero-violation multiplier (`c_min = 5.04–5.33×` for `H-Unif` and `28.5–32.0×` for `TS96`) drops safe SLA admission recall to `79.2%–79.9%` (`H-Unif`) and `30.5%–36.4%` (`TS96`), compared with **`98.5%–98.7%` safe recall and `0%` SLA breaches** for $U_\pi(Q;\mathcal H)$ without per-dataset multiplier tuning.
3. **Dual-Engine Lakehouse Synergy (`V_ℓ` Offline Advisor + C-Native `U_t(Q; H)` Online SLA Gate, `§5` & `§6.3`).**
   Sharing the exact same Pass-2 dyadic summary $\mathcal H$, $V_\ell$ selects the optimal physical layout before writing, while Theorem 4's $O(p)$-backed certificate $U_t(Q;\mathcal H)$ certifies pre-materialization and cold-start query-admission ceilings in **`0.25–0.33 ms/query`** (C11 `cert_ut_parquet_batch`; `0.41 s` total across 9 unwritten candidates $\times$ 300 queries) with **`0` violations** across 64-file (`94.3%` safe recall at `p70` RG budget) and 4M-row (`88.3%` safe recall) tables.

