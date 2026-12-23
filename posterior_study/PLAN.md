# Posterior Study — Plan (v2, 2026-12-21; v1 2026-12-20)

*Copy of the claude.ai Project doc `claude/Posterior_Study_Plan.md`, made 2026-12-21 so Claude Code can read it. The Project doc is the master; if they differ, ask Tal.*
*Brought up to date 2026-12-23, at the Step 4e merge.*

**Changes from v1 (approved by Tal 2026-12-21):** Steps 3–4 detailed (prior set × probit and non-probit truths); new Step 3a (resampling step, built and checked before Step 3); posterior-of-T check added to Step 3.

**Core question:** once data comes in, what happens to each prior in the prior set?
**Builds on:** `claude/Prior_Study_Plan.md` (v6). All shape quantities (T, S, R₉₅, …), the prior set and the catalog are defined there.
**Approach:** start from the simplest case where everything is correct, then change one element at a time.

---

## 1. Fixed settings (from the prior study and the David meeting)

- **Model family:** SAS, priors in (T, S) coordinates, T and S independent
- **Location–scale:** LS-Q, i.e. priors on the median m and log IQR (not on μ, σ)
- **Data treated as given:** inference runs on top of the collected data; the design only generates the datasets
- **Posterior:** importance sampling (IS) from the prior, as David recommended
- **Intervals:** central 90% credible intervals
- **Tails:** both tails, always

---

## 2. Decisions (Tal, 2026-12-20)

### D1 — Design: Bruceton (up-down) only
- Stress x₁ = true median; after a fire, step down by d; after a no-fire, step up by d
- d = 0.74 IQR (= σ of a probit curve with IQR 1, the usual "step ≈ σ" rule)
- Later add-ons, not in the core: start offset from the median, 3pod, information-based design (Rotem)

### D2 — Location–scale prior: centred on the truth, fixed
- m ~ N(m_true, 0.25²), log IQR ~ N(log IQR_true, 0.25²)
- Same in every run, so only the shape prior varies
- Later add-on: Felix's σ finding (IQR prior centred below the truth)

### D3 — Quantiles
- **Computed and stored:** p ∈ {0.01, 0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95, 0.99}
- **Main tables:** p ∈ {0.05, 0.50, 0.95} (0.50 = best-informed reference point)
- **Quantile profile figure:** metric vs. p over all 9 levels, one line per n
- Computing all 9 costs nothing extra: every posterior draw is a whole curve

### D4 — Grid
- n ∈ {20, 40, 60, 100} trials
- 1,000 simulated datasets per cell → coverage standard error ≈ 0.95%

### D5 — Metrics
Per cell (truth × prior × n × p), over the 1,000 datasets. Units: the truth's IQR.

| Metric | Formula | Question |
|---|---|---|
| **Coverage** | share of datasets with q_p(true) inside the 90% interval | Can the interval be trusted? |
| **Width** | mean(upper − lower) / IQR | How precise? |
| **Bias** | mean(q̂_p − q_p(true)) / IQR, q̂_p = posterior median | Systematically high or low? |
| **Shrinkage** | posterior 90% width / prior 90% width | How much did the data override the prior? (≈1 prior dominates, ≈0 data dominates) |

- Stored, not reported by default: RMSE (comparable to Felix's MSE), posterior percentile of the truth
- Reading order: coverage → width; bias and shrinkage explain why

---

## 3. Computation

**Data:** at stress x, fire with probability F_true(x); y = 1 fire, 0 no fire.

**Likelihood:** L(θ) = Π F_θ(xᵢ)^yᵢ · (1 − F_θ(xᵢ))^(1−yᵢ)

**Importance sampling, per dataset:**
1. Draw θ₁ … θ_M from the prior (M = 20,000, fresh draws per dataset)
   - (T, S, m, IQR) → (δ, ε, σ, μ) by the inversion in Prior Plan §3.4
2. Weights wⱼ ∝ L(θⱼ), normalized to sum to 1
3. Posterior of q_p = weighted distribution of q_p(θⱼ); interval = weighted 5th and 95th percentiles

**Diagnostics on every run (logged, not reported):**
- ESS = 1 / Σwⱼ² — rule: ESS ≥ 400
- Pareto k̂ (PSIS, Vehtari et al.) of the weights — rule: k̂ ≤ 0.7
- If either fails: M × 5; if still failing, add Rotem's resampling step; flag the cell

---

## 4. Steps

**Overview, in order**

| Step | What changes | Status |
|---|---|---|
| 0 | Verification of the code and the posterior computation | Done |
| 1 | Baseline: probit model × probit truth | Done |
| 2 | Model becomes flexible (SAS + prior R), truth still probit | Done |
| 3a | Resampling step, the backup when importance sampling fails | Done |
| 3 | All 11 priors, truth still probit | Done |
| 4 | All 11 priors, 12 non-probit truths | Done |
| 4b | Same results, each tail judged by its own position in the prior | Done |
| 4c | Open tests: right skew, Step 2 bias, resampling rounds 2–3 | Done |
| 4d | First guess of the median or IQR is wrong | Done |
| 4e | Probit vs. flexible model, side by side (no new simulation) | Done |
| 5 | Truths fitted to real data | Outline only |
| 6 | Real-data case study | Outline only |

### Step 0 — Verification (`checks.py`, no figures)
All checks must pass before results are read. They confirm the approximations; they are not results.

| # | Check | Pass rule |
|---|---|---|
| C1 | Data generator: fire rate at fixed stresses vs. F_true | within MC error |
| C2 | IS vs. exact grid posterior, model P0 (2 parameters), a few datasets per n | interval ends differ < 0.02 IQR |
| C3 | IS vs. MCMC, SAS + R at n = 100 (hardest cell), a few datasets | *(changed 2026-12-20, Tal)* no bias: mean of 10 IS runs = MCMC within MC error (\|z\| < Bonferroni 5%); per-run scatter reported. Was "interval ends differ < 0.02 IQR": failed by IS noise (sd up to 0.067 IQR at q₀.₀₁), not bias |
| C4 | Calibration (SBC): truth drawn from the prior each time, P0 and SAS + R, every n | coverage = 90% ± 3 SE (≈ 87.2–92.8%). *(2026-12-20, Tal)* First run: 1 of 72 cells out (R, n = 40, p = 0.01: 0.869). Confirmation declared before running: rerun the 4 R cells once with a fresh seed stream, 1,000 datasets each; the rerun decides (all 36 R cells inside the band) |
| C5 | Symmetry: probit truth, symmetric priors | metric(p) mirrors metric(1 − p); bias flips sign; within MC error |
| C6 | IS diagnostics | share of runs failing ESS or k̂, per cell |

### Step 1 — Baseline: probit model, probit truth — done (commit 21db59f)
- **Question:** in the simplest correct case, how reliable and how precise are the tail estimates, and how fast do they improve with n?
- **Truth:** probit, median 0, IQR 1
- **Model / prior:** P0 (shape fixed at probit: T₀ = 2.412, S = 0) + LS-Q (D2)
- **Outputs:** table (p ∈ {0.05, 0.5, 0.95} × n); quantile profile figure; note < 10 lines

### Step 2 — Cost of flexibility: SAS with prior R, probit truth — done (commit 1670960)
- **Question:** when probit is true, what does estimating the shape (T, S) cost?
- **Change from Step 1:** model SAS, shape prior R (log(T − 2) ~ N(−0.886, 0.806²), atanh S ~ N(0, 0.280²)); everything else the same
- **Outputs:** same table and figure, Step 1 overlaid
- **Surprise:** tail medians pushed outward, growing with n (q₀.₉₅ +0.023 ± 0.006 at n = 100). The Step 3 posterior-of-T check ruled out T moving outward (posterior ≈ prior), so that is not the cause. Explained at n = 100 by the T–IQR trade-off (Step 4c B); a small bias at n = 20 remains unexplained

### Steps 3–4 — v2, approved by Tal 2026-12-21 — done (Step 3a d0a6f6e, Step 3 3a099f3, Step 4 ac5f196)

**Common to Steps 3–4**
- **Prior set (11):** P0, R, R-wide-S, P-C-P, P-C-H, P-C-L, P-R-H, P-R-L, P-D-P, P-Sym, P-Dir (Prior Plan §4 Step 5, §7.2 #6)
- **Truths in standard units:** each truth rescaled to median 0, IQR 1. True quantiles q_p(true) come from the true curve itself, not its SAS fit, so SAS's representability gap (Prior Plan §7.2 #10) shows up as bias
- **Same for every truth:** Bruceton start at 0, step 0.74; LS-Q prior m ~ N(0, 0.25²), log IQR ~ N(0, 0.25²)
- **Same datasets for every prior:** dataset stream depends on (truth, n, rep) only, so prior comparisons are paired
- **Grid, metrics, quantiles:** as D3–D5

**Step 3a — resampling step (Rotem / Kaplan), built and checked before Step 3 — done (commit d0a6f6e)**
- **Why:** concentrated or mis-centred priors may leave too few prior draws where the likelihood is (Step 0 C6: up to 3% failures when the truth sits in the prior's tails)
- **When:** only after IS fails at M × 5 (ESS < 400 or k̂ > 0.7)
- **Method:** fit mean and covariance of the weighted draws in z = (log(T−2), atanh S, m, log IQR). Draw M fresh from the proposal g = 0.9 · N(mean, 2 · cov) + 0.1 · prior. Weights ∝ prior · L / g. Repeat at most 3 times; flag the run if it still fails
  - *(changed 2026-12-22, Tal, after Step 4c C1)* After the first round that passes, always run one more round, fitted the same way; its result is the one used, and it must pass too. Step 3a itself was checked without this extra round
  - The 0.1 prior share keeps the weights bounded where g is thin
- **Checks:**
  - R1: on runs where plain IS passes, resampled = plain IS (no bias, same rule as C3)
  - R2: on failed runs from the worst cell, resampled = MCMC (same rule as C3)
  - R3: every run counted as plain / resampled / flagged, per cell
- **Result:** R1–R3 pass (7/7 rules). Resampled = plain IS and = MCMC; all 26 Step 0 failures fixed in 1 round, 0 flagged. Rounds 2–3 never needed

**Step 3 — Full prior set × probit truth — done (commit 3a099f3)**
- **Question:** with the simplest truth, how do the 11 priors compare in coverage and width, per tail?
- **Reused:** P0 = Step 1, R = Step 2 (same datasets)
- **Expected:**
  - Probit-centred priors (P-C-P, R, R-wide-S, P-D-P, P-Sym) keep coverage ≥ 90%, wider in the order of their spread
  - Mis-centred ones (P-C-H, P-C-L, P-R-H, P-R-L, P-Dir) under-cover a tail, worst when concentrated, little change with n (shape barely updates)
- **Added (Tal, 2026-12-21):** posterior of T vs. its prior at n = 100 under R, to explain the Step 2 outward tail bias; reuses the Step 2 runs
- **Outputs:** table (prior × n × p ∈ {0.05, 0.5, 0.95}); coverage and width per prior vs. n (one panel per tail); posterior-vs-prior T figure (R, n = 100); profile figures in the appendix
- **Result:** probit-centred priors as expected (coverage ≥ 0.94; q₀.₉₅ width at n = 100 from 0.82 (P-C-P) to 2.21 IQR (P-D-P)). Of the mis-centred concentrated priors, P-C-L under-covers both tails (0.749 at n = 100); P-C-H only at q₀.₀₁/q₀.₉₉ (0.77 / 0.78)
- **Surprise (against Expected):** for mis-centred priors coverage falls with n, not flat: the data pin median and IQR, the shape bias stays. T's posterior under R ≈ its prior, so it does not explain the Step 2 bias

**Step 4 — Full prior set × non-probit truths — done (commit ac5f196)**
- **Question:** does the prior study's Step 7 class (truth in the prior's central 50% / central 90% / outside) predict posterior coverage per tail?
- **Truths (12):** logistic, cloglog, lognormal, Beta(5,8), SAS-light, SAS-heavy, SAS-heavy-skew + E7 supplementary Gamma(2), Weibull(1.5), InvGauss(1), t₃, Beta(2,5)
- **Main outputs:**
  - Coverage heat maps: prior (rows) × truth (columns), one per tail (q₀.₀₅, q₀.₉₅), at n = 20 and n = 100. Step 7 class written in each cell
  - Coverage vs. Step 7 class: one point per prior–truth pair
- **Appendix:** width and bias heat maps; profile figures
- **Size and runtime:** 12 × 11 × 4 × 1,000 = 528,000 IS runs, about 2 h on two cores. Run per truth as resumable shards (≈ 9 min each); no change to the grid. Actual: 47 min on 4 workers. Shards (131 MB) not committed; `step4_run.py` regenerates them
- **Result:** the class predicts coverage mostly in one direction. Central 50%: all pairs ≥ 0.93. Central 90%: median 0.92–1.00, worst 0.79. Outside: anywhere from about 0 to 1, median 0.62 / 0.74 (q₀.₀₅ / q₀.₉₅) at n = 100, and worse as n grows. Best trade-off: R-wide-S (median 0.95, width 1.31 IQR)
- **Surprise:** skewed truths (InvGauss, SAS-heavy-skew) leave q₀.₉₅ biased −0.5 to −1.4 IQR under every prior (n = 100); not a SAS-family gap. Outside pairs often cover well in the tail whose own percentile is inside the prior's 90%: a per-tail class may predict better (tested in Step 4b)

**Step 4b — per-tail class (extension, no new simulation) — done, results approved 2026-12-22**
- **Question:** does each tail's own position in the prior predict that tail's coverage better than the pair class (worse of the two tails)?
- **Definition:** same cut-offs as Step 7, one tail at a time. q₀.₀₅ uses the prior percentile of the truth's R₀₅; q₀.₉₅ uses that of R₉₅. Central 50% = percentile in [0.25, 0.75]; central 90% = in [0.05, 0.95] but not in the central 50%; otherwise outside. P0 left out, as before
- **Input:** committed tables only (`e7_matrix.csv` percentiles, `step4_metrics_full.csv` coverage)
- **Compare, pair class vs. per-tail class, per tail and n:** median and worst coverage per class; *false alarms* = share of outside cells not under-covering; *missed failures* = share of inside cells (central 50% or 90%) under-covering. Under-covering = coverage below 90% − 2 SE (0.881)
- **Checks:** B1 the worse of the two per-tail classes equals the Step 7 class in all 120 pairs; B2 pair-class medians equal the committed `step4_class_summary.csv`; B3 120 cells per tail and n, none missing
- **Outputs:** table, figure (coverage vs. class, pair next to per-tail), checks table, note < 10 lines
- **Result:** B1–B3 pass. At n = 100 (q₀.₀₅ / q₀.₉₅): false alarms 20% → 7% / 30% → 2%; missed failures 12% → 11% / 2% → 13%; cells on the wrong side 20 → 11 / 22 → 11 of 120. Central 50% has no under-covering cell at any n. The new misses at q₀.₉₅ are central 90% cells, mostly right-skewed truths high in the prior

**Step 4c — closing the open tests — done, results approved 2026-12-22 (PR #3)**

*A. Right-skew test*
- **Question:** is q₀.₉₅ too low for InvGauss(1) and SAS-heavy-skew (Step 4) because every prior is centred on a less skewed, lighter-tailed curve?
- **Why two priors:** both truths are heavy-tailed as well as skewed (InvGauss T = 3.12, S = 0.83; SAS-heavy-skew T = 3.0, S = 0.6), so one prior could not separate the two causes
- **New priors (R's spreads: sd 0.806 on log(T − 2), sd 0.280 on atanh S):** X-Skew, centre S = 0.75, T = T₀ = 2.412 (prior median of R₉₅ = 1.72); X-Skew-H, centre S = 0.75, T = 3.0 (prior median of R₉₅ = 2.35). True R₉₅: 2.60 and 2.21; R's prior median: 1.22
- **Runs:** 2 truths × 2 new priors × 4 n × 1,000, on the Step 4 datasets; prior R rerun on the same datasets with its Step 4 random streams, for paired comparison. Everything else as Step 4
- **Reading (q₀.₉₅ bias at n = 100, per truth and new prior):** reduction = 1 − |bias| / |bias under R|. At least 75%: centring is the cause; under 25%: it is not; in between: part of the cause. X-Skew vs. X-Skew-H separates skew from tail weight. If centring is not enough, the next suspect is how little the Bruceton data say about the tail (Step 4 already ruled out a SAS-family gap)
- **Limit:** these priors are built around the two truths. They diagnose the cause; they do not join the prior set

*B. Step 2 outward bias*
- **Question:** does the trade-off between T and the IQR push the tail medians outward under a probit truth?
- **Change from Steps 2–3:** IQR fixed at the truth (sd of log IQR = 0); the median keeps its prior
- **Runs:** probit truth, Step 1 datasets, priors R and P-Sym (largest bias), 4 n × 1,000; compared per dataset with the Step 2–3 runs
- **Reading (q₀.₀₅ and q₀.₉₅ bias at n = 100):** within 2 SE of zero: the trade-off explains it. Otherwise: report the bias as small and unexplained, with the share removed

*C. Resampling rounds 2–3*
- **Question:** is the resampling step still right when one round is not enough?
- **Runs:** probit truth, Bruceton from the true median as always, prior R, n = 100. The prior on the median is centred 3, 4, 5, 6 prior sds (0.75, 1.0, 1.25, 1.5 IQR) below the true median; 100 datasets each
- **Compare:** the first 10 runs (by offset, then dataset) that needed round 2 or 3 and passed, against MCMC, as in Step 3a R2
- **If no run needs round 2:** record that and close the question. Flagged runs are counted and reported; correct flagging is not a failure

**Checks (all must pass)**
- A1: R rerun reproduces the committed Step 4 metrics for both truths (to the precision stored)
- A2, B1: same datasets across the priors compared (data hash)
- A3, B2: 0 flagged runs; every run counted once as plain / resampled / flagged
- B3: the IQR is exactly 1 in every draw of the fixed-IQR runs
- C1: resampled = MCMC, z-tests against Monte Carlo SE, Bonferroni 5% over all tests; MCMC R-hat ≤ 1.01 (only if some run needed round 2 or 3)
- C2: every run counted once, per offset; no run failing ESS ≥ 400 or k̂ ≤ 0.7 left unflagged

- **Result (approved by Tal 2026-12-22; PR #3, note `notes/step4c_note.md`; all checks pass):**
  - *A:* centring is a large part of the cause, not all of it. q₀.₉₅ bias removed vs. R at n = 100: InvGauss 31% (X-Skew) / 67% (X-Skew-H); SAS-heavy-skew 53% / 75.1% ± 2.0% (on the 75% line, and the bias turns positive, +0.19 IQR). Both skew and tail weight matter. Coverage under X-Skew-H ≥ 0.99, at 2.5–3 times R's width. What is left for InvGauss grows with n (−0.25 → −0.38 IQR); next suspect, not tested: how little the Bruceton data say about the tail. The older E9 pilot points the same way: with some trials in the tail, the bias on a right-skewed truth fell by roughly half (pilot, n = 30; study report §9)
  - *B:* at n = 100 the T–IQR trade-off explains the bias under R (q₀.₉₅ +0.023 → +0.001 ± 0.004); under P-Sym about a third remains (+0.055 → +0.018 ± 0.007). At n = 20 a small bias remains under R too (+0.017 ± 0.0045), source unknown
  - *C:* rounds 2–3 are right (max |z| 3.49, limit 3.91). The first version failed C1 (4.78): runs that stopped after round 1 could be about 1.3% too narrow. Fix: one more round after the first pass (Step 3a). Step 4 rerun in full with it: coverage changes by at most 0.001, class summaries unchanged. Limitation: round 3 barely tested, 6-sd offsets not compared with MCMC

**Dropped (Tal, 2026-12-22):** SBC coverage of the 26 resampled Step 0 runs: too few to measure coverage, and 14 of them already match MCMC (Step 3a R2)

**Step 4d — wrong first guess — done, results approved 2026-12-23 (PR #4)**
- **Question:** does the rule "central 50% = trust" survive when the first guess of the median or the IQR is wrong? In Steps 1–4c the location–scale prior and the design were centred on the truth
- **Change from Step 4:** one guess at a time is wrong. The prior and the design use the same wrong guess, as in a real experiment
  - Median guess off by ±0.25 (1 prior sd) or ±0.5 IQR (2 sd): moves the prior centre and the Bruceton start
  - IQR guess × exp(±0.25) = 0.78 / 1.28 (1 sd) or × exp(±0.5) = 0.61 / 1.65 (2 sd): moves the prior centre and the step (0.74 × guessed IQR)
- **Priors:** R, R-wide-S. **Truths:** probit, logistic, Beta(2,5), Gamma(2). **Grid:** 4 n × 1,000
- **Size:** 8 shifts × 4 truths × 2 priors × 4 n × 1,000 = 256,000 runs, plus 8,000 for D1; about 25 min on 4 workers
- **Baseline:** committed centred results (Steps 2–4). Units stay the true IQR. The class does not change: it depends on the shape prior only
- **Expected (rough normal approximation):** 1 sd off: coverage near 0.90, against 0.93–0.98 when centred. 2 sd off: roughly 0.5–0.8, worst at small n
- **Reading, 1 sd:** the rule fails if any central 50% tail cell (q₀.₀₅, q₀.₉₅) has coverage below 0.868 = 0.90 − 3.42 SE (one-sided Bonferroni 5% over 160 cells). **2 sd:** descriptive, shows where trust breaks. Median coverage reported for both
- **Checks:**
  - D1: zero shift with the original random streams reproduces the committed metrics at n = 100 (4 truths × 2 priors × 1,000), to the precision stored
  - D2: both priors see the same datasets (data hash)
  - D3: every run counted once as plain / resampled / flagged; 0 flagged
  - D4: probit and logistic: low median guess at p mirrors high median guess at 1 − p; under a wrong IQR guess p mirrors 1 − p. z-tests on per-dataset differences, Bonferroni 5%
- **Outputs:** table, figure (coverage vs. shift, per tail and the median), checks table, note < 10 lines
- **Added to the Step 4 and 4b notes, no new runs (n = 100, P0 left out; under-covering = below 0.881):**
  - Median: 40 of 120 pairs under-cover at q₀.₅, all in the outside class (pair class)
  - Tails: 62 of 120 under-cover at q₀.₀₅ and 50 of 120 at q₀.₉₅; estimates mostly too low (56 of 62, 42 of 50)
  - Per-tail class applied further out (R₀₅ class to q₀.₀₁, R₉₅ class to q₀.₉₉): 3 of 78 central 50% cells under-cover, worst 0.82
- **Result (approved by Tal 2026-12-23; note `notes/step4d_note.md`; D1–D4 pass, 0 flagged):**
  - *1 sd off:* the rule survives. None of the 160 cells is below 0.868; worst 0.965 (median wrong), 0.930 (IQR wrong)
  - *2 sd off, median wrong:* the tails still hold (worst 0.922)
  - *2 sd off, IQR wrong:* the rule breaks. 41 of 80 tail cells under-cover, worst 0.667; median over cells 0.82 at n = 20, 0.90 at n = 100. R-wide-S helps only partly (worst 0.724)
  - *Median (q₀.₅):* hurt by a wrong median guess. 1 sd: worst 0.750, 15 of 64 cells under-cover; 2 sd: typically 0.75, worst 0.511, 57 of 64. A wrong IQR guess matters less (worst 0.849)
- **Limits:** one guess wrong at a time; prior and design move together, so their effects are not separated. The central 50% tail cells come only from probit, logistic and the upper tail of Beta(2,5), so the rule is not tested here for strongly skewed truths

**Step 4e — probit vs. flexible model, side by side — done, results approved 2026-12-23 (PR #5)**
- **Question:** when the truth is not probit, how much more reliable are the tail intervals under the flexible model than under the probit assumption, and at what width?
- **Compare:** P0 vs. R and R-wide-S, on the 12 Step 4 truths, per tail (q₀.₀₅, q₀.₉₅), all 4 n. Right-skewed truths (InvGauss, SAS-heavy-skew) first: there q₀.₉₅ is too low under every prior, so check whether the flexible model still does better than probit
- **Metrics:** coverage, width, bias
- **Input:** committed Step 4 results (P0 is one of the 11 priors, on the same datasets); no new simulation
- **Reference:** the cost when probit is true (Steps 1–2)
- **Already known (Step 4 note, all 12 truths and both tails together, n = 100):** median coverage P0 0.67, R 0.90, R-wide-S 0.95; tail cells not under-covering 29% / 54% / 83%; mean width 0.73 / 1.11 / 1.31 IQR
- **Result (approved by Tal 2026-12-23; PR #5, note `notes/step4e_note.md`; E1–E3 pass):**
  - *Gain:* the flexible model is never clearly worse than probit in any truth, tail or n. Tail cells not under-covering at n = 100: P0 7, R 13, R-wide-S 20 of 24
  - *Price:* width vs. P0 when probit is true: 1.5 (R), 1.8 (R-wide-S). In 7 of the 24 cells P0 already holds; there flexibility only adds width (1.5–2.0 times)
  - *Right-skewed truths, q₀.₉₅, n = 100:* better than probit, still under-covering. P0 / R / R-wide-S: InvGauss 0.01 / 0.21 / 0.67, SAS-heavy-skew 0.05 / 0.49 / 0.81
  - *With n:* the gain grows because probit gets worse. Median coverage n = 20 → 100: P0 0.91 → 0.67, R 0.99 → 0.90, R-wide-S 0.99 → 0.95
- **Limits:** the counts depend on the 12 truths chosen; the first guess is centred on the truth (see Step 4d); no paired SEs, because the per-run shards are not committed

### Later steps (outline only)
5. Truths fitted to real data (Dror 20 tests, AWE 79 tests; check R package `oneshot`)
6. Real-data case study: where the priors agree or split, per tail

**Add-ons (proposed, not scheduled):** Felix's IQR-prior centring; Bruceton start offset; other designs (3pod, Rotem); focus on q₀.₉₉ / q₀.₀₁ if 0.95 results are too similar across priors.

---

## 5. Execution protocol
- One step per turn; stop for Tal's approval after each
- Each step delivers: code, table, figure, checks table, note < 10 lines (question → computed → result → surprises)
- Reuse `prior_study/core.py` for SAS math; new folder `posterior_study/`
- One global seed + per-step offset; record the git commit with each run
- No analyses outside the plan; propose extras in the step note
- Commit only when Tal asks

---

## Next action
See `NEXT.md` in the repo root: it holds the one approved task, if there is one.
Open items: Step 5 needs detailing in the master plan, and the Dror and AWE data in the repo. Earlier review items: `notes/handoff_2026-12-22.md`.
