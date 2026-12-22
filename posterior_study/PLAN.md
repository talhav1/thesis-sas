# Posterior Study — Plan (v2, 2026-12-21; v1 2026-12-20)

*Copy of the claude.ai Project doc `claude/Posterior_Study_Plan.md`, made 2026-12-21 so Claude Code can read it. The Project doc is the master; if they differ, ask Tal.*
*Status update 2026-12-22 (Claude Code, for Tal to copy to the master): Steps 3a, 3, 4 marked done with commits and results; Step 4b done and approved; Step 2 surprise, Step 4 runtime and Next action updated. Summary: `notes/handoff_2026-12-22.md`.*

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
- **Surprise:** tail medians pushed outward, growing with n (q₀.₉₅ +0.023 ± 0.006 at n = 100). The Step 3 posterior-of-T check ruled out T moving outward (posterior ≈ prior); the mechanism is still open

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

**Right-skew test — proposed 2026-12-22, not approved or run**
- **Question:** is q₀.₉₅ too low for strongly right-skewed truths (Step 4) because every prior is centred on a less skewed curve?
- **Change from Step 4:** one added prior centred on strong right skew (centre and spread to be set before approval); truths InvGauss and SAS-heavy-skew only; same datasets, everything else the same
- **Reading:** if the q₀.₉₅ bias mostly disappears, the cause is centring; if it stays, centring is not enough and the next suspect is what the Bruceton data can tell about the tail (Step 4 already ruled out a SAS-family gap)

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
Open items: Step 5 needs detailing in the master plan, and the Dror and AWE data in the repo; the right-skew test needs its prior's centre and spread. Earlier review items: `notes/handoff_2026-12-22.md`.
