# Step 4c — closing the open tests (2026-12-22)

**Status: all checks pass. C1 failed at first; fixed in the code with Tal's approval (one more round after the first pass), pass rule unchanged.**
Checks `tables/step4c_checks.csv`; ± is one Monte Carlo SE. The shared code change (`post.prior_moments` accepts another prior median or a fixed IQR) leaves earlier steps unchanged: Steps 1–2 in full and samples of Steps 0, 3 and 3a rerun identically; Step 4 is covered by A1.

## A. Right-skew test
- **Question:** is q₀.₉₅ too low for InvGauss(1) and SAS-heavy-skew because every prior is centred on a less skewed, lighter-tailed curve? 24,000 runs; `step4c_a_skew.py`, `tables/step4c_a_table.csv`, `figs/step4c_a_skew.png`. A1–A3 pass (the R rerun equals Step 4 at all stored digits; 0 flagged).
- **InvGauss(1), n = 100: part of the cause under both priors.** Bias −1.147 ± 0.010 (R) → −0.793 ± 0.011 (X-Skew, 31% removed) → −0.381 ± 0.013 (X-Skew-H, 67% ± 1%).
- **SAS-heavy-skew, n = 100:** −0.761 ± 0.009 (R) → −0.356 ± 0.010 (X-Skew, 53%: part of the cause) → +0.190 ± 0.013 (X-Skew-H, 75.1% ± 2.0%: "centring is the cause").
- **That last reading is borderline:** it sits on the 75% line, and the bias has changed sign (the prior now overshoots).
- **Skew vs tail weight:** both matter. Skew alone removes 31% / 53%; the heavier tail adds 36 / 22 points. As expected, X-Skew-H beats X-Skew.
- **Coverage of q₀.₉₅, n = 100:** InvGauss 0.21 → 0.78 → 0.99; SAS-heavy-skew 0.49 → 0.98 → 1.00. The price is width: 1.2 → 1.8–2.0 → 2.9–3.6 IQR.
- **Surprise:** for InvGauss under X-Skew-H the bias grows with n (−0.246 → −0.381). By the plan's rule, the next suspect is how little the Bruceton data say about the tail (not tested).

## B. Step 2 outward bias
- **Question:** does the T–IQR trade-off push the tail medians outward under a probit truth? IQR fixed at 1, 8,000 runs; `step4c_b_iqr.py`, `tables/step4c_b_table.csv`, `figs/step4c_b_iqr.png`. B1–B3 pass (0 flagged).
- **Prior R, n = 100: the trade-off explains it (at this n; see below for n = 20).** Bias q₀.₀₅ −0.023 → −0.002 ± 0.004, q₀.₉₅ +0.023 → +0.001 ± 0.004 (94% removed, ± 15–16%).
- **Prior P-Sym, n = 100: small and partly unexplained.** ∓0.055 → −0.018 / +0.018 ± 0.007, about 2.6 SE from zero; 68% ± 8% removed.
- **Surprise:** under R the effect appears only at larger n; at n = 20 fixing the IQR changes nothing (+0.019 → +0.017 ± 0.0045 at q₀.₉₅, still 3.8 SE from zero), so a small bias there has another, unknown source. *(Reworded in review, 2026-12-22.)*

## C. Resampling rounds 2–3
- **Question:** is resampling still right when one round is not enough? `step4c_c_rounds.py`, `tables/step4c_c_table.csv`, `figs/step4c_c_rounds.png`. Rounds 2–3 were needed: 0, 0, 33 and 89 of 100 runs at 3, 4, 5, 6 sds; 2 runs flagged, both at 6 sds and correctly. C2 passes.
- **Yes, after a fix.** Resampled = MCMC: max |z| 3.49, limit 3.91 (540 tests, 10 datasets, all at 5 sds; MCMC R-hat 1.000); max difference 0.009 IQR. Replicates that needed round 2–3: max |z| 2.91.
- **Surprise, the first version failed C1 (max |z| 4.78),** because of runs that stopped after round 1, not rounds 2–3. With plain IS at ESS of about 5, the first proposal is poor; round 1 could still pass ESS and k̂ with intervals 1.3% ± 0.15% too narrow (`step4c_c_diagnose.py`, `tables/step4c_c_diagnosis.csv`, old version).
- **Fix:** `post.resample` always runs one more round after the first pass. The MCMC reference was reused, since it does not depend on the resampler. Step 3a keeps the old version (`extra=0`), so it still reproduces.
- **Effect on earlier results:** negligible. Step 3 had no resampled runs. Step 4 was rerun in full (40 of 528,000 runs resampled, 0 flagged): 17 of 528 cells change, coverage by at most 0.001, width by 0.0004 and bias by 0.0001 IQR; coverage at q₀.₀₅, q₀.₉₅ and the Step 4 and 4b class summaries do not change. All Step 4, 4b and 4c checks pass.
- **Not covered:** the "first 10" rule picks only 5-sd runs, so round 3 is barely tested (13 of 1,000 replicates) and 6 sds not at all.

## Choices the spec left open
- A: SE of the reduction by the delta method on paired errors. "Precision stored" = the 6 digits in `step4_metrics_full.csv`.
- C: the same Step 1 datasets (n = 100, rep 0–99) at every offset.
- C: two replicate groups per dataset under one Bonferroni limit, fixed before seeing any comparison: 100 that needed round 2–3, and the first 100 of any round (as Step 3a R2; flagged ones left out and counted).
- C: half the MCMC chains start from the shifted prior, half from R centred at the truth (Step 3a used plain IS draws, too few here).
