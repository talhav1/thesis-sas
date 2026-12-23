# Step 2 — cost of flexibility: SAS + shape prior R × probit truth (2026-12-21)

- **Question:** when probit is true, what does estimating the shape (T, S) cost?
- **Computed:** Step 1's 1,000 datasets per n, refitted with SAS + prior R (IS, M = 20,000); paired per dataset. Table `tables/step2_table.csv`, all levels `tables/step2_metrics_full.csv`, figure `figs/step2_profile.png` (Step 1 dashed). Checks `tables/step2_checks.csv`: all pass (0 flagged, 1 escalated; min ESS 503, max k̂ 0.57; same datasets as Step 1; symmetry max |z| 2.1 < 3.30; prior width within 0.1%).
- **Width:** median almost free (ratio SAS / probit 1.01–1.05); tails cost 38–51% at q₀.₀₅/q₀.₉₅ and 87–115% at q₀.₀₁/q₀.₉₉ (SE ≤ 0.004).
- **The cost grows with n:** q₀.₉₅ ratio 1.38 (n = 20) → 1.51 (n = 100). Data pin the median and IQR, not the shape: q₀.₉₅ width falls 26% from n = 20 to 100 (probit: 32%), q₀.₉₉ only 20%.
- **Coverage:** still above 90% everywhere; tails 0.976–0.994 vs 0.959–0.995 in Step 1 (paired gain up to +0.027 at n = 100).
- **Bias:** tail medians pushed outward, growing with n: q₀.₉₅ +0.023 ± 0.006, q₀.₀₁ −0.035 ± 0.009 at n = 100 (Step 1: ~0). Posterior-median error at q₀.₀₁ is 0.04 IQR larger than probit's per dataset.
- **Shrinkage:** tails barely shrink — q₀.₉₅ 0.85 → 0.63, q₀.₉₉ 0.89 → 0.72 (n = 20 → 100): the tail interval is mostly the shape prior.
- **Surprise:** the outward bias. R is centred at probit in log(T − 2), so T's prior is right-skewed (heavier tails more likely than lighter), and the data cannot correct it with 4–5 stresses near the median.
- **Correction (2026-12-23):** the explanation in the line above is wrong. Step 3 showed that T's posterior stays at its prior, so T does not move outward. Step 4c (B) showed that the trade-off between T and the IQR causes the bias at n = 100 (it disappears with the IQR fixed). A small bias at n = 20 is still unexplained.
- **Proposed (not run):** check that the outward bias comes from the prior's skew in T, e.g. the posterior of T vs its prior at n = 100.
