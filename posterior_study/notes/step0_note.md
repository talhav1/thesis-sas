# Step 0 — verification (2026-12-20)

- **Question:** are the data generator, the IS posterior (M = 20,000) and the coverage machinery correct? Table: `tables/step0_checks.csv` — all checks pass.
- **C1, C2, C5:** generator correct; IS vs exact grid for P0 within 0.019 IQR; probit symmetry holds (max |z| 2.2 over 104 tests).
- **C3 (rule changed 2026-12-20, Tal):** IS is unbiased vs MCMC (max z 2.5 < 3.31), and MCMC agrees with a 2M-draw IS to 0.004 IQR. One run at M = 20,000 scatters by up to 0.067 IQR at q₀.₀₁ (≤ 3% of the interval width) — noise, not bias.
- **C4:** first run had 1 of 72 cells just out (R, n = 40, p = 0.01: 0.869). The declared confirmation (R cells, fresh seed stream) has all 36 cells inside 0.872–0.928 (range 0.875–0.911). P0 clean in both.
- **C6:** at M = 20,000, ≤ 3% of SBC runs fail ESS/k̂ and 26 of ~16,000 runs still fail after M × 5, all in SBC (truths from the prior's tails). In the Steps 1–2 setting (C5) the fail rate is ≤ 0.2% and none are flagged. Rotem's resampling step is not built yet; it will be needed for Step 4 (mismatched truths).
- **Surprise:** Bruceton with step 0.74 IQR visits only 4–5 distinct stresses even at n = 100, so the tail quantiles lean on the shape prior, not on data near the tail.
- **Design choice in C4:** Bruceton start and step come from the prior's centre (not the drawn truth), so the design is ignorable. That is the same design as Steps 1–2.
