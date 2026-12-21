# Step 1 — baseline: probit model (P0) × probit truth (2026-12-21)

- **Question:** in the simplest correct case, how reliable and precise are the tail quantiles, and how fast do they improve with n?
- **Computed:** 1,000 Bruceton datasets per n ∈ {20, 40, 60, 100}, IS posterior (M = 20,000), 9 quantile levels. Table `tables/step1_table.csv`, all levels `tables/step1_metrics_full.csv`, figure `figs/step1_profile.png`. Checks `tables/step1_checks.csv`: all pass (0 IS failures, min ESS 951, max k̂ 0.43; symmetry max |z| 1.6 < 3.30; prior width exact to 0.02%; 0 degenerate datasets).
- **Coverage:** above 90% everywhere, falling with n toward 90% — q₀.₉₅: 0.995 (n = 20) → 0.959 (n = 100); median 0.986 → 0.940 (SE ≤ 0.008). Expected: the prior is centred on the truth.
- **Width (IQR units):** q₀.₉₅ 1.08 → 0.73, median 0.57 → 0.32. From n = 20 to 100 the tail width falls by 32%, the median width by 43% (1/√5 would be 55%): tails improve slowest.
- **Bias:** ≤ 0.017 IQR in every cell, mostly within 2 SE of 0.
- **Shrinkage:** at n = 100 the q₀.₉₅ interval is still 55% of its prior width (median 39%, q₀.₉₉ 58%): the LS prior (sd 0.25) still carries much of the tail interval.
- **Surprise:** none against the plan's expectation. Bruceton visits only 4–5 distinct stresses, all near the median — the likely reason tails shrink slowly.
- **Proposed (not run):** Step 2 reuses the same datasets (dataset stream depends only on n, rep), so Step 1 vs Step 2 is a paired comparison.
