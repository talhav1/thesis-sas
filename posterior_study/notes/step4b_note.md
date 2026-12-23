# Step 4b — per-tail class (2026-12-22, approved by Tal 2026-12-22)

- **Question:** does each tail's own position in the prior predict that tail's coverage better than the pair class (worse of the two tails)? No new simulation. `step4b_tail_class.py`; tables `step4b_summary.csv`, `step4b_cells.csv`; figure `figs/step4b_tail_class.png`; checks `step4b_checks.csv` 3/3 pass. P0 left out.
- **Mostly yes (n = 100, q₀.₀₅ / q₀.₉₅):** cells on the wrong side fall from 20 / 22 to 11 / 11 of 120.
- **"Outside" now nearly always means failure:** false alarms 20% → 7% and 30% → 2%; median coverage of outside cells 0.58 / 0.50 (was 0.62 / 0.74).
- **Central 50% stays safe:** no under-covering cell at any n, with more cells (34 / 44, was 24).
- **Cost, upper tail only:** missed failures 12% → 11% at q₀.₀₅ but 2% → 13% at q₀.₉₅. All are central 90% cells; worst 0.52 (P-Sym × InvGauss, R₉₅ percentile 0.89). Of the 10 at q₀.₉₅, 9 are InvGauss, SAS-heavy-skew, Lognormal or Gamma(2) (all right-skewed) at percentile 0.78–0.95: the prior allows the long tail but its centre pulls the estimate in.
- **At n = 20 it separates less well:** q₀.₉₅ false alarms are still 27%, because wide intervals hide the bias.
- **Limits:** cells share truths and priors, so they are not independent and the shares carry no standard error. Same catalog as Step 4 (7 of 12 truths right-skewed).
- **Added 2026-12-23 (Step 4d task, from the committed tables; n = 100):** the per-tail class applied further out (R₀₅ class to q₀.₀₁, R₉₅ class to q₀.₉₉): 3 of 78 central 50% cells under-cover, worst 0.82 (t3 × R-wide-S, q₀.₉₉).
