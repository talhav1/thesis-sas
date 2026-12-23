# NEXT: the one task for Claude Code

**Status: DONE, WAITING FOR REVIEW**

Status is one of: `NO APPROVED TASK` · `APPROVED (date)` · `DONE, WAITING FOR REVIEW`.
Code starts only when it says `APPROVED`. Only Tal approves; the spec is written in the claude.ai Project.

## Task
- **Step:** 4d — wrong first guess
- **Question:** does the rule "central 50% = trust" (Step 4b) survive when the first guess of the median or the IQR is wrong?
- **What changes** (from Step 4; everything else stays the same): one guess at a time is wrong, and the prior and the design both use it.
  - Median guess g = ±0.25 or ±0.5 IQR (1 or 2 prior sds): prior m ~ N(g, 0.25²), Bruceton start x1 = g
  - IQR guess k = exp(±0.25) or exp(±0.5): prior log IQR ~ N(log k, 0.25²), step d = k × `STEP_D`
- **Settings:**
  - Truths: probit, Logistic, Beta(2,5), Gamma(2), standardized as in Step 4. Priors: R, R-wide-S. n = 20, 40, 60, 100; 1,000 datasets per cell
  - 8 shifts × 4 truths × 2 priors × 4 n × 1,000 = 256,000 runs, plus 8,000 for D1; resumable shards, not committed
  - IS with the current resampling step (one extra round). Bias and width stay in units of the true IQR
  - Datasets: the original (truth, n, rep) data streams (Step 1 for probit, Step 4 for the others) at every shift. IS streams: a new, unused seed offset
  - `post.prior_moments` needs an optional prior mean for log IQR (it already takes `m0`). Defaults must leave earlier steps unchanged
  - Baseline: committed centred metrics (probit: Step 2 for R, Step 3 for R-wide-S; others: Step 4). Class: `tables/step4b_cells.csv`; probit counts as central 50% in both tails
- **Expected result:** 1 sd off: coverage near 0.90 (centred: 0.93–0.98). 2 sd off: roughly 0.5–0.8, worst at small n. From a rough normal approximation.
- **Reading:**
  - 1 sd: the rule fails if any central 50% tail cell (p = 0.05, 0.95) has coverage below 0.868 = 0.90 − 3.42 SE (one-sided Bonferroni 5% over 160 cells)
  - 2 sd: descriptive, shows where trust breaks. A low coverage is a result, not a failed check
  - Report coverage at p = 0.5 for both
- **Checks and pass rules:**
  - D1: zero shift with the original random streams reproduces the committed metrics at n = 100 (4 truths × 2 priors × 1,000), to the precision stored
  - D2: both priors see the same datasets (data hash)
  - D3: every run counted once as plain / resampled / flagged; 0 flagged
  - D4: probit and Logistic: metric(p) under a low median guess mirrors metric(1 − p) under the high one; under a wrong IQR guess, p mirrors 1 − p. z-tests on per-dataset differences, Bonferroni 5% over all tests
- **Deliver:** code, table, figure (coverage vs. shift; panels q₀.₀₅, q₀.₅, q₀.₉₅), checks table, note < 10 lines (`posterior_study/notes/step4d_note.md`)
- **Also, no new runs:** recompute from the committed tables and add to the notes (n = 100, P0 left out, under-covering = below 0.90 − 2 SE = 0.881). If a number differs, stop and tell Tal.
  - `step4_note.md`: median under-covers in 40 of 120 pairs, all in the outside pair class
  - `step4_note.md`: 62 of 120 pairs under-cover at q₀.₀₅ and 50 of 120 at q₀.₉₅; the estimate is too low in 56 of the 62 and 42 of the 50
  - `step4b_note.md`: per-tail class applied further out (R₀₅ class to q₀.₀₁, R₉₅ class to q₀.₉₉): 3 of 78 central 50% cells under-cover, worst 0.82
- **Not in this task:** both guesses wrong at once; other priors, truths or designs; Step 5; changing the class or the trust rule
- **Commit:** on a new branch, with a draft PR; do not merge

## How the loop works
1. **Project:** Tal and Claude agree on the task, fill in the section above and set `APPROVED`.
2. **Claude Code:** Tal says "do NEXT.md". Code does only this task, writes the note, sets `DONE, WAITING FOR REVIEW`, commits as the Commit line says, and stops.
3. **Project:** Tal says "review it". After approval: merge, update the plan and `Current_State.md`, and reset this file to `NO APPROVED TASK`.

If something in the task is unclear or a check fails in a way the task does not cover, Code stops and asks Tal.
