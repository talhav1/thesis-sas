# NEXT: the one task for Claude Code

**Status: DONE, WAITING FOR REVIEW**

Status is one of: `NO APPROVED TASK` · `APPROVED (date)` · `DONE, WAITING FOR REVIEW`.
Code starts only when it says `APPROVED`. Only Tal approves; the spec is written in the claude.ai Project.

## Task
- **Step:** 4e — probit vs. flexible model, side by side
- **Question:** when the truth is not probit, how much more reliable are the tail intervals under the flexible model than under the probit assumption, and at what width?
- **What changes:** nothing is simulated. This is a new summary of the committed Step 4 results. P0 (the probit model) was run there on the same datasets but left out of the class summaries
- **Settings:**
  - Priors: P0 vs. R and R-wide-S. Truths: the 12 non-probit truths of Step 4, InvGauss(1) and SAS-heavy-skew first
  - Tails q₀.₀₅ and q₀.₉₅, each on its own; n = 20, 40, 60, 100. Metrics: coverage, width, bias (units of the true IQR)
  - Input: `tables/step4_metrics_full.csv`. Cost reference (probit truth): `step1_metrics_full.csv` (P0), `step2_metrics_full.csv` (R), `step3_metrics_full.csv` (R-wide-S)
  - Under-covering = coverage below 0.90 − 2 SE, exact value 0.90 − 2·√(0.09/1000), as in Step 4b (`BAND`)
  - SE of a difference between two priors: √(SE₁² + SE₂²). The datasets are shared, but the per-run shards are not committed, so the paired SE is not available. Say so in the note; do not regenerate the shards
- **Expected result:** the flexible priors cover better than P0 on most truths, with wider intervals. For the two right-skewed truths q₀.₉₅ stays too low under all three priors, less so under R-wide-S. (Already seen, so not a prediction: the overall numbers in E1, and the q₀.₉₅ bias at n = 100, P0 / R / R-wide-S: InvGauss −1.27 / −1.15 / −0.89, SAS-heavy-skew −0.86 / −0.76 / −0.63)
- **Reading (descriptive, no pass or fail):** per truth and tail at n = 100: gain = coverage minus P0's coverage; price = width divided by P0's width. Say plainly:
  - for the right-skewed truths, whether the flexible model does better than probit, and whether it is good enough (not under-covering)
  - every truth and tail where the flexible model does no better than probit, or worse
  - whether the gain grows or shrinks with n
- **Checks and pass rules:**
  - E1: overall numbers at n = 100 (12 truths, both tails, 24 cells per prior) match the Step 4 note, P0 / R / R-wide-S: median coverage 0.67 / 0.90 / 0.95; not under-covering 29% / 54% / 83%; mean width 0.73 / 1.11 / 1.31 IQR, at the precision given
  - E2: 288 cells (12 truths × 3 priors × 2 tails × 4 n), none missing or double
  - E3: cost reference at n = 100: width ratio R / P0 at q₀.₀₅ and q₀.₉₅ under the probit truth matches Step 2 (1.51), at the precision given
- **Deliver:** `posterior_study/step4e_probit_vs_flex.py`, and:
  - one small table for key message 1 (`tables/step4e_table.csv`), n = 100: rows = right-skewed truths (2), other non-probit truths (10), probit truth (the cost); per prior: median coverage, share of tail cells not under-covering, mean width, mean absolute bias
  - one simple figure (`figs/step4e_coverage.png`), n = 100: one panel per tail, one row per truth, one dot per prior, line at 0.90
  - appendix: full table per truth, tail and n, with SEs (`tables/step4e_full.csv`)
  - checks table (`tables/step4e_checks.csv`); note < 10 lines (`posterior_study/notes/step4e_note.md`)
- **Not in this task:** new simulation; other priors; q₀.₀₁ / q₀.₉₉; Step 5; changing the key messages
- **Commit:** on a new branch, with a draft PR; do not merge

## How the loop works
1. **Project:** Tal and Claude agree on the task, fill in the section above and set `APPROVED`.
2. **Claude Code:** Tal says "do NEXT.md". Code does only this task, writes the note, sets `DONE, WAITING FOR REVIEW`, commits as the Commit line says, and stops.
3. **Project:** Tal says "review it". After approval: merge, update the plan and `Current_State.md`, and reset this file to `NO APPROVED TASK`.

If something in the task is unclear or a check fails in a way the task does not cover, Code stops and asks Tal.
