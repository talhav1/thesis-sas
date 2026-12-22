# NEXT: the one task for Claude Code

**Status: APPROVED (Tal, 2026-12-22)**

Status is one of: `NO APPROVED TASK` · `APPROVED (date)` · `DONE, WAITING FOR REVIEW`.
Code starts only when it says `APPROVED`. Only Tal approves; the spec is written in the claude.ai Project.

## Task
- **Step:** 4c, closing the open tests: parts A, B and C, all in this one task
- **Full spec:** `posterior_study/PLAN.md`, section "Step 4c" (questions, priors, runs, reading rules, checks). Follow it exactly
- **Question:** A: why is q₀.₉₅ too low for strongly right-skewed truths? B: what pushes the Step 2 tail medians outward? C: is resampling right when it needs rounds 2–3?
- **What changes:** A: two new priors (X-Skew, X-Skew-H) on Step 4 datasets. B: IQR fixed at the truth on Step 1 datasets. C: prior on the median moved 3–6 prior sds from the truth
- **Settings:** new scripts named `step4c_*.py`; new random streams use step offsets 41 (A), 42 (B), 43 (C); datasets and reruns keep their original streams. Keep the new priors out of `config.PRIORS`, whose order sets the Step 4 random streams. Steps 0–4b must still reproduce unchanged
- **Expected result:** A: the bias shrinks clearly, more under X-Skew-H than X-Skew. B: open. C: resampled = MCMC, or round 2 never needed
- **Checks and pass rules:** A1–A3, B1–B3, C1–C2 in the plan
- **Deliver:** code; one table and one figure per part; one checks table (`tables/step4c_checks.csv`); one note, `posterior_study/notes/step4c_note.md`, < 10 lines per part. The note answers each question with the plan's reading rule and lists any choice the spec left open
- **Not in this task:** Step 5, other priors or truths, changes to the prior set, add-ons
- **Commit:** on a new branch, with a draft PR; do not merge

## How the loop works
1. **Project:** Tal and Claude agree on the task, fill in the section above and set `APPROVED`.
2. **Claude Code:** Tal says "do NEXT.md". Code does only this task, writes the note, sets `DONE, WAITING FOR REVIEW`, commits as the Commit line says, and stops.
3. **Project:** Tal says "review it". After approval: merge, update the plan and `Current_State.md`, and reset this file to `NO APPROVED TASK`.

If something in the task is unclear or a check fails in a way the task does not cover, Code stops and asks Tal.
