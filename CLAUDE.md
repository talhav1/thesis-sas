# CLAUDE.md — working rules

## Start here: NEXT.md
- Read `NEXT.md` first. It holds the one task to do now.
- Status `APPROVED`: do only that task, write the step note, set the status to `DONE, WAITING FOR REVIEW`, and stop.
- Any other status: do not start study work. Tell Tal there is no approved task.
- Never set `APPROVED` yourself; only Tal approves.

## Where things are decided
- The plan is the claude.ai Project doc `Posterior_Study_Plan.md` (and `Prior_Study_Plan.md` for all SAS math).
  The plan decides **what** to do; this file decides **how**.
- A copy of the posterior plan lives in `posterior_study/PLAN.md` (background for the task in `NEXT.md`).
- Build only on what the plan and `Current_State.md` list. Extras are proposed in the step note, never run.

## Step-by-step protocol
1. One step per turn. Stop for Tal's approval after each step.
2. Each step delivers: code, table, figure, checks table, and a note < 10 lines
   (question → computed → result → surprises).
3. **Step 0 checks must all pass before any result is read.** A failing check is fixed in the code,
   never by loosening its pass rule. A pass rule changes only with Tal's approval, recorded in the plan.
4. Commit only when Tal asks. The Commit line of an `APPROVED` task in `NEXT.md` counts as asking. Never merge to `main` from Claude Code.

## Code
- `prior_study/core.py` is the SAS math. Import it; do not copy or edit it.
  A change to it means rerunning `prior_study/checks.py` (50/50 must pass).
- `posterior_study/` holds new code. Shared posterior math goes in `posterior_study/post.py`.
- Do not import the old repo's `src/`. Anything needed from it is rewritten here.
- Pure functions in library files; I/O only in step scripts.

## Reproducibility
- One global seed + per-step offset: `default_rng([GLOBAL_SEED, step, ...])`.
- Every output records the git commit and a hash of the code that made it.
- Every reported number carries its Monte Carlo standard error.
- Never drop failed or degenerate runs silently (all-fire / no-fire data, IS failures): count them.

## Units and conventions
- Quantiles in units of the truth's IQR, centred on the truth's median.
- Intervals: central 90% credible. Both tails always.
- IS diagnostics on every run: ESS = 1/Σw² ≥ 400 and Pareto k̂ ≤ 0.7.

## Writing
- Short text, plain words; explain notation the first time it appears.
