# thesis-sas

MSc thesis: posterior reliability for tail quantiles in binary sensitivity tests,
using the sinh-arcsinh (SAS) family with priors on quantile ratios.

| Folder | What | Status |
|---|---|---|
| `prior_study/` | What each prior in the prior set says about the curve's shape, before data | Done, approved by the supervisor |
| `posterior_study/` | What happens to each prior once data comes in | Steps 0–4d done (verification, baseline, full prior set × 13 truths, open tests closed, wrong first guess); next: probit vs. flexible model side by side; Step 5 not planned in detail yet |

The plans live in the claude.ai Project "thesis" (`Prior_Study_Plan.md` v6,
`Posterior_Study_Plan.md` v2, copy in `posterior_study/PLAN.md`). Working rules: [`CLAUDE.md`](CLAUDE.md).

## Run

```bash
pip install -e .
python prior_study/checks.py        # 50 checks, ~1 min
python posterior_study/checks.py    # Step 0 checks, ~8 min
python posterior_study/step4_run.py    # Step 4 runs, ~47 min on 4 cores (131 MB, not in git)
python posterior_study/step4_truths.py # Step 4 tables, figures, checks
```

## Origin

`prior_study/` was copied from branch `prior-study` of the archived repo
`talhav1/thesis` (commit `a900f8c`), with exploratory checks E1–E7 only.
E8 (Felix's σ prior) and E9 (estimation pilot) stay in the archive.
`prior_study/page/index.html` is kept as presented; rebuilding it with
`build_page.py` needs `explore/e9_summary.csv` from the archive.
