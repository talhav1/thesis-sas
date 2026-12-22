"""Step 4c — shared helpers for parts A, B, C (Posterior_Study_Plan.md, Step 4c)."""
from pathlib import Path

import numpy as np
import pandas as pd

import config
import post
from step1_baseline import mean_se
from step2_flex import data_hash

HERE = Path(__file__).resolve().parent
P = config.P_LEVELS
CHECKS = HERE / "tables" / "step4c_checks.csv"
COLORS = ["#6b6b6b", "#257de0", "#f47230"]          # reference, then categorical slots 1, 2 (as Step 3a)
GREY = "#8a8a8a"


def run_record(d, shape, rng, q_true, **ids):
    """One IS run with the plan's rule (M, M x 5, resampling) as a flat record, Step 4 shard layout."""
    n = int(d[2].sum())
    r = post.is_posterior(d, shape, rng, resample_step=True)
    pct = post.truth_percentile(r, q_true)
    rec = dict(**ids, n_levels=len(d[0]), fires=int(d[1].sum()), data_hash=data_hash(d),
               all_same=int(d[1].sum() in (0, n)), status=r["status"], rounds=r["rounds"], ess=r["ess"],
               khat=r["khat"], M=r["M"], first_ess=r["first_ess"], first_khat=r["first_khat"],
               escalated=int(r["escalated"]), flagged=int(r["flagged"]))
    for j, p in enumerate(P):
        rec.update({f"lo_{p}": r["lo"][j], f"med_{p}": r["med"][j], f"hi_{p}": r["hi"][j],
                    f"prior_lo_{p}": r["prior_lo"][j], f"prior_hi_{p}": r["prior_hi"][j], f"pct_{p}": pct[j]})
    return rec


def reduction(err_new, err_ref):
    """Share of the bias removed, 1 - |mean err_new| / |mean err_ref|, errors paired per dataset.
    SE by the delta method on the paired errors (both means fixed in sign)."""
    a, b = np.asarray(err_new, float), np.asarray(err_ref, float)
    ma, mb = a.mean(), b.mean()
    infl = np.sign(ma) * a / abs(mb) - abs(ma) * np.sign(mb) * b / mb ** 2
    return 1 - abs(ma) / abs(mb), mean_se(infl)[1]


def accounting(df, keys, n_expected, n_cells):
    """Flagged runs, and cells where plain + resampled + flagged != n_expected (or a run is missing / repeated)."""
    g = df.groupby(keys)
    bad = abs(g.ngroups - n_cells)
    for _, c in g:
        k = sum(int((c.status == s).sum()) for s in ("plain", "resampled", "flagged"))
        bad += int(k != n_expected or len(c) != n_expected or c.rep.nunique() != n_expected)
    return int((df.status == "flagged").sum()), int(bad)


def status_note(df):
    return (f"{len(df):,} runs: plain {int((df.status == 'plain').sum()):,} (of which M × 5: "
            f"{int(((df.status == 'plain') & (df.escalated == 1)).sum())}), resampled "
            f"{int((df.status == 'resampled').sum())}, flagged {int((df.status == 'flagged').sum())}; "
            f"max rounds {int(df.rounds.max())}; min ESS {df.ess.min():.0f}, max k̂ {df.khat.max():.2f}; "
            f"all-fire / no-fire datasets {int(df.drop_duplicates('data_hash').all_same.sum())}")


def chk(check, metric, value, rule, ok, note=""):
    """ok: True / False, or 'info' for a row without a pass rule."""
    v = f"{value:.3e}" if isinstance(value, float) else value
    return dict(step="4c", check=check, metric=metric, value=v, threshold=rule,
                passed=ok if isinstance(ok, str) else ("PASS" if ok else "FAIL"), note=note)


def save_checks(part, rows, commit):
    """Replace this part's rows (check name starts with A, B or C) in the one Step 4c checks table."""
    new = pd.DataFrame(rows).assign(commit=commit)
    if CHECKS.exists():
        old = pd.read_csv(CHECKS, dtype=str, keep_default_na=False)
        new = pd.concat([old[~old.check.str.startswith(part)], new.astype(str)])
    new.sort_values("check", kind="stable").to_csv(CHECKS, index=False)
    for r in rows:
        print(f"{r['passed']:<5} {r['check']:<28} {r['metric'][:84]:<84} {r['value']} ({r['threshold']})\n      {r['note']}")


def pm(v, se):
    return f"{v:.3f} ± {se:.3f}"


def finish(fig, title, path, commit, plt, top=0.93):
    fig.suptitle(title, fontsize=11, x=0.01, ha="left")
    fig.text(0.99, 0.005, commit, ha="right", va="bottom", fontsize=6, color=GREY)
    fig.tight_layout(rect=(0, 0.02, 1, top))
    fig.savefig(path, dpi=150)
    plt.close(fig)
