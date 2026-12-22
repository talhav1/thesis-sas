"""Step 4c B — Step 2 outward bias with the IQR fixed (Posterior_Study_Plan.md, Step 4c B).

Question: does the trade-off between T and the IQR push the tail medians outward under a probit truth?
Change from Steps 2-3: IQR fixed at the truth (sd of log IQR = 0); the median keeps its prior.
Priors R and P-Sym on the Step 1 datasets, compared per dataset with the Step 2 (R) and Step 3 (P-Sym) runs.
Reading (q0.05 and q0.95 bias at n = 100): within 2 SE of zero, the trade-off explains it; otherwise the bias is
small and unexplained, reported with the share removed.

Random streams: datasets [GLOBAL_SEED, 1, 0, n, rep]; IS [GLOBAL_SEED, 42, prior, n, rep] (0 = R, 1 = P-Sym).

Run:  python posterior_study/step4c_b_iqr.py [--reuse]
  -> data/step4c_b_runs.csv.gz, tables/step4c_b_table.csv, tables/step4c_b_metrics_full.csv,
     tables/step4c_checks.csv (B rows), figs/step4c_b_iqr.png
"""
import sys
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import post
from step1_baseline import P_MAIN, TRUE_Q, mean_se, metrics
from step3_priors import dataset
from step4c_common import COLORS, HERE, P, accounting, chk, finish, pm, reduction, run_record, save_checks, status_note

STEP = 42
RUNS = HERE / "data" / "step4c_b_runs.csv.gz"
PRIORS_B = ["R", "P-Sym"]
CHUNK = 250
_theta = post.theta_from_z


def run_task(args):
    """Every draw of every run passes through post.theta_from_z; count the ones whose IQR is not exactly 1."""
    prior, n, reps = args
    seen = dict(draws=0, off=0)

    def counted(z):
        th = _theta(z)
        seen["draws"] += th["IQR"].size
        seen["off"] += int((th["IQR"] != 1.0).sum())
        return th
    post.theta_from_z = counted
    try:
        out = []
        for rep in reps:
            seen.update(draws=0, off=0)
            r = run_record(dataset(n, rep), dict(config.PRIORS[prior], sl=0.0),
                           config.rng(STEP, PRIORS_B.index(prior), n, rep), TRUE_Q, prior=prior, n=n, rep=rep)
            out.append(dict(r, iqr_draws=seen["draws"], iqr_not_1=seen["off"]))
    finally:
        post.theta_from_z = _theta
    return out


def load_free():
    """The committed runs with the IQR free: R from Step 2, P-Sym from Step 3."""
    a = pd.read_csv(HERE / "data" / "step2_runs.csv").assign(prior="R")
    b = pd.read_csv(HERE / "data" / "step3_runs.csv.gz")
    return pd.concat([a, b[b.prior == "P-Sym"]], ignore_index=True)


def checks(df, free):
    k = ["prior", "n", "rep"]
    m = df[k + ["data_hash"]].merge(free[k + ["data_hash"]], on=k, suffixes=("", "_free"), validate="one_to_one")
    bad = int((m.data_hash != m.data_hash_free).sum())
    rows = [chk("B1 paired data", "runs whose dataset hash differs from the Step 2 / Step 3 run", bad, "= 0",
                bad == 0 and len(m) == len(df) == 8000, f"{len(m):,} runs matched on (prior, n, rep)")]
    fl, bad = accounting(df, ["prior", "n"], config.N_DATASETS, 8)
    rows.append(chk("B2 flagged runs", "runs still failing after M × 5 and resampling", fl, "= 0", fl == 0, status_note(df)))
    rows.append(chk("B2 run accounting", "cells where plain + resampled + flagged ≠ 1,000", bad, "= 0", bad == 0, "8 cells"))
    off, tot = int(df.iqr_not_1.sum()), int(df.iqr_draws.sum())
    rows.append(chk("B3 IQR fixed", "draws with IQR ≠ 1 (exact comparison)", off, "= 0", off == 0 and tot > 0,
                    f"{tot:,} draw evaluations checked (each draw is evaluated twice), including failed first attempts"))
    return rows


def compare(df, free):
    fx = pd.concat([pd.DataFrame(metrics(df[df.prior == k].to_dict("records"))).assign(prior=k) for k in PRIORS_B])
    fr = pd.concat([pd.DataFrame(metrics(free[free.prior == k].to_dict("records"))).assign(prior=k) for k in PRIORS_B])
    full = fx.merge(fr, on=["prior", "n", "p", "q_true"], suffixes=("_fixed", "_free"))
    extra = []
    for r in full.itertuples():
        a = df[(df.prior == r.prior) & (df.n == r.n)].sort_values("rep")[f"med_{r.p}"].to_numpy() - r.q_true
        b = free[(free.prior == r.prior) & (free.n == r.n)].sort_values("rep")[f"med_{r.p}"].to_numpy() - r.q_true
        d, dse = mean_se(a - b)
        s, sse = reduction(a, b)
        extra.append(dict(bias_change=d, bias_change_se=dse, share_removed=s, share_removed_se=sse,
                          fixed_within_2se=abs(r.bias_fixed) <= 2 * r.bias_se_fixed))
    return pd.concat([full, pd.DataFrame(extra)], axis=1)


def figure(full, commit):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for r, k in enumerate(PRIORS_B):
        for c, p in enumerate((0.05, 0.95)):
            ax = axes[r, c]
            g = full[(full.prior == k) & (full.p == p)].sort_values("n")
            for i, (s, lab) in enumerate((("free", "IQR free (Steps 2–3)"), ("fixed", "IQR fixed at the truth"))):
                ax.errorbar(g.n + (i - 0.5) * 1.2, g[f"bias_{s}"], yerr=2 * g[f"bias_se_{s}"], color=COLORS[i], lw=2,
                            marker="o", ms=5, label=lab)
            ax.axhline(0, color="#6b6b6b", lw=1, ls="--")
            ax.set_title(f"prior {k}, q₀.₀₅ (outward = below 0)" if p == 0.05 else f"prior {k}, q₀.₉₅ (outward = above 0)",
                         fontsize=10, loc="left")
            ax.set_xticks(config.N_GRID)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        axes[r, 0].set_ylabel("bias of posterior median (IQR units)")
    for ax in axes[1]:
        ax.set_xlabel("n (trials)")
    axes[0, 0].legend(frameon=False, fontsize=9)
    finish(fig, "Step 4c B — tail bias under a probit truth, IQR free vs fixed; same datasets; bars ±2 MC SE",
           HERE / "figs" / "step4c_b_iqr.png", commit, plt, top=0.99)


def main():
    commit = config.provenance()
    if "--reuse" not in sys.argv:
        tasks = [(k, n, range(i, i + CHUNK)) for n in config.N_GRID[::-1] for k in PRIORS_B
                 for i in range(0, config.N_DATASETS, CHUNK)]
        with Pool(4) as pool:
            recs = [r for c in pool.imap(run_task, tasks) for r in c]
        (pd.DataFrame(recs).sort_values(["prior", "n", "rep"]).assign(commit=commit)
         .to_csv(RUNS, index=False, float_format="%.7g"))
    df, free = pd.read_csv(RUNS), load_free()
    crows = checks(df, free)
    full = compare(df, free)
    full["commit"], full["runs"] = commit, df.commit.iloc[0]
    full.to_csv(HERE / "tables" / "step4c_b_metrics_full.csv", index=False, float_format="%.6g")
    out = pd.DataFrame([dict(prior=r.prior, n=r.n, p=r.p, bias_free=pm(r.bias_free, r.bias_se_free),
                             bias_fixed=pm(r.bias_fixed, r.bias_se_fixed), change=pm(r.bias_change, r.bias_change_se),
                             share_removed="" if r.p == 0.5 else pm(r.share_removed, r.share_removed_se),
                             coverage_free=pm(r.coverage_free, r.coverage_se_free),
                             coverage_fixed=pm(r.coverage_fixed, r.coverage_se_fixed),
                             width_free=pm(r.width_free, r.width_se_free), width_fixed=pm(r.width_fixed, r.width_se_fixed),
                             reading=("within 2 SE of 0: trade-off explains it" if r.fixed_within_2se else
                                      "not within 2 SE of 0: unexplained") if r.n == 100 and r.p != 0.5 else "",
                             commit=commit) for r in full[full.p.isin(P_MAIN)].itertuples()])
    out.to_csv(HERE / "tables" / "step4c_b_table.csv", index=False)
    save_checks("B", crows, commit)
    figure(full, commit)
    print(out[out.p != 0.5].drop(columns="commit").to_string(index=False))


if __name__ == "__main__":
    main()
