"""Step 4c A — right-skew test (Posterior_Study_Plan.md, Step 4c A).

Question: is q0.95 too low for InvGauss(1) and SAS-heavy-skew (Step 4) because every prior is centred on a less
skewed, lighter-tailed curve?

Two diagnostic priors with R's spreads (config.PRIORS_4C): X-Skew (centre S = 0.75, T = T0) and X-Skew-H
(centre S = 0.75, T = 3). Same Step 4 datasets; prior R rerun with its Step 4 streams for the paired comparison.
Reading (q0.95 bias at n = 100): reduction = 1 - |bias| / |bias under R|; >= 75% centring is the cause,
< 25% it is not, in between part of the cause.

Random streams: datasets [GLOBAL_SEED, 4, 0, truth, n, rep]; R [GLOBAL_SEED, 4, 1, truth, 1, n, rep];
new priors [GLOBAL_SEED, 41, truth, prior, n, rep] (truth = index in config.TRUTHS4, prior = index in PRIORS_4C).

Run:  python posterior_study/step4c_a_skew.py [--reuse]     (--reuse: analyse the saved runs)
  -> data/step4c_a_runs.csv.gz, tables/step4c_a_table.csv, tables/step4c_a_metrics_full.csv,
     tables/step4c_checks.csv (A rows), figs/step4c_a_skew.png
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
from config import core
from step1_baseline import P_MAIN
from step4_run import PRIORS, TRUTHS, truth_std
from step4_truths import metrics, per_run
from step4c_common import COLORS, HERE, P, accounting, chk, finish, pm, reduction, run_record, save_checks, status_note

STEP = 41
RUNS = HERE / "data" / "step4c_a_runs.csv.gz"
TRUTHS_A = ["InvGauss(1)", "SAS-heavy-skew"]
NEW = list(config.PRIORS_4C)
ORDER = ["R"] + NEW
CHUNK = 250


def run_task(args):
    truth, prior, n, reps = args
    ti = TRUTHS.index(truth)
    F, Q = truth_std(truth)
    cdf = post.lattice_cdf(F, config.X1, config.STEP_D)
    q_true = Q(P)
    out = []
    for rep in reps:
        d = post.summarize(*post.bruceton(n, cdf, config.X1, config.STEP_D, config.rng(4, 0, ti, n, rep)))
        if prior == "R":
            shape, rng = config.PRIORS["R"], config.rng(4, 1, ti, PRIORS.index("R"), n, rep)
        else:
            shape, rng = config.PRIORS_4C[prior], config.rng(STEP, ti, NEW.index(prior), n, rep)
        out.append(run_record(d, shape, rng, q_true, truth=truth, prior=prior, n=n, rep=rep))
    return out


def reading(red):
    return "centring is the cause" if red >= 0.75 else ("not the cause" if red < 0.25 else "part of the cause")


def reductions(long):
    rows = {}
    for (t, n, p), g in long.groupby(["truth", "n", "p"]):
        e = g.pivot(index="rep", columns="prior", values="bias")
        for k in NEW:
            rows[(t, k, n, p)] = reduction(e[k], e["R"])
    return rows


def checks(df, full):
    old = pd.read_csv(HERE / "tables" / "step4_metrics_full.csv")
    key = ["truth", "prior", "n", "p"]
    a = full[full.prior == "R"].set_index(key).sort_index()
    b = old[(old.prior == "R") & old.truth.isin(TRUTHS_A)].set_index(key).sort_index()
    cols = [c for c in a.columns if c in b.columns and pd.api.types.is_numeric_dtype(b[c])]
    same_rows = a.index.equals(b.index)
    A = a[cols].map(lambda v: float(f"{v:.6g}")).to_numpy()
    B = b[cols].to_numpy(float)
    bad = int((A != B).sum())
    rel = float(np.max(np.abs(A - B) / np.maximum(np.abs(B), 1e-12)))
    rows = [chk("A1 R rerun = Step 4", "values differing from step4_metrics_full.csv at its stored 6 digits", bad, "= 0",
                same_rows and bad == 0, f"{A.size:,} values: 2 truths × 4 n × 9 p × {len(cols)} columns; "
                                        f"max relative difference {rel:.1e}")]
    h = df.groupby(["truth", "n", "rep"]).agg(nh=("data_hash", "nunique"), k=("prior", "nunique"))
    ok = bool((h.nh == 1).all() and (h.k == 3).all() and len(h) == 2 * 4 * config.N_DATASETS)
    rows.append(chk("A2 paired data", "every (truth, n, rep): one dataset hash across R, X-Skew, X-Skew-H", int(ok), "= 1",
                    ok, f"{len(h):,} datasets, regenerated separately for each prior"))
    fl, bad = accounting(df, ["truth", "prior", "n"], config.N_DATASETS, 24)
    rows.append(chk("A3 flagged runs", "runs still failing after M × 5 and resampling", fl, "= 0", fl == 0, status_note(df)))
    rows.append(chk("A3 run accounting", "cells where plain + resampled + flagged ≠ 1,000", bad, "= 0", bad == 0, "24 cells"))
    r95 = {}
    for i, k in enumerate(ORDER):
        s = {**config.PRIORS, **config.PRIORS_4C}[k]
        d = core.sample_TS(400_000, config.rng(STEP, 99, i), **s)
        r95[k] = float(np.median(core.ratios(d["delta"], d["u"])["R95"]))
    plan = {"R": 1.22, "X-Skew": 1.72, "X-Skew-H": 2.35}
    rows.append(chk("A info: priors as specified", "prior median of R₉₅ (plan: R 1.22, X-Skew 1.72, X-Skew-H 2.35)",
                    ", ".join(f"{k} {v:.2f}" for k, v in r95.items()), "info", "info",
                    f"max difference {max(abs(r95[k] - plan[k]) for k in plan):.3f}; true R₉₅ (plan 2.60, 2.21): "
                    + ", ".join(f"{t} {float(truth_std(t)[1](0.95)):.2f}" for t in TRUTHS_A)))
    return rows


def figure(full, red, commit):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey="row")
    for c, t in enumerate(TRUTHS_A):
        for r, key in enumerate(("bias", "coverage")):
            ax = axes[r, c]
            for i, k in enumerate(ORDER):
                g = full[(full.truth == t) & (full.prior == k) & (full.p == 0.95)].sort_values("n")
                x = g.n + (i - 1) * 1.2
                ax.errorbar(x, g[key], yerr=2 * g[f"{key}_se"], color=COLORS[i], lw=2, marker="o", ms=5, label=k)
                if key == "bias" and k != "R":
                    ax.annotate(f"{100 * red[(t, k, 100, 0.95)][0]:.0f}% removed", (100, g[key].iloc[-1]),
                                xytext=(-4, 9), textcoords="offset points", fontsize=8.5, color="#4a4a4a", ha="right")
            ax.axhline(0 if key == "bias" else 0.9, color="#6b6b6b", lw=1, ls="--")
            ax.set_xticks(config.N_GRID)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        axes[0, c].set_title(f"{t}", fontsize=10, loc="left")
        axes[1, c].set_xlabel("n (trials)")
    axes[0, 0].set_ylabel("bias of q₀.₉₅ (IQR units)")
    axes[1, 0].set_ylabel("coverage of q₀.₉₅ (90% interval)")
    axes[1, 1].legend(frameon=False, fontsize=9, loc="lower left")
    finish(fig, "Step 4c A — q₀.₉₅ for two right-skewed truths; priors centred at S = 0 (R) or S = 0.75; bars ±2 MC SE",
           HERE / "figs" / "step4c_a_skew.png", commit, plt, top=0.99)


def main():
    commit = config.provenance()
    if "--reuse" not in sys.argv:
        tasks = [(t, k, n, range(i, i + CHUNK)) for n in config.N_GRID[::-1] for t in TRUTHS_A for k in ORDER
                 for i in range(0, config.N_DATASETS, CHUNK)]
        with Pool(4) as pool:
            recs = [r for c in pool.imap(run_task, tasks) for r in c]
        # stored to 7 digits and read back, exactly as the Step 4 shards were
        (pd.DataFrame(recs).sort_values(["truth", "prior", "n", "rep"]).assign(commit=commit)
         .to_csv(RUNS, index=False, float_format="%.7g"))
    df = pd.read_csv(RUNS)
    long = per_run(df)
    full = metrics(long)
    red = reductions(long)
    crows = checks(df, full)
    full["reduction"] = [red.get(k, (np.nan, np.nan))[0] for k in zip(full.truth, full.prior, full.n, full.p)]
    full["reduction_se"] = [red.get(k, (np.nan, np.nan))[1] for k in zip(full.truth, full.prior, full.n, full.p)]
    full["commit"], full["runs"] = commit, df.commit.iloc[0]
    full.to_csv(HERE / "tables" / "step4c_a_metrics_full.csv", index=False, float_format="%.6g")
    tab = full[full.p.isin(P_MAIN)]
    out = pd.DataFrame([dict(truth=r.truth, prior=r.prior, n=r.n, p=r.p,
                             **{k: pm(getattr(r, k), getattr(r, k + "_se"))
                                for k in ("coverage", "width", "bias", "shrinkage")},
                             reduction_vs_R="" if r.prior == "R" or r.p == 0.5 else pm(r.reduction, r.reduction_se),
                             reading=reading(r.reduction) if r.prior != "R" and r.p == 0.95 and r.n == 100 else "",
                             commit=commit) for r in tab.itertuples()])
    out.to_csv(HERE / "tables" / "step4c_a_table.csv", index=False)
    save_checks("A", crows, commit)
    figure(full, red, commit)
    print(out[(out.p != 0.5) & out.n.isin([20, 100])].drop(columns="commit").to_string(index=False))


if __name__ == "__main__":
    main()
