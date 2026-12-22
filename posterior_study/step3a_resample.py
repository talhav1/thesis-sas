"""Step 3a — resampling step (Rotem / Kaplan), built and checked before Step 3 (Posterior_Study_Plan.md v2).

Why: concentrated or mis-centred priors may leave too few prior draws where the likelihood is
(Step 0 C6: up to 4.4% of SBC runs fail at M = 20,000; 26 still fail after M x 5).
When: only after plain IS fails at M x 5 (ESS < 400 or k-hat > 0.7).
Method (post.resample): fit mean and covariance of the weighted draws in z = (log(T-2), atanh S, m, log IQR);
draw M = 20,000 fresh from g = 0.9 N(mean, 2 cov) + 0.1 prior; weights prop. to prior x L / g; at most
3 rounds, each refitted to the previous round; flag the run if it still fails.
This step checked the version without the extra round added in Step 4c (extra=0), so it still reproduces.

Checks (the plan's rules):
  R1  on runs where plain IS passes, resampled = plain IS: no bias, same rule as C3
      (|mean resampled - mean plain| / combined MC SE < Bonferroni 5%).
      Probit truth, Step 1 datasets (stream [GLOBAL_SEED, 1, 0, n, rep]), P0 and R, n in {20, 100},
      3 datasets each; 100 plain and 100 resampled runs per dataset.
  R2  on failed runs from the worst cell, resampled = MCMC: same rule as C3.
      Worst cell = the Step 0 SBC cell with the largest share of runs still failing after M x 5
      (SAS + R, n = 100; both Step 0 seed streams C4 and C4b). 100 resampled runs per dataset, each
      started from a fresh plain M x 5 run; MCMC as in C3 (32 chains x 2.5M iterations), 16 chains started
      from prior draws and 16 from the plain M x 5 posterior, so the reference does not lean on the resampler.
  R3  every run counted as plain / resampled / flagged, per cell. The Step 0 SBC and symmetry cells
      (C4, C4b, C5) are rerun with the resampling step on, with Step 0's seed streams, so the plain part
      must reproduce Step 0 run for run.

Comparisons use posterior 5%, 50%, 95% points of all 9 q_p (C3 used the two interval ends; the median
is added because Step 3 reports bias). Differences are in units of the truth's IQR.
100 replicates (C3 used 10) keep the z statistic close to normal with ~300 Bonferroni tests.

Random streams: Step 3a offset 31. R1 [GLOBAL_SEED, 31, 1, model, n, rep, method, j];
R2 [GLOBAL_SEED, 31, 2, stream, rep, j] and MCMC [GLOBAL_SEED, 31, 2, stream, rep, 999];
R3 = Step 0's own streams.

Run:  python posterior_study/step3a_resample.py
  -> data/step3a_runs.csv (R3 runs), data/step3a_r1r2.csv (R1, R2 summaries),
     tables/step3a_table.csv (R3 counts), tables/step3a_checks.csv, figs/step3a_failed_runs.png
"""
import csv
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

import config
import post
from config import core

HERE = Path(__file__).resolve().parent
STEP = 31                      # Step 3a
P = config.P_LEVELS
STATS = ("lo", "med", "hi")
MODELS0 = ["P0", "R"]          # Step 0 model index (checks.MODELS)
N_REP = 100                    # replicates per dataset in R1 and R2
R1_N, R1_DATASETS = [20, 100], 3
TRUE_CDF = lambda x: core.sas_cdf(x, **config.TRUTH)
BLUE, ORANGE = "#257de0", "#f47230"   # categorical slots 1, 2 (validated default palette)


def bonf(K):
    return float(norm.ppf(1 - 0.05 / (2 * K)))


def chk(check, metric, value, threshold, passed, note=""):
    v = f"{value:.3e}" if isinstance(value, float) else value
    return dict(step="3a", check=check, metric=metric, value=v, threshold=threshold,
                passed=passed if isinstance(passed, str) else ("PASS" if passed else "FAIL"), note=note)


def stats(r):
    return np.array([r[s] for s in STATS])            # (3, P)


# ---------------------------------------------------------------- Step 0 datasets (same streams as checks.py)
def step0_rng(check, model, n, rep):
    mi = MODELS0.index(model)
    if check == "C4":
        return config.rng(0, 4, mi, n, rep)
    if check == "C4b":
        return config.rng(0, 4, mi, n, rep, 1)
    return config.rng(0, 5, mi, n, rep)               # C5


def step0_dataset(check, model, n, rep):
    """Regenerate a Step 0 dataset; returns data, the rng positioned for IS (as in Step 0), truth."""
    rng = step0_rng(check, model, n, rep)
    shape = config.SHAPE[model]
    if check == "C5":
        th = dict(config.TRUTH, IQR=1.0)
    else:
        zt = post.sample_z(1, rng, shape)
        th = {k: v[0] for k, v in post.theta_from_z(zt).items()}
    cdf = lambda x: core.sas_cdf(x, th["mu"], th["sigma"], th["eps"], th["delta"])
    d = post.summarize(*post.bruceton(n, cdf, config.X1, config.STEP_D, rng))
    return d, rng, th


# ================================================================ R3 (worker): rerun Step 0 cells
def r3_cell(args):
    check, model, n = args
    N = 500 if check == "C5" else config.N_DATASETS
    out = []
    for rep in range(N):
        d, rng, _ = step0_dataset(check, model, n, rep)
        r = post.is_posterior(d, config.SHAPE[model], rng, resample_step=True, extra=0)
        out.append(dict(check=check, model=model, n=n, rep=rep, status=r["status"], rounds=r["rounds"],
                        first_ess=r["first_ess"], first_khat=r["first_khat"], escalated=int(r["escalated"]),
                        esc_ess=r.get("esc_ess", np.nan), esc_khat=r.get("esc_khat", np.nan),
                        ess=r["ess"], khat=r["khat"], M=r["M"], flagged=int(r["flagged"])))
    return out


R3_CELLS = ([("C4", m, n) for m in MODELS0 for n in config.N_GRID] + [("C4b", "R", n) for n in config.N_GRID]
            + [("C5", m, n) for m in MODELS0 for n in config.N_GRID])


def r3(recs):
    rows, table = [], []
    s0 = pd.read_csv(HERE / "data" / "step0_runs.csv")
    df = pd.DataFrame(recs)
    bad_count = 0
    for (check, model, n), g in df.groupby(["check", "model", "n"], sort=False):
        N = 500 if check == "C5" else config.N_DATASETS
        c = g.status.value_counts()
        k_plain, k_rs, k_fl = (int(c.get(s, 0)) for s in ("plain", "resampled", "flagged"))
        bad_count += int(k_plain + k_rs + k_fl != N or len(g) != N or g.rep.nunique() != N)
        table.append(dict(check=check, model=model, n=n, runs=len(g), plain=k_plain,
                          plain_escalated=int(((g.status == "plain") & (g.escalated == 1)).sum()),
                          resampled=k_rs, resampled_1_round=int(((g.status == "resampled") & (g.rounds == 1)).sum()),
                          resampled_2_3_rounds=int(((g.status == "resampled") & (g.rounds > 1)).sum()),
                          flagged=k_fl, min_ess=round(g.ess.min()), max_khat=round(g.khat.max(), 2)))
    rows.append(chk("R3 run accounting", "cells where plain + resampled + flagged ≠ runs (each run counted once)",
                    bad_count, "= 0", bad_count == 0,
                    f"{len(R3_CELLS)} cells, {len(df):,} runs: plain {int((df.status == 'plain').sum()):,}, "
                    f"resampled {int((df.status == 'resampled').sum())}, flagged {int((df.status == 'flagged').sum())}"))
    # plain stage reproduces Step 0 run for run
    m = df.merge(s0, on=["check", "model", "n", "rep"], suffixes=("", "_s0"))
    mism = (~np.isclose(m.first_ess, m.first_ess_s0, rtol=1e-9) | ~np.isclose(m.first_khat, m.first_khat_s0, rtol=1e-9)
            | (m.escalated != m.escalated_s0.astype(int))
            | ((m.status != "plain") != m.flagged_s0.astype(bool)))
    rows.append(chk("R3 run accounting", "runs whose plain stage differs from Step 0 (first ESS, k̂, M × 5, fail after M × 5)",
                    int(mism.sum()), "= 0", len(m) == len(df) and mism.sum() == 0,
                    f"{len(m):,} of {len(df):,} runs matched to data/step0_runs.csv"))
    fl = df[df.status == "flagged"]
    rows.append(chk("R3 run accounting", "runs still failing after resampling (flagged)", len(fl), "info", "info",
                    f"Step 0 had {int((df.status != 'plain').sum())} runs failing after M × 5; "
                    + (", ".join(f"{r.check} {r.model} n={r.n} rep {r.rep}" for r in fl.itertuples()) or "none left")
                    + f"; resampled runs: min ESS {df[df.status == 'resampled'].ess.min():.0f}, "
                      f"max k̂ {df[df.status == 'resampled'].khat.max():.2f}, "
                      f"max rounds {int(df[df.status != 'plain'].rounds.max())}"))
    return rows, table


# ================================================================ R1 (worker): resampled vs plain where plain passes
def r1_dataset(args):
    model, n, rep = args
    shape = config.SHAPE[model]
    mi = MODELS0.index(model)
    d = post.summarize(*post.bruceton(n, TRUE_CDF, config.X1, config.STEP_D, config.rng(1, 0, n, rep)))
    plain, res, plain_pass, rounds, ess_res = [], [], 0, [], []
    for j in range(N_REP):
        rp = post.is_once(d, shape, config.M_DRAWS, config.rng(STEP, 1, mi, n, rep, 0, j))
        plain.append(stats(rp))
        plain_pass += post.passes(rp)
        rng = config.rng(STEP, 1, mi, n, rep, 1, j)
        r0 = post.is_once(d, shape, config.M_DRAWS, rng)
        rr = post.resample(d, shape, r0, rng, extra=0)
        res.append(stats(rr))
        rounds.append(rr["rounds"]); ess_res.append(rr["ess"])
    return dict(model=model, n=n, rep=rep, plain=np.array(plain), res=np.array(res), plain_pass=plain_pass,
                rounds=rounds, ess_res=ess_res)


def ztest(a, b_mean, b_se):
    """a (R, 3, P) replicates; b_mean, b_se (3, P). z of mean(a) - b."""
    return (a.mean(0) - b_mean) / np.sqrt(a.var(0, ddof=1) / len(a) + b_se ** 2)


def r1(res):
    K = len(res) * len(STATS) * len(P)
    zs, worst, ratio, longrows = [], None, [], []
    for x in res:
        z = ztest(x["res"], x["plain"].mean(0), x["plain"].std(0, ddof=1) / np.sqrt(len(x["plain"])))
        i = np.unravel_index(np.abs(z).argmax(), z.shape)
        if worst is None or abs(z[i]) > abs(worst[0]):
            worst = (z[i], f"{x['model']} n={x['n']} rep {x['rep']} {STATS[i[0]]} p={P[i[1]]}")
        zs.append(np.abs(z).max())
        ratio.append((x["res"].std(0, ddof=1) / x["plain"].std(0, ddof=1)).max())
        for method in ("plain", "res"):
            for j in range(len(x[method])):
                for k, p in enumerate(P):
                    longrows.append(dict(check="R1", model=x["model"], n=x["n"], dataset=x["rep"], method=method,
                                         j=j, p=p, **{s: x[method][j, si, k] for si, s in enumerate(STATS)}))
    zmax = max(zs)
    passed_all = sum(x["plain_pass"] for x in res)
    rows = [
        chk("R1 resampled = plain IS", f"PLAN RULE — max |mean resampled − mean plain| / combined MC SE, {K} tests",
            float(zmax), f"< {bonf(K):.2f}", zmax < bonf(K),
            f"probit truth, Step 1 datasets; P0, R × n ∈ {{20, 100}} × 3 datasets; 5%, 50%, 95% points of 9 q_p; "
            f"{N_REP} + {N_REP} runs per dataset; largest: {worst[1]} (z = {worst[0]:+.2f})"),
        chk("R1 resampled = plain IS", "precondition: plain IS runs passing ESS ≥ 400 and k̂ ≤ 0.7",
            f"{passed_all}/{len(res) * N_REP}", "= all", passed_all == len(res) * N_REP,
            "R1 is defined on runs where plain IS passes"),
        chk("R1 resampled = plain IS", "resampled runs: rounds used, min ESS",
            f"max {max(max(x['rounds']) for x in res)} round(s)", "info", "info",
            f"min ESS {min(min(x['ess_res']) for x in res):.0f}; run-to-run sd resampled / plain: max {max(ratio):.2f} "
            "(< 1 = resampled is less noisy)"),
    ]
    return rows, longrows


# ================================================================ R2 (worker): resampled vs MCMC on failed runs
MC_ITER, MC_BURN, MC_THIN, MC_CHAINS, PILOT = 2_505_000, 5_000, 25, 32, 20_000


def r2_dataset(args):
    check, rep = args
    model, n = "R", 100
    shape = config.SHAPE[model]
    stream = 0 if check == "C4" else 1
    d, rng0, th = step0_dataset(check, model, n, rep)
    pipe = post.is_posterior(d, shape, rng0, resample_step=True, extra=0)       # the pipeline's own run (= R3's)
    iqr, scale = th["IQR"], 1 / th["IQR"]
    # 100 resampled replicates, each from a fresh plain M x 5 run
    res, start_fail, rounds, esc_one = [], 0, [], None
    for j in range(N_REP):
        rng = config.rng(STEP, 2, stream, rep, j)
        r0 = post.is_once(d, shape, config.M_DRAWS * config.M_ESCALATE, rng)
        start_fail += not post.passes(r0)
        rr = post.resample(d, shape, r0, rng, extra=0)
        res.append(stats(rr)); rounds.append(rr["rounds"])
        if j == 0:
            esc_one = r0
    res = np.array(res)
    # MCMC reference: 16 chains from the prior, 16 from the plain M x 5 posterior; pilot to tune the proposal
    rng = config.rng(STEP, 2, stream, rep, 999)
    free = post.prior_moments(shape)[1] > 0
    z0 = np.vstack([post.sample_z(MC_CHAINS // 2, rng, shape),
                    esc_one["z"][rng.choice(len(esc_one["w"]), MC_CHAINS // 2, p=esc_one["w"])]])
    _, cov0 = post.weighted_moments(esc_one["z"], esc_one["w"], free)
    cov = np.zeros((4, 4))
    cov[np.ix_(free, free)] = cov0 * 2.38 ** 2 / free.sum()
    pil, _ = post.rwm(d, shape, z0, cov, n_iter=PILOT, burn=PILOT // 2, thin=10, rng=rng)
    flat = pil.reshape(-1, 4)
    cov = np.cov(flat.T) * 2.38 ** 2 / free.sum()
    draws, acc = post.rwm(d, shape, pil[:, -1], cov, n_iter=MC_ITER, burn=MC_BURN, thin=MC_THIN, rng=rng)
    C, K = draws.shape[:2]
    ch = np.empty((3, len(P), C))
    pooled = np.empty((3, len(P)))
    rhat = 0.0
    for k, p in enumerate(P):                                            # one q_p at a time (memory)
        q = post.quantiles(post.theta_from_z(draws), [p])[0]            # (C, K)
        ch[:, k] = np.quantile(q, [0.05, 0.5, 0.95], axis=1)
        pooled[:, k] = np.quantile(q.ravel(), [0.05, 0.5, 0.95])
        h = K // 2
        sp = np.concatenate([q[:, :h], q[:, h:2 * h]], axis=0)
        B = h * sp.mean(1).var(ddof=1)
        W = sp.var(1, ddof=1).mean()
        rhat = max(rhat, np.sqrt(((h - 1) / h * W + B / h) / W))
        del q
    mc_se = ch.std(axis=2, ddof=1) / np.sqrt(C)
    z = ztest(res, pooled, mc_se)
    return dict(check=check, rep=rep, T=th["T"], S=th["S"], iqr=iqr, res=res, pooled=pooled, mc_se=mc_se, z=z,
                rhat=rhat, acc=acc, start_fail=start_fail, rounds=rounds,
                pipe=dict(status=pipe["status"], rounds=pipe["rounds"], esc_ess=pipe["esc_ess"],
                          esc_khat=pipe["esc_khat"], ess=pipe["ess"], khat=pipe["khat"], stats=stats(pipe)),
                esc=dict(ess=esc_one["ess"], khat=esc_one["khat"], stats=stats(esc_one)), scale=scale)


def r2(res):
    K = len(res) * len(STATS) * len(P)
    zmax, where = 0.0, ""
    for x in res:
        i = np.unravel_index(np.abs(x["z"]).argmax(), x["z"].shape)
        if abs(x["z"][i]) > zmax:
            zmax, where = abs(x["z"][i]), f"{x['check']} rep {x['rep']} {STATS[i[0]]} p={P[i[1]]} (z = {x['z'][i]:+.2f})"
    mc_se = max((x["mc_se"] * x["scale"]).max() for x in res)
    rhat = max(x["rhat"] for x in res)
    # single-run errors vs MCMC (truth IQR units): plain M x 5 vs one resampled run (the pipeline's)
    err_plain = max((np.abs(x["esc"]["stats"] - x["pooled"]) * x["scale"]).max() for x in res)
    err_res = max((np.abs(x["pipe"]["stats"] - x["pooled"]) * x["scale"]).max() for x in res)
    bias = max((np.abs(x["res"].mean(0) - x["pooled"]) * x["scale"]).max() for x in res)
    pipe_ok = sum(x["pipe"]["status"] == "resampled" for x in res)
    rows = [
        chk("R2 resampled = MCMC (failed runs)", f"PLAN RULE — max |mean of {N_REP} resampled − MCMC| / combined MC SE, {K} tests",
            float(zmax), f"< {bonf(K):.2f}", zmax < bonf(K),
            f"worst cell SBC SAS + R, n = 100: {len(res)} runs failing after M × 5 in Step 0 "
            f"(C4 {sum(x['check'] == 'C4' for x in res)}, C4b {sum(x['check'] == 'C4b' for x in res)}); "
            f"5%, 50%, 95% points of 9 q_p; largest: {where}; max |bias| {bias:.4f} IQR"),
        chk("R2 resampled = MCMC (failed runs)", "MCMC reference: max MC SE of the compared points (32 chains)",
            float(mc_se), "< 0.005 IQR", mc_se < 0.005, "as C3"),
        chk("R2 resampled = MCMC (failed runs)", "MCMC reference: max split R-hat over q_p", float(rhat), "< 1.01",
            rhat < 1.01, f"32 chains (16 from the prior, 16 from plain IS) × {(MC_ITER - MC_BURN) // MC_THIN:,} kept draws; "
            f"acceptance {min(x['acc'] for x in res):.2f}–{max(x['acc'] for x in res):.2f}"),
        chk("R2 resampled = MCMC (failed runs)", "pipeline runs on these datasets ending 'resampled' (not flagged)",
            f"{pipe_ok}/{len(res)}", "info", "info",
            f"rounds used: max {max(x['pipe']['rounds'] for x in res)}; min ESS {min(x['pipe']['ess'] for x in res):.0f}, "
            f"max k̂ {max(x['pipe']['khat'] for x in res):.2f}; replicates: {sum(x['start_fail'] for x in res)} of "
            f"{len(res) * N_REP} started from a failing M × 5 run, max rounds {max(max(x['rounds']) for x in res)}"),
        chk("R2 resampled = MCMC (failed runs)", "single-run error vs MCMC: max |plain M × 5 − MCMC| vs max |resampled − MCMC|",
            float(err_plain), "info", "info", f"resampled: {err_res:.4f} IQR (truth IQR units, all 27 points, all runs)"),
    ]
    longrows = []
    for x in res:
        for k, p in enumerate(P):
            base = dict(check="R2", model="R", n=100, dataset=f"{x['check']}:{x['rep']}", p=p)
            longrows.append(dict(base, method="mcmc", j=0, **{s: x["pooled"][si, k] for si, s in enumerate(STATS)}))
            longrows.append(dict(base, method="plain_Mx5", j=0, **{s: x["esc"]["stats"][si, k] for si, s in enumerate(STATS)}))
            longrows.append(dict(base, method="pipeline", j=0, **{s: x["pipe"]["stats"][si, k] for si, s in enumerate(STATS)}))
            for j in range(len(x["res"])):
                longrows.append(dict(base, method="res", j=j, **{s: x["res"][j, si, k] for si, s in enumerate(STATS)}))
    return rows, longrows


# ================================================================ figure
def figure(res, path, commit):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axes[0]
    order = sorted(range(len(res)), key=lambda i: res[i]["pipe"]["esc_ess"])
    xs = np.arange(len(res))
    e_pl = [res[i]["pipe"]["esc_ess"] for i in order]
    e_rs = [res[i]["pipe"]["ess"] for i in order]
    ax.vlines(xs, e_pl, e_rs, color="#c9c9c9", lw=1, zorder=1)
    ax.scatter(xs, e_pl, s=40, color=ORANGE, edgecolor="white", lw=1.5, zorder=3, label="plain IS at M × 5 = 100,000")
    ax.scatter(xs, e_rs, s=40, color=BLUE, edgecolor="white", lw=1.5, zorder=3,
               label="after the resampling step (M = 20,000)")
    ax.axhline(config.ESS_MIN, color="#6b6b6b", lw=1, ls="--")
    ax.text(0.99, config.ESS_MIN * 1.12, "rule: ESS ≥ 400", transform=ax.get_yaxis_transform(), ha="right",
            va="bottom", fontsize=8, color="#4a4a4a")
    ax.set_yscale("log")
    ax.set_xticks(xs, [f"{res[i]['check']}\n{res[i]['rep']}" for i in order], fontsize=7)
    ax.set_xlabel("failed run (Step 0 stream, rep), sorted by ESS at M × 5")
    ax.set_ylabel("effective sample size (ESS)")
    ax.set_title("(a) ESS of each failed run, before and after", fontsize=10, loc="left")
    ax = axes[1]
    for key, col, dx in [("esc", ORANGE, -0.12), ("pipe", BLUE, 0.12)]:
        E = np.array([np.abs(x[key]["stats"] - x["pooled"]).max(0) * x["scale"] for x in res])   # (runs, P)
        for k in range(len(P)):
            ax.scatter(np.full(len(res), k + dx), E[:, k], s=14, color=col, alpha=0.45, lw=0, zorder=2)
        ax.plot(np.arange(len(P)) + dx, np.median(E, 0), color=col, lw=2, marker="o", ms=5, zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(range(len(P)), [f"{p:g}" for p in P])
    ax.set_xlabel("quantile level p")
    ax.set_ylabel("|one run − MCMC| (truth IQR)")
    ax.set_title("(b) Error vs MCMC, worst of the 5%/50%/95% points\n"
                 "dots: runs; line: median over runs", fontsize=10, loc="left")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e6e6e6", lw=0.6, which="major")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=2, frameon=False, fontsize=9)
    fig.suptitle(f"Step 3a — resampling step on the {len(res)} SBC runs (SAS + R, n = 100) still failing after M × 5",
                 fontsize=11, x=0.01, ha="left")
    fig.text(0.99, 0.005, commit, ha="right", va="bottom", fontsize=6, color="#8a8a8a")
    fig.tight_layout(rect=(0, 0.02, 1, 0.91))
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ================================================================ main
def write_csv(path, rows, fields=None):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]), extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time()
    commit = config.provenance()
    with Pool(4) as pool:
        rec3 = [r for c in pool.map(r3_cell, R3_CELLS) for r in c]
        print(f"R3 runs done {time.time() - t0:.0f}s", flush=True)
        failed = [(r["check"], r["rep"]) for r in rec3
                  if r["check"] in ("C4", "C4b") and r["model"] == "R" and r["n"] == 100 and r["status"] != "plain"]
        # worst cell: largest share still failing after M x 5, Step 0 SBC streams pooled per (model, n)
        df = pd.DataFrame([r for r in rec3 if r["check"] in ("C4", "C4b")])
        share = df.assign(f=df.status != "plain").groupby(["model", "n"]).f.mean()
        worst = share.idxmax()
        print(f"worst cell {worst} share {share.max():.4f}; {len(failed)} failed runs", flush=True)
        assert worst == ("R", 100), share
        res1 = pool.map(r1_dataset, [(m, n, rep) for m in MODELS0 for n in R1_N for rep in range(R1_DATASETS)])
        print(f"R1 runs done {time.time() - t0:.0f}s", flush=True)
        res2 = pool.map(r2_dataset, failed)
        print(f"R2 runs done {time.time() - t0:.0f}s", flush=True)
    rows1, long1 = r1(res1)
    rows2, long2 = r2(res2)
    rows3, table = r3(rec3)
    rows3[0]["note"] += f"; worst cell (largest share failing after M × 5, C4 + C4b): R n=100, {share.max():.4f}"
    rows = rows1 + rows2 + rows3
    seeds = f"[{config.GLOBAL_SEED}, 31, ...]; R3 and R2 datasets: Step 0 streams"
    for r in rows:
        r.update(commit=commit, seed=seeds)
    for r in table + rec3 + long1 + long2:
        r["commit"] = commit
    write_csv(HERE / "tables" / "step3a_checks.csv", rows)
    write_csv(HERE / "tables" / "step3a_table.csv", table)
    write_csv(HERE / "data" / "step3a_runs.csv", rec3)
    write_csv(HERE / "data" / "step3a_r1r2.csv", long1 + long2,
              ["check", "model", "n", "dataset", "method", "j", "p", "lo", "med", "hi", "commit"])
    figure(res2, HERE / "figs" / "step3a_failed_runs.png", commit)
    for r in rows:
        print(f"{r['passed']:<5} {r['check']:<34} {r['metric'][:80]:<80} {r['value']:>10} {r['threshold']}\n      {r['note']}")
    print(pd.DataFrame(table).to_string(index=False))
    for x in res2:
        print(f"{x['check']:>4} {x['rep']:>4} T={x['T']:.2f} S={x['S']:+.2f} esc ESS {x['pipe']['esc_ess']:.0f} "
              f"k̂ {x['pipe']['esc_khat']:.2f} -> {x['pipe']['status']} ESS {x['pipe']['ess']:.0f} k̂ {x['pipe']['khat']:.2f} "
              f"max|z| {np.abs(x['z']).max():.2f} rhat {x['rhat']:.4f}")
    n_pass = sum(r["passed"] == "PASS" for r in rows)
    n_rule = sum(r["passed"] in ("PASS", "FAIL") for r in rows)
    print(f"\n{n_pass}/{n_rule} pass   ({time.time() - t0:.0f}s, {commit})")


if __name__ == "__main__":
    main()
