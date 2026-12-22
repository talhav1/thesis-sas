"""Step 4c C — resampling rounds 2-3 (Posterior_Study_Plan.md, Step 4c C).

Question: is the resampling step still right when one round is not enough?
Probit truth, Bruceton from the true median, n = 100, prior R with its median centred 3, 4, 5, 6 prior sds
(0.75-1.5 IQR) below the true median; Step 1 datasets rep 0-99 at every offset.
The first 10 runs (by offset, then dataset) that needed round 2 or 3 and passed are compared with MCMC as in
Step 3a R2: replicates of the resampled estimate, each from a fresh plain M x 5 run, vs 32 chains x 2.5M iterations.

Two replicate groups per dataset, one Bonferroni bound over both:
  'needed 2-3'  the first 100 replicates that needed round 2 or 3 and passed (the question itself)
  'any'         the first 100 replicates, whatever the round, flagged ones left out and counted (Step 3a R2)
MCMC starts: 16 chains from the shifted prior, 16 from R centred at the truth. The proposal covariance comes from
plain IS under the truth-centred R, then a pilot; nothing in the reference uses the resampler.

Fix (Tal, 2026-12-22): the first version stopped at the first passing round and failed C1 (max |z| 4.78, limit 3.91).
post.resample now runs one more round after the first pass. "Needed round 2-3" = first passed at round 2 or 3.
step4c_c_diagnose.py keeps the old version for the record.

Random streams: datasets [GLOBAL_SEED, 1, 0, 100, rep]; runs [GLOBAL_SEED, 43, 1, offset, rep];
replicates [GLOBAL_SEED, 43, 2, offset, rep, j]; MCMC [GLOBAL_SEED, 43, 3, offset, rep].

Run:  python posterior_study/step4c_c_rounds.py [--reuse | --reuse-mcmc]     (about 10 min, mostly MCMC)
  --reuse: figures and tables from saved results; --reuse-mcmc: new runs and replicates, stored MCMC reference
  -> data/step4c_c_runs.csv, data/step4c_c_mcmc.csv, tables/step4c_c_table.csv, tables/step4c_checks.csv (C rows),
     figs/step4c_c_rounds.png
"""
import sys
import time
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import post
from step1_baseline import TRUE_Q, bonf
from step3_priors import dataset
from step3a_resample import MC_BURN, MC_CHAINS, MC_ITER, MC_THIN, PILOT, STATS, stats
from step4c_common import COLORS, HERE, P, accounting, chk, finish, run_record, save_checks, status_note

STEP, N = 43, 100
OFFSETS, N_DATA = [3, 4, 5, 6], 100              # prior sds below the true median; datasets per offset
N_COMPARE, N_REP, MAX_REP = 10, 100, 2000
RUNS, MCMC = HERE / "data" / "step4c_c_runs.csv", HERE / "data" / "step4c_c_mcmc.csv"
GROUPS = ["needed 2-3", "any"]


def shape_at(k):
    return dict(config.PRIORS["R"], m0=-k * config.LS_SD)


def run_task(args):
    k, reps = args
    return [run_record(dataset(N, rep), shape_at(k), config.rng(STEP, 1, k, rep), TRUE_Q, offset=k, rep=rep)
            for rep in reps]


# ---------------------------------------------------------------- replicates of the resampled estimate
def replicate(k, rep, j, extra=config.RS_EXTRA):
    d, shape = dataset(N, rep), shape_at(k)
    rng = config.rng(STEP, 2, k, rep, j)
    r0 = post.is_once(d, shape, config.M_DRAWS * config.M_ESCALATE, rng)
    r = post.resample(d, shape, r0, rng, extra=extra)
    return dict(j=j, rounds=r["rounds"], ok=r["rs_ok"], start_fail=not post.passes(r0), start_ess=r0["ess"],
                ess=r["ess"], khat=r["khat"], stats=stats(r))


def replicate_block(args):
    k, rep, js, *extra = args
    return [replicate(k, rep, j, *extra) for j in js]


def replicates(pool, chosen):
    """Blocks of 100 replicates per dataset until 100 of them needed round 2-3 and passed (or MAX_REP)."""
    got = {c: [] for c in chosen}
    need = list(chosen)
    while need:
        tasks = [(*c, range(len(got[c]) + i, len(got[c]) + i + 25)) for c in need for i in range(0, 100, 25)]
        for t, out in zip(tasks, pool.map(replicate_block, tasks, chunksize=1)):
            got[t[:2]] += out
        need = [c for c in need if sum(r["ok"] and r["rounds"] >= 2 for r in got[c]) < N_REP and len(got[c]) < MAX_REP]
    return got


# ---------------------------------------------------------------- MCMC reference (settings of Step 3a R2)
def mcmc_task(args):
    k, rep = args
    d, shape = dataset(N, rep), shape_at(k)
    rng = config.rng(STEP, 3, k, rep)
    R = config.PRIORS["R"]
    z0 = np.vstack([post.sample_z(MC_CHAINS // 2, rng, shape), post.sample_z(MC_CHAINS // 2, rng, R)])
    r = post.is_once(d, R, config.M_DRAWS, rng)
    _, cov = post.weighted_moments(r["z"], r["w"], np.ones(4, bool))
    pil, _ = post.rwm(d, shape, z0, cov * 2.38 ** 2 / 4, n_iter=PILOT, burn=PILOT // 2, thin=10, rng=rng)
    cov = np.cov(pil.reshape(-1, 4).T) * 2.38 ** 2 / 4
    draws, acc = post.rwm(d, shape, pil[:, -1], cov, n_iter=MC_ITER, burn=MC_BURN, thin=MC_THIN, rng=rng)
    pooled, se, rhat = np.empty((3, len(P))), np.empty((3, len(P))), 0.0
    probs = [config.CI[0], 0.5, config.CI[1]]
    for j, p in enumerate(P):
        q = post.quantiles(post.theta_from_z(draws), [p])[0]                 # (chains, kept)
        pooled[:, j] = np.quantile(q, probs)
        se[:, j] = np.quantile(q, probs, axis=1).std(1, ddof=1) / np.sqrt(len(q))
        h = q.shape[1] // 2
        sp = np.concatenate([q[:, :h], q[:, h:2 * h]])
        W = sp.var(1, ddof=1).mean()
        rhat = max(rhat, float(np.sqrt(((h - 1) / h * W + sp.mean(1).var(ddof=1)) / W)))
    return dict(pooled=pooled, se=se, rhat=rhat, acc=acc)


def stored_mcmc(chosen):
    """The MCMC reference saved by an earlier full run (it does not depend on the resampler)."""
    c = pd.read_csv(MCMC)
    c = c[c.group == "any"]
    ref = {}
    for k, rep in chosen:
        g = c[(c.offset == k) & (c.rep == rep)]
        assert len(g) == len(STATS) * len(P), f"no stored MCMC for {(k, rep)}"
        grid = lambda v: g.pivot(index="stat", columns="p", values=v).loc[list(STATS), list(P)].to_numpy()
        ref[(k, rep)] = dict(pooled=grid("mcmc"), se=grid("mcmc_se"), rhat=g.rhat.iloc[0], acc=g.acceptance.iloc[0])
    return ref


def comparison(got, ref, df):
    """Long frame: one row per dataset x group x statistic x p."""
    rows = []
    for (k, rep), reps in got.items():
        m = ref[(k, rep)]
        sel = {"needed 2-3": [r for r in reps if r["ok"] and r["rounds"] >= 2][:N_REP],
               "any": [r for r in reps[:N_REP] if r["ok"]]}
        own = df[(df.offset == k) & (df.rep == rep)].iloc[0]
        for g, rr in sel.items():
            x = np.array([r["stats"] for r in rr])
            mean, se = x.mean(0), x.std(0, ddof=1) / np.sqrt(len(x))
            z = (mean - m["pooled"]) / np.sqrt(se ** 2 + m["se"] ** 2)
            for i, s in enumerate(STATS):
                for j, p in enumerate(P):
                    rows.append(dict(offset=k, rep=rep, group=g, stat=s, p=p, n_rep=len(rr),
                                     max_rounds=max(r["rounds"] for r in rr), resampled=mean[i, j], resampled_se=se[i, j],
                                     mcmc=m["pooled"][i, j], mcmc_se=m["se"][i, j], diff=mean[i, j] - m["pooled"][i, j],
                                     z=z[i, j], run_value=own[f"{s}_{p}"], run_rounds=own.rounds, rhat=m["rhat"],
                                     acceptance=m["acc"], reps_tried=len(reps),
                                     flagged_first100=sum(not r["ok"] for r in reps[:N_REP]),
                                     flagged_all=sum(not r["ok"] for r in reps),
                                     rounds3_used=sum(r["rounds"] == 3 for r in rr)))
    return pd.DataFrame(rows)


def checks(df, cmp):
    rows = []
    if cmp is None:
        rows.append(chk("C1 resampled = MCMC", "runs that needed round 2 or 3 and passed", 0, "info", "info",
                        "round 2 never needed: question closed"))
    else:
        K, i = len(cmp), cmp.z.abs().idxmax()
        w, zmax, u = cmp.loc[i], float(cmp.z.abs().max()), cmp.drop_duplicates(["offset", "rep"])
        by = cmp.groupby("group")
        rows.append(chk("C1 resampled = MCMC", f"max |mean resampled − MCMC| / combined MC SE, {K} tests", zmax,
                        f"< {bonf(K):.2f}", zmax < bonf(K) and cmp.n_rep[cmp.group == GROUPS[0]].min() == N_REP,
                        f"{len(u)} datasets × 2 replicate groups × 27 points; max |z| "
                        + ", ".join(f"{g} {by.get_group(g).z.abs().max():.2f}" for g in GROUPS)
                        + f"; max |difference| {cmp['diff'].abs().max():.4f} IQR; largest: offset {w.offset}, rep {w.rep}, "
                          f"{w.group}, {w.stat} p={w.p} (z = {w.z:+.2f})"))
        rows.append(chk("C1 MCMC reference", "max split R-hat over q_p", float(cmp.rhat.max()), "≤ 1.01",
                        cmp.rhat.max() <= 1.01, f"max MC SE of the compared points {cmp.mcmc_se.max():.4f} IQR; "
                        f"acceptance {cmp.acceptance.min():.2f}–{cmp.acceptance.max():.2f}"))
        rows.append(chk("C1 info: replicates", "replicates drawn; flagged among them",
                        f"{int(u.reps_tried.sum())}; {int(u.flagged_all.sum())}", "info", "info",
                        f"replicates in the 'needed 2-3' group that used round 3: "
                        f"{int(cmp[cmp.group == GROUPS[0]].drop_duplicates(['offset', 'rep']).rounds3_used.sum())}; "
                        f"one pipeline run vs MCMC: max |difference| {(cmp.run_value - cmp.mcmc).abs().max():.3f} IQR"))
    fl, bad = accounting(df, ["offset"], N_DATA, len(OFFSETS))
    rows.append(chk("C2 run accounting", "offsets where plain + resampled + flagged ≠ 100", bad, "= 0", bad == 0,
                    status_note(df)))
    fails = (df.ess < config.ESS_MIN) | (df.khat > config.KHAT_MAX)
    wrong = int((fails != (df.status == "flagged")).sum() + (df.flagged != (df.status == "flagged")).sum())
    rows.append(chk("C2 flagging", "runs where failing ESS ≥ 400 or k̂ ≤ 0.7 and the flag disagree", wrong, "= 0", wrong == 0,
                    f"{fl} flagged (correct flagging is not a failure)"))
    return rows


def table(df, commit):
    rows = []
    for k, g in df.groupby("offset"):
        rs = g[g.status == "resampled"]
        rows.append(dict(offset_sd=k, offset_iqr=k * config.LS_SD, runs=len(g), plain_M=int((g.escalated == 0).sum()),
                         plain_Mx5=int(((g.status == "plain") & (g.escalated == 1)).sum()),
                         **{f"round_{r}": int((rs.rounds == r).sum()) for r in (1, 2, 3)},
                         flagged=int(g.flagged.sum()), min_ess_unflagged=round(g[g.flagged == 0].ess.min()),
                         max_khat_unflagged=round(g[g.flagged == 0].khat.max(), 2), commit=commit))
    return pd.DataFrame(rows)


def figure(tab, cmp, commit):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=[1, 1.3]))
    ax, left = axes[0], np.zeros(len(tab))
    y = np.arange(len(tab))
    for col, lab, c in [("plain_M", "plain, M", "#e3e3e3"), ("plain_Mx5", "plain, M × 5", "#bdbdbd"),
                        ("round_1", "round 1", "#9dc8f7"), ("round_2", "round 2", "#338ced"),
                        ("round_3", "round 3", "#0e3d7e"), ("flagged", "flagged", "#f47230")]:
        v = tab[col].to_numpy()
        ax.barh(y, v, left=left, color=c, edgecolor="white", lw=1.5, height=0.62, label=lab)
        for yi, vi, li in zip(y, v, left):
            if vi >= 5:
                ax.text(li + vi / 2, yi, vi, ha="center", va="center", fontsize=8.5,
                        color="white" if col in ("round_2", "round_3") else "#2b2b2b")
        left += v
    ax.set_yticks(y, [f"{k} sd ({q:g} IQR)" for k, q in zip(tab.offset_sd, tab.offset_iqr)])
    ax.invert_yaxis()
    ax.set_xlabel("runs (of 100)")
    ax.set_title("(a) Stage at which each run first passed, by prior offset", fontsize=10, loc="left", pad=36)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower left", bbox_to_anchor=(-0.02, 0.99))
    ax = axes[1]
    if cmp is not None:
        ids = list(dict.fromkeys(zip(cmp.offset, cmp.rep)))
        for gi, (g, c) in enumerate(zip(GROUPS, COLORS[1:])):
            for i, (k, rep) in enumerate(ids):
                s = cmp[(cmp.offset == k) & (cmp.rep == rep) & (cmp.group == g)]
                ax.scatter(np.full(len(s), i + (gi - 0.5) * 0.3), s.z, s=14, color=c, alpha=0.55, lw=0,
                           label=("needed round 2–3" if gi == 0 else "any round") if i == 0 else None)
        b = bonf(len(cmp))
        for v in (-b, b):
            ax.axhline(v, color="#6b6b6b", lw=1, ls="--")
        ax.axhline(0, color="#c9c9c9", lw=1)
        ax.text(len(ids) - 0.5, b + 0.1, f"pass limit ±{b:.2f}", ha="right", va="bottom", fontsize=8, color="#4a4a4a")
        ax.set_ylim(-b - 1.2, b + 1.2)
        ax.set_xticks(range(len(ids)), [f"{k} sd\n#{rep}" for k, rep in ids], fontsize=8)
        ax.set_ylabel("z = (resampled − MCMC) / MC SE")
        ax.set_xlabel("prior offset, dataset")
        ax.set_title("(b) Resampled vs MCMC, 27 points per dataset", fontsize=10, loc="left", pad=36)
        ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower left", bbox_to_anchor=(-0.02, 0.99))
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    finish(fig, "Step 4c C — prior median moved 3–6 prior sds from the truth; probit truth, prior R, n = 100",
           HERE / "figs" / "step4c_c_rounds.png", commit, plt, top=0.99)


def main():
    t0, commit = time.time(), config.provenance()
    if "--reuse" in sys.argv:
        df = pd.read_csv(RUNS)
        cmp = pd.read_csv(MCMC) if MCMC.exists() else None
    else:
        with Pool(4) as pool:
            recs = [r for c in pool.map(run_task, [(k, range(i, i + 25)) for k in OFFSETS for i in range(0, N_DATA, 25)])
                    for r in c]
            df = pd.DataFrame(recs).sort_values(["offset", "rep"]).reset_index(drop=True)
            df.assign(commit=commit).to_csv(RUNS, index=False)
            sel = df[(df.status == "resampled") & (df.rounds >= 2)].head(N_COMPARE)
            chosen = [(int(k), int(r)) for k, r in zip(sel.offset, sel.rep)]
            print(f"runs {time.time() - t0:.0f}s; compared with MCMC: {chosen}", flush=True)
            cmp = None
            if chosen:
                got = replicates(pool, chosen)
                print(f"replicates {time.time() - t0:.0f}s", flush=True)
                ref = stored_mcmc(chosen) if "--reuse-mcmc" in sys.argv else \
                    dict(zip(chosen, pool.map(mcmc_task, chosen, chunksize=1)))
                print(f"MCMC {time.time() - t0:.0f}s", flush=True)
                cmp = comparison(got, ref, df)
                cmp.assign(commit=commit).to_csv(MCMC, index=False)
    tab = table(df, commit)
    tab.to_csv(HERE / "tables" / "step4c_c_table.csv", index=False)
    save_checks("C", checks(df, cmp), commit)
    figure(tab, cmp, commit)
    print(tab.drop(columns="commit").to_string(index=False))
    if cmp is not None:
        g = cmp.groupby(["offset", "rep", "group"])
        print(g.agg(n_rep=("n_rep", "first"), tried=("reps_tried", "first"), flagged=("flagged_all", "first"),
                    max_z=("z", lambda v: v.abs().max()), max_diff=("diff", lambda v: v.abs().max()),
                    rhat=("rhat", "first")).round(4).to_string())


if __name__ == "__main__":
    main()
