"""Step 3 — full prior set x probit truth (Posterior_Study_Plan.md v2, Steps 3-4).

Question: with the simplest truth, how do the 11 priors compare in coverage and width, per tail?

Setting (same as Steps 1-2): probit truth (median 0, IQR 1); Bruceton start 0, step 0.74 IQR; LS-Q prior
m ~ N(0, 0.25^2), log IQR ~ N(0, 0.25^2); n in {20, 40, 60, 100}; 1,000 datasets per n; 9 levels p.
Prior set (config.PRIORS, plan order): P0, R, R-wide-S, P-C-P, P-C-H, P-C-L, P-R-H, P-R-L, P-D-P, P-Sym, P-Dir.
  P0 = Step 1 runs and R = Step 2 runs, reused (data/step1_runs.csv, data/step2_runs.csv).
  The other 9 are fitted here to Step 1's datasets (stream [GLOBAL_SEED, 1, 0, n, rep]): paired comparisons.
IS with the plan's rule and the Step 3a resampling step (approved 2026-12-21): M = 20,000, then M x 5, then
resampling; every run counted as plain / resampled / flagged.

Metrics (Step 1 definitions): coverage, width, bias, shrinkage; stored RMSE, misses, truth percentile.
Every number carries its MC standard error.

Added (Tal, 2026-12-21): posterior of T vs its prior at n = 100 under R, to explain the Step 2 outward tail
bias. Step 2's n = 100 runs are recomputed from their own stream (they must equal data/step2_runs.csv).

Random streams: datasets [GLOBAL_SEED, 1, 0, n, rep]; IS [GLOBAL_SEED, 3, 1, prior index, n, rep]
(prior index = position in config.PRIORS); T posterior = Step 2's IS stream [GLOBAL_SEED, 2, 1, 100, rep].

Run:  python posterior_study/step3_priors.py   (needs data/step1_runs.csv, data/step2_runs.csv)
  -> data/step3_runs.csv.gz, data/step3_T_posterior.csv, tables/step3_table.csv, tables/step3_metrics_full.csv,
     tables/step3_T_summary.csv,
     tables/step3_checks.csv, figs/step3_cov_width.png, figs/step3_T_posterior.png,
     figs/step3_profile_{coverage,width,bias,shrinkage}.png (appendix)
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
from step1_baseline import P, P_MAIN, TRUE_CDF, TRUE_Q, N_COLORS, bonf, metrics, mean_se, write_csv
from step2_flex import data_hash

HERE = Path(__file__).resolve().parent
STEP = 3
STREAM_IS = 1
PRIORS = list(config.PRIORS)
REUSED = {"P0": "step1_runs.csv", "R": "step2_runs.csv"}
NEW = [k for k in PRIORS if k not in REUSED]
# figure order: grouped by centre, probit-centred by spread
GROUPS = [("probit centre", ["P0", "P-C-P", "R", "R-wide-S", "P-Sym", "P-D-P"]),
          ("heavy centre (T = 3)", ["P-C-H", "P-R-H"]),
          ("left-skew centre (S = −0.5)", ["P-C-L", "P-R-L"]),
          ("right-skew centre (S = +0.5)", ["P-Dir"])]
FIG_ORDER = [k for _, g in GROUPS for k in g]
GREY = "#8a8a8a"


def chk(check, metric, value, threshold, passed, note=""):
    v = f"{value:.3e}" if isinstance(value, float) else value
    return dict(step=STEP, check=check, metric=metric, value=v, threshold=threshold,
                passed=passed if isinstance(passed, str) else ("PASS" if passed else "FAIL"), note=note)


# ---------------------------------------------------------------- runs
def dataset(n, rep):
    return post.summarize(*post.bruceton(n, TRUE_CDF, config.X1, config.STEP_D, config.rng(1, 0, n, rep)))


def run_cell(args):
    prior, n = args
    shape = config.PRIORS[prior]
    pi = PRIORS.index(prior)
    out = []
    for rep in range(config.N_DATASETS):
        d = dataset(n, rep)
        r = post.is_posterior(d, shape, config.rng(STEP, STREAM_IS, pi, n, rep), resample_step=True)
        pct = post.truth_percentile(r, TRUE_Q)
        rec = dict(prior=prior, n=n, rep=rep, n_levels=len(d[0]), fires=int(d[1].sum()), data_hash=data_hash(d),
                   all_same=int(d[1].sum() in (0, n)), status=r["status"], rounds=r["rounds"],
                   ess=r["ess"], khat=r["khat"], M=r["M"], first_ess=r["first_ess"], first_khat=r["first_khat"],
                   escalated=int(r["escalated"]), flagged=int(r["flagged"]))
        for j, p in enumerate(P):
            rec.update({f"lo_{p}": r["lo"][j], f"med_{p}": r["med"][j], f"hi_{p}": r["hi"][j],
                        f"prior_lo_{p}": r["prior_lo"][j], f"prior_hi_{p}": r["prior_hi"][j], f"pct_{p}": pct[j]})
        out.append(rec)
    return out


def load_reused():
    out = []
    for prior, f in REUSED.items():
        df = pd.read_csv(HERE / "data" / f).drop(columns=["commit"])
        df["prior"] = prior
        df["status"] = np.where(df.flagged == 1, "flagged", "plain")
        df["rounds"] = 0
        out += df.to_dict("records")
    return out


# ---------------------------------------------------------------- posterior of T (R, n = 100, Step 2 runs)
A_GRID = np.linspace(-5, 3, 161)          # a = log(T - 2) bins


def t_posterior_cell(reps):
    shape, n = config.SHAPE["R"], 100
    out, hist = [], np.zeros(len(A_GRID) - 1)
    a0 = np.log(core.T0 - 2)
    for rep in reps:
        r = post.is_posterior(dataset(n, rep), shape, config.rng(2, 1, n, rep))      # Step 2's own stream
        a, w = r["z"][:, 0], r["w"]
        hist += np.histogram(a, A_GRID, weights=w)[0]
        o = np.argsort(a)
        cw = np.cumsum(w[o])
        out.append(dict(rep=rep, a_med=float(np.interp(0.5, cw - 0.5 * w[o], a[o])),
                        a_mean=float(w @ a), a_sd=float(np.sqrt(w @ (a - w @ a) ** 2)),
                        p_T_above_T0=float(w[a > a0].sum()), S_mean=float(w @ np.tanh(r["z"][:, 1])),
                        med_95=r["med"][7], lo_95=r["lo"][7], hi_95=r["hi"][7], med_05=r["med"][1],
                        med_99=r["med"][8], med_01=r["med"][0], escalated=int(r["escalated"])))
    return out, hist


# ---------------------------------------------------------------- checks (not results)
def sym_tests(cell, label):
    """Probit truth + prior symmetric in S: metric(p) mirrors metric(1-p); bias flips sign (paired per dataset)."""
    tests = []
    for p in P[:4]:
        pm = round(1 - p, 2)
        j, jm = list(P).index(p), list(P).index(pm)
        for name, f in [
            ("coverage", lambda r: int(r[f"lo_{p}"] <= TRUE_Q[j] <= r[f"hi_{p}"])
             - int(r[f"lo_{pm}"] <= TRUE_Q[jm] <= r[f"hi_{pm}"])),
            ("width", lambda r: (r[f"hi_{p}"] - r[f"lo_{p}"]) - (r[f"hi_{pm}"] - r[f"lo_{pm}"])),
            ("bias", lambda r: (r[f"med_{p}"] - TRUE_Q[j]) + (r[f"med_{pm}"] - TRUE_Q[jm]))]:
            v = np.array([f(r) for r in cell], float)
            s = v.std(ddof=1)
            tests.append((f"{label} {name} p={p}", 0.0 if s == 0 else v.mean() / (s / np.sqrt(len(v)))))
    v = np.array([r["med_0.5"] - TRUE_Q[4] for r in cell])
    tests.append((f"{label} bias p=0.5", v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))))
    return tests


def mirror_tests(a, b, label):
    """P-Dir = P-R-L reflected (S centre +0.5 vs -0.5, same sds). Under the probit truth, metric(P-Dir, p)
    = metric(P-R-L, 1 - p) for coverage and width, bias(P-Dir, p) = -bias(P-R-L, 1 - p). Paired per dataset."""
    a = sorted(a, key=lambda r: r["rep"]); b = sorted(b, key=lambda r: r["rep"])
    tests = []
    for j, p in enumerate(P):
        jm = len(P) - 1 - j
        pm = P[jm]
        for name, f in [
            ("coverage", lambda x, y: int(x[f"lo_{p}"] <= TRUE_Q[j] <= x[f"hi_{p}"])
             - int(y[f"lo_{pm}"] <= TRUE_Q[jm] <= y[f"hi_{pm}"])),
            ("width", lambda x, y: (x[f"hi_{p}"] - x[f"lo_{p}"]) - (y[f"hi_{pm}"] - y[f"lo_{pm}"])),
            ("bias", lambda x, y: (x[f"med_{p}"] - TRUE_Q[j]) + (y[f"med_{pm}"] - TRUE_Q[jm]))]:
            v = np.array([f(x, y) for x, y in zip(a, b)], float)
            s = v.std(ddof=1)
            tests.append((f"{label} {name} p={p}", 0.0 if s == 0 else v.mean() / (s / np.sqrt(len(v)))))
    return tests


def checks(recs, tpost, s2):
    rows = []
    df = pd.DataFrame(recs)
    new = df[df.prior.isin(NEW)]
    # K1 IS diagnostics, every run counted (plan R3 rule, now on Step 3's runs)
    cnt = new.groupby(["prior", "n"]).status.value_counts().unstack(fill_value=0)
    for s in ("plain", "resampled", "flagged"):
        if s not in cnt:
            cnt[s] = 0
    bad = int((cnt[["plain", "resampled", "flagged"]].sum(axis=1) != config.N_DATASETS).sum())
    fl = int((new.status == "flagged").sum())
    first_fail = new.assign(f=(new.first_ess < config.ESS_MIN) | (new.first_khat > config.KHAT_MAX)
                            ).groupby("prior").f.mean()
    rs = new[new.status == "resampled"].groupby("prior").size()
    rows.append(chk("K1 IS diagnostics", "runs still failing ESS ≥ 400 or k̂ ≤ 0.7 after M × 5 and resampling (flagged)",
                    fl, "= 0", fl == 0,
                    f"{len(new):,} new runs (9 priors × 4 n × 1,000); cells where plain + resampled + flagged ≠ 1,000: "
                    f"{bad}; escalated {int(new.escalated.sum())}, resampled {int((new.status == 'resampled').sum())} "
                    f"({', '.join(f'{k} {v}' for k, v in rs.items()) or 'none'}), max rounds {int(new.rounds.max())}; "
                    f"share failing at M = 20,000 by prior: "
                    + ", ".join(f"{k} {first_fail[k]:.3f}" for k in NEW)
                    + f"; min ESS {new.ess.min():.0f}, max k̂ {new.khat.max():.2f}"))
    rows.append(chk("K1 IS diagnostics", "cells where plain + resampled + flagged ≠ runs", bad, "= 0", bad == 0,
                    "36 cells; P0 and R reused from Steps 1–2 (0 flagged there)"))
    # K2 degenerate
    rows.append(chk("K2 degenerate data", "datasets with all fires or no fires (counted, kept)",
                    int(new.drop_duplicates(["n", "rep"]).all_same.sum()), "info", "info", "same datasets as Steps 1–2"))
    # K3 same datasets as Step 2 (and so Step 1): data hash per (n, rep), every prior
    h2 = s2.set_index(["n", "rep"]).data_hash
    m = new.set_index(["n", "rep"]).data_hash
    same = int((m == h2.reindex(m.index).values).all()) and len(m) == 9 * len(h2)
    rows.append(chk("K3 paired data", "every new run's dataset hash = Step 2's for the same (n, rep)", int(same), "= 1",
                    bool(same), f"{len(m):,} runs vs {len(h2):,} Step 2 datasets"))
    # K4 symmetry, new priors centred at S = 0
    sym = [k for k in NEW if config.PRIORS[k]["mS"] == 0]
    tests = []
    for k in sym:
        for n in config.N_GRID:
            tests += sym_tests([r for r in recs if r["prior"] == k and r["n"] == n], f"{k} n={n}")
    K = len(tests)
    zmax = max(abs(z) for _, z in tests)
    rows.append(chk("K4 symmetry", f"max |z| over {K} paired tests, priors with S centred at 0", float(zmax),
                    f"< {bonf(K):.2f}", zmax < bonf(K),
                    f"{', '.join(sym)}; largest: {max(tests, key=lambda t: abs(t[1]))[0]}"))
    # K4b mirror pair
    tests = []
    for n in config.N_GRID:
        tests += mirror_tests([r for r in recs if r["prior"] == "P-Dir" and r["n"] == n],
                              [r for r in recs if r["prior"] == "P-R-L" and r["n"] == n], f"n={n}")
    K = len(tests)
    zmax = max(abs(z) for _, z in tests)
    rows.append(chk("K4b mirror", f"P-Dir(p) vs P-R-L(1 − p): max |z| over {K} paired tests", float(zmax),
                    f"< {bonf(K):.2f}", zmax < bonf(K),
                    f"coverage, width equal; bias opposite; largest: {max(tests, key=lambda t: abs(t[1]))[0]}"))
    # K5 prior width per prior vs 2M-draw reference
    errs, worst = [], ""
    for i, k in enumerate(NEW):
        ref = post.quantiles(post.theta_from_z(post.sample_z(2_000_000, config.rng(STEP, 9, i), config.PRIORS[k])), P)
        ref_w = np.diff(np.quantile(ref, config.CI, axis=1), axis=0)[0]
        sub = new[new.prior == k]
        e = [abs((sub[f"prior_hi_{p}"] - sub[f"prior_lo_{p}"]).mean() / ref_w[j] - 1) for j, p in enumerate(P)]
        if max(e) > max(errs, default=0):
            worst = f"{k} p={P[int(np.argmax(e))]}"
        errs += e
    rows.append(chk("K5 prior width", "max relative error, mean IS prior 90% width vs 2M-draw reference, 9 priors × 9 p",
                    float(max(errs)), "< 0.01", max(errs) < 0.01, f"shrinkage denominator; largest: {worst}"))
    # K6 the T-posterior runs reproduce Step 2 (n = 100)
    t = pd.DataFrame(tpost).set_index("rep").sort_index()
    s = s2[s2.n == 100].set_index("rep").sort_index()
    diff = float(max(np.abs(t.med_95 - s["med_0.95"]).max(), np.abs(t.lo_95 - s["lo_0.95"]).max(),
                     np.abs(t.hi_95 - s["hi_0.95"]).max(), np.abs(t.med_05 - s["med_0.05"]).max()))
    rows.append(chk("K6 T posterior = Step 2 runs", "max |recomputed − stored| over q₀.₀₅, q₀.₉₅ points, n = 100",
                    diff, "< 1e-9", diff < 1e-9, f"{len(t):,} runs recomputed from Step 2's stream"))
    return rows


# ---------------------------------------------------------------- figures
def fig_cov_width(full, path, commit):
    panels = [("coverage", 0.05, "Coverage, q₀.₀₅"), ("coverage", 0.95, "Coverage, q₀.₉₅"),
              ("width", 0.05, "Width, q₀.₀₅ (IQR units)"), ("width", 0.95, "Width, q₀.₉₅ (IQR units)")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 6.2), sharey=True)
    ypos, y = {}, 0
    for _, g in GROUPS:
        for k in g:
            ypos[k] = y; y += 1
        y += 0.8
    se90 = np.sqrt(0.09 / config.N_DATASETS)
    for ax, (key, p, title) in zip(axes, panels):
        if key == "coverage":
            ax.axvspan(0.9 - 2 * se90, 0.9 + 2 * se90, color="#b0b0b0", alpha=0.25, lw=0)
            ax.axvline(0.9, color="#6b6b6b", lw=1, ls="--")
        for k in FIG_ORDER:
            rr = sorted([r for r in full if r["prior"] == k and r["p"] == p], key=lambda r: r["n"])
            xs = [r[key] for r in rr]
            ax.plot(xs, [ypos[k]] * len(xs), color="#c9c9c9", lw=1, zorder=1)
            for r in rr:
                ax.errorbar(r[key], ypos[k], xerr=2 * r[f"{key}_se"], fmt="o", ms=6, color=N_COLORS[r["n"]],
                            mec="white", mew=1, elinewidth=1, capsize=0, zorder=3)
        ax.set_title(title, fontsize=10, loc="left")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([ypos[k] for k in FIG_ORDER], FIG_ORDER, fontsize=9)
    axes[0].invert_yaxis()
    for name, g in GROUPS:
        axes[0].text(-0.36, ypos[g[0]] - 0.75, name, transform=axes[0].get_yaxis_transform(), fontsize=8.5,
                     color="#4a4a4a", style="italic", ha="left", va="center")
    for ax in axes[:2]:
        ax.set_xlabel("share of datasets covering q_p(true)")
    for ax in axes[2:]:
        ax.set_xlabel("mean 90% interval width")
    handles = [plt.Line2D([], [], color=N_COLORS[n], marker="o", ls="", ms=6, label=f"n = {n}") for n in config.N_GRID]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Step 3 — 11 shape priors, probit truth, Bruceton; same 1,000 datasets per n; bars ±2 MC SE; "
                 "grey band 90% ± 2 SE", fontsize=11, x=0.01, ha="left")
    fig.text(0.99, 0.005, commit, ha="right", va="bottom", fontsize=6, color=GREY)
    fig.tight_layout(rect=(0.04, 0.02, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_T(tpost, hist, path, commit):
    t = pd.DataFrame(tpost)
    a0 = np.log(core.T0 - 2)
    R = config.SHAPE["R"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axes[0]
    mid, wbin = 0.5 * (A_GRID[1:] + A_GRID[:-1]), np.diff(A_GRID)
    ax.fill_between(mid, norm.pdf(mid, R["mT"], R["sT"]), color="#b0b0b0", alpha=0.45, lw=0, label="prior R")
    ax.plot(mid, hist / len(t) / wbin, color="#257de0", lw=2, label="posterior, averaged over 1,000 datasets")
    ax.axvline(a0, color="#4a4a4a", lw=1, ls="--")
    ax.set_ylim(0, 0.75)
    ax.text(a0 + 0.06, 0.56, "true T = T₀ (probit)", fontsize=8, color="#4a4a4a", va="bottom", ha="left")
    ticks = [2.02, 2.1, 2.4, 3, 4, 6, 12]
    ax.set_xticks(np.log(np.array(ticks) - 2), [f"{v:g}" for v in ticks])
    ax.set_xlim(A_GRID[0], A_GRID[-1])
    ax.set_xlabel("T (log(T − 2) scale)")
    ax.set_ylabel("density of log(T − 2)")
    ax.set_title("(a) Posterior of T vs its prior, SAS + R, n = 100", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax = axes[1]
    ax.scatter(t.a_med, t.med_95 - TRUE_Q[7], s=10, color="#257de0", alpha=0.4, lw=0)
    ax.axhline(0, color="#6b6b6b", lw=1, ls="--")
    ax.axvline(a0, color="#4a4a4a", lw=1, ls="--")
    ax.set_xticks(np.log(np.array(ticks[1:5]) - 2), [f"{v:g}" for v in ticks[1:5]])
    ax.set_xlabel("posterior median of T, per dataset (log(T − 2) scale)")
    ax.set_ylabel("q₀.₉₅ posterior median − truth (IQR)")
    ax.set_title("(b) Tail error vs where the dataset puts T", fontsize=10, loc="left")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Step 3 — posterior of T under prior R, probit truth, n = 100 (the Step 2 runs)", fontsize=11,
                 x=0.01, ha="left")
    fig.text(0.99, 0.005, commit, ha="right", va="bottom", fontsize=6, color=GREY)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_profile(full, key, title, path, commit):
    fig, axes = plt.subplots(3, 4, figsize=(14, 9), sharex=True, sharey=True)
    xs = norm.ppf(P)
    for ax, k in zip(axes.flat, FIG_ORDER):
        for n in config.N_GRID:
            rr = sorted([r for r in full if r["prior"] == k and r["n"] == n], key=lambda r: r["p"])
            y = np.array([r[key] for r in rr]); se = np.array([r[f"{key}_se"] for r in rr])
            ax.fill_between(xs, y - 2 * se, y + 2 * se, color=N_COLORS[n], alpha=0.15, lw=0)
            ax.plot(xs, y, color=N_COLORS[n], lw=1.6, marker="o", ms=3)
        ref = {"coverage": 0.9, "bias": 0.0, "shrinkage": 1.0}.get(key)
        if ref is not None:
            ax.axhline(ref, color="#6b6b6b", lw=1, ls="--")
        ax.set_title(k, fontsize=10, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#e6e6e6", lw=0.6)
        ax.set_xticks(xs, [f"{p:g}" for p in P], fontsize=7)
    leg = axes.flat[-1]
    leg.axis("off")
    leg.legend(handles=[plt.Line2D([], [], color=N_COLORS[n], lw=2, label=f"n = {n}") for n in config.N_GRID],
               frameon=False, fontsize=10, loc="center")
    for ax in axes[-1]:
        ax.set_xlabel("p (normal-quantile scale)")
    fig.suptitle(f"Step 3 (appendix) — {title} vs quantile level, per prior; probit truth; bands ±2 MC SE",
                 fontsize=11, x=0.01, ha="left")
    fig.text(0.99, 0.005, commit, ha="right", va="bottom", fontsize=6, color=GREY)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    commit = config.provenance()
    s2 = pd.read_csv(HERE / "data" / "step2_runs.csv")
    with Pool(4) as pool:
        new = [r for c in pool.map(run_cell, [(k, n) for k in NEW for n in config.N_GRID]) for r in c]
        print(f"runs done {time.time() - t0:.0f}s", flush=True)
        parts = pool.map(t_posterior_cell, np.array_split(np.arange(config.N_DATASETS), 8))
        print(f"T posterior done {time.time() - t0:.0f}s", flush=True)
    tpost = [r for part, _ in parts for r in part]
    hist = sum(h for _, h in parts)
    recs = load_reused() + new
    full = []
    for k in PRIORS:
        full += [dict(prior=k, **m) for m in metrics([r for r in recs if r["prior"] == k])]
    crows = checks(recs, tpost, s2)
    seeds = (f"data [{config.GLOBAL_SEED}, 1, 0, n, rep]; IS [{config.GLOBAL_SEED}, 3, 1, prior, n, rep]; "
             f"P0 / R / T posterior: Steps 1 / 2 streams")
    for rows in (full, crows):
        for r in rows:
            r.update(commit=commit, seed=seeds)
    main_rows = [dict(prior=r["prior"], n=r["n"], p=r["p"],
                      **{k: f"{r[k]:.3f} ± {r[f'{k}_se']:.3f}" for k in ("coverage", "width", "bias", "shrinkage")},
                      commit=commit) for r in full if r["p"] in P_MAIN]
    t = pd.DataFrame(tpost)
    a_prior = config.SHAPE["R"]
    tsum = dict(mean_post_median_a=mean_se(t.a_med), mean_post_sd_a=mean_se(t.a_sd), prior_sd_a=a_prior["sT"],
                mean_P_T_above_T0=mean_se(t.p_T_above_T0), mean_post_S=mean_se(t.S_mean),
                corr_a_med_err95=float(np.corrcoef(t.a_med, t.med_95 - TRUE_Q[7])[0, 1]))
    t["commit"] = commit
    # outputs
    df = pd.DataFrame(new)
    df["commit"] = commit
    df.to_csv(HERE / "data" / "step3_runs.csv.gz", index=False, float_format="%.7g")
    t.to_csv(HERE / "data" / "step3_T_posterior.csv", index=False)
    write_csv(HERE / "tables" / "step3_T_summary.csv",
              [dict(quantity=k, value=v[0] if isinstance(v, tuple) else v, se=v[1] if isinstance(v, tuple) else "",
                    commit=commit) for k, v in tsum.items()])
    write_csv(HERE / "tables" / "step3_metrics_full.csv", full)
    write_csv(HERE / "tables" / "step3_table.csv", main_rows)
    write_csv(HERE / "tables" / "step3_checks.csv", crows)
    figs = HERE / "figs"
    figs.mkdir(exist_ok=True)
    fig_cov_width(full, figs / "step3_cov_width.png", commit)
    fig_T(tpost, hist, figs / "step3_T_posterior.png", commit)
    for key, title in [("coverage", "coverage"), ("width", "width (IQR units)"), ("bias", "bias (IQR units)"),
                       ("shrinkage", "shrinkage")]:
        fig_profile(full, key, title, figs / f"step3_profile_{key}.png", commit)
    # console
    for r in crows:
        print(f"{r['passed']:<5} {r['check']:<26} {r['metric'][:78]:<78} {r['value']:>10} {r['threshold']}\n      {r['note']}")
    print("\nT posterior (R, n = 100):", {k: (np.round(v, 4) if not isinstance(v, tuple) else tuple(np.round(v, 4)))
                                         for k, v in tsum.items()})
    print(f"  prior P(T > T0) = 0.5; prior median a = {a_prior['mT']:.4f}")
    tab = pd.DataFrame(full)
    for key in ("coverage", "width", "bias", "shrinkage"):
        print(f"\n{key}")
        print(tab[tab.p.isin(P_MAIN)].pivot_table(index="prior", columns=["p", "n"], values=key)
              .loc[FIG_ORDER].round(3).to_string())
    print(f"\nmax SE: " + ", ".join(f"{k} {tab[f'{k}_se'].max():.4f}" for k in ("coverage", "width", "bias", "shrinkage")))
    print(f"\n({time.time() - t0:.0f}s, {commit})")


if __name__ == "__main__":
    main()
