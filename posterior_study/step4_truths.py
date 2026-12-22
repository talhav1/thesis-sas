"""Step 4 — full prior set x non-probit truths: analysis (Posterior_Study_Plan.md v2, Step 4).

Question: does the prior study's Step 7 class (truth in the prior's central 50% / central 90% / outside)
predict posterior coverage per tail?

Reads the 12 shards written by step4_run.py (data/step4/*.csv.gz; 11 priors x 4 n x 1,000 datasets each).
Truths: Logistic, Cloglog, Lognormal, Beta(5,8), SAS-light, SAS-heavy, SAS-heavy-skew (prior-study catalog)
+ E7 supplementary Gamma(2), Weibull(1.5), InvGauss(1), t3, Beta(2,5); each rescaled to median 0, IQR 1.
True quantiles come from the curve itself, so SAS's representability gap shows up as bias.

Step 7 class: prior_study/explore/e7_matrix.csv (10 priors x 13 curves; class from the more extreme of the
prior percentiles of the curve's R95 and R05; '*' = could flip within 2 MC SE). P0 is a point mass at probit,
so every non-probit truth is outside it: class 'outside' by construction (marked as such).

Metrics (Step 1 definitions, units of the truth's IQR): coverage, width, bias, shrinkage; stored RMSE, misses,
truth percentile. Every number carries its MC standard error.

Run:  python posterior_study/step4_truths.py      (after step4_run.py has written all 12 shards)
  -> tables/step4_table.csv, tables/step4_metrics_full.csv, tables/step4_class_summary.csv,
     tables/step4_checks.csv, figs/step4_coverage_heatmaps.png, figs/step4_coverage_vs_class.png,
     appendix: figs/step4_width_heatmaps.png, figs/step4_bias_heatmaps.png, figs/step4_profiles/<truth>.png
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.stats import norm

import config
import post
from step1_baseline import N_COLORS, P_MAIN, bonf, write_csv
from step3_priors import FIG_ORDER, GROUPS, chk as chk3
from step4_run import PRIORS, SHARDS, TRUTHS, shard_path, truth_std

HERE = Path(__file__).resolve().parent
STEP = 4
P = config.P_LEVELS
SUFFIX = {p: (str(p) if p in (0.3, 0.7) else f"{p:g}") for p in P}
MAIN_TRUTHS = [t for t in TRUTHS if t not in config.SUPPLEMENTARY4]
SYM_TRUTHS = ["Logistic", "SAS-light", "SAS-heavy", "t3"]
SYM_PRIORS = [k for k in PRIORS if config.PRIORS[k] is None or config.PRIORS[k]["mS"] == 0]
CLASSES = ["central 50%", "central 90%", "outside"]
CLASS_SHORT = {"central 50%": "50", "central 90%": "90", "outside": "out"}
GREY = "#8a8a8a"
DIVERGING = LinearSegmentedColormap.from_list("cov", ["#b3292a", "#ec4647", "#f4a3a3", "#efefef",
                                                      "#9dc8f7", "#338ced", "#1757ac"])


def chk(*a, **k):
    r = chk3(*a, **k)
    r["step"] = STEP
    return r


def q_true(truth):
    return truth_std(truth)[1](P)


# ---------------------------------------------------------------- load
def load():
    missing = [t for t in TRUTHS if not shard_path(t).exists()]
    assert not missing, f"missing shards: {missing} (run step4_run.py)"
    df = pd.concat([pd.read_csv(shard_path(t)) for t in TRUTHS], ignore_index=True)
    return df


def classes():
    e7 = pd.read_csv(config.PRIOR_DIR / "explore" / "e7_matrix.csv")
    cl = {(r.prior, r.curve): (r.cls, bool(r.borderline), r.pct_R05, r.pct_R95) for r in e7.itertuples()}
    for t in TRUTHS:
        cl[("P0", t)] = ("outside", False, np.nan, np.nan)
    return cl


# ---------------------------------------------------------------- per-run quantities, per p
def per_run(df):
    """Long frame: one row per (run, p) with cover, width, err, shrink, miss_low, miss_high, pct."""
    qt = {t: q_true(t) for t in TRUTHS}
    parts = []
    for j, p in enumerate(P):
        s = SUFFIX[p]
        q = df.truth.map({t: v[j] for t, v in qt.items()}).to_numpy()
        lo, med, hi = df[f"lo_{s}"].to_numpy(), df[f"med_{s}"].to_numpy(), df[f"hi_{s}"].to_numpy()
        pw = df[f"prior_hi_{s}"].to_numpy() - df[f"prior_lo_{s}"].to_numpy()
        parts.append(pd.DataFrame(dict(truth=df.truth, prior=df.prior, n=df.n, rep=df.rep, p=p, q_true=q,
                                       coverage=((lo <= q) & (q <= hi)).astype(float), width=hi - lo,
                                       bias=med - q, shrinkage=(hi - lo) / pw, miss_low=(q < lo).astype(float),
                                       miss_high=(q > hi).astype(float), truth_pct=df[f"pct_{s}"].to_numpy(),
                                       prior_width=pw, sq_err=(med - q) ** 2)))
    return pd.concat(parts, ignore_index=True)


def metrics(long):
    g = long.groupby(["truth", "prior", "n", "p"], sort=False)
    out = g[["q_true"]].first()
    N = g.size()
    for k in ("coverage", "width", "bias", "shrinkage", "miss_low", "miss_high", "truth_pct", "prior_width", "sq_err"):
        out[k] = g[k].mean()
        out[f"{k}_se"] = g[k].std(ddof=1) / np.sqrt(N)
    out["coverage_se"] = np.sqrt(out.coverage * (1 - out.coverage) / N)
    out["rmse"] = np.sqrt(out.sq_err)
    out["rmse_se"] = out.sq_err_se / (2 * out.rmse)
    out["N"] = N
    return out.drop(columns=["sq_err", "sq_err_se"]).reset_index()


# ---------------------------------------------------------------- checks (not results)
def z_of(v, keys, frame):
    """z = mean / (sd / sqrt N) of v within groups of `keys` (paired per dataset)."""
    g = frame.assign(v=v).groupby(keys).v
    m, s, n = g.mean(), g.std(ddof=1), g.size()
    return (m / (s / np.sqrt(n))).fillna(0.0)


def checks(df, long):
    rows = []
    # K1 IS diagnostics + run accounting
    cnt = df.groupby(["truth", "prior", "n"]).status.value_counts().unstack(fill_value=0)
    for s in ("plain", "resampled", "flagged"):
        if s not in cnt:
            cnt[s] = 0
    bad = int((cnt[["plain", "resampled", "flagged"]].sum(axis=1) != config.N_DATASETS).sum()) + \
        int(len(cnt) != len(TRUTHS) * len(PRIORS) * len(config.N_GRID))
    fl = int((df.status == "flagged").sum())
    by = df.groupby("truth")
    rows.append(chk("K1 IS diagnostics", "runs still failing ESS ≥ 400 or k̂ ≤ 0.7 after M × 5 and resampling (flagged)",
                    fl, "= 0", fl == 0,
                    f"{len(df):,} runs; escalated {int(df.escalated.sum())}, resampled {int((df.status == 'resampled').sum())}, "
                    f"max rounds {int(df.rounds.max())}; flagged by truth: "
                    + (", ".join(f"{t} {int(v)}" for t, v in by.flagged.sum().items() if v) or "none")
                    + f"; resampled by truth: "
                    + (", ".join(f"{t} {int(v)}" for t, v in by.status.apply(lambda s: (s == 'resampled').sum()).items() if v)
                       or "none")
                    + f"; min ESS {df.ess.min():.0f}, max k̂ {df.khat.max():.2f}"))
    rows.append(chk("K1 IS diagnostics", "cells where plain + resampled + flagged ≠ 1,000 (or cells missing)", bad, "= 0",
                    bad == 0, f"{len(cnt)} cells = 12 truths × 11 priors × 4 n"))
    # K2 degenerate
    u = df.drop_duplicates(["truth", "n", "rep"])
    deg = u.groupby("truth").all_same.sum()
    rows.append(chk("K2 degenerate data", "datasets with all fires or no fires (counted, kept)", int(deg.sum()), "info",
                    "info", ", ".join(f"{t} {int(v)}" for t, v in deg.items() if v) or "none in 48,000 datasets"))
    # K3 paired datasets: one hash per (truth, n, rep) across the 11 priors
    h = df.groupby(["truth", "n", "rep"]).agg(nh=("data_hash", "nunique"), k=("prior", "nunique"))
    ok = bool((h.nh == 1).all() and (h.k == len(PRIORS)).all() and len(h) == len(TRUTHS) * 4 * config.N_DATASETS)
    rows.append(chk("K3 paired data", "every (truth, n, rep): one dataset hash shared by all 11 priors", int(ok), "= 1",
                    ok, f"{len(h):,} datasets"))
    # K4 truth construction: median 0, IQR 1, F(q_p) = p; lattice table = F
    err, lat = 0.0, 0.0
    for t in TRUTHS:
        F, Q = truth_std(t)
        err = max(err, abs(float(F(0.0)) - 0.5), abs(float(Q(0.75) - Q(0.25)) - 1), float(np.abs(F(Q(P)) - P).max()))
        cdf = post.lattice_cdf(F, config.X1, config.STEP_D)
        xs = config.X1 + np.arange(-30, 31) * config.STEP_D
        lat = max(lat, float(np.abs(np.array([cdf(x) for x in xs]) - F(xs)).max()))
    rows.append(chk("K4 truth construction", "max |F(0) − 0.5|, |IQR − 1|, |F(q_p) − p| over 12 truths × 9 p",
                    float(err), "< 1e-9", err < 1e-9, f"lattice table vs F on 61 stresses: max diff {lat:.1e}"))
    rows[-1]["passed"] = "PASS" if (err < 1e-9 and lat < 1e-12) else "FAIL"
    # K5 generator: fire rate at fixed stresses (the 9 true quantiles) vs F, per truth
    N, zs = 100_000, []
    rng = config.rng(STEP, 9, 5)
    for t in TRUTHS:
        F, Q = truth_std(t)
        for x in Q(P):
            Fx = float(F(x))
            rate = post.bruceton(N, lambda _: Fx, x, 0.0, rng)[1].mean()
            zs.append(abs(rate - Fx) / np.sqrt(Fx * (1 - Fx) / N))
    K = len(zs)
    rows.append(chk("K5 generator", f"max |z|, fire rate vs F(x) at 9 true quantiles × 12 truths", float(max(zs)),
                    f"< {bonf(K):.2f}", max(zs) < bonf(K), f"{N:,} trials per stress"))
    # K6 symmetry: symmetric truth + prior symmetric in S -> metric(p) mirrors metric(1-p), bias flips sign
    L = long.set_index(["truth", "prior", "n", "rep", "p"]).sort_index()
    tl, pl = L.index.get_level_values("truth"), L.index.get_level_values("prior")
    sub = L[tl.isin(SYM_TRUTHS) & pl.isin(SYM_PRIORS)]
    tests = []
    for p in P[:4]:
        pm = round(1 - p, 2)
        a, b = sub.xs(p, level="p"), sub.xs(pm, level="p")
        frame = a.reset_index()[["truth", "prior", "n"]]
        for name, v in [("coverage", a.coverage.values - b.coverage.values), ("width", a.width.values - b.width.values),
                        ("bias", a.bias.values + b.bias.values)]:
            z = z_of(v, ["truth", "prior", "n"], frame)
            tests += [(f"{k[0]} {k[1]} n={k[2]} {name} p={p}", zz) for k, zz in z.items()]
    a = sub.xs(0.5, level="p")
    z = z_of(a.bias.values, ["truth", "prior", "n"], a.reset_index()[["truth", "prior", "n"]])
    tests += [(f"{k[0]} {k[1]} n={k[2]} bias p=0.5", zz) for k, zz in z.items()]
    K = len(tests)
    zmax = max(abs(z) for _, z in tests)
    rows.append(chk("K6 symmetry", f"max |z| over {K} paired tests, symmetric truths × S-symmetric priors", float(zmax),
                    f"< {bonf(K):.2f}", zmax < bonf(K),
                    f"truths {', '.join(SYM_TRUTHS)}; priors {', '.join(SYM_PRIORS)}; largest: "
                    f"{max(tests, key=lambda t: abs(t[1]))[0]}"))
    # K6b mirror: P-Dir(p) vs P-R-L(1 - p) under symmetric truths, paired per dataset
    tests = []
    for j, p in enumerate(P):
        pm = P[len(P) - 1 - j]
        a = L[tl.isin(SYM_TRUTHS) & (pl == "P-Dir")].xs(p, level="p")
        b = L[tl.isin(SYM_TRUTHS) & (pl == "P-R-L")].xs(pm, level="p")
        frame = a.reset_index()[["truth", "n"]]
        for name, v in [("coverage", a.coverage.values - b.coverage.values), ("width", a.width.values - b.width.values),
                        ("bias", a.bias.values + b.bias.values)]:
            z = z_of(v, ["truth", "n"], frame)
            tests += [(f"{k[0]} n={k[1]} {name} p={p}", zz) for k, zz in z.items()]
    K = len(tests)
    zmax = max(abs(z) for _, z in tests)
    rows.append(chk("K6b mirror", f"P-Dir(p) vs P-R-L(1 − p), symmetric truths: max |z| over {K} paired tests",
                    float(zmax), f"< {bonf(K):.2f}", zmax < bonf(K),
                    f"largest: {max(tests, key=lambda t: abs(t[1]))[0]}"))
    # K7 prior width vs 2M-draw reference (prior intervals do not depend on the truth)
    errs, worst = [], ""
    for i, k in enumerate(PRIORS):
        ref = post.quantiles(post.theta_from_z(post.sample_z(2_000_000, config.rng(STEP, 9, 7, i), config.PRIORS[k])), P)
        ref_w = np.diff(np.quantile(ref, config.CI, axis=1), axis=0)[0]
        mw = long[long.prior == k].groupby("p").prior_width.mean().reindex(P).to_numpy()
        e = np.abs(mw / ref_w - 1)
        if e.max() > max(errs, default=0):
            worst = f"{k} p={P[int(e.argmax())]}"
        errs += list(e)
    rows.append(chk("K7 prior width", "max relative error, mean IS prior 90% width vs 2M-draw reference, 11 priors × 9 p",
                    float(max(errs)), "< 0.01", max(errs) < 0.01, f"shrinkage denominator; largest: {worst}"))
    # K8 shards: complete and made by one run-code version
    stamps = df.commit.unique()
    sizes = df.groupby("truth").size()
    ok = bool(len(stamps) == 1 and (sizes == len(PRIORS) * 4 * config.N_DATASETS).all() and len(sizes) == len(TRUTHS))
    rows.append(chk("K8 shards", "12 shards × 44,000 runs, all from one run-code hash", int(ok), "= 1", ok,
                    f"stamps: {', '.join(stamps)}"))
    return rows


# ---------------------------------------------------------------- class summary (the plan's question)
def class_summary(full, cl):
    rows = []
    lo_band = 0.9 - 2 * np.sqrt(0.09 / config.N_DATASETS)
    for p in (0.05, 0.95):
        for n in config.N_GRID:
            m = full[(full.p == p) & (full.n == n)]
            for c in CLASSES:
                for with_p0 in (True, False):
                    sel = m[[cl[(r.prior, r.truth)][0] == c and (with_p0 or r.prior != "P0") for r in m.itertuples()]]
                    if not len(sel):
                        continue
                    rows.append(dict(p=p, n=n, cls=c, includes_P0=with_p0, pairs=len(sel),
                                     median_coverage=float(sel.coverage.median()),
                                     min_coverage=float(sel.coverage.min()),
                                     share_below_band=float((sel.coverage < lo_band).mean()),
                                     share_at_or_above_090=float((sel.coverage >= 0.9).mean())))
    return rows


# ---------------------------------------------------------------- figures
def _grid(ax, M, labels_txt, cmap, norm_, rows, cols, fmt):
    ax.imshow(M, cmap=cmap, norm=norm_, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            rgb = np.array(cmap(norm_(v))[:3])
            dark = rgb @ [0.299, 0.587, 0.114] < 0.5
            ax.text(j, i - 0.13, fmt(v), ha="center", va="center", fontsize=6.8, color="white" if dark else "#1a1a1a")
            if labels_txt is not None:
                ax.text(j, i + 0.27, labels_txt[i][j], ha="center", va="center", fontsize=5.3,
                        color="#f0f0f0" if dark else "#4a4a4a")
    ax.set_xticks(range(len(cols)), cols, rotation=40, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(rows)), rows, fontsize=8)
    ax.axvline(len(MAIN_TRUTHS) - 0.5, color="white", lw=3)
    yb = np.cumsum([len(g) for _, g in GROUPS])[:-1] - 0.5
    for y in yb:
        ax.axhline(y, color="white", lw=3)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def heatmaps(full, cl, key, path, commit, title, cmap, norm_, fmt, cbar_label, with_class=True):
    fig, axes = plt.subplots(2, 2, figsize=(17, 13.5))
    for (r, n), (c, p) in [((0, 20), (0, 0.05)), ((0, 20), (1, 0.95)), ((1, 100), (0, 0.05)), ((1, 100), (1, 0.95))]:
        ax = axes[r, c]
        m = full[(full.n == n) & (full.p == p)].set_index(["prior", "truth"])[key]
        M = np.array([[m[(k, t)] for t in TRUTHS] for k in FIG_ORDER])
        lab = None
        if with_class:
            lab = [[CLASS_SHORT[cl[(k, t)][0]] + ("*" if cl[(k, t)][1] else "") + ("·pt" if k == "P0" else "")
                    for t in TRUTHS] for k in FIG_ORDER]
        _grid(ax, M, lab, cmap, norm_, FIG_ORDER, TRUTHS, fmt)
        ax.set_title(f"q{'₀.₀₅' if p == 0.05 else '₀.₉₅'}, n = {n}", fontsize=11, loc="left")
    cax = fig.add_axes([0.93, 0.25, 0.012, 0.5])
    fig.colorbar(plt.cm.ScalarMappable(norm=norm_, cmap=cmap), cax=cax, label=cbar_label)
    fig.suptitle(title, fontsize=12, x=0.01, y=0.99, ha="left")
    note = ("Rows: shape priors, grouped by centre (probit / heavy / left-skew / right-skew). Columns: catalog truths | "
            "E7 supplementary truths. ")
    if with_class:
        note += ("Small text: prior-study Step 7 class of the truth under the prior (50 = central 50%, 90 = central 90%, "
                 "out = outside; * borderline; P0 'out·pt' = point mass, outside by construction).")
    fig.text(0.01, 0.962, note, fontsize=8.5, color="#4a4a4a", ha="left", va="top", wrap=True)
    fig.text(0.99, 0.005, commit, ha="right", va="bottom", fontsize=6, color=GREY)
    fig.subplots_adjust(left=0.07, right=0.91, top=0.9, bottom=0.08, hspace=0.3, wspace=0.13)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_class(full, cl, path, commit):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    rng = np.random.default_rng(0)                      # jitter only (display)
    se90 = np.sqrt(0.09 / config.N_DATASETS)
    for (r, n), (c, p) in [((0, 20), (0, 0.05)), ((0, 20), (1, 0.95)), ((1, 100), (0, 0.05)), ((1, 100), (1, 0.95))]:
        ax = axes[r, c]
        m = full[(full.n == n) & (full.p == p)]
        ax.axhspan(0.9 - 2 * se90, 0.9 + 2 * se90, color="#b0b0b0", alpha=0.3, lw=0)
        ax.axhline(0.9, color="#6b6b6b", lw=1, ls="--")
        for i, cname in enumerate(CLASSES):
            sel = m[[cl[(x.prior, x.truth)][0] == cname for x in m.itertuples()]]
            p0 = sel.prior == "P0"
            x = i + rng.uniform(-0.28, 0.28, len(sel))
            ax.scatter(x[~p0.values], sel.coverage[~p0], s=16, color="#257de0", alpha=0.55, lw=0, zorder=3)
            ax.scatter(x[p0.values], sel.coverage[p0], s=22, facecolor="none", edgecolor="#257de0", lw=1, zorder=3)
            med = sel[~p0].coverage.median()
            ax.plot([i - 0.36, i + 0.36], [med, med], color="#0e3d7e", lw=2.2, zorder=4)
            ax.text(i, 1.012, f"{(~p0).sum()} pairs", ha="center", fontsize=7.5, color="#4a4a4a")
        ax.set_xticks(range(3), ["central 50%", "central 90%", "outside"])
        ax.set_title(f"q{'₀.₀₅' if p == 0.05 else '₀.₉₅'}, n = {n}", fontsize=10, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ymin = float(full[full.p.isin([0.05, 0.95]) & full.n.isin([20, 100])].coverage.min())
    axes[0, 0].set_ylim(min(ymin, 0.85) - 0.03, 1.03)
    for ax in axes[:, 0]:
        ax.set_ylabel("coverage of the 90% interval")
    for ax in axes[1]:
        ax.set_xlabel("Step 7 class of the truth under the prior")
    h = [plt.Line2D([], [], color="#257de0", marker="o", ls="", ms=5, alpha=0.7, label="prior–truth pair"),
         plt.Line2D([], [], color="#257de0", marker="o", ls="", ms=5, mfc="none", label="P0 (point mass, outside by construction)"),
         plt.Line2D([], [], color="#0e3d7e", lw=2.2, label="median over pairs (excl. P0)")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.01, 0.945), ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle("Step 4 — coverage vs the prior study's Step 7 class, 11 priors × 12 truths; grey band 90% ± 2 SE",
                 fontsize=11, x=0.01, ha="left")
    fig.text(0.99, 0.005, commit, ha="right", va="bottom", fontsize=6, color=GREY)
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_profiles(full, truth, path, commit):
    fig, axes = plt.subplots(3, 4, figsize=(14, 9), sharex=True, sharey=True)
    xs = norm.ppf(P)
    for ax, k in zip(axes.flat, FIG_ORDER):
        for n in config.N_GRID:
            rr = full[(full.truth == truth) & (full.prior == k) & (full.n == n)].sort_values("p")
            y, se = rr.coverage.to_numpy(), rr.coverage_se.to_numpy()
            ax.fill_between(xs, y - 2 * se, y + 2 * se, color=N_COLORS[n], alpha=0.15, lw=0)
            ax.plot(xs, y, color=N_COLORS[n], lw=1.6, marker="o", ms=3)
        ax.axhline(0.9, color="#6b6b6b", lw=1, ls="--")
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
    fig.suptitle(f"Step 4 (appendix) — coverage vs quantile level per prior; truth {truth}; bands ±2 MC SE",
                 fontsize=11, x=0.01, ha="left")
    fig.text(0.99, 0.005, commit, ha="right", va="bottom", fontsize=6, color=GREY)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    commit = config.provenance()
    df = load()
    print(f"loaded {len(df):,} runs {time.time() - t0:.0f}s", flush=True)
    long = per_run(df)
    full = metrics(long)
    cl = classes()
    full["cls"] = [cl[(k, t)][0] for k, t in zip(full.prior, full.truth)]
    full["cls_borderline"] = [cl[(k, t)][1] for k, t in zip(full.prior, full.truth)]
    crows = checks(df, long)
    print(f"checks done {time.time() - t0:.0f}s", flush=True)
    csum = class_summary(full, cl)
    shard_stamp = "; ".join(df.commit.unique())
    seeds = (f"data [{config.GLOBAL_SEED}, 4, 0, truth, n, rep]; IS [{config.GLOBAL_SEED}, 4, 1, truth, prior, n, rep]; "
             f"runs: {shard_stamp}")
    for rows in (crows, csum):
        for r in rows:
            r.update(commit=commit, seed=seeds)
    full["commit"], full["runs"] = commit, shard_stamp
    full.to_csv(HERE / "tables" / "step4_metrics_full.csv", index=False, float_format="%.6g")
    main_rows = [dict(truth=r.truth, prior=r.prior, n=r.n, p=r.p, cls=r.cls + ("*" if r.cls_borderline else ""),
                      **{k: f"{getattr(r, k):.3f} ± {getattr(r, k + '_se'):.3f}"
                         for k in ("coverage", "width", "bias", "shrinkage")}, commit=commit)
                 for r in full[full.p.isin(P_MAIN)].itertuples()]
    write_csv(HERE / "tables" / "step4_table.csv", main_rows)
    write_csv(HERE / "tables" / "step4_class_summary.csv", csum)
    write_csv(HERE / "tables" / "step4_checks.csv", crows)
    figs = HERE / "figs"
    cov = full.coverage
    cnorm = TwoSlopeNorm(vcenter=0.9, vmin=min(0.5, float(cov[full.p.isin([0.05, 0.95])].min())), vmax=1.0)
    heatmaps(full, cl, "coverage", figs / "step4_coverage_heatmaps.png", commit,
             "Step 4 — coverage of the 90% interval, prior × truth (red: under 90%, blue: over)", DIVERGING, cnorm,
             lambda v: f"{v:.2f}", "coverage")
    fig_class(full, cl, figs / "step4_coverage_vs_class.png", commit)
    wmax = float(full[full.p.isin([0.05, 0.95])].width.max())
    heatmaps(full, cl, "width", figs / "step4_width_heatmaps.png", commit,
             "Step 4 (appendix) — mean 90% interval width (truth IQR units), prior × truth",
             LinearSegmentedColormap.from_list("w", ["#f4f8fd", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"]),
             plt.Normalize(0, wmax), lambda v: f"{v:.2f}", "width (IQR)", with_class=False)
    bmax = float(full[full.p.isin([0.05, 0.95])].bias.abs().max())
    heatmaps(full, cl, "bias", figs / "step4_bias_heatmaps.png", commit,
             "Step 4 (appendix) — bias of the posterior median (truth IQR units; red: below the truth, blue: above)",
             DIVERGING, TwoSlopeNorm(vcenter=0, vmin=-bmax, vmax=bmax), lambda v: f"{v:+.2f}", "bias (IQR)",
             with_class=False)
    (figs / "step4_profiles").mkdir(exist_ok=True)
    for t in TRUTHS:
        fig_profiles(full, t, figs / "step4_profiles" / f"{shard_path(t).name.split('.csv')[0]}.png", commit)
    # console
    for r in crows:
        print(f"{r['passed']:<5} {r['check']:<22} {r['metric'][:80]:<80} {r['value']:>10} {r['threshold']}\n      {r['note'][:400]}")
    cs = pd.DataFrame(csum)
    print("\nclass summary (excl. P0):")
    print(cs[~cs.includes_P0].drop(columns=["includes_P0", "commit", "seed"]).round(3).to_string(index=False))
    for p in (0.05, 0.95):
        for n in (20, 100):
            print(f"\ncoverage p={p} n={n}")
            print(full[(full.p == p) & (full.n == n)].pivot(index="prior", columns="truth", values="coverage")
                  .loc[FIG_ORDER, TRUTHS].round(2).to_string())
    print(f"\nmax SE: coverage {full.coverage_se.max():.4f}, width {full.width_se.max():.4f}, bias {full.bias_se.max():.4f}")
    print(f"\n({time.time() - t0:.0f}s, {commit}; {shard_stamp})")


if __name__ == "__main__":
    main()
