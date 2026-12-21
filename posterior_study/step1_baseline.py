"""Step 1 — Baseline: probit model (P0) x probit truth (Posterior_Study_Plan.md Sec. 4, Step 1).

Question: in the simplest correct case, how reliable and how precise are the tail estimates,
and how fast do they improve with n?

Setting
  truth   probit, median 0, IQR 1 (config.TRUTH)
  model   P0: shape fixed at probit (T0, S = 0); prior LS-Q m ~ N(0, 0.25^2), log IQR ~ N(0, 0.25^2)
  design  Bruceton, start at the true median, step d = 0.74 IQR
  grid    n in {20, 40, 60, 100}, 1,000 datasets per n; 9 quantile levels p

Metrics per (n, p), over the datasets (units: truth IQR = 1, centred on the truth's median):
  coverage   share of datasets with q_p(true) inside the central 90% interval
  width      mean(upper - lower)
  bias       mean(q_hat - q_p(true)), q_hat = posterior median
  shrinkage  mean(posterior 90% width / prior 90% width)
  stored only: RMSE, share missed low / high, mean posterior percentile of the truth
Every number carries its Monte Carlo standard error (SE).

Random streams: datasets use [GLOBAL_SEED, 1, 0, n, rep]; IS draws use [GLOBAL_SEED, 1, 1, n, rep].
The dataset stream depends only on (n, rep), so a later step can reuse the same datasets.

Run:  python posterior_study/step1_baseline.py
  -> data/step1_runs.csv, tables/step1_table.csv, tables/step1_metrics_full.csv,
     tables/step1_checks.csv, figs/step1_profile.png
"""
import csv
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

import config
import post
from config import core

HERE = Path(__file__).resolve().parent
STEP = 1
MODEL = "P0"
SHAPE = config.SHAPE[MODEL]
P = config.P_LEVELS
P_MAIN = [0.05, 0.50, 0.95]
TRUE_CDF = lambda x: core.sas_cdf(x, **config.TRUTH)
TRUE_Q = core.sas_quantile(P, **config.TRUTH)
STREAM_DATA, STREAM_IS = 0, 1


def bonf(K):
    return float(norm.ppf(1 - 0.05 / (2 * K)))


# ---------------------------------------------------------------- runs
def run_cell(n):
    out = []
    for rep in range(config.N_DATASETS):
        d = post.summarize(*post.bruceton(n, TRUE_CDF, config.X1, config.STEP_D,
                                          config.rng(STEP, STREAM_DATA, n, rep)))
        r = post.is_posterior(d, SHAPE, config.rng(STEP, STREAM_IS, n, rep))
        pct = post.truth_percentile(r, TRUE_Q)
        rec = dict(n=n, rep=rep, n_levels=len(d[0]), all_same=int(d[1].sum() in (0, n)),
                   ess=r["ess"], khat=r["khat"], M=r["M"], first_ess=r["first_ess"], first_khat=r["first_khat"],
                   escalated=int(r["escalated"]), flagged=int(r["flagged"]))
        for j, p in enumerate(P):
            rec.update({f"lo_{p}": r["lo"][j], f"med_{p}": r["med"][j], f"hi_{p}": r["hi"][j],
                        f"prior_lo_{p}": r["prior_lo"][j], f"prior_hi_{p}": r["prior_hi"][j], f"pct_{p}": pct[j]})
        out.append(rec)
    return out


# ---------------------------------------------------------------- metrics
def mean_se(v):
    v = np.asarray(v, float)
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v))


def cell_metrics(cell, p):
    j = list(P).index(p)
    qt = TRUE_Q[j]
    lo, med, hi = (np.array([r[f"{k}_{p}"] for r in cell]) for k in ("lo", "med", "hi"))
    plo, phi = (np.array([r[f"prior_{k}_{p}"] for r in cell]) for k in ("lo", "hi"))
    N = len(cell)
    inside = (lo <= qt) & (qt <= hi)
    cov = inside.mean()
    err = med - qt
    mse, mse_se = mean_se(err ** 2)
    rmse = np.sqrt(mse)
    out = dict(coverage=cov, coverage_se=np.sqrt(cov * (1 - cov) / N))
    for name, v in [("width", hi - lo), ("bias", err), ("shrinkage", (hi - lo) / (phi - plo)),
                    ("miss_low", (qt < lo).astype(float)), ("miss_high", (qt > hi).astype(float)),
                    ("truth_pct", [r[f"pct_{p}"] for r in cell]), ("prior_width", phi - plo)]:
        out[name], out[f"{name}_se"] = mean_se(v)
    out["rmse"], out["rmse_se"] = rmse, mse_se / (2 * rmse)
    return out


def metrics(recs):
    rows = []
    for n in config.N_GRID:
        cell = [r for r in recs if r["n"] == n]
        for p in P:
            rows.append(dict(n=n, p=p, q_true=float(TRUE_Q[list(P).index(p)]), **cell_metrics(cell, p)))
    return rows


# ---------------------------------------------------------------- checks (not results)
def chk(check, metric, value, threshold, passed, note=""):
    v = f"{value:.3e}" if isinstance(value, float) else value
    return dict(step=STEP, check=check, metric=metric, value=v, threshold=threshold,
                passed=passed if isinstance(passed, str) else ("PASS" if passed else "FAIL"), note=note)


def checks(recs):
    rows = []
    # K1 IS diagnostics
    first_fail = {n: np.mean([r["first_ess"] < config.ESS_MIN or r["first_khat"] > config.KHAT_MAX
                              for r in recs if r["n"] == n]) for n in config.N_GRID}
    flagged = sum(r["flagged"] for r in recs)
    rows.append(chk("K1 IS diagnostics", "runs still failing ESS ≥ 400 or k̂ ≤ 0.7 after M × 5 (flagged)",
                    flagged, "= 0", flagged == 0,
                    f"{len(recs):,} runs; share failing at M = 20,000: "
                    + ", ".join(f"n={n}: {v:.3f}" for n, v in first_fail.items())
                    + f"; min ESS {min(r['ess'] for r in recs):.0f}, max k̂ {max(r['khat'] for r in recs):.2f}"))
    # K2 degenerate datasets
    deg = sum(r["all_same"] for r in recs)
    rows.append(chk("K2 degenerate data", "datasets with all fires or no fires (counted, kept)", deg, "info", "info",
                    "Bruceton alternates around the median, so expected 0"))
    # K3 symmetry: probit truth + symmetric prior -> metric(p) mirrors metric(1-p), bias flips sign
    tests = []
    for n in config.N_GRID:
        cell = [r for r in recs if r["n"] == n]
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
                tests.append((f"n={n} {name} p={p}", 0.0 if s == 0 else v.mean() / (s / np.sqrt(len(v)))))
        v = np.array([r["med_0.5"] - TRUE_Q[4] for r in cell])
        tests.append((f"n={n} bias p=0.5", v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))))
    K = len(tests)
    zmax = max(abs(z) for _, z in tests)
    worst = max(tests, key=lambda t: abs(t[1]))[0]
    rows.append(chk("K3 symmetry", f"max |z| over {K} paired tests", float(zmax), f"< {bonf(K):.2f}",
                    zmax < bonf(K), f"largest: {worst}"))
    # K4 prior width: IS prior draws vs exact. Under P0, q_p = m + IQR * c_p with m, log IQR independent normal;
    #     its exact 5% / 95% points come from a 1-D integral over log IQR (no Monte Carlo).
    l = np.linspace(-8, 8, 4001) * config.LS_SD
    wl = norm.pdf(l, 0, config.LS_SD); wl /= wl.sum()
    c = TRUE_Q                                  # q_p of the probit with median 0, IQR 1 = c_p
    errs = []
    for j in range(len(P)):
        grid = np.linspace(-6, 6, 6001)
        F = norm.cdf((grid[:, None] - np.exp(l)[None, :] * c[j]) / config.LS_SD) @ wl
        ex = np.interp(config.CI, F, grid)
        w_ex = ex[1] - ex[0]
        w_is = np.mean([r[f"prior_hi_{P[j]}"] - r[f"prior_lo_{P[j]}"] for r in recs])
        errs.append(abs(w_is / w_ex - 1))
    rows.append(chk("K4 prior width", "max relative error, mean IS prior 90% width vs exact, over 9 p", float(max(errs)),
                    "< 0.01", max(errs) < 0.01, "shrinkage denominator; exact by 1-D integral over log IQR"))
    # K5 Bruceton stress levels (info, context for the tails)
    lv = {n: np.mean([r["n_levels"] for r in recs if r["n"] == n]) for n in config.N_GRID}
    rows.append(chk("K5 design", "mean number of distinct stresses per dataset", "see note", "info", "info",
                    ", ".join(f"n={n}: {v:.1f}" for n, v in lv.items())))
    return rows


# ---------------------------------------------------------------- figure
N_COLORS = {20: "#84b9f3", 40: "#338ced", 60: "#1b64be", 100: "#0e3d7e"}   # one blue hue, light -> dark = small -> large n


def figure(mrows, path, commit):
    panels = [("coverage", "Coverage of the 90% interval"), ("width", "Width (IQR units)"),
              ("bias", "Bias of posterior median (IQR units)"), ("shrinkage", "Shrinkage (posterior / prior width)")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), sharex=True)
    for ax, (key, title) in zip(axes.flat, panels):
        for n in config.N_GRID:
            rr = [r for r in mrows if r["n"] == n]
            x = norm.ppf([r["p"] for r in rr])          # x-axis on the normal-quantile scale: tails spread out
            y = np.array([r[key] for r in rr]); se = np.array([r[f"{key}_se"] for r in rr])
            ax.fill_between(x, y - 2 * se, y + 2 * se, color=N_COLORS[n], alpha=0.18, lw=0)
            ax.plot(x, y, color=N_COLORS[n], lw=2, marker="o", ms=4, label=f"n = {n}")
        if key == "coverage":
            ax.axhline(0.9, color="#888", lw=1, ls="--")
            se90 = np.sqrt(0.09 / config.N_DATASETS)
            ax.axhspan(0.9 - 2 * se90, 0.9 + 2 * se90, color="#888", alpha=0.10, lw=0)
        if key == "bias":
            ax.axhline(0, color="#888", lw=1, ls="--")
        ax.set_title(title, fontsize=11, loc="left")
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[1]:
        ax.set_xticks(norm.ppf(P))
        ax.set_xticklabels([f"{p:g}" for p in P], fontsize=8)
        ax.set_xlabel("quantile level p (normal-quantile scale)")
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle("Step 1 — probit model (P0), probit truth, Bruceton; 1,000 datasets per n; bands ±2 MC SE",
                 fontsize=11)
    fig.text(0.99, 0.005, commit, ha="right", va="bottom", fontsize=7, color="#888")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(path, dpi=150)


# ---------------------------------------------------------------- main
def write_csv(path, rows, fields=None):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]), extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def main():
    t0 = time.time()
    commit = config.provenance()
    with Pool(2) as pool:
        recs = [r for c in pool.map(run_cell, config.N_GRID) for r in c]
    print(f"runs done {time.time() - t0:.0f}s", flush=True)
    mrows = metrics(recs)
    crows = checks(recs)
    for rows in (mrows, crows):
        for r in rows:
            r.update(commit=commit, seed=f"[{config.GLOBAL_SEED}, {STEP}, stream, n, rep]")
    for r in recs:
        r["commit"] = commit
    write_csv(HERE / "data" / "step1_runs.csv", recs)
    write_csv(HERE / "tables" / "step1_metrics_full.csv", mrows)
    write_csv(HERE / "tables" / "step1_checks.csv", crows)
    main_rows = []
    for r in mrows:
        if r["p"] in P_MAIN:
            main_rows.append(dict(n=r["n"], p=r["p"],
                                  **{k: f"{r[k]:.3f} ± {r[f'{k}_se']:.3f}"
                                     for k in ("coverage", "width", "bias", "shrinkage")}, commit=commit))
    write_csv(HERE / "tables" / "step1_table.csv", main_rows)
    (HERE / "figs").mkdir(exist_ok=True)
    figure(mrows, HERE / "figs" / "step1_profile.png", commit)
    for r in crows:
        print(f"{r['passed']:<5} {r['check']:<20} {r['metric']:<70} {r['value']:>10} {r['threshold']}\n      {r['note']}")
    print()
    for r in main_rows:
        print(r["n"], r["p"], r["coverage"], r["width"], r["bias"], r["shrinkage"])
    print(f"\n({time.time() - t0:.0f}s, {commit})")


if __name__ == "__main__":
    main()
