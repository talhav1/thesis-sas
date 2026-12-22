"""Step 2 — Cost of flexibility: SAS with shape prior R, probit truth (Posterior_Study_Plan.md Sec. 4, Step 2).

Question: when probit is true, what does estimating the shape (T, S) cost?

Change from Step 1: model SAS, shape prior R (log(T - 2) ~ N(-0.886, 0.806^2), atanh S ~ N(0, 0.280^2)).
Everything else the same: probit truth (median 0, IQR 1), LS-Q prior centred on the truth (sd 0.25),
Bruceton (start at median, step 0.74 IQR), n in {20, 40, 60, 100}, 1,000 datasets per n, 9 levels p.

Paired with Step 1: the datasets are Step 1's (stream [GLOBAL_SEED, 1, 0, n, rep]), so differences
between the steps are computed dataset by dataset. IS draws use their own stream [GLOBAL_SEED, 2, 1, n, rep].

Metrics: as Step 1 (coverage, width, bias, shrinkage, + stored RMSE, misses, truth percentile), plus
paired comparisons per (n, p): width ratio = mean(width Step 2 / width Step 1), coverage difference.
Every number carries its Monte Carlo standard error (SE).

Run:  python posterior_study/step2_flex.py   (needs data/step1_runs.csv)
  -> data/step2_runs.csv, tables/step2_table.csv, tables/step2_metrics_full.csv,
     tables/step2_checks.csv, figs/step2_profile.png
"""
import csv
import hashlib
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
from step1_baseline import (P, P_MAIN, TRUE_CDF, TRUE_Q, N_COLORS, bonf, chk as chk1, mean_se, metrics, write_csv)

HERE = Path(__file__).resolve().parent
STEP = 2
MODEL = "R"
SHAPE = config.SHAPE[MODEL]
DATA_STEP, STREAM_DATA, STREAM_IS = 1, 0, 1      # datasets from Step 1's stream


def chk(*a, **k):
    """Step 1's check row, labelled with this step."""
    return dict(chk1(*a, **k), step=STEP)


def data_hash(d):
    x, k, n = d
    return hashlib.sha256(np.round(x, 9).tobytes() + k.tobytes() + n.tobytes()).hexdigest()[:12]


# ---------------------------------------------------------------- runs
def run_cell(n):
    out = []
    for rep in range(config.N_DATASETS):
        d = post.summarize(*post.bruceton(n, TRUE_CDF, config.X1, config.STEP_D,
                                          config.rng(DATA_STEP, STREAM_DATA, n, rep)))
        r = post.is_posterior(d, SHAPE, config.rng(STEP, STREAM_IS, n, rep))
        pct = post.truth_percentile(r, TRUE_Q)
        rec = dict(n=n, rep=rep, n_levels=len(d[0]), fires=int(d[1].sum()), data_hash=data_hash(d),
                   all_same=int(d[1].sum() in (0, n)),
                   ess=r["ess"], khat=r["khat"], M=r["M"], first_ess=r["first_ess"], first_khat=r["first_khat"],
                   escalated=int(r["escalated"]), flagged=int(r["flagged"]))
        for j, p in enumerate(P):
            rec.update({f"lo_{p}": r["lo"][j], f"med_{p}": r["med"][j], f"hi_{p}": r["hi"][j],
                        f"prior_lo_{p}": r["prior_lo"][j], f"prior_hi_{p}": r["prior_hi"][j], f"pct_{p}": pct[j]})
        out.append(rec)
    return out


# ---------------------------------------------------------------- paired comparison with Step 1
def paired(recs, s1):
    rows = []
    for n in config.N_GRID:
        a = pd.DataFrame([r for r in recs if r["n"] == n]).set_index("rep").sort_index()
        b = s1[s1.n == n].set_index("rep").sort_index()
        for j, p in enumerate(P):
            qt = TRUE_Q[j]
            w2, w1 = a[f"hi_{p}"] - a[f"lo_{p}"], b[f"hi_{p}"] - b[f"lo_{p}"]
            c2 = ((a[f"lo_{p}"] <= qt) & (qt <= a[f"hi_{p}"])).astype(float)
            c1 = ((b[f"lo_{p}"] <= qt) & (qt <= b[f"hi_{p}"])).astype(float)
            out = dict(n=n, p=p)
            for name, v in [("width_ratio", w2 / w1), ("coverage_diff", c2 - c1),
                            ("abs_err_diff", (a[f"med_{p}"] - qt).abs() - (b[f"med_{p}"] - qt).abs())]:
                out[name], out[f"{name}_se"] = mean_se(v)
            rows.append(out)
    return rows


# ---------------------------------------------------------------- checks (not results)
def checks(recs, s1):
    rows = []
    # K1 IS diagnostics
    first_fail = {n: np.mean([r["first_ess"] < config.ESS_MIN or r["first_khat"] > config.KHAT_MAX
                              for r in recs if r["n"] == n]) for n in config.N_GRID}
    flagged = sum(r["flagged"] for r in recs)
    where = sorted({f"n={r['n']}" for r in recs if r["flagged"]})
    rows.append(chk("K1 IS diagnostics", "runs still failing ESS ≥ 400 or k̂ ≤ 0.7 after M × 5 (flagged)",
                    flagged, "= 0", flagged == 0,
                    f"{len(recs):,} runs; share failing at M = 20,000: "
                    + ", ".join(f"n={n}: {v:.3f}" for n, v in first_fail.items())
                    + f"; escalated {sum(r['escalated'] for r in recs)}; flagged in: {', '.join(where) or 'none'}"
                    + f"; min ESS {min(r['ess'] for r in recs):.0f}, max k̂ {max(r['khat'] for r in recs):.2f}"))
    # K2 degenerate datasets
    deg = sum(r["all_same"] for r in recs)
    rows.append(chk("K2 degenerate data", "datasets with all fires or no fires (counted, kept)", deg, "info", "info",
                    "same datasets as Step 1 (0 there)"))
    # K3 same datasets as Step 1 (paired design)
    a = pd.DataFrame(recs).set_index(["n", "rep"]).sort_index()
    b = s1.set_index(["n", "rep"]).sort_index()
    same = int((a["n_levels"].values == b["n_levels"].values).all() and a.index.equals(b.index))
    rows.append(chk("K3 paired data", "Step 2 datasets = Step 1 datasets (same stream; n_levels match in all runs)",
                    same, "= 1", same == 1, f"{len(a):,} datasets"))
    # K4 symmetry: probit truth, R symmetric in S -> metric(p) mirrors metric(1-p), bias flips sign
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
    rows.append(chk("K4 symmetry", f"max |z| over {K} paired tests", float(zmax), f"< {bonf(K):.2f}",
                    zmax < bonf(K), f"largest: {worst}"))
    # K5 prior width: mean IS prior 90% width vs a 2,000,000-draw reference (no closed form under R)
    ref = post.quantiles(post.theta_from_z(post.sample_z(2_000_000, config.rng(STEP, 9), SHAPE)), P)
    ref_w = np.diff(np.quantile(ref, config.CI, axis=1), axis=0)[0]
    errs = [abs(np.mean([r[f"prior_hi_{p}"] - r[f"prior_lo_{p}"] for r in recs]) / ref_w[j] - 1)
            for j, p in enumerate(P)]
    rows.append(chk("K5 prior width", "max relative error, mean IS prior 90% width vs 2M-draw reference, over 9 p",
                    float(max(errs)), "< 0.01", max(errs) < 0.01, "shrinkage denominator"))
    return rows


# ---------------------------------------------------------------- figure
def figure(m2, m1, pr, path, commit):
    panels = [("coverage", "Coverage of the 90% interval"), ("width", "Width (IQR units)"),
              ("bias", "Bias of posterior median (IQR units)"), ("shrinkage", "Shrinkage (posterior / prior width)"),
              ("width_ratio", "Width ratio, SAS + R / probit (paired)")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.4), sharex=True)
    xs = norm.ppf(P)
    for ax, (key, title) in zip(axes.flat, panels):
        for n in config.N_GRID:
            if key == "width_ratio":
                rr = [r for r in pr if r["n"] == n]
                y = np.array([r[key] for r in rr]); se = np.array([r[f"{key}_se"] for r in rr])
                ax.fill_between(xs, y - 2 * se, y + 2 * se, color=N_COLORS[n], alpha=0.18, lw=0)
                ax.plot(xs, y, color=N_COLORS[n], lw=2, marker="o", ms=4)
                continue
            for mrows, ls, lw, mk in [(m1, (0, (3, 2)), 1.3, None), (m2, "-", 2, "o")]:
                rr = [r for r in mrows if r["n"] == n]
                y = np.array([r[key] for r in rr]); se = np.array([r[f"{key}_se"] for r in rr])
                if mrows is m2:
                    ax.fill_between(xs, y - 2 * se, y + 2 * se, color=N_COLORS[n], alpha=0.15, lw=0)
                ax.plot(xs, y, color=N_COLORS[n], lw=lw, ls=ls, marker=mk, ms=4)
        if key == "coverage":
            ax.axhline(0.9, color="#888", lw=1, ls="--")
        if key == "bias":
            ax.axhline(0, color="#888", lw=1, ls="--")
        if key == "width_ratio":
            ax.axhline(1, color="#888", lw=1, ls="--")
        ax.set_title(title, fontsize=11, loc="left")
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[1, :2]:
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{p:g}" for p in P], fontsize=8)
        ax.set_xlabel("quantile level p (normal-quantile scale)")
    axes[0, 2].set_xticks(xs); axes[0, 2].tick_params(labelbottom=True)
    axes[0, 2].set_xticklabels([f"{p:g}" for p in P], fontsize=8)
    leg = axes[1, 2]
    leg.axis("off")
    handles = [plt.Line2D([], [], color=N_COLORS[n], lw=2, label=f"n = {n}") for n in config.N_GRID]
    handles += [plt.Line2D([], [], color="#555", lw=2, marker="o", ms=4, label="Step 2: SAS + prior R"),
                plt.Line2D([], [], color="#555", lw=1.3, ls=(0, (3, 2)), label="Step 1: probit (P0)")]
    leg.legend(handles=handles, frameon=False, fontsize=10, loc="center left")
    fig.suptitle("Step 2 — SAS + shape prior R vs Step 1 probit, probit truth, Bruceton; same 1,000 datasets per n; "
                 "bands ±2 MC SE", fontsize=11)
    fig.text(0.99, 0.005, commit, ha="right", va="bottom", fontsize=7, color="#888")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(path, dpi=150)


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    commit = config.provenance()
    s1 = pd.read_csv(HERE / "data" / "step1_runs.csv")
    with Pool(2) as pool:
        recs = [r for c in pool.map(run_cell, config.N_GRID) for r in c]
    print(f"runs done {time.time() - t0:.0f}s", flush=True)
    m2 = metrics(recs)
    m1 = pd.read_csv(HERE / "tables" / "step1_metrics_full.csv").to_dict("records")
    pr = paired(recs, s1)
    crows = checks(recs, s1)
    full = [dict(**a, **{k: v for k, v in b.items() if k not in ("n", "p")}) for a, b in zip(m2, pr)]
    for rows in (full, crows):
        for r in rows:
            r.update(commit=commit, seed=f"data [{config.GLOBAL_SEED}, 1, 0, n, rep]; IS [{config.GLOBAL_SEED}, 2, 1, n, rep]")
    for r in recs:
        r["commit"] = commit
    write_csv(HERE / "data" / "step2_runs.csv", recs)
    write_csv(HERE / "tables" / "step2_metrics_full.csv", full)
    write_csv(HERE / "tables" / "step2_checks.csv", crows)
    m1d = {(r["n"], r["p"]): r for r in m1}
    main_rows = []
    for r in full:
        if r["p"] in P_MAIN:
            s = m1d[(r["n"], r["p"])]
            main_rows.append(dict(
                n=r["n"], p=r["p"],
                **{k: f"{r[k]:.3f} ± {r[f'{k}_se']:.3f}" for k in ("coverage", "width", "bias", "shrinkage")},
                step1_coverage=f"{s['coverage']:.3f}", step1_width=f"{s['width']:.3f}",
                step1_shrinkage=f"{s['shrinkage']:.3f}",
                width_ratio=f"{r['width_ratio']:.3f} ± {r['width_ratio_se']:.3f}",
                coverage_diff=f"{r['coverage_diff']:+.3f} ± {r['coverage_diff_se']:.3f}", commit=commit))
    write_csv(HERE / "tables" / "step2_table.csv", main_rows)
    (HERE / "figs").mkdir(exist_ok=True)
    figure(m2, m1, pr, HERE / "figs" / "step2_profile.png", commit)
    for r in crows:
        print(f"{r['passed']:<5} {r['check']:<20} {r['metric'][:75]:<75} {r['value']:>10} {r['threshold']}\n      {r['note']}")
    print()
    for r in main_rows:
        print(r["n"], r["p"], "cov", r["coverage"], "(", r["step1_coverage"], ") w", r["width"], "(", r["step1_width"],
              ") bias", r["bias"], "shr", r["shrinkage"], "ratio", r["width_ratio"], "dcov", r["coverage_diff"])
    print(f"\n({time.time() - t0:.0f}s, {commit})")


if __name__ == "__main__":
    main()
