"""Step 4b — per-tail class (Posterior_Study_Plan.md, Step 4b). No new simulation.

Question: does each tail's own position in the prior predict that tail's coverage better than the pair class
(the more extreme of the two tails, prior study Step 7)?

Per-tail class: q0.05 uses the prior percentile of the truth's R05, q0.95 that of R95; Step 7 cut-offs.
Under-covering = coverage < 90% - 2 SE. False alarm = outside cell not under-covering;
missed failure = inside cell (central 50% or 90%) under-covering. P0 left out (point mass).

Input:  prior_study/explore/e7_matrix.csv, tables/step4_metrics_full.csv, tables/step4_class_summary.csv
Run:    python posterior_study/step4b_tail_class.py
  -> tables/step4b_cells.csv, step4b_summary.csv, step4b_checks.csv, figs/step4b_tail_class.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

HERE = Path(__file__).resolve().parent
CLASSES = ["central 50%", "central 90%", "outside"]
BAND = 0.9 - 2 * np.sqrt(0.09 / config.N_DATASETS)
PCT = {0.05: "pct_R05", 0.95: "pct_R95"}


def tail_class(pct):
    d = np.abs(np.asarray(pct) - 0.5)
    return np.where(d <= 0.25, CLASSES[0], np.where(d <= 0.45, CLASSES[1], CLASSES[2]))


def borderline(pct, se):
    """True if the class could flip within 2 MC SE of the prior percentile."""
    d = np.abs(pct - 0.5)
    return np.minimum(np.abs(d - 0.25), np.abs(d - 0.45)) < 2 * se


def cells():
    e7 = pd.read_csv(config.PRIOR_DIR / "explore" / "e7_matrix.csv").rename(columns={"curve": "truth"})
    full = pd.read_csv(HERE / "tables" / "step4_metrics_full.csv")
    m = full[full.p.isin(list(PCT)) & (full.prior != "P0")]
    m = m[["truth", "prior", "n", "p", "coverage", "coverage_se", "width", "bias", "cls"]].rename(columns={"cls": "pair_class"})
    m = m.merge(e7[["prior", "truth", "pct_R05", "pct_R05_se", "pct_R95", "pct_R95_se"]], how="left",
                on=["prior", "truth"], validate="many_to_one")
    low = m.p == 0.05
    m["tail_pct"] = np.where(low, m.pct_R05, m.pct_R95)
    m["tail_pct_se"] = np.where(low, m.pct_R05_se, m.pct_R95_se)
    m["tail_class"] = tail_class(m.tail_pct)
    m["tail_borderline"] = borderline(m.tail_pct, m.tail_pct_se)
    m["under"] = m.coverage < BAND
    return m


def summary(m):
    rows = []
    for (p, n), g in m.groupby(["p", "n"]):
        for kind in ("pair_class", "tail_class"):
            out = g[kind] == "outside"
            fa, mf = float((~g.under[out]).mean()), float(g.under[~out].mean())
            for c in CLASSES:
                s = g[g[kind] == c]
                rows.append(dict(p=p, n=n, kind=kind, cls=c, cells=len(s), median_coverage=s.coverage.median(),
                                 min_coverage=s.coverage.min(), share_under=s.under.mean(),
                                 false_alarms=fa, missed_failures=mf))
    return pd.DataFrame(rows)


def checks(m, s):
    rows = []

    def add(name, metric, value, rule, ok, note=""):
        rows.append(dict(step="4b", check=name, metric=metric, value=value, threshold=rule,
                         passed="PASS" if ok else "FAIL", note=note))
    u = m.drop_duplicates(["prior", "truth"])
    rank = lambda x: np.array([CLASSES.index(c) for c in x])
    worse = np.maximum(rank(tail_class(u.pct_R05)), rank(tail_class(u.pct_R95)))
    k = int((worse == rank(u.pair_class)).sum())
    add("B1 worse tail = Step 7 class", "pairs that agree", k, "= 120", k == 120 and len(u) == 120)
    old = pd.read_csv(HERE / "tables" / "step4_class_summary.csv")
    old = old[~old.includes_P0].set_index(["p", "n", "cls"])
    new = s[s.kind == "pair_class"].set_index(["p", "n", "cls"])
    j = new.join(old, rsuffix="_old", how="outer")
    d = max((j.median_coverage - j.median_coverage_old).abs().max(skipna=False),
            (j.share_under - j.share_below_band).abs().max(skipna=False))
    add("B2 pair class = committed summary", "max |difference|, medians and shares", f"{d:.1e}", "< 1e-6", d < 1e-6)
    sizes = m.groupby(["p", "n"]).size()
    bad = int((sizes != 120).sum()) + int(len(sizes) != 8) + int(m[["coverage", "tail_pct"]].isna().sum().sum())
    add("B3 complete", "tail x n groups without 120 cells, or missing values", bad, "= 0", bad == 0)
    return pd.DataFrame(rows)


def figure(m, path, commit):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    rng = np.random.default_rng(0)                      # jitter only (display)
    names = {0.05: "q₀.₀₅", 0.95: "q₀.₉₅"}
    for r, p in enumerate((0.05, 0.95)):
        g = m[(m.p == p) & (m.n == 100)]
        for c, (kind, lab) in enumerate((("pair_class", "pair class (worse of the two tails)"),
                                         ("tail_class", "per-tail class (this tail only)"))):
            ax = axes[r, c]
            ax.axhspan(BAND, 1.8 - BAND, color="#b0b0b0", alpha=0.3, lw=0)
            ax.axhline(0.9, color="#6b6b6b", lw=1, ls="--")
            for i, cl in enumerate(CLASSES):
                s = g[g[kind] == cl]
                ax.scatter(i + rng.uniform(-0.27, 0.27, len(s)), s.coverage, s=20, color="#257de0", alpha=0.55, lw=0, zorder=3)
                med = s.coverage.median()
                ax.plot([i - 0.36, i + 0.36], [med] * 2, color="#0e3d7e", lw=2.2, zorder=4)
                ax.text(i, 1.03, f"{len(s)} cells, median {med:.2f}", ha="center", fontsize=8.5, color="#4a4a4a")
            ax.set_xticks(range(3), CLASSES)
            ax.set_title(f"{names[p]}: {lab}", fontsize=10, loc="left", pad=8)
            ax.set_ylim(-0.03, 1.08)
            ax.set_yticks(np.arange(0, 1.01, 0.2))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        axes[r, 0].set_ylabel("coverage of the 90% interval")
    fig.suptitle("Step 4b — coverage by class, n = 100; 10 priors × 12 truths; line = median; grey band 90% ± 2 SE",
                 fontsize=11, x=0.01, ha="left")
    fig.text(0.99, 0.005, commit, ha="right", fontsize=6, color="#8a8a8a")
    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    commit = config.provenance()
    m = cells(); s = summary(m); c = checks(m, s)
    for df, name in ((m, "cells"), (s, "summary"), (c, "checks")):
        df.assign(commit=commit).to_csv(HERE / "tables" / f"step4b_{name}.csv", index=False, float_format="%.6g")
    figure(m, HERE / "figs" / "step4b_tail_class.png", commit)
    print(c.to_string(index=False)); print(s.round(3).to_string(index=False))
    x = m[m.n == 100]
    print("borderline cells", int(x.tail_borderline.sum()))
    print("\nexceptions, per-tail, n=100")
    e = x[((x.tail_class == "outside") & ~x.under) | ((x.tail_class != "outside") & x.under)]
    print(e.sort_values(["p", "tail_class", "coverage"])[["p", "prior", "truth", "coverage", "width", "bias", "tail_pct", "tail_class", "tail_borderline"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
