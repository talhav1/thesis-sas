"""Step 4e — probit vs. flexible model, side by side (NEXT.md, Step 4e). No new simulation.

Question: when the truth is not probit, how much more reliable are the tail intervals under the flexible model
(priors R, R-wide-S) than under the probit assumption (P0), and at what width?

Per truth and tail: gain = coverage - P0's coverage; price = width / P0's width.
Under-covering = coverage < 90% - 2 SE (BAND, as in Step 4b).
SEs of gain and price treat the priors as independent: the datasets are shared, but the per-run shards are not
committed, so the paired SE is not available.

Input:  tables/step4_metrics_full.csv; probit truth: tables/step{1,2,3}_metrics_full.csv
Run:    python posterior_study/step4e_probit_vs_flex.py
  -> tables/step4e_table.csv, step4e_full.csv, step4e_checks.csv, figs/step4e_coverage.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

HERE = Path(__file__).resolve().parent
PRIORS = ["P0", "R", "R-wide-S"]
TAILS = [0.05, 0.95]
SKEW = ["InvGauss(1)", "SAS-heavy-skew"]
GROUPS = ["right-skewed (InvGauss(1), SAS-heavy-skew)", "other non-probit", "probit (cost)"]
BAND = 0.9 - 2 * np.sqrt(0.09 / config.N_DATASETS)
COLS = ["truth", "prior", "n", "p", "coverage", "coverage_se", "width", "width_se", "bias", "bias_se"]


def load():
    """Step 4 cells (12 truths) followed by the probit-truth cells of Steps 1-3."""
    read = lambda k: pd.read_csv(HERE / "tables" / f"step{k}_metrics_full.csv")
    s3 = read(3)
    d = pd.concat([read(4)[COLS], read(1).assign(truth="Probit", prior="P0")[COLS],
                   read(2).assign(truth="Probit", prior="R")[COLS],
                   s3[s3.prior == "R-wide-S"].assign(truth="Probit")[COLS]], ignore_index=True)
    return d[d.prior.isin(PRIORS) & d.p.isin(TAILS)].reset_index(drop=True)


def compare(d):
    """Add the under-covering flag and, against P0 in the same truth, n and tail, the gain and the price."""
    key = ["truth", "n", "p"]
    b = d[d.prior == "P0"].set_index(key)[["coverage", "coverage_se", "width", "width_se"]].add_suffix("_P0")
    m = d.join(b, on=key, validate="many_to_one")
    m["under"] = m.coverage < BAND
    m["gain"] = m.coverage - m.coverage_P0
    m["gain_se"] = np.hypot(m.coverage_se, m.coverage_se_P0)
    m["price"] = m.width / m.width_P0
    m["price_se"] = m.price * np.hypot(m.width_se / m.width, m.width_se_P0 / m.width_P0)
    m["vs_P0"] = np.where(m.gain > 2 * m.gain_se, "better", np.where(m.gain < -2 * m.gain_se, "worse", "no clear difference"))
    base = m.prior == "P0"
    m.loc[base, ["gain", "gain_se", "price", "price_se"]] = np.nan
    m.loc[base, "vs_P0"] = ""
    m["group"] = np.where(m.truth.isin(SKEW), GROUPS[0], np.where(m.truth == "Probit", GROUPS[2], GROUPS[1]))
    order = SKEW + [t for t in config.TRUTHS4 if t not in SKEW] + ["Probit"]
    m = m.sort_values(["truth", "p", "n", "prior"], ignore_index=True,
                      key=lambda s: s.map({"truth": order.index, "prior": PRIORS.index}[s.name]) if s.name in ("truth", "prior") else s)
    return m[["group", *COLS, "under", "gain", "gain_se", "price", "price_se", "vs_P0"]]


def row(g):
    """Summary of a set of cells. SEs of the means are the mean cell SE: an upper bound, reached when cells are
    fully dependent (the two tails share datasets). The median's SE is that of the middle cell(s).
    The share has no SE; cells_near_cutoff counts the cells within 2 SE of the cut-off, which could flip."""
    s = g.sort_values("coverage")
    mid = s.iloc[(len(s) - 1) // 2: len(s) // 2 + 1]
    return dict(cells=len(g), median_coverage=g.coverage.median(), median_coverage_se=mid.coverage_se.mean(),
                share_not_under=1 - g.under.mean(), cells_not_under=int((~g.under).sum()),
                cells_near_cutoff=int(((g.coverage - BAND).abs() < 2 * g.coverage_se).sum()),
                mean_width=g.width.mean(), mean_width_se=g.width_se.mean(),
                mean_abs_bias=g.bias.abs().mean(), mean_abs_bias_se=g.bias_se.mean())


def table(m, n=100):
    x = m[m.n == n]
    return pd.DataFrame([dict(truths=k, prior=pr, n=n, **row(x[(x.group == k) & (x.prior == pr)]))
                         for k in GROUPS for pr in PRIORS])


def checks(m):
    rows = []

    def add(name, metric, value, rule, ok, note=""):
        rows.append(dict(step="4e", check=name, metric=metric, value=value, threshold=rule,
                         passed="PASS" if ok else "FAIL", note=note))
    s4 = m[m.truth != "Probit"]
    ref = {"P0": ("0.67", "29%", "0.73"), "R": ("0.90", "54%", "1.11"), "R-wide-S": ("0.95", "83%", "1.31")}
    for pr in PRIORS:
        r = row(s4[(s4.n == 100) & (s4.prior == pr)])
        got = (f"{r['median_coverage']:.2f}", f"{r['share_not_under']:.0%}", f"{r['mean_width']:.2f}")
        add(f"E1 Step 4 note, {pr}", "median coverage / not under-covering / mean width (IQR), n = 100",
            " / ".join(got), "= " + " / ".join(ref[pr]), got == ref[pr] and r["cells"] == 24, f"{r['cells']} cells")
    want = pd.MultiIndex.from_product([config.TRUTHS4, PRIORS, config.N_GRID, TAILS])
    have = pd.MultiIndex.from_frame(s4[["truth", "prior", "n", "p"]])
    bad = len(want.difference(have)) + int(have.duplicated().sum()) + int(s4[COLS].isna().sum().sum())
    add("E2 complete", "cells (missing, double or empty: see note)", len(s4), "= 288, none missing or double",
        len(s4) == 288 and bad == 0, f"{bad} missing, double or empty")
    for p in TAILS:
        v = m[(m.truth == "Probit") & (m.prior == "R") & (m.n == 100) & (m.p == p)].price.item()
        add(f"E3 cost reference, p = {p}", "width R / width P0, probit truth, n = 100", f"{v:.2f}", "= 1.51", f"{v:.2f}" == "1.51")
    return pd.DataFrame(rows)


def figure(m, path, commit):
    x = m[(m.n == 100) & (m.truth != "Probit")]
    p0 = x[x.prior == "P0"].groupby("truth").coverage.mean()
    others = [t for t in p0.sort_values().index if t not in SKEW]
    y = {t: i for i, t in enumerate(SKEW)} | {t: i + 2.6 for i, t in enumerate(others)}
    style = {"P0": ("#257de0", "o", "P0 (probit assumed)"), "R": ("#f47230", "s", "R (flexible)"),
             "R-wide-S": ("#00b894", "D", "R-wide-S (flexible, wider skew prior)")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 7), sharey=True, sharex=True)
    for ax, p, name in zip(axes, TAILS, ("Lower tail, q₀.₀₅", "Upper tail, q₀.₉₅")):
        g = x[x.p == p]
        ax.hlines(list(y.values()), 0, 1, color="#e6e6e6", lw=0.8, zorder=1)
        ax.axvline(0.9, color="#4a4a4a", lw=1.2, ls="--", zorder=2)
        for pr, (c, mk, lab) in style.items():
            dy = 0.2 * (PRIORS.index(pr) - 1)           # small vertical offset, display only
            s = g[g.prior == pr]
            ax.scatter(s.coverage, s.truth.map(y) + dy, s=46, color=c, marker=mk, edgecolor="white", lw=1, zorder=3, label=lab,
                       clip_on=False)
        ax.set_title(name, fontsize=11, loc="left")
        ax.set_xlim(-0.02, 1.02)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0], ["0", "0.2", "0.4", "0.6", "0.8", "0.9", "1"])
        ax.set_xlabel("coverage of the 90% interval")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(list(y.values()), list(y))
    axes[0].set_ylim(max(y.values()) + 0.6, -0.6)
    fig.suptitle("Step 4e — tail coverage when the truth is not probit, n = 100; dashed line = 0.90; SE ≤ 0.016",
                 fontsize=11, x=0.01, ha="left")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.005, 0.965), ncol=3,
               frameon=False, fontsize=9.5)
    fig.text(0.99, 0.005, commit, ha="right", fontsize=6, color="#8a8a8a")
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    commit = config.provenance()
    m = compare(load()); c = checks(m); t = table(m)
    for df, name in ((m, "full"), (t, "table"), (c, "checks")):
        df.assign(commit=commit).to_csv(HERE / "tables" / f"step4e_{name}.csv", index=False, float_format="%.6g")
    figure(m, HERE / "figs" / "step4e_coverage.png", commit)
    print(c.to_string(index=False))
    if (c.passed == "FAIL").any():
        raise SystemExit("a check failed: do not read the results")
    print(t.round(3).to_string(index=False))
    f = m[(m.prior != "P0") & (m.truth != "Probit")]
    show = ["truth", "p", "n", "prior", "coverage", "coverage_se", "under", "bias", "gain", "gain_se", "price", "price_se", "vs_P0"]
    print("\nright-skewed, all n"); print(m[m.truth.isin(SKEW)][show].round(3).to_string(index=False))
    print("\nn = 100, all others"); print(m[(m.n == 100) & ~m.truth.isin(SKEW)][show].round(3).to_string(index=False))
    print("\nn = 100, counts"); print(f[f.n == 100].groupby(["prior", "p", "vs_P0"]).size())
    print("\ngain by n"); print(f.groupby(["prior", "p", "n"]).agg(mean_gain=("gain", "mean"), median_gain=("gain", "median"),
          se_bound=("gain_se", "mean"), better=("vs_P0", lambda s: (s == "better").sum()),
          worse=("vs_P0", lambda s: (s == "worse").sum()), mean_price=("price", "mean")).round(3))
    print("\ngain per truth, by n")
    print(f.pivot_table(index=["truth", "p"], columns=["prior", "n"], values="gain").round(3).to_string())


if __name__ == "__main__":
    main()
