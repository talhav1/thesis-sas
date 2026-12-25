"""Figure 5.3 and the tables of Section 5.3: coverage under Probit, Standard and Open skew on the 12 non-probit curves.

Numbers from posterior_study/tables/step4_metrics_full.csv (as in Step 4e). Holds = coverage at least 0.881 (90% - 2 SE).
"""
import pandas as pd

from common import BLUE, GREY, HERE, ORANGE, plt, save

d = pd.read_csv(HERE.parent / "posterior_study" / "tables" / "step4_metrics_full.csv")
LIMIT = .881
CURVES = ["SAS-light", "Logistic", "SAS-heavy", "t3", "Cloglog", "Beta(5,8)", "Beta(2,5)", "Lognormal", "SAS-heavy-skew",
          "Weibull(1.5)", "Gamma(2)", "InvGauss(1)"]
PRIORS = [("Probit", "P0", GREY, "s"), ("Standard", "R", BLUE, "o"), ("Open skew", "R-wide-S", ORANGE, "D")]

tails = d[d.p.isin([.05, .95])]
for name, code in [(p[0], p[1]) for p in PRIORS] + [("Loose", "P-D-P")]:
    for n in (20, 100):
        t, m = tails[(tails.prior == code) & (tails.n == n)], d[(d.prior == code) & (d.n == n) & (d.p == .5)]
        print(f"{name:10s} n={n:3d} tails: median coverage {t.coverage.median():.3f}, hold {(t.coverage >= LIMIT).sum()} of {len(t)}, "
              f"mean width {t.width.mean():.2f} | q0.5: hold {(m.coverage >= LIMIT).sum()} of {len(m)}, lowest {m.coverage.min():.3f}")
probit_ok = tails[(tails.prior == "P0") & (tails.n == 100) & (tails.coverage >= LIMIT)]
print("Probit holds:", [(a, b) for a, b in zip(probit_ok.truth, probit_ok.p)])
os_bad = tails[(tails.prior == "R-wide-S") & (tails.n == 100) & (tails.coverage < LIMIT)]
print("Open skew fails:", [(a, b, c) for a, b, c in zip(os_bad.truth, os_bad.p, os_bad.coverage)])

fig, axes = plt.subplots(1, 2, figsize=(9, 5.2), sharey=True, sharex=True)
for ax, p, title in zip(axes, (.05, .95), ("q₀.₀₅", "q₀.₉₅")):
    ax.axvspan(LIMIT, 1.02, color="#eef4ea", zorder=0)
    ax.axvline(.9, c="#8a8a8a", lw=1.2, ls="--", zorder=1)
    for y, c in enumerate(CURVES):
        v = {code: tails[(tails.truth == c) & (tails.p == p) & (tails.n == 100) & (tails.prior == code)].coverage.iloc[0]
             for _, code, _, _ in PRIORS}
        ax.plot([min(v.values()), max(v.values())], [y, y], c="#d0d0d0", lw=1.5, zorder=1)
        for name, code, col, mk in PRIORS:
            ax.plot(v[code], y, mk, c=col, ms=8, mec="white", mew=1.1, zorder=3, label=name if y == 0 else None)
    ax.set(xlim=(-.03, 1.02), xticks=[0, .25, .5, .75, .9], xticklabels=["0%", "25%", "50%", "75%", "90%"], xlabel="Coverage of the 90% interval")
    ax.set_title(title, fontsize=11)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks(range(len(CURVES)), [c.replace("t3", "t₃") for c in CURVES])
axes[0].invert_yaxis()
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=3, fontsize=10, loc="upper center", bbox_to_anchor=(.55, 0))
save(fig, "fig5_3.png", crop=True)
