"""Figure 5.2 and the table of Section 5.2: the cost of a flexible shape when the true curve is probit.

Numbers from posterior_study/tables/step3_metrics_full.csv.
"""
import pandas as pd

from common import BLUE, GREY, HERE, ORANGE, plt, save

d = pd.read_csv(HERE.parent / "posterior_study" / "tables" / "step3_metrics_full.csv")
PRIORS = [("Probit", "P0", GREY, "-"), ("Standard", "R", BLUE, "-"), ("Open skew", "R-wide-S", ORANGE, "-")]
NS = [20, 40, 60, 100]

w = d.pivot_table(index="prior", columns=["n", "p"], values="width")
for name, code in (("Probit", "P0"), ("Tight", "P-C-P"), ("Standard", "R"), ("Open skew", "R-wide-S"),
                   ("Symmetric, open tails", "P-Sym"), ("Loose", "P-D-P")):
    r = d[(d.prior == code) & (d.n == 100) & (d.p == .95)].iloc[0]
    print(f"{name:22s} coverage {r.coverage:.3f} (SE {r.coverage_se:.3f}) width {r.width:.2f} x{r.width / w.loc['P0', (100, .95)]:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
ax = axes[0]
for name, code, c, ls in PRIORS:
    y = [w.loc[code, (n, .95)] for n in NS]
    ax.plot(NS, y, c=c, lw=2.2, marker="o", ms=7, mec="white", mew=1.2)
    ax.text(103, y[-1], name, va="center", fontsize=10)
    print(name, "q0.95 width, n = 20 to 100:", [round(v, 2) for v in y], f"{y[-1] / y[0] - 1:+.0%}")
ax.set(xlim=(15, 130), ylim=(0, 2), xticks=NS, xlabel="Number of trials n", ylabel="Width of the 90% interval (IQRs)")
ax.set_title("Interval for q₀.₉₅", fontsize=11)

ax = axes[1]
ps = sorted(d.p.unique())
for name, code, c, ls in PRIORS:
    y = [w.loc[code, (100, p)] / w.loc["P0", (100, p)] for p in ps]
    ax.plot(range(len(ps)), y, c=c, lw=2.2, marker="o", ms=7, mec="white", mew=1.2)
    ax.text(len(ps) - .85, y[-1], name, va="center", fontsize=10)
ax.set(xlim=(-.3, len(ps) + .9), ylim=(.8, 2.75), xticks=range(len(ps)), xticklabels=[f"{p:g}" for p in ps],
       xlabel="Quantile level", ylabel="Width relative to the Probit prior")
ax.set_title("All quantiles, n = 100", fontsize=11)
for a in axes:
    a.spines[["top", "right"]].set_visible(False)
save(fig, "fig5_2.png", crop=True)
