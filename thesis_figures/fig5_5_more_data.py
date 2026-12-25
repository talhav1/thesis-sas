"""Figure 5.5 and the numbers of Section 5.5: a wrong shape prior does not go away with more trials.

From posterior_study/data/step3_runs.csv.gz (runs), step3_metrics_full.csv and step4_metrics_full.csv.
"""
import numpy as np
import pandas as pd

from common import BLUE, GREY, HERE, INK, ORANGE, plt, save

P = HERE.parent / "posterior_study"
NS = [20, 40, 60, 100]
runs = pd.read_csv(P / "data" / "step3_runs.csv.gz")
runs = runs[runs.prior == "P-C-L"]
d3 = pd.read_csv(P / "tables" / "step3_metrics_full.csv").assign(truth="Probit")
allc = pd.concat([d3, pd.read_csv(P / "tables" / "step4_metrics_full.csv")])
tail = allc[allc.p.isin([.05, .95])]
get = lambda truth, prior, p, m: [allc[(allc.truth == truth) & (allc.prior == prior) & (allc.p == p) & (allc.n == n)][m].iloc[0] for n in NS]

for n in NS:
    c = tail[tail.n == n]
    print(f"n = {n}: under-covering {np.sum(c.coverage < .881)} of {len(c)} cases")
w, b = (tail.assign(b=tail.bias.abs()).pivot_table(index=["truth", "prior", "p"], columns="n", values=v) for v in ("width", "b"))
big = b[20] > .1
print(f"median change n = 20 to 100: width {(w[100] / w[20]).median() - 1:+.0%}; |bias| {(b[100] / b[20])[big].median() - 1:+.0%} ({big.sum()} cases with |bias| > 0.1 at n = 20)")

fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
ax = axes[0]
truth = -1.21933
ax.axhline(truth, c=INK, lw=1.8, ls="--")
ax.text(80, truth + .03, "True value", ha="center", va="bottom", fontsize=9.5)
for n in NS:
    r = runs[runs.n == n]
    lo, med, hi = r["lo_0.05"].mean(), r["med_0.05"].mean(), r["hi_0.05"].mean()
    cov = np.mean((r["lo_0.05"] <= truth) & (truth <= r["hi_0.05"]))
    ax.plot([n, n], [lo, hi], c=ORANGE, lw=4, solid_capstyle="round")
    ax.plot(n, med, "o", c=ORANGE, mec="white", mew=1.4, ms=10)
    print(f"Tight, left-skewed, n = {n}: mean interval {lo:.2f} to {hi:.2f}, estimate {med:.2f}, coverage {cov:.3f}")
ax.set(xlim=(8, 112), ylim=(-2.6, -.6), xticks=NS, xlabel="Number of trials n", ylabel="q₀.₀₅ (IQRs from the median)")
ax.set_title("Tight, left-skewed prior, probit curve", fontsize=11)

ax = axes[1]
ax.axhline(.9, c="#8a8a8a", lw=1.2, ls="--")
for label, truth_, prior, c, dy in (("Standard prior,\nprobit curve", "Probit", "R", BLUE, 0), ("Tight, left-skewed prior,\nprobit curve", "Probit", "P-C-L", ORANGE, 0),
                                    ("Probit prior,\nlognormal curve", "Lognormal", "P0", GREY, 0)):
    y = get(truth_, prior, .05, "coverage")
    print(label.replace("\n", " "), np.round(y, 3))
    ax.plot(NS, y, c=c, lw=2.2, marker="o", ms=7, mec="white", mew=1.2)
    ax.text(104, y[-1] + dy, label, va="center", fontsize=9.5)
ax.set(xlim=(15, 165), ylim=(.4, 1.02), xticks=NS, yticks=[.5, .6, .7, .8, .9, 1], yticklabels=["50%", "60%", "70%", "80%", "90%", "100%"],
       xlabel="Number of trials n", ylabel="Coverage for q₀.₀₅")
ax.set_title("Coverage", fontsize=11)
for a in axes:
    a.spines[["top", "right"]].set_visible(False)
save(fig, "fig5_5.png", crop=True)
