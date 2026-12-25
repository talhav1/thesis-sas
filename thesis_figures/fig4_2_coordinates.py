"""Figure 4.2: tail spread and skew of prior draws, independent in (log δ, ε) or in (T, S). Spread s = 0.5.

Same sampler as prior_study/step3_coordinates.py; the numbers in Section 4.2 come from tables/step3_dependence.csv.
"""
import numpy as np

from common import BLUE, INK, ORANGE, core, plt, save
from step3_coordinates import sample

S_WIDTH, N, SHOWN = .5, 200_000, 3000
TICKS = [2.02, 2.1, 2.4, 3, 5, 10]
PANELS = [("(log δ, ε)", "Independent priors on log δ and ε"), ("(log δ, ε/δ)", "Independent priors on T and S")]

fig, axes = plt.subplots(1, 2, figsize=(9, 4.1), sharey=True)
for k, (ax, (coord, title)) in enumerate(zip(axes, PANELS)):
    d = sample(coord, S_WIDTH, N, np.random.default_rng([42, k]))
    x, S = np.log(d["T"] - 2), d["S"]
    ax.plot(x[:SHOWN], S[:SHOWN], ".", c=BLUE, ms=3, alpha=.35, mec="none")
    edges = np.quantile(x, np.linspace(.01, .99, 25))
    mid = (edges[:-1] + edges[1:]) / 2
    band = np.array([np.quantile(S[(x >= a) & (x < b)], [.05, .95]) for a, b in zip(edges[:-1], edges[1:])])
    for j in (0, 1):
        ax.plot(mid, band[:, j], c=ORANGE, lw=2.5, label="Middle 90% of S at each T" if j == 0 else None)
    print(coord, "band at T = 2.1 / 2.41 / 5:",
          [np.round([np.interp(np.log(t - 2), mid, band[:, j]) for j in (0, 1)], 2).tolist() for t in (2.1, core.T0, 5)])
    ax.plot(np.log(core.T0 - 2), 0, "D", c=INK, mec="white", mew=1.3, ms=8, zorder=5, label="Probit")
    ax.set(xlim=(np.log(.015), np.log(12)), ylim=(-1.02, 1.02), xlabel="Tail spread T (log scale of T − 2)",
           xticks=np.log(np.array(TICKS) - 2), xticklabels=[f"{t:g}" for t in TICKS])
    ax.set_title(title, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Skew S")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9.5, ncol=2, loc="upper center",
           bbox_to_anchor=(.53, 0))
save(fig, "fig4_2.png", crop=True)
