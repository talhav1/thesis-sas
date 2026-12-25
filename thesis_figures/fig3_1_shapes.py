"""Figure 3.1: SAS curves with different tail weight and skew, rescaled to median 0 and IQR 1."""
import numpy as np
from scipy.stats import norm

from common import BLUE, GREY, ORANGE, core, plt, save

P = norm.cdf(np.linspace(-4.5, 4.5, 4001))
PANELS = [
    ("Tail weight: δ varies, ε = 0",
     [(0, .6, "δ = 0.6 (heavy tails)"), (0, 1, "δ = 1 (probit)"), (0, 2, "δ = 2 (light tails)")]),
    ("Skew: ε varies, δ = 1",
     [(-.5, 1, "ε = −0.5 (left-skewed)"), (0, 1, "ε = 0 (probit)"), (.5, 1, "ε = 0.5 (right-skewed)")]),
]


def standard(p, eps, delta):
    q = lambda v: core.sas_quantile(v, eps=eps, delta=delta)
    return (q(p) - q(.5)) / (q(.75) - q(.25))


fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True)
for ax, (title, curves) in zip(axes, PANELS):
    for level in (.05, .95):
        ax.axhline(level, color="#d0d0d0", lw=.8)
    for (eps, delta, label), c, ls in zip(curves, (BLUE, GREY, ORANGE), ("--", "-", "-.")):
        ax.plot(standard(P, eps, delta), P, c=c, ls=ls, lw=2, label=label)
    ax.set(xlim=(-3.2, 3.2), ylim=(-.01, 1.01), xlabel="Stress (IQRs from the median)",
           yticks=[0, .05, .25, .5, .75, .95, 1])
    ax.set_title(title, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, .92))
axes[0].set_ylabel("Probability of firing")
save(fig, "fig3_1.png")
