"""Figure 3.2: the five quantiles behind T and S, on a right-skewed SAS curve (ε = 0.5, δ = 1)."""
import numpy as np

from common import AXIS, BLUE, GREY, core, plt, save

EPS, DELTA = .5, 1.
q = np.asarray(core.anchors(0., 1., EPS, DELTA))
levels = core.sas_cdf(q, eps=EPS, delta=DELTA)

fig, ax = plt.subplots(figsize=(8, 4.6))
x = np.linspace(-2.1, 4.4, 800)
ax.plot(x, core.sas_cdf(x, eps=EPS, delta=DELTA), c=BLUE, lw=2)
for i, (v, p) in enumerate(zip(q, levels)):
    ax.plot([v, v], [-.62, p], c="#c4c4c4", lw=.8, zorder=0)
    ax.plot(v, p, "o", c=BLUE, ms=7, mec="white", mew=1.5)
    ax.annotate("q" + "₁₂₃₄₅"[i], (v, p), xytext=(-8, 6), textcoords="offset points", ha="right", fontsize=11)
for lo, hi, y, name in ((1, 3, -.2, "IQR"), (0, 2, -.4, "L"), (2, 4, -.4, "U"), (0, 4, -.6, "W = L + U")):
    ax.annotate("", (q[lo], y), (q[hi], y),
                arrowprops=dict(arrowstyle="<->", color=GREY, lw=1.2, shrinkA=0, shrinkB=0))
    ax.text((q[lo] + q[hi]) / 2, y + .02, name, ha="center", va="bottom", fontsize=9.5,
            bbox=dict(fc="white", ec="none", pad=1))
ax.axhline(0, c=AXIS, lw=.8)
ax.set(xlim=(-2.1, 4.4), ylim=(-.66, 1.04), yticks=[.052, .25, .5, .75, .948],
       yticklabels=["0.052", "0.25", "0.50", "0.75", "0.948"], xticks=[], xlabel="Stress")
ax.set_ylabel("Probability of firing", y=.69)
ax.spines[["top", "right", "bottom"]].set_visible(False)
save(fig, "fig3_2.png")
