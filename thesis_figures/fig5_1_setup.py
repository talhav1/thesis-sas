"""Figure 5.1: where the trials of an up-down test land, for a probit and a strongly skewed true curve.

1,000 tests with n = 100 per curve (design code from posterior_study/post.py, own seed). Curves at median 0, IQR 1.
"""
import sys

import numpy as np
from scipy import stats

from common import BLUE, HERE, ORANGE, plt, save

sys.path.insert(0, str(HERE.parent / "posterior_study"))
import post  # noqa: E402

STEP = 1 / (2 * stats.norm.ppf(.75))
fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True)
for i, (ax, (name, dist)) in enumerate(zip(axes, (("Probit", stats.norm()), ("InvGauss(1)", stats.invgauss(1))))):
    F, q, _, _ = post.standard_truth(dist.cdf, dist.ppf)
    F = post.lattice_cdf(F, 0., STEP)
    rng = np.random.default_rng([51, i])
    runs = [post.bruceton(100, F, 0., STEP, rng)[0] for _ in range(1000)]
    x = np.concatenate(runs)
    k = np.round(x / STEP).astype(int)
    lv, cnt = np.unique(k, return_counts=True)
    share = cnt / len(k)
    q05, q95 = float(q(.05)), float(q(.95))
    print(f"{name}: q05 {q05:.2f}, q95 {q95:.2f}; within one step of the median {share[np.abs(lv) <= 1].sum():.1%}; "
          f"above q95 {np.mean(x > q95):.2%}, below q05 {np.mean(x < q05):.2%}; "
          f"distinct stresses per test {np.mean([len(np.unique(np.round(r, 9))) for r in runs]):.1f}",
          dict(zip(lv.tolist(), share.round(4).tolist())))
    ax.bar(lv * STEP, share, width=.2, color=BLUE)
    for v, t in ((q05, "q₀.₀₅"), (q95, "q₀.₉₅")):
        ax.axvline(v, c=ORANGE, lw=1.8)
        ax.text(v + .07 * np.sign(v), .445, t, ha="right" if v < 0 else "left", va="center")
    ax.set(xlim=(-3.1, 3.3), ylim=(0, .47), yticks=[0, .1, .2, .3, .4], yticklabels=["0%", "10%", "20%", "30%", "40%"],
           xlabel="Stress (IQRs from the median)")
    ax.set_title(f"True curve: {name}", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Share of trials")
save(fig, "fig5_1.png", crop=True)
