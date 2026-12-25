"""Figure 5.7 and the table of Section 5.7: a wrong first guess of the median or the IQR (used by the prior and the design).

From posterior_study/tables/step4d_metrics_full.csv; correct guess (0) = coverage_base there (Steps 2-4).
Tails: only cases where the true tail is in the central 50% of the shape prior. Under-covers = below 0.881 or equal (Step 4d cut-off).
"""
import numpy as np
import pandas as pd

from common import BLUE, HERE, ORANGE, plt, save

d = pd.read_csv(HERE.parent / "posterior_study" / "tables" / "step4d_metrics_full.csv")
LIMIT = .9 - 2 * np.sqrt(.9 * .1 / 1000)
groups = {"tails": d[d.p.isin([.05, .95]) & (d.tail_class == "central 50%")], "median": d[d.p == .5]}
for kind in ("median", "iqr"):
    for g, q in groups.items():
        q = q[q.kind == kind]
        for s in (1, 2):
            h = q[q.sd_off == s]
            print(f"{kind} guess {s} sd off, {g:6s}: {len(h)} cases, under {np.sum(h.coverage < LIMIT)}, median {h.coverage.median():.3f}, lowest {h.coverage.min():.3f}"
                  + "".join(f" | {'too low' if sg < 0 else 'too high'}: under {np.sum(h[h.sd_signed == sg].coverage < LIMIT)} of {np.sum(h.sd_signed == sg)}, lowest {h[h.sd_signed == sg].coverage.min():.3f}" for sg in (-s, s))
                  + f" | median by n {[round(h[h.n == n].coverage.median(), 3) for n in (20, 40, 60, 100)]}")
        b = q[q.sd_signed == 1]
        print(f"   correct guess, {g}: median {b.coverage_base.median():.3f}, lowest {b.coverage_base.min():.3f}, under {np.sum(b.coverage_base < LIMIT)} of {len(b)}")

fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
for ax, kind, ticks, lab in ((axes[0], "median", ["−0.5", "−0.25", "0", "+0.25", "+0.5"], "Error in the guess of the median (IQRs)"),
                             (axes[1], "iqr", ["× 0.61", "× 0.78", "correct", "× 1.28", "× 1.65"], "Guessed IQR relative to the true IQR")):
    ax.axhline(LIMIT, c="#8a8a8a", lw=1.2, ls="--")
    for k, (g, col, name) in enumerate((("tails", BLUE, "Tails, true tail in the central 50%"), ("median", ORANGE, "Median"))):
        q = groups[g][groups[g].kind == kind]
        for x in (-2, -1, 0, 1, 2):
            v = q[q.sd_signed == 1].coverage_base if x == 0 else q[q.sd_signed == x].coverage
            xx = x + (-.11 if k == 0 else .11)
            ax.plot([xx, xx], [v.min(), v.max()], c=col, lw=3, solid_capstyle="round", alpha=.55)
            ax.plot(xx, v.median(), "o", c=col, mec="white", mew=1.2, ms=8.5, zorder=3, label=name if x == 0 else None)
    ax.set(xticks=[-2, -1, 0, 1, 2], xticklabels=ticks, xlabel=lab, ylim=(.45, 1.02), yticks=[.5, .6, .7, .8, .9, 1], yticklabels=["50%", "60%", "70%", "80%", "90%", "100%"])
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_title("Wrong median guess", fontsize=11); axes[1].set_title("Wrong IQR guess", fontsize=11)
axes[0].set_ylabel("Coverage")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2, fontsize=10, loc="upper center", bbox_to_anchor=(.53, 0))
save(fig, "fig5_7.png", crop=True)
