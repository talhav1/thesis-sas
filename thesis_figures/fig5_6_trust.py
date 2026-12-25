"""Figure 5.6 and the tables of Section 5.6: does the position of the true tail shape in the prior predict coverage?

From posterior_study/tables/step4b_cells.csv (12 non-probit curves x 10 priors, Probit prior left out), with two borderline
classes corrected to their exact percentiles (approved 2026-12-25): R x Beta(5,8) at q0.05 (0.2516, central 50%) and
R-wide-S x t3 at q0.95 (0.75001, central 90%). Far tails and the probit curve: step4_ and step3_metrics_full.csv.
"""
import numpy as np
import pandas as pd

from common import BLUE, HERE, ORANGE, plt, save

T = HERE.parent / "posterior_study" / "tables"
LIMIT, NAMES = .881, ["central 50%", "central 90%", "outside"]
c = pd.read_csv(T / "step4b_cells.csv")
fix = [("R", "Beta(5,8)", .05, .2516, "central 50%"), ("R-wide-S", "t3", .95, .75001, "central 90%"), ("R-wide-S", "t3", .05, .75001, "central 90%")]
for prior, truth, p, pct, cls in fix:
    m = (c.prior == prior) & (c.truth == truth) & (c.p == p)
    c.loc[m, ["tail_pct", "tail_class"]] = pct, cls
c.loc[(c.prior == "R") & (c.truth == "Beta(5,8)"), "pair_class"] = "central 50%"
c["under"] = c.coverage < LIMIT

for n in (20, 40, 60, 100):
    for p in (.05, .95, "both"):
        q = c[(c.n == n) & ((c.p == p) if p != "both" else True)]
        print(f"n={n:3d} p={p}: " + " | ".join(f"{k}: {len(g)} cells, under {g.under.sum()}, median {g.coverage.median():.3f}, lowest {g.coverage.min():.3f}"
                                              for k, g in ((k, q[q.tail_class == k]) for k in NAMES)))
q = c[c.n == 100]
for col in ("pair_class", "tail_class"):
    wrong = ((q[col] == "outside") & ~q.under) | ((q[col] != "outside") & q.under)
    print(col, "wrong side at n = 100:", wrong.groupby(q.p).sum().to_dict(), "of 120 each")
print("central 90% cells that under-cover at n = 100:")
print(q[(q.tail_class == "central 90%") & q.under][["p", "truth", "prior", "tail_pct", "coverage"]].round(3).to_string(index=False))

far = pd.read_csv(T / "step4_metrics_full.csv")
key = {(r.truth, r.prior, r.p): r.tail_class for r in q.itertuples()}
far = far[(far.n == 100) & far.p.isin([.01, .99]) & (far.prior != "P0")].copy()
far["cls"] = [key[(r.truth, r.prior, .05 if r.p == .01 else .95)] for r in far.itertuples()]
f = far[far.cls == "central 50%"]
print(f"far tails, central 50%: {len(f)} cells, under {np.sum(f.coverage < LIMIT)}, lowest {f.coverage.min():.3f}")
d3 = pd.read_csv(T / "step3_metrics_full.csv")
pc = d3[d3.p.isin([.05, .95]) & d3.prior.isin(["P-C-P", "R", "R-wide-S", "P-Sym", "P-D-P"])]
print("probit curve, probit-centred priors: lowest coverage", pc.coverage.min())

fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), sharey=True)
rng = np.random.default_rng(0)
for ax, p, title in zip(axes, (.05, .95), ("q₀.₀₅ (position of R₀₅)", "q₀.₉₅ (position of R₉₅)")):
    g = q[q.p == p]
    ax.axvspan(.25, .75, color="#dfeaf8", zorder=0); ax.axvspan(.05, .25, color="#f1f6fc", zorder=0); ax.axvspan(.75, .95, color="#f1f6fc", zorder=0)
    ax.axhline(LIMIT, c="#8a8a8a", lw=1.2, ls="--")
    for u, col, lab in ((False, BLUE, "Reliable"), (True, ORANGE, "Under-covers")):
        h = g[g.under == u]
        ax.plot(h.tail_pct, h.coverage, "o", c=col, ms=6.5, mec="white", mew=.8, alpha=.85, label=lab)
    for x, t in ((.5, "central 50%"), (.15, "90%"), (.85, "90%")):
        ax.text(x, 1.04, t, ha="center", va="bottom", fontsize=9, color="#555")
    ax.set(xlim=(-.02, 1.02), ylim=(-.03, 1.03), xticks=[0, .05, .25, .5, .75, .95, 1], xticklabels=["0", "", "25", "50", "75", "", "100"],
           xlabel="Percentile of the true tail ratio in the prior", yticks=[0, .25, .5, .75, .9], yticklabels=["0%", "25%", "50%", "75%", "90%"])
    ax.set_title(title, fontsize=11, pad=20)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Coverage at n = 100")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2, fontsize=10, loc="upper center", bbox_to_anchor=(.53, 0))
save(fig, "fig5_6.png", crop=True)
