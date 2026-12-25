"""Figure 5.4 and the tables of Section 5.4: q0.95 of the two strongly right-skewed, heavy-tailed curves.

Numbers from posterior_study/tables/step4_metrics_full.csv and step4c_a_metrics_full.csv. n = 0 is the prior median of q0.95
(median 0 and IQR 1 at the centre of the prior, so approximately the prior median of R95; computed by simulation).
"""
import sys

import numpy as np
import pandas as pd

from common import BLUE, GREY, HERE, INK, ORANGE, core, plt, save

sys.path.insert(0, str(HERE.parent / "posterior_study"))
import config  # noqa: E402  (posterior study: prior set and the two diagnostic priors)
import post  # noqa: E402

T = HERE.parent / "posterior_study" / "tables"
d = pd.read_csv(T / "step4_metrics_full.csv")
x = pd.read_csv(T / "step4c_a_metrics_full.csv")
CURVES, NS = ["InvGauss(1)", "SAS-heavy-skew"], [20, 40, 60, 100]
NAMES = {"P0": "Probit", "P-C-P": "Tight", "R": "Standard", "P-D-P": "Loose", "R-wide-S": "Open skew", "P-Sym": "Symmetric, open tails",
         "P-R-H": "Heavy tails", "P-Dir": "Right-skewed", "P-R-L": "Left-skewed", "P-C-H": "Tight, heavy tails", "P-C-L": "Tight, left-skewed",
         "X-Skew": "X-Skew", "X-Skew-H": "X-Skew-H"}
SHAPES = {**config.PRIORS, **config.PRIORS_4C}


def prior_median(code, k):
    z = post.sample_z(400_000, np.random.default_rng([54, k]), SHAPES[code])
    return np.median(post.quantiles(post.theta_from_z(z), [.95])[0])


a = pd.concat([d, x[x.prior != "R"]])
for c in CURVES:
    q = a[(a.truth == c) & (a.p == .95) & (a.n == 100)]
    true = d[(d.truth == c) & (d.p == .95)].q_true.iloc[0]
    print(c, f"true q0.95 = {true:.2f}")
    for r in q.itertuples():
        print(f"   {NAMES[r.prior]:22s} estimate {true + r.bias:.2f} bias {r.bias:+.2f} coverage {r.coverage:.3f} width {r.width:.2f}")

SHOW = [("Probit", "P0", GREY, "-"), ("Standard", "R", BLUE, "-"), ("Open skew", "R-wide-S", ORANGE, "-"),
        ("Right-skewed", "P-Dir", "#008a17", "-")]
fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
for ax, c in zip(axes, CURVES):
    true = d[(d.truth == c) & (d.p == .95)].q_true.iloc[0]
    ax.axhline(true, c=INK, lw=1.8, ls="--")
    ax.text(1, true + .05, f"True value {true:.2f}", fontsize=9.5, va="bottom")
    for k, (name, code, col, ls) in enumerate(SHOW):
        y = [prior_median(code, k)] + [true + a[(a.truth == c) & (a.prior == code) & (a.p == .95) & (a.n == n)].bias.iloc[0] for n in NS]
        ax.plot([0] + NS, y, c=col, lw=2.2, ls=ls, marker="o", ms=7, mec="white", mew=1.2, label=name)
        print(c, name, np.round(y, 2))
    ax.set(xlim=(-4, 104), ylim=(0, 3), xticks=[0] + NS, xticklabels=["prior", "20", "40", "60", "100"], xlabel="Number of trials n")
    ax.set_title(f"True curve: {c}", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Average estimate of q₀.₉₅ (IQRs)")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=4, fontsize=10, loc="upper center", bbox_to_anchor=(.53, 0))
save(fig, "fig5_4.png", crop=True)
