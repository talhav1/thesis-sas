"""Figure 4.6 and the table of Section 4.6: where each comparison curve falls under each prior.

Class = the more extreme of the prior percentiles of the curve's R05 and R95: central 50%, central 90% or outside
(prior study, Step 7). 4 million draws per prior; compared with the committed classes in explore/e7_matrix.csv.
"""
import csv

import numpy as np
from matplotlib.colors import ListedColormap

from common import HERE, INK, plt, save
from fig4_5_prior_set import PRIORS, draw

CURVES = ["Probit", "SAS-light", "Logistic", "SAS-heavy", "t3", "Cloglog", "Beta(5,8)", "Beta(2,5)", "Lognormal",
          "SAS-heavy-skew", "Weibull(1.5)", "Gamma(2)", "InvGauss(1)"]
rows = list(csv.DictReader(open(HERE.parent / "prior_study" / "explore" / "e7_matrix.csv")))
ratio = {r["curve"]: (float(r["curve_R05"]), float(r["curve_R95"])) for r in rows}
old = {(r["prior"], r["curve"]): r["cls"] for r in rows}
NAMES = ["central 50%", "central 90%", "outside"]
priors = [p for p in PRIORS if p[1] != "P0"]

cls = np.zeros((len(priors), len(CURVES)), int)
for i, (name, code, prior) in enumerate(priors):
    _, _, R05, R95 = draw(prior, np.random.default_rng([46, i]), 4_000_000)
    for j, c in enumerate(CURVES):
        pct = np.mean(R05 <= ratio[c][0]), np.mean(R95 <= ratio[c][1])
        d = max(abs(q - .5) for q in pct)
        cls[i, j] = 0 if d <= .25 else 1 if d <= .45 else 2
        if NAMES[cls[i, j]] != old[(code, c)] or min(abs(d - .25), abs(d - .45)) < .004:
            print(f"borderline: {name} x {c}: percentiles {pct[0]:.4f} {pct[1]:.4f} -> {NAMES[cls[i, j]]}, committed {old[(code, c)]}")
    n = cls[i, 1:]
    print(f"{name:22s} of 12 non-probit curves: central 50% {np.sum(n == 0)}, central 90% {np.sum(n == 1)}, outside {np.sum(n == 2)}"
          f" | outside: {[c for c, k in zip(CURVES, cls[i]) if k == 2]}")

fig, ax = plt.subplots(figsize=(9, 5))
ax.imshow(cls, cmap=ListedColormap(["#2370cd", "#b6d5f8", "#f3f3f3"]), aspect="auto", vmin=0, vmax=2)
for (i, j), k in np.ndenumerate(cls):
    ax.text(j, i, ["50", "90", "–"][k], ha="center", va="center", fontsize=9.5, color="white" if k == 0 else INK if k == 1 else "#8a8a8a")
ax.set_xticks(np.arange(-.5, len(CURVES)), minor=True); ax.set_yticks(np.arange(-.5, len(priors)), minor=True)
ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="both", length=0)
ax.set_xticks(range(len(CURVES)), [c.replace("t3", "t₃") for c in CURVES], rotation=45, ha="left", rotation_mode="anchor")
ax.xaxis.tick_top()
ax.set_yticks(range(len(priors)), [p[0] for p in priors])
for x in (.5, 4.5, 5.5):
    ax.axvline(x, color=INK, lw=.8)
ax.spines[:].set_visible(False)
for x, t in ((2.5, "symmetric"), (5, "left"), (9, "right-skewed")):
    ax.text(x, len(priors) - .35, t, ha="center", va="top", fontsize=9.5, style="italic")
save(fig, "fig4_6.png", crop=True)
