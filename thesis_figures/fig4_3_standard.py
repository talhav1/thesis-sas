"""Figure 4.3: what the Standard (reference) prior R says about curves and about q0.95. Median 0, IQR 1.

R is read from prior_study/config.py. Prints the implied 90% ranges in the table of Section 4.3.
"""
import numpy as np
from scipy.stats import norm

import common  # noqa: F401  (puts prior_study on the path)
from common import BLUE, INK, ORANGE, core, plt, save
import config

R = config.R
rng = np.random.default_rng([43, 0])
N = 2_000_000
T = 2 + np.exp(rng.normal(R["mT"], R["sT"], N))
u = rng.normal(R["mS"], R["sS"], N)
delta = core.delta_from_T(T)
x = core.ratios(delta, u)
H = np.tanh(u) * core.h(T)
rows = {"T": T, "S": np.tanh(u), "U / L": (1 + H) / (1 - H), "R05": x["R05"], "R95": x["R95"], "R01": x["R01"], "R99": x["R99"]}
for name, v in rows.items():
    print(f"{name:6s} 5% {np.quantile(v, .05):6.2f}  median {np.median(v):6.2f}  95% {np.quantile(v, .95):6.2f}")
print("U / L at T0, S = 0.5:", round((1 + .5 * core.h(core.T0)) / (1 - .5 * core.h(core.T0)), 2))
print("normal sds:", R["sT"], R["sS"], "| check:", np.log(2 / (core.T0 - 2)) / norm.ppf(.975), np.arctanh(.5) / norm.ppf(.975))

fig, axes = plt.subplots(1, 2, figsize=(9, 4.1), width_ratios=[1.15, 1])
ax, p = axes[0], norm.cdf(np.linspace(-4, 4, 600))
std = lambda i: (core.sas_quantile(p, eps=delta[i] * u[i], delta=delta[i]) - np.sinh(u[i])) / (
    2 * np.cosh(u[i]) * np.sinh(core.B / delta[i]))
for i in range(60):
    ax.plot(std(i), p, c=BLUE, lw=.8, alpha=.3, label="Curve from the prior" if i == 0 else None)
ax.plot(norm.ppf(p) / (2 * norm.ppf(.75)), p, c=INK, lw=1.8, ls="--", label="Probit")
for level, v in ((.05, -x["R05"]), (.95, x["R95"])):
    ax.plot(np.quantile(v, [.05, .95]), [level] * 2, c=ORANGE, lw=3.5, solid_capstyle="round", zorder=5,
            label="90% range" if level == .05 else None)
ax.set(xlim=(-3, 3), ylim=(-.02, 1.02), yticks=[.05, .25, .5, .75, .95], xlabel="Stress (IQRs from the median)",
       ylabel="Probability of firing")
ax.set_title("60 curves from the Standard prior", fontsize=11)
leg = ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, .9))
leg.legend_handles[0].set_alpha(1)

ax = axes[1]
ax.hist(x["R95"], bins=np.linspace(.5, 3.5, 121), density=True, color=BLUE, alpha=.55)
top = ax.get_ylim()[1]
ax.axvline(norm.ppf(.95) / (2 * norm.ppf(.75)), c=INK, lw=1.8, ls="--")
ax.plot(np.quantile(x["R95"], [.05, .95]), [-.05 * top] * 2, c=ORANGE, lw=3.5, solid_capstyle="round", clip_on=False)
ax.set(xlim=(.5, 3.5), ylim=(-.1 * top, top), yticks=[], xlabel="Distance from the median to q₀.₉₅ (IQRs)")
ax.set_title("What it says about q₀.₉₅", fontsize=11)
axes[1].spines["left"].set_visible(False)
for a in axes:
    a.spines[["top", "right"]].set_visible(False)
save(fig, "fig4_3.png", crop=True)
