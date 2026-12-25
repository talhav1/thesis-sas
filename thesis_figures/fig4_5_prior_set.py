"""Figure 4.5 and the tables of Section 4.5: the 11 shape priors and what each says about curves.

Definitions from prior_study/config.py (R-wide-S = R with the sd of atanh S x 2.5). Extreme = R05 > 3 or R95 > 3.
"""
import numpy as np
from scipy.stats import norm

import common  # noqa: F401  (puts prior_study on the path)
from common import BLUE, INK, ORANGE, core, plt, save
import config

SET = config.PRIOR_SET
PRIORS = [
    ("Probit", "P0", dict(mT=config.R_A, sT=0., mS=0., sS=0.)),
    ("Tight", "P-C-P", SET["P-C-P"]),
    ("Standard", "R", SET["R"]),
    ("Loose", "P-D-P", SET["P-D-P"]),
    ("Open skew", "R-wide-S", dict(SET["R"], sS=2.5 * config.R_C)),
    ("Symmetric, open tails", "P-Sym", SET["P-Sym"]),
    ("Heavy tails", "P-R-H", SET["P-R-H"]),
    ("Right-skewed", "P-Dir", SET["P-Dir"]),
    ("Left-skewed", "P-R-L", SET["P-R-L"]),
    ("Tight, heavy tails", "P-C-H", SET["P-C-H"]),
    ("Tight, left-skewed", "P-C-L", SET["P-C-L"]),
]
N, SHOWN = 2_000_000, 40


def draw(prior, rng, n):
    T = 2 + np.exp(rng.normal(prior["mT"], prior["sT"], n))
    u = rng.normal(prior["mS"], prior["sS"], n)
    v = np.arccosh(np.maximum(T / 2, 1 + 1e-12))
    a, S = np.arcsinh(norm.ppf(.95)) / core.B * v, np.tanh(u)
    return core.B / v, u, (np.sinh(a) - S * (np.cosh(a) - 1)) / (2 * np.sinh(v)), (np.sinh(a) + S * (np.cosh(a) - 1)) / (2 * np.sinh(v))


if __name__ == "__main__":
    p = norm.cdf(np.linspace(-4, 4, 500))
    fig, axes = plt.subplots(4, 3, figsize=(9, 10.4), sharex=True, sharey=True)
    for k, ((name, code, prior), ax) in enumerate(zip(PRIORS, axes.flat)):
        delta, u, R05, R95 = draw(prior, np.random.default_rng([45, k]), N)
        r05, r95, ext = np.quantile(R05, [.05, .5, .95]), np.quantile(R95, [.05, .5, .95]), np.mean((R05 > 3) | (R95 > 3))
        print(f"{name:22s} {code:9s} log(T-2) {prior['mT']:+.3f}, {prior['sT']:.3f}  atanh S {prior['mS']:+.3f}, {prior['sS']:.3f}  "
              f"R05 {r05[0]:.2f}-{r05[2]:.2f} (med {r05[1]:.2f})  R95 {r95[0]:.2f}-{r95[2]:.2f} (med {r95[1]:.2f})  extreme {ext:.2%}")
        for i in range(SHOWN):
            q = (np.sinh((np.arcsinh(norm.ppf(p)) + delta[i] * u[i]) / delta[i]) - np.sinh(u[i])) / (
                2 * np.cosh(u[i]) * np.sinh(core.B / delta[i]))
            ax.plot(q, p, c=BLUE, lw=.7, alpha=.3)
        ax.plot(norm.ppf(p) / (2 * norm.ppf(.75)), p, c=INK, lw=1.5, ls="--")
        for level, r in ((.05, -r05), (.95, r95)):
            ax.plot([r[0], r[2]], [level] * 2, c=ORANGE, lw=3, solid_capstyle="round", zorder=5)
        ax.set(xlim=(-3.4, 3.4), ylim=(-.03, 1.03), yticks=[.05, .5, .95], xticks=[-3, -1.5, 0, 1.5, 3])
        ax.set_title(name, fontsize=10.5)
        ax.spines[["top", "right"]].set_visible(False)
    key = axes[3, 2]
    key.axis("off")
    key.legend([plt.Line2D([], [], c=BLUE, lw=1), plt.Line2D([], [], c=INK, lw=1.5, ls="--"), plt.Line2D([], [], c=ORANGE, lw=3)],
               ["Curve from the prior", "Probit", "90% range"], frameon=False, loc="center", fontsize=10)
    axes[2, 2].tick_params(labelbottom=True)
    fig.supxlabel("Stress (IQRs from the median)", fontsize=10)
    fig.supylabel("Probability of firing", fontsize=10)
    save(fig, "fig4_5.png", crop=True)
