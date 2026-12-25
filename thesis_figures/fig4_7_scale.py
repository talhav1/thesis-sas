"""Figure 4.7 and the tables of Section 4.7: location and scale priors on (μ, σ) or on (median, IQR).

Units: a probit curve with median 0 and IQR 1 (σ0 = 0.741). Same shape draws and same normals for both versions
(core.sample_LS). Widths: sd 0.25 on the location and on the log scale.
"""
import numpy as np
from scipy.stats import norm, spearmanr

import common  # noqa: F401  (puts prior_study on the path)
from common import BLUE, INK, ORANGE, core, plt, save
import config

N, SHOWN = 2_000_000, 3000
SPECS = [("sigma", "Prior on σ"), ("Q", "Prior on the IQR")]
kept = {}
for k, (label, prior) in enumerate((("Standard", config.PRIOR_SET["R"]), ("Loose", config.PRIOR_SET["P-D-P"]))):
    rng = np.random.default_rng([47, k])
    T = 2 + np.exp(rng.normal(prior["mT"], prior["sT"], N))
    u = rng.normal(prior["mS"], prior["sS"], N)
    delta = core.B / np.arccosh(np.maximum(T / 2, 1 + 1e-12))
    zm, zs = rng.standard_normal((2, N))
    widths = {}
    for spec, name in SPECS:
        d = core.sample_LS(spec, delta, u, zm, zs, config.LS_SM, config.LS_SS, config.SIGMA0)
        q = {p: d["mu"] + d["sigma"] * np.sinh((np.arcsinh(norm.ppf(p)) + delta * u) / delta) for p in (.05, .95)}
        out = {"median": d["m"], "IQR": d["IQR"], "q05": q[.05], "q95": q[.95]}
        r = {n: np.quantile(v, [.05, .95]) for n, v in out.items()}
        widths[spec] = r["q95"][1] - r["q95"][0]
        rho = spearmanr(d["IQR"][:200_000], T[:200_000]).statistic
        print(f"{label:9s} {name:17s} " + "  ".join(f"{n} {a:.2f} to {b:.2f}" for n, (a, b) in r.items()) + f"  rank corr(IQR, T) {rho:.2f}")
        if label == "Standard":
            kept[spec] = (T, d["IQR"])
    print(f"{label}: q95 range is {widths['sigma'] / widths['Q']:.1f} times wider with the prior on σ")

TICKS = [2.02, 2.1, 2.4, 3, 5, 10]
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
for ax, (spec, name) in zip(axes, SPECS):
    T, iqr = kept[spec]
    x = np.log(T - 2)
    ax.plot(x[:SHOWN], iqr[:SHOWN], ".", c=BLUE, ms=3, alpha=.35, mec="none")
    edges = np.quantile(x, np.linspace(.01, .99, 25))
    band = np.array([np.quantile(iqr[(x >= a) & (x < b)], [.05, .95]) for a, b in zip(edges[:-1], edges[1:])])
    for j in (0, 1):
        ax.plot((edges[:-1] + edges[1:]) / 2, band[:, j], c=ORANGE, lw=2.5, label="Middle 90% of the IQR at each T" if j == 0 else None)
    ax.plot(np.log(core.T0 - 2), 1, "D", c=INK, mec="white", mew=1.3, ms=8, zorder=5, label="Probit")
    ax.set(yscale="log", ylim=(.3, 9), yticks=[.5, 1, 2, 4, 8], yticklabels=["0.5", "1", "2", "4", "8"], xlim=(np.log(.015), np.log(12)),
           xticks=np.log(np.array(TICKS) - 2), xticklabels=[f"{t:g}" for t in TICKS], xlabel="Tail spread T (log scale of T − 2)")
    ax.minorticks_off()
    ax.set_title(name, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("IQR of the curve (log scale)")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9.5, ncol=2, loc="upper center", bbox_to_anchor=(.53, 0))
save(fig, "fig4_7.png", crop=True)
