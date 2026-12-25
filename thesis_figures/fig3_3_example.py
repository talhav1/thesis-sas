"""Figure 3.3 and the table in Section 3.5: one up-down test, prior curves and weighted curves.

An illustration, not a study result: one dataset (seed 35, the first one generated; not chosen by result).
Probit truth, n = 40, step 0.74 IQR, shape prior R, median and log IQR ~ N(truth, 0.25^2), M = 20,000.
Prints the interval table and the ESS.
"""
import numpy as np
from scipy.special import log_ndtr
from scipy.stats import norm

from common import BLUE, INK, ORANGE, core, plt, save

SEED, N, STEP, M = 35, 40, .74, 20_000
LEVELS = [.05, .5, .95]
SIGMA0 = 1 / (2 * norm.ppf(.75))     # probit scale at IQR 1
rng = np.random.default_rng(SEED)

# data: up-down test from the true median
xs, ys, s = np.zeros(N), np.zeros(N, int), 0.
for i in range(N):
    xs[i], ys[i] = s, rng.random() < norm.cdf(s / SIGMA0)
    s += -STEP if ys[i] else STEP
xs = np.round(xs, 6)

# prior draws -> SAS parameters
T = 2 + np.exp(rng.normal(np.log(core.T0 - 2), .806, M))
u = rng.normal(0, .280, M)
m = rng.normal(0, .25, M)
iqr = np.exp(rng.normal(0, .25, M))
delta = core.delta_from_T(T)
eps = delta * u
sigma = iqr / (2 * np.cosh(u) * np.sinh(core.B / delta))
mu = m - sigma * np.sinh(u)

# weights = normalised likelihood
loglik = np.zeros(M)
for x in np.unique(xs):
    t = np.sinh(delta * np.arcsinh((x - mu) / sigma) - eps)
    fires, trials = ys[xs == x].sum(), (xs == x).sum()
    loglik += fires * log_ndtr(t) + (trials - fires) * log_ndtr(-t)
    print(f"stress {x:5.2f}: {trials} trials, {fires} fired")
w = np.exp(loglik - loglik.max())
w /= w.sum()


def weighted_quantile(v, w):
    o = np.argsort(v)
    return np.interp(LEVELS, np.cumsum(w[o]), v[o])


flat = np.full(M, 1 / M)
bars = {}
for p in LEVELS:
    q = core.sas_quantile(p, mu, sigma, eps, delta)
    a, b = bars[p] = weighted_quantile(q, flat), weighted_quantile(q, w)
    print(f"q_{p}: truth {norm.ppf(p) * SIGMA0:.2f}, prior {a[0]:.2f} to {a[2]:.2f}, "
          f"posterior {b[0]:.2f} to {b[2]:.2f}, width change {(b[2] - b[0]) / (a[2] - a[0]) - 1:+.0%}")
print(f"ESS = {1 / np.sum(w ** 2):,.0f} of {M:,}")

fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True, sharex=True)
grid = norm.cdf(np.linspace(-4, 4, 600))
titles = ("Before the data: 60 curves from the prior", "After the data: 60 curves drawn by weight")
for k, (ax, weights, title) in enumerate(zip(axes, (flat, w), titles)):
    for j in rng.choice(M, 60, p=weights):
        ax.plot(core.sas_quantile(grid, mu[j], sigma[j], eps[j], delta[j]), grid, c=BLUE, lw=.8, alpha=.28)
    ax.plot(norm.ppf(grid) * SIGMA0, grid, c=INK, lw=1.8, ls="--", label="True curve")
    for p in LEVELS:
        lo, med, hi = bars[p][k]
        ax.plot([lo, hi], [p, p], c=ORANGE, lw=3.5, solid_capstyle="round", zorder=5,
                label="90% interval" if p == LEVELS[0] else None)
        ax.plot(med, p, "o", c=ORANGE, mec="white", mew=1.2, ms=8, zorder=6)
    ax.set(xlabel="Stress (IQRs from the true median)", xlim=(-3, 3), ylim=(-.09, 1.09),
           yticks=[.05, .25, .5, .75, .95])
    ax.set_title(title, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
for x in np.unique(xs):
    for outcome, y in ((1, 1.055), (0, -.055)):
        count = ((xs == x) & (ys == outcome)).sum()
        if count:
            axes[1].text(x, y, str(count), ha="center", va="center", fontsize=9,
                         bbox=dict(boxstyle="round,pad=.25", fc="#eee", ec="none"))
axes[1].text(-2.95, 1.055, "fired", va="center", fontsize=9)
axes[1].text(-2.95, -.055, "did not fire", va="center", fontsize=9)
axes[0].set_ylabel("Probability of firing")
axes[0].legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, .88))
save(fig, "fig3_3.png")
