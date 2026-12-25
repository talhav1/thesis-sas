"""Figure 4.4 and the tables of Section 4.4: change one thing in the Standard prior and see what happens to the tails.

Every swapped distribution has the same centre and the same two probability statements as R:
P(T < 4) = 0.975 and P(|S| < 0.5) = 0.95. (First explored in the "Shape priors explorer" page; recomputed here.)
SE = spread of the statistic over 20 batches / sqrt(20).
"""
import numpy as np
from scipy import stats
from scipy.optimize import brentq

import common  # noqa: F401  (puts prior_study on the path)
from common import BLUE, INK, ORANGE, core, plt, save
import config

N, BATCHES = 4_000_000, 20
A0, SA, SU = config.R["mT"], config.R["sT"], config.R["sS"]
Z, HA, HU = stats.norm.ppf(.975), np.log(2 / (core.T0 - 2)), np.arctanh(.5)   # 97.5% points above the centre
A95, A99 = np.arcsinh(stats.norm.ppf(.95)), np.arcsinh(stats.norm.ppf(.99))


def tails(a, S):
    """R95, R99 from a = log(T - 2) and S (closed form of Section 3.4). a is clipped far outside every quantile used."""
    v = np.arccosh(1 + np.exp(np.clip(a, -20, 250)) / 2)
    out = []
    for A in (A95, A99):
        t = A / core.B * v
        out.append((np.sinh(t) + S * (np.cosh(t) - 1)) / (2 * np.sinh(v)))
    return out


def matched(dist, half):
    """Symmetric distribution scaled so its 97.5% point is `half`."""
    return lambda rng: dist.rvs(size=N, random_state=rng) * half / dist.ppf(.975)


na, nu = matched(stats.norm, HA), matched(stats.norm, HU)
alpha = 6.9159          # Beta(α, α) on (−1, 1) with P(|S| < 0.5) = 0.95 (prior study, Step 4)
s_logd = -np.log(core.B / np.arccosh(2.)) / Z
ROWS = [  # group, label, a(rng), S(rng)
    ("Standard", "Standard prior", lambda r: A0 + na(r), lambda r: np.tanh(nu(r))),
    ("Width", "Both widths halved", lambda r: A0 + na(r) / 2, lambda r: np.tanh(nu(r) / 2)),
    ("Width", "Both widths doubled", lambda r: A0 + na(r) * 2, lambda r: np.tanh(nu(r) * 2)),
    ("Centre", "Centre at T = 3", lambda r: 0 + na(r), lambda r: np.tanh(nu(r))),
    ("Centre", "Centre at S = 0.5", lambda r: A0 + na(r), lambda r: np.tanh(HU + nu(r))),
    ("Centre", "Centre at S = −0.5", lambda r: A0 + na(r), lambda r: np.tanh(-HU + nu(r))),
    ("Distribution of T", "Normal on log δ", lambda r: np.log(core.T_from_delta(np.exp(r.normal(0, s_logd, N))) - 2), lambda r: np.tanh(nu(r))),
    ("Distribution of T", "Uniform", lambda r: A0 + matched(stats.uniform(-1, 2), HA)(r), lambda r: np.tanh(nu(r))),
    ("Distribution of T", "Laplace", lambda r: A0 + matched(stats.laplace, HA)(r), lambda r: np.tanh(nu(r))),
    ("Distribution of T", "Student t, 3 df", lambda r: A0 + matched(stats.t(3), HA)(r), lambda r: np.tanh(nu(r))),
    ("Distribution of T", "Cauchy", lambda r: A0 + matched(stats.cauchy, HA)(r), lambda r: np.tanh(nu(r))),
    ("Distribution of S", "Student t, 3 df", lambda r: A0 + na(r), lambda r: np.tanh(matched(stats.t(3), HU)(r))),
    ("Distribution of S", "Beta", lambda r: A0 + na(r), lambda r: 2 * r.beta(alpha, alpha, N) - 1),
]

res = []
for k, (group, label, fa, fs) in enumerate(ROWS):
    rng = np.random.default_rng([44, k])
    a, S = fa(rng), fs(rng)
    R95, R99 = tails(a, S)
    stat = np.array([[*np.quantile(x, [.05, .5, .95]), np.quantile(y, .99)]
                     for x, y in zip(R95.reshape(BATCHES, -1), R99.reshape(BATCHES, -1))])
    se = stat.std(0, ddof=1) / np.sqrt(BATCHES)
    lo, med, hi = np.quantile(R95, [.05, .5, .95])
    far = np.quantile(R99, .99)
    res.append((group, label, lo, med, hi, far))
    print(f"{group:18s} {label:22s} R95 {lo:.2f} / {med:.2f} / {hi:.2f} (SE {se[:3].max():.3f})   R99 99th pct {far:7.2f} "
          f"(SE {se[3]:.2f}, x{far / res[0][5]:.2f})   P(T<4) {np.mean(a < np.log(2)):.4f}  P(|S|<.5) {np.mean(np.abs(S) < .5):.4f}")



def exact_far(dist):
    """99th percentile of R99 without simulation, for a distribution on T with S as in R: mean over a fine grid of T
    probabilities of P(S <= the value that gives R99 = r). Used in the text for the heavy-tailed rows (noisy above)."""
    a = A0 + dist.ppf((np.arange(200_001) + .5) / 200_001) * HA / dist.ppf(.975)
    v = np.arccosh(1 + np.exp(np.clip(a, -20, 250)) / 2)
    t = A99 / core.B * v
    r0, r1 = np.sinh(t) / (2 * np.sinh(v)), (np.cosh(t) - 1) / (2 * np.sinh(v))
    cdf = lambda r: np.mean(stats.norm.cdf(np.arctanh(np.clip((r - r0) / r1, -1 + 1e-15, 1 - 1e-15)) / SU))
    return brentq(lambda r: cdf(r) - .99, 1, 1000)


for name, dist in (("Normal", stats.norm), ("Uniform", stats.uniform(-1, 2)), ("Laplace", stats.laplace),
                   ("Student t, 3 df", stats.t(3)), ("Cauchy", stats.cauchy)):
    print(f"exact R99 99th pct, T {name}: {exact_far(dist):.2f}")

COL = {"Standard": INK, "Width": ORANGE, "Centre": ORANGE}
fig, ax = plt.subplots(figsize=(8, 5.6))
y, last, ticks = 0, None, []
std = res[0]
ax.axvspan(std[2], std[4], color="#eeeeee", zorder=0)
ax.axvline(std[3], color="#c4c4c4", lw=1, zorder=0)
for group, label, lo, med, hi, _ in res:
    if last is not None and group != last:
        y -= .3
        ax.text(-.006, y, group, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=10, weight="bold")
        y -= 1
    c = COL.get(group, BLUE)
    ax.plot([lo, hi], [y, y], c=c, lw=3, solid_capstyle="round")
    ax.plot(med, y, "o", c=c, mec="white", mew=1.2, ms=8, zorder=3)
    ticks.append((y, label)); last = group; y -= 1
ax.set(yticks=[t[0] for t in ticks], yticklabels=[t[1] for t in ticks], xlim=(.5, 4.5), ylim=(y + .4, .7),
       xlabel="Distance from the median to q₀.₉₅ (IQRs): prior median and 90% range")
ax.tick_params(axis="y", length=0)
ax.spines[["top", "right", "left"]].set_visible(False)
save(fig, "fig4_4.png", crop=True)
