"""Posterior math for the posterior study (Posterior_Study_Plan.md, Sec. 3).

Notation
  z = (a, u, m, l): unconstrained coordinates, a = log(T - 2), u = atanh S,
                    m = median, l = log IQR. Every prior here is independent normal in z.
  theta = (mu, sigma, eps, delta): SAS parameters, from z by Prior Plan Sec. 3.4.
  data  = (x, k, n): distinct stresses, fires and trials at each.

Contents
  design        bruceton, summarize, standard_truth, lattice_cdf
  prior         prior_moments, sample_z, theta_from_z
  likelihood    loglik
  posterior     weighted_quantile, psis_khat, is_posterior (with M x 5 escalation)
  resampling    log_prior, resample_round, resample (Step 3a: after IS fails at M x 5)
  MCMC          rwm (reference for check C3 only)

Pure functions: no I/O; randomness only through a passed rng.
"""
import numpy as np
from scipy.special import log_ndtr

import config
from config import core

# ---------------------------------------------------------------- design
def bruceton(n, cdf, x1, d, rng):
    """Up-down design: start at x1; after a fire step down by d, after a no-fire step up.
    cdf(x) = true fire probability. Returns stresses x (n,) and outcomes y (n,) in {0, 1}."""
    xs, ys = np.empty(n), np.empty(n, dtype=int)
    x = x1
    for i in range(n):
        y = int(rng.random() < cdf(x))
        xs[i], ys[i] = x, y
        x = x - d if y else x + d
    return xs, ys


def summarize(xs, ys):
    """Distinct stresses with fire counts and trial counts (the likelihood depends on nothing else)."""
    lv, inv = np.unique(np.round(xs, 12), return_inverse=True)
    return lv, np.bincount(inv, weights=ys).astype(int), np.bincount(inv)


def standard_truth(cdf, ppf):
    """A truth rescaled to median 0, IQR 1 (Steps 3-4 convention). Returns F_std(x), q_std(p), median, IQR."""
    med = float(ppf(0.5))
    iqr = float(ppf(0.75) - ppf(0.25))
    return (lambda x: cdf(med + iqr * np.asarray(x)), lambda p: (ppf(np.asarray(p)) - med) / iqr, med, iqr)


def lattice_cdf(F, x1, d, kmax=200):
    """F tabulated on the Bruceton lattice x1 + k d, |k| <= kmax (every stress a Bruceton run can visit)."""
    k = np.arange(-kmax, kmax + 1)
    tab = dict(zip(k.tolist(), np.asarray(F(x1 + k * d), float).tolist()))
    return lambda x: tab[int(round((x - x1) / d))]


# ---------------------------------------------------------------- prior
def prior_moments(shape):
    """Means and sds of z = (a, u, m, l). Shape None = P0 (sd 0 on a and u).
    Optional keys (Steps 4c-4d only): m0 = prior mean of the median, l0 = prior mean of log IQR,
    sl = sd of log IQR (0 = IQR fixed at exp(l0), by default 1)."""
    if shape is None:
        ma, sa, mu_, su = np.log(core.T0 - 2), 0.0, 0.0, 0.0
    else:
        ma, sa, mu_, su = shape["mT"], shape["sT"], shape["mS"], shape["sS"]
    ls = shape or {}
    mean = np.array([ma, mu_, ls.get("m0", config.LS_M0), ls.get("l0", config.LS_LOGIQR0)])
    sd = np.array([sa, su, config.LS_SD, ls.get("sl", config.LS_SD)])
    return mean, sd


def sample_z(M, rng, shape):
    mean, sd = prior_moments(shape)
    return mean + sd * rng.standard_normal((M, 4))


def theta_from_z(z):
    """z (..., 4) -> dict of SAS parameters and the shape quantities."""
    a, u, m, l = np.moveaxis(z, -1, 0)
    T = 2 + np.exp(a)
    delta = core.delta_from_T(T)
    IQR = np.exp(l)
    sigma = IQR / core.conversions(delta, u)["IQR_sigma"]
    mu = m - sigma * np.sinh(u)
    return dict(mu=mu, sigma=sigma, eps=delta * u, delta=delta, T=T, S=np.tanh(u), m=m, IQR=IQR)


def quantiles(th, p_levels):
    """q_p(theta) for each p -> (len(p), ...)."""
    p = np.asarray(p_levels).reshape((-1,) + (1,) * np.ndim(th["mu"]))
    return core.sas_quantile(p, th["mu"], th["sigma"], th["eps"], th["delta"])


# ---------------------------------------------------------------- likelihood
def loglik(th, data):
    """sum_j k_j log F(x_j) + (n_j - k_j) log(1 - F(x_j)), F = SAS CDF; vectorised over draws."""
    x, k, n = data
    mu, sigma, eps, delta = (np.asarray(th[key])[..., None] for key in ("mu", "sigma", "eps", "delta"))
    w = np.sinh(delta * np.arcsinh((x - mu) / sigma) - eps)
    return (k * log_ndtr(w) + (n - k) * log_ndtr(-w)).sum(-1)


# ---------------------------------------------------------------- posterior summaries
def weighted_quantile(v, w, probs):
    """Quantiles of a weighted sample (midpoint rule on the sorted cumulative weights).
    v (..., M), w (M,) summing to 1, probs (P,) -> (..., P)."""
    o = np.argsort(v, axis=-1)
    vs = np.take_along_axis(v, o, -1)
    cw = np.cumsum(w[o], axis=-1) - 0.5 * w[o]
    flat_v, flat_c = vs.reshape(-1, vs.shape[-1]), cw.reshape(-1, cw.shape[-1])
    out = np.array([np.interp(probs, c, vv) for c, vv in zip(flat_c, flat_v)])
    return out.reshape(v.shape[:-1] + (len(probs),))


def _gpdfit(x):
    """Generalized Pareto fit (Zhang & Stephens 2009) with the weak prior used in PSIS
    (Vehtari et al. 2024). x: ascending positive exceedances. Returns shape k."""
    n = len(x)
    m_est = 30 + int(np.sqrt(n))
    b = 1 - np.sqrt(m_est / (np.arange(1, m_est + 1) - 0.5))
    b = b / (3 * x[int(n / 4 + 0.5) - 1]) + 1 / x[-1]
    k = np.log1p(-b[:, None] * x).mean(axis=1)
    L = n * (np.log(-b / k) - k - 1)
    with np.errstate(over="ignore"):
        wts = 1 / np.exp(L - L[:, None]).sum(axis=1)
    keep = wts >= 10 * np.finfo(float).eps
    wts = wts[keep] / wts[keep].sum()
    b_post = (b[keep] * wts).sum()
    k_post = np.log1p(-b_post * x).mean()
    return (n * k_post + 10 * 0.5) / (n + 10)


def psis_khat(logw):
    """Pareto k-hat of importance weights: GPD fit to the largest min(S/5, 3 sqrt S) weights."""
    S = len(logw)
    M = int(np.ceil(min(0.2 * S, 3 * np.sqrt(S))))
    lw = np.sort(logw - logw.max())
    cutoff = lw[-M - 1]
    exc = np.exp(lw[-M:]) - np.exp(cutoff)
    if np.all(exc <= 0):
        return -np.inf
    return float(_gpdfit(exc))


def _summaries(z, th, lw, p_levels):
    """Normalized weights, posterior interval and median of each q_p, ESS and k-hat, from log weights lw."""
    w = np.exp(lw - lw.max())
    w /= w.sum()
    q = quantiles(th, p_levels)                         # (P, M)
    post = weighted_quantile(q, w, [config.CI[0], 0.5, config.CI[1]])
    return dict(lo=post[:, 0], med=post[:, 1], hi=post[:, 2], ess=float(1 / (w ** 2).sum()),
                khat=psis_khat(lw), M=len(w), z=z, w=w), q


def passes(r):
    return r["ess"] >= config.ESS_MIN and r["khat"] <= config.KHAT_MAX


def is_once(data, shape, M, rng, p_levels=config.P_LEVELS):
    z = sample_z(M, rng, shape)
    th = theta_from_z(z)
    r, q = _summaries(z, th, loglik(th, data), p_levels)
    prior = np.quantile(q, config.CI, axis=1).T        # (P, 2)
    r.update(prior_lo=prior[:, 0], prior_hi=prior[:, 1])
    return r


# ---------------------------------------------------------------- resampling step (Step 3a; Rotem / Kaplan)
def log_prior(z, shape):
    """Log prior density of z over the free coordinates (P0: m and log IQR only)."""
    mean, sd = prior_moments(shape)
    f = sd > 0
    r = (z[..., f] - mean[f]) / sd[f]
    return -0.5 * (r ** 2).sum(-1) - np.log(sd[f]).sum() - 0.5 * f.sum() * np.log(2 * np.pi)


def weighted_moments(z, w, free):
    """Mean and covariance of the weighted draws, free coordinates only."""
    mean = w @ z[:, free]
    dz = z[:, free] - mean
    return mean, (dz.T * w) @ dz


def resample_round(data, shape, z_prev, w_prev, M, rng, p_levels=config.P_LEVELS):
    """One round: fit mean and cov of the weighted draws (z_prev, w_prev); draw M fresh from
    g = 0.9 N(mean, 2 cov) + 0.1 prior; weights prop. to prior x L / g (g = the full mixture density,
    so the fixed split 0.9 M / 0.1 M between components is valid)."""
    pm, sd = prior_moments(shape)
    f = sd > 0
    k = int(f.sum())
    mu_g, cov = weighted_moments(z_prev, w_prev, f)
    cov_g = config.RS_COV_SCALE * cov + config.RS_RIDGE * np.diag(sd[f] ** 2)
    Lc = np.linalg.cholesky(cov_g)
    n_prior = int(round(config.RS_PRIOR_SHARE * M))
    z = np.tile(pm, (M, 1))
    z[:n_prior] = sample_z(n_prior, rng, shape)
    z[n_prior:, f] = mu_g + rng.standard_normal((M - n_prior, k)) @ Lc.T
    lp = log_prior(z, shape)
    sol = np.linalg.solve(Lc, (z[:, f] - mu_g).T)
    lq = -0.5 * (sol ** 2).sum(0) - np.log(np.diag(Lc)).sum() - 0.5 * k * np.log(2 * np.pi)
    lg = np.logaddexp(np.log(1 - config.RS_PRIOR_SHARE) + lq, np.log(config.RS_PRIOR_SHARE) + lp)
    th = theta_from_z(z)
    r, _ = _summaries(z, th, loglik(th, data) + lp - lg, p_levels)
    return r


def resample(data, shape, r_start, rng, M=config.M_DRAWS, extra=config.RS_EXTRA):
    """Rounds of resample_round, each fitted to the previous round's weighted draws, until ESS >= 400 and
    k-hat <= 0.7, at most 3 rounds; then `extra` more rounds, fitted the same way, of which the last is the result
    (it must pass too, else the run is flagged). rounds = the round that first passed; extra = extra rounds run.
    The prior interval is carried over from r_start (plain IS from the prior)."""
    z, w = r_start["z"], r_start["w"]
    for k in range(1, config.RS_MAX_ROUNDS + 1):
        r = resample_round(data, shape, z, w, M, rng)
        z, w = r["z"], r["w"]
        if passes(r):
            break
    n_extra = extra if passes(r) else 0
    for _ in range(n_extra):
        r = resample_round(data, shape, r["z"], r["w"], M, rng)
    r.update(prior_lo=r_start["prior_lo"], prior_hi=r_start["prior_hi"], rounds=k, extra=n_extra, rs_ok=passes(r))
    return r


def truth_percentile(r, q_true, p_levels=config.P_LEVELS):
    """Posterior percentile of the true quantile: sum of weights of draws with q_p(theta) < q_p(true).
    r = output of is_once / is_posterior. Returns (P,)."""
    q = quantiles(theta_from_z(r["z"]), p_levels)
    return ((q < np.asarray(q_true)[:, None]) * r["w"]).sum(-1)


def is_posterior(data, shape, rng, M=config.M_DRAWS, resample_step=False, extra=config.RS_EXTRA):
    """IS from the prior with the plan's rule: if ESS < 400 or k-hat > 0.7, redo with M x 5 fresh draws.
    If still failing: with resample_step=True (Steps 3+), run the resampling step (up to 3 rounds of M draws,
    then `extra` more after the first pass);
    otherwise stop (Steps 0-2 behaviour). flagged = still failing at the end.
    status = 'plain' (passed at M or M x 5) | 'resampled' (passed after resampling) | 'flagged'.
    The plain part uses the rng exactly as before, so Steps 0-2 reproduce unchanged."""
    r = is_once(data, shape, M, rng)
    r.update(first_ess=r["ess"], first_khat=r["khat"], escalated=False, flagged=False, rounds=0,
             status="plain")
    if not passes(r):
        first = (r["ess"], r["khat"])
        r = is_once(data, shape, M * config.M_ESCALATE, rng)
        r.update(first_ess=first[0], first_khat=first[1], escalated=True, rounds=0)
        r["esc_ess"], r["esc_khat"] = r["ess"], r["khat"]
        if passes(r):
            r.update(flagged=False, status="plain")
        elif not resample_step:
            r.update(flagged=True, status="flagged")
        else:
            esc = r
            r = resample(data, shape, esc, rng, M, extra)
            r.update(first_ess=first[0], first_khat=first[1], escalated=True, esc_ess=esc["ess"],
                     esc_khat=esc["khat"], flagged=not r["rs_ok"], status="resampled" if r["rs_ok"] else "flagged")
    return r


# ---------------------------------------------------------------- MCMC (check C3 only)
def rwm(data, shape, z0, cov, n_iter, burn, thin, rng):
    """Random-walk Metropolis in z, all chains in parallel. z0 (C, 4) starting points.
    Returns draws (C, kept, 4) and the acceptance rate."""
    mean, sd = prior_moments(shape)
    free = sd > 0

    def logpost(z):
        lp = -0.5 * (((z[:, free] - mean[free]) / sd[free]) ** 2).sum(1)
        return lp + loglik(theta_from_z(z), data)

    Lc = np.linalg.cholesky(cov[np.ix_(free, free)])
    z, lp = z0.copy(), logpost(z0)
    C = len(z)
    out, acc = [], 0
    for it in range(n_iter):
        prop = z.copy()
        prop[:, free] += rng.standard_normal((C, free.sum())) @ Lc.T
        lpp = logpost(prop)
        ok = np.log(rng.random(C)) < lpp - lp
        z[ok], lp[ok] = prop[ok], lpp[ok]
        if it >= burn:
            acc += ok.sum()
            if (it - burn) % thin == 0:
                out.append(z.copy())
    return np.stack(out, axis=1), acc / (C * (n_iter - burn))
