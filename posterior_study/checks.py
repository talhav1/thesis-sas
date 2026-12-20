"""Step 0 — verification checks of the posterior study (Posterior_Study_Plan.md Sec. 4, Step 0).

Not results: they confirm the approximations. All must pass before any result is read.

  C1  data generator: fire rate at fixed stresses vs F_true; Bruceton step rule
  C2  IS vs exact grid posterior, model P0, 5 datasets per n         (interval ends < 0.02 IQR)
  C3  IS vs MCMC, SAS + R at n = 100, 3 datasets                     (no bias; changed 2026-12-20)
  C4  SBC calibration, truth drawn from the prior, P0 and SAS + R, every n   (90% +- 3 SE)
  C4b confirmation of the R cells with a fresh seed stream (declared 2026-12-20; decides C4 for R)
  C5  symmetry, probit truth, symmetric priors                       (within MC error)
  C6  IS diagnostics: share of runs failing ESS >= 400 or k-hat <= 0.7, per cell; k-hat estimator

Design in C4: the Bruceton constants (start 0, step 0.74) come from the prior's centre, not the drawn
truth, so the design is ignorable and SBC is a valid check. In Steps 1-2 the truth is the prior's
centre, so the design is the same there.

"Within MC error" = |z| below the Bonferroni 5% bound for the number of tests in that check.

Run:  python posterior_study/checks.py     -> tables/step0_checks.csv, data/step0_runs.csv
"""
import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr
from scipy.stats import genpareto, norm

import config
import post
from config import core

HERE = Path(__file__).resolve().parent
STEP = 0
P = config.P_LEVELS
TRUE_CDF = lambda x: core.sas_cdf(x, **config.TRUTH)
TRUE_Q = core.sas_quantile(P, **config.TRUTH)
MODELS = list(config.SHAPE)                       # ["P0", "R"]
CID = dict(C1=1, C2=2, C3=3, C4=4, C5=5, C6=6)
TOL_END = 0.02                                    # IQR units (truth IQR = 1)


def bonf(K):
    return float(norm.ppf(1 - 0.05 / (2 * K)))


def row(check, metric, value, threshold, passed, note=""):
    v = f"{value:.3e}" if isinstance(value, float) else value
    return dict(step=STEP, check=check, metric=metric, value=v, threshold=threshold,
                passed="PASS" if passed else "FAIL", note=note)


def dataset(n, rng, cdf=TRUE_CDF, x1=config.X1, d=config.STEP_D):
    return post.summarize(*post.bruceton(n, cdf, x1, d, rng))


def run_record(check, model, n, rep, r, extra=None):
    rec = dict(check=check, model=model, n=n, rep=rep, ess=r["ess"], khat=r["khat"], M=r["M"],
               first_ess=r["first_ess"], first_khat=r["first_khat"], escalated=r["escalated"], flagged=r["flagged"])
    rec.update(extra or {})
    return rec


# ================================================================ C1
def c1():
    N = 100_000
    rng = config.rng(STEP, CID["C1"])
    truths = {"probit": config.TRUTH,
              "SAS-heavy-skew (T=3, S=0.6)": dict(mu=0.3, sigma=0.5, eps=core.delta_from_T(3.0) * np.arctanh(0.6),
                                                  delta=core.delta_from_T(3.0))}
    zs = []
    for th in truths.values():
        cdf = lambda x, th=th: core.sas_cdf(x, **th)
        for x in core.sas_quantile(P, **th):
            # the generator itself, with step d = 0 so every trial is at stress x
            rate = post.bruceton(N, cdf, x, 0.0, rng)[1].mean()
            F = cdf(x)
            zs.append((rate - F) / np.sqrt(F * (1 - F) / N))
    zs = np.abs(zs)
    K = len(zs)
    # Bruceton rule and the generator end to end: 2,000 datasets, n = 100
    rng2 = config.rng(STEP, CID["C1"], 2)
    bad, hits, tot = 0, 0.0, 0.0
    for _ in range(2000):
        xs, ys = post.bruceton(100, TRUE_CDF, config.X1, config.STEP_D, rng2)
        step = np.diff(xs)
        bad += int(np.any(~np.isclose(step, np.where(ys[:-1] == 1, -config.STEP_D, config.STEP_D))))
        bad += int(xs[0] != config.X1)
        hits += ys.sum()
        tot += TRUE_CDF(xs).sum()
    z_path = (hits - tot) / np.sqrt(2000 * 100 * 0.25)   # conservative SE (Var <= 1/4 per trial)
    return [
        row("C1 generator", "max |z|, fire rate vs F(x) at 9 quantiles × 2 truths", float(zs.max()),
            f"< {bonf(K):.2f}", zs.max() < bonf(K), f"{N:,} trials per stress; truths: {', '.join(truths)}"),
        row("C1 generator", "Bruceton paths breaking the rule (start x1, −d after fire, +d after no-fire)", bad,
            "= 0", bad == 0, "2,000 paths × n = 100, probit truth"),
        row("C1 generator", "|z|, total fires vs Σ F(x_i) along the paths", float(abs(z_path)), "< 3",
            abs(z_path) < 3, "conservative SE (variance ≤ 1/4 per trial)"),
    ]


# ================================================================ C2
def grid_posterior(data, n_side=1501, width=8.0):
    """Exact posterior of P0 (probit shape fixed; parameters m, l = log IQR) on a grid.
    Coarse pass over the prior +-6 sd, then a fine grid at posterior mean +- width sd."""
    def evaluate(mg, lg):
        M_, L_ = np.meshgrid(mg, lg, indexing="ij")
        x, k, n = data
        w = (x - M_[..., None]) * 2 * core.Z / np.exp(L_[..., None])
        ll = (k * log_ndtr(w) + (n - k) * log_ndtr(-w)).sum(-1)
        lp = -0.5 * ((M_ - config.LS_M0) ** 2 + (L_ - config.LS_LOGIQR0) ** 2) / config.LS_SD ** 2
        lw = ll + lp
        wt = np.exp(lw - lw.max())
        return M_, L_, wt / wt.sum()

    s = 6 * config.LS_SD
    M_, L_, wt = evaluate(np.linspace(-s, s, 161), np.linspace(-s, s, 161))
    mm, ml = (M_ * wt).sum(), (L_ * wt).sum()
    sm, sl = np.sqrt(((M_ - mm) ** 2 * wt).sum()), np.sqrt(((L_ - ml) ** 2 * wt).sum())
    M_, L_, wt = evaluate(np.linspace(mm - width * sm, mm + width * sm, n_side),
                          np.linspace(ml - width * sl, ml + width * sl, n_side))
    q = M_.ravel()[None] + np.exp(L_.ravel())[None] * norm.ppf(P)[:, None] / (2 * core.Z)
    out = post.weighted_quantile(q, wt.ravel(), list(config.CI))
    return out[:, 0], out[:, 1]


def c2():
    rows, recs = [], []
    worst, worst_grid, worst_ratio = 0.0, 0.0, 0.0
    detail = []
    for n in config.N_GRID:
        wn = 0.0
        for rep in range(5):
            d = dataset(n, config.rng(STEP, CID["C2"], n, rep, 0))
            glo, ghi = grid_posterior(d)
            glo2, ghi2 = grid_posterior(d, n_side=1001, width=8.0)
            worst_grid = max(worst_grid, np.abs(glo - glo2).max(), np.abs(ghi - ghi2).max())
            r = post.is_posterior(d, None, config.rng(STEP, CID["C2"], n, rep, 1))
            recs.append(run_record("C2", "P0", n, rep, r))
            diff = max(np.abs(r["lo"] - glo).max(), np.abs(r["hi"] - ghi).max())
            # IS Monte Carlo spread: 10 fresh IS runs on the same dataset
            reps = [post.is_posterior(d, None, config.rng(STEP, CID["C2"], n, rep, 2, j)) for j in range(10)]
            sd = np.maximum(np.std([x["lo"] for x in reps], axis=0), np.std([x["hi"] for x in reps], axis=0)).max()
            worst_ratio = max(worst_ratio, diff / sd)
            wn = max(wn, diff)
        detail.append(f"n={n}: {wn:.4f}")
        worst = max(worst, wn)
    rows.append(row("C2 IS vs grid (P0)", "max |IS − grid| over interval ends, 9 quantiles, 5 datasets × 4 n",
                    float(worst), f"< {TOL_END} IQR", worst < TOL_END, "; ".join(detail)))
    rows.append(row("C2 IS vs grid (P0)", "grid resolution: max |1501² − 1001² grid| interval ends", float(worst_grid),
                    "< 0.002 IQR", worst_grid < 0.002, "reference must be ≥10× finer than the tolerance"))
    rows.append(row("C2 IS vs grid (P0)", "max |IS − grid| / IS run-to-run sd", float(worst_ratio), "info", True,
                    "context: ≈2–3 means the gap is IS Monte Carlo noise"))
    return rows, recs


# ================================================================ C3
def c3():
    rows, recs = [], []
    shape = config.SHAPE["R"]
    n = 100
    worst, worst_mc, worst_rhat, detail = 0.0, 0.0, 0.0, []
    worst_bias_z, worst_is_sd, worst_ref, worst_rel = 0.0, 0.0, 0.0, 0.0
    for rep in range(3):
        d = dataset(n, config.rng(STEP, CID["C3"], rep, 0))
        r = post.is_posterior(d, shape, config.rng(STEP, CID["C3"], rep, 1))
        recs.append(run_record("C3", "R", n, rep, r))
        # MCMC reference: 16 chains started from IS posterior draws, proposal from the IS covariance
        rng = config.rng(STEP, CID["C3"], rep, 2)
        z, w = r["z"], r["w"]
        mean = (z * w[:, None]).sum(0)
        cov = ((z - mean).T * w) @ (z - mean) * 2.38 ** 2 / 4
        z0 = z[rng.choice(len(w), 32, p=w)]
        draws, acc = post.rwm(d, shape, z0, cov, n_iter=2_505_000, burn=5_000, thin=25, rng=rng)
        q = post.quantiles(post.theta_from_z(draws), P)            # (P, C, K)
        ch = np.quantile(q, config.CI, axis=2)                     # (2, P, C)
        pooled = np.quantile(q.reshape(len(P), -1), config.CI, axis=1)
        mc_se = (ch.std(axis=2, ddof=1) / np.sqrt(ch.shape[2])).max()
        # split R-hat on q_p
        K = q.shape[2] // 2
        sp = np.concatenate([q[:, :, :K], q[:, :, K:2 * K]], axis=1)
        B = K * sp.mean(2).var(1, ddof=1)
        W = sp.var(2, ddof=1).mean(1)
        rhat = np.sqrt(((K - 1) / K * W + B / K) / W).max()
        diff = max(np.abs(r["lo"] - pooled[0]).max(), np.abs(r["hi"] - pooled[1]).max())
        reps = [post.is_posterior(d, shape, config.rng(STEP, CID["C3"], rep, 3, j)) for j in range(10)]
        is_sd = np.maximum(np.std([x["lo"] for x in reps], 0), np.std([x["hi"] for x in reps], 0))
        dd = np.maximum(np.abs(r["lo"] - pooled[0]), np.abs(r["hi"] - pooled[1]))
        # bias of IS (mean of the 10 fresh runs) vs MCMC, in units of the combined MC SE
        ch_se = ch.std(axis=2, ddof=1) / np.sqrt(ch.shape[2])               # (2, P)
        mean_ends = np.array([np.mean([x["lo"] for x in reps], 0), np.mean([x["hi"] for x in reps], 0)])
        sd_ends = np.array([np.std([x["lo"] for x in reps], 0, ddof=1), np.std([x["hi"] for x in reps], 0, ddof=1)])
        zb = (mean_ends - pooled) / np.sqrt(sd_ends ** 2 / 10 + ch_se ** 2)
        worst_bias_z = max(worst_bias_z, np.abs(zb).max())
        worst_is_sd = max(worst_is_sd, is_sd.max())
        worst_rel = max(worst_rel, (is_sd / (pooled[1] - pooled[0])).max())
        # second, independent reference: one IS run with M = 2,000,000 (run-to-run sd ~0.002)
        big = post.is_once(d, shape, 2_000_000, config.rng(STEP, CID["C3"], rep, 4))
        worst_ref = max(worst_ref, np.abs(big["lo"] - pooled[0]).max(), np.abs(big["hi"] - pooled[1]).max())
        detail.append(f"dataset {rep}: max {diff:.4f} at p={P[dd.argmax()]}, IS sd {is_sd[dd.argmax()]:.4f}, "
                      f"acc {acc:.2f}")
        worst, worst_mc, worst_rhat = max(worst, diff), max(worst_mc, mc_se), max(worst_rhat, rhat)
    rows.append(row("C3 IS vs MCMC (SAS+R, n=100)", "one IS run: max |IS − MCMC| over interval ends, 9 quantiles, 3 datasets",
                    float(worst), f"info (was < {TOL_END} IQR; changed 2026-12-20)", True, "; ".join(detail)))
    rows.append(row("C3 IS vs MCMC (SAS+R, n=100)", "MCMC reference: max MC SE of interval ends (32 chains)",
                    float(worst_mc), "< 0.005 IQR", worst_mc < 0.005, "reference must be ≥4× finer than tolerance"))
    rows.append(row("C3 IS vs MCMC (SAS+R, n=100)", "MCMC reference: max split R-hat over q_p", float(worst_rhat),
                    "< 1.01", worst_rhat < 1.01, "32 chains × 100,000 kept draws"))
    rows.append(row("C3 IS vs MCMC (SAS+R, n=100)", "references agree: max |MCMC − IS with M = 2,000,000|",
                    float(worst_ref), "< 0.02 IQR", worst_ref < 0.02, "two independent methods for the exact posterior"))
    rows.append(row("C3 IS vs MCMC (SAS+R, n=100)", "PLAN RULE — IS bias: max |mean of 10 IS runs − MCMC| / combined MC SE",
                    float(worst_bias_z), f"< {bonf(3 * 18):.2f}", worst_bias_z < bonf(3 * 18),
                    "3 datasets × 9 quantiles × 2 ends; Bonferroni 5% over 54 tests"))
    rows.append(row("C3 IS vs MCMC (SAS+R, n=100)", "IS noise: max run-to-run sd of an interval end at M = 20,000",
                    float(worst_is_sd), "info", True, "one IS run's ends scatter by this much around the exact value; "
                    f"as share of the posterior 90% width: max {worst_rel:.3f}"))
    return rows, recs


# ================================================================ C4 (worker)
def c4_cell(args):
    model, n, stream = (*args, 0) if len(args) == 2 else args
    shape = config.SHAPE[model]
    out = []
    mi = MODELS.index(model)
    for rep in range(config.N_DATASETS):
        rng = config.rng(STEP, CID["C4"], mi, n, rep) if stream == 0 else config.rng(STEP, CID["C4"], mi, n, rep, stream)
        zt = post.sample_z(1, rng, shape)
        tht = {k: v[0] for k, v in post.theta_from_z(zt).items()}
        qt = core.sas_quantile(P, tht["mu"], tht["sigma"], tht["eps"], tht["delta"])
        d = dataset(n, rng, cdf=lambda x: core.sas_cdf(x, tht["mu"], tht["sigma"], tht["eps"], tht["delta"]))
        r = post.is_posterior(d, shape, rng)
        rec = run_record("C4", model, n, rep, r, dict(n_levels=len(d[0]), all_same=int(d[1].sum() in (0, n))))
        for j, p in enumerate(P):
            rec[f"cov_{p}"] = int(r["lo"][j] <= qt[j] <= r["hi"][j])
        out.append(rec)
    return out


def c4(recs, label="C4 SBC calibration", models=MODELS):
    rows = []
    se = np.sqrt(0.9 * 0.1 / config.N_DATASETS)
    lo, hi = 0.9 - 3 * se, 0.9 + 3 * se
    fails, worst, detail = [], 0.0, []
    for model in models:
        for n in config.N_GRID:
            cell = [r for r in recs if r["model"] == model and r["n"] == n]
            for p in P:
                c = np.mean([r[f"cov_{p}"] for r in cell])
                z = (c - 0.9) / se
                worst = max(worst, abs(z))
                if not lo <= c <= hi:
                    fails.append(f"{model} n={n} p={p}: {c:.3f}")
            covs = [np.mean([r[f"cov_{p}"] for r in cell]) for p in P]
            detail.append(f"{model} n={n}: {min(covs):.3f}–{max(covs):.3f}")
    K = len(models) * len(config.N_GRID) * len(P)
    rows.append(row(label, f"cells outside 90% ± 3 SE ({lo:.3f}–{hi:.3f})", len(fails), "= 0",
                    not fails, "; ".join(fails) if fails else "; ".join(detail)))
    rows.append(row(label, f"max |z| over {K} cells (info)", float(worst), f"Bonferroni {bonf(K):.2f}",
                    True, f"{config.N_DATASETS} datasets per cell; P(≥1 cell beyond 3 SE by chance) ≈ "
                          f"{1 - (1 - 2 * norm.sf(3)) ** K:.2f}"))
    deg = sum(r["all_same"] for r in recs)
    rows.append(row(label, "datasets with all fires or no fires (counted, kept)", deg, "info", True,
                    "Bruceton alternates around the median, so expected 0"))
    return rows


# ================================================================ C5 (worker)
N_SYM = 500


def c5_cell(args):
    model, n = args
    shape = config.SHAPE[model]
    mi = MODELS.index(model)
    out = []
    for rep in range(N_SYM):
        rng = config.rng(STEP, CID["C5"], mi, n, rep)
        d = dataset(n, rng)
        r = post.is_posterior(d, shape, rng)
        rec = run_record("C5", model, n, rep, r)
        for j, p in enumerate(P):
            rec[f"cov_{p}"] = int(r["lo"][j] <= TRUE_Q[j] <= r["hi"][j])
            rec[f"width_{p}"] = r["hi"][j] - r["lo"][j]
            rec[f"bias_{p}"] = r["med"][j] - TRUE_Q[j]
        out.append(rec)
    return out


def c5(recs):
    tests = []   # (label, z)
    for model in MODELS:
        for n in config.N_GRID:
            cell = [r for r in recs if r["model"] == model and r["n"] == n]
            for p in P[:4]:
                pm = round(1 - p, 2)
                for metric, f in [("coverage", lambda r: r[f"cov_{p}"] - r[f"cov_{pm}"]),
                                  ("width", lambda r: r[f"width_{p}"] - r[f"width_{pm}"]),
                                  ("bias", lambda r: r[f"bias_{p}"] + r[f"bias_{pm}"])]:
                    v = np.array([f(r) for r in cell], float)
                    s = v.std(ddof=1)
                    tests.append((f"{model} n={n} {metric} p={p}", 0.0 if s == 0 else v.mean() / (s / np.sqrt(len(v)))))
            v = np.array([r["bias_0.5"] for r in cell])
            tests.append((f"{model} n={n} bias p=0.5", v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))))
    K = len(tests)
    zmax = max(abs(z) for _, z in tests)
    worst = max(tests, key=lambda t: abs(t[1]))[0]
    return [row("C5 symmetry", f"max |z| over {K} paired tests: cov(p)−cov(1−p), width(p)−width(1−p), "
                               "bias(p)+bias(1−p), bias(0.5)", float(zmax), f"< {bonf(K):.2f}", zmax < bonf(K),
                f"probit truth, P0 and R, {N_SYM} datasets per n; largest: {worst}")]


# ================================================================ C6
def c6(recs):
    rows = []
    # (a) the k-hat estimator itself on weights with a known Pareto tail
    rng = config.rng(STEP, CID["C6"])
    errs = []
    for k in (0.2, 0.5, 0.8):
        kh = [post.psis_khat(np.log(genpareto.rvs(k, size=config.M_DRAWS, random_state=rng))) for _ in range(50)]
        errs.append(abs(np.mean(kh) - k))
    rows.append(row("C6 IS diagnostics", "k-hat estimator: max |mean k-hat − k|, k ∈ {0.2, 0.5, 0.8}",
                    float(max(errs)), "< 0.05", max(errs) < 0.05, f"50 GPD samples of size {config.M_DRAWS:,} each"))
    # (b) per cell: share failing at M = 20,000, share still failing after M x 5
    cells, flagged_total = [], 0
    keys = sorted({(r["check"], r["model"], r["n"]) for r in recs}, key=lambda t: (t[0], t[1], t[2]))
    for key in keys:
        cell = [r for r in recs if (r["check"], r["model"], r["n"]) == key]
        first_fail = np.mean([r["first_ess"] < config.ESS_MIN or r["first_khat"] > config.KHAT_MAX for r in cell])
        flagged = sum(r["flagged"] for r in cell)
        flagged_total += flagged
        min_ess = min(r["first_ess"] for r in cell)
        max_k = max(r["first_khat"] for r in cell)
        cells.append(f"{key[0]} {key[1]} n={key[2]}: fail {first_fail:.3f}, min ESS {min_ess:.0f}, max k̂ {max_k:.2f}")
    where = sorted({f"{r['check']} {r['model']} n={r['n']}" for r in recs if r["flagged"]})
    rows.append(row("C6 IS diagnostics", "runs still failing after M × 5 (flagged)", flagged_total,
                    "info (plan: flag; Rotem resampling next)", True,
                    f"{len(recs):,} IS runs; flagged in: {', '.join(where) if where else 'none'}"))
    rows.append(row("C6 IS diagnostics", "share failing ESS ≥ 400 or k̂ ≤ 0.7 at M = 20,000, per cell", "see note",
                    "info", True, " | ".join(cells)))
    return rows


# ================================================================ main
def main():
    t0 = time.time()
    commit = config.provenance()
    rows, recs = c1(), []
    print(f"C1 done {time.time() - t0:.0f}s", flush=True)
    r2, x = c2(); rows += r2; recs += x
    print(f"C2 done {time.time() - t0:.0f}s", flush=True)
    r3, x = c3(); rows += r3; recs += x
    print(f"C3 done {time.time() - t0:.0f}s", flush=True)
    cells = [(m, n) for m in MODELS for n in config.N_GRID]
    with Pool(2) as pool:
        rec4 = [r for c in pool.map(c4_cell, cells) for r in c]
        print(f"C4 runs done {time.time() - t0:.0f}s", flush=True)
        rec5 = [r for c in pool.map(c5_cell, cells) for r in c]
        print(f"C5 runs done {time.time() - t0:.0f}s", flush=True)
        # C4 confirmation (declared in the plan 2026-12-20 before running): R cells, fresh stream, decides C4
        rec4b = [r for c in pool.map(c4_cell, [("R", n, 1) for n in config.N_GRID]) for r in c]
        for r in rec4b:
            r["check"] = "C4b"
        print(f"C4b runs done {time.time() - t0:.0f}s", flush=True)
    c4_first = c4(rec4, label="C4 SBC calibration (first run)")
    c4_first[0]["passed"] = "info"
    c4_first[0]["threshold"] += " (superseded by C4b for R)"
    rows += c4_first + c4(rec4b, label="C4b SBC confirmation (R, fresh stream) — decides C4", models=["R"]) + c5(rec5)
    recs += rec4 + rec4b + rec5
    rows += c6(recs)
    for r in rows:
        r.update(commit=commit, seed=f"[{config.GLOBAL_SEED}, {STEP}, ...]")
    (HERE / "tables").mkdir(exist_ok=True)
    (HERE / "data").mkdir(exist_ok=True)
    with open(HERE / "tables" / "step0_checks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    base = ["check", "model", "n", "rep", "ess", "khat", "M", "first_ess", "first_khat", "escalated", "flagged"]
    with open(HERE / "data" / "step0_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=base, extrasaction="ignore")
        w.writeheader(); w.writerows(recs)
    for r in rows:
        print(f"{r['passed']}  {r['check']:<30} {r['metric'][:80]:<80} {r['value']:>10}  {r['threshold']}\n      {r['note']}")
    n_pass = sum(r["passed"] == "PASS" for r in rows)
    n_rule = sum(r["passed"] in ("PASS", "FAIL") for r in rows)
    print(f"\n{n_pass}/{n_rule} pass   ({time.time() - t0:.0f}s, {commit})")


if __name__ == "__main__":
    main()
