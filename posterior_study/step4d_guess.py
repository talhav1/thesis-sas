"""Step 4d — wrong first guess: analysis (NEXT.md, Step 4d).

Question: does the rule "central 50% = trust" (Step 4b) survive when the first guess of the median or the IQR is wrong?

Reads the shards of step4d_run.py. 1 sd off = guess wrong by 0.25 (IQRs, or log IQR); 2 sd off = 0.5.
Reading (1 sd): the rule fails if any central 50% tail cell (p = 0.05, 0.95) has coverage below
0.90 - z SE(0.90), z = one-sided Bonferroni 5% over the 160 cells (3.42), i.e. 0.868. 2 sd: descriptive.
Class per tail: tables/step4b_cells.csv; probit counts as central 50% in both tails.
Baseline (right guesses): committed metrics (probit: Step 2 for R, Step 3 for R-wide-S; others: Step 4).
Also recomputes, from committed tables only, the numbers NEXT.md adds to the Step 4 and 4b notes.

Run:  python posterior_study/step4d_guess.py      (after step4d_run.py)
  -> tables/step4d_table.csv, step4d_metrics_full.csv, step4d_summary.csv, step4d_checks.csv, figs/step4d_guess.png
"""
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

import config
import step2_flex
import step3_priors
from step1_baseline import P_MAIN, bonf
from step4_truths import SUFFIX, metrics, z_of
from step4b_tail_class import BAND, CLASSES
from step4c_common import P, accounting, chk as chk4c, finish, pm, status_note
from step4d_run import PRIORS_D, SHIFTS, TRUTHS_D, run_hash, run_task, shard_path, truth_curve

HERE = Path(__file__).resolve().parent
T = HERE / "tables"
KEY = ["truth", "prior", "n", "p"]
RUN = ["truth", "shift", "prior", "n"]
SYM = ["Probit", "Logistic"]
TRUTH_COLORS = dict(zip(TRUTHS_D, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
C50 = CLASSES[0]


def chk(*a, **k):
    return dict(chk4c(*a, **k), step="4d")


def load(shifts):
    return pd.concat([pd.read_csv(shard_path(t, s)) for s in shifts for t in TRUTHS_D], ignore_index=True)


def per_run(df):
    """One row per (run, p), with the columns step4_truths.metrics needs."""
    qt = {t: truth_curve(t)[1] for t in TRUTHS_D}
    parts = []
    for j, p in enumerate(P):
        s = SUFFIX[p]
        q = df.truth.map({t: float(v[j]) for t, v in qt.items()}).to_numpy()
        lo, med, hi = (df[f"{k}_{s}"].to_numpy() for k in ("lo", "med", "hi"))
        pw = (df[f"prior_hi_{s}"] - df[f"prior_lo_{s}"]).to_numpy()
        parts.append(df[RUN + ["rep"]].assign(
            p=p, q_true=q, coverage=((lo <= q) & (q <= hi)).astype(float), width=hi - lo, bias=med - q,
            shrinkage=(hi - lo) / pw, miss_low=(q < lo).astype(float), miss_high=(q > hi).astype(float),
            truth_pct=df[f"pct_{s}"].to_numpy(), prior_width=pw, sq_err=(med - q) ** 2))
    return pd.concat(parts, ignore_index=True)


def baseline():
    """Committed metrics with right guesses, for the 4 truths and 2 priors."""
    s2 = pd.read_csv(T / "step2_metrics_full.csv").assign(prior="R", truth="Probit")
    s3 = pd.read_csv(T / "step3_metrics_full.csv").assign(truth="Probit")
    s4 = pd.read_csv(T / "step4_metrics_full.csv")
    return pd.concat([s2, s3[s3.prior == "R-wide-S"], s4[s4.truth.isin(TRUTHS_D) & s4.prior.isin(PRIORS_D)]],
                     ignore_index=True)


def tail_classes():
    c = pd.read_csv(T / "step4b_cells.csv")
    out = {(r.truth, r.prior, r.p): r.tail_class for r in c.itertuples()}
    out.update({("Probit", k, p): C50 for k in PRIORS_D for p in (0.05, 0.95)})
    return out


# ---------------------------------------------------------------- checks
def d1_probit():
    """The 2,000 probit zero-shift runs again, kept in full precision (Steps 2-3 tables store full doubles)."""
    tasks = [("Probit", "zero", k, 100, range(i, i + 125)) for k in PRIORS_D for i in range(0, config.N_DATASETS, 125)]
    with Pool(4) as pool:
        return pd.DataFrame([r for c in pool.map(run_task, tasks, chunksize=1) for r in c])


def d1_original():
    """The same 2,000 runs made by the Step 2 and Step 3 scripts themselves, in this environment."""
    with Pool(2) as pool:
        a, b = pool.apply_async(step2_flex.run_cell, (100,)), pool.apply_async(step3_priors.run_cell, (("R-wide-S", 100),))
        return pd.concat([pd.DataFrame(a.get()).assign(prior="R"), pd.DataFrame(b.get())], ignore_index=True)


def d1_compare(new, base, digits):
    """Values that differ after rounding to `digits` significant digits; number compared; max relative difference."""
    a, b = new.set_index(KEY).sort_index(), base[base.n == 100].set_index(KEY).sort_index()
    b = b.loc[b.index.isin(a.index)]
    assert a.index.equals(b.index)
    cols = [c for c in a if c in b and c != "N" and pd.api.types.is_numeric_dtype(a[c])]
    A, B = a[cols].to_numpy(float), b[cols].to_numpy(float)
    r = np.vectorize(lambda v: float(f"{v:.{digits}g}"))
    return int((r(A) != r(B)).sum()), A.size, float(np.max(np.abs(A - B) / np.maximum(np.abs(B), 1e-12)))


def mirror_tests(long):
    """Paired per dataset: metric(p | median low) vs metric(1-p | median high); metric(p) vs metric(1-p) under a wrong IQR."""
    L = long[long.truth.isin(SYM)].set_index(["shift", "p", "truth", "prior", "n", "rep"]).sort_index()
    pairs = [("median-0.5", "median+0.5", p) for p in P] + [("median-0.25", "median+0.25", p) for p in P] + \
            [(s, s, p) for s in SHIFTS if s.startswith("iqr") for p in P[:5]]
    tests = []
    for s, s2, p in pairs:
        a, b = L.loc[(s, p)], L.loc[(s2, round(1 - p, 2))]
        assert a.index.equals(b.index)
        diffs = dict(coverage=a.coverage - b.coverage, width=a.width - b.width, bias=a.bias + b.bias)
        if s == s2 and p == 0.5:                       # its own mirror: only the bias can be tested
            diffs = dict(bias=a.bias)
        for name, v in diffs.items():
            z = z_of(v.to_numpy(), ["truth", "prior", "n"], a.reset_index()[["truth", "prior", "n"]])
            tests += [(f"{k[0]} {k[1]} n={k[2]} {s} {name} p={p:g}", v_) for k, v_ in z.items()]
    return tests


def checks(df, d1, d1_full, d1_orig, long, base):
    rows = []
    rest = metrics(per_run(d1[d1.truth != "Probit"]))
    bad, k, rel = d1_compare(rest, base, 6)
    rows.append(chk("D1 zero shift = Step 4", "values differing from the committed table at its stored 6 digits", bad,
                    "= 0", bad == 0, f"{k:,} values (3 truths × 2 priors × 9 p, n = 100); max relative difference {rel:.1e}"))
    _, k, rel = d1_compare(metrics(per_run(d1_full)), base, 15)
    rows.append(chk("D1 zero shift = Steps 2-3", "max relative difference from the committed tables (stored as full doubles)",
                    rel, "< 1e-9", rel < 1e-9, f"{k:,} values (probit × 2 priors × 9 p, n = 100); not bit-identical: see next row"))
    cols = [f"{q}_{p}" for q in ("lo", "med", "hi", "prior_lo", "prior_hi", "pct") for p in P] + ["ess", "khat"]
    x, y = (f.set_index(["prior", "rep"]).sort_index()[cols] for f in (d1_full, d1_orig))
    bad = int((x.to_numpy() != y.to_numpy()).sum())
    rows.append(chk("D1 same bits as Steps 2-3 code", "values differing (exact comparison) from the Step 2 / 3 scripts rerun here",
                    bad, "= 0", bad == 0 and x.index.equals(y.index) and len(x) == 2000,
                    f"{x.size:,} values; so the tiny difference above is the numpy / scipy build, not the code"))
    allr = pd.concat([df, d1])
    h = allr.groupby(["truth", "shift", "n", "rep"]).agg(nh=("data_hash", "nunique"), k=("prior", "nunique"))
    bad = int(((h.nh != 1) | (h.k != 2)).sum())
    rows.append(chk("D2 paired data", "(truth, shift, n, rep) without one dataset hash shared by both priors", bad, "= 0",
                    bad == 0 and len(h) == 132_000, f"{len(h):,} datasets, regenerated separately for each prior"))
    fl, bad = accounting(allr, RUN, config.N_DATASETS, 4 * 2 * 4 * 8 + 8)
    rows.append(chk("D3 flagged runs", "runs still failing after M × 5 and resampling", fl, "= 0", fl == 0,
                    status_note(allr)))
    rows.append(chk("D3 run accounting", "cells where plain + resampled + flagged ≠ 1,000", bad, "= 0", bad == 0,
                    f"{allr.groupby(RUN).ngroups} cells"))
    tests = mirror_tests(long)
    K, worst = len(tests), max(tests, key=lambda t: abs(t[1]))
    rows.append(chk("D4 mirror", f"max |z| over {K} paired tests (coverage, width, bias)", float(abs(worst[1])),
                    f"< {bonf(K):.2f}", abs(worst[1]) < bonf(K), f"largest: {worst[0]}"))
    st = pd.concat([df, d1]).commit.unique()
    rows.append(chk("Run code", "all shards from the present run code", len(st), "= 1",
                    len(st) == 1 and st[0].endswith(f"run:{run_hash()}"), "; ".join(st)))
    u = allr[allr.prior == "R"]
    deg = u[u.all_same == 1].groupby(["truth", "shift", "n"]).size()
    rows.append(chk("Degenerate data", "datasets with all fires or no fires (counted, kept)", int(deg.sum()), "info", "info",
                    "; ".join(f"{' '.join(map(str, k))}: {v}" for k, v in deg.items()) or f"none in {len(u):,} datasets"))
    return rows


def note_numbers():
    """The recomputed numbers for the Step 4 / 4b notes (n = 100, P0 left out). Compared with NEXT.md."""
    f = pd.read_csv(T / "step4_metrics_full.csv")
    f = f[(f.n == 100) & (f.prior != "P0")].assign(under=lambda d: d.coverage < BAND)
    c = pd.read_csv(T / "step4b_cells.csv")
    c = c[(c.n == 100) & (c.tail_class == C50)]
    far = pd.concat([c[c.p == a][["truth", "prior"]].merge(f[f.p == b], on=["truth", "prior"])
                     for a, b in ((0.05, 0.01), (0.95, 0.99))])
    m = {p: f[f.p == p] for p in P_MAIN}
    low = {p: m[p][m[p].under] for p in m}
    got = [len(m[0.5]), len(low[0.5]), int((low[0.5].cls == "outside").sum()), len(low[0.05]), len(low[0.95]),
           int((low[0.05].bias < 0).sum()), int((low[0.95].bias < 0).sum()), len(far), int(far.under.sum()),
           round(float(far.coverage.min()), 2)]
    want = [120, 40, 40, 62, 50, 56, 42, 78, 3, 0.82]
    return [chk("Note numbers", "Step 4 / 4b numbers recomputed that differ from NEXT.md",
                sum(a != b for a, b in zip(got, want)), "= 0", got == want, f"recomputed: {got}")]


# ---------------------------------------------------------------- reading
def summary(full, limit):
    rows = []
    for sd in (1, 2):
        for kind in ("median", "iqr"):
            for group, sel in (("central 50% tails", full.tail_class == C50), ("central 90% / outside tails",
                               full.tail_class.isin(CLASSES[1:])), ("p = 0.5", full.p == 0.5)):
                for n in config.N_GRID:
                    g = full[sel & (full.sd_off == sd) & (full.kind == kind) & (full.n == n)]
                    w = g.loc[g.coverage.idxmin()]
                    rows.append(dict(sd_off=sd, kind=kind, group=group, n=n, cells=len(g),
                                     median_coverage=g.coverage.median(), min_coverage=w.coverage,
                                     min_coverage_se=w.coverage_se, worst_cell=f"{w.truth} {w.prior} p={w.p:g} {w['shift']}",
                                     below_limit=int((g.coverage < limit).sum()),
                                     median_baseline=g.coverage_base.median(), min_baseline=g.coverage_base.min()))
    return pd.DataFrame(rows)


def figure(full, limit, commit):
    names = {0.05: "q₀.₀₅", 0.5: "q₀.₅", 0.95: "q₀.₉₅"}
    fig, axes = plt.subplots(4, 3, figsize=(12.5, 13.5), sharey=True, sharex=True)
    for r, (kind, n) in enumerate([("median", 20), ("median", 100), ("iqr", 20), ("iqr", 100)]):
        for c, p in enumerate(P_MAIN):
            ax = axes[r, c]
            ax.axhline(0.9, color="#6b6b6b", lw=1, ls="--")
            ax.axhline(limit, color="#6b6b6b", lw=1, ls=":")
            for t in TRUTHS_D:
                for k in PRIORS_D:
                    g = full[(full.kind == kind) & (full.n == n) & (full.p == p) & (full.truth == t) & (full.prior == k)]
                    x = np.r_[g.sd_signed, 0]
                    y = np.r_[g.coverage, g.coverage_base.iloc[0]]
                    se = np.r_[g.coverage_se, g.coverage_se_base.iloc[0]]
                    o = np.argsort(x)
                    inside = p == 0.5 or g.tail_class.iloc[0] == C50
                    ax.errorbar(x[o], y[o], yerr=2 * se[o], color=TRUTH_COLORS[t], lw=2 if inside else 1.1, elinewidth=1,
                                ls="-" if k == "R" else (0, (4, 2)), marker="o", ms=6, mfc=TRUTH_COLORS[t] if inside else "white",
                                alpha=1 if inside else 0.75)
            what = "median guess" if kind == "median" else "IQR guess"
            ax.set_title(f"{names[p]}, wrong {what}, n = {n}", fontsize=10, loc="left")
            ax.set_xticks([-2, -1, 0, 1, 2])
            ax.tick_params(labelbottom=True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        axes[r, 0].set_ylabel("coverage of the 90% interval")
    for ax in axes[1]:
        ax.set_xlabel("median guess, prior sds too low (−) / high (+); 1 sd = 0.25 IQR", fontsize=8.5)
    for ax in axes[3]:
        ax.set_xlabel("IQR guess, prior sds too small (−) / large (+); 1 sd = ×1.28", fontsize=8.5)
    L = plt.Line2D
    h = [L([], [], color=TRUTH_COLORS[t], lw=2, marker="o", label=t) for t in TRUTHS_D] + \
        [L([], [], color="#4a4a4a", lw=2, label="prior R"), L([], [], color="#4a4a4a", lw=2, ls=(0, (4, 2)), label="prior R-wide-S"),
         L([], [], color="#4a4a4a", marker="o", ls="", label="central 50% tail (or p = 0.5)"),
         L([], [], color="#4a4a4a", marker="o", mfc="white", ls="", label="other tail class"),
         L([], [], color="#6b6b6b", lw=1, ls="--", label="0.90"),
         L([], [], color="#6b6b6b", lw=1, ls=":", label=f"1-sd limit {limit:.3f}")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.01, 0.972), ncol=5, frameon=False, fontsize=9)
    finish(fig, "Step 4d — coverage when the first guess of the median or the IQR is wrong; bars ±2 MC SE; 0 = committed runs",
           HERE / "figs" / "step4d_guess.png", commit, plt, top=0.94)


def main():
    commit = config.provenance()
    df, d1 = load(SHIFTS), load(["zero"])
    base = baseline()
    long = per_run(df)
    full = pd.concat([metrics(g).assign(shift=s) for s, g in long.groupby("shift", sort=False)], ignore_index=True)
    crows = checks(df, d1, d1_probit(), d1_original(), long, base) + note_numbers()
    pd.DataFrame(crows).assign(commit=commit).to_csv(T / "step4d_checks.csv", index=False)
    for r in crows:
        print(f"{r['passed']:<5} {r['check']:<26} {r['metric'][:80]:<80} {r['value']} ({r['threshold']})\n      {r['note'][:900]}")

    full["kind"] = full["shift"].map({k: v[0] for k, v in SHIFTS.items()})
    full["sd_signed"] = full["shift"].map({k: v[1] / config.LS_SD for k, v in SHIFTS.items()})
    full["sd_off"] = full.sd_signed.abs().astype(int)
    cl = tail_classes()
    full["tail_class"] = [cl.get(k, "") for k in zip(full.truth, full.prior, full.p)]
    b = base[KEY + [f"{k}{e}" for k in ("coverage", "width", "bias") for e in ("", "_se")]]
    full = full.merge(b, on=KEY, how="left", suffixes=("", "_base"), validate="many_to_one")
    assert full.coverage_base.notna().all()
    main1 = full[(full.tail_class == C50) & (full.sd_off == 1)]
    limit = 0.9 - norm.ppf(1 - 0.05 / len(main1)) * np.sqrt(0.09 / config.N_DATASETS)
    print(f"\ncentral 50% tail cells at 1 sd: {len(main1)}; limit {limit:.4f}; below it: {(main1.coverage < limit).sum()}")
    s = summary(full, limit)
    stamp = "; ".join(df.commit.unique())
    full.assign(commit=commit, runs=stamp).to_csv(T / "step4d_metrics_full.csv", index=False, float_format="%.6g")
    s.assign(limit=limit, commit=commit).to_csv(T / "step4d_summary.csv", index=False, float_format="%.6g")
    pd.DataFrame([dict(truth=r.truth, prior=r.prior, shift=r.shift, sd_off=r.sd_off, n=r.n, p=r.p, tail_class=r.tail_class,
                       **{k: pm(getattr(r, k), getattr(r, k + "_se")) for k in ("coverage", "width", "bias", "shrinkage")},
                       coverage_right_guess=pm(r.coverage_base, r.coverage_se_base),
                       below_limit=int(r.coverage < limit) if r.tail_class == C50 and r.sd_off == 1 else "", commit=commit)
                  for r in full[full.p.isin(P_MAIN)].itertuples()]).to_csv(T / "step4d_table.csv", index=False)
    figure(full, limit, commit)
    pd.set_option("display.width", 250)
    print(s.round(3).to_string(index=False))
    print(main1[main1.coverage < limit].sort_values("coverage")[
        ["truth", "prior", "n", "p", "shift", "coverage", "coverage_se", "coverage_base", "bias", "width"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
