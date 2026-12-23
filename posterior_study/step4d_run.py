"""Step 4d runs — wrong first guess of the median or the IQR (NEXT.md, Step 4d). Runs only.

One guess at a time is wrong, and the prior and the design both use it:
  median guess g = -0.5, -0.25, 0.25, 0.5 IQR:  prior m ~ N(g, 0.25^2), Bruceton start x1 = g
  IQR guess k = exp(-0.5, -0.25, 0.25, 0.5):    prior log IQR ~ N(log k, 0.25^2), step d = k x STEP_D
Everything else as Step 4. The truth keeps median 0 and IQR 1, so all results stay in units of the true IQR.
4 truths x 2 priors x 4 n x 1,000 datasets x 8 shifts = 256,000 runs, plus 8,000 runs for check D1 (zero shift,
n = 100, original random streams).

One resumable shard per (truth, shift): data/step4d/<truth>__<shift>.csv.gz. A shard is reused only if it was made
by the same run code (RUN_HASH); otherwise it is run again.

Random streams: datasets = the original ones at every shift: [GLOBAL_SEED, 1, 0, n, rep] for probit,
[GLOBAL_SEED, 4, 0, truth index, n, rep] for the others (index in config.TRUTHS4).
IS [GLOBAL_SEED, 44, truth, shift, prior, n, rep] (positions in TRUTHS_D, SHIFTS, PRIORS_D).
D1 uses the original IS streams (Step 2 for probit x R, Step 3 for probit x R-wide-S, Step 4 for the others).

Run:  python posterior_study/step4d_run.py
"""
import hashlib
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import config
import post
from step1_baseline import TRUE_CDF, TRUE_Q
from step4_run import PRIORS, TRUTHS, truth_std
from step4c_common import P, run_record

HERE = Path(__file__).resolve().parent
STEP = 44
SHARDS = HERE / "data" / "step4d"
TRUTHS_D = ["Probit", "Logistic", "Beta(2,5)", "Gamma(2)"]
PRIORS_D = ["R", "R-wide-S"]
# name -> (kind, size); size in true IQRs (median) or on the log scale (IQR). Prior sd = 0.25 for both.
SHIFTS = {f"{kind}{s:+g}": (kind, s) for kind in ("median", "iqr") for s in (-0.5, -0.25, 0.25, 0.5)}
CHUNK = 125                                   # datasets per task


def run_hash():
    h = hashlib.sha256()
    for f in [HERE / x for x in ("step4d_run.py", "step4c_common.py", "step4_run.py", "step1_baseline.py",
                                 "step2_flex.py", "post.py", "config.py")] + [config.PRIOR_DIR / "core.py"]:
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:12]


def shard_path(truth, shift):
    return SHARDS / f"{truth.replace('(', '_').replace(')', '').replace(',', '-')}__{shift}.csv.gz"


def truth_curve(truth):
    """CDF and the 9 true quantiles, median 0 and IQR 1."""
    if truth == "Probit":
        return TRUE_CDF, TRUE_Q
    F, Q = truth_std(truth)
    return F, Q(P)


def guess(shift):
    """Median guess g and log IQR guess of a shift ('zero' = both right)."""
    kind, s = ("median", 0.0) if shift == "zero" else SHIFTS[shift]
    return (s, 0.0) if kind == "median" else (0.0, s)


def data_rng(truth, n, rep):
    return config.rng(1, 0, n, rep) if truth == "Probit" else config.rng(4, 0, TRUTHS.index(truth), n, rep)


def is_rng(truth, shift, prior, n, rep):
    if shift != "zero":
        return config.rng(STEP, TRUTHS_D.index(truth), list(SHIFTS).index(shift), PRIORS_D.index(prior), n, rep)
    if truth != "Probit":
        return config.rng(4, 1, TRUTHS.index(truth), PRIORS.index(prior), n, rep)
    return config.rng(2, 1, n, rep) if prior == "R" else config.rng(3, 1, PRIORS.index(prior), n, rep)


def run_task(args):
    truth, shift, prior, n, reps = args
    F, q_true = truth_curve(truth)
    g, logk = guess(shift)
    d = np.exp(logk) * config.STEP_D
    cdf = F if shift == "zero" and truth == "Probit" else post.lattice_cdf(F, g, d)
    shape = dict(config.PRIORS[prior], m0=g, l0=logk)
    return [run_record(post.summarize(*post.bruceton(n, cdf, g, d, data_rng(truth, n, rep))), shape,
                       is_rng(truth, shift, prior, n, rep), q_true, truth=truth, shift=shift, prior=prior, n=n, rep=rep)
            for rep in reps]


def main():
    SHARDS.mkdir(parents=True, exist_ok=True)
    rh = run_hash()
    stamp = f"{config.provenance().split(' ')[0]} run:{rh}"
    t0 = time.time()
    with Pool(4) as pool:
        for shift in ["zero"] + list(SHIFTS):
            for truth in TRUTHS_D:
                path = shard_path(truth, shift)
                if path.exists() and pd.read_csv(path, usecols=["commit"], nrows=1).commit[0].endswith(f"run:{rh}"):
                    print(f"skip {path.name}: done with this code", flush=True)
                    continue
                t1 = time.time()
                tasks = [(truth, shift, k, n, range(i, i + CHUNK)) for n in ([100] if shift == "zero" else config.N_GRID)
                         for k in PRIORS_D for i in range(0, config.N_DATASETS, CHUNK)]
                df = pd.DataFrame([r for c in pool.map(run_task, tasks, chunksize=1) for r in c])
                df["commit"] = stamp
                tmp = path.with_suffix(".tmp")
                df.to_csv(tmp, index=False, float_format="%.7g", compression="gzip")
                tmp.rename(path)                              # a shard appears only when complete
                print(f"{path.name}: {len(df):,} runs, {time.time() - t1:.0f}s, {df.status.value_counts().to_dict()}, "
                      f"escalated {int(df.escalated.sum())}, all-same data {int(df.all_same.sum())}  [{stamp}]", flush=True)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
