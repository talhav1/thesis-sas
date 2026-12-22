"""Step 4 runs — full prior set x 12 non-probit truths (Posterior_Study_Plan.md v2, Step 4). Runs only.

Writes one resumable shard per truth: data/step4/<truth>.csv.gz (44,000 runs = 11 priors x 4 n x 1,000).
A shard that already exists is skipped, so the job can stop and restart. Each shard records the git commit
and RUN_HASH, a hash of the code that makes runs (this file, post.py, config.py, prior_study/core.py) --
not of the analysis script, so changing step4_truths.py does not invalidate finished shards.

Setting (plan, "Common to Steps 3-4"): truth rescaled to median 0, IQR 1 (post.standard_truth); true quantiles
from the curve itself; Bruceton start 0, step 0.74; LS-Q prior m ~ N(0, 0.25^2), log IQR ~ N(0, 0.25^2);
IS with M x 5 escalation and the Step 3a resampling step; n in {20, 40, 60, 100}; 1,000 datasets per n.
Same datasets for every prior: the dataset stream depends on (truth, n, rep) only.

Random streams: datasets [GLOBAL_SEED, 4, 0, truth index, n, rep];
IS [GLOBAL_SEED, 4, 1, truth index, prior index, n, rep]  (indices = positions in config.TRUTHS4 / config.PRIORS).

Run:  python posterior_study/step4_run.py [truth ...]     (default: all 12, in plan order)
"""
import hashlib
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import config
import post
from step2_flex import data_hash

HERE = Path(__file__).resolve().parent
STEP = 4
SHARDS = HERE / "data" / "step4"
TRUTHS = list(config.TRUTHS4)
PRIORS = list(config.PRIORS)
P = config.P_LEVELS
CHUNK = 250                                   # datasets per task


def run_hash():
    h = hashlib.sha256()
    for f in [HERE / "step4_run.py", HERE / "post.py", HERE / "config.py", config.PRIOR_DIR / "core.py"]:
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:12]


def shard_path(truth):
    return SHARDS / f"{truth.replace('(', '_').replace(')', '').replace(',', '-')}.csv.gz"


def truth_std(truth):
    F, Q, _, _ = post.standard_truth(*config.TRUTHS4[truth])
    return F, Q


def run_task(args):
    truth, n, reps = args
    ti = TRUTHS.index(truth)
    F, Q = truth_std(truth)
    cdf = post.lattice_cdf(F, config.X1, config.STEP_D)
    q_true = Q(P)
    out = []
    for rep in reps:
        d = post.summarize(*post.bruceton(n, cdf, config.X1, config.STEP_D, config.rng(STEP, 0, ti, n, rep)))
        h = data_hash(d)
        for pi, prior in enumerate(PRIORS):
            r = post.is_posterior(d, config.PRIORS[prior], config.rng(STEP, 1, ti, pi, n, rep), resample_step=True)
            pct = post.truth_percentile(r, q_true)
            rec = dict(truth=truth, prior=prior, n=n, rep=rep, n_levels=len(d[0]), fires=int(d[1].sum()),
                       data_hash=h, all_same=int(d[1].sum() in (0, n)), status=r["status"], rounds=r["rounds"],
                       ess=r["ess"], khat=r["khat"], M=r["M"], first_ess=r["first_ess"], first_khat=r["first_khat"],
                       escalated=int(r["escalated"]), flagged=int(r["flagged"]))
            for j, p in enumerate(P):
                rec.update({f"lo_{p}": r["lo"][j], f"med_{p}": r["med"][j], f"hi_{p}": r["hi"][j],
                            f"prior_lo_{p}": r["prior_lo"][j], f"prior_hi_{p}": r["prior_hi"][j], f"pct_{p}": pct[j]})
            out.append(rec)
    return out


def main(truths):
    SHARDS.mkdir(parents=True, exist_ok=True)
    stamp = f"{config.provenance().split(' ')[0]} run:{run_hash()}"
    tasks_per = [(n, list(range(i, min(i + CHUNK, config.N_DATASETS))))
                 for n in config.N_GRID for i in range(0, config.N_DATASETS, CHUNK)]
    t0 = time.time()
    with Pool(4) as pool:
        for truth in truths:
            path = shard_path(truth)
            if path.exists():
                print(f"skip {truth}: {path.name} exists", flush=True)
                continue
            t1 = time.time()
            recs = [r for c in pool.map(run_task, [(truth, n, reps) for n, reps in tasks_per]) for r in c]
            df = pd.DataFrame(recs)
            df["commit"] = stamp
            tmp = path.with_suffix(".tmp")
            df.to_csv(tmp, index=False, float_format="%.7g", compression="gzip")
            tmp.rename(path)                                  # a shard appears only when complete
            st = df.status.value_counts().to_dict()
            print(f"{truth}: {len(df):,} runs, {time.time() - t1:.0f}s, {st}, escalated {int(df.escalated.sum())}, "
                  f"min ESS {df.ess.min():.0f}, max k̂ {df.khat.max():.2f}  [{stamp}]", flush=True)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    args = sys.argv[1:] or TRUTHS
    bad = [a for a in args if a not in TRUTHS]
    assert not bad, f"unknown truths {bad}; choose from {TRUTHS}"
    main(args)
