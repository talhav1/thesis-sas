"""Step 4c C — where the C1 failure comes from (diagnosis of a failing check, no new kind of run).

C1 fails in the 'any round' group and passes in the 'needed round 2-3' group. This script regenerates the same
first 100 replicates per dataset (same streams) and splits them by the round they stopped at and, for round 1,
by ESS. Per split: z against the stored MCMC reference, and the interval width relative to MCMC.
A split is a subset of the C1 replicates, so nothing here replaces the C1 verdict.

Run:  python posterior_study/step4c_c_diagnose.py     (after step4c_c_rounds.py; about 1 min)
  -> data/step4c_c_replicates.csv.gz, tables/step4c_c_diagnosis.csv
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

import config
from step1_baseline import bonf, mean_se
from step3a_resample import STATS
from step4c_common import HERE, P
from step4c_c_rounds import MCMC, N_REP, replicate_block


def main():
    commit = config.provenance()
    cmp = pd.read_csv(MCMC)
    ids = list(dict.fromkeys(zip(cmp.offset, cmp.rep)))
    tasks = [(k, rep, range(i, i + 25)) for k, rep in ids for i in range(0, N_REP, 25)]
    with Pool(4) as pool:
        out = pool.map(replicate_block, tasks, chunksize=1)
    reps = pd.DataFrame([dict(offset=t[0], rep=t[1], **{k: r[k] for k in ("j", "rounds", "ok", "start_ess", "ess", "khat")},
                              **{f"{s}_{p}": r["stats"][i, j] for i, s in enumerate(STATS) for j, p in enumerate(P)})
                         for t, block in zip(tasks, out) for r in block])
    reps.assign(commit=commit).to_csv(HERE / "data" / "step4c_c_replicates.csv.gz", index=False, float_format="%.8g")
    cols = [f"{s}_{p}" for s in STATS for p in P]
    m = cmp[cmp.group == "any"].copy()
    m["col"] = m.stat + "_" + m.p.astype(str)
    # the regenerated replicates must give back the stored comparison
    back = reps[reps.ok].groupby(["offset", "rep"])[cols].mean()
    print("max |regenerated − stored 'any' mean|:",
          max(abs(back.loc[(r.offset, r.rep), r.col] - r.resampled) for r in m.itertuples()))
    r1 = reps.rounds == 1
    splits = {"all, any round": reps.ok, "stopped at round 1": reps.ok & r1,
              "  round 1, ESS 400-1,000": reps.ok & r1 & (reps.ess < 1000),
              "  round 1, ESS 1,000-4,000": reps.ok & r1 & reps.ess.between(1000, 4000, inclusive="left"),
              "  round 1, ESS 4,000+": reps.ok & r1 & (reps.ess >= 4000),
              "stopped at round 2-3": reps.ok & ~r1}
    rows = []
    for name, sel in splits.items():
        zs, diffs, ratio = [], [], []
        for k, rep in ids:
            x = reps[sel & (reps.offset == k) & (reps.rep == rep)]
            ref = m[(m.offset == k) & (m.rep == rep)].set_index("col").loc[cols]
            w_ref = ref.mcmc.to_numpy()[18:] - ref.mcmc.to_numpy()[:9]
            if len(x):
                ratio += list(((x[cols[18:]].to_numpy() - x[cols[:9]].to_numpy()) / w_ref).mean(1))
            if len(x) >= 20:                       # too few replicates give an unreliable SE
                d = x[cols].mean().to_numpy() - ref.mcmc.to_numpy()
                se = np.sqrt(x[cols].var(ddof=1).to_numpy() / len(x) + ref.mcmc_se.to_numpy() ** 2)
                zs += list(np.abs(d / se)); diffs += list(np.abs(d))
        wr, wse = mean_se(ratio)
        rows.append(dict(split=name.strip(), replicates=int(sel.sum()), datasets_tested=len(zs) // 27,
                         max_abs_z=max(zs) if zs else np.nan, share_z_above_2=np.mean(np.array(zs) > 2) if zs else np.nan,
                         bonferroni_limit_540=bonf(540), max_abs_diff=max(diffs) if diffs else np.nan,
                         width_vs_mcmc=wr, width_vs_mcmc_se=wse, commit=commit))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "tables" / "step4c_c_diagnosis.csv", index=False, float_format="%.4g")
    print(t.drop(columns="commit").round(4).to_string(index=False))
    print("flagged among the first 100 per dataset:", int((~reps.ok).sum()))


if __name__ == "__main__":
    main()
