"""Configuration for the posterior study (Posterior_Study_Plan.md v1).

Every number is stated in the plan or taken from the prior study's config.
"""
import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR_DIR = HERE.parent / "prior_study"
sys.path.insert(0, str(PRIOR_DIR))
import core  # noqa: E402  (prior_study/core.py: SAS math)

_spec = importlib.util.spec_from_file_location("prior_config", PRIOR_DIR / "config.py")
prior_config = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prior_config)

# ---------------------------------------------------------------- seeds
GLOBAL_SEED = 20261220


def rng(step, *keys):
    """One global seed + per-step offset + keys: default_rng([GLOBAL_SEED, step, *keys])."""
    return np.random.default_rng([GLOBAL_SEED, step, *[int(k) for k in keys]])


# ---------------------------------------------------------------- truth (Step 1-2): probit, median 0, IQR 1
TRUTH = dict(mu=0.0, sigma=prior_config.SIGMA0, eps=0.0, delta=1.0)   # sigma0 = 1/(2z) ~ 0.741

# ---------------------------------------------------------------- D1 design: Bruceton
X1 = 0.0                       # start at the true median
STEP_D = prior_config.SIGMA0   # d = 0.74 IQR (= sigma of the probit curve with IQR 1)

# ---------------------------------------------------------------- D2 location-scale prior: LS-Q centred on the truth
LS_M0, LS_LOGIQR0 = 0.0, 0.0
LS_SD = 0.25                   # sd of m and of log IQR

# ---------------------------------------------------------------- shape priors
SHAPE = {
    "P0": None,                # point mass at probit (T0, S = 0)
    "R": prior_config.R,       # log(T-2) ~ N(-0.886, 0.806^2), atanh S ~ N(0, 0.280^2)
}

# ---------------------------------------------------------------- Steps 3-4 prior set (11), plan v2 order
# Prior study Step 5 (prior_config.PRIOR_SET) + P0 + R-wide-S = R with the S sd x 2.5 (Prior Plan 7.2 #6, E7).
# Kept apart from SHAPE, which Steps 0-3a iterate over.
PRIORS = {
    "P0": None,
    "R": prior_config.R,
    "R-wide-S": dict(prior_config.R, sS=2.5 * prior_config.R_C),
    **{k: prior_config.PRIOR_SET[k] for k in
       ("P-C-P", "P-C-H", "P-C-L", "P-R-H", "P-R-L", "P-D-P", "P-Sym", "P-Dir")},
}

# ---------------------------------------------------------------- D3 quantiles, D4 grid
P_LEVELS = np.array([0.01, 0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95, 0.99])
N_GRID = [20, 40, 60, 100]
N_DATASETS = 1000

# ---------------------------------------------------------------- posterior computation
M_DRAWS = 20_000               # fresh prior draws per dataset
M_ESCALATE = 5                 # M x 5 if a diagnostic fails
ESS_MIN = 400
KHAT_MAX = 0.7
CI = (0.05, 0.95)              # central 90% interval

# ---------------------------------------------------------------- Step 3a resampling step (plan v2, Steps 3-4)
# Used only after plain IS fails at M x 5. Proposal g = 0.9 N(mean, 2 cov) + 0.1 prior, fitted to the
# weighted draws in z = (log(T-2), atanh S, m, log IQR); M fresh draws; at most 3 rounds, then flag.
RS_PRIOR_SHARE = 0.1
RS_COV_SCALE = 2.0
RS_MAX_ROUNDS = 3
RS_RIDGE = 1e-6                # numerical guard only: + 1e-6 x prior variance on the fitted covariance diagonal


def provenance() -> str:
    """'<HEAD>[-dirty] code:<sha256[:12] of posterior_study/*.py + prior_study/core.py>'."""
    h = hashlib.sha256()
    for f in sorted(HERE.glob("*.py")) + [PRIOR_DIR / "core.py"]:
        h.update(f.name.encode() + f.read_bytes())
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "*.py"], cwd=HERE.parent,
                                        text=True).strip()
        sha += "-dirty" if dirty else ""
    except Exception:
        sha = "unknown"
    return f"{sha} code:{h.hexdigest()[:12]}"
