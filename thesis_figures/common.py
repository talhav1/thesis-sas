"""Shared setup for the thesis figures: SAS math from prior_study/core.py, colours, plot style."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "prior_study"))
import core  # noqa: E402

FIGS = HERE / "figs"
BLUE, ORANGE, GREY, INK, AXIS = "#257de0", "#f47230", "#444444", "#222222", "#9c9c9c"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS, "text.color": "#222"})


def save(fig, name, crop=False):
    """crop = trim the margins to the content (needed when the legend sits below the axes)."""
    fig.tight_layout()
    fig.savefig(FIGS / name, dpi=200, facecolor="white", bbox_inches="tight" if crop else None)
    print("wrote", FIGS / name)
