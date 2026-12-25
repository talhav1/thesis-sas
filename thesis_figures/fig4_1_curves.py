"""Figure 4.1 and the table in Section 4.1: the 13 comparison curves by tail spread T and skew S.

T, S come from each curve's five quantiles (prior_study/explore/e7_gaps.csv); R05, R95 from e7_matrix.csv.
"""
import csv

from common import BLUE, HERE, INK, core, plt, save

E7 = HERE.parent / "prior_study" / "explore"
ratios = {r["curve"]: r for r in csv.DictReader(open(E7 / "e7_matrix.csv"))}
rows = list(csv.DictReader(open(E7 / "e7_gaps.csv")))
for r in rows:
    m = ratios[r["curve"]]
    print(f"{r['curve']:15s} T {float(r['T']):.2f} S {float(r['S']):+.2f} R05 {float(m['curve_R05']):.2f} "
          f"R95 {float(m['curve_R95']):.2f} | SAS - curve: q01 {float(r['gap01']):+.2f} q05 {float(r['gap05']):+.4f} "
          f"q95 {float(r['gap95']):+.4f} q99 {float(r['gap99']):+.2f}")

OFFSET = {"Probit": (9, -11, "left"), "Beta(5,8)": (-9, 0, "right"), "Logistic": (0, 10, "center"), "SAS-light": (0, 10, "center"),
          "SAS-heavy": (0, 10, "center"), "InvGauss(1)": (-9, 0, "right"), "Gamma(2)": (0, 9, "center"),
          "Weibull(1.5)": (-9, 0, "right"), "Lognormal": (9, -1, "left")}
fig, ax = plt.subplots(figsize=(7.6, 4.8))
ax.axhline(0, color="#d0d0d0", lw=.9, zorder=0)
ax.axvline(core.T0, color="#d0d0d0", lw=.9, zorder=0)
for r in rows:
    name, T, S = r["curve"], float(r["T"]), float(r["S"])
    probit = name == "Probit"
    ax.plot(T, S, "D" if probit else "o", c=INK if probit else BLUE, ms=8, mec="white", mew=1.3, zorder=3)
    if name == "t3":
        continue
    dx, dy, ha = OFFSET.get(name, (9, 0, "left"))
    ax.annotate({"SAS-heavy": "SAS-heavy, t₃"}.get(name, name), (T, S), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va="center" if dy <= 0 else "bottom", fontsize=9.5)
ax.set(xlim=(2.05, 3.3), ylim=(-.75, 1), xlabel="Tail spread T   (heavier tails →)",
       ylabel="Skew S   (longer upper tail ↑)", yticks=[-.5, 0, .5, 1], xticks=[2.2, 2.4, 2.6, 2.8, 3.0, 3.2])
ax.spines[["top", "right"]].set_visible(False)
save(fig, "fig4_1.png")
