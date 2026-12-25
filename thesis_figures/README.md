# Figures made for the thesis text

Illustrations drawn for the thesis chapters. They are not study results and change nothing in `prior_study/` or
`posterior_study/`. SAS math is imported from `prior_study/core.py`.

| Script | Figure |
|---|---|
| `fig3_1_shapes.py` | 3.1: tail weight and skew |
| `fig3_2_quantiles.py` | 3.2: the five quantiles behind T and S |
| `fig3_3_example.py` | 3.3: one test before and after weighting; also prints the table in Section 3.5 |
| `fig4_1_curves.py` | 4.1: the 13 comparison curves by T and S |
| `fig4_2_coordinates.py` | 4.2: independent priors on (log δ, ε) or on (T, S) |
| `fig4_3_standard.py` | 4.3: the Standard prior |
| `fig4_4_what_matters.py` | 4.4: width, centre and distribution of the prior |
| `fig4_5_prior_set.py` | 4.5: the 11 priors |
| `fig4_6_known_curves.py` | 4.6: which curves each prior holds |
| `fig4_7_scale.py` | 4.7: prior on σ or on the IQR |

The Chapter 4 scripts also print the numbers in the tables of their section.

Run: `python thesis_figures/fig3_1_shapes.py`, and so on. Output goes to `thesis_figures/figs/`.
