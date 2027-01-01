# Validation: `src/proteus/inference/loss.py`

## What this page checks

`proteus infer` searches for the planet whose simulated properties fit a set of targets best. The score $J$ ranks the simulations, and a larger $J$ is a better fit. This page checks $J$ for a study without a `[sigma]` table, which holds the uncertainties of the targets. We run the code on cases where the right answer follows from mathematics, and on published simulations. A wrong score would not stop a study: it would report the wrong planet as the best fit.

We check the default score and the `nicholls2026` option for the published runs. The score is $J=-\log_{10}(\sum r^2+10^{-10})$, summed over the observables. Here $s$ is the simulated value and $t$ the target; the plot legends call them `sim` and `true`. The default uses $r=\ln(s/t)$ for the [quantities compared in logarithms](../../How-to/inference.md#observables-compared-in-logarithms), such as pressures, element ratios and the density. For all other quantities, such as the radius, $r=(s-t)/|t|$. The plots compare it with 2 other forms: the ratio of two logarithms, $1-\log_{10}s/\log_{10}t$, and the plain ratio, $1-s/t$.

## One pressure with two targets gives their geometric mean

**Why this check exists.** A score can prefer the wrong value when no simulation fits all targets. The user then gets a planet with a pressure far from what the data say.

**What it tests.** The test sets a target of 1 bar for the surface pressure `P_surf` and of 100 bar for `P_surf_clim`. It gives both the same simulated pressure, so no value can fit both. It scans pressures from 0.316 to 316 bar in steps of 0.001 dex (a dex is a factor of 10) and takes the one with the best score.

**How we know the right answer.** Tofallis (2015)[^cite-tofallis2015] shows that the smallest sum of squares of $\ln(s/t)$ lies at the geometric mean of the targets. For 1 and 100 bar this is 10 bar.

**Why it matters.** Real data never fit a model exactly. The score must then weigh the misses in a fair way.

![Score against the simulated pressure for targets of 1 and 100 bar](../../assets/validation/inference_two_targets.svg#only-light){ width="80%" }
![Score against the simulated pressure for targets of 1 and 100 bar](../../assets/validation/inference_two_targets_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the simulated pressure in bar, the vertical axis the score $J$. Higher is better. The peak of the solid line must lie at the circle, at 10 bar. The dotted line, the plain ratio, peaks at 1.01 bar, so the target of 100 bar moves it by only 1 %. The square marks the best value on the scan for the ratio of two logarithms, 1.0 bar. That form has no line, because it divides by $\log_{10}$ of the 1 bar target, which is 0. The test adds $10^{-10}$ to this 0, so only 1.0 bar itself gives a score in the range of the plot.

??? info "Test details"
    - Reference: Tofallis (2015), section 3.1.
    - Tolerance: 1 % on the best pressure of the code, $10^{-6}$ on its sum of squares $2\ln(10)^2$, and 0.01 bar on the best pressures of the 2 other forms.
    - Last compared: 2026-12-26.
    - Test id: `tests/inference/test_loss.py::test_two_targets_of_one_pressure_give_their_geometric_mean`
    - Command: `pytest tests/inference/test_loss.py -m reference_pinned -k two_targets --validation-plots`

## A miss of 1 percent counts the same for every target

**Why this check exists.** If the weight of a miss depends on the target, one observable can dominate the fit or drop out of it.

**What it tests.** The simulated value is 1 % above the target, for 45 targets from $10^{-6}$ to $10^5$. The test does this for a pressure, an element ratio and a radius. The weight is the squared term $r^2$ divided by $0.01^2$.

**How we know the right answer.** For a small miss $e$, $\ln(1+e)=e-e^2/2+\dots$, so the weight is 1 to within 1 % for every target. For the ratio of two logarithms the weight is $1/\ln(t)^2$. It grows without limit for a target near 1 and falls for targets far from 1.

**Why it matters.** A study of a thin atmosphere and a study of a thick atmosphere then judge a miss of 1 % in the same way.

![Weight of a 1 % miss against the target pressure](../../assets/validation/inference_miss_weight.svg#only-light){ width="80%" }
![Weight of a 1 % miss against the target pressure](../../assets/validation/inference_miss_weight_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the target pressure in bar, the vertical axis the weight, without a unit. Only the pressure is shown. The circles are the code and must lie at 1. The tolerance of 2 % is too small to see. The squares show the ratio of two logarithms. They have a gap at 1 bar, where the weight has no finite value.

**Known limit.** For a miss of 1 % the plain ratio also gives a weight near 1, so this case does not tell it from the logarithm for an element ratio. The unit test `test_eval_obj_mixes_log_and_linear_variables` does.

??? info "Test details"
    - Reference: series expansion of the logarithm.
    - Tolerance: 2 % on the weight, and $10^{-5}$ on the weight $(\ln 1.01/0.01)^2=0.990$ of the pressure.
    - Last compared: 2026-12-26.
    - Test id: `tests/inference/test_loss.py::test_a_miss_of_one_percent_counts_the_same_for_every_target`
    - Command: `pytest tests/inference/test_loss.py -m reference_pinned -k one_percent --validation-plots`

## The published runs scored again

**Why this check exists.** A change in how one kind of observable is scored can move which simulation of a study is the best. For example, the plain ratio for the element ratios gives the super-Earth study another best run.

**What it tests.** Nicholls et al. (2026)[^cite-nicholls2026] ran 3 studies with 103 simulations each. The test scores all 309 final states with [`objective = "nicholls2026"`](../../How-to/inference.md#reproduce-the-published-score) and with the default. The published option uses $r=1-s/d$. Of the 7 observables, only the mean molecular weight enters as a logarithm. For this quantity, replace $s$ and $t$ by their base-10 logarithms after applying a floor of $10^{-20}$. Eq. 1 prints $d=t+10^{-10}$. The archived code uses $d=t-10^{-10}$ when $t<0$ and the printed form otherwise. The default also compares C/O, S/O and O/H in logarithms.

**How we know the right answer.** The [archive](https://doi.org/10.5281/zenodo.24947951) gives the score of each simulation. The test compares the published option with these scores. The separate `J_reference` column records a double precision calculation with the [score function in PROTEUS 26.12.17](https://github.com/FormingWorlds/PROTEUS/blob/26.12.17/src/proteus/inference/loss.py) on the same inputs. It checks numerical agreement with that implementation. For the default, the names of the best runs below serve as a regression check.

**Why it matters.** It shows how much the choice of the score changes a study.

| Study | Best run with the published score | Best run with $\ln(s/t)$ |
|---|---|---|
| Sub-Neptune | `w_4/i_19` | `w_4/i_19` |
| Super-Earth | `w_0/i_14` | `w_3/i_19` |
| Terrestrial | `w_4/i_13` | `w_4/i_13` |

A name such as `w_4/i_19` means worker 4, iteration 19. The super-Earth study changes because of the element ratio C/O. In `w_0/i_14`, C/O is 1/35 of its target. The plain ratio gives this difference a squared term of 0.94, and the logarithm gives it 12.6.

![Rank of the best runs with the published score and the logarithm of the ratio](../../assets/validation/inference_published_runs.svg#only-light){ width="80%" }
![Rank of the best runs with the published score and the logarithm of the ratio](../../assets/validation/inference_published_runs_dark.svg#only-dark){ width="80%" }

**How to read the plot.** Each mark is one simulation. The horizontal axis gives the rank with the archived score. The vertical axis gives the rank with $\ln(s/t)$. Rank 1 is the best. Circles are the sub-Neptune study, squares the super-Earth study and diamonds the terrestrial study. Marks on the line keep their rank. The large open marks show the best run with $\ln(s/t)$; the test checks these. The plot shows the simulations that are among the best 20 in at least one of the 2 rankings.

**Known limit.** The simulations were chosen by a search that used the published score. A new search with $\ln(s/t)$ would try other planets, so this case does not show where such a search would end.

??? info "Test details"
    - Reference: Nicholls et al. (2026), Eq. 1 and the archived runs; data in `tests/validation/data/inference_published_runs/final_observables.csv`.
    - Tolerance: $10^{-11}$ relative to the archived scores and $10^{-15}$ in absolute value for the double precision regression check. The best runs must have the same names as in the table.
    - Last compared: 2026-12-28.
    - Test id: `tests/inference/test_loss.py::test_the_published_runs_scored_again`
    - Command: `pytest tests/inference/test_loss.py -m reference_pinned -k published_runs --validation-plots`

[^cite-nicholls2026]: H. Nicholls, T. Lichtenberg, B. Riegler, R. Calder, V. Fortuin, *[Constraining exoplanet lifetimes through asynchronous Bayesian optimisation](https://doi.org/10.48550/arXiv.2607.25845)*, arXiv:2607.25845, 2026.
[^cite-tofallis2015]: C. Tofallis, *[A better measure of relative prediction accuracy for model selection and model estimation](https://doi.org/10.1057/jors.2014.103)*, Journal of the Operational Research Society, 66, 1352-1362, 2015.
