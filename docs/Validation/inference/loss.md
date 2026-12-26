# Validation: `src/proteus/inference/loss.py`

## What this page checks

`proteus infer` looks for the planet whose simulated properties fit a set of targets best. The score `J` decides which simulation fits best. This page checks the score of a study without a `[sigma]` table. [How the score works](../../How-to/inference.md#objective-function) gives the formula. We run the code on cases where the right answer follows from mathematics or from published runs. A wrong score would not stop a study: it would report the wrong planet as the best fit.

For a pressure, a gas amount, the molecular weight and an element ratio, the score uses $r=\ln(s/t)$. Here $s$ is the simulated value and $t$ the target. The plots compare it with 2 other forms: the ratio of two logarithms, $1-\log_{10}s/\log_{10}t$, and the plain ratio, $1-s/t$.

## One pressure with two targets gives their geometric mean

**Why this check exists.** A score can prefer the wrong value when no simulation fits all targets. The user then gets a planet with a pressure far from what the data say.

**What it tests.** One simulated pressure has 2 targets, 1 bar and 100 bar. No pressure can fit both. The test scans pressures from 0.3 to 300 bar in steps of 0.001 dex (a dex is a factor of 10) and takes the one with the best score.

**How we know the right answer.** Tofallis (2015)[^cite-tofallis2015] shows that the smallest sum of squares of $\ln(s/t)$ lies at the geometric mean of the targets. For 1 and 100 bar this is 10 bar.

**Why it matters.** Real data never fit a model exactly. The score must then weigh the misses in a fair way.

![Score against the simulated pressure for targets of 1 and 100 bar](../../assets/validation/inference_two_targets.svg#only-light){ width="80%" }
![Score against the simulated pressure for targets of 1 and 100 bar](../../assets/validation/inference_two_targets_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the simulated pressure in bar, the vertical axis the score $J$. Higher is better. The peak of the solid line must lie at the circle, at 10 bar. The dotted line, the plain ratio, peaks at 1.01 bar. The square marks the best value for the ratio of two logarithms, 1.0 bar. Both ignore the target of 100 bar.

??? info "Test details"
    - Reference: Tofallis (2015), section 3.1.
    - Tolerance: 0.01 dex on the best pressure.
    - Test id: `tests/inference/test_loss.py::test_two_targets_of_one_pressure_give_their_geometric_mean`
    - Command: `pytest tests/inference/test_loss.py -m reference_pinned -k two_targets --validation-plots`

## A miss of 1 percent counts the same for every target

**Why this check exists.** If the weight of a miss depends on the target, one observable can dominate the fit or drop out of it.

**What it tests.** The simulated value is 1 % above the target, for 45 targets from $10^{-6}$ to $10^5$. The test does this for a pressure, an element ratio and a radius. The weight is the squared term $r^2$ divided by $0.01^2$.

**How we know the right answer.** For a small miss $e$, $\ln(1+e)=e-e^2/2+\dots$, so the weight is 1 to within 1 % for every target. For the ratio of two logarithms the weight is $1/\ln(t)^2$. It grows without limit for a target near 1 and falls for targets far from 1.

**Why it matters.** With equal weights, the score of a planet with 1 bar and the score of a planet with 1000 bar follow the same rule.

![Weight of a 1 % miss against the target pressure](../../assets/validation/inference_miss_weight.svg#only-light){ width="80%" }
![Weight of a 1 % miss against the target pressure](../../assets/validation/inference_miss_weight_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the target pressure in bar, the vertical axis the weight, without a unit. The circles are the code and must lie at 1. The tolerance of 2 % is too small to see. The squares show the ratio of two logarithms. They have a gap at 1 bar, where the weight has no finite value.

??? info "Test details"
    - Reference: series expansion of the logarithm.
    - Tolerance: 2 % on the weight.
    - Test id: `tests/inference/test_loss.py::test_a_miss_of_one_percent_counts_the_same_for_every_target`
    - Command: `pytest tests/inference/test_loss.py -m reference_pinned -k one_percent --validation-plots`

## The published runs scored again

**Why this check exists.** A score that ranks real simulations in an unexpected way would show here and not in the 2 cases above.

**What it tests.** Nicholls et al. (2026)[^cite-nicholls2026] searched for 3 known planets with 103 simulations each. The test scores the final state of all 309 simulations again and compares the best simulation of each planet.

**How we know the right answer.** The archive of the paper ([Zenodo](https://doi.org/10.5281/zenodo.24947951)) stores the score of each simulation, from Eq. 1 of the paper. The test first computes Eq. 1 from the stored observables and must find these scores. This shows that the data are read correctly. The best simulation with $\ln(s/t)$ is then a fixed result that a change of the code must not move by accident.

**Why it matters.** It shows how much the choice of the score changes a real study.

| Study | Best run with Eq. 1 | Best run with $\ln(s/t)$ |
|---|---|---|
| Sub-Neptune | `w_4/i_19` | `w_4/i_19` |
| Super-Earth | `w_0/i_14` | `w_3/i_19` |
| Terrestrial | `w_4/i_13` | `w_4/i_13` |

The super-Earth study changes because of the element ratio C/O. In the run that is best with Eq. 1, C/O is 97 % below its target. The plain ratio gives this miss a squared term of 0.94. The logarithm gives it 12.6, because the value is 35 times too low.

![Rank of the best runs with Eq. 1 of the paper and with the logarithm of the ratio](../../assets/validation/inference_published_runs.svg#only-light){ width="80%" }
![Rank of the best runs with Eq. 1 of the paper and with the logarithm of the ratio](../../assets/validation/inference_published_runs_dark.svg#only-dark){ width="80%" }

**How to read the plot.** Each mark is one simulation. Its horizontal position is its rank with Eq. 1 and its vertical position its rank with $\ln(s/t)$. Rank 1 is the best. Marks on the line keep their rank. The large open marks show the best run with $\ln(s/t)$; the test checks these. The plot shows the simulations that are among the best 20 in at least one of the 2 rankings.

**Known limit.** The simulations were chosen by a search that used Eq. 1. A new search with $\ln(s/t)$ would try other planets, so this case does not show where such a search would end.

??? info "Test details"
    - Reference: Nicholls et al. (2026), Eq. 1 and the archived runs; data in `tests/validation/data/inference_published_runs/final_observables.csv`.
    - Tolerance: $10^{-8}$ on the stored scores; the names of the best runs must be equal.
    - Test id: `tests/inference/test_loss.py::test_the_published_runs_scored_again`
    - Command: `pytest tests/inference/test_loss.py -m reference_pinned -k published_runs --validation-plots`

[^cite-nicholls2026]: H. Nicholls, T. Lichtenberg, B. Riegler, R. Calder, V. Fortuin, *[Constraining exoplanet lifetimes through asynchronous Bayesian optimisation](https://doi.org/10.48550/arXiv.2607.25845)*, arXiv:2607.25845, 2026.
[^cite-tofallis2015]: C. Tofallis, *[A better measure of relative prediction accuracy for model selection and model estimation](https://doi.org/10.1057/jors.2014.103)*, Journal of the Operational Research Society, 66, 1352-1362, 2015.
