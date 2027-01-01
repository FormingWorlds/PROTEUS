

# Asynchronous Bayesian Optimization for PROTEUS

This project implements parallel-asynchronous Bayesian Optimization (BO) for parameter inference using PROTEUS as the  'simulator'. It uses multiple workers to efficiently explore the parameter space and find optimal matches between simulated and observed planetary characteristics. You can also run this BO inference scheme to refine the results of a grid.

!!! info "Requires the `inference` extra"
    The scheme is built on PyTorch, BoTorch and GPyTorch, which install
    separately from the rest of PROTEUS:

    ```console
    pip install "fwl-proteus[inference]"
    ```

    See [optional modules](optionalmodules_installation.md#parameter-inference-bayesian-optimisation).

## Overview

The system performs Bayesian optimization to infer planet parameters by:

1. Running PROTEUS simulations with different parameter combinations
2. Comparing simulated observables (for example the radius and temperature at the photosphere, or atmospheric element ratios) with target values
3. Using Gaussian Process surrogates and acquisition functions to guide the search toward optimal parameters
4. Employing multiple parallel workers asynchronously to accelerate the optimization process

??? info "Project structure (developer reference)"

    These files are contained within the folder `src/proteus/inference/`.

    | File               | Description                                                           |
    |:-------------------|:----------------------------------------------------------------------|
    | `inference.py`     | Main entry point                                                      |
    | `gen_D_init.py`    | Generate initial data                                                 |
    | `async_BO.py`      | Parallel BO implementation                                            |
    | `BO.py`            | Single BO step implementation                                         |
    | `composite.py`     | Functionality for one GP per observable                               |
    | `objective.py`     | PROTEUS interface and objective function                              |
    | `loss.py`          | Fit quality of the observables: losses, upper limits, sigma check     |
    | `correlation.py`   | Correlated observable uncertainties                                   |
    | `noise.py`         | Simulated noise on the observables (`noise = true`)                   |
    | `posterior.py`     | Posterior samples from the GP surrogate                               |
    | `runner.py`        | One PROTEUS process reused across evaluations (`dispatch = "runner"`) |
    | `failures.py`      | Functions for handling failing simulations                            |
    | `transforms.py`    | Functions for transforming and scaling variables                      |
    | `plot.py`          | Performance plots and per-sample results                              |
    | `plot_fit.py`      | Best fit plots                                                        |
    | `plot_posterior.py`| Posterior corner plot                                                 |
    | `utils.py`         | Helper functions for inference scheme                                 |

## Configuration

The main configuration is done through a TOML-formatted configuration file. There are two ways to initialise the inference process:

1. Allowing PROTEUS to randomly sample the parameter space provided in the config.
2. Using the result of a previously-computed grid of models.

To apply case (1), set `init_samps` to the number of initial samples and `init_grid = 'none'`. Use more samples than there are parameters: if you have 5 parameters to infer, set `init_samps` to at least 6. Set `init_samps = -1` to use the same value as `n_workers`.

If you instead would like to initialise under case (2), where a pre-computed grid provides the initial samples, set the config variable `init_grid='outname'` where `outname` is the name of the folder containing the grid inside the shared PROTEUS output folder. Then set `init_samps='none'`.

An example configuration file is available at `input/inference/example.infer.toml`. The study saves the config as given to `copy.infer.toml` in its output folder, so the study can be rerun from that copy.

`spectral_cache`, `abort_on_failure` and `correlate_ratios` take only a TOML `true` or `false`; any other value stops the study at start, before its output folder is emptied.

With `n_workers` above 1, a fixed `seed` fixes the initial samples but not the rest of the study: evaluations return in the order the workers finish, the GPs then propose other points, and the posterior moves with them. Two studies with the same `seed` agree only in their initial samples.

!!! note "Changes for studies set up with an earlier version"
    - Failed and excluded runs no longer enter the GP. The acquisition still avoids their points.
    - Each worker seeds its own torch generator with `seed + 1 +` its worker number, so a study proposes other points than an earlier one with the same `seed`.
    - The cases of an `init_grid` are scored by their status file, as worker runs are: an error, status 19 or 29 (see [Failed and excluded simulations](#failed-and-excluded-simulations)), a status in `failure_codes` or no status file leaves a case out of the fit.
    - A worker run that stops with status 19 is left out of the fit, as a run with status 29 is.
    - The element budgets `C_budget`, `N_budget`, `O_budget` and `S_budget` are sampled in log10, as `H_budget` is, so a lower bound of 0 is refused.
    - A key that is not in the table below stops the study at start.
    - Without `[sigma]`, quantities that span orders of magnitude are compared as `ln(sim / true)` (see [Objective function](#objective-function)). Do not compare the `J` of such a study with the `J` of an earlier one; the best run of the same simulations can differ as well.
    - A target that is not a finite number, or that allows no relative difference without `[sigma]`, stops the study at start (see [Zero values and refused targets](#zero-values-and-refused-targets)).

### Config keys

| Key | Default | Meaning |
|:----|:--------|:--------|
| `seed` | required | Seed of the initial samples, the GP fits and the workers |
| `logging` | required | Log level: `"DEBUG"`, `"INFO"`, `"WARNING"` or `"ERROR"` |
| `output` | required | Output folder, inside the PROTEUS output folder |
| `ref_config` | required | PROTEUS config every evaluation starts from, relative to the PROTEUS folder |
| `init_samps`, `init_grid` | required | Initial samples, see above |
| `n_workers` | required | Parallel workers; must be below the number of CPU cores |
| `n_steps` | required | Evaluations after the initial samples |
| `kernel` | required | GP kernel, see [Kernels](#kernels) |
| `acqf` | required | Acquisition function, see [Acquisition functions](#acquisition-function) |
| `patience` | `0` (off) | Stop after this many evaluations without improvement |
| `failure_codes` | `[]` | Completion codes left out of the fit, see [Failed and excluded simulations](#failed-and-excluded-simulations) |
| `abort_on_failure` | `false` | Stop starting new simulations at the first failure |
| `child_timeout_s` | `21600` | Wall-clock limit of one simulation in s; 0 or below turns it off |
| `spectral_cache` | `true` | Share prepared spectral files between workers |
| `dispatch`, `runner_max_jobs` | `"subprocess"`, `0` | See [Reusing one PROTEUS process per worker](#reusing-one-proteus-process-per-worker) |
| `objective` | `"chi-2"` | `"chi-2"` by default, [`"nicholls2026"`](#reproduce-the-published-score) without `[sigma]`, or `"student-t"` and `"huber"` with `[sigma]` |
| `student_t_dof`, `huber_k` | `4`, `1.345` | Parameter of the Student-t or Huber objective |
| `upper_limits` | none | Observables given as upper limits; needs `[sigma]`, see [Upper limits](#upper-limits) |
| `correlate_ratios` | `false` | Derive `[correlation]` for element ratios |
| `noise`, `noise_seed` | `false`, `seed` | Add one Gaussian draw of `[sigma]` to the observables |
| `bo_per_observable` | `false` | Optimise with one GP per observable |
| `posterior_samples` | `2000` with `[sigma]`, else `0` | Posterior samples at the end; `0` is off |
| `posterior_per_observable` | `true` | Posterior from one GP per observable |
| `[parameters]` | required | Config key of each parameter and its `[lower, upper]` bounds |
| `[observables]` | required | Helpfile column of each observable and its target value |
| `[sigma]`, `[correlation]`, `[truth]` | none | See the sections below |

An observable is any column of the PROTEUS helpfile, such as `R_obs`, `T_obs` or `atm_kg_per_mol`, or an element mass ratio of the atmosphere written `X/Y_atm`, such as `C/O_atm`. A parameter is any key of the PROTEUS config. Parameters that span orders of magnitude, such as the element budgets `planet.elements.H_budget`, `C_budget`, `N_budget`, `S_budget` and `O_budget`, are sampled evenly in log10, so their bounds must be larger than zero.

## Usage

Execute the main optimisation process by using the PROTEUS command-line interface

```bash
proteus infer --config input/inference/example.infer.toml
```

In this case, we randomly sample the parameter space to provide a starting point for the
optimisation. This process must stay open in order to manage the workers.


## How it works

### Objective Function

The study looks for the parameters with the largest score `J`. This section gives the default score without a `[sigma]` table. For each observable, `r` measures how far the simulated value `sim` is from its target `true`. The smaller the sum of the squares of `r` over the observables, the larger is `J`:

```
J = -log10( sum( r^2 ) + 1e-10 )

r = ln( sim / true )             quantities compared in logarithms
r = ( sim - true ) / |true|      all other observables
```

A perfect match gives the largest possible value, J = 10. J is 0 when the squares of `r` sum to 1, and negative for worse fits.

For example, take a target of 1.013 bar and a target radius of 6371 km. A run with 1.2 bar and 6500 km has `r` = 0.169 and `r` = 0.020, so J = 1.54:

```python
from proteus.inference.loss import eval_obj

target = {'P_surf': 1.013, 'R_obs': 6.371e6}  # bar, m
print(eval_obj({'P_surf': 1.2, 'R_obs': 6.5e6}, target).item())
```

**The score has no unit.** Give each target in the unit of its PROTEUS output column, for example bar for `P_surf`. `sim` and `true` then have the same unit, which cancels in `r`. With both in Pa the score is the same, except for a simulated value of 0 (see below).

**A small miss counts the same for each observable and each target.** For a miss of 1 %, `r` is 0.01 in both forms, whether the target is 0.001 bar or 1000 bar. A pressure 10 times too high and one 10 times too low give `r` = 2.3 and -2.3, so both count the same.

#### Observables compared in logarithms

These quantities span orders of magnitude:

- pressures and mixing ratios: `P_surf`, `P_surf_clim`, `p_obs`, `p_xuv` and every name with `_bar` or `_vmr`;
- the mean molecular weight `atm_kg_per_mol` and the density `rho_obs`;
- element mass ratios of the atmosphere, such as `C/O_atm`, `S/O_atm` and `O/H_atm`;
- `Time`, `semimajorax` and `eccentricity`.

The mass or the number of moles of a gas, such as `H2O_kg_atm`, is not in this list and takes the other form.

#### Zero values and refused targets

A simulated value of 0 enters the logarithm as 1e-20, in the unit of the PROTEUS output. For a target of 1 bar, a planet that lost its atmosphere has `r` = -46 for the pressure, so J is -3.3 or lower. A failed simulation gets -20. An output that is not a number (NaN) gives a score of NaN and a warning, and the Gaussian processes leave the run out.

The study stops at start, with a message, for a target that allows no relative difference: a target below 1e-20 for a quantity compared in logarithms, and a target of 0 (or below 1e-20 in size) for any other observable. To fit a target of 0 for an observable of the second group, use the default objective with a `[sigma]`.

#### Reproduce the published score

For a new study without measured uncertainties, keep the default. It gives the same penalty to an element ratio that is too high or too low by the same factor.

To reproduce the scores in the archive of Nicholls et al. (2026)[^cite-nicholls2026], put this line before the first table in the inference file. This score takes no uncertainties and uses one Gaussian process. Omit `[sigma]`, `[correlation]`, `upper_limits`, `student_t_dof` and `huber_k`. Leave `correlate_ratios`, `noise`, `posterior_samples`, `posterior_per_observable` and `bo_per_observable` out or off.

```toml
objective = "nicholls2026"
```

The published code uses `r = 1 - sim / d`. For the [logarithmic quantities](#observables-compared-in-logarithms) except element ratios, it first takes the log10 of both values, with a lower bound of 1e-20. Eq. 1 in the paper adds 1e-10 to the target in this comparison space. The archived code adds it for a non-negative target and subtracts it for a negative target. This option uses the target with that signed offset as the denominator `d`. The score reaches 10 when `sim = d` for every observable in the comparison space.

Give targets in the [units of the output columns](../Reference/output.md). The ratio of logarithms depends on the unit. At a target of 1 bar the logarithm is zero, so the offset alone sets the denominator. An exact match then scores close to 0. The score reaches its maximum of 10 when the simulated log pressure equals the offset. A simulated pressure of 1.01 bar gives `J = -15.27` for that pressure alone. The offset also matters for small targets that this score compares linearly, such as C/O. For a C/O target of 1e-12, a value of 1.01e-10 scores higher than an exact match.

Both objectives without `[sigma]` use the same [target limits](#zero-values-and-refused-targets), including the lower bound of 1e-20 for element ratios.

!!! warning "A valid score can fall below the failure threshold"
    The Gaussian process uses only scores above -20. For example, with `objective = "nicholls2026"` a pressure of 11 bar against a target of 1 bar gives `J = -20.04`, and the fit excludes this simulation even if it succeeded. The default objective gives `J = -0.76` for the same pressures. A failed simulation scores -20 and can rank above it in the final selection. If no score exceeds -20, the Gaussian process has no data and the fit stops.

For example, take only the atmospheric C/O mass ratio, with a target of 1 and a simulated value of 1/35. The default gives `r = ln(1/35)` and `J = -1.101764`. The published score uses the linear ratio, so `r` is about 0.9714 and `J = 0.025178`. The [validation example](../Validation/inference/loss.md#the-published-runs-scored-again) shows how the choice changes the rank of the simulations.

!!! warning "Do not compare `J` between objectives"
    Compare scores only for studies with the same objective, targets, uncertainties and correlations. The study log names the objective at start-up.

### Observable uncertainties

An optional `[sigma]` table gives the 1-sigma uncertainty of each observable, in the same
units as the value in `[observables]`. When it is present, each residual is divided by its uncertainty:

```
J = -log10( sum( ((sim - true) / sigma)^2 ) + 1e-10 )
```

The [observables compared in logarithms](#observables-compared-in-logarithms) enter as `log10` values here. A difference of `log10` values is counted in dex: 0.1 dex is a factor of 10^0.1, about 1.26. Give their uncertainty in one of two ways:

- as a number in the unit of the observable, such as `"C/O_atm" = 0.1`, which is converted to dex to first order as `sigma / (true * ln 10)`;
- as a string in dex, such as `"C/O_atm" = "0.1 dex"`.

Any other positive observable also takes a sigma in dex, such as `"g_obs" = "0.05 dex"`. The study then compares it in `log10` instead of linearly. This suits large relative errors, where linear noise could make the value negative.

### Upper limits

A species that was not detected gives an upper limit rather than a value. List such observables in `upper_limits`; their value in `[observables]` is then the limit, and their `[sigma]` its 1-sigma uncertainty:

```toml
upper_limits = ["S/O_atm"]

[observables]
"S/O_atm" = 0.01

[sigma]
"S/O_atm" = "0.2 dex"
```

Instead of `u^2`, an upper limit adds the censored Gaussian term

```
-2 ln Phi(-u),    u = (sim - limit) / sigma
```

where `Phi` is the standard normal cumulative distribution. It is 0 well below the limit, `2 ln 2` at it, and approaches `u^2` above it, so any simulated value well below the limit fits equally well. It applies with every `objective`. `noise = true` leaves a limit unchanged.

An upper limit can take part in `[correlation]` or `correlate_ratios` (see [Correlated uncertainties](#correlated-uncertainties)). The censored term then uses the limit's distribution given the detected observables `d`:

```
u_d^T R_dd^-1 u_d  -  2 ln Phi( (mu - u) / s ),    mu = R_cd R_dd^-1 u_d,    s^2 = 1 - R_cd R_dd^-1 R_dc
```

which is exact for Gaussian errors and reduces to the term above without correlation. Two restrictions apply:

- at most one upper limit may have a correlation coefficient; 
- a correlated upper limit needs `objective = "chi-2"`.

Check the effect of a strong correlation coefficient before relying on it.

### Correlated uncertainties

When the errors of two observables are correlated, for example abundance ratios from one
retrieval, an optional `[correlation]` table gives their correlation coefficient. It needs `[sigma]`. Each pair is given once, as a nested table. Pairs not listed are uncorrelated:

```toml
[correlation.R_obs]
"g_obs" = -0.4
"T_obs" = 0.2
```

The sum of squares is then replaced by the full chi-squared

```
chi2 = u^T R^-1 u,    u = (sim - true) / sigma
```

where `R` is the correlation matrix. Each coefficient must lie strictly between -1 and 1, and the matrix as a whole must be positive definite.

#### Element-ratio observables

For element-ratio observables (such as `C/O_atm` and `O/H_atm`), `correlate_ratios = true` builds the table instead. Assuming the same dex error for every element, two ratios correlate by the cosine of their exponent vectors. One element shared on the same side gives +0.5 (`C/O_atm` with `S/O_atm`); on opposite sides -0.5 (`C/O_atm` with `O/H_atm`). With this parameter set to True, the study refuses to start when the ratio sigmas differ in dex by more than 1%. Give such coefficients in `[correlation]` instead.

When posterior samples, e.g. from a retrieval, exist, their correlation matrix in `[correlation]` is the best input; `correlate_ratios` can be set instead when nothing better is known.

### Student-t and Huber errors

With `[sigma]`, `objective` selects the error model. The default `"chi-2"` assumes Gaussian errors. Both `"student-t"` and `"huber"` limit how strongly one bad observable distorts the fit.

With `objective = "student-t"`, each squared residual `u^2` is replaced by

```
(nu + 1) * ln(1 + u^2 / nu),    u = (sim - true) / sigma
```

with `student_t_dof = nu` (default 4). A residual of many sigma then grows only logarithmically. Small `nu` (3 to 5) gives heavy tails; `nu = 1` is the Cauchy distribution, and a large `nu` approximates the chi-squared. Under a Student-t, `sigma` is the scale of the error, not its standard deviation, which is `sigma * sqrt(nu / (nu - 2))` for `nu > 2`.

With `objective = "huber"`, each squared residual becomes

```
u^2                   for |u| <= k
2 k |u| - k^2         for |u| >  k,     u = (sim - true) / sigma
```

with `huber_k = k` (default 1.345), the loss of Huber (1964)[^cite-huber1964]. Within `k` sigma it is the chi-squared; beyond, a residual grows linearly. That bounds the pull of an outlier less strongly than a Student-t.

Both can be combined with `[correlation]` or `correlate_ratios`: the loss then applies to the whitened residuals `z = R^(-1/2) u`.

??? info "Details of the robust objectives"
    Each term is `-2 ln` of a density up to a constant: the Student-t density, or for Huber a density that is Gaussian in the core and Laplace in the tails. The default `k = 1.345` is 95% as efficient as the chi-squared when the errors are Gaussian.

    With correlations, the errors are modelled as independent Student-t or Huber errors mixed by `R^(1/2)`. The symmetric root `R^(-1/2)` is used, rather than a Cholesky factor, so the result does not depend on the order of the observables. An outlier in a correlated group is bounded less sharply than an uncorrelated one.

### Known true parameters

When the target observables were taken from a simulation whose parameters you know (a
synthetic retrieval test), an optional `[truth]` table records those parameters so the best fit can be compared against them:

```toml
[truth]
"interior_struct.core_frac" = 0.325
"outgas.fO2_shift_IW"       = 2.0
```

The table does not change the optimisation. It adds a True column to the results summary and the `result_parameters.png` plot, and marks the truth on `result_posterior.png`.

#### Noisy observables

The observables of a simulation are noiseless, so the truth sits at the peak of the likelihood. With `noise = true` (needs `[sigma]`), each observable is replaced by one Gaussian draw around it, as a real observation would give. The added noise is also correlated as in `[correlation]` or `correlate_ratios`. `noise_seed` (default `seed`) chooses the noise draw. The log lists both the noise-free and the noisy values. With the chi-squared objective, over many draws, the 90 % posterior intervals should hold the truth in about 90 % of cases. The Student-t and Huber objectives assume wider errors than Gaussian noise has, so their intervals hold the truth more often than that.

### Posterior samples

With `[sigma]`, let `S` be the loss for the observations taken together.
For independent errors, add the loss terms for the individual observables. For correlated errors, use the [correlation matrix](#correlated-uncertainties) in the loss.
For example, for correlated Gaussian detections, `S = u^T R^-1 u`.
In each case `S` equals `-2 ln L` up to a constant, where `L` is the likelihood. The optimiser maximises `J = -log10(S + 1e-10)`.

At the end of the study PROTEUS fits one GP per observable to the scored runs, including the cases of an `init_grid`, predicts the observables anywhere in the parameter space, and computes `J` from them as for a run. It then draws `posterior_samples` (default 2000, `0` is off) samples from `L` at that prediction, with a prior that is uniform over the sampled ranges (log-uniform for log10-scaled parameters). The samples go to `posterior.csv` and `result_posterior.png`, and the log reports their 5, 50 and 95 % quantiles and the effective sample size.

The posterior is an approximation, and is only as good as the GPs near the best fit: check that the study converged (`perf_bestval.png`) before using it.

With `posterior_per_observable = false`, one GP is fitted to `J` itself, as the optimisation does by default. Near the best fit `J` often has steep, narrow valleys that a single GP sometimes follows poorly. In test studies, the per-observable GPs predicted `J` more accurately. Fitting them adds minutes to tens of minutes at the end of the study.

??? info "How the samples are drawn"
    `S = 10^(-J) - 1e-10` is `-2 ln L` up to a constant, so `ln L = -10^(-J) / 2` up to a constant. The samples are drawn by importance resampling of 10^6 uniform draws. When the posterior is so narrow that these give fewer effective samples than requested, up to five more rounds draw from a Gaussian mixture centred on the best-weighted draws (with a 10 % uniform share), until they do.

### Parallel processing

- Multiple workers run simultaneously, each performing BO steps
- Workers share a common dataset but operate independently
- Lock mechanisms prevent race conditions when updating shared data
- Each worker tracks "busy" locations to avoid redundant evaluations

### Bayesian Optimization

- Uses Gaussian Process (GP) models to predict objective values
- Acquisition function guides exploration-exploitation trade-off on search space
- Automatic hyperparameter tuning via marginal likelihood optimization

??? info "Two safeguards on the proposals"
    - A parameter whose fitted lengthscale exceeds 1.5 (in normalised units) barely changes the GP, which might put every proposal on one of its bounds; this parameter is drawn at random instead.
    - A proposal within 0.005 (in normalised units) of an evaluated or pending point is replaced by the best acquisition point further away, or by a random point when there is none.

The optimization runs `n_steps` evaluations after the initial samples, or until it is stopped. `data.csv` is written after every evaluation.

With `patience = N` (default 0, off), the study stops earlier, once `N` evaluations in a row have not raised the best objective by more than 0.01. Stalls of tens of evaluations happen, so set patience after a few test runs; too low a value stops a study early.

### One GP per observable

With `bo_per_observable = true` (default `false`), each optimisation step fits one GP per observable instead of one GP to `J`, as the [posterior](#posterior-samples) does by default. The acquisition scores a candidate by the objective `J` of joint draws from these GPs, as in the Bayesian optimisation of composite functions of Astudillo & Frazier (2019)[^cite-astudillo2019].

- The acquisition `acqf` is used in its Monte Carlo form.
- `init_samps` must be larger than the number of parameters.
- A run that failed or was excluded enters no GP. Each observable's GP needs one more scored run than there are parameters; until the scored runs reach that number, for example after failed initial runs, a step fits the single GP of `J` instead and says so in the log.
- An observable compared in log10 enters its GP at no less than 3 dex below its target, so a run without that species (a ratio of zero, as for an escaped atmosphere) counts as far off. Only a non-finite value is left out of that observable's GP.
- `init.csv` and `data.csv` gain one `s_*` column per observable, in the order of `[observables]`, holding the values the GPs are fitted to (NaN where left out).
- A step takes a few seconds longer than with one GP: one fit per observable, and a Monte Carlo acquisition.

### Acquisition function

The acquisition function is an analytical function that is aware of the current state of the optimisation.
It is used to evaluate the *potential* value of sampling a candidate particular point in the parameter space, to help determine where the optimisation should next run PROTEUS. It helps balance the trade-off between exploring new areas and exploiting known good areas to optimize a black-box function efficiently.

* `UCB`: upper confidence bound
* `LogEI`: logarithm of the expected improvement
* `LogPI`: logarithm of the probability of improvement

While other workers have runs in progress, `UCB`, `LogEI` and `LogPI` switch to their Monte Carlo batch forms so that they do not propose the same points. BoTorch has no batch form of LogPI, so `LogPI` then uses the plain probability of improvement, which is flatter far from the best point; `LogEI` is usually preferred if you have several workers.

See docs [here](https://botorch.readthedocs.io/en/latest/acquisition.html).

### Kernels

The kernel is an analytical function used by the Gaussian processes to represent the similarity between model behaviour as a function of the parameter space. It includes the underlying function by capturing the relationships and uncertainties/noise in the data.

* `RBF`: radial basis function
* `MAT1/2`: Matérn kernel with $\nu = 1/2$
* `MAT3/2`: Matérn kernel with $\nu = 3/2$
* `MAT5/2`: Matérn kernel with $\nu = 5/2$

See docs [here](https://botorch.readthedocs.io/en/latest/models.html).

## Output

The system generates several outputs in:

### Data files
- `data.csv`: Final dataset with all evaluated parameters (`x_*`) and objective values (`y`), and with `bo_per_observable` the observables (`s_*`)
- `logs.csv`: Detailed logs of each BO step
- `Ts.csv`: Timestamps for performance analysis
- `init.csv`: Data used as an initial guess for starting the optimisation
- `copy.infer.toml`: The inference config as given
- `posterior.csv`: Only with `[sigma]`. Posterior samples, one column per parameter (see [Posterior samples](#posterior-samples))
- `failures.csv`: One row per simulation that failed or was excluded (see [Failed and excluded simulations](#failed-and-excluded-simulations))

### Plots
The BO scheme will generate many plots upon completion.
Those prefixed with `perf_` show the performance of the optimisation.

- `perf_parallel.png`: Timeline showing parallel worker execution
- `perf_timehist.png`: Distribution of total evaluation times
- `perf_BO_timehist.png`: Distribution of BO computation times  
- `perf_eval_timehist.png`: Distribution of PROTEUS evaluation times
- `perf_fit_timehist.png`: Distribution of GP fitting times
- `perf_acquisition_timehist.png`: Distribution of acquisition optimisation times
- `perf_distance_iters.png`: Distance between queries and busy locations
- `perf_regret.png`: Convergence plots (regret vs time/iterations)
- `perf_bestval.png`: Best objective value evolution

Plots prefixed with `result_` show the results of the optimisation.

- `result_correlation.png`: Scatter plot observables for each parameter, at each sample.
- `result_objective.png`: Value of objective `J` for each parameter, at each sample.
- `result_observables.png`: Final observables of every sample as a ratio to their target.
- `result_posterior.png`: Only with `[sigma]`. Corner plot of the posterior as 68 and 95% credible regions, with every evaluation, the best fit and, if given, the truth on top.
- `result_parameters.png`: Only with a `[truth]` table. Every sample, the truth and the best fit placed within each parameter's sampled range.

### Results summary
The system prints the final results including:

- Best found parameters
- Corresponding simulated observables
- Comparison with target observables

### Failed and excluded simulations

During the inference run, some PROTEUS simulations might crash or fail, or stop on a completion code listed in `failure_codes` (e.g. 11, maximum runtime reached). Status 19 (volatile oxygen spent, so the run ends short of its target; see [When escape drains the oxygen budget](../Explanations/outgas.md#when-escape-drains-the-oxygen-budget)) and status 29 (planet evaporated) are always excluded. The run carries on when there are failures unless `abort_on_failure` is set to `true` in the inference config. The study then starts no new simulations, but those already running finish first. Each failure is added to `failures.csv` in the output folder as it happens, and all failures are summarised at the end of the study. A study stopped by `abort_on_failure` keeps its `failures.csv` but prints no summary.

A failed or excluded simulation is recorded in `data.csv` with the objective value -20, but the Gaussian process is fitted to the scored simulations only, so that value does not distort the surrogate. The parameters of a failed simulation still count as evaluated, so the optimiser does not propose the same point again.

## Customization

### Adding new parameters
1. Update the ``[parameters]`` section in your inference config file
2. Ensure the parameter names match PROTEUS configuration keys

### Changing observables
1. Update the ``[observables]`` section with your target values
2. Make sure these observables are output by PROTEUS


## Performance considerations

- Set `n_workers` to be less than your CPU core count minus 1
- The system automatically limits thread usage to prevent oversubscription
- PROTEUS evaluation time typically dominates total runtime
- Workers share prepared spectral files through a cache in the inference run's output folder. Set `spectral_cache = false` in the inference config to turn it off. The study log names the cache in use.

### Reusing one PROTEUS process per worker

By default each evaluation runs as its own `proteus start`, so every sample
pays for importing PROTEUS, loading the Julia environment and compiling AGNI
on its first call. Setting `dispatch = "runner"` in the inference config keeps
one PROTEUS process alive per worker and reuses it for every evaluation that
worker makes.

```toml
dispatch = "runner"      # "subprocess" (default) or "runner"
runner_max_jobs = 0      # replace the process after this many simulations; 0 keeps it
```

Set `runner_max_jobs` to a positive number to constrain how long any one process is kept.

[^cite-astudillo2019]: R. Astudillo, P. I. Frazier, *[Bayesian Optimization of Composite Functions](https://proceedings.mlr.press/v97/astudillo19a.html)*, Proceedings of the 36th International Conference on Machine Learning, PMLR 97, 354-363, 2019. [arXiv](https://arxiv.org/abs/1906.01537).
[^cite-nicholls2026]: H. Nicholls, T. Lichtenberg, B. Riegler, R. Calder, V. Fortuin, *[Constraining exoplanet lifetimes through asynchronous Bayesian optimisation](https://doi.org/10.48550/arXiv.2607.25845)*, arXiv:2607.25845, 2026.
[^cite-huber1964]: P. J. Huber, *[Robust Estimation of a Location Parameter](https://doi.org/10.1214/aoms/1177703732)*, The Annals of Mathematical Statistics, 35, 73-101, 1964.
