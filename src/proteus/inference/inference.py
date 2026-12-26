"""Main entry point for asynchronous Bayesian optimization pipeline with PROTEUS.

This module loads configuration parameters, sets up the environment for parallel processing,
executes the optimization, and handles result printing and checkpointing.
"""

from __future__ import annotations

# system libraries
import copy
import difflib
import logging
import math
import os
import shutil
import time
from pathlib import Path

import toml
import torch

import proteus.inference.plot as plotBO
import proteus.inference.plot_fit as plot_fit
import proteus.inference.plot_posterior as plot_posterior

# proteus libraries
from proteus.config import (
    UnknownConfigKeyError,
    find_key_problems,
    format_orphan_message,
    read_config,
    structure_config,
)

# bayesopt source files
from proteus.inference.async_BO import checkpoint, parallel_process
from proteus.inference.composite import validate_bo_per_observable
from proteus.inference.correlation import (
    composition_from_names,
    correlated_names,
    ratio_correlation,
    validate_correlation,
)
from proteus.inference.failures import ABORT_ON_FAILURE_ENV, summarise_failures
from proteus.inference.gen_D_init import create_init, grid_directory, init_sample_count
from proteus.inference.grid_match import validate_grid_match
from proteus.inference.loss import validate_sigma
from proteus.inference.noise import apply_noise
from proteus.inference.objective import (
    SPECTRAL_CACHE_ENV,
    WORKER_CONFIG_OVERRIDES,
    apply_nested_updates,
    dispatch_mode,
    prot_builder,
    set_child_timeout,
    set_dispatch,
    worker_spectral_cache,
)
from proteus.inference.posterior import (
    validate_posterior_per_observable,
    validate_posterior_samples,
    write_posterior,
)
from proteus.inference.utils import print_results, str_time, validate_acqf
from proteus.utils.coupler import (
    get_output_root,
    get_proteus_directories,
    variable_is_logarithmic,
)
from proteus.utils.helper import check_output_folder, get_proteus_dir, holds, safe_rm, within
from proteus.utils.logs import setup_logger

# Use double precision for all tensor computations
dtype = torch.double
log = logging.getLogger('fwl.' + __name__)


# Stand-in for the per-run output folder when validating. Only the shape of the
# value matters here; the real path carries the worker and iteration indices.
_VALIDATION_OUT_PATH = 'workers/w_0/i_0'


def _reject_bad_config(raw: dict, label: str) -> None:
    """Apply the PROTEUS config checks to a raw dict, naming its source in errors.

    Parameters
    ----------
    - raw (dict): Raw TOML dict to check against the PROTEUS config schema.
    - label (str): Source description quoted back in any error message.

    Returns
    ----------
    - None

    Raises:
        UnknownConfigKeyError: If the dict carries keys outside the schema.
        ValueError: If a value fails schema validation.
    """
    orphans, mistyped = find_key_problems(raw)
    if orphans or mistyped:
        raise UnknownConfigKeyError(format_orphan_message(orphans, label, mistyped))
    structure_config(raw, label)


def parameter_bounds(parameters: dict) -> dict[str, tuple[float, float]]:
    """Return the swept-parameter ranges as ordered float pairs.

    Parameters
    ----------
    - parameters (dict): Mapping of dot-separated config keys to [min, max].

    Returns
    ----------
    - dict[str, tuple[float, float]]: Same keys, bounds as (min, max) floats.

    Raises:
        ValueError: If a range is not a pair of numbers, does not increase, or
            includes zero or a negative value for a log-scaled parameter.
    """
    bounds: dict[str, tuple[float, float]] = {}
    for key, value in parameters.items():
        numeric = (
            isinstance(value, (list, tuple))
            and len(value) == 2
            and all(isinstance(v, (int, float)) for v in value)
        )
        if not numeric:
            raise ValueError(
                f"Bounds for inference parameter '{key}' must be a pair of numbers "
                f'[min, max], got {value!r}'
            )
        low, high = float(value[0]), float(value[1])
        # TOML admits `inf` and `nan`. An infinite bound passes the schema's
        # own range checks and then makes every unnormalised sample infinite.
        if not (math.isfinite(low) and math.isfinite(high)):
            raise ValueError(
                f"Bounds for inference parameter '{key}' must be finite, got {value!r}"
            )
        if low >= high:
            raise ValueError(
                f"Bounds for inference parameter '{key}' must increase, got [{low:g}, {high:g}]"
            )
        # Reject a log-scale parameter bound that includes zero or a negative value.
        if variable_is_logarithmic(key) and low <= 0:
            raise ValueError(
                f"Inference parameter '{key}' is swept on a log scale, so both bounds "
                f'must be > 0, got [{low:g}, {high:g}]'
            )
        bounds[key] = (low, high)
    return bounds


# Top-level keys of an inference config; any other key is refused at start
INFER_KEYS = frozenset(
    {
        'abort_on_failure',
        'acqf',
        'bo_per_observable',
        'child_timeout_s',
        'correlate_ratios',
        'correlation',
        'dispatch',
        'failure_codes',
        'huber_k',
        'init_grid',
        'init_samps',
        'kernel',
        'logging',
        'n_steps',
        'n_workers',
        'noise',
        'noise_seed',
        'objective',
        'observables',
        'output',
        'parameters',
        'patience',
        'posterior_per_observable',
        'posterior_samples',
        'ref_config',
        'runner_max_jobs',
        'seed',
        'sigma',
        'spectral_cache',
        'student_t_dof',
        'truth',
        'upper_limits',
    }
)


def validate_keys(config: dict) -> None:
    """Refuse a key that is not in INFER_KEYS, which would otherwise be ignored silently.

    Raises:
        ValueError: Naming each unknown key, with the closest known key where one is near.
    """
    lines = []
    for key in sorted(set(config) - INFER_KEYS):
        near = difflib.get_close_matches(key, INFER_KEYS, n=1)
        lines.append(f'{key!r}' + (f' (did you mean {near[0]!r}?)' if near else ''))
    if lines:
        raise ValueError('Unknown keys in the inference config: ' + ', '.join(lines))


def validate_patience(patience) -> int:
    """Check `patience`, the evaluations without improvement after which a study stops.

    Raises:
        ValueError: If it is not a whole number >= 0 (0 turns it off).
    """
    if isinstance(patience, bool) or not isinstance(patience, int) or patience < 0:
        raise ValueError(f'patience must be a whole number >= 0 (0 is off), got {patience!r}')
    return patience


OBJECTIVES = ('chi-2', 'student-t', 'huber')
# Config key and default of the parameter of each objective other than chi-2;
# k = 1.345 keeps 95% of the least-squares efficiency for Gaussian errors
LOSS_PARAMS = {
    'huber': ('huber_k', 1.345),
    'student-t': ('student_t_dof', 4.0),
}


def validate_objective(
    objective, params: dict, sigma: dict | None, correlation: dict | None = None
) -> tuple[str, float] | None:
    """Check `objective` and its parameter in `params`; returns (name, parameter), or None for chi-2.

    Student-t and Huber combine with `[correlation]` and `correlate_ratios`: the loss then
    applies to the whitened residuals (`CorrelationWhitener.whiten`). An upper limit in
    `correlation` takes chi-2 only, the one objective with an exact censored form.
    """
    objective = 'chi-2' if objective is None else objective
    if objective not in OBJECTIVES:
        raise ValueError(f'objective must be one of {OBJECTIVES}, got {objective!r}')
    for name, (key, _) in LOSS_PARAMS.items():
        if name != objective and params.get(key) is not None:
            raise ValueError(f'{key} needs objective = "{name}"')
    if objective == 'chi-2':
        return None
    key, default = LOSS_PARAMS[objective]
    value = default if params.get(key) is None else params[key]
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 < value < math.inf
    ):
        raise ValueError(f'{key} must be a positive finite number, got {value!r}')
    if sigma is None:
        raise ValueError(
            f'objective "{objective}" needs [sigma]: sigma is the scale of each error'
        )
    paired = sorted(correlated_names(correlation) & getattr(sigma, 'upper', frozenset()))
    if paired:
        raise ValueError(f'objective "{objective}" takes no correlated upper limit: {paired}')
    return objective, float(value)


def validate_truth(parameters: dict, truth: dict | None) -> dict | None:
    """Check the ground-truth parameter values given in the inference config.

    Parameters
    ----------
    - parameters (dict): Mapping of dot-separated config keys to [min, max].
    - truth (dict | None): True value of each parameter, or None.

    Returns
    ----------
    - dict | None: The true values as floats, in the order of `parameters`, or None.

    Raises:
        ValueError: If a parameter has no true value, a true value names no
            parameter, a value is not a finite number, or a log-scaled
            parameter has a value that is not positive.
    """
    if truth is None:
        return None

    missing = [k for k in parameters if k not in truth]
    if missing:
        raise ValueError(f'No true value given for parameters: {missing}')
    unknown = sorted(set(truth) - set(parameters))
    if unknown:
        raise ValueError(f'True values given for names that are not parameters: {unknown}')

    out = {}
    for k in parameters:
        v = truth[k]
        # bool is an int subclass, and TOML `true` is never a parameter value
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"True value for '{k}' must be a finite number, got {v!r}")
        if variable_is_logarithmic(k) and v <= 0:
            raise ValueError(
                f"Parameter '{k}' is sampled in log space, so its true value must be "
                f'positive, got {v!r}'
            )
        out[k] = float(v)
    return out


def truth_outside_bounds(parameters: dict, truth: dict | None) -> dict[str, float]:
    """True values that lie outside the range the optimiser samples.
    Such a value cannot be recovered by the study.

    Parameters
    ----------
    - parameters (dict): Mapping of dot-separated config keys to [min, max].
    - truth (dict | None): True values, as returned by `validate_truth`.

    Returns
    ----------
    - dict[str, float]: Out-of-range true values, by name.
    """
    if truth is None:
        return {}
    bounds = parameter_bounds(parameters)
    return {k: v for k, v in truth.items() if not bounds[k][0] <= v <= bounds[k][1]}


def validate_study_inputs(config: dict, study: str) -> None:
    """Refuse a study that would delete the output of all runs, its grid or its reference config.

    Parameters
    ----------
    - config (dict): Inference config with the full path in `ref_config`.
    - study (str): Output folder of the study, which is emptied when the study starts.

    Raises:
        ValueError: If `study` does not lie inside the PROTEUS output folder, if `ref_config` or a
            case of `init_grid` or one of its inputs lies in `study`, or `study` in a case.
        FileNotFoundError: If no case of `init_grid` has a helpfile.
    """
    root = get_output_root(get_proteus_dir())
    study = os.path.abspath(study)
    label = f"study output '{study}'"
    check_output_folder(study, root, label)
    if os.path.islink(study):
        raise ValueError(f'{label} must name a folder inside {root}, not a symbolic link')
    if holds(study, [config['ref_config']]):
        raise ValueError(
            f'ref_config {config["ref_config"]} lies in the output folder of the study, and '
            'starting the study would delete it. Copy it to another folder'
        )
    grid = grid_directory(config)
    if grid is None:
        return
    cases = sorted(Path(grid).glob('case_*'))
    if not any((case / 'runtime_helpfile.csv').is_file() for case in cases):
        raise FileNotFoundError(f'init_grid: no case_*/runtime_helpfile.csv in {grid}')
    for case in cases:
        paths = [case]
        for name in ('runtime_helpfile.csv', 'init_coupler.toml', 'status'):
            if (case / name).is_symlink():
                paths.append(case / name)
        if holds(study, paths) or within(study, case):
            raise ValueError(
                f'init_grid: the output folder {study}, which the study empties, overlaps the '
                f'grid case {case}. Choose another `output`'
            )


def validate_reference_config(
    ref_config: str, parameters: dict, spectral_cache: bool = True
) -> None:
    """Reject a reference config the workers could not run, before any run starts.

    The file is checked exactly as PROTEUS checks its own input, and then again
    with every swept parameter set to each end of its range. A mistyped
    parameter name shows up as an unrecognised key, and a bound outside what
    the schema accepts shows up as a validation failure, both reported here
    rather than as a worker crash part-way through the study.

    Only the two ends of the range are checked, with every parameter moved
    together, so this is a screen rather than a proof. A range whose interior
    holds an invalid combination still passes. Conversely, a schema rule that
    couples two swept parameters can make one of the two variants invalid even
    though most of the space is fine: sweeping both `params.dt.minimum` and
    `params.dt.maximum` can put the minimum above the maximum at one end, and
    the study is refused. Sweep one side of such a pair, or widen the other.

    Parameters
    ----------
    - ref_config (str): Path to the reference PROTEUS config file.
    - parameters (dict): Mapping of dot-separated config keys to [min, max].
    - spectral_cache (bool): The inference config's `spectral_cache` switch.

    Returns
    ----------
    - None

    Raises:
        UnknownConfigKeyError: If any variant carries keys outside the schema.
        ValueError: If a bound is malformed, or a variant fails validation.
    """
    bounds = parameter_bounds(parameters)
    raw = read_config(ref_config)

    # The file as the user wrote it.
    _reject_bad_config(raw, str(ref_config))

    # The file as a worker will run it. Bounds are cast to float to match what
    # the optimiser writes back into each worker's config.
    for label, index in (('lower', 0), ('upper', 1)):
        updates = {key: pair[index] for key, pair in bounds.items()}
        updates.update(WORKER_CONFIG_OVERRIDES)
        updates['params.out.path'] = _VALIDATION_OUT_PATH
        updates['atmos_clim.spectral_cache'] = worker_spectral_cache(
            _VALIDATION_OUT_PATH, spectral_cache
        )
        candidate = apply_nested_updates(copy.deepcopy(raw), updates)
        _reject_bad_config(candidate, f'{ref_config} (parameters at their {label} bounds)')


def observable_correlation(config: dict) -> dict | None:
    """The `[correlation]` table, or the one `correlate_ratios = true` derives.

    The derived table correlates element-ratio observables through their shared
    elements, assuming the same dex error for every element; other observables
    stay uncorrelated.

    Raises:
        ValueError: If `correlate_ratios` is not a bool, or is true together with
            `[correlation]`, with no ratio observables, or with ratio sigmas that
            differ in dex by more than 1 %.
    """
    correlate_ratios = config.get('correlate_ratios', False)
    if not isinstance(correlate_ratios, bool):
        raise ValueError(f'correlate_ratios must be true or false, got {correlate_ratios!r}')
    if not correlate_ratios:
        return config.get('correlation')

    if config.get('correlation') is not None:
        raise ValueError('correlate_ratios = true and [correlation] cannot both be given')
    if config.get('sigma') is None:
        raise ValueError('correlate_ratios = true needs [sigma]: correlations scale sigma')
    composition = composition_from_names(config['observables'])
    if not composition:
        raise ValueError(
            "correlate_ratios = true but no observable is a ratio such as 'C/O_atm'"
        )
    # Equal element errors give every ratio the same dex error; sigma is linear here.
    # 1 % lets rounded linear sigmas through and moves a coefficient by about as much.
    dex = {
        k: config['sigma'][k] / (config['observables'][k] * math.log(10.0)) for k in composition
    }
    if not math.isclose(min(dex.values()), max(dex.values()), rel_tol=0.01):
        shown = ', '.join(f'{k}: {v:.3g} dex' for k, v in dex.items())
        raise ValueError(
            'correlate_ratios = true assumes the same dex error for every element, so all '
            f'ratios need the same dex sigma, got {shown}; give equal sigmas, or the '
            'coefficients in [correlation]'
        )
    correlation = ratio_correlation(composition)
    if correlation:
        log.info(f'Correlating ratio observables through shared elements: {list(composition)}')
    else:
        log.warning(
            f'Ratio observables {list(composition)} share no element; none are correlated'
        )
    return correlation


# Entry point for inference scheme, providing infererence-config dict
def validate_config(config: dict, dirs: dict) -> tuple[bool, bool]:
    """Check and normalise the inference config before the output folder is emptied.

    Parameters
    ----------
    - config (dict): Inference config, updated in place with the validated values.
    - dirs (dict): PROTEUS directories, from `get_proteus_directories`.

    Returns
    ----------
    - tuple[bool, bool]: `spectral_cache` and `abort_on_failure`.
    """
    # Everything that can be rejected from the config alone is rejected here,
    # because the next step empties the output folder and a study re-run after
    # a typo would otherwise destroy the previous study's results.
    validate_keys(config)
    if config['n_workers'] >= os.cpu_count():
        raise RuntimeError(f'Not enough CPU cores for {config["n_workers"]} workers')

    config['ref_config'] = os.path.join(dirs['proteus'], config['ref_config'])
    if not os.path.isfile(config['ref_config']):
        raise FileNotFoundError('Cannot find reference config: ' + config['ref_config'])
    validate_study_inputs(config, dirs['output'])

    # Whether workers share prepared spectral files, which replaces the
    # reference config's own atmos_clim.spectral_cache setting.
    spectral_cache = config.get('spectral_cache', True)
    if not isinstance(spectral_cache, bool):
        raise ValueError(f'spectral_cache must be true or false, got {spectral_cache!r}')
    abort_on_failure = config.get('abort_on_failure', False)
    if not isinstance(abort_on_failure, bool):
        raise ValueError(f'abort_on_failure must be true or false, got {abort_on_failure!r}')

    validate_reference_config(config['ref_config'], config['parameters'], spectral_cache)
    validate_grid_match(config)

    # Optional uncertainty of each observable, in the observable's own units
    config['sigma'] = validate_sigma(
        config['observables'], config.get('sigma'), config.get('upper_limits')
    )

    # Optional correlations between the observable uncertainties
    config['correlation'] = validate_correlation(
        config['observables'], config['sigma'], observable_correlation(config)
    )

    # Optional Gaussian noise on the observables, as in real data
    apply_noise(config)

    # Chi-squared or, with `objective`, Student-t or Huber errors
    config['loss'] = validate_objective(
        config.get('objective'), config, config['sigma'], config['correlation']
    )

    # Optional true value of each parameter, for studies of a known simulation
    config['truth'] = validate_truth(config['parameters'], config.get('truth'))

    config['acqf'] = validate_acqf(config['acqf'])

    # Optional early stop once the best objective stops improving
    config['patience'] = validate_patience(config.get('patience', 0))

    # Posterior samples from the GP surrogate; on by default with [sigma]
    config['posterior_samples'] = validate_posterior_samples(
        config.get('posterior_samples'), config['sigma']
    )

    config['posterior_per_observable'] = validate_posterior_per_observable(
        config.get('posterior_per_observable'), config['posterior_samples']
    )

    # One GP per observable in the optimisation, instead of one GP of the objective
    config['bo_per_observable'] = validate_bo_per_observable(
        config.get('bo_per_observable'), init_sample_count(config), len(config['parameters'])
    )

    # How each worker runs its evaluations, validated before the output folder is emptied.
    set_dispatch(config.get('dispatch'), config.get('runner_max_jobs'))

    return spectral_cache, abort_on_failure


def objective_label(config: dict) -> str:
    """Name of the objective of a validated config, as the study log reports it."""
    if config['loss'] is not None:
        name, param = config['loss']
        return {
            'huber': f'Huber (k = {param:g})',
            'student-t': f'Student-t (dof = {param:g})',
        }[name]
    label = 'chi-squared' if config['sigma'] else 'relative'
    if config['correlation']:
        shared = config.get('correlate_ratios')
        label += ', correlated (shared elements)' if shared else ', correlated'
    return label


def log_study_setup(config: dict, n_init: int) -> None:
    """Log the settings of the optimisation, once the initial samples exist."""
    log.info('Optimisation config:')
    log.info(f'    workers       = {config["n_workers"]}')
    log.info(f'    init samples  = {n_init}')
    log.info(f'    optim steps   = {config["n_steps"]}')
    if config['patience']:
        log.info(f'    patience      = {config["patience"]} evaluations')
    log.info(f'    kernel        = {config["kernel"]}')
    log.info(f'    acquisition   = {config["acqf"]}')
    log.info(
        '    surrogate     = '
        + ('one GP per observable' if config['bo_per_observable'] else 'one GP of J')
    )
    log.info(f'    dispatch      = {dispatch_mode()}')
    log.info(f'    objective     = {objective_label(config)}')
    log.info(f'    posterior     = {config["posterior_samples"] or "off"} samples')
    if config['posterior_samples']:
        log.info(f'    per-observable posterior = {config["posterior_per_observable"]}')
    if config.get('noise'):
        log.info(f'    noise         = Gaussian, seed {config["noise_seed"]}')
        for k, v in config['observables'].items():
            log.info(f'        {k:16s} {config["observables_true"][k]:.5g} -> {v:.5g}')
    log.info(' ')


def run_inference(config):
    """Run the full asynchronous Bayesian inference workflow.

    This function prepares output directories, validates and snapshots the
    reference configuration, creates initial samples, executes the asynchronous
    BO loop, writes checkpoint outputs, and generates diagnostic/result plots.

    Parameters
    ----------
    - config (dict): Parsed inference configuration dictionary.

    Returns
    ----------
    - None
    """

    # As given, so that copy.infer.toml reruns the same study (sigma in dex, noise drawn again)
    given = copy.deepcopy(config)

    # dictionary of directories
    dirs = get_proteus_directories(config['output'])
    # safe_rm collapses parent components before it follows links. Use the same path for writes.
    dirs['output'] = os.path.abspath(dirs['output'])
    if '..' in Path(config['output']).parts:
        config['output'] = dirs['output']

    spectral_cache, abort_on_failure = validate_config(config, dirs)

    # Create output directory
    safe_rm(dirs['output'])
    os.makedirs(dirs['output'])

    # Setup logging
    setup_logger(
        logpath=os.path.join(dirs['output'], 'infer.log'),
        logterm=True,
        level=config['logging'],
    )

    # Starting message
    log.info(f'Inference started at {str_time()}')

    # Save a timestamped copy of the inference config
    infer_config = os.path.abspath(os.path.join(dirs['output'], 'copy.infer.toml'))
    with open(infer_config, 'w') as file:
        file.write(f'# Created: {str_time()}\n\n')
        toml.dump(given, file)
    log.info(f'Inference config: {infer_config}')

    # Bound each child PROTEUS run so one wedged simulation cannot hang the
    # whole batch. Tunable via the optional `child_timeout_s` config field;
    # plumbed to worker processes through the environment.
    set_child_timeout(config.get('child_timeout_s'))

    # Whether a failed simulation stops the study or is scored as a poor
    # sample. Defaults to scoring, because a sweep over a wide parameter box
    # is expected to reach combinations the simulator cannot integrate.
    os.environ[ABORT_ON_FAILURE_ENV] = '1' if abort_on_failure else '0'

    os.environ[SPECTRAL_CACHE_ENV] = '1' if spectral_cache else '0'
    if spectral_cache:
        log.info(f'Spectral cache: {worker_spectral_cache(config["output"], True)}')
    else:
        log.info('Spectral cache: off (spectral_cache = false in the inference config)')

    # Default for configs that pre-date this field
    config.setdefault('failure_codes', [])

    for k, v in truth_outside_bounds(config['parameters'], config['truth']).items():
        log.warning(
            f"True value {v:g} of '{k}' lies outside its sampled range "
            f'{config["parameters"][k]}, so the study cannot recover it'
        )

    log.info(f'Reference config: {config["ref_config"]}')

    # Update ref_config path to point to a copy, in case user removes the original file
    copy_config = os.path.join(os.path.join(dirs['output'], 'ref_config.toml'))
    shutil.copyfile(config['ref_config'], copy_config)
    config['ref_config'] = copy_config

    # Create plots directory (will not already exist)
    os.mkdir(os.path.join(dirs['output'], 'plots'))
    log.info(' ')

    # Create initial guess data through the requested method
    n_init = create_init(config)
    log.info(' ')

    # Maximum number of evaluations during inference (offset by initial evaluations)
    max_len = max(int(config['n_steps']), 1) + n_init

    log_study_setup(config, n_init)
    t_0 = time.perf_counter()

    # Execute the parallel BO process
    D_final, logs, Ts = parallel_process(
        prot_builder,
        config['kernel'],
        config['acqf'],
        config['n_workers'],
        max_len,
        config['output'],
        config['seed'],
        config['ref_config'],
        config['observables'],
        config['parameters'],
        config['failure_codes'],
        config['sigma'],
        config['correlation'],
        config['patience'],
        config['loss'],
        config['bo_per_observable'],
    )

    t_1 = time.perf_counter()
    log.info(f'This took: {t_1 - t_0:.2f} seconds')
    log.info('-----------------------------------')

    # Before the best-fit summary, so the breakdown is read first, and is still
    # reported when every evaluation failed and the summary refuses to print.
    summarise_failures(dirs['output'], len(D_final['X']))

    # Print summary of true vs. simulated observables and inferred parameters
    best_config = print_results(D_final, logs, config, dirs['output'], n_init)

    # Save final data, logs, and timestamps for later analysis
    log.info(f'Saving results: {dirs["output"]}')
    checkpoint(D_final, logs, Ts, dirs['output'])

    # Make plots
    log.info('Making plots')
    plotBO.plots_perf_timeline(logs, dirs['output'], n_init)
    plotBO.plots_perf_converge(D_final, Ts, n_init, dirs['output'])
    plotBO.plot_result_objective(D_final, config['parameters'], n_init, dirs['output'])
    plotBO.plot_result_correlation(config['parameters'], config['observables'], dirs['output'])
    cases = plot_fit.collect_case_observables(
        dirs['output'],
        config['observables'],
        config['sigma'],
        config['correlation'],
        config['loss'],
    )
    plot_fit.plot_result_observables(cases, config['observables'], dirs['output'], best_config)
    if config['truth'] is not None:
        plot_fit.plot_result_parameters(
            cases, config['parameters'], config['truth'], dirs['output'], best_config
        )

    # Make PROTEUS plots for best fitting case
    plotBO.plot_proteus(best_config)

    # Last, so that a failed GP fit here cannot cost the outputs above
    if config['posterior_samples']:
        samples = write_posterior(config, D_final, dirs['output'], cases)
        plot_posterior.plot_result_posterior(
            samples,
            D_final,
            n_init,
            config['parameters'],
            config['truth'],
            dirs['output'],
            config['loss'],
        )

    # Done
    log.info(f'Inference completed at {str_time()}')


def infer_from_config(config_fpath: str):
    """Load a TOML config file and run inference.

    Parameters
    ----------
    - config_fpath (str): Path to an inference TOML configuration file.

    Returns
    ----------
    - None
    """

    # Load configuration from TOML file
    log.info(f'Inference config: {config_fpath}')
    with open(config_fpath, 'r') as file:
        config = toml.load(file)

    # run inference scheme
    run_inference(config)
