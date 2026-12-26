"""
Tests for the inference pipeline entrypoints.

References:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

# ruff: noqa: E402, I001
from __future__ import annotations

import inspect
import math
import multiprocessing as mp
import os
import re
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
import toml

# The Bayesian-optimisation stack ships as the optional `inference` extra,
# which installs all three together. Guarding the whole stack keeps a
# partial environment skipping rather than failing collection.
pytest.importorskip('torch')
pytest.importorskip('botorch')
pytest.importorskip('gpytorch')

import proteus.inference.async_BO as async_BO  # noqa: E402
import proteus.inference.inference as inference_mod  # noqa: E402
from proteus.config import UnknownConfigKeyError  # noqa: E402
from proteus.inference.failures import ABORT_ON_FAILURE_ENV  # noqa: E402
from proteus.inference.posterior import DEFAULT_POSTERIOR_SAMPLES  # noqa: E402
from proteus.inference.objective import _CHILD_TIMEOUT_ENV as CHILD_TIMEOUT_ENV  # noqa: E402
from proteus.inference.objective import SPECTRAL_CACHE_DIR, SPECTRAL_CACHE_ENV  # noqa: E402
from proteus.utils.coupler import get_proteus_directories  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

BASE_CONFIG = str(Path(__file__).parent / 'base.toml')


@pytest.fixture(autouse=True)
def _output_root_in_tmp_path(monkeypatch, tmp_path):
    """Make tmp_path the PROTEUS output folder, so a study in it is inside the output folder."""
    monkeypatch.setenv('PROTEUS_OUTPUT_PATH', str(tmp_path))


# Pytest can hang on process completion when using multiprocessing by default.
mp.set_start_method('spawn', force=True)


def test_run_inference_rejects_too_many_workers(monkeypatch, tmp_path):
    """``run_inference`` rejects ``n_workers >= cpu_count`` with a
    'Not enough CPU cores' error, so a misconfigured job fails at
    config-load rather than DoSing the host machine.
    """
    config = {
        'output': 'unit_inference',
        'logging': 'INFO',
        'n_workers': 4,
        'ref_config': 'tests/inference/base.toml',
        'n_steps': 1,
        'kernel': 'MAT3/2',
        'acqf': 'LogEI',
        'seed': 1,
        'observables': {'P_surf': 1.0},
        'parameters': {'planet.mass_tot': [0.7, 3.0]},
    }
    output_root = tmp_path / 'output'

    monkeypatch.setattr(
        inference_mod,
        'get_proteus_directories',
        lambda _output: {'output': str(output_root), 'proteus': str(tmp_path)},
    )
    monkeypatch.setattr(inference_mod, 'safe_rm', lambda _path: None)
    monkeypatch.setattr(inference_mod, 'setup_logger', lambda **_kwargs: None)
    monkeypatch.setattr(inference_mod, 'str_time', lambda: '2026-04-30 00:00:00 UTC')
    monkeypatch.setattr(inference_mod.os, 'cpu_count', lambda: 4)

    create_init_calls: list = []
    monkeypatch.setattr(
        inference_mod, 'create_init', lambda *a, **kw: create_init_calls.append((a, kw))
    )
    with pytest.raises(RuntimeError, match='Not enough CPU cores'):
        inference_mod.run_inference(config)
    # Discrimination: the CPU-count guard fires before initial sampling. A
    # guard that raised only at parallel_process would leave calls here.
    assert create_init_calls == []


def test_run_inference_raises_for_missing_reference_config(monkeypatch, tmp_path):
    """``run_inference`` raises FileNotFoundError when ``ref_config`` does
    not point to an existing file on disk, naming the missing path.
    """
    config = {
        'output': 'unit_inference',
        'logging': 'INFO',
        'n_workers': 1,
        'ref_config': 'missing.toml',
        'n_steps': 1,
        'kernel': 'MAT3/2',
        'acqf': 'LogEI',
        'seed': 1,
        'observables': {'P_surf': 1.0},
        'parameters': {'planet.mass_tot': [0.7, 3.0]},
    }
    output_root = tmp_path / 'output'

    monkeypatch.setattr(
        inference_mod,
        'get_proteus_directories',
        lambda _output: {'output': str(output_root), 'proteus': str(tmp_path)},
    )
    monkeypatch.setattr(inference_mod, 'safe_rm', lambda _path: None)
    monkeypatch.setattr(inference_mod, 'setup_logger', lambda **_kwargs: None)
    monkeypatch.setattr(inference_mod, 'str_time', lambda: '2026-04-30 00:00:00 UTC')
    monkeypatch.setattr(inference_mod.os, 'cpu_count', lambda: 8)
    monkeypatch.setattr(inference_mod.os.path, 'isfile', lambda _path: False)

    create_init_calls: list = []
    monkeypatch.setattr(
        inference_mod, 'create_init', lambda *a, **kw: create_init_calls.append((a, kw))
    )
    with pytest.raises(FileNotFoundError, match='Cannot find reference config'):
        inference_mod.run_inference(config)
    # Discrimination: the missing-config guard must fire before initial
    # design generation. A regression that built the init dataset and
    # only failed later would have a non-empty call list here.
    assert create_init_calls == []


def test_infer_from_config_loads_toml_and_dispatches(monkeypatch, tmp_path):
    """``infer_from_config(path)`` parses the TOML and forwards the
    resulting dict verbatim to ``run_inference``; no field is dropped or
    renamed in the dispatch step.
    """
    config_path = tmp_path / 'inference.toml'
    expected = {'output': 'dummy', 'n_workers': 1}
    config_path.write_text(toml.dumps(expected), encoding='utf-8')

    observed = {}

    def fake_run_inference(cfg):
        observed['config'] = cfg

    monkeypatch.setattr(inference_mod, 'run_inference', fake_run_inference)

    inference_mod.infer_from_config(str(config_path))

    assert observed['config'] == expected
    # Discrimination: a regression that mutated the dispatched config in
    # place would leave a still-equal-to-expected dict but with extra keys
    # injected. Pin the exact key set.
    assert set(observed['config'].keys()) == set(expected.keys())


# ============================================================================
# Reference-config validation before any worker is launched
# ============================================================================


def test_parameter_bounds_converts_pairs_and_rejects_malformed_ranges():
    """``parameter_bounds`` accepts an increasing pair of numbers and returns
    it as floats, and rejects every other shape a user could write: a single
    value, a non-numeric entry, a decreasing pair, and the degenerate pair
    where the two ends coincide and the parameter has no range to search.
    """
    converted = inference_mod.parameter_bounds(
        {'planet.mass_tot': [1, 3], 'interior_struct.core_frac': (0.3, 0.7)}
    )
    assert converted['planet.mass_tot'] == (pytest.approx(1.0), pytest.approx(3.0))
    # Integer TOML literals must arrive as floats, matching the values the
    # optimiser writes back into each worker's config.
    assert all(isinstance(v, float) for v in converted['planet.mass_tot'])
    assert converted['interior_struct.core_frac'] == (
        pytest.approx(0.3),
        pytest.approx(0.7),
    )

    with pytest.raises(ValueError, match='pair of numbers'):
        inference_mod.parameter_bounds({'planet.mass_tot': [1.0]})
    with pytest.raises(ValueError, match='pair of numbers'):
        inference_mod.parameter_bounds({'planet.mass_tot': 'auto'})
    with pytest.raises(ValueError, match='must increase'):
        inference_mod.parameter_bounds({'planet.mass_tot': [3.0, 1.0]})
    # Edge case: coincident bounds are a zero-width range, not a fixed value.
    with pytest.raises(ValueError, match='must increase'):
        inference_mod.parameter_bounds({'planet.mass_tot': [2.0, 2.0]})
    # Edge case: TOML admits `inf`, which satisfies "increases" and clears the
    # schema's own range checks, then makes every unnormalised sample infinite.
    with pytest.raises(ValueError, match='must be finite'):
        inference_mod.parameter_bounds({'planet.mass_tot': [1.0, float('inf')]})
    with pytest.raises(ValueError, match='must be finite'):
        inference_mod.parameter_bounds({'planet.mass_tot': [float('nan'), 3.0]})


def test_parameter_bounds_rejects_a_log_scaled_range_that_reaches_zero():
    """A parameter swept on a log scale cannot have a bound at or below zero:
    the optimiser samples it in log10 space. The range is rejected here, while
    the config is being read, not in every worker after the previous study
    has been removed. `planet.elements.H_budget` is log-scaled; a linear
    parameter with the same bounds is accepted.
    """
    with pytest.raises(ValueError, match='log scale') as excinfo:
        inference_mod.parameter_bounds({'planet.elements.H_budget': [0.0, 2e4]})
    # The message names the offending parameter and the range as written.
    assert "'planet.elements.H_budget'" in str(excinfo.value)
    assert '[0, 20000]' in str(excinfo.value)
    with pytest.raises(ValueError, match='log scale'):
        inference_mod.parameter_bounds({'planet.elements.H_budget': [-10.0, 2e4]})
    # A range that is negative throughout is rejected on the same grounds.
    with pytest.raises(ValueError, match='log scale'):
        inference_mod.parameter_bounds({'orbit.semimajoraxis': [-2.0, -1.0]})

    # Edge case: the smallest positive lower bound is accepted, so the check is
    # `> 0` and not a threshold further from zero.
    tiny = inference_mod.parameter_bounds({'planet.elements.H_budget': [5e-324, 2e4]})
    assert tiny['planet.elements.H_budget'][0] > 0.0

    # Discrimination: the same bounds on a linear parameter are valid, so the
    # rejection comes from the log scale, not from the value itself.
    linear = inference_mod.parameter_bounds({'outgas.fO2_shift_IW': [-4.0, 0.0]})
    assert linear['outgas.fO2_shift_IW'] == (pytest.approx(-4.0), pytest.approx(0.0))
    assert inference_mod.variable_is_logarithmic('outgas.fO2_shift_IW') is False
    assert inference_mod.variable_is_logarithmic('planet.elements.H_budget') is True
    with pytest.raises(ValueError, match='log scale'):
        inference_mod.parameter_bounds({'planet.elements.O_budget': [0.0, 1e21]})


def test_the_config_check_refuses_a_number_for_a_bool_field():
    """The inference check of a raw config refuses ``1`` for a bool field, naming it,
    instead of reading it as true; ``true`` passes."""
    raw = toml.load(BASE_CONFIG)
    raw.setdefault('outgas', {}).setdefault('calliope', {})['include_H2O'] = 1
    with pytest.raises(ValueError, match='outgas.calliope.include_H2O: must be true or false'):
        inference_mod._reject_bad_config(raw, 'ref.toml')
    raw['outgas']['calliope']['include_H2O'] = True
    assert inference_mod._reject_bad_config(raw, 'ref.toml') is None


@pytest.mark.parametrize('enabled', [True, False], ids=['cache-on', 'cache-off'])
def test_validate_reference_config_checks_the_spectral_cache_the_workers_use(
    monkeypatch, tmp_path, enabled
):
    """The configs checked at startup carry the spectral cache the workers will
    run with, which the inference switch sets whatever the reference config
    holds. The reference config here sets a path of its own to show that.
    """
    ref = toml.load(BASE_CONFIG)
    ref.setdefault('atmos_clim', {})['spectral_cache'] = '/my/cache'
    ref_config = tmp_path / 'ref.toml'
    ref_config.write_text(toml.dumps(ref), encoding='utf-8')

    checked = []
    monkeypatch.setattr(
        inference_mod, '_reject_bad_config', lambda raw, label: checked.append((label, raw))
    )
    inference_mod.validate_reference_config(
        str(ref_config), {'planet.mass_tot': [0.7, 3.0]}, spectral_cache=enabled
    )

    # The file as written, then both bound variants.
    assert len(checked) == 3
    assert checked[0][1]['atmos_clim']['spectral_cache'] == '/my/cache'
    variants = [raw['atmos_clim']['spectral_cache'] for _label, raw in checked[1:]]
    if enabled:
        assert all(v.endswith(SPECTRAL_CACHE_DIR) for v in variants)
    else:
        assert variants == ['none', 'none']


def test_validate_reference_config_accepts_a_runnable_sweep():
    """A reference config that PROTEUS accepts, swept over parameters that stay
    inside the schema at both ends, passes validation. Each accepted sweep is
    paired with a neighbouring rejected one, so a validator gutted to an
    immediate return fails this test rather than passing it.
    """
    bounds = {'planet.mass_tot': [0.7, 3.0], 'interior_struct.core_frac': [0.3, 0.9]}
    inference_mod.validate_reference_config(BASE_CONFIG, bounds)
    # Liveness: widening one range past the schema limit must be refused, which
    # proves the accepted case above was actually checked.
    with pytest.raises(ValueError) as excinfo:
        inference_mod.validate_reference_config(
            BASE_CONFIG, {**bounds, 'interior_struct.core_frac': [0.3, 1.5]}
        )
    assert 'core_frac' in str(excinfo.value)
    # Only the widened range is at fault; the untouched one must not be named.
    assert 'mass_tot' not in str(excinfo.value)

    # Edge case: an empty sweep still validates the file itself, so a broken
    # reference config is caught even when nothing is being optimised.
    inference_mod.validate_reference_config(BASE_CONFIG, {})


def test_validate_reference_config_rejects_a_mistyped_parameter_name():
    """A parameter name that no config field matches is reported as an
    unrecognised key. Without this check the name would be written into each
    worker's config as a new orphan section and every worker would refuse to
    start, midway through the study.
    """
    bounds = {'planet.mass_tott': [0.7, 3.0]}
    with pytest.raises(UnknownConfigKeyError) as excinfo:
        inference_mod.validate_reference_config(BASE_CONFIG, bounds)

    message = str(excinfo.value)
    assert 'planet.mass_tott' in message
    # The key is absent from the file on disk, so the message must say the
    # sweep introduced it rather than blaming the reference config alone.
    assert 'bounds' in message
    # Discrimination: the correctly spelled name must not be flagged, which
    # would happen if the walk reported every swept key rather than orphans.
    assert 'planet.mass_tot"' not in message


def test_validate_reference_config_rejects_a_bound_outside_the_schema_range():
    """A range whose upper end leaves the interval the schema allows is
    rejected, and the message names the end that failed. ``core_frac`` is
    constrained to the open interval (0, 1), so 0.3 is accepted and 1.5 is
    not; only a check at both ends of the range catches this.
    """
    with pytest.raises(ValueError, match='upper bounds'):
        inference_mod.validate_reference_config(
            BASE_CONFIG, {'interior_struct.core_frac': [0.3, 1.5]}
        )
    # The same fault at the other end is attributed to the other end.
    with pytest.raises(ValueError, match='lower bounds'):
        inference_mod.validate_reference_config(
            BASE_CONFIG, {'interior_struct.core_frac': [-0.2, 0.9]}
        )
    # Discrimination: a range wholly inside (0, 1) must pass, so the failures
    # above come from the bounds and not from the reference config itself.
    inference_mod.validate_reference_config(
        BASE_CONFIG, {'interior_struct.core_frac': [0.3, 0.9]}
    )


def test_validate_reference_config_rejects_a_faulty_reference_file(tmp_path):
    """A fault in the reference config itself is attributed to the file, not
    to the parameter sweep, so the user knows which file to edit.
    """
    raw = toml.load(BASE_CONFIG)
    raw['planet']['mass_tott'] = 1.0
    faulty = tmp_path / 'faulty.toml'
    faulty.write_text(toml.dumps(raw), encoding='utf-8')

    with pytest.raises(UnknownConfigKeyError) as excinfo:
        inference_mod.validate_reference_config(str(faulty), {'planet.mass_tot': [0.7, 3.0]})

    message = str(excinfo.value)
    assert 'planet.mass_tott' in message
    # Attribution: the file is named without the bounds qualifier, which is
    # only appended when the sweep is what introduced the fault.
    assert f'in {faulty}:' in message


@pytest.mark.parametrize(
    ('parameters', 'extra', 'error', 'match'),
    [
        ({'planet.mass_tott': [0.7, 3.0]}, {}, UnknownConfigKeyError, 'planet.mass_tott'),
        # Accepted by the schema, and rejected by the optimiser only once the
        # workers start sampling it in log10 space.
        ({'planet.elements.H_budget': [0.0, 2e4]}, {}, ValueError, 'log scale'),
        # A quoted "false" is truthy, so it would silently leave the cache on.
        ({'planet.mass_tot': [0.7, 3.0]}, {'spectral_cache': 'false'}, ValueError, 'true or'),
        # The same for abort_on_failure, where "false" would stop the study on a failed run.
        (
            {'planet.mass_tot': [0.7, 3.0]},
            {'abort_on_failure': 'false'},
            ValueError,
            "abort_on_failure must be true or false, got 'false'",
        ),
        (
            {'planet.mass_tot': [0.7, 3.0]},
            {'abort_on_failure': 1},
            ValueError,
            'abort_on_failure must be true or false, got 1',
        ),
        (
            {'planet.mass_tot': [0.7, 3.0]},
            {'correlate_ratios': 'false'},
            ValueError,
            "correlate_ratios must be true or false, got 'false'",
        ),
        # Thompson sampling was removed; an old config would otherwise fail after its initial runs.
        ({'planet.mass_tot': [0.7, 3.0]}, {'acqf': 'TS'}, ValueError, 'acqf must be one of'),
    ],
    ids=[
        'misspelt_parameter',
        'log_scaled_range_reaching_zero',
        'spectral_cache_not_bool',
        'abort_on_failure_string',
        'abort_on_failure_int',
        'correlate_ratios_string',
        'removed_acquisition',
    ],
)
def test_run_inference_validates_reference_config_before_emptying_output(
    monkeypatch, tmp_path, parameters, extra, error, match
):
    """``run_inference`` validates the reference config before it empties the
    study output folder and before it generates any initial design. Re-running
    a finished study with a typo'd parameter name, or with a range the
    optimiser cannot sample, must cost the user neither simulation time nor
    the previous study's results.
    """
    config = {
        'output': 'unit_inference',
        'logging': 'INFO',
        'n_workers': 1,
        'ref_config': BASE_CONFIG,
        'n_steps': 1,
        'kernel': 'MAT3/2',
        'acqf': 'LogEI',
        'seed': 1,
        'observables': {'P_surf': 1.0},
        'parameters': parameters,
        **extra,
    }
    # Stand in for a completed earlier study occupying the same output folder.
    output_root = tmp_path / 'output'
    output_root.mkdir()
    previous = output_root / 'init.csv'
    previous.write_text('x_0,y\n0.5,1.0\n', encoding='utf-8')

    monkeypatch.setattr(
        inference_mod,
        'get_proteus_directories',
        lambda _output: {'output': str(output_root), 'proteus': ''},
    )
    # `safe_rm` is deliberately left real: the point of the test is that it
    # never runs.
    monkeypatch.setattr(inference_mod, 'setup_logger', lambda **_kwargs: None)
    monkeypatch.setattr(inference_mod, 'str_time', lambda: '2026-04-30 00:00:00 UTC')
    monkeypatch.setattr(inference_mod.os, 'cpu_count', lambda: 8)

    create_init_calls: list = []
    monkeypatch.setattr(
        inference_mod, 'create_init', lambda *a, **kw: create_init_calls.append((a, kw))
    )

    with pytest.raises(Exception) as exc:  # an escape of any other type fails the assert
        inference_mod.run_inference(config)
    assert exc.type is error and re.search(match, str(exc.value)), repr(exc.value)
    # Ordering: the guard must fire before the initial design is generated.
    assert create_init_calls == []
    # ...and before the output folder is emptied. A guard placed after the
    # `safe_rm` call would leave this file deleted.
    assert previous.read_text(encoding='utf-8') == 'x_0,y\n0.5,1.0\n'
    # Nothing downstream of the guard may have run at all.
    assert not (output_root / 'ref_config.toml').exists()


class _StopAfterSetup(Exception):
    """Raised in place of the initial design, once startup has finished."""


@pytest.mark.parametrize('switch', [None, True, False], ids=['default', 'on', 'off'])
def test_run_inference_reports_the_spectral_cache_the_study_uses(
    monkeypatch, tmp_path, caplog, switch
):
    """The study log names the spectral cache the workers will use, so a study
    running without one is visible. The cache is on unless the inference config
    turns it off, and the setting reaches the workers through the environment.
    """
    config = {
        'output': 'unit_inference',
        'logging': 'INFO',
        'n_workers': 1,
        'ref_config': BASE_CONFIG,
        'n_steps': 1,
        'kernel': 'MAT3/2',
        'acqf': 'LogEI',
        'seed': 1,
        'observables': {'P_surf': 1.0},
        'parameters': {'planet.mass_tot': [0.7, 3.0]},
    }
    if switch is not None:
        config['spectral_cache'] = switch
    output_root = tmp_path / 'output'
    monkeypatch.setattr(
        inference_mod,
        'get_proteus_directories',
        lambda _output: {'output': str(output_root), 'proteus': ''},
    )
    monkeypatch.setattr(inference_mod, 'setup_logger', lambda **_kwargs: None)
    monkeypatch.setattr(inference_mod.os, 'cpu_count', lambda: 8)

    def _stop(*_a, **_kw):
        raise _StopAfterSetup

    monkeypatch.setattr(inference_mod, 'create_init', _stop)
    # Registered so the values run_inference writes are undone afterwards.
    for env in (SPECTRAL_CACHE_ENV, ABORT_ON_FAILURE_ENV, CHILD_TIMEOUT_ENV):
        monkeypatch.setenv(env, 'unset')

    with caplog.at_level('INFO'), pytest.raises(_StopAfterSetup):
        inference_mod.run_inference(config)

    lines = [r.getMessage() for r in caplog.records if 'Spectral cache' in r.getMessage()]
    assert len(lines) == 1
    if switch is False:
        assert (
            lines[0] == 'Spectral cache: off (spectral_cache = false in the inference config)'
        )
        assert os.environ[SPECTRAL_CACHE_ENV] == '0'
    else:
        assert lines[0].endswith(f'unit_inference/{SPECTRAL_CACHE_DIR}')
        assert os.environ[SPECTRAL_CACHE_ENV] == '1'


def test_run_inference_copies_the_config_as_given(monkeypatch, tmp_path):
    """copy.infer.toml holds the config before validation: a sigma in dex stays a dex string and
    the noise-free observables stay, so a rerun from the copy compares and draws the same, while
    the study itself runs on the converted sigma and the noisy observables."""
    config = {
        'output': 'unit_inference',
        'logging': 'INFO',
        'n_workers': 1,
        'ref_config': BASE_CONFIG,
        'n_steps': 1,
        'kernel': 'MAT3/2',
        'acqf': 'LogEI',
        'seed': 1,
        'noise': True,
        'observables': {'P_surf': 50.0, 'T_surf': 1500.0},
        'sigma': {'P_surf': '0.1 dex', 'T_surf': 30.0},
        'parameters': {'planet.mass_tot': [0.7, 3.0]},
    }
    output_root = tmp_path / 'output'
    monkeypatch.setattr(
        inference_mod,
        'get_proteus_directories',
        lambda _output: {'output': str(output_root), 'proteus': ''},
    )
    monkeypatch.setattr(inference_mod, 'setup_logger', lambda **_kwargs: None)
    monkeypatch.setattr(inference_mod.os, 'cpu_count', lambda: 8)
    seen = {}

    def _stop(cfg):
        seen.update(cfg)
        raise _StopAfterSetup

    monkeypatch.setattr(inference_mod, 'create_init', _stop)
    for env in (SPECTRAL_CACHE_ENV, ABORT_ON_FAILURE_ENV, CHILD_TIMEOUT_ENV):
        monkeypatch.setenv(env, 'unset')

    with pytest.raises(_StopAfterSetup):
        inference_mod.run_inference(config)

    copied = toml.load(output_root / 'copy.infer.toml')
    assert copied['sigma'] == {'P_surf': '0.1 dex', 'T_surf': 30.0}
    assert copied['observables'] == {'P_surf': 50.0, 'T_surf': 1500.0}
    assert 'observables_true' not in copied and 'loss' not in copied
    # The study itself: sigma converted from dex, observables drawn with noise
    # 0.1 dex is sigma = 0.1 ln(10) P at the noisy P, so the dex error survives the draw
    P = seen['observables']['P_surf']
    assert seen['sigma']['P_surf'] == pytest.approx(0.1 * math.log(10) * P, rel=1e-12)
    assert seen['observables'] != copied['observables']
    # Not the sigma at the noise-free P of 50 bar, which an unrescaled sigma would keep
    assert abs(P - 50.0) > 1e-6 * 50.0


@pytest.mark.parametrize(
    ('switch', 'env'), [(None, '0'), (True, '1'), (False, '0')], ids=['default', 'on', 'off']
)
def test_run_inference_passes_abort_on_failure_to_the_workers(
    monkeypatch, tmp_path, switch, env
):
    """abort_on_failure reaches the workers through the environment as written: '1' for
    true, '0' for false or an absent key; the spectral cache setting stays on."""
    config = {
        'output': 'unit_inference',
        'logging': 'INFO',
        'n_workers': 1,
        'ref_config': BASE_CONFIG,
        'n_steps': 1,
        'kernel': 'MAT3/2',
        'acqf': 'LogEI',
        'seed': 1,
        'observables': {'P_surf': 1.0},
        'parameters': {'planet.mass_tot': [0.7, 3.0]},
    }
    if switch is not None:
        config['abort_on_failure'] = switch
    monkeypatch.setattr(
        inference_mod,
        'get_proteus_directories',
        lambda _output: {'output': str(tmp_path / 'output'), 'proteus': ''},
    )
    monkeypatch.setattr(inference_mod, 'setup_logger', lambda **_kwargs: None)
    monkeypatch.setattr(inference_mod.os, 'cpu_count', lambda: 8)
    monkeypatch.setattr(inference_mod, 'create_init', lambda *a, **kw: _raise(_StopAfterSetup))
    for name in (SPECTRAL_CACHE_ENV, ABORT_ON_FAILURE_ENV, CHILD_TIMEOUT_ENV):
        monkeypatch.setenv(name, 'unset')

    with pytest.raises(_StopAfterSetup):
        inference_mod.run_inference(config)
    assert os.environ[ABORT_ON_FAILURE_ENV] == env
    assert os.environ[SPECTRAL_CACHE_ENV] == '1'


def _raise(exc):
    raise exc


def _validation_study(monkeypatch, tmp_path, **config):
    """A study config over a finished earlier study, stopped once validated.

    Returns the config and the earlier study's file, which a check placed after
    `safe_rm` would leave deleted.
    """
    config = {
        'output': 'unit_inference',
        'logging': 'INFO',
        'n_workers': 1,
        'ref_config': BASE_CONFIG,
        'n_steps': 1,
        'kernel': 'MAT3/2',
        'acqf': 'LogEI',
        'seed': 1,
        'parameters': {'planet.mass_tot': [0.7, 3.0]},
        **config,
    }
    output_root = tmp_path / 'output'
    output_root.mkdir()
    previous = output_root / 'init.csv'
    previous.write_text('x_0,y\n0.5,1.0\n', encoding='utf-8')

    monkeypatch.setattr(
        inference_mod,
        'get_proteus_directories',
        lambda _output: {'output': str(output_root), 'proteus': ''},
    )
    monkeypatch.setattr(inference_mod, 'setup_logger', lambda **_kwargs: None)
    monkeypatch.setattr(inference_mod.os, 'cpu_count', lambda: 8)
    # run_inference records these for its workers; restored after the test.
    for name in (
        'PROTEUS_INFERENCE_CHILD_TIMEOUT_S',
        'PROTEUS_INFERENCE_DISPATCH',
        'PROTEUS_INFERENCE_RUNNER_MAX_JOBS',
        inference_mod.ABORT_ON_FAILURE_ENV,
    ):
        monkeypatch.delenv(name, raising=False)

    def _stop(cfg):
        raise RuntimeError('stop after validation')

    monkeypatch.setattr(inference_mod, 'create_init', _stop)
    return config, previous


_THREE_OBS = {'R_obs': 6.0e6, 'T_obs': 400.0, 'g_obs': 9.8}
_THREE_SIGMA = {'R_obs': 1.0e5, 'T_obs': 20.0, 'g_obs': 0.5}


@pytest.mark.parametrize(
    ('config', 'key', 'bad', 'match', 'good'),
    [
        (
            {'observables': {'R_obs': 6.0e6, 'T_obs': 400.0}},
            'sigma',
            {'R_obs': 1.0e5},
            'T_obs',
            {'T_obs': 20, 'R_obs': 1.0e5},
        ),
        (
            {'observables': _THREE_OBS, 'sigma': _THREE_SIGMA},
            'correlation',
            # Pairwise valid, but smallest eigenvalue 1 - 1.8 < 0.
            {'R_obs': {'T_obs': 0.9, 'g_obs': 0.9}, 'T_obs': {'g_obs': -0.9}},
            'positive definite',
            {'R_obs': {'T_obs': -0.25}},
        ),
        (
            {
                'observables': {'R_obs': 6.0e6},
                'parameters': {
                    'planet.mass_tot': [0.7, 3.0],
                    'interior_struct.core_frac': [0.3, 0.7],
                },
            },
            'truth',
            {'planet.mass_tot': 1.0},
            'core_frac',
            {'planet.mass_tot': 1, 'interior_struct.core_frac': 0.325},
        ),
    ],
    ids=['incomplete_sigma', 'indefinite_correlation', 'incomplete_truth'],
)
def test_run_inference_rejects_a_bad_table_before_emptying_output(
    monkeypatch, tmp_path, config, key, bad, match, good
):
    """A bad ``[sigma]``, ``[correlation]`` or ``[truth]`` table is refused before
    the output folder is emptied, so a typo does not cost the previous study's
    results. A valid table is stored back on the config as floats.
    """
    config, previous = _validation_study(monkeypatch, tmp_path, **config)

    with pytest.raises(ValueError, match=match):
        inference_mod.run_inference({**config, key: bad})
    assert previous.read_text(encoding='utf-8') == 'x_0,y\n0.5,1.0\n'

    config[key] = good
    with pytest.raises(RuntimeError, match='stop after validation'):
        inference_mod.run_inference(config)

    def _floats(table):
        return [v for x in table.values() for v in (_floats(x) if isinstance(x, dict) else [x])]

    assert _floats(config[key]) == pytest.approx(_floats(good), rel=1e-12)
    assert all(type(v) is float for v in _floats(config[key]))


def test_run_inference_validates_and_derives_correlation_tables(monkeypatch, tmp_path, caplog):
    """A correlation needs sigma and coefficients in (-1, 1); ``correlate_ratios``
    derives the table from the ratio names instead, and refuses to run without
    sigma, next to an explicit table, with no ratio to correlate, or with ratio
    sigmas that differ in dex.
    """
    config, previous = _validation_study(
        monkeypatch, tmp_path, observables=_THREE_OBS, correlation={'R_obs': {'T_obs': 0.5}}
    )

    with pytest.raises(ValueError, match='correlation is given but sigma is not'):
        inference_mod.run_inference(dict(config))
    config['sigma'] = _THREE_SIGMA
    config['correlation'] = {'R_obs': {'T_obs': 1}}
    with pytest.raises(ValueError, match=r'\(-1, 1\)'):
        inference_mod.run_inference(dict(config))
    assert previous.read_text(encoding='utf-8') == 'x_0,y\n0.5,1.0\n'

    # correlate_ratios derives the table from the ratio names instead.
    # A finished run repoints ref_config at its copy in the output folder.
    ratios = {
        **config,
        'ref_config': BASE_CONFIG,
        'observables': {'R_obs': 6.0e6, 'C/O_atm': 0.62, 'S/O_atm': 0.25, 'O/H_atm': 5.4},
        # 0.1 dex each, written linearly to 5 figures as the study configs do.
        'sigma': {
            'R_obs': 1.0e5,
            'C/O_atm': 1.4276e-1,
            'S/O_atm': 5.7565e-2,
            'O/H_atm': 1.2434,
        },
        'correlation': None,
        'correlate_ratios': True,
    }
    for bad, match in (
        ({'sigma': None}, 'correlate_ratios = true needs'),
        ({'correlation': {'R_obs': {'C/O_atm': 0.1}}}, 'cannot both'),
        ({'correlate_ratios': 'yes'}, 'true or false'),
        (
            {'observables': {'R_obs': 6.0e6}, 'sigma': {'R_obs': 1.0e5}},
            'no observable is a ratio',
        ),
        # With 0.1 and 0.3 dex, independent element errors allow only rho in [-1/3, 0],
        # so the derived -0.5 would be impossible.
        (
            {
                'sigma': {
                    'R_obs': 1.0e5,
                    'C/O_atm': '0.1 dex',
                    'S/O_atm': '0.1 dex',
                    'O/H_atm': '0.3 dex',
                }
            },
            'same dex sigma',
        ),
        # Equal linear sigmas are unequal in dex when the ratios differ.
        (
            {'sigma': {'R_obs': 1.0e5, 'C/O_atm': 0.1, 'S/O_atm': 0.1, 'O/H_atm': 0.1}},
            'same dex sigma',
        ),
    ):
        with pytest.raises(ValueError, match=match):
            inference_mod.run_inference({**ratios, **bad})
    with pytest.raises(RuntimeError, match='stop after validation'):
        inference_mod.run_inference(ratios)
    assert ratios['correlation'] == {
        'C/O_atm': {'S/O_atm': pytest.approx(0.5), 'O/H_atm': pytest.approx(-0.5)},
        'S/O_atm': {'O/H_atm': pytest.approx(-0.5)},
    }

    # One ratio has no partner: nothing is correlated, and the log says so.
    single = {
        **ratios,
        'ref_config': BASE_CONFIG,
        'correlation': None,
        'observables': {'R_obs': 6.0e6, 'C/O_atm': 0.62},
    }
    single['sigma'] = {'R_obs': 1.0e5, 'C/O_atm': 0.1}
    del single['loss']  # set by the run above; a config as read from a file has no such key
    with pytest.raises(RuntimeError, match='stop after validation'):
        inference_mod.run_inference(single)
    assert single['correlation'] == {}
    assert 'share no element' in caplog.text


def _worker_arguments(monkeypatch, config) -> dict:
    """Run the study up to the workers and return the arguments they receive."""
    monkeypatch.setattr(inference_mod, 'create_init', lambda cfg: 2)
    received = {}

    class _StopAtWorkers(Exception):
        pass

    def _capture(*args, **kwargs):
        sig = inspect.signature(async_BO.parallel_process)
        received.update(sig.bind(*args, **kwargs).arguments)
        raise _StopAtWorkers

    monkeypatch.setattr(inference_mod, 'parallel_process', _capture)
    with pytest.raises(_StopAtWorkers):
        inference_mod.run_inference(config)
    return received


def test_run_inference_passes_the_validated_tables_to_the_workers(monkeypatch, tmp_path):
    """The study runs with the validated sigma, the derived correlation and the
    patience from the config, not with their defaults or the raw config values.
    """
    config, _ = _validation_study(
        monkeypatch,
        tmp_path,
        n_steps=3,
        observables={'R_obs': 6.0e6, 'C/O_atm': 0.62, 'O/H_atm': 5.4},
        sigma={'R_obs': 1.0e5, 'C/O_atm': '0.1 dex', 'O/H_atm': '0.1 dex'},
        correlate_ratios=True,
        patience=7,
    )
    received = _worker_arguments(monkeypatch, config)

    # A dex sigma reaches the workers in the observable's units: 0.1 * true * ln 10.
    assert received['sigma'] == pytest.approx(
        {
            'R_obs': 1.0e5,
            'C/O_atm': 0.1 * 0.62 * math.log(10),
            'O/H_atm': 0.1 * 5.4 * math.log(10),
        },
        rel=1e-12,
    )
    # O is shared on opposite sides, so equal element errors give -0.5.
    assert received['correlation'] == {'C/O_atm': {'O/H_atm': pytest.approx(-0.5)}}
    assert received['patience'] == 7
    # n_steps on top of the initial samples
    assert received['max_len'] == 5


@pytest.mark.parametrize(
    'objective, key, expected',
    [('student-t', 'student_t_dof', 4.0), ('huber', 'huber_k', 1.345)],
)
def test_run_inference_passes_the_loss_to_the_workers(
    monkeypatch, tmp_path, objective, key, expected
):
    """objective = "student-t" or "huber" reaches the workers as (name, parameter),
    with the parameter's default when the config leaves it out.
    """
    config, _ = _validation_study(
        monkeypatch,
        tmp_path,
        observables=_THREE_OBS,
        sigma=_THREE_SIGMA,
        objective=objective,
    )
    assert key not in config
    received = _worker_arguments(monkeypatch, config)

    name, param = received['loss']
    assert name == objective
    assert param == pytest.approx(expected, rel=1e-12)
    assert type(param) is float


def test_validate_objective_refuses_a_robust_loss_with_a_correlated_upper_limit():
    """Chi-2 takes a correlated upper limit; Student-t and Huber take only limits correlated with
    none."""
    from proteus.inference.loss import Sigma

    sigma = Sigma({'T_obs': 20.0, 'C/O_atm': 0.02, 'R_obs': 1e5}, upper=['C/O_atm'])
    paired = {'T_obs': {'C/O_atm': 0.4}}
    validate = inference_mod.validate_objective
    assert validate('chi-2', {}, sigma, paired) is None
    assert validate('huber', {}, sigma, {'T_obs': {'R_obs': 0.4}}) == ('huber', 1.345)
    for name in ('huber', 'student-t'):
        with pytest.raises(ValueError, match=r"no correlated upper limit: \['C/O_atm'\]"):
            validate(name, {}, sigma, paired)


def test_validate_objective_accepts_each_objective_and_rejects_misuse():
    """chi-2 (the default) gives None; student-t and huber give (name, float parameter)
    with their defaults. An unknown objective, a parameter of another objective, a
    bad parameter and a missing sigma are refused.
    """
    sigma = {'R_obs': 1.0e5}
    validate = inference_mod.validate_objective
    assert validate(None, {}, None) is None
    assert validate('chi-2', {}, sigma) is None
    assert validate('student-t', {}, sigma) == ('student-t', 4.0)
    assert validate('student-t', {'student_t_dof': 0.5}, sigma) == ('student-t', 0.5)
    assert validate('huber', {}, sigma) == ('huber', 1.345)
    assert validate('huber', {'huber_k': 2}, sigma) == ('huber', 2.0)
    for bad in ('gaussian', 'Student-t', 'chi2', 'Huber'):
        with pytest.raises(ValueError, match='objective must be one of'):
            validate(bad, {}, sigma)
    with pytest.raises(ValueError, match='student_t_dof needs objective'):
        validate('chi-2', {'student_t_dof': 4}, sigma)
    with pytest.raises(ValueError, match='huber_k needs objective'):
        validate('student-t', {'huber_k': 1.0}, sigma)
    for name, key in (('student-t', 'student_t_dof'), ('huber', 'huber_k')):
        for bad in (True, '4', 0, -1.0, math.inf, math.nan):
            with pytest.raises(ValueError, match=f'{key} must be a positive'):
                validate(name, {key: bad}, sigma)
        with pytest.raises(ValueError, match='needs \\[sigma\\]'):
            validate(name, {}, None)


@pytest.mark.parametrize('objective', ['student-t', 'huber'])
def test_run_inference_passes_robust_loss_and_correlation_together(
    monkeypatch, tmp_path, objective
):
    """correlate_ratios with a robust objective reaches the workers with both the
    derived ratio correlation and the loss, instead of being refused.
    """
    config, _ = _validation_study(
        monkeypatch,
        tmp_path,
        observables={'R_obs': 6.0e6, 'C/O_atm': 0.62, 'O/H_atm': 5.4},
        sigma={'R_obs': 1.0e5, 'C/O_atm': '0.1 dex', 'O/H_atm': '0.1 dex'},
        correlate_ratios=True,
        objective=objective,
    )
    received = _worker_arguments(monkeypatch, config)

    assert received['correlation'] == {'C/O_atm': {'O/H_atm': pytest.approx(-0.5)}}
    assert received['loss'][0] == objective


def test_validate_truth_returns_ordered_floats_and_rejects_bad_tables():
    """A complete ``[truth]`` table comes back as floats in parameter order;
    a missing, unknown, non-finite, boolean or non-positive log-scaled entry
    is refused with the offending name in the message.
    """
    pars = {
        'outgas.fO2_shift_IW': [-4.0, 4.0],
        'planet.elements.H_budget': [1e3, 2e4],
    }
    # Written in reverse order and with an int, so both conversions are exercised.
    out = inference_mod.validate_truth(
        pars, {'planet.elements.H_budget': 5000, 'outgas.fO2_shift_IW': -1.5}
    )
    assert list(out) == list(pars)
    assert out['planet.elements.H_budget'] == pytest.approx(5.0e3, rel=1e-12)
    assert isinstance(out['planet.elements.H_budget'], float)
    # Edge case: a zero or negative true value is valid for a linear parameter.
    assert out['outgas.fO2_shift_IW'] == pytest.approx(-1.5, rel=1e-12)
    assert inference_mod.validate_truth(pars, None) is None

    with pytest.raises(ValueError, match='H_budget'):
        inference_mod.validate_truth(pars, {'outgas.fO2_shift_IW': 0.0})
    with pytest.raises(ValueError, match='not parameters.*mass_tot'):
        inference_mod.validate_truth(
            pars,
            {
                'outgas.fO2_shift_IW': 0.0,
                'planet.elements.H_budget': 5e3,
                'planet.mass_tot': 1.0,
            },
        )
    with pytest.raises(ValueError, match='finite number'):
        inference_mod.validate_truth(
            pars, {'outgas.fO2_shift_IW': float('nan'), 'planet.elements.H_budget': 5e3}
        )
    with pytest.raises(ValueError, match='finite number'):
        inference_mod.validate_truth(
            pars, {'outgas.fO2_shift_IW': True, 'planet.elements.H_budget': 5e3}
        )
    # H_budget is sampled in log10, where a non-positive value has no position.
    with pytest.raises(ValueError, match='log space'):
        inference_mod.validate_truth(
            pars, {'outgas.fO2_shift_IW': 0.0, 'planet.elements.H_budget': 0.0}
        )


def test_truth_outside_bounds_flags_only_values_beyond_the_range():
    """True values on a bound are recoverable and not flagged; values beyond
    either bound are returned by name so the study can warn about them.
    """
    pars = {'a.x': [0.0, 1.0], 'a.y': [2.0, 3.0], 'a.z': [-1.0, 1.0]}
    # Edge case: 'a.x' sits exactly on its lower bound.
    truth = {'a.x': 0.0, 'a.y': 3.5, 'a.z': -1.2}

    out = inference_mod.truth_outside_bounds(pars, truth)

    assert set(out) == {'a.y', 'a.z'}
    assert out['a.y'] == pytest.approx(3.5, rel=1e-12)
    assert inference_mod.truth_outside_bounds(pars, None) == {}


# ============================================================================
# Regression: no stray prints + docstring uses current schema
# ============================================================================


def test_infer_from_config_uses_logger_not_print(caplog, tmp_path, monkeypatch):
    """Regression: infer_from_config must route its startup message through
    the module logger, not print(). The original PR #675 BayesOpt rewrite
    migrated every other print() in the inference src to log.info; this
    one was missed and is corrected here."""
    import io
    from contextlib import redirect_stdout

    import proteus.inference.inference as inference_mod

    # Stub the heavy run path; we only want the early log statement.
    monkeypatch.setattr(inference_mod, 'run_inference', lambda _cfg: None)

    cfg_path = tmp_path / 'dummy.infer.toml'
    cfg_path.write_text('seed = 1\noutput = "x"\nlogging = "INFO"\n', encoding='utf-8')

    buf = io.StringIO()
    with caplog.at_level('INFO', logger='fwl.proteus.inference.inference'):
        with redirect_stdout(buf):
            inference_mod.infer_from_config(str(cfg_path))

    # Logger captured the message...
    assert any('Inference config:' in rec.message for rec in caplog.records), (
        'infer_from_config must emit Inference config via log.info'
    )
    # ...and stdout did not.
    assert 'Inference config:' not in buf.getvalue(), (
        'infer_from_config must not write to stdout via print()'
    )


def test_get_nested_docstring_uses_current_schema_example():
    """Regression: utils.get_nested docstring example must use a
    parameter path that is valid on the current branch schema
    (planet.mass_tot). The deprecated struct.mass_tot path must not
    appear; it would mislead any reader who copies the docstring example
    into a working config."""
    from inspect import getdoc

    from proteus.inference.utils import get_nested

    doc = getdoc(get_nested)
    assert doc is not None
    assert 'struct.mass_tot' not in doc, (
        'docstring example must not reference the deprecated struct.* schema'
    )
    assert 'planet.mass_tot' in doc, 'docstring example must use the current planet.* schema'


def test_validate_patience_accepts_whole_numbers_and_rejects_others():
    """0 (off) and positive whole numbers pass unchanged. A negative, fractional,
    boolean or string patience is refused; True would otherwise pass as 1 and stop a
    study after one evaluation."""
    assert inference_mod.validate_patience(0) == 0
    assert inference_mod.validate_patience(50) == 50
    for bad in (-1, 2.5, True, '50'):
        with pytest.raises(ValueError, match='patience must be a whole number'):
            inference_mod.validate_patience(bad)


def test_run_inference_sets_posterior_samples_before_emptying_output(monkeypatch, tmp_path):
    """posterior_samples without [sigma] is refused before the output is emptied;
    with [sigma] it defaults on.
    """
    config, previous = _validation_study(
        monkeypatch, tmp_path, observables={'R_obs': 6.0e6}, posterior_samples=500
    )
    with pytest.raises(ValueError, match=r'needs \[sigma\]'):
        inference_mod.run_inference(config)
    assert previous.read_text(encoding='utf-8') == 'x_0,y\n0.5,1.0\n'

    del config['posterior_samples']
    del config['loss']  # set by the run above; a config as read from a file has no such key
    config['sigma'] = {'R_obs': 1.0e5}
    with pytest.raises(RuntimeError, match='stop after validation'):
        inference_mod.run_inference(config)
    assert config['posterior_samples'] == DEFAULT_POSTERIOR_SAMPLES


def test_validate_keys_names_each_unknown_key_with_the_closest_known_one():
    """Misspelled keys stop the study with the nearest valid name; a key with no near
    valid name is named alone; every known key passes."""
    with pytest.raises(ValueError) as exc:
        inference_mod.validate_keys({'seed': 1, 'noize': True, 'upper_limit': ['C/O_atm']})
    assert str(exc.value) == (
        "Unknown keys in the inference config: 'noize' (did you mean 'noise'?), "
        "'upper_limit' (did you mean 'upper_limits'?)"
    )
    with pytest.raises(ValueError, match=r"'zzz'$"):
        inference_mod.validate_keys({'zzz': 1})
    assert inference_mod.validate_keys(dict.fromkeys(inference_mod.INFER_KEYS)) is None


def test_run_inference_refuses_an_unknown_key_before_emptying_output(monkeypatch, tmp_path):
    """A misspelled key is refused before the output folder of an earlier study is emptied."""
    config, previous = _validation_study(monkeypatch, tmp_path, observables={'R_obs': 6.0e6})
    config['noize'] = True
    with pytest.raises(ValueError, match="'noize' \\(did you mean 'noise'\\?\\)"):
        inference_mod.run_inference(config)
    assert previous.read_text(encoding='utf-8') == 'x_0,y\n0.5,1.0\n'


def test_infer_keys_match_the_config_keys_table_of_the_how_to():
    """INFER_KEYS holds exactly the keys of the "Config keys" table in the inference how-to,
    so a documented key is never refused and an accepted key is documented."""
    doc = Path(__file__).parents[2] / 'docs' / 'How-to' / 'inference.md'
    table = doc.read_text(encoding='utf-8').split('### Config keys')[1].split('\n\n')[1]
    rows = [line.split('|')[1] for line in table.splitlines()[2:]]
    documented = {k.strip('[]') for row in rows for k in re.findall(r'`([^`]+)`', row)}
    assert documented == set(inference_mod.INFER_KEYS)
    assert len(documented) > 25  # the table was found and read, not an empty slice


def test_objective_label_names_the_objective_as_the_log_reports_it():
    """Relative without sigma, chi-squared with it and a correlation suffix; a robust loss
    replaces the whole label, correlation included."""
    base = {'loss': None, 'sigma': None, 'correlation': {}}
    assert inference_mod.objective_label(base) == 'relative'
    chi2 = base | {'sigma': {'R_obs': 1.0}, 'correlation': {'a': {'b': 0.5}}}
    assert inference_mod.objective_label(chi2) == 'chi-squared, correlated'
    shared = chi2 | {'correlate_ratios': True}
    assert inference_mod.objective_label(shared) == 'chi-squared, correlated (shared elements)'
    assert (
        inference_mod.objective_label(chi2 | {'loss': ('huber', 1.345)}) == 'Huber (k = 1.345)'
    )
    assert inference_mod.objective_label(chi2 | {'loss': ('student-t', 4.0)}) == (
        'Student-t (dof = 4)'
    )


def _add_case(case):
    """Write a finished grid case into the folder `case`."""
    case.mkdir(parents=True)
    (case / 'runtime_helpfile.csv').write_text('Time\tR_obs\n1.0\t6.0e6\n', encoding='utf-8')
    shutil.copyfile(BASE_CONFIG, case / 'init_coupler.toml')


def _files(root):
    """Every path below `root`, with the text of each file."""
    return {p: p.read_text(encoding='utf-8') if p.is_file() else None for p in root.rglob('*')}


def _grid_study(monkeypatch, tmp_path, **config):
    """A study over real output folders: a grid of 2 cases, and a finished study with another.

    Returns the config and the output root.
    """
    config, _ = _validation_study(monkeypatch, tmp_path, observables={'R_obs': 6.0e6}, **config)
    root = tmp_path / 'output'
    monkeypatch.setattr(inference_mod, 'get_proteus_directories', get_proteus_directories)
    monkeypatch.setenv('PROTEUS_OUTPUT_PATH', str(root))
    for i in range(2):
        _add_case(root / 'grid' / f'case_{i:06d}')
        _add_case(root / 'study' / 'grid' / f'case_{i:06d}')
    (root / 'study' / 'data.csv').write_text('x_0,y\n0.5,1.0\n', encoding='utf-8')
    return config, root


@pytest.mark.parametrize(
    ('study', 'grid', 'links'),
    [
        ('grid', 'grid', {}),
        ('./study/../grid/', 'grid', {}),
        ('study', 'study/grid', {}),
        ('no_such_folder/../grid', 'grid', {}),
        ('grid/case_000001', 'grid', {}),
        ('grid/case_000001/fit', 'grid', {}),
        ('grid', 'alias', {'alias': 'grid'}),
        ('missing/../grid', 'alias', {'alias': 'grid'}),
        ('alias/../grid/case_000001/data', 'grid', {'alias': 'study/grid'}),
        ('study', 'alias/link', {'alias': 'study', 'study/link': 'grid'}),
        ('study', 'alias', {'alias': 'study/link', 'study/link': 'grid'}),
        ('grid', 'subset', {'subset/case_000000': 'grid/case_000001'}),
        ('study', 'study/link', {'study/link': 'grid'}),
    ],
    ids=[
        'same_name',
        'same_folder',
        'grid_inside_study',
        'same_folder_through_a_missing_one',
        'study_is_a_case',
        'study_inside_a_case',
        'grid_is_a_link_to_the_study',
        'missing_parent_and_grid_link',
        'parent_after_link',
        'link_under_alias',
        'chain_through_study',
        'case_is_a_link_into_the_study',
        'link_to_the_grid_inside_study',
    ],
)
def test_run_inference_refuses_a_study_that_would_delete_its_grid(
    monkeypatch, tmp_path, study, grid, links
):
    """A study folder that holds a case of its init_grid, or lies in one, is refused, and
    every file of the grid and of the earlier study is still there afterwards."""
    config, root = _grid_study(monkeypatch, tmp_path, output=study, init_grid=grid)
    data = root / 'grid' / 'case_000001' / 'data'
    data.mkdir()
    (data / 'snapshot').write_text('kept')
    for name, target in links.items():
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).symlink_to(root / target, target_is_directory=True)
    before = _files(root)
    assert root / 'grid' / 'case_000001' / 'runtime_helpfile.csv' in before

    with pytest.raises(Exception) as exc:
        inference_mod.run_inference(config)
    assert _files(root) == before
    assert exc.type is ValueError and re.search(
        'init_grid.*overlaps the grid case', str(exc.value)
    )


@pytest.mark.parametrize('name', ['runtime_helpfile.csv', 'init_coupler.toml', 'status'])
def test_study_preserves_linked_grid_inputs(tmp_path, name):
    """An input of a grid case can point into the study even if the case lies outside it."""
    case = tmp_path / 'grid' / 'case_000001'
    _add_case(case)
    (case / 'status').write_text('13\n')
    study = tmp_path / 'study'
    study.mkdir()
    config = {'init_grid': 'grid', 'ref_config': BASE_CONFIG}
    inference_mod.validate_study_inputs(config, str(study))

    target = (case / name).rename(study / name)
    (case / name).symlink_to(target)
    before = _files(tmp_path)
    with pytest.raises(ValueError, match='init_grid.*overlaps the grid case'):
        inference_mod.validate_study_inputs(config, str(study))
    assert _files(tmp_path) == before
    assert (case / name).samefile(target)


@pytest.mark.parametrize(
    'study', ['', '.', './', 'no_such_folder/..', '..', '../elsewhere', 'link/fit', 'link']
)
def test_run_inference_refuses_an_output_folder_outside_the_output_root(
    monkeypatch, tmp_path, study
):
    """A study in the PROTEUS output folder itself, above it, or outside it (also through a
    link) is refused, and every other run is still there afterwards."""
    config, root = _grid_study(monkeypatch, tmp_path, output=study, init_grid='none')
    (tmp_path / 'elsewhere' / 'fit').mkdir(parents=True)
    (tmp_path / 'elsewhere' / 'fit' / 'keep').write_text('kept', encoding='utf-8')
    (root / 'link').symlink_to(tmp_path / 'elsewhere', target_is_directory=True)
    before = _files(tmp_path)
    with pytest.raises(Exception) as exc:
        inference_mod.run_inference(config)
    assert _files(tmp_path) == before
    assert exc.type is ValueError and 'must name a folder inside' in str(exc.value)


@pytest.mark.parametrize('grid', ['gird', 'study', 'empty', '', True, 1.5, float('nan')])
def test_run_inference_refuses_a_missing_grid_before_emptying_output(
    monkeypatch, tmp_path, grid
):
    """An init_grid with no case that has a helpfile is refused before the output folder of
    the earlier study is emptied."""
    config, root = _grid_study(monkeypatch, tmp_path, output='study', init_grid=grid)
    (root / 'empty' / 'case_000000').mkdir(parents=True)
    before = _files(root)

    with pytest.raises(Exception) as exc:
        inference_mod.run_inference(config)
    assert _files(root) == before
    assert exc.type is FileNotFoundError and 'runtime_helpfile.csv' in str(exc.value)


def test_run_inference_refuses_a_grid_of_another_setup_before_emptying_output(
    monkeypatch, tmp_path
):
    """A grid made with another orbit than the reference config stops the study at start,
    with the earlier study still in place."""
    config, root = _grid_study(monkeypatch, tmp_path, output='study', init_grid='grid')
    record = root / 'grid' / 'case_000001' / 'init_coupler.toml'
    run = toml.load(record)
    run['orbit']['semimajoraxis'] = 0.25
    record.write_text(toml.dumps(run), encoding='utf-8')
    before = _files(root)
    with pytest.raises(Exception) as exc:
        inference_mod.run_inference(config)
    assert _files(root) == before
    assert exc.type is ValueError and 'orbit.semimajoraxis: grid 0.25' in str(exc.value)


@pytest.mark.parametrize('study', ['study', 'gri', 'grid2', 'grid/fit'])
def test_run_inference_accepts_a_study_beside_its_grid(monkeypatch, tmp_path, study):
    """A study beside its grid, or in a folder of the grid that is no case, starts: its own
    folder is emptied and both cases stay as they are."""
    config, root = _grid_study(monkeypatch, tmp_path, output=study, init_grid='grid')
    old = root / study / 'old.csv'
    old.parent.mkdir(exist_ok=True)
    old.write_text('x_0,y\n', encoding='utf-8')
    cases = [_files(root / 'grid' / f'case_{i:06d}') for i in range(2)]
    assert all(len(c) == 2 for c in cases)

    with pytest.raises(RuntimeError, match='stop after validation'):
        inference_mod.run_inference(config)
    assert [_files(root / 'grid' / f'case_{i:06d}') for i in range(2)] == cases
    assert not old.exists() and (root / study / 'ref_config.toml').is_file()


def test_study_checks_the_folder_it_will_empty(monkeypatch, tmp_path):
    """A link to a reference file inside the normalised study folder must survive."""
    config, root = _grid_study(
        monkeypatch, tmp_path, output='missing/../study', init_grid='none'
    )
    ref = root / 'study' / 'ref.toml'
    shutil.copyfile(BASE_CONFIG, ref)
    alias = root / 'alias.toml'
    alias.symlink_to(ref)
    with pytest.raises(ValueError, match='ref_config.*would delete'):
        inference_mod.run_inference(config | {'ref_config': str(alias)})
    assert alias.samefile(ref)
    assert ref.read_bytes() == Path(BASE_CONFIG).read_bytes()


def test_study_accepts_the_real_path_under_a_linked_root(monkeypatch, tmp_path):
    """An absolute output folder can name the target of the output root link."""
    config, root = _grid_study(monkeypatch, tmp_path, init_grid='grid')
    alias = tmp_path / 'alias'
    alias.symlink_to(root, target_is_directory=True)
    monkeypatch.setenv('PROTEUS_OUTPUT_PATH', str(alias))
    with pytest.raises(RuntimeError, match='stop after validation'):
        inference_mod.run_inference(config | {'output': str(root / 'study')})
    assert (root / 'study' / 'ref_config.toml').is_file()
    assert (root / 'grid' / 'case_000001' / 'runtime_helpfile.csv').is_file()


def test_run_inference_refuses_a_reference_config_in_its_own_output(monkeypatch, tmp_path):
    """A ref_config inside the study folder is refused and kept; the same file beside the
    folder starts the study."""
    config, root = _grid_study(monkeypatch, tmp_path, output='study', init_grid='none')
    inside = root / 'study' / 'ref_config.toml'
    shutil.copyfile(BASE_CONFIG, inside)
    before = _files(root)
    with pytest.raises(Exception) as exc:
        inference_mod.run_inference(config | {'ref_config': str(inside)})
    assert _files(root) == before
    assert exc.type is ValueError and re.search('ref_config.*would delete', str(exc.value))

    beside = root / 'study.toml'
    shutil.copyfile(BASE_CONFIG, beside)
    with pytest.raises(RuntimeError, match='stop after validation'):
        inference_mod.run_inference(config | {'ref_config': str(beside)})
    assert beside.read_text(encoding='utf-8') == Path(BASE_CONFIG).read_text(encoding='utf-8')


def test_validate_study_inputs_refuses_exactly_the_studies_that_harm_other_data():
    """For any pair of nested folder names, the check refuses a study if and only if emptying
    its folder removes a case, or the folder lies in a case or not inside the output folder."""
    hypothesis = pytest.importorskip('hypothesis')
    from hypothesis import strategies as st

    segments = st.lists(st.sampled_from(['a', 'b', 'case_0', 'case_1', '..', '.']), max_size=4)

    @hypothesis.settings(deadline=None, max_examples=200)
    @hypothesis.given(study=segments, grid=segments)
    def check(study, grid):
        """Compare the refusal with the files lost in a disposable tree."""
        _check_study_paths(study, grid)

    check()


def _check_study_paths(study, grid):
    """Compare path validation with removal of a temporary study folder."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve() / 'p' / 'q' / 'r' / 's' / 'output'
        root.mkdir(parents=True)
        out, folder = (Path(os.path.normpath(root.joinpath(*x))) for x in (study, grid))
        cases = [folder / 'case_0', folder / 'case_1']
        helpfiles = [case / 'runtime_helpfile.csv' for case in cases]
        for case in cases:
            _add_case(case)
        config = {'ref_config': BASE_CONFIG, 'init_grid': str(folder)}
        with patch.dict(os.environ, {'PROTEUS_OUTPUT_PATH': str(root)}):
            try:
                inference_mod.validate_study_inputs(config, str(root.joinpath(*study)))
                refused = False
            except ValueError:
                refused = True
        assert all(h.is_file() for h in helpfiles)  # the check itself removes nothing
        in_case = any(out.is_relative_to(c) for c in cases)
        inside = root in out.parents
        shutil.rmtree(out, ignore_errors=True)
        lost = not all(h.is_file() for h in helpfiles)
        assert refused == (lost or in_case or not inside)
