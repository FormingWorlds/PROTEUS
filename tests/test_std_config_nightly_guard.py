"""The standard-configuration test fails in the nightly and skips elsewhere.

A missing module or data file must not turn the nightly standard-configuration
run into a skip: with ``PROTEUS_CI_NIGHTLY=1`` the setup error propagates, and
without it the test skips so that a local run without the modules stays green.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from tests.integration import test_integration_std_config as std_config

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


class _JuliaError(Exception):
    """Stands in for an error type the helper does not name, such as a Julia error."""


PHOENIX_ERROR = 'PHOENIX file not found: LTE_T05800_logg4.50 (offline mode).'
ERRORS = [
    cls(PHOENIX_ERROR)
    for cls in (FileNotFoundError, ImportError, RuntimeError, ValueError, _JuliaError)
]
TESTS = [
    pytest.param(std_config.test_integration_std_config_multi_timestep, (3, 1e4), id='multi'),
    pytest.param(std_config.test_integration_std_config_extended_run, (5, 1e5), id='extended'),
]
NOT_NIGHTLY = [
    pytest.param(None, id='unset'),
    pytest.param('0', id='zero'),
    pytest.param('', id='empty'),
]


def _set_nightly(monkeypatch, value):
    """Set ``PROTEUS_CI_NIGHTLY`` to ``value``, or unset it for ``None``."""
    monkeypatch.delenv('PROTEUS_CI_NIGHTLY', raising=False)
    if value is not None:
        monkeypatch.setenv('PROTEUS_CI_NIGHTLY', value)


@pytest.mark.parametrize('error', ERRORS, ids=lambda e: type(e).__name__)
@pytest.mark.parametrize(('test_fn', 'expected'), TESTS)
def test_setup_error_fails_in_nightly(monkeypatch, test_fn, expected, error):
    """With PROTEUS_CI_NIGHTLY=1 the setup error propagates instead of a skip."""
    _set_nightly(monkeypatch, '1')
    run = Mock(side_effect=error)
    # Skipped derives from BaseException, so it is caught here to fail on it below.
    with pytest.raises((type(error), pytest.skip.Exception)) as info:
        test_fn(run)
    assert info.value is error
    run.assert_called_once_with(
        config_path='input/all_options.toml',
        num_timesteps=expected[0],
        max_time=expected[1],
        min_time=1e2,
    )


@pytest.mark.parametrize('error', ERRORS, ids=lambda e: type(e).__name__)
@pytest.mark.parametrize('nightly', NOT_NIGHTLY)
@pytest.mark.parametrize('test_fn', [p.values[0] for p in TESTS], ids=['multi', 'extended'])
def test_setup_error_skips_outside_nightly(monkeypatch, test_fn, nightly, error):
    """Without PROTEUS_CI_NIGHTLY=1 the same error skips and names the cause."""
    _set_nightly(monkeypatch, nightly)
    with pytest.raises(pytest.skip.Exception, match='PHOENIX file not found') as info:
        test_fn(Mock(side_effect=error))
    assert 'run failed' in str(info.value)
    assert 'PROTEUS_CI_NIGHTLY=1' in str(info.value)


@pytest.mark.parametrize('nightly', [None, '1'])
def test_successful_run_is_returned(monkeypatch, nightly):
    """A run that starts is handed back unchanged in and outside the nightly."""
    _set_nightly(monkeypatch, nightly)
    run = Mock()
    try:
        runner = std_config._run_std_config(run, num_timesteps=3)
    except pytest.skip.Exception as exc:
        pytest.fail(f'a run that starts was skipped: {exc}')
    assert runner is run.return_value
    run.assert_called_once_with(config_path='input/all_options.toml', num_timesteps=3)


@pytest.mark.parametrize('nightly', [None, '1'])
def test_interrupt_is_never_skipped(monkeypatch, nightly):
    """A KeyboardInterrupt from the run propagates in and outside the nightly."""
    _set_nightly(monkeypatch, nightly)
    run = Mock(side_effect=KeyboardInterrupt)
    with pytest.raises((KeyboardInterrupt, pytest.skip.Exception)) as info:
        std_config._run_std_config(run, num_timesteps=3)
    assert info.type is KeyboardInterrupt
    run.assert_called_once_with(config_path='input/all_options.toml', num_timesteps=3)


HELPFILES = [
    pytest.param({'Time': [0.0, 1.0, 2.0]}, 'F_atm', id='no-flux'),
    pytest.param(
        {'Time': [0.0, 1.0, 2.0], 'F_atm': [1.0] * 3, 'F_int': [1.0] * 3},
        'element mass',
        id='no-element-mass',
    ),
]


@pytest.mark.parametrize(('columns', 'reason'), HELPFILES)
@pytest.mark.parametrize(
    ('nightly', 'outcome'), [('1', pytest.fail.Exception), (None, pytest.skip.Exception)]
)
def test_skip_after_the_run_fails_in_nightly(monkeypatch, nightly, outcome, columns, reason):
    """A helpfile without a column skips in a validator; in the nightly that fails."""
    _set_nightly(monkeypatch, nightly)
    runner = SimpleNamespace(hf_all=pd.DataFrame(columns))
    with pytest.raises((pytest.fail.Exception, pytest.skip.Exception)) as info:
        std_config.test_integration_std_config_multi_timestep(Mock(return_value=runner))
    assert info.type is outcome
    assert reason in str(info.value)
