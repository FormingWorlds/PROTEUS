"""The standard-configuration test fails in the nightly and skips elsewhere.

A missing module or data file must not turn the nightly standard-configuration
run into a skip: with ``PROTEUS_CI_NIGHTLY=1`` the setup error propagates, and
without it the test skips so that a local run without the modules stays green.
"""

from __future__ import annotations

import pytest

from tests.integration import test_integration_std_config as std_config

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

PHOENIX_ERROR = 'PHOENIX file not found: LTE_T05800_logg4.50 (offline mode).'
ERRORS = [
    FileNotFoundError(PHOENIX_ERROR),
    ImportError(PHOENIX_ERROR),
    RuntimeError(PHOENIX_ERROR),
]


def _failing_run(error, calls):
    """Return a run factory that records its arguments and raises ``error``."""

    def run(**kwargs):
        calls.append(kwargs)
        raise error

    return run


@pytest.mark.parametrize('error', ERRORS, ids=lambda e: type(e).__name__)
@pytest.mark.parametrize(
    ('test_fn', 'expected'),
    [
        (std_config.test_integration_std_config_multi_timestep, (3, 1e4)),
        (std_config.test_integration_std_config_extended_run, (5, 1e5)),
    ],
)
def test_setup_error_fails_in_nightly(monkeypatch, test_fn, expected, error):
    """With PROTEUS_CI_NIGHTLY=1 the setup error propagates instead of a skip."""
    monkeypatch.setenv('PROTEUS_CI_NIGHTLY', '1')
    calls = []
    # Skipped derives from BaseException, so pytest.raises alone would let it through.
    try:
        test_fn(_failing_run(error, calls))
    except pytest.skip.Exception as exc:
        pytest.fail(f'nightly run skipped instead of failing: {exc}')
    except type(error) as exc:
        assert exc is error
    assert calls == [
        {
            'config_path': 'input/all_options.toml',
            'num_timesteps': expected[0],
            'max_time': expected[1],
            'min_time': 1e2,
        }
    ]


@pytest.mark.parametrize('error', ERRORS, ids=lambda e: type(e).__name__)
@pytest.mark.parametrize('nightly', [None, '0', ''])
def test_setup_error_skips_outside_nightly(monkeypatch, nightly, error):
    """Without PROTEUS_CI_NIGHTLY=1 the same error skips and names the cause."""
    if nightly is None:
        monkeypatch.delenv('PROTEUS_CI_NIGHTLY', raising=False)
    else:
        monkeypatch.setenv('PROTEUS_CI_NIGHTLY', nightly)
    with pytest.raises(pytest.skip.Exception, match='PHOENIX file not found') as info:
        std_config.test_integration_std_config_multi_timestep(_failing_run(error, []))
    assert 'PROTEUS_CI_NIGHTLY' in str(info.value)


@pytest.mark.parametrize('nightly', [None, '1'])
def test_successful_run_is_returned(monkeypatch, nightly):
    """A run that starts is handed back unchanged in and outside the nightly."""
    if nightly is None:
        monkeypatch.delenv('PROTEUS_CI_NIGHTLY', raising=False)
    else:
        monkeypatch.setenv('PROTEUS_CI_NIGHTLY', nightly)
    runner = object()
    calls = []

    def run(**kwargs):
        calls.append(kwargs)
        return runner

    assert std_config._run_std_config(run, num_timesteps=3) is runner
    assert calls == [{'config_path': 'input/all_options.toml', 'num_timesteps': 3}]
