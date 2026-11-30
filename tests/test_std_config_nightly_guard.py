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


def _failing_run(**kwargs):
    """Stand in for the run factory and raise the offline PHOENIX error."""
    raise FileNotFoundError(PHOENIX_ERROR)


@pytest.mark.parametrize(
    'test_fn',
    [
        std_config.test_integration_std_config_multi_timestep,
        std_config.test_integration_std_config_extended_run,
    ],
)
def test_setup_error_fails_in_nightly(monkeypatch, test_fn):
    """With PROTEUS_CI_NIGHTLY=1 the PHOENIX error propagates instead of a skip."""
    monkeypatch.setenv('PROTEUS_CI_NIGHTLY', '1')
    # Skipped derives from BaseException, so pytest.raises alone would let it through.
    try:
        test_fn(_failing_run)
    except pytest.skip.Exception as exc:
        pytest.fail(f'nightly run skipped instead of failing: {exc}')
    except FileNotFoundError as exc:
        assert str(exc) == PHOENIX_ERROR
    else:
        pytest.fail('the setup error was swallowed')


@pytest.mark.parametrize('nightly', [None, '0', ''])
def test_setup_error_skips_outside_nightly(monkeypatch, nightly):
    """Without PROTEUS_CI_NIGHTLY=1 the same error skips and names the cause."""
    if nightly is None:
        monkeypatch.delenv('PROTEUS_CI_NIGHTLY', raising=False)
    else:
        monkeypatch.setenv('PROTEUS_CI_NIGHTLY', nightly)
    with pytest.raises(pytest.skip.Exception, match='PHOENIX file not found') as info:
        std_config.test_integration_std_config_multi_timestep(_failing_run)
    assert 'PROTEUS_CI_NIGHTLY' in str(info.value)
