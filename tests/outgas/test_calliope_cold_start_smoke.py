"""Smoke test: a real CALLIOPE cold start through PROTEUS is reproducible.

``calc_surface_pressures`` runs CALLIOPE's real equilibrium solver from a
cold start (no previous pressures). CALLIOPE draws that start guess from the
global ``np.random``, and the root it returns moves within the solver
tolerance with the guess, so the wrapper seeds the draw.

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip('calliope')

from proteus.interior_chem import redox
from proteus.outgas.calliope import calc_surface_pressures
from tests.outgas._calliope_helpers import (  # noqa: F401
    _cold_start_config,
    _restore_global_rng,
    _surface_pressure_hf_row,
)

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]

# P_surf [bar] of the seeded low-H cold start. At 1 bar sastre27 uses the Hirschmann fit.
_LOW_H_P_SURF = {'fischer': 24.8673, 'hirschmann': 25.0959}
_LOW_H_REL = 1e-4


def _low_h_p_surf():
    """Return the low-H reference pressure [bar] for the selected IW buffer."""
    model = 'hirschmann' if redox.IW_BUFFER == 'sastre27' else redox.IW_BUFFER
    if model not in _LOW_H_P_SURF:
        pytest.fail(f'no pinned low-H P_surf for the IW buffer {model!r}')
    return _LOW_H_P_SURF[model]


def _cold_start(caller_seed, config=None):
    hf_row = _surface_pressure_hf_row()
    np.random.set_state(np.random.RandomState(caller_seed).get_state())
    calc_surface_pressures({'output': '/tmp/test'}, config or _cold_start_config(), hf_row)
    return hf_row


def test_real_cold_start_is_identical_for_any_caller_rng_state(monkeypatch):
    """Two real cold starts under different caller RNG states agree in every
    copied value, and without the wrapper's seed they do not (negative control).

    The seeded root lies within 5 x solver_rtol of the two unseeded ones: each
    root closes the mass balance only to solver_rtol, so two valid roots can
    differ by more than solver_rtol. A sanity bound on the seed, not the physics.
    """
    a, b = _cold_start(1), _cold_start(2)
    assert a['P_surf'] > 0.0
    assert [k for k in a if a[k] != b[k]] == []

    monkeypatch.setattr(np.random, 'seed', lambda *a, **k: None)
    c, d = _cold_start(1), _cold_start(2)
    assert c['P_surf'] != d['P_surf']
    for raw in (c, d):
        assert a['P_surf'] == pytest.approx(
            raw['P_surf'], rel=5 * _cold_start_config().outgas.solver_rtol
        )


def test_cold_start_with_helium_is_identical_for_any_caller_rng_state():
    """With He active CALLIOPE also pre-solves the noble gas from the same
    random stream; two caller RNG states still give identical rows."""
    config = _cold_start_config({'He': True}, He_budget=3.0e16)
    a, b = _cold_start(1, config), _cold_start(2, config)
    assert a['He_bar'] > 0.0
    assert [k for k in a if a[k] != b[k]] == []


def test_failing_solve_draws_the_same_guesses_on_a_rerun(monkeypatch, tmp_path):
    """A solve that exhausts its attempts fails after the same sequence of
    start guesses whatever state the caller's RNG is in, so a rerun of the
    input fails the same way."""
    import calliope.solve as calliope_solve

    config = _cold_start_config()
    config.outgas.calliope.nguess = 3
    config.outgas.calliope.nsolve = 1
    real, draws = calliope_solve.get_initial_pressures, []
    monkeypatch.setattr(
        calliope_solve,
        'get_initial_pressures',
        lambda *a, **k: draws.append(real(*a, **k)) or draws[-1],
    )
    for caller_seed in (1, 2):
        np.random.set_state(np.random.RandomState(caller_seed).get_state())
        with pytest.raises(RuntimeError, match='Could not find solution'):
            calc_surface_pressures(
                {'output': str(tmp_path)}, config, _surface_pressure_hf_row()
            )
    # A cold start and a redraw per failed attempt, first at 3 and then at 30.
    assert len(draws) == 2 * (4 + 31)
    assert draws[:4] == draws[4:8]
    assert draws[:35] == draws[35:]


@pytest.mark.physics_invariant
def test_seeded_low_h_cold_start_returns_the_physical_root(tmp_path, monkeypatch):
    """The low-H root at IW+2 and 1500 K is independent of the CALLIOPE default."""
    import calliope.oxygen_fugacity as fug
    import calliope.solve as solve

    monkeypatch.setattr(fug, 'DEFAULT_FO2_MODEL', 'fischer')
    monkeypatch.setattr(solve, 'DEFAULT_FO2_MODEL', 'fischer')
    config = _cold_start_config()
    config.outgas.fO2_shift_IW = 2.0
    hf_row = _surface_pressure_hf_row()
    budgets = {'H': 1.0e19, 'C': 5.0e19, 'N': 1.0e17, 'S': 1.0e18}
    hf_row.update(T_magma=1500.0, **{f'{e}_kg_total': m for e, m in budgets.items()})
    calc_surface_pressures({'output': str(tmp_path)}, config, hf_row)
    assert hf_row['H2O_bar'] > 0.0
    assert hf_row['H2_bar'] > 0.0
    assert hf_row['P_surf'] == pytest.approx(_low_h_p_surf(), rel=_LOW_H_REL)
    gate = max(budgets.values()) * config.outgas.solver_rtol + config.outgas.mass_thresh
    for e, m in budgets.items():
        held = sum(hf_row[f'{e}_kg_{r}'] for r in ('atm', 'liquid', 'solid'))
        assert abs(held - m) <= gate, e


def test_low_h_pin_follows_the_iw_buffer_and_names_a_buffer_without_a_pin(monkeypatch):
    """The two 1 bar fits have distinct pressure pins. An unknown buffer fails by name."""
    monkeypatch.setattr(redox, 'IW_BUFFER', 'fischer')
    fischer = _low_h_p_surf()
    monkeypatch.setattr(redox, 'IW_BUFFER', 'hirschmann')
    hirschmann = _low_h_p_surf()
    assert hirschmann != pytest.approx(fischer, rel=_LOW_H_REL)
    monkeypatch.setattr(redox, 'IW_BUFFER', 'sastre27')
    assert _low_h_p_surf() == hirschmann
    monkeypatch.setattr(redox, 'IW_BUFFER', 'oneill')
    with pytest.raises(pytest.fail.Exception, match="IW buffer 'oneill'"):
        _low_h_p_surf()


def test_oxygen_budget_exhaustion_preserves_both_limits(monkeypatch, tmp_path):
    """The real oxygen-budget failure identifies the exhausted search and final state."""
    import proteus.outgas.calliope as wrapper

    cfg = _cold_start_config()
    cfg.planet.fO2_source = 'from_O_budget'
    cfg.outgas.calliope.nguess = 3
    cfg.outgas.calliope.nsolve = 1
    row = _surface_pressure_hf_row()
    before = row.copy()
    real, limits = wrapper.equilibrium_atmosphere_authoritative_O, []

    def trace(*args, **kwargs):
        """Record the attempt limits of the oxygen-budget calls."""
        limits.append(kwargs['nguess'])
        return real(*args, **kwargs)

    monkeypatch.setattr(wrapper, 'equilibrium_atmosphere_authoritative_O', trace)
    with pytest.raises(RuntimeError, match='authoritative-O mode') as error:
        calc_surface_pressures({'output': str(tmp_path)}, cfg, row)
    assert limits == [3, 30]
    assert 'Final attempt:' in str(error.value)
    assert 'guess limits 3 and 30' in str(error.value)
    assert row == before
