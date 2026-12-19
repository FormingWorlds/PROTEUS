"""The matrix viscosity the trapping step compacts the mush with.

``proteus.outgas.trap_bookkeeping.mush_viscosity`` resolves it for both schemes: a
positive ``outgas.trap_mush_log10visc`` sets every node; otherwise each node takes the
blended viscosity the interior solver gives on its cells (``interior_o.visc``), and without
that profile the solid phase viscosity ``interior_energetics.solid_log10visc`` stands in.
These tests check the resolution, that the layer step drains with it node by node, and that
the front step drains with its harmonic mean over the front. The doubles come from
``test_layer_trapping.py`` and ``test_trapping.py``. See ``docs/How-to/testing.md`` and
``docs/Explanations/test_framework.md`` for the test framework.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from proteus.outgas import trap_bookkeeping
from proteus.outgas.trap_bookkeeping import mush_viscosity
from proteus.outgas.trapping import run_trapping
from proteus.utils.constants import secs_per_year

from .test_layer_trapping import _N, _X_FREEZE, _config, _hf_all, _hf_row, _interior
from .test_trapping import _N_BASIC, _aragog_interior, _drainage_config
from .test_trapping import _hf_all as _front_all
from .test_trapping import _hf_row as _front_row

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_LOGGER = 'fwl.proteus.outgas.trap_bookkeeping'


@pytest.fixture(autouse=True)
def _fresh_fallback_log(monkeypatch):
    """Each test starts with no fallback cause logged, as a new run does."""
    monkeypatch.setattr(trap_bookkeeping, '_FALLBACK_LOGGED', set())


def _resolver_config(log10visc: float = -1.0, rheology: bool = False):
    """Config double with the fields ``mush_viscosity`` reads; the solid phase is 1e22 Pa s."""
    return SimpleNamespace(
        outgas=SimpleNamespace(trap_mush_log10visc=log10visc),
        interior_energetics=SimpleNamespace(
            solid_log10visc=22.0,
            aragog=SimpleNamespace(rheology=SimpleNamespace(enabled=rheology)),
        ),
    )


@pytest.mark.physics_invariant
def test_a_set_mush_viscosity_overrides_the_solver_profile():
    """``trap_mush_log10visc = 19`` gives 1e19 Pa s at every node, whatever the solver
    gives, and neither the solver's profile nor the solid phase value of 1e22 Pa s."""
    profile = np.geomspace(1.0e18, 1.0e24, 5)
    mu = mush_viscosity(_resolver_config(19.0), profile, 5)
    np.testing.assert_array_equal(mu, np.full(5, 1.0e19))
    assert not np.any(np.isclose(mu, profile, rtol=1e-3))


@pytest.mark.physics_invariant
def test_zero_or_below_takes_the_solver_viscosity_of_each_node(caplog):
    """At 0 and at the default of -1, each node takes the solver's value bit for bit,
    in its order, without a warning; the result is a copy, so the solver's array is
    left as it was when the trapping step changes it."""
    caplog.set_level(logging.WARNING, logger=_LOGGER)
    profile = np.array([3.0e18, 1.0e20, 4.0e21, 2.5e22])
    kept = profile.copy()
    for log10visc in (0.0, -1.0):
        mu = mush_viscosity(_resolver_config(log10visc), profile, 4)
        np.testing.assert_array_equal(mu, kept)
        mu[0] = 1.0
        np.testing.assert_array_equal(profile, kept)
    assert not caplog.records


@pytest.mark.parametrize(
    'profile, rheology, warns',
    [
        (None, False, False),
        (None, True, True),
        (np.full(5, 1.0e20), False, True),
        (np.array([1.0e20, np.nan, 1.0e20, 1.0e20]), False, True),
        (np.array([1.0e20, 0.0, 1.0e20, 1.0e20]), True, True),
    ],
    ids=['absent', 'absent-rheology-on', 'basic-node-size', 'nan', 'zero'],
)
def test_without_a_usable_profile_the_solid_phase_viscosity_stands_in(
    caplog, profile, rheology, warns
):
    """No profile, or one that is mis-sized or not positive and finite, gives 1e22 Pa s,
    ``solid_log10visc``, at every node. That is the solver's solid viscosity when the
    Aragog rheology is off, so only a missing profile with the rheology on, or a
    profile that is present but unusable, warns."""
    caplog.set_level(logging.WARNING, logger=_LOGGER)
    mu = mush_viscosity(_resolver_config(rheology=rheology), profile, 4)
    np.testing.assert_array_equal(mu, np.full(4, 1.0e22))
    assert any('solid_log10visc' in r.getMessage() for r in caplog.records) == warns


def test_each_fallback_cause_warns_once_per_run(caplog):
    """The step falls back on every iteration, so a missing profile with the rheology on
    warns on the first of 3 calls only, and a mis-sized profile, a second cause, warns
    once more; the value stays 1e22 Pa s throughout."""
    caplog.set_level(logging.WARNING, logger=_LOGGER)
    config = _resolver_config(rheology=True)
    for profile in (None, None, None, np.ones(5), np.ones(5)):
        np.testing.assert_array_equal(mush_viscosity(config, profile, 4), np.full(4, 1.0e22))
    messages = [r.getMessage() for r in caplog.records]
    assert [('none for 4' in m, '5 values for 4' in m) for m in messages] == [
        (True, False),
        (False, True),
    ]


def _layer_step(**interior_fields) -> dict:
    """The helpfile row of a first freezing step of the layer scheme, nodes 6 and 7 in the mush."""
    hf_row = _hf_row(_X_FREEZE)
    run_trapping(_config(), hf_row, _hf_all(), _interior(_X_FREEZE, **interior_fields))
    return hf_row


@pytest.mark.physics_invariant
def test_the_layer_step_compacts_the_mush_with_the_solver_viscosity():
    """With the solver at 1e19 and 1e21 Pa s in nodes 6 and 7 and 1e22 Pa s below, the
    matrix time of the mush layer is that of the harmonic mean of the two nodes,
    ``2 / (1e-19 + 1e-21)`` Pa s, over |drho| g L. Discrimination: the solid phase value
    of the double, 1e20 Pa s, makes it 5 times longer, and the profile taken upside
    down, 1e22 Pa s in both nodes, 500 times longer."""
    profile = np.full(_N, 1.0e22)
    profile[6:] = [1.0e19, 1.0e21]
    row = _layer_step(visc=profile)
    g = np.linspace(10.5, 9.8, 2 * _N + 1)[1::2]
    load = 400.0 * float(np.mean(g[6:])) * 2.0 * 3.5e5
    expected = 2.0 / (1.0e-19 + 1.0e-21) / load / secs_per_year
    assert row['trap_tau_s'] == pytest.approx(expected, rel=1e-6)
    assert _layer_step()['trap_tau_s'] > 4.0 * expected
    assert _layer_step(visc=profile[::-1].copy())['trap_tau_s'] > 400.0 * expected


def _two_layer_steps(**interior_fields) -> dict:
    """The helpfile row of a second step of 1e4 yr that holds nodes 6 and 7 in the mush.

    A 1 cm grain and a 0.1 Pa s melt let the matrix, not the permeability, limit
    the drainage of the double at 1e20 Pa s and above.
    """
    config = _config(melt_log10visc=-1.0)
    config.interior_energetics.grain_size = 1.0e-2
    first = _hf_row(_X_FREEZE)
    interior = _interior(_X_FREEZE, **interior_fields)
    run_trapping(config, first, _hf_all(), interior)
    row = dict(first, Time=3.0e4)
    run_trapping(config, row, pd.DataFrame([first]), interior)
    return row


@pytest.mark.physics_invariant
def test_a_uniform_solver_profile_steps_as_the_solid_phase_viscosity():
    """A solver profile of 1e20 Pa s at every node drains the mush bit for bit as the
    double without one, which falls back to ``solid_log10visc = 20``. The solver's matrix sets the drainage: at
    1e18 Pa s the solid keeps under half the water it keeps at 1e20 Pa s, and at
    1e22 Pa s over 5 times as much."""
    fallback = _two_layer_steps()
    uniform = _two_layer_steps(visc=np.full(_N, 1.0e20))
    keys = sorted(k for k in fallback if k.startswith(('trap_', 'H2O_', 'H_', 'O_')))
    assert 'trap_kg_step' in keys and 'H2O_kg_solid' in keys
    np.testing.assert_equal({k: uniform[k] for k in keys}, {k: fallback[k] for k in keys})

    kept = fallback['H2O_kg_solid']
    assert 0.0 < _two_layer_steps(visc=np.full(_N, 1.0e18))['H2O_kg_solid'] < 0.5 * kept
    assert _two_layer_steps(visc=np.full(_N, 1.0e22))['H2O_kg_solid'] > 5.0 * kept


def _front_step(config=None, **interior_fields):
    """A front step on the profile of the front tests: nodes 0 to 11, 800 km thick."""
    interior = _aragog_interior(np.linspace(0.30, 1.0, _N_BASIC))
    for name, value in interior_fields.items():
        setattr(interior, name, value)
    return run_trapping(
        config or _drainage_config(),
        _front_row(M_mantle_solid=2.4e24, gravity=9.8),
        _front_all(M_mantle_solid=2.2e24),
        interior,
    )


@pytest.mark.physics_invariant
def test_the_front_compacts_with_the_harmonic_mean_of_the_solver_viscosity():
    """The front rests on the core-mantle boundary and tops 11.43 node spacings up. The
    solver gives its viscosity on the 40 cells, at their centres: 1e21 Pa s in cells 0 to
    5 and 1e19 Pa s above, with cell 0's value held down to the boundary. The inverse
    viscosity integrates to 5.5 spacings at 1e-21, one over which it rises linearly to
    1e-19 between the centres of cells 5 and 6, and 4.93 at 1e-19, so ``tau_s`` takes
    11.43 spacings over that integral, 2.082e19 Pa s, over |drho| g L. Discrimination:
    the solid phase value of the double, 1e20 Pa s, gives a time 4.8 times longer, the
    profile on the basic nodes would give 1.91e19 Pa s, and the profile taken upside
    down, 1e19 Pa s over the whole front, a time 2.1 times shorter. A set viscosity
    overrides the profile."""
    profile = np.full(_N_BASIC - 1, 1.0e19)
    profile[:6] = 1.0e21
    top = 0.2 * 40.0 / 0.7
    mu = top / (5.5e-21 + 0.5 * (1.0e-21 + 1.0e-19) + (top - 6.5) * 1.0e-19)
    assert mu == pytest.approx(2.082e19, rel=1e-3)
    load = 400.0 * 9.8 * 8.0e5 * secs_per_year
    step = _front_step(visc=profile)
    assert step.guard_reason == ''
    assert step.tau_s == pytest.approx(mu / load, rel=1e-9)
    assert step.tau_s != pytest.approx(1.91e19 / load, rel=1e-2)
    assert _front_step().tau_s == pytest.approx(1.0e20 / load, rel=1e-9)
    assert _front_step().tau_s > 4.0 * step.tau_s
    flipped = _front_step(visc=profile[::-1].copy())
    assert flipped.tau_s == pytest.approx(1.0e19 / load, rel=1e-9)

    config = _drainage_config()
    config.outgas.trap_mush_log10visc = 21.0
    assert _front_step(config, visc=profile).tau_s == pytest.approx(1.0e21 / load, rel=1e-9)


def test_a_front_profile_off_the_cells_falls_back_with_a_warning(caplog):
    """The solver gives its viscosity on the 40 cells between the 41 basic nodes, so a
    profile on the basic nodes is refused: the solid phase value of the double,
    1e20 Pa s, stands in, with a warning."""
    caplog.set_level(logging.WARNING, logger=_LOGGER)
    step = _front_step(visc=np.full(_N_BASIC, 1.0e19))
    load = 400.0 * 9.8 * 8.0e5 * secs_per_year
    assert step.tau_s == pytest.approx(1.0e20 / load, rel=1e-9)
    assert any('41 values for 40 nodes' in r.getMessage() for r in caplog.records)
