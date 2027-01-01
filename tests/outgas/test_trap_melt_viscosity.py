"""The melt viscosity that the pore melt of the mush drains with, in both trapping schemes.

With ``interior_energetics.melt_viscosity = 'mgsio3'`` each cell of the interior has the
viscosity of the law at its own temperature and pressure. The layer scheme drains each node with
the value of the node, and the front scheme with the harmonic mean over the front. The doubles
come from ``test_layer_trapping.py`` and ``test_trapping.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from proteus.interior_energetics.common import Interior_t
from proteus.outgas.compaction import BRANCH_FALLBACK, darcy_velocity
from proteus.outgas.trapping import run_trapping
from proteus.utils.constants import secs_per_year
from proteus.utils.melt_viscosity import melt_viscosity

from .test_layer_trapping import _N, _X_FREEZE, _config, _hf_all, _hf_row, _interior
from .test_trapping import _N_BASIC, _aragog_interior, _drainage_config
from .test_trapping import _hf_all as _front_all
from .test_trapping import _hf_row as _front_row

pytest.importorskip('aragog.rheology_melt')

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]


def _law(config):
    """``config`` with the melt viscosity law."""
    config.interior_energetics.melt_viscosity = 'mgsio3'
    return config


def _viscosity(temperature, pressure):
    """Viscosity of the law [Pa s] at a temperature [K] and a pressure [Pa]."""
    return melt_viscosity(_law(_config()), temperature, pressure)


def _front_step(config, **cells):
    """A front step on the profile of the front tests: the front tops 11.43 of 40 cells."""
    interior = _aragog_interior(np.linspace(0.30, 1.0, _N_BASIC))
    vars(interior).update(cells)
    row = _front_row(M_mantle_solid=2.4e24, gravity=9.8)
    return run_trapping(config, row, _front_all(M_mantle_solid=2.2e24), interior)


def _layer_steps(config, **cells) -> dict:
    """The helpfile row of a second step of 1e4 yr that holds nodes 6 and 7 in the mush."""
    first = _hf_row(_X_FREEZE)
    interior = _interior(_X_FREEZE, **cells)
    run_trapping(config, first, _hf_all(), interior)
    row = dict(first, Time=3.0e4)
    run_trapping(config, row, pd.DataFrame([first]), interior)
    row['psi_top'] = float(interior.trap_record.psi[-1])
    return row


@pytest.mark.physics_invariant
def test_the_front_drains_with_the_harmonic_mean_of_the_law():
    """Cells 0 to 5 of the front are at 2300 K and 60 GPa and the others at 2500 K and 25 GPa, so
    the inverse viscosity integrates to 5.5 spacings at 1/eta of the first state, 1 spacing at
    the mean of both, and 4.93 spacings at 1/eta of the second. The percolation time goes with
    the viscosity, so against the constant of 100 Pa s it is the harmonic mean / 100. The
    arithmetic mean, and the viscosity at a pressure of 0 or in bar, are out."""
    pressure = np.full(_N_BASIC - 1, 25e9)
    pressure[:6] = 60e9
    temperatures = np.full(_N_BASIC - 1, 2500.0)
    temperatures[:6] = 2300.0
    stiff, thin = _viscosity(np.array([2300.0, 2500.0]), np.array([60e9, 25e9]))
    top = 0.2 * 40.0 / 0.7
    mean = top / (5.5 / stiff + 0.5 * (1.0 / stiff + 1.0 / thin) + (top - 6.5) / thin)
    constant = _front_step(_drainage_config())
    law = _front_step(_law(_drainage_config()), pres=pressure, temp_melt=temperatures)
    assert law.guard_reason == constant.guard_reason == ''
    assert law.tau_d / constant.tau_d == pytest.approx(mean / 100.0, rel=1e-9)
    assert stiff > 2.0 * thin and abs(0.5 * (stiff + thin) / mean - 1.0) > 0.1
    assert max(_viscosity(2500.0, np.array([0.0, 6e5]))) < 0.5 * mean
    assert law.f_tl < constant.f_tl


@pytest.mark.physics_invariant
@pytest.mark.parametrize('hot_pressure', [135e9, 100e9])
def test_each_mush_node_drains_with_the_law_at_its_own_state(hot_pressure):
    """Each node drains at its own temperature and pressure. The diagnostic
    time is the layer thickness divided by the speed at the top after drainage.
    Exchanging the states changes the amount of water the layer retains."""
    cells, pres = np.full(_N, 2500.0), np.full(_N, hot_pressure)
    cells[7], pres[7] = 2100.0, 135e9
    swapped = cells.copy()
    swapped[6:] = cells[6:][::-1]
    swapped_p = pres.copy()
    swapped_p[6:] = pres[6:][::-1]
    cold_top = _layer_steps(_law(_config()), temp_melt=cells, pres=pres)
    hot_top = _layer_steps(_law(_config()), temp_melt=swapped, pres=swapped_p)
    stiff, thin = (
        _layer_steps(_config(melt_log10visc=np.log10(v)))
        for v in _viscosity(np.array([2100.0, 2500.0]), np.array([135e9, hot_pressure]))
    )
    # Top node 7: each value is the mean of its 2 boundaries in _interior.
    rho_s, rho_l, gravity = 3825.0, 3425.0, 9.84375  # [kg m-3], [kg m-3], [m s-2]
    thickness = 7e5  # mush, nodes 6 and 7 [m]
    # Porosity of node 7 at its melt mass fraction of 0.4, the bound on its pore melt.
    phi = 0.4 * rho_s / (0.4 * rho_s + 0.6 * rho_l)
    for row, t, p in ((cold_top, 2100.0, 135e9), (hot_top, 2500.0, hot_pressure)):
        porosity = min(row['psi_top'], phi)
        speed = darcy_velocity(
            porosity, 1e-3, rho_s - rho_l, gravity, _viscosity(t, p), buoyancy='mixture'
        )
        assert row['trap_tau_D'] == pytest.approx(thickness / speed / secs_per_year, rel=1e-10)
    if hot_pressure == pres[7]:  # both nodes at 1 pressure
        assert cold_top['trap_tau_D'] == pytest.approx(stiff['trap_tau_D'], rel=0.05)
        assert hot_top['trap_tau_D'] == pytest.approx(thin['trap_tau_D'], rel=0.05)
    assert stiff['trap_tau_D'] > 20.0 * thin['trap_tau_D']
    for row in (cold_top, hot_top):
        assert thin['H2O_kg_solid'] < row['H2O_kg_solid'] < stiff['H2O_kg_solid']
    assert cold_top['H2O_kg_solid'] != pytest.approx(hot_top['H2O_kg_solid'], rel=0.1)


@pytest.mark.physics_invariant
def test_cells_of_one_state_drain_as_the_constant_of_the_same_viscosity():
    """All cells at 5944 K and 135 GPa have 0.013666 Pa s, so both schemes give the step of the
    constant with that value. The default constant of 100 Pa s keeps more melt."""
    log10_eta = np.log10(0.013666)  # the 5 digits of a separate evaluation of the formula
    T, P = 5944.0, 135e9
    law = _layer_steps(_law(_config()), temp=np.full(_N, T), pres=np.full(_N, P))
    matched = _layer_steps(_config(melt_log10visc=log10_eta))
    default = _layer_steps(_config())
    for key in ('trap_tau_D', 'H2O_kg_solid', 'trap_kg_step'):
        assert law[key] == pytest.approx(matched[key], rel=5e-5)
        assert law[key] != pytest.approx(default[key], rel=1e-2)
    front = _drainage_config()
    front.interior_energetics.melt_log10visc = log10_eta
    n = _N_BASIC - 1
    law = _front_step(_law(_drainage_config()), temp=np.full(n, T), pres=np.full(n, P))
    assert law.f_tl == pytest.approx(_front_step(front).f_tl, rel=5e-5)


def test_a_cell_without_a_temperature_stops_the_step():
    """A NaN in the cell temperatures raises in both schemes; the constant does not read them."""
    for step, config, n in (
        (_layer_steps, _config, _N),
        (_front_step, _drainage_config, _N_BASIC - 1),
    ):
        cells = np.full(n, 2500.0)
        cells[-1] = np.nan
        with pytest.raises(RuntimeError, match='no viscosity'):
            step(_law(config()), temp=cells)
        assert step(config(), temp=cells) == step(config())


@pytest.mark.physics_invariant
@pytest.mark.parametrize('law', ['constant', 'mgsio3'])
@pytest.mark.parametrize('bad', [-1.0, np.nan, np.inf, 1.01])
@pytest.mark.parametrize('layers', [False, True])
def test_bad_previous_melt_fraction_cannot_change_the_reservoirs(layers, bad, law):
    """The mass that held the dissolved gas must be known before any transfer."""
    if layers:
        config, row, prev = _config(), _hf_row(_X_FREEZE), _hf_all()
        interior = _interior(_X_FREEZE)
    else:
        config, row, prev = _drainage_config(), _front_row(), _front_all()
        interior = _aragog_interior(np.linspace(0.30, 1.0, _N_BASIC))
    config.interior_energetics.melt_viscosity = law
    prev.loc[0, 'Phi_global'] = bad
    before = row.copy()
    with pytest.raises(RuntimeError, match='melt fraction'):
        run_trapping(config, row, prev, interior)
    assert row == before


@pytest.mark.physics_invariant
@pytest.mark.parametrize('law', ['constant', 'mgsio3'])
@pytest.mark.parametrize('bad', [-1.0, np.nan, np.inf])
@pytest.mark.parametrize(
    'where, name',
    [
        ('row', 'M_mantle'),
        ('row', 'Phi_global'),
        ('previous', 'M_mantle'),
        ('previous', 'trap_Phi_ocean'),
        ('node', 'mass'),
        ('node', 'phi'),
    ],
)
def test_a_bad_mass_or_melt_fraction_stops_the_layers_before_drainage(where, name, bad, law):
    """A mass is finite and above 0 and a melt fraction lies in 0 to 1, in the 2 rows and at each
    node, for each choice of the viscosity. The reservoirs keep their values."""
    row, previous, interior = _hf_row(_X_FREEZE), _hf_all(), _interior(list(_X_FREEZE))
    if where == 'node':
        getattr(interior, name)[6] = bad
    elif where == 'row':
        row[name] = bad
    else:
        previous.loc[0, name] = bad
    before = row.copy()
    config = _config()
    config.interior_energetics.melt_viscosity = law
    with pytest.raises(RuntimeError, match='mass|melt fraction'):
        run_trapping(config, row, previous, interior)
    assert row == before
    assert interior.trap_record is None


def test_an_interior_without_a_solve_takes_the_fallback_with_each_viscosity():
    """The first solve after a resume can be skipped. The interior then has zero masses and no
    phase densities, so the step traps at the partition coefficients alone, as documented."""
    rows = []
    for law in ('constant', 'mgsio3'):
        config, row = _config(), _hf_row(_X_FREEZE)
        config.interior_energetics.melt_viscosity = law
        step = run_trapping(config, row, _hf_all(), Interior_t(_N + 1))
        assert step.branch == BRANCH_FALLBACK
        rows.append(row)
    assert rows[0] == rows[1]
    assert rows[0]['H2O_kg_solid'] > 0.0


@pytest.mark.parametrize('law', ['constant', 'mgsio3'])
def test_a_melt_fraction_1_rounding_error_above_1_is_molten(law):
    """A mass-weighted mean of ones can exceed 1 by a rounding error, which is no fault. An
    excess of 1e-8 is one."""
    config = _config()
    config.interior_energetics.melt_viscosity = law
    rows = []
    for phi in (1.0, 1.0 + 2.0**-52):
        previous = _hf_all()
        previous.loc[0, 'Phi_global'] = phi
        rows.append(_hf_row(_X_FREEZE))
        run_trapping(config, rows[-1], previous, _interior(_X_FREEZE))
    assert rows[0]['H2O_kg_solid'] > 0.0
    assert rows[1]['H2O_kg_solid'] == pytest.approx(rows[0]['H2O_kg_solid'], rel=1e-12)
    previous.loc[0, 'Phi_global'] = 1.0 + 1e-8
    with pytest.raises(RuntimeError, match='global melt fraction'):
        run_trapping(config, _hf_row(_X_FREEZE), previous, _interior(_X_FREEZE))
