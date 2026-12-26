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

from proteus.outgas.trapping import run_trapping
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


def _viscosity(temperature, pressure=0.0):
    """Viscosity of the law [Pa s]."""
    return melt_viscosity(_law(_config()), np.asarray(temperature), np.asarray(pressure))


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
    return row


@pytest.mark.physics_invariant
def test_the_front_drains_with_the_harmonic_mean_of_the_law():
    """Cells 0 to 5 of the front are at 2000 K and the others at 2500 K, so the inverse
    viscosity integrates to 5.5 spacings at 1/eta(2000 K), 1 spacing at the mean of both, and
    4.93 spacings at 1/eta(2500 K). The percolation time goes with the viscosity, so against the
    constant of 100 Pa s it is the harmonic mean / 100. The viscosity at the mean temperature of
    the front, 0.055 Pa s, is out."""
    cells = np.full(_N_BASIC - 1, 2500.0)
    cells[:6] = 2000.0
    stiff, thin = _viscosity([2000.0, 2500.0])
    top = 0.2 * 40.0 / 0.7
    mean = top / (5.5 / stiff + 0.5 * (1.0 / stiff + 1.0 / thin) + (top - 6.5) / thin)
    constant, law = (
        _front_step(_drainage_config()),
        _front_step(_law(_drainage_config()), temp=cells),
    )
    assert law.guard_reason == constant.guard_reason == ''
    assert law.tau_d / constant.tau_d == pytest.approx(mean / 100.0, rel=1e-9)
    assert abs(_viscosity(2240.0) / mean - 1.0) > 0.1
    assert law.f_tl < constant.f_tl


@pytest.mark.physics_invariant
def test_each_mush_node_drains_with_the_law_at_its_own_state():
    """The mush is nodes 6 and 7, one at 2000 K and one at 2500 K. The percolation time of the
    layer follows its top node, 7: it is within 3 % of the time with the constant that this node
    has, and 40 % from that of the other. The water that the mush keeps lies between the 2
    constants, and it changes when the nodes exchange their temperatures; 1 mean viscosity for
    the layer gives the same water both ways."""
    cells = np.full(_N, 2500.0)
    cells[7] = 2000.0
    swapped = cells.copy()
    swapped[6:] = cells[6:][::-1]
    cold_top, hot_top = (_layer_steps(_law(_config()), temp=t) for t in (cells, swapped))
    stiff, thin = (
        _layer_steps(_config(melt_log10visc=np.log10(v))) for v in _viscosity([2000.0, 2500.0])
    )
    assert cold_top['trap_tau_D'] == pytest.approx(stiff['trap_tau_D'], rel=0.03)
    assert hot_top['trap_tau_D'] == pytest.approx(thin['trap_tau_D'], rel=0.03)
    assert stiff['trap_tau_D'] > 1.4 * thin['trap_tau_D']
    for row in (cold_top, hot_top):
        assert thin['H2O_kg_solid'] < row['H2O_kg_solid'] < stiff['H2O_kg_solid']
    assert cold_top['H2O_kg_solid'] != pytest.approx(hot_top['H2O_kg_solid'], rel=5e-3)


@pytest.mark.physics_invariant
def test_cells_of_one_state_drain_as_the_constant_of_the_same_viscosity():
    """All cells at 2000 K and 0 GPa have 0.17920 Pa s, so both schemes give the step of the
    constant with that value, to 1e-9. The default constant of 100 Pa s keeps more melt."""
    eta = float(_viscosity(2000.0))
    assert eta == pytest.approx(0.17920, rel=5e-5)
    layers = [
        _layer_steps(_law(_config()), temp=np.full(_N, 2000.0)),
        _layer_steps(_config(melt_log10visc=np.log10(eta))),
        _layer_steps(_config()),
    ]
    for key in ('trap_tau_D', 'H2O_kg_solid', 'trap_kg_step'):
        assert layers[0][key] == pytest.approx(layers[1][key], rel=1e-9)
        assert layers[0][key] != pytest.approx(layers[2][key], rel=1e-2)
    front = _drainage_config()
    front.interior_energetics.melt_log10visc = np.log10(eta)
    law = _front_step(_law(_drainage_config()), temp=np.full(_N_BASIC - 1, 2000.0))
    assert law.f_tl == pytest.approx(_front_step(front).f_tl, rel=1e-9)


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
        step(config(), temp=cells)
