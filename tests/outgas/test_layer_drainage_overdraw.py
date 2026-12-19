"""Unit tests for the stage bound of the layer drainage in ``proteus.outgas.layer_drainage``.

The second Runge-Kutta stage takes the fluxes of a trial state. Melt that the
first stage moves into a nearly empty node raises that node's permeability, so
the second stage can take more from it than it holds. These tests exercise:

* melt and carried mass of a thin two-node layer, conserved with what leaves it,
* the same over the range of pore melt, contrast, node thickness and step,
* the per-node record of a coupled layer step against the helpfile, per species
  and per element, after every step, for a 100 m surface cell.

See ``docs/How-to/testing.md`` and ``docs/Explanations/test_framework.md``
for the test framework.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from proteus.outgas.common import element_masses_from_species
from proteus.outgas.compaction import darcy_velocity
from proteus.outgas.layer_drainage import compaction_times, drain_mush_layers, node_geometry
from proteus.outgas.trap_bookkeeping import TRAPPED_SPECIES
from proteus.outgas.trapping import run_trapping
from proteus.utils.constants import secs_per_year

from .test_layer_trapping import _config, _hf_all, _hf_row, _interior

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_R_SURF = 6.371e6
_G = 9.8
_GRAIN = 1.0e-2  # 1 cm grains: fast percolation, so a thin node turns over in years
_BOUND = 0.42  # solver porosity of both nodes, constant over the step


def _two_nodes(top, low, drho_low, psi0, years, mush_visc=1.0e12):
    """Drain a layer of two nodes, the upper ``top`` m and the lower ``low`` m thick.

    The upper node has a density contrast of 400 kg/m3, the lower ``drho_low``;
    the tracer carries the pore melt at concentrations 1 and 2. Returns the
    drainage, the node volumes and the tracer at the start.
    """
    r = np.array([_R_SURF - top - low, _R_SURF - top, _R_SURF])
    volume, area, centre = node_geometry(r)
    drho = np.array([drho_low, 400.0])
    gravity = np.full(2, _G)
    layers = [np.array([0, 1])]

    def speed(p, index):
        return darcy_velocity(p, _GRAIN, drho[index], gravity[index], 100.0, buoyancy='mixture')

    psi0 = np.asarray(psi0, dtype=float)
    tracer = np.vstack([psi0, 2.0 * psi0])
    out = drain_mush_layers(
        psi0,
        layers,
        volume,
        area,
        speed,
        compaction_times(layers, r, centre, drho, gravity, mush_visc),
        years * secs_per_year,
        tracer=tracer,
        porosity=np.full(2, _BOUND),
    )
    return out, volume, tracer


@pytest.mark.physics_invariant
def test_a_nearly_empty_thin_node_passes_on_no_more_melt_than_it_holds():
    """Melt and carried mass of a 119 m and a 100 m node equal the start less what left.

    The upper node starts at a pore melt of 0.001 and the lower at 0.37 with a
    contrast of 0.01 kg/m3, so the lower node feeds the upper one slowly and the
    first stage alone sets the sub-step. The upper node fills within the
    sub-step, and its percolation speed, which grows as the square of its pore
    melt, rises about 2000-fold. Without a bound on the second stage the node
    passes on more than it holds; the clip of the negative stock then adds 8.3 %
    of the melt and of each carried row. A 1000 m pair of nodes, which the
    first stage keeps within its bound, conserves to rounding as the control.
    """
    for top, low in ((100.0, 119.0), (1000.0, 1190.0)):
        out, volume, tracer = _two_nodes(top, low, 0.01, [0.37, 0.001], 4000.0)
        melt0 = float(np.dot([0.37, 0.001], volume))
        assert float(np.dot(out.psi, volume)) + out.returned == pytest.approx(melt0, rel=1e-12)
        np.testing.assert_allclose(
            (out.tracer * volume).sum(axis=1) + out.left,
            (tracer * volume).sum(axis=1),
            rtol=1e-12,
        )
        # Drainage happened: a tenth or more of the melt left, not all of it.
        assert 0.1 * melt0 < out.returned < 0.9 * melt0
        assert np.all((out.psi >= 0.0) & (out.psi <= _BOUND))


@pytest.mark.physics_invariant
@settings(max_examples=60, deadline=None, derandomize=True)
@given(
    psi_low=st.floats(0.05, _BOUND),
    psi_top=st.floats(1.0e-4, _BOUND),
    drho_low=st.floats(1.0e-3, 400.0),
    top=st.floats(30.0, 3000.0),
    ratio=st.floats(0.5, 3.0),
    years=st.floats(10.0, 1.0e4),
)
def test_a_two_node_layer_conserves_melt_and_carried_mass(
    psi_low, psi_top, drho_low, top, ratio, years
):
    """Over pore melt, contrast, node thickness and step, nothing is made or lost.

    The pore melt stays within [0, solver porosity], and the melt and both
    carried rows held at the end plus what left the layer top equal what the
    layer held at the start, within 1e-10 of it.
    """
    out, volume, tracer = _two_nodes(top, ratio * top, drho_low, [psi_low, psi_top], years)
    melt0 = float(np.dot([psi_low, psi_top], volume))
    assert float(np.dot(out.psi, volume)) + out.returned == pytest.approx(melt0, rel=1e-10)
    np.testing.assert_allclose(
        (out.tracer * volume).sum(axis=1) + out.left, (tracer * volume).sum(axis=1), rtol=1e-10
    )
    assert np.all((out.psi >= 0.0) & (out.psi <= _BOUND))


def _thin_surface_case():
    """A 79-cell mantle with a 119 m and a 100 m cell at the top, both in the mush.

    The prescribed profiles of the constructed case of the layer drainage: the
    two upper cells at a melt mass fraction of 0.395, the rest liquid, 1 cm
    grains and a matrix of 1e12 Pa s, every trapped species in the melt. The
    phase-boundary melt density of the third basic node from the top sits just
    above the solid density, so the lower mush cell is sealed in the first step.
    """
    cfg = _config()
    cfg.interior_energetics.rfront_loc = 0.4
    cfg.interior_energetics.grain_size = _GRAIN
    cfg.outgas.trap_mush_log10visc = 12.0
    r = np.r_[np.linspace(3.48e6, _R_SURF - 219.0, 78), _R_SURF - 100.0, _R_SURF]
    volume = node_geometry(r)[0]
    x = np.r_[np.full(77, 0.8), 0.395, 0.395]
    interior = _interior(
        x,
        radius=r,
        mass=volume * 3800.0,
        density=np.full(79, 3800.0),
        rho_solid_b=np.full(80, 4000.0),
        rho_melt_b=4000.0 - np.r_[np.full(78, -399.99), 400.0, 400.0],
        g_b=np.full(80, _G),
    )
    interior.rho_melt_b[-3] = 4400.01
    row = _hf_row(x, M_mantle=float(np.sum(interior.mass)))
    species = {sp: (i + 1) * 1.0e17 for i, sp in enumerate(TRAPPED_SPECIES)}
    for name, kg in {**species, **element_masses_from_species(species)}.items():
        for where, share in (('total', 1.0), ('liquid', 1.0), ('atm', 0.0), ('solid', 0.0)):
            row[f'{name}_kg_{where}'] = kg * share
        row[f'{name}_kg_trapped'] = 0.0
    row['Phi_global'] = float(np.average(x, weights=interior.mass))
    return cfg, interior, row, list(species)


@pytest.mark.physics_invariant
def test_the_record_equals_the_helpfile_after_every_step_of_a_thin_surface_cell():
    """Per species and per element, the record holds what the helpfile counts as trapped.

    Three coupled layer steps: the start, which buries the mush, and two of
    4000 yr. In the second the lower mush cell turns from dense to buoyant melt
    (a contrast of +0.005 kg/m3 at its centre) and feeds the 100 m surface
    cell, which the first drained to a pore melt of 0.01. After every step the
    node sums equal the ``_kg_trapped`` columns within 1e-12 of them; a second
    stage that overdraws the surface cell leaves more in the record than in
    the helpfile, 13.6 % of what was trapped before the step.
    """
    cfg, interior, row, species = _thin_surface_case()
    run_trapping(cfg, row, _hf_all(), interior)
    trapped = []
    for contrast in (4400.01, 4399.99):
        interior.rho_melt_b[-3] = contrast
        prev = pd.DataFrame([row])
        row['Time'] += 4000.0
        run_trapping(cfg, row, prev, interior)
        record = {sp: interior.trap_record.trapped(sp) for sp in species}
        helpfile = {sp: row[f'{sp}_kg_trapped'] for sp in species}
        np.testing.assert_allclose(
            [record[sp] for sp in species], [helpfile[sp] for sp in species], rtol=1e-12
        )
        by_element = element_masses_from_species(record)
        for element, kg in by_element.items():
            assert kg == pytest.approx(row[f'{element}_kg_trapped'], rel=1e-12)
        trapped.append(row['H2O_kg_trapped'])
    # The mush buried water, and the second step drained part of it.
    assert 0.0 < trapped[1] < trapped[0] < row['H2O_kg_total']
