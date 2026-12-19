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

from proteus.outgas import layer_drainage, node_entry
from proteus.outgas.common import element_masses_from_species
from proteus.outgas.compaction import darcy_velocity
from proteus.outgas.layer_drainage import compaction_times, drain_mush_layers, node_geometry
from proteus.outgas.layer_trapping import _check_record
from proteus.outgas.trap_bookkeeping import TRAPPED_SPECIES
from proteus.outgas.trapping import run_trapping
from proteus.utils.constants import secs_per_year

from .test_layer_trapping import _X_FREEZE, _config, _hf_all, _hf_row, _interior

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
    melt, rises many times. Without a bound on the second stage the node
    passes on more than it holds; the clip of the negative stock then adds 8.3 %
    of the melt and of each carried row. The sub-steps that would overdraw are
    repeated shorter. A 1000 m pair of nodes, which the first stage keeps
    within its bound, conserves to rounding with no repeat as the control.
    """
    for (top, low), drained, repeats in (
        ((100.0, 119.0), 0.1, True),
        ((1000.0, 1190.0), 0.0, False),
    ):
        out, volume, tracer = _two_nodes(top, low, 0.01, [0.37, 0.001], 4000.0)
        melt0 = float(np.dot([0.37, 0.001], volume))
        assert float(np.dot(out.psi, volume)) + out.returned == pytest.approx(melt0, rel=1e-12)
        np.testing.assert_allclose(
            (out.tracer * volume).sum(axis=1) + out.left,
            (tracer * volume).sum(axis=1),
            rtol=1e-12,
        )
        # Drainage happened (a fifth of the melt of the thin pair, under 1 % of
        # the thick one), and only the thin pair repeated a sub-step.
        assert drained * melt0 < out.returned < 0.9 * melt0
        assert (out.repeated > 0) is repeats
        assert np.all((out.psi >= 0.0) & (out.psi <= _BOUND))


@pytest.mark.physics_invariant
def test_a_two_node_layer_conserves_melt_and_carried_mass():
    """Over pore melt, contrast, node thickness and step, nothing is made or lost.

    The pore melt stays within [0, solver porosity], and the melt and both
    carried rows held at the end plus what left the layer top equal what the
    layer held at the start, within 1e-10 of it.
    """
    pytest.importorskip('hypothesis')
    from hypothesis import given, settings
    from hypothesis import strategies as st

    @settings(max_examples=60, deadline=None, derandomize=True)
    @given(
        psi_low=st.floats(0.05, _BOUND),
        psi_top=st.floats(1.0e-4, _BOUND),
        drho_low=st.floats(1.0e-3, 400.0),
        top=st.floats(30.0, 3000.0),
        ratio=st.floats(0.5, 3.0),
        years=st.floats(10.0, 1.0e4),
    )
    def conserves(psi_low, psi_top, drho_low, top, ratio, years):
        out, volume, tracer = _two_nodes(top, ratio * top, drho_low, [psi_low, psi_top], years)
        melt0 = float(np.dot([psi_low, psi_top], volume))
        assert float(np.dot(out.psi, volume)) + out.returned == pytest.approx(melt0, rel=1e-10)
        np.testing.assert_allclose(
            (out.tracer * volume).sum(axis=1) + out.left,
            (tracer * volume).sum(axis=1),
            rtol=1e-10,
        )
        assert np.all((out.psi >= 0.0) & (out.psi <= _BOUND))

    conserves()


def _thin_surface_case(top=100.0):
    """A 79-cell mantle with a ``1.19 top`` and a ``top`` m cell at the surface, both in the mush.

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
    r = np.r_[np.linspace(3.48e6, _R_SURF - 2.19 * top, 78), _R_SURF - top, _R_SURF]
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


def _run_thin_case(top=100.0):
    """The start and two steps of 4000 yr of :func:`_thin_surface_case`; returns its state."""
    cfg, interior, row, species = _thin_surface_case(top)
    run_trapping(cfg, row, _hf_all(), interior)
    for contrast in (4400.01, 4399.99):
        interior.rho_melt_b[-3] = contrast
        prev = pd.DataFrame([row])
        row['Time'] += 4000.0
        run_trapping(cfg, row, prev, interior)
    return interior, row, species


def _arrays(record):
    """Every array of a per-node record, the per-species stores flattened by name."""
    out = {k: v for k, v in vars(record).items() if isinstance(v, np.ndarray)}
    for store in ('crystal', 'pore'):
        out.update({f'{store}_{sp}': v for sp, v in getattr(record, store).items()})
    return out


@pytest.mark.physics_invariant
def test_the_bound_changes_nothing_where_no_second_stage_overdraws(monkeypatch):
    """Without the bound, steps that stay within it give the same record and row bit for bit.

    The 200 m surface cell reaches a second-stage share of 0.43 and the mush of
    the layer fixture far less, so the bound never acts: the record arrays and
    the helpfile row equal those of a run with an infinite bound exactly. The
    100 m cell needs the bound: without it a node ends below zero and the
    drainage stops with an error rather than clip it.
    """
    for case in ('200 m', 'fixture'):
        results = []
        for bound in (layer_drainage.STAGE_SHARE_MAX, np.inf):
            monkeypatch.setattr(layer_drainage, 'STAGE_SHARE_MAX', bound)
            if case == '200 m':
                interior, row, _ = _run_thin_case(200.0)
            else:
                cfg, interior = _config(), _interior(_X_FREEZE)
                row = _hf_row(_X_FREEZE)
                run_trapping(cfg, row, _hf_all(), interior)
            results.append((_arrays(interior.trap_record), dict(row)))
        (a, row_a), (b, row_b) = results
        assert a.keys() == b.keys() and len(a) > 10
        for name in a:
            np.testing.assert_array_equal(a[name], b[name], err_msg=f'{case}: {name}')
        assert row_a == row_b
        assert row_a['H2O_kg_trapped'] > 0.0
    with pytest.raises(RuntimeError, match='left a node at'):
        _run_thin_case(100.0)


@pytest.mark.physics_invariant
def test_a_record_apart_from_the_helpfile_is_reported(caplog):
    """A species whose record and helpfile differ beyond 1e-9 of the larger is named.

    The record of the thin case matches its helpfile, so nothing is reported;
    1e-8 of the water trapped added to one node of the record is reported with
    both masses, and 1e-10 added is not.
    """
    interior, row, _ = _run_thin_case()
    record = interior.trap_record
    caplog.set_level('WARNING', logger='fwl.proteus.outgas.layer_trapping')
    _check_record(record, row)
    assert not caplog.records
    pore = record.pore['H2O'].copy()
    for extra, reported in ((1.0e-10, False), (1.0e-8, True)):
        caplog.clear()
        record.pore['H2O'] = pore.copy()
        record.pore['H2O'][-2] += extra * row['H2O_kg_trapped']
        _check_record(record, row)
        named = [r.getMessage() for r in caplog.records if 'of H2O' in r.getMessage()]
        assert bool(named) is reported
        assert len(caplog.records) == len(named)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_thin_cell_case_converges_with_the_sub_step(monkeypatch, validation_plot):
    """The 100 m case at the production sub-step is within 1e-3 of a sub-step 100 times shorter.

    Self-convergence: the water trapped after the second step at
    ``SUBSTEP_FRACTION`` 0.1, 0.03, 0.01 and 0.003 against 0.001, with the
    record equal to the helpfile within 1e-12 at each. The production sub-step
    lies 1.3e-4 from the reference; the error falls by about 200 from 0.1 to
    0.01, as for a second-order scheme. Without the bound the helpfile ends
    21.8 % below the reference.
    """
    raw = node_entry.drain_mush_layers
    fractions = [0.1, 0.03, 0.01, 0.003, 0.001]
    water, worst = [], []
    for fraction in fractions:
        monkeypatch.setattr(
            node_entry,
            'drain_mush_layers',
            lambda *a, f=fraction, **k: raw(
                *a, **{**k, 'substep_fraction': f, 'max_substeps': 10**6}
            ),
        )
        interior, row, species = _run_thin_case()
        water.append(row['H2O_kg_trapped'])
        worst.append(
            max(
                abs(interior.trap_record.trapped(sp) / row[f'{sp}_kg_trapped'] - 1.0)
                for sp in species
            )
        )
    error = np.abs(np.array(water[:-1]) / water[-1] - 1.0)
    assert error[0] < 1.0e-3
    assert max(worst) < 1.0e-12
    # Second order: a tenth of the sub-step gives about a hundredth of the error.
    assert 30.0 < error[0] / error[2] < 1000.0

    def figure():
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.2))
        ax1.loglog(fractions[:-1], error, 'o-', mfc='none', label='layer drainage')
        ax1.loglog(
            fractions[:-1],
            error[0] * (np.array(fractions[:-1]) / 0.1) ** 2,
            '--',
            label='second order',
        )
        ax1.axhline(1.0e-3, color='C2', alpha=0.5, label='tolerance')
        ax1.set_ylim(1.0e-8, 1.0e-2)
        ax1.set_ylabel('error in water')
        ax1.legend(fontsize=8, loc='lower right')
        ax2.semilogx(fractions, np.maximum(worst, 1e-17), 'o-', mfc='none')
        ax2.axhline(1.0e-12, color='C2', alpha=0.5)
        ax2.set_yscale('log')
        ax2.set_ylim(1.0e-16, 1.0e-11)
        ax2.set_ylabel('record error')
        for ax in (ax1, ax2):
            ax.set_xlabel('sub-step fraction')
            ax.minorticks_off()
        fig.tight_layout()
        fig.canvas.draw()
        box = ax1.get_legend().get_window_extent()
        for line in ax1.get_lines()[:2]:
            points = line.get_transform().transform(line.get_xydata())
            assert box.count_contains(points) == 0, line.get_label()
        return fig

    validation_plot(figure, 'layer_drainage_thin_cell_convergence')
