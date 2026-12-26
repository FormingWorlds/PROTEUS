"""Validation of the fO2 start mode (``proteus.outgas.fo2_start``) with the real CALLIOPE
and atmodeller (``proteus.outgas.calliope``, ``proteus.outgas.atmodeller``).

Invariants checked: the seed call is the fixed-offset solve with both modules; the first
conserving solve at the same state gives back the start offset; at a melt fraction of 0 the
atmosphere holds the whole O budget, because nothing is dissolved. The budget is the O of the
volatiles less the part that S and N of the melt freed from the silicate.
"""

from __future__ import annotations

import logging

import attrs
import numpy as np
import pytest

from proteus.config._outgas import Calliope, Outgas
from proteus.outgas import fo2_start
from proteus.outgas.calliope import calc_surface_pressures
from proteus.outgas.melt_oxygen import oxygen_budget

from ._from_o_budget_helpers import _earth_hf_row, _make_from_o_budget_config

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(120)]

DIRS = {'output': '/tmp/test'}


def _config(dIW, source='from_O_budget'):
    config = _make_from_o_budget_config(fO2_shift_IW=dIW)
    config.planet.fO2_source = source
    config.planet.elements.O_mode = 'ic_chemistry'
    for name in ('solver_rtol', 'solver_atol', 'mass_thresh'):  # the tolerances of a run
        setattr(config.outgas, name, attrs.fields_dict(Outgas)[name].default)
    config.outgas.calliope.melt_oxygen = attrs.fields_dict(Calliope)['melt_oxygen'].default
    return config


PLOT_FLOOR_DEX = 1e-6  # lowest offset error drawn [dex]


def _solve(config, row):
    np.random.seed(1)
    calc_surface_pressures(DIRS, config, row)
    return row


def _assert_legend_clear(fig):
    """No legend box holds a vertex of a plotted line or marker, and no 2 axis labels
    overlap, in display coordinates."""
    fig.canvas.draw()
    labels = [
        a.get_window_extent() for ax in fig.axes for a in (ax.xaxis.label, ax.yaxis.label)
    ]
    labels = [b for b in labels if b.width > 0]
    for i, b in enumerate(labels):
        assert not any(b.overlaps(c) for c in labels[i + 1 :]), 'axis labels overlap'
    boxes = [leg.get_window_extent() for leg in fig.legends]
    boxes += [ax.get_legend().get_window_extent() for ax in fig.axes if ax.get_legend()]
    for ax in fig.axes:
        for line in ax.get_lines():
            xy = ax.transData.transform(np.column_stack(line.get_data()))
            for b in boxes:
                assert not any(b.contains(x, y) for x, y in xy), line.get_label()


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_conserving_solve_gives_back_the_start_offset(validation_plot, caplog):
    """Start offsets IW-4 to IW+4 at 1800 K, full melt: the seed call equals the
    fixed-offset call bit for bit, and the conserving solve of that O at the same
    state, from a configured offset 0.5 dex off, returns the start offset within
    max(1e-3, 10 fO2_shift_uncertainty), holds the O budget as input, closes O, and
    no call warns.
    Reference: one O budget at one state has one fO2, since O rises with fO2.
    """
    starts = np.array([-4.0, -2.0, 0.0, 2.0, 4.0])
    errors, limits = [], []
    for dIW in starts:
        caplog.clear()
        fixed = _solve(_config(dIW, 'user_constant'), _earth_hf_row(O_kg_total=0.0))
        assert min(fixed['P_surf'], fixed['O_kg_total']) > 0.0
        row = _solve(_config(dIW), _earth_hf_row(O_kg_total=0.0))
        assert {k: row[k] for k in fixed if k in row} == fixed
        fo2_start.store_seed(row)
        budget = oxygen_budget(row)
        assert 0.1 < row['O_kg_from_silicate'] / row['O_kg_seed'] < 0.6  # not a small part
        _solve(_config(dIW + 0.5), row)  # the configured offset is only the first guess
        u = row['fO2_shift_uncertainty']
        assert np.isfinite(u) and u > 0.0
        assert oxygen_budget(row) == pytest.approx(budget, rel=1e-14)  # the budget is input
        with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.fo2_start'):
            fo2_start.check_conserving_call(
                _config(dIW), row, initial=True, prev_uncertainty=u, O_budget=budget
            )
        assert caplog.text == '', dIW
        errors.append(abs(row['fO2_shift_IW_derived'] - dIW))
        limits.append(max(1.0e-3, 10.0 * u))
        assert errors[-1] <= limits[-1], dIW
        assert abs(row['O_res']) <= fo2_start.closure_bound(_config(dIW), row['O_kg_total'])

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 3.6), layout='constrained')
        # Errors near round-off are drawn at the floor, so the plot data is platform-stable.
        ax.semilogy(starts, limits, 's-', label='Warning limit')
        ax.semilogy(starts, np.maximum(errors, PLOT_FLOOR_DEX), 'o', label='Conserving solve')
        ax.set_xlabel('Start offset from IW [dex]')
        ax.set_ylabel('Offset error [dex]')
        ax.set_yticks([1e-7, 1e-5, 1e-3, 1e-1])
        fig.legend(loc='outside lower center', ncols=2)
        _assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'outgas_fo2_start_round_trip')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('dIW', [-4.0, 2.0])
def test_freezing_at_a_fixed_o_budget_puts_all_o_in_the_atmosphere(dIW, validation_plot):
    """Seed at full melt and 1800 K, then solve the same O budget at melt fractions
    down to 0. Each solve closes O; at a melt fraction of 0 the atmospheric O equals
    the budget, since nothing is dissolved and the silicate has its O back. The fixed-offset
    mode at the same states adds or removes O instead, so its atmospheric O at 0 differs.
    """
    phis = np.array([1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.0])
    seed_row = _solve(_config(dIW), _earth_hf_row(O_kg_total=0.0))
    fo2_start.store_seed(seed_row)
    seed, budget = seed_row['O_kg_seed'], oxygen_budget(seed_row)
    kept = {key: seed_row[key] for key in fo2_start.SEED_COLUMNS if key in seed_row}
    derived, atm_start, atm_fixed = [], [], []
    for phi in phis:
        row = _earth_hf_row(O_kg_total=seed) | kept | {'Phi_global': phi}
        row['O_kg_from_silicate'] = seed_row['O_kg_from_silicate']
        _solve(_config(dIW), row)
        assert oxygen_budget(row) == pytest.approx(budget, rel=1e-14)
        assert abs(row['O_res']) <= fo2_start.closure_bound(_config(dIW), row['O_kg_total']), (
            phi
        )
        derived.append(row['fO2_shift_IW_derived'])
        atm_start.append(row['O_kg_atm'] / budget)
        fixed = _earth_hf_row(O_kg_total=0.0)
        fixed['Phi_global'] = phi
        atm_fixed.append(_solve(_config(dIW, 'user_constant'), fixed)['O_kg_atm'] / budget)
    assert derived[0] == pytest.approx(dIW, abs=1e-3)
    # nothing dissolved: the atmosphere holds the budget up to the residual of the solve
    assert abs(atm_start[-1] - 1.0) <= abs(row['O_res']) / budget + 1e-12
    assert row['O_kg_from_silicate'] == 0.0 < 0.3 * budget < seed - budget
    assert np.all(np.diff(atm_start) >= -1e-12)  # O leaves the melt as it freezes
    assert abs(atm_fixed[-1] - 1.0) > 1e-3  # the fixed offset does not keep the budget

    def figure():
        import matplotlib.pyplot as plt

        fig, (top, bottom) = plt.subplots(
            2, 1, figsize=(6.4, 6.0), sharex=True, layout='constrained'
        )
        top.plot(phis, derived, 'o-', label='Start mode')
        top.plot(phis, np.full_like(phis, dIW), '--', label='Fixed offset')
        top.set_ylabel('IW offset [dex]')
        top.locator_params(axis='y', nbins=3)
        bottom.plot(phis, atm_start, 'o-')
        bottom.plot(phis, atm_fixed, '--')
        bottom.set_ylabel('Atm. O / budget')
        bottom.set_xlabel('Melt fraction')
        bottom.set_yticks([0.0, 0.5, 1.0])
        bottom.set_xticks([1.0, 0.5, 0.0])
        bottom.invert_xaxis()
        fig.legend(loc='outside lower center', ncols=2)
        _assert_legend_clear(fig)
        return fig

    validation_plot(
        figure, f'outgas_fo2_start_freezing_iw_{"m" if dIW < 0 else "p"}{abs(dIW):.0f}'
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('dIW', [-2.0, 0.0, 2.0], ids=['IW-2', 'IW+0', 'IW+2'])
def test_atmodeller_seed_call_equals_the_fixed_offset_call(dIW):
    """The atmodeller module call at the seed of the start mode writes the same row as
    the fixed-offset call at the same state, value for value; a 1e-9 dex move of the
    fixed offset changes the O mass, so the comparison resolves a small difference.
    """
    pytest.importorskip('atmodeller')
    import proteus.outgas.atmodeller as wrapper

    from ._atmodeller_fake import make_config, make_row

    def solve(source, shift):
        config = make_config(source, shift=shift)
        config.planet.elements.O_mode = 'ic_chemistry'
        row = make_row(T=2500.0, phi=1.0, H=1e20, C=1e20)
        wrapper.calc_surface_pressures_atmodeller({'output': '/tmp'}, config, row)
        return row

    fixed, seed = solve('user_constant', dIW), solve('from_O_budget', dIW)
    assert seed.keys() == fixed.keys()
    assert {k: seed[k] for k in fixed} == pytest.approx(fixed, rel=0, abs=0, nan_ok=True)
    moved = solve('user_constant', dIW + 1e-9)['O_kg_total']
    assert moved != fixed['O_kg_total'], 'the comparison does not resolve a 1e-9 dex move'
