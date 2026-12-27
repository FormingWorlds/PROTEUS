"""Validation of the fO2 start mode: the O budget of one seed, solved from 1500 to 4500 K.

Module under test: ``proteus.outgas.wrapper`` with the real CALLIOPE and atmodeller. Each state
is row 0 of a run that starts at a fixed IW offset (1 and 5 Earth masses, IW-4, IW+0, IW+2),
stored in ``tests/data/outgas/fo2_start_states.json``. The start mode seeds the O budget at
the start state; the same O budget is then solved at each temperature of the sweep, with all else
of the row fixed. The budget is the O of the volatiles less the part that S and N of the melt
freed from the silicate (CALLIOPE; the 5 Earth-mass states hold S and N). Every bound comes from the seed state and the module's own constants.
See ``docs/Validation/outgas/fo2_start.md``.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('atmodeller')
pytest.importorskip('calliope')

pytestmark = [pytest.mark.slow, pytest.mark.timeout(1800)]

ROOT = Path(__file__).resolve().parents[2]
STATES = json.loads((ROOT / 'tests' / 'data' / 'outgas' / 'fo2_start_states.json').read_text())
T_SWEEP = np.arange(1500.0, 4501.0, 250.0)
# mol O2 that oxidises 1 mol of each reductant to H2O, CO2, SO2 and N2, and the mol H2O it makes
O2_DEMAND = {'H2': 0.5, 'CO': 0.5, 'CH4': 2.0, 'S2': 2.0, 'H2S': 1.5, 'NH3': 0.75}
H2O_MADE = {'H2': 1.0, 'CH4': 2.0, 'H2S': 1.0, 'NH3': 1.5}
LIGHT = ('H2O', 'N2', 'He', 'Ne')  # gases lighter than O2
REGIME_B = {'V_m1_call_A_IWp0', 'V_m1_call_A_IWp2', 'V_m1_atmo_A_IWp2'}
REGIME_A_SLACK = 1e-3  # [dex]
SLOPE_MARGIN = 0.1
# two solves of one O mass agree to 10 times the root x tolerance (solver_atol 1e-6) in CALLIOPE
SOLVE_TOL = {'calliope': 1e-5, 'atmodeller': 1e-9}
# CALLIOPE root tolerance of the sweep: a tolerance of 1e-11 moves the curves by less than 1e-11 dex,
# inside the plot check (1e-6 of a line's range); the default 1e-6 moves them by 1.5e-7 dex
SWEEP_XTOL = 1e-10
SOSSI_T = 2173.0  # reference temperature of Sossi et al. 2020 [K]


def _case(state, tmp_path):
    """Config and row of a stored state; the seed is made at the start state."""
    from proteus.config import read_config_object
    from proteus.utils.coupler import ZeroHelpfileRow
    from proteus.utils.helper import recursive_setattr

    config = read_config_object(ROOT / state['base'])
    for key, value in state['overrides'].items():
        recursive_setattr(config, key, value)
    config.planet.fO2_source = 'from_O_budget'  # the stored runs held the offset fixed
    config.planet.elements.O_seed_at = 'start'
    return {'output': str(tmp_path)}, config, ZeroHelpfileRow() | state['row']


def _iw():
    """The IW buffer of both modules in PROTEUS."""
    from calliope.oxygen_fugacity import OxygenFugacity

    from proteus.outgas.atmodeller import IW_BUFFER

    return OxygenFugacity(IW_BUFFER)


def _log10_k(module):
    """log10 K(T) of H2O = H2 + 0.5 O2 and CO2 = CO + 0.5 O2 from the module's own data."""
    if module == 'calliope':
        from calliope.chemistry import ModifiedKeq

        h2, co = ModifiedKeq('janaf_H2'), ModifiedKeq('janaf_CO')
        return lambda T: (h2.callmodel(T)[0], co.callmodel(T)[0])
    from atmodeller.database import Database
    from atmodeller.sci_utils import GAS_CONSTANT

    gas = {
        s: Database.default().get_end_member(s, 'gas') for s in ('H2O', 'H2', 'CO2', 'CO', 'O2')
    }

    def k(T):
        g = {s: float(p.gibbs_energy(T)) for s, p in gas.items()}
        dg = (g['H2'] + 0.5 * g['O2'] - g['H2O'], g['CO'] + 0.5 * g['O2'] - g['CO2'])
        return tuple(-x / (GAS_CONSTANT * T * math.log(10.0)) for x in dg)

    return k


def _sweep(state, tmp_path):
    """The seed row and the solved row of each temperature of the sweep."""
    from proteus.outgas.wrapper import calc_target_elemental_inventories, run_outgassing

    dirs, config, row0 = _case(state, tmp_path)
    if config.outgas.module == 'calliope':
        config.outgas.solver_atol = config.outgas.solver_rtol = SWEEP_XTOL
    seed = row0.copy()
    calc_target_elemental_inventories(dirs, config, seed)
    run_outgassing(dirs, config, seed, initial=True)
    rows, guess = {}, config.outgas.fO2_shift_IW
    for T in T_SWEEP:
        row = row0 | {'T_magma': float(T), 'fO2_shift_IW_derived': guess}
        row |= {key: seed[key] for key in ('O_kg_seed', 'O_kg_seed_from_silicate')}
        calc_target_elemental_inventories(dirs, config, row)
        run_outgassing(dirs, config, row, initial=True)
        rows[float(T)] = row
        guess = row['fO2_shift_IW_derived']
    return config, seed, rows


def _o_at_iw_p12(state, tmp_path, T):
    """O budget [kg] that a fixed-offset solve of the state holds at IW+12 and ``T`` [K]."""
    from proteus.outgas.melt_oxygen import oxygen_budget

    dirs, config, row = _case(state, tmp_path)
    config.outgas.fO2_shift_IW = 12.0
    top = _solve(dirs, config, row | {'T_magma': T}, 'user_constant')
    return oxygen_budget(top)


def _regime_b_bound(seed, module):
    """Largest drop of log10 fO2 below T0 at a fixed melt fraction, from the seed state only:
    the O2 that the reductants can take, the mean molar mass of the gas that is left (light
    products in the gas, heavy ones in the melt) and, for atmodeller, the gravity of a planet
    whose melt mass can fall to zero. None when the reductants can take all the O2."""
    from proteus.interior_struct.common import stored_dissolved_target
    from proteus.utils.constants import element_mmw, vol_list

    mu = {
        'O2': 2 * element_mmw['O'],
        'H2O': 2 * element_mmw['H'] + element_mmw['O'],
        'N2': 2 * element_mmw['N'],
    }
    n_o2 = seed['O2_mol_atm']
    demand = sum(
        f * (seed[f'{s}_mol_atm'] + seed[f'{s}_mol_liquid']) for s, f in O2_DEMAND.items()
    )
    demand += seed['C_kg_condensed'] / element_mmw['C']
    n_min = n_o2 - demand
    if n_min <= 0.0:
        return None
    h2o = sum(f * (seed[f'{s}_mol_atm'] + seed[f'{s}_mol_liquid']) for s, f in H2O_MADE.items())
    n2 = 0.5 * (seed['NH3_mol_atm'] + seed['NH3_mol_liquid'])
    n_light = sum(seed.get(f'{s}_mol_atm', 0.0) for s in LIGHT)
    m_light = sum(seed.get(f'{s}_kg_atm', 0.0) for s in LIGHT)
    mu_min = (mu['O2'] * n_min + m_light + mu['H2O'] * h2o + mu['N2'] * n2) / (
        n_min + n_light + h2o + n2
    )
    gravity = 0.0
    if module == 'atmodeller':
        m_dry = seed['M_int'] - stored_dissolved_target(seed)
        gravity = math.log10(1.0 + sum(seed[f'{s}_kg_liquid'] for s in vol_list) / m_dry)
    return gravity + math.log10(n_o2 / n_min) + math.log10(seed['atm_kg_per_mol'] / mu_min)


def _check(state, config, seed, rows):
    """Assert the bounds of one sweep; return its offsets and log10 fO2 for the plot."""
    from proteus.outgas.fo2_start import closure_bound
    from proteus.outgas.melt_oxygen import oxygen_budget

    module, name = config.outgas.module, state['name']
    iw, log10_k = _iw(), _log10_k(module)
    T0, start = seed['T_magma'], config.outgas.fO2_shift_IW
    T = np.array(sorted(rows))
    assert T.tolist() == T_SWEEP.tolist(), name
    shift = np.array([rows[t]['fO2_shift_IW_derived'] for t in T])
    lf = shift + np.array([iw(t) for t in T])
    budget = oxygen_budget(seed)
    for t in T:  # every solve holds the seed O budget
        assert abs(rows[t]['O_res']) <= closure_bound(config, rows[t]['O_kg_total']), (name, t)
        assert oxygen_budget(rows[t]) == pytest.approx(budget, rel=1e-13), (name, t)
        assert rows[t]['O_kg_seed'] == seed['O_kg_seed'], (name, t)
        held = sum(rows[t][f'O_kg_{r}'] for r in ('atm', 'liquid', 'condensed'))
        assert held - rows[t]['O_kg_from_silicate'] == pytest.approx(budget, rel=1e-5), (
            name,
            t,
        )
    # the O2 pressure of the gas is the fO2 of the buffer plus the derived offset
    log_p = np.log10([rows[t]['O2_bar'] for t in T])
    assert log_p == pytest.approx(lf, abs=1e-6), (name, log_p - lf)
    # neighbours: d log10 fO2 / d(1/T) between 2 d log10 K / d(1/T) of the steeper couple and 0
    x = 1.0 / T
    steep = np.array(
        [
            2.0 * min((b - a) / (x2 - x1) for a, b in zip(log10_k(t1), log10_k(t2)))
            for t1, t2, x1, x2 in zip(T[:-1], T[1:], x[:-1], x[1:])
        ]
    )
    slope = np.diff(lf) / np.diff(x)
    assert np.all(slope >= (1.0 + SLOPE_MARGIN) * steep), (name, slope, steep)
    assert np.all(slope <= -SLOPE_MARGIN * steep), (name, slope, steep)
    bound = _regime_b_bound(seed, module)
    assert (bound is not None) == (name in REGIME_B), (name, bound)
    if bound is not None:  # the O2 left after the reductants pins fO2
        f0 = seed['fO2_shift_IW_derived'] + iw(T0)
        assert np.max(f0 - lf[T < T0]) <= bound, (name, f0 - lf, bound)
    if start == -4.0:  # the gas couples keep their ratio: the offset follows 2 log10 K - IW
        k0, hot = log10_k(T0), T >= 2500.0
        pred = [
            np.array([2.0 * (log10_k(t)[i] - k0[i]) - (iw(t) - iw(T0)) for t in T[hot]])
            for i in (0, 1)
        ]
        gap = np.abs(shift[hot] - start - pred[0])
        assert np.all(gap <= np.abs(pred[1] - pred[0]) + REGIME_A_SLACK), (name, gap, pred)
    return T, shift - start, lf


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('mass', [1, 5])
def test_one_o_budget_across_temperature_keeps_the_bounds_of_its_seed(
    mass, tmp_path, validation_plot
):
    """Validation: the O budget of a seed at the start state, solved at 1500 to 4500 K with all
    else fixed, holds the seed O mass in every solve; between neighbouring temperatures
    d log10 fO2 / d(1/T) lies between 0 (O2-pinned) and 2 d log10 K / d(1/T) of the steeper of
    H2O = H2 + 0.5 O2 and CO2 = CO + 0.5 O2 (buffer-tracking), within 10 percent; where the
    O2 at the seed exceeds the O2 the reductants can take, log10 fO2 drops below T0 by at most
    the bound of that seed; the O2 pressure is the IW buffer plus the derived offset, and the
    1 Earth-mass CALLIOPE state at IW+2 needs an offset above IW+12 at 1500 K; at IW-4 from
    2500 K the offset follows the H2O line within the gap to the CO2 line plus 1e-3 dex. The
    slope range: a gas couple at a fixed ratio gives
    log10 fO2 = 2 log10 K + const, a fixed fO2 gives 0. Constants: CALLIOPE's JANAF fits; atmodeller's NASA Glenn
    data (McBride et al. 2002, NASA/TP-2002-211556); the IW buffer of Hirschmann (2021)."""
    curves = []
    for state in (s for s in STATES if s['name'].startswith(f'V_m{mass}_')):
        config, seed, rows = _sweep(state, tmp_path / state['name'])
        if state['name'] == 'V_m1_call_A_IWp2':  # an O2 atmosphere leaves IW+12 on cooling
            assert rows[1500.0]['fO2_shift_IW_derived'] > 12.0
            assert _o_at_iw_p12(state, tmp_path, 1500.0) < 0.9 * seed['O_kg_seed']  # no S or N
        outgas = config.outgas
        curves.append((outgas.module, outgas.fO2_shift_IW, *_check(state, config, seed, rows)))
    assert len(curves) == 6
    iw = _iw()
    colour = {s: f'C{i}' for i, s in enumerate((-4.0, 0.0, 2.0))}
    style = {'calliope': '-', 'atmodeller': '--'}
    label = {'calliope': 'CALLIOPE', 'atmodeller': 'atmodeller'}

    def figure(column):
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        fig, ax = plt.subplots(figsize=(6.0, 3.2))
        for module, start, T, dshift, lf in curves:
            ax.plot(T, (dshift, lf)[column], style[module], color=colour[start], lw=1.2)
        handles = [
            Line2D([], [], color=c, lw=1.2, label=f'IW{s:+.0f}') for s, c in colour.items()
        ]
        handles += [
            Line2D([], [], color='0.4', ls=ls, lw=1.2, label=label[m])
            for m, ls in style.items()
        ]
        if column:  # the buffer at each start offset
            for start, c in colour.items():
                ax.plot(
                    T_SWEEP[::2],
                    [iw(t) + start for t in T_SWEEP[::2]],
                    ':',
                    color=c,
                    lw=0.9,
                    alpha=0.6,
                )
            handles.append(Line2D([], [], color='0.4', ls=':', lw=0.9, label='buffer'))
        ax.axvline(3000.0, color='0.5', ls='-.', lw=0.9)
        handles.append(Line2D([], [], color='0.5', ls='-.', lw=0.9, label='3000 K'))
        ylabel = '$\\log_{10} f_\\mathrm{O_2}$ [bar]' if column else 'Offset change [dex]'
        ax.set(xlabel='$T_\\mathrm{magma}$ [K]', ylabel=ylabel)
        legend = fig.legend(
            handles=handles,
            loc='center left',
            bbox_to_anchor=(0.76, 0.5),
            fontsize=8,
            frameon=False,
        )
        fig.tight_layout(rect=(0.0, 0.0, 0.75, 1.0))
        fig.canvas.draw()  # the legend stays outside the axes, so it crosses no line
        assert not legend.get_window_extent().overlaps(ax.get_window_extent())
        return fig

    for column, name in enumerate(('offset_change', 'log_fo2')):
        validation_plot(lambda c=column: figure(c), f'outgas_fo2_start_{name}_m{mass}')


def _solve(dirs, config, row, source, O_kg=0.0, guess=None):
    """Solve a copy of ``row``: buffered at the config offset, or from an O budget of ``O_kg``."""
    from proteus.outgas.wrapper import calc_target_elemental_inventories, run_outgassing

    c, r = copy.deepcopy(config), row.copy()
    c.planet.fO2_source = source
    if source == 'from_O_budget':
        c.planet.elements.O_mode, c.planet.elements.O_budget = 'kg', O_kg
        r['fO2_shift_IW_derived'] = guess
    calc_target_elemental_inventories(dirs, c, r)
    run_outgassing(dirs, c, r, initial=True)
    return r


@pytest.fixture(scope='module')
def seed_points():
    """Collect the checked offsets by state for one figure in table order."""
    return {}


def _seed_figure(points):
    """Plot the row-0 shift and the error at the reference temperature, both in dex."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colours = {-4: 'C0', 0: 'C1', 2: 'C2'}
    markers = {'calliope': 'o', 'atmodeller': 'x'}
    plt.rcParams['svg.fonttype'] = 'none'
    ink = plt.rcParams['text.color']
    fig, (first, back) = plt.subplots(1, 2, figsize=(7.8, 5.8), layout='constrained')
    first.axvline(SOSSI_T, color=ink, ls='--', lw=1)
    first.axhline(0, color=ink, lw=0.8, alpha=0.5)
    limits = []
    for i, state in enumerate(STATES, 1):
        module, start, temperature, shift, error = points[state['name']]
        style = dict(marker=markers[module], color=colours[start], fillstyle='none', ls='none')
        # Round only the plotted shifts and show small errors as upper bounds.
        first.plot(temperature, round(shift, 3), markersize=3.8, **style)
        limits.append(SOLVE_TOL[module])
        back.plot(i, max(error, 0.01 * SOLVE_TOL[module]), markersize=6, **style)
    back.step(range(1, len(STATES) + 1), limits, where='mid', color=ink, ls='--', lw=1)
    first.set(xlabel='Start temperature [K]', ylabel='Offset change [dex]', xmargin=0.1)
    back.set(
        xlabel='State in table order',
        ylabel='Absolute error [dex]',
        yscale='log',
        xticks=range(1, len(STATES) + 1, 2),
        yticks=[1e-11, 1e-9, 1e-7, 1e-5],
    )
    first.set_yscale('asinh', linear_width=0.005)
    ticks = [-2, -0.5, -0.1, -0.02, 0, 0.02, 0.1, 0.5]
    first.set_yticks(ticks, labels=[str(t) for t in ticks])
    first.minorticks_off()
    back.minorticks_off()
    first.set_title('(a) Row 0')
    back.set_title(f'(b) At {SOSSI_T:.0f} K')
    handles = [Line2D([], [], color=c, label=f'IW{s:+}') for s, c in colours.items()]
    for module, marker in markers.items():
        name = 'CALLIOPE' if module == 'calliope' else module
        handles.append(
            Line2D([], [], color=ink, marker=marker, fillstyle='none', ls='none', label=name)
        )
    legend = fig.legend(
        handles=handles,
        loc='outside lower center',
        ncols=len(handles),
        frameon=False,
        handlelength=1,
        columnspacing=1.2,
    )
    fig.canvas.draw()
    for ax in fig.axes:
        for label in (legend, ax.title, ax.xaxis.label, ax.yaxis.label):
            assert not label.get_window_extent().overlaps(ax.get_window_extent())
    return fig


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('state', STATES, ids=[s['name'] for s in STATES])
def test_the_reference_seed_is_the_o_of_the_molten_start_state_at_t_ref(
    state, tmp_path, seed_points, request
):
    """Validation: the seed of the 'reference' mode is the O of a buffered solve of the start
    row at T_ref = 2173 K, fully molten (Phi_global = 1) and without condensates (Sossi et al.
    2020, Sci. Adv. 6, eabd1387); that O solved back at T_ref gives the start offset within the
    solver tolerance; row 0 is the O-budget solve of the seed at the start state and closes O. In the
    part-frozen state the seed at the row's own melt fraction differs."""
    dirs, config, row0 = _case(state, tmp_path)
    config.planet.elements.O_seed_at = 'reference'
    module, start = config.outgas.module, config.outgas.fO2_shift_IW
    T_ref = config.planet.elements.O_seed_T
    assert T_ref == SOSSI_T
    from proteus.outgas.fo2_start import closure_bound
    from proteus.outgas.melt_oxygen import oxygen_budget
    from proteus.outgas.wrapper import calc_target_elemental_inventories, run_outgassing

    row = row0.copy()
    calc_target_elemental_inventories(dirs, config, row)
    run_outgassing(dirs, config, row, initial=True)  # the start mode, seeded at T_ref
    assert row['T_O_seed'] == T_ref  # no fallback to the start state
    seed = row['O_kg_seed'] - row['O_kg_seed_from_silicate']  # the budget of the run
    ref = copy.deepcopy(config)
    ref.outgas.atmodeller.include_condensates = False
    molten = row0 | {'T_magma': T_ref, 'Phi_global': 1.0}
    buffered = _solve(dirs, ref, molten, 'user_constant')
    assert row['O_kg_seed'] == pytest.approx(buffered['O_kg_total'], rel=1e-12)
    assert seed == pytest.approx(oxygen_budget(buffered), rel=1e-12)
    back = _solve(dirs, ref, molten, 'from_O_budget', seed, start)
    assert abs(back['fO2_shift_IW_derived'] - start) <= SOLVE_TOL[module]
    again = _solve(dirs, config, row0, 'from_O_budget', seed, row['fO2_shift_IW_derived'])
    assert abs(row['O_res']) <= closure_bound(config, row['O_kg_total'])
    for key in ('fO2_shift_IW_derived', 'P_surf'):
        assert row[key] == pytest.approx(
            again[key], rel=SOLVE_TOL[module], abs=SOLVE_TOL[module]
        ), key
    if row0['Phi_global'] < 1.0:
        frozen = _solve(dirs, ref, row0 | {'T_magma': T_ref}, 'user_constant')
        assert abs(frozen['O_kg_total'] / row['O_kg_seed'] - 1.0) > 1e-3
        assert abs(oxygen_budget(frozen) / seed - 1.0) > 10.0 * SOLVE_TOL[module]

    seed_points[state['name']] = (
        module,
        start,
        row0['T_magma'],
        row['fO2_shift_IW_derived'] - start,
        abs(back['fO2_shift_IW_derived'] - start),
    )
    # Only the last case can supply the complete figure to the function-scoped fixture.
    if len(seed_points) == len(STATES):
        validation_plot = request.getfixturevalue('validation_plot')
        validation_plot(lambda: _seed_figure(seed_points), 'outgas_fo2_start_reference')
