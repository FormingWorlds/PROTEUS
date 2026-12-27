"""Validation of the oxygen budget of a started planet, with the real Zalmoxis and CALLIOPE.

Modules under test: ``proteus.interior_energetics.wrapper.equilibrate_initial_state`` and
``proteus.outgas.fo2_start``. Each planet starts as in a run: the structure solve, the start
loop that takes the gas mass out of the planet, and the first output row. The O budget of row 0
(the O of the volatiles less the O from the silicate) must be that of a solve at the start
offset, 2173 K and full melt on the mantle of row 0. The structure
uses the analytic equation of state of Zalmoxis, which needs no tables.
See ``docs/Validation/outgas/fo2_start.md``.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

pytest.importorskip('calliope')

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

T_REF = 2173.0  # reference temperature of the seed [K]
O_PER_H_TOL = 1e-4  # relative tolerance on O per H
MASS_TOL = 3e-3  # relative tolerance on the planet mass
# Planet mass [M_earth], core mass fraction [1], H, C, N and S [ppmw of the mantle], start offset
PLANETS = {
    'A': (0.8, 0.15, 3.5e4, 20.0, 8.0e3, 8.0e3, 5.5),
    'B': (0.8, 0.6, 3.5e4, 1200.0, 400.0, 2000.0, 3.8),
    'C': (4.5, 0.55, 2.5e4, 50.0, 3500.0, 300.0, 4.0),
    'D': (9.0, 0.15, 3.5e4, 8.0e3, 20.0, 20.0, 5.5),
    'E': (9.0, 0.65, 3.5e4, 8.0e3, 8.0e3, 8.0e3, 5.5),
}


def _solve(config, row, **changes):
    """Solve a molten copy of ``row`` at T_REF; ``changes`` set planet or elements keys."""
    from proteus.outgas.wrapper import calc_target_elemental_inventories, run_outgassing
    from proteus.utils.helper import recursive_setattr

    c, r = copy.deepcopy(config), row | {'T_magma': T_REF, 'Phi_global': 1.0}
    for key, value in changes.items():
        recursive_setattr(c, f'planet.{key.replace("__", ".")}', value)
    calc_target_elemental_inventories({}, c, r)
    run_outgassing({}, c, r, initial=True)
    return r


def _at_budget(config, row, O_kg):
    """Offset [dex] and its uncertainty [dex] of ``O_kg`` of O at T_REF on the planet of ``row``."""
    r = _solve(config, row, elements__O_mode='kg', elements__O_budget=O_kg)
    return r['fO2_shift_IW_derived'], r['fO2_shift_uncertainty']


@pytest.fixture(scope='module')
def points():
    """Collect the checked values by planet for one figure."""
    return {}


def _figure(points):
    """Offset at T_REF and O per H of the 2 seeds of each planet, less those of the exact solve.

    The values of the first seed are rounded to 0.01: their digits below 1e-4 depend on the computer."""
    import matplotlib.pyplot as plt

    x, grey = np.arange(len(points)), plt.rcParams['text.color']
    shift, first, by_hand, ratio, excess = np.array([points[p] for p in PLANETS]).T
    first, by_hand, excess = first.round(2), by_hand.round(2), excess.round(2)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.8, 4.0), layout='constrained')
    ax.axhline(0.0, color=grey, lw=0.8, alpha=0.5)
    ax.plot(x, first, 's', color='C1', fillstyle='none', ms=9, label='first seed')
    ax.plot(x, by_hand, '+', color='C2', label='by hand')
    ax.plot(x, shift.round(3), 'o', color='C0', label='seed of the run')
    ax.set(ylabel='Offset error [dex]')
    bx.axhline(O_PER_H_TOL, color=grey, ls='--', lw=1, label='limit')
    bx.plot(x, excess, 's', color='C1', fillstyle='none', ms=9)
    bx.plot(x, np.maximum(ratio, 1e-2 * O_PER_H_TOL), 'o', color='C0')
    bx.set(ylabel='O per H, error [1]', yscale='log', ylim=(3e-7, 3.0))
    bx.minorticks_off()
    for a, title in ((ax, '(a) Offset'), (bx, '(b) O per H')):
        a.set(xticks=x, xticklabels=list(PLANETS), xlabel='Planet', title=title, xmargin=0.12)
    legend = fig.legend(loc='outside lower center', ncols=4)
    fig.canvas.draw()  # the legend stays outside the axes, so it crosses no mark
    assert not any(legend.get_window_extent().overlaps(a.get_window_extent()) for a in (ax, bx))
    return fig


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('name', PLANETS)
def test_a_started_planet_holds_the_oxygen_of_its_start_offset(
    name, proteus_multi_timestep_run, points, request, caplog
):
    """Validation: the O per H of row 0 is that of a fixed-offset solve at 2173 K and full melt on
    the mantle of row 0 to a relative 1e-4, and the O of row 0 gives the start offset back at
    2173 K within the uncertainty of the solve (at least 1e-3 dex). The O of a seed on the mantle
    of the first pass, before the loop takes the gas mass out, lies far outside both limits, by the
    amount that O2 gives when it takes up the excess that the silicate leaves (0.1 dex). The start loop converges, and
    the planet of row 0 has the configured mass to 0.3 %."""
    from proteus.outgas.melt_oxygen import oxygen_budget
    from proteus.utils.constants import M_earth

    mass, core, H, C, N, S, offset = PLANETS[name]
    runner = proteus_multi_timestep_run(
        config_path='tests/integration/zalmoxis_aragog_calliope.toml',
        num_timesteps=1,
        interior_energetics__module='dummy',
        planet__mass_tot=mass,
        planet__temperature_mode='isothermal',
        planet__fO2_source='from_O_budget',
        planet__elements__H_budget=H,
        planet__elements__C_budget=C,
        planet__elements__N_budget=N,
        planet__elements__S_budget=S,
        interior_struct__core_frac=core,
        interior_struct__core_frac_mode='mass',
        # The mantle mass follows from the mass budget, so a fast equation of state will do
        interior_struct__zalmoxis__core_eos='Analytic:iron',
        interior_struct__zalmoxis__mantle_eos='Analytic:MgSiO3',
        interior_struct__zalmoxis__newton_relative_tolerance=1e-7,
        outgas__fO2_shift_IW=offset,
        params__stop__iters__minimum=0,
        params__stop__iters__maximum=1,
    )
    config, row = runner.config, runner.hf_all.iloc[0].to_dict()
    O_kg = oxygen_budget(row)
    assert 'Equilibration converged after' in caplog.text
    assert row['T_O_seed'] == T_REF  # no fallback to the start state
    assert O_kg == pytest.approx(row['O_kg_seed'] - row['O_kg_seed_from_silicate'], rel=1e-14)
    assert row['M_planet'] == pytest.approx(mass * M_earth, rel=MASS_TOL)
    assert row['H_kg_total'] == pytest.approx(1e-6 * H * row['M_mantle'], rel=1e-9)
    exact = _solve(config, row, fO2_source='user_constant')
    O_exact = oxygen_budget(exact)
    ratio = abs(O_kg / row['H_kg_total'] * exact['H_kg_total'] / O_exact - 1)
    assert ratio <= O_PER_H_TOL, name
    back, u = _at_budget(config, row, O_kg)
    limit = max(1e-3, u)  # u [dex]: what the O tolerance of the solver allows
    assert abs(back - offset) <= limit, (name, back, limit)

    # The mantle before the loop: the planet less its core, with no gas taken out. The gravity
    # and radius stay those of row 0, which moves the O by less than 1e-4.
    whole = mass * M_earth
    full = row | {'M_int': whole, 'M_core': core * whole, 'M_mantle': (1.0 - core) * whole}
    first = oxygen_budget(_solve(config, full, fO2_source='user_constant'))
    excess = first / O_exact - 1.0
    assert excess > 100.0 * O_PER_H_TOL, name
    shifted = _at_budget(config, row, first)[0]
    assert shifted - offset > 5.0 * limit, (name, shifted, limit)
    # By hand: sulfide and nitride leave the oxidised melt and the silicate takes its O back.
    # O2 takes the rest of the excess, from its share of the O at the start offset.
    rest = excess * O_exact - exact['O_kg_from_silicate']
    by_hand = np.log10(1.0 + rest / exact['O2_kg_total'])
    assert shifted - offset == pytest.approx(by_hand, abs=0.1), name

    points[name] = (back - offset, shifted - offset, by_hand, ratio, excess)
    if len(points) == len(PLANETS):
        validation_plot = request.getfixturevalue('validation_plot')
        validation_plot(lambda: _figure(points), 'outgas_fo2_start_planets')
