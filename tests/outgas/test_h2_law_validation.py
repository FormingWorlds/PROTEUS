"""Validation of the H2 laws in the outgassing step of PROTEUS, with the real CALLIOPE.

Module under test: ``proteus.outgas.calliope`` through ``proteus.outgas.wrapper``. The planet of
``input/tutorials/tutorial_h2_melt.toml`` freezes from 4000 to 1700 K at fixed element budgets.
See ``docs/Validation/outgas/h2_melt.md``.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import pytest

pytest.importorskip('calliope')

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]

ROOT = Path(__file__).resolve().parents[2]
# Plot label and marker of each law
LAWS = {
    'none': ('none', 's'),
    'basalt_chaudhari25': ('basalt', 'o'),
    'basalt_gilmore26': ('basalt + DFT', '^'),
}
PLANETS = {'one_ocean': ('oceans', 1.0), 'h_rich': ('ppmw', 5000.0)}  # H budget
T_SEED = 2173.0  # O_seed_T [K]: the O budget is solved there, for a fully molten mantle
# Magma temperature [K] and melt fraction [1] of a mantle that cools and freezes
PATH = (
    *((T, 1.0) for T in (4000.0, 3500.0, 3000.0, 2600.0, T_SEED)),
    *((2000.0, 0.7), (1850.0, 0.4), (1700.0, 0.1)),
)
# 1 Earth mass with a core of 32.5 %
ROW = {'M_mantle': 4.03e24, 'M_int': 5.97e24, 'M_planet': 5.97e24, 'M_core': 1.94e24}
ROW |= {'R_int': 6.37e6, 'gravity': 9.81, 'Time': 0.0}
ROOT_TOL = 1e-10  # tolerance of the root search of the solve
PARTS = ('atm', 'liquid', 'solid')
CLOSURE = 1e-9  # largest element residual over its budget
KEPT = 1e-12  # round-off of a total that a solve leaves as it is
LAW_REL = 1e-9  # melt H2 against the law at the pressures of the same row
MOLAR_REL = 1e-4  # CALLIOPE and PROTEUS round the molar masses apart by up to 6e-5


def _freeze(law, planet, tmp_path, buried=0.0):
    """The element budgets before the first solve and the outgassing rows along PATH, 1000 yr
    apart. The first solve makes the O budget; the others start from the row before, as in a
    run. The crystals of the first freezing step take the share ``buried`` of the melt H2."""
    from proteus.config import read_config_object
    from proteus.outgas.trap_bookkeeping import apply_to_reservoirs
    from proteus.outgas.wrapper import calc_target_elemental_inventories, run_outgassing
    from proteus.utils.coupler import ZeroHelpfileRow

    config = read_config_object(ROOT / 'input' / 'tutorials' / 'tutorial_h2_melt.toml')
    config.outgas.calliope.solubility_H2 = law
    config.planet.elements.H_mode, config.planet.elements.H_budget = PLANETS[planet]
    config.outgas.solver_atol = config.outgas.solver_rtol = ROOT_TOL
    dirs, rows, row = {'output': str(tmp_path)}, [], ZeroHelpfileRow() | ROW
    for step, (T, phi) in enumerate(PATH):
        row = row | {'T_magma': T, 'Phi_global': phi, 'Time': 1000.0 * step}
        if step == 0:
            calc_target_elemental_inventories(dirs, config, row)
            budget = {e: row[f'{e}_kg_total'] for e in 'HCNS'}
        if buried and T == 2000.0:
            apply_to_reservoirs(row, {'H2': buried * row['H2_kg_liquid']})
        run_outgassing(dirs, config, row, initial=step == 0)
        rows.append(row)
    return budget | {'O': rows[0]['O_kg_seed']}, rows


def _figure(curves, planet):
    """H share of dissolved H2, IW offset and surface pressure of one planet along the path."""
    import matplotlib.pyplot as plt

    plt.rcParams['svg.fonttype'] = 'none'
    values = {
        'H in dissolved H$_2$ [%]': lambda r: 100 * r['H2_kg_liquid'] / r['H_kg_total'],
        'fO$_2$ offset [dex from IW]': lambda r: r['fO2_shift_IW_derived'],
        'Surface pressure [bar]': lambda r: r['P_surf'],
    }
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.2), sharex=True, layout='constrained')
    for ax, (name, value) in zip(axes, values.items()):
        for law, (label, marker) in LAWS.items():
            y = [value(row) for row in curves[law, planet][1]]
            ax.plot([T for T, _ in PATH], y, marker=marker, ms=4, lw=1.2, label=label)
        ax.set_title(name, fontsize='medium')
    axes[0].set_xticks([4000, 3000, 2000])
    axes[0].invert_xaxis()
    xlabel = fig.supxlabel('Magma temperature [K]')
    legend = fig.legend(
        *axes[0].get_legend_handles_labels(), loc='outside upper center', ncols=3
    )
    fig.canvas.draw()
    artists = (legend, xlabel, *axes, *(ax.title for ax in axes))
    boxes = [artist.get_window_extent() for artist in artists]
    assert not any(a.overlaps(b) for a, b in combinations(boxes, 2))
    return fig


def _check_budgets(law, budget, rows):
    """The masses of each row against the start budget, the species and the law."""
    from calliope.solubility import SolubilityH2

    from proteus.outgas.common import element_masses_from_species
    from proteus.utils.constants import vol_list

    ppmw = SolubilityH2(law)
    if law == 'basalt_chaudhari25':
        ppmw = lambda p_h2, p, T: 0.0515 * p_h2  # noqa: E731
    for (T, phi), row in zip(PATH, rows):
        for e, mass in budget.items():
            held = sum(row[f'{e}_kg_{part}'] for part in PARTS)
            assert held == pytest.approx(mass, rel=CLOSURE), (law, T, e)
            assert row[f'{e}_kg_total'] == pytest.approx(mass, rel=KEPT), (law, T, e)
        for part in PARTS:
            species = {s: row[f'{s}_kg_{part}'] for s in vol_list}
            H_kg = element_masses_from_species(species).get('H', 0.0)
            assert row[f'H_kg_{part}'] == pytest.approx(H_kg, rel=MOLAR_REL), (law, T)
        if T == T_SEED:
            assert row['fO2_shift_IW_derived'] == pytest.approx(-2.0, abs=1e-6), law
        H2_kg = sum(row[f'H2_kg_{part}'] for part in PARTS)
        assert row['H2_kg_total'] == pytest.approx(H2_kg, rel=KEPT)
        melt = 1e-6 * ppmw(row['H2_bar'], row['P_surf'], T) * phi * row['M_mantle']
        assert row['H2_kg_liquid'] == pytest.approx(melt, rel=LAW_REL, abs=0.0), (law, T)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_melt_holds_the_h2_of_the_law_and_every_budget_closes(tmp_path, validation_plot):
    """At each of 8 states from 4000 K to 1700 K gas, melt and solid hold the start budget of H, C,
    N, S and O, their H is the H of their species, and the dissolved H2 is the law at the
    pressures of the row times the melt mass. Reference: mass balance; 0.0515 ppmw/bar of
    Chaudhari et al. (2025); ``calliope.solubility`` for Gilmore & Stixrude (2026)."""
    curves = {(law, p): _freeze(law, p, tmp_path) for law in LAWS for p in PLANETS}
    for (law, _), path in curves.items():
        _check_budgets(law, *path)
    budget, rows = _freeze('basalt_gilmore26', 'h_rich', tmp_path, buried=0.5)
    _check_budgets('basalt_gilmore26', budget, rows)
    assert rows[-1]['H2_kg_solid'] == rows[5]['H2_kg_solid'] > 0.01 * budget['H']
    # Melt that holds more H2 than in the seed state leaves more O per H in the gas
    for planet in PLANETS:
        rows, gas = (curves[law, planet][1] for law in ('basalt_gilmore26', 'none'))
        for (T, _), row, ref in zip(PATH, rows, gas):
            more_oxidised = row['fO2_shift_IW_derived'] - ref['fO2_shift_IW_derived']
            if T != T_SEED:
                assert (more_oxidised > 0.01) if T > T_SEED else (more_oxidised < -0.01)
    # Where H2 carries the pressure, hot melt lowers it more with the simulations than with the
    # basalt data alone
    P = {law: curves[law, 'h_rich'][1][0]['P_surf'] for law in LAWS}
    assert P['none'] > 1.03 * P['basalt_chaudhari25'] > 2.0 * P['basalt_gilmore26']
    for planet in PLANETS:
        validation_plot(lambda p=planet: _figure(curves, p), f'outgas_h2_melt_{planet}')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize(
    'p_h2, p, T, ppmw',
    [
        (1.0e4, 1.0e4, 1900.0, 883.6303308),
        (5.0e3, 1.5e4, 2400.0, 1378.348892),
        (2.0e4, 5.0e4, 2300.0, 2438.717632),
        (3.0e4, 1.5e5, 1800.0, 1098.012603),
    ],
)
def test_the_simulated_law_gives_the_solution_of_its_equations(p_h2, p, T, ppmw):
    """The law with the simulations at 4 pressures [bar] and temperatures [K], against a 40-digit
    solution of its equations made without the code of CALLIOPE: the mixing model of Gilmore &
    Stixrude (2026) with the interaction coefficient that CALLIOPE fits to basalt data."""
    from calliope.solubility import SolubilityH2

    assert SolubilityH2('basalt_gilmore26')(p_h2, p, T) == pytest.approx(ppmw, rel=1e-8)
    # the law without the simulations misses each pin
    assert abs(SolubilityH2('basalt_chaudhari25')(p_h2, p, T) / ppmw - 1.0) > 0.2
