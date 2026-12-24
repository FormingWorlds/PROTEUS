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
LAWS = {'none': 'none', 'basalt_chaudhari25': 'basalt', 'basalt_gilmore26': 'basalt + DFT'}
PLANETS = {'one_ocean': ('oceans', 1.0), 'h_rich': ('ppmw', 5000.0)}  # H budget
# Magma temperature [K] and melt fraction [1] of a mantle that cools and freezes
PATH = (
    *((T, 1.0) for T in (4000.0, 3500.0, 3000.0, 2600.0, 2200.0)),
    *((2000.0, 0.7), (1850.0, 0.4), (1700.0, 0.1)),
)
# 1 Earth mass with a core of 32.5 %
ROW = {'M_mantle': 4.03e24, 'M_int': 5.97e24, 'M_planet': 5.97e24, 'M_core': 1.94e24}
ROW |= {'R_int': 6.37e6, 'gravity': 9.81, 'Time': 0.0}
ROOT_TOL = 1e-10  # tolerance of the root search of the solve
CLOSURE = 1e-9  # largest element residual over its budget
LAW_REL = 1e-9  # melt H2 against the law at the pressures of the same row
MOLAR_REL = 1e-4  # CALLIOPE and PROTEUS round the molar masses apart by up to 6e-5


def _freeze(law, planet, tmp_path):
    """The outgassing rows along PATH, 1000 yr apart. The first solve makes the O budget; the
    others start from the row before, as in a run."""
    from proteus.config import read_config_object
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
        run_outgassing(dirs, config, row, initial=step == 0)
        rows.append(row)
    return rows


def _figure(curves, planet):
    """H share of dissolved H2, IW offset and surface pressure of one planet along the path."""
    import matplotlib.pyplot as plt

    plt.rcParams['svg.fonttype'] = 'none'
    values = {
        'H in dissolved H$_2$ [% of all H]': lambda r: (
            100 * r['H2_kg_liquid'] / r['H_kg_total']
        ),
        'fO$_2$ offset [dex from IW]': lambda r: r['fO2_shift_IW_derived'],
        'Surface pressure [bar]': lambda r: r['P_surf'],
    }
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.2), sharex=True, layout='constrained')
    for ax, (name, value) in zip(axes, values.items()):
        for (law, label), marker in zip(LAWS.items(), 'so^'):
            y = [value(row) for row in curves[law, planet]]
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


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_melt_holds_the_h2_of_the_law_and_every_budget_closes(tmp_path, validation_plot):
    """At each of 8 states from 4000 K to 1700 K the gas and the melt hold the whole budget of
    H, C, N, S and O, the H of the melt is the H of its species, and the dissolved H2 is the law
    at the pressures of the row times the melt mass. Reference: mass balance; 0.0515 ppmw/bar of
    Chaudhari et al. (2025); ``calliope.solubility`` for Gilmore & Stixrude (2026)."""
    from calliope.solubility import SolubilityH2

    from proteus.outgas.common import element_masses_from_species
    from proteus.utils.constants import vol_list

    curves = {(law, p): _freeze(law, p, tmp_path) for law in LAWS for p in PLANETS}
    for (law, planet), rows in curves.items():
        ppmw = SolubilityH2(law)
        if law == 'basalt_chaudhari25':
            ppmw = lambda p_h2, p, T: 0.0515 * p_h2  # noqa: E731
        for (T, phi), row in zip(PATH, rows):
            for e in 'HCNSO':
                held = row[f'{e}_kg_atm'] + row[f'{e}_kg_liquid']
                assert held == pytest.approx(row[f'{e}_kg_total'], rel=CLOSURE), (law, T, e)
            for part in ('atm', 'liquid'):
                species = {s: row[f'{s}_kg_{part}'] for s in vol_list}
                H_kg = element_masses_from_species(species)['H']
                assert row[f'H_kg_{part}'] == pytest.approx(H_kg, rel=MOLAR_REL), (law, T)
            assert row['O_kg_total'] == pytest.approx(rows[0]['O_kg_total'], rel=1e-12)
            melt = 1e-6 * ppmw(row['H2_bar'], row['P_surf'], T) * phi * row['M_mantle']
            assert row['H2_kg_liquid'] == pytest.approx(melt, rel=LAW_REL, abs=0.0), (law, T)
    # More H2 in the melt than at the seed temperature of 2173 K leaves more O per H in the gas
    for planet in PLANETS:
        for (T, _), row, gas in zip(
            PATH, curves['basalt_gilmore26', planet], curves['none', planet]
        ):
            assert (row['fO2_shift_IW_derived'] > gas['fO2_shift_IW_derived']) == (T > 2173.0)
    # Where H2 carries the pressure, hot melt lowers it more with the simulations than with the
    # basalt data alone
    none, basalt, dft = (curves[law, 'h_rich'][0]['P_surf'] for law in LAWS)
    assert none > 1.03 * basalt > 2.0 * dft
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
    solution of the equations of Gilmore & Stixrude (2026) made without CALLIOPE."""
    from calliope.solubility import SolubilityH2

    assert SolubilityH2('basalt_gilmore26')(p_h2, p, T) == pytest.approx(ppmw, rel=1e-8)
    # the law without the simulations misses each pin
    assert abs(SolubilityH2('basalt_chaudhari25')(p_h2, p, T) / ppmw - 1.0) > 0.2
