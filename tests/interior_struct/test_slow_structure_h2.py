"""The mass of the structure with the H2 that a CALLIOPE law dissolves, on a stored coupled state.

The state is ``fixtures/structure_core_table/state_eb_102yr.npz``: a fully molten Earth-mass planet
with 10000 ppmw of H, its Aragog mantle temperatures and its core table. Real CALLIOPE splits the
volatiles without and with an H2 law, and real Zalmoxis solves the wet structure of both rows.
See ``docs/Validation/outgas/h2_melt.md``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('zalmoxis')
pytest.importorskip('calliope')

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

STATE = Path(__file__).parent / 'fixtures' / 'structure_core_table' / 'state_eb_102yr.npz'
CONFIG = Path(__file__).parents[1] / 'integration' / 'zalmoxis_aragog_calliope.toml'
LAWS = ('none', 'basalt_gilmore26')
IW = -2.0  # start offset [dex]: a reduced planet, so that H2 is a main gas
MASS_REL = 1e-5  # tolerance of the structure solve on the planet mass


def _config(law):
    from proteus.config import read_config_object

    config = read_config_object(CONFIG)
    config.planet.temperature_mode = 'liquidus_super'
    config.planet.fO2_source, config.outgas.fO2_shift_IW = 'from_O_budget', IW
    config.interior_energetics.aragog.core_bc = 'energy_balance'
    config.outgas.calliope.solubility_H2 = law
    zalmoxis = config.interior_struct.zalmoxis
    zalmoxis.dry_mantle = False
    zalmoxis.solver_tol_outer = zalmoxis.newton_tol = MASS_REL
    zalmoxis.update_interval, zalmoxis.update_min_interval = 100.0, 0.0
    return config


def _structure(config, state, row, folder, monkeypatch):
    """Solve the wet structure of ``row`` in place at the core mass that the row stores; returns
    the profiles of the result and the dissolved fractions of the melt that Zalmoxis got."""
    from proteus.interior_struct import zalmoxis as Z

    seen, solve = {}, Z.main

    def recorded(*args, **kwargs):
        seen['profile'] = kwargs['volatile_profile']
        seen['result'] = solve(*args, **kwargs)
        return seen['result']

    (folder / 'data').mkdir(parents=True)
    r, T = state['r'], state['T']
    with monkeypatch.context() as patch:
        patch.setattr(Z, 'main', recorded)
        patch.setattr(Z, '_density_cache', dict.fromkeys(Z._density_cache))
        Z.zalmoxis_solver(
            config,
            str(folder),
            row,
            num_spider_nodes=0,
            temperature_function=lambda radius, pressure: float(np.interp(radius, r, T)),
            temperature_arrays=(r, T),
            core_temperature_arrays=(state['table_P'], state['table_T']),
        )
    row['M_mantle'] = row['M_int'] - row['M_core']  # the coupled caller sets it after a solve
    return seen['result'], dict(seen['profile'].w_liquid)


def _density_against_mass(result):
    """Relative difference of the density integral and the enclosed mass, by the trapezoid rule
    over all cells but the one with the density jump of the core-mantle boundary."""
    names = ('radii', 'density', 'mass_enclosed')
    r, density, mass = (np.asarray(result[k], float) for k in names)
    assert abs(mass[0]) < 1e-6 * mass[-1]  # the enclosed mass starts at the centre
    shell = 4.0 * np.pi * r**2 * density
    cells = 0.5 * (shell[1:] + shell[:-1]) * np.diff(r)
    smooth = np.arange(len(cells)) != np.argmax(np.abs(np.diff(density)))
    return cells[smooth].sum() / np.diff(mass)[smooth].sum() - 1.0


def _figure(gas_loss, melt_gain, mantle_gain):
    """Mass that the law moves: out of the gas, into the melt, and the gain of the mantle."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.6, 3.4), layout='constrained')
    names = ('gas loses\n(CALLIOPE)', 'melt gains\n(CALLIOPE)', 'mantle gains\n(Zalmoxis)')
    mass = [round(m / 1e21, 2) for m in (gas_loss, melt_gain, mantle_gain)]
    ax.bar(names, mass, width=0.5, color='C1')
    ax.set_ylabel('Mass [10$^{21}$ kg]')
    return fig


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_mantle_gains_the_mass_of_the_h2_that_the_gas_loses(
    tmp_path, monkeypatch, validation_plot
):
    """At equal element budgets and a fixed core mass the interior and the atmosphere add up to
    1 Earth mass without and with an H2 law, and the mantle gains the mass that leaves the gas
    for the melt. The density holds the dissolved water and never the H2. Reference: mass
    balance."""
    from proteus.interior_energetics.wrapper import update_planet_mass
    from proteus.outgas.wrapper import calc_target_elemental_inventories, run_outgassing
    from proteus.utils.constants import M_earth, element_list

    with np.load(STATE) as stored:
        state = dict(stored)
    start = json.loads(str(state['row']))
    rows, dirs, seed = {}, {'output': str(tmp_path)}, {}
    for law in LAWS:
        config = _config(law)
        rows[law] = row = start | {'Time': 0.0} | seed
        calc_target_elemental_inventories(dirs, config, row)
        run_outgassing(dirs, config, row, initial=True)
        seed = {'O_kg_seed': row['O_kg_seed']}
        row['Time'] = start['Time']  # after the start the structure keeps the core mass
        water = row['H2O_kg_liquid'] / (row['M_mantle'] * row['Phi_global'])
        result, dissolved = _structure(config, state, row, tmp_path / law, monkeypatch)
        assert dissolved == {'PALEOS:H2O': pytest.approx(water, rel=1e-12)}
        assert _density_against_mass(result) == pytest.approx(0.0, abs=1e-4)
        assert row['M_int'] == pytest.approx(result['mass_enclosed'][-1], rel=1e-12)
        for part in ('atm', 'liquid'):
            row[part] = sum(row[f'{e}_kg_{part}'] for e in element_list)
        assert row['M_int'] + row['atm'] == pytest.approx(M_earth, rel=MASS_REL)
        update_planet_mass(row)
        assert row['M_planet'] == pytest.approx(M_earth, rel=MASS_REL)
    none, h2 = (rows[law] for law in LAWS)
    assert none['H2_kg_liquid'] == 0.0
    assert h2['H2_kg_liquid'] > 1e-3 * h2['M_mantle']
    gas_loss = none['atm'] - h2['atm']
    melt_gain = h2['liquid'] - none['liquid']
    mantle_gain = h2['M_mantle'] - none['M_mantle']
    assert gas_loss > 100 * MASS_REL * M_earth
    assert melt_gain == pytest.approx(gas_loss, rel=1e-8)
    # 2 solves, each to MASS_REL of the planet mass
    assert h2['M_core'] == pytest.approx(none['M_core'], rel=0.0, abs=2 * MASS_REL * M_earth)
    assert mantle_gain == pytest.approx(gas_loss, rel=0.0, abs=4 * MASS_REL * M_earth)
    validation_plot(
        lambda: _figure(gas_loss, melt_gain, mantle_gain), 'outgas_h2_melt_interior_mass'
    )
