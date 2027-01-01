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


def _config(law, dry_mantle=False):
    from proteus.config import read_config_object

    config = read_config_object(CONFIG)
    config.planet.temperature_mode = 'liquidus_super'
    config.planet.fO2_source, config.outgas.fO2_shift_IW = 'from_O_budget', IW
    config.outgas.calliope.solubility_H2 = law
    zalmoxis = config.interior_struct.zalmoxis
    zalmoxis.dry_mantle = dry_mantle
    zalmoxis.solver_tol_outer = zalmoxis.newton_tol = MASS_REL
    return config


def _structure(config, state, row, folder, monkeypatch):
    """Solve the structure of ``row`` in place at the core mass that the row stores; returns the
    volatile profile that Zalmoxis got (None with a dry mantle) and the mass that it found."""
    from proteus.interior_struct import zalmoxis as Z

    seen, solve = {}, Z.main

    def recorded(*args, **kwargs):
        seen['profile'] = kwargs['volatile_profile']
        result = solve(*args, **kwargs)
        seen['mass'] = result['mass_enclosed'][-1]
        return result

    (folder / 'data').mkdir(parents=True)
    r, T = state['r'], state['T']
    with monkeypatch.context() as patch:
        patch.setattr(Z, 'main', recorded)
        patch.setattr(Z, '_density_cache', dict.fromkeys(Z._density_cache))
        Z.zalmoxis_solver(
            config,
            str(folder),
            row,
            temperature_function=lambda radius, pressure: float(np.interp(radius, r, T)),
            temperature_arrays=(r, T),
            core_temperature_arrays=(state['table_P'], state['table_T']),
        )
    row['M_mantle'] = row['M_int'] - row['M_core']  # the coupled caller sets it after a solve
    return seen['profile'], seen['mass']


def _mantle_mass(folder):
    """Volume integral [kg] of the density that Zalmoxis writes for Aragog, by the trapezoid
    rule in r**3, which is exact for a constant density."""
    r, _, density, *_ = np.loadtxt(folder / 'data' / 'zalmoxis_output.dat', unpack=True)
    return 4.0 / 3.0 * np.pi * np.trapezoid(density, x=r**3)


def _figure(gas_loss, melt_gain, mantle_gain):
    """Mass that the law moves: out of the gas, into the melt, and the gain of the mantle."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.6, 3.4), layout='constrained')
    names = ('gas loses\n(CALLIOPE)', 'melt gains\n(CALLIOPE)', 'mantle gains\n(Zalmoxis)')
    mass = [round(m / 1e21) for m in (gas_loss, melt_gain, mantle_gain)]
    ax.bar(names, mass, width=0.5, color='C1')
    ax.set_ylabel('Mass [10$^{21}$ kg]')
    return fig


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_mantle_gains_the_volatile_mass_that_the_gas_loses(
    tmp_path, monkeypatch, validation_plot
):
    """At equal element budgets and a fixed core mass the interior and the atmosphere add up to
    1 Earth mass without and with an H2 law, and the mantle gains the volatile mass that leaves
    the gas. The density holds the dissolved water and never the H2. Reference: mass balance."""
    from proteus.interior_energetics.wrapper import update_planet_mass
    from proteus.outgas.fo2_start import SEED_COLUMNS
    from proteus.outgas.wrapper import calc_target_elemental_inventories, run_outgassing
    from proteus.utils.constants import M_earth, element_list
    from proteus.utils.data import download_zalmoxis_eos_for_config

    # The wet mantle reads the PALEOS water table, which the shared CI data set does not hold.
    download_zalmoxis_eos_for_config(_config(LAWS[0]))
    with np.load(STATE) as stored:
        state = dict(stored)
    start = json.loads(str(state['row']))
    rows, dirs, seed = {}, {'output': str(tmp_path)}, {}
    for law in LAWS:
        config = _config(law)
        rows[law] = row = start | {'Time': 0.0} | seed
        calc_target_elemental_inventories(dirs, config, row)
        run_outgassing(dirs, config, row, initial=True)
        seed = {key: row[key] for key in SEED_COLUMNS}
        row['Time'] = start['Time']  # after the start the structure keeps the core mass
        profile, mass = _structure(config, state, row, tmp_path / law, monkeypatch)
        # the booked water over the melt of the solved mantle; both masses are solved to MASS_REL
        water = row['H2O_kg_liquid'] / (row['M_mantle'] * row['Phi_global'])
        assert profile.w_liquid == {'PALEOS:H2O': pytest.approx(water, rel=10 * MASS_REL)}
        assert _mantle_mass(tmp_path / law) == pytest.approx(row['M_mantle'], rel=5e-4)
        assert row['M_int'] == pytest.approx(mass, rel=1e-12)
        assert row['M_core'] == pytest.approx(start['M_core_target'], abs=MASS_REL * M_earth)
        for part in ('atm', 'liquid'):
            row[part] = sum(row[f'{e}_kg_{part}'] for e in element_list)
        row['liquid'] -= row['O_kg_from_silicate']  # the O that left the rock for S and N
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
    # 2 solves, each to MASS_REL on the planet mass and on the core mass
    assert mantle_gain == pytest.approx(gas_loss, rel=0.0, abs=4 * MASS_REL * M_earth)
    validation_plot(
        lambda: _figure(gas_loss, melt_gain, mantle_gain), 'outgas_h2_melt_interior_mass'
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('dry_mantle', [True, False])
def test_h2_that_dissolves_changes_a_wet_structure_only(tmp_path, monkeypatch, dry_mantle):
    """Move 6e21 kg of H as H2 from the gas into the melt at a fixed budget. A dry structure takes
    the full budget off the planet mass, so its profile stays equal and a new solve is not
    needed; a wet one takes the gas only, and its mantle gains the mass that dissolves."""
    from proteus.utils.constants import M_earth
    from proteus.utils.data import download_zalmoxis_eos_for_config

    config = _config(LAWS[1], dry_mantle)
    download_zalmoxis_eos_for_config(config)
    with np.load(STATE) as stored:
        state = dict(stored)
    start = json.loads(str(state['row']))
    moved = 6e21  # of the 8.7e21 kg of H in the gas
    tables, mantle = [], []
    for name, mass in (('gas', 0.0), ('melt', moved)):
        row = dict(start)
        row['H2_kg_liquid'] += mass
        row['H_kg_liquid'] += mass
        row['H_kg_atm'] -= mass
        profile, _ = _structure(config, state, row, tmp_path / name, monkeypatch)
        assert (profile is None) == dry_mantle
        tables.append(np.loadtxt(tmp_path / name / 'data' / 'zalmoxis_output.dat'))
        mantle.append(row['M_mantle'])
    if dry_mantle:
        np.testing.assert_array_equal(tables[1], tables[0])
        assert mantle[1] == mantle[0]
    else:
        gain = mantle[1] - mantle[0]
        assert gain == pytest.approx(moved, rel=0.0, abs=4 * MASS_REL * M_earth)
