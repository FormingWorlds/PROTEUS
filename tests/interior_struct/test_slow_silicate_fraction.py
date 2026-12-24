"""Radiogenic power of a wet mantle, from real Zalmoxis structures read by a real Aragog solver.

Source under test: ``proteus.interior_struct.silicate_fraction`` and the mesh file that
``zalmoxis_solver`` writes for Aragog. The states are 7 rows of a coupled run of a planet with
3.02 Earth masses that starts with 4.2 % of water in its molten mantle
(``fixtures/silicate_fraction/wet_states.npz``: helpfile rows and mantle temperature against
radius). Each state is solved again with the PALEOS tables. Invariant: the isotopes stay in the
silicate, so the radiogenic power is the silicate mass times the heating per kilogram.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

pytest.importorskip('zalmoxis')
pytest.importorskip('aragog')

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

HERE = pathlib.Path(__file__).parent
STATES = HERE / 'fixtures' / 'silicate_fraction' / 'wet_states.npz'
CONFIG = HERE.parent / 'integration' / 'zalmoxis_aragog_calliope.toml'
RTOL = 5e-3


def _config():
    """The nightly Zalmoxis and Aragog config for the planet of the states, with a wet mantle
    the star age and isotope reference time of that run, and coarse entropy tables, which the
    radiogenic power does not use."""
    from proteus.config import read_config_object

    config = read_config_object(str(CONFIG))
    config.planet.mass_tot = 3.02
    config.interior_struct.core_frac = 0.215
    config.interior_struct.core_frac_mode = 'mass'
    z = config.interior_struct.zalmoxis
    z.mantle_eos, z.dry_mantle = 'PALEOS-2phase:MgSiO3', False
    z.lookup_nP, z.lookup_nS = 100, 50
    config.star.age_ini = 0.01  # Gyr
    config.interior_energetics.radio_tref = 4.55  # Gyr
    return config


def _heating(config, time):
    """Radiogenic heating [W per kg of silicate] at the model time [yr], from the decay law."""
    from proteus.interior_energetics.radiogenic import radiogenic_inputs
    from proteus.utils.constants import radnuc_data

    inventory, t0 = radiogenic_inputs(config)
    return sum(
        1e-6 * ppm * ratio * nuclide['heatprod'] * 0.5 ** ((time - t0) / nuclide['halflife'])
        for ppm, ratio, nuclide in ((c, x, radnuc_data[iso]) for iso, c, x in inventory)
    )


def _aragog_power(config, row, outdir, eos_dir):
    """Radiogenic power [W] of the Aragog solver that PROTEUS builds on the mesh file."""
    from proteus.interior_energetics.aragog import AragogRunner
    from proteus.interior_energetics.common import Interior_t

    interior_o = Interior_t(config.interior_energetics.num_levels)
    interior_o._spider_eos_dir = eos_dir
    AragogRunner.setup_solver(config, row, interior_o, str(outdir))
    solver = interior_o.aragog_solver
    solver.initialize()
    solver.set_initial_entropy(3000.0)
    return solver._step_powers(row['Time'], solver._S0)[2]


@pytest.fixture(scope='module')
def powers(tmp_path_factory):
    """Per state: time [yr], dissolved water over the mantle mass, and the radiogenic power [W]
    with column 6, without it, and of the silicate mass of the budget."""
    from proteus.interior_struct import zalmoxis as Z
    from proteus.interior_struct.core_temperature import structure_core_table

    config = _config()
    eos_dir = Z.generate_spider_tables(config, str(tmp_path_factory.mktemp('eos')))['eos_dir']
    states = np.load(STATES)
    out = []
    for values, r, T in zip(states['rows'], states['r'], states['T']):
        row = dict(zip(states['names'].tolist(), values.tolist()))
        assert row['age_star'] - row['Time'] == pytest.approx(
            config.star.age_ini * 1e9, rel=1e-3
        )
        outdir = tmp_path_factory.mktemp('state')
        (outdir / 'data').mkdir()
        Z.zalmoxis_solver(
            config,
            str(outdir),
            row,
            temperature_function=lambda x, P, r=r, T=T: float(np.interp(x, r, T)),
            temperature_arrays=(r, T),
            core_temperature_arrays=structure_core_table(config, row, row['T_cmb']),
        )
        mantle = row['M_int'] - row['M_core']
        water = row['H2O_kg_liquid'] + row.get('H2O_kg_solid', 0.0)
        path = outdir / 'data' / 'zalmoxis_output.dat'
        columns = np.loadtxt(path)
        assert columns.shape[1] == 6
        with_column = _aragog_power(config, row, outdir, eos_dir)
        np.savetxt(path, columns[:, :5], fmt='%.17e')
        without = _aragog_power(config, row, outdir, eos_dir)
        budget = _heating(config, row['Time']) * (mantle - water)
        out.append((row['Time'], water / mantle, with_column, without, budget))
    return np.array(out).T


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_radiogenic_power_is_that_of_the_silicate_mass(powers, validation_plot):
    """The power that Aragog gives on the structure file is the heating per kilogram of silicate
    times the mantle mass less its dissolved water, to 0.5 %, from 4.1 % of dissolved water to
    0.1 %. Without column 6 it is too high by the water: by more than the tolerance in each
    state with more than 1 % of water."""
    _, water, with_column, without, budget = powers
    np.testing.assert_allclose(with_column, budget, rtol=RTOL)
    assert water[0] > 0.04 and water[-1] < 0.002
    np.testing.assert_allclose(without / budget, 1.0 / (1.0 - water), rtol=1e-3)
    wet = water > 0.01
    assert wet.sum() >= 4 and np.all(without[wet] / budget[wet] - 1.0 > 2 * RTOL)
    validation_plot(lambda: _figure(powers), 'interior_struct_silicate_power')


def _figure(powers):
    """Radiogenic power against time, with the silicate mass times the heating as the line."""
    import matplotlib.pyplot as plt

    time, _, with_column, without, budget = powers
    fig, ax = plt.subplots(figsize=(5.6, 4.2), layout='constrained')
    # Rounding of the plotted powers [TW] keeps the files equal between platforms.
    marks = (
        ('-', 'C0', budget, 'silicate mass times heating'),
        ('o', 'C0', with_column, 'with column 6'),
        ('s', 'C1', without, 'without column 6'),
    )
    for style, color, power, label in marks:
        ax.plot(
            time / 1e6, np.round(power / 1e12, 1), style, color=color, mfc='none', label=label
        )
    ax.set(xlabel='time [Myr]', ylabel='radiogenic power [TW]')
    fig.legend(loc='outside upper center', frameon=False)
    fig.canvas.draw()
    legend = fig.legends[0].get_window_extent()
    assert (
        not legend.overlaps(ax.get_tightbbox()) and fig.bbox.width > legend.x1 > legend.x0 > 0
    )
    return fig
