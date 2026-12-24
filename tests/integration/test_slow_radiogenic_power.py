"""Radiogenic power of the silicate Earth, from coupled runs with real Aragog and Zalmoxis.

Source under test: ``Q_radio_W`` of ``proteus.interior_energetics.aragog``, with the decay data
of ``proteus.interior_energetics.radiogenic`` and the cell masses of the solver. Five short runs
of 1 Earth mass start at different ages of the star. Invariant: the power is the silicate mass
times the heat of the decays per kilogram, at the age of the star. Both answers come from
published tables, and no number in them is read from PROTEUS.

The runs follow each other in 1 process: about 15 min locally (macOS, M-series).
"""

from __future__ import annotations

import numpy as np
import pytest
from helpers import PROTEUS_ROOT
from scipy.constants import N_A, Julian_year, eV

from proteus import Proteus
from proteus.config._interior import default_rtol

pytest.importorskip('aragog')
pytest.importorskip('zalmoxis')

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

AGES = (0.1, 1.0, 2.0, 3.0, 4.5)  # age of the star at the start of each run [Gyr]
TODAY = 4.567  # age at which the amounts apply [Gyr]
AMOUNT = {'K': 2.80e-4, 'Th': 7.54e-8, 'U': 2.00e-8}  # McDonough et al. (2020), Table 3 [kg/kg]
CORE_FRACTION = 0.325  # core mass fraction of the runs
PAPER_MASS = 4.042e24  # silicate Earth, McDonough et al. (2020), Table 3 [kg]
HAND_MASS = (1 - CORE_FRACTION) * 5.972e24  # mantle of the runs [kg]
PAPER_RTOL = 0.02  # the two data sets and masses differ by up to 1.57 % at these ages
# Between the 0.02 % that the structure mass misses in these runs and the smallest fault, 0.4 %.
HAND_RTOL = 3e-3

# Per nuclide: element, atom fraction, molar mass of the element [g/mol], half-life [Gyr], heat
# per decay without neutrinos [MeV], and the energy of the neutrinos [MeV].
MCDONOUGH = (  # McDonough et al. (2020), Table 3
    ('K', 1.167e-4, 39.098, 1.262, 1.3313 - 0.655, 0.655),
    ('Th', 1.0, 232.038, 14.1, 42.646 - 2.230, 2.230),
    ('U', 0.0072049, 238.0289, 0.70348, 46.397 - 2.020, 2.020),
    ('U', 0.992740, 238.0289, 4.4683, 51.694 - 4.050, 4.050),
)
RUEDAS = (  # Ruedas (2017), Table 2; the neutrino energies are those of McDonough et al.
    ('K', 1.1668e-4, 39.0983, 1.248, 0.676863, 0.655),
    ('Th', 1.0, 232.038053689, 14.0, 40.418037, 2.230),
    ('U', 0.0072045, 238.02891, 0.704, 44.379817, 2.020),
    ('U', 0.9927955, 238.02891, 4.468, 47.650476, 4.050),
)


def _heating(nuclides, age, neutrinos=0.0):
    """Radiogenic heating per kilogram of silicate.

    The sum of ``C X N_A / M * ln 2 / T * E * 2**((TODAY - age) / T)`` over the nuclides, with
    ``C`` the amount of the element and ``X``, ``M``, ``T``, ``E`` the columns of the table.

    Parameters
    ----------
    nuclides : tuple
        ``MCDONOUGH`` or ``RUEDAS``.
    age : float or np.ndarray
        Age of the star [Gyr].
    neutrinos : float
        Share of the neutrino energy that is counted as heat.

    Returns
    -------
    float or np.ndarray
        Heating [W/kg].
    """
    return sum(
        AMOUNT[element]
        * (fraction * N_A / (molar_mass * 1e-3))
        * (np.log(2) / (half_life * 1e9 * Julian_year))
        * ((heat + neutrinos * lost) * 1e6 * eV)
        * np.exp2((TODAY - age) / half_life)
        for element, fraction, molar_mass, half_life, heat, lost in nuclides
    )


def _run(output_dir, age):
    """Run 150 yr of a molten 1 Earth mass planet from ``age`` [Gyr]; return the helpfile."""
    runner = Proteus(config_path=PROTEUS_ROOT / 'input' / 'dummy.toml')
    config = runner.config
    config.params.out.path = str(output_dir)
    runner.init_directories()
    config.star.age_ini = age

    interior = config.interior_energetics
    interior.module, interior.rtol = 'aragog', default_rtol('aragog')
    interior.radio_K, interior.radio_Th, interior.radio_U = (
        1e6 * AMOUNT[element] for element in ('K', 'Th', 'U')
    )
    interior.radio_tref, interior.heat_tidal = TODAY, False

    structure = config.interior_struct
    structure.module, structure.melting_dir = 'zalmoxis', 'Monteux-600'
    structure.core_frac_mode, structure.core_frac = 'mass', CORE_FRACTION
    structure.zalmoxis.lookup_nP, structure.zalmoxis.lookup_nS = 150, 60
    structure.zalmoxis.equilibrate_init, structure.zalmoxis.update_interval = False, 0

    planet = config.planet
    planet.temperature_mode, planet.tsurf_init = 'isothermal', 4000.0
    # Traces of volatiles only [ppmw], so that the mantle is silicate.
    planet.elements.H_budget, planet.elements.C_budget = 10.0, 10.0
    planet.elements.N_budget, planet.elements.S_budget = 1.0, 10.0

    params = config.params
    params.dt.initial, params.dt.minimum, params.dt.maximum = 100.0, 10.0, 100.0
    params.stop.solid.enabled = False
    params.stop.time.minimum, params.stop.time.maximum = 0.0, 150.0
    params.stop.iters.minimum, params.stop.iters.maximum = 1, 50
    params.out.plot_mod, params.out.archive_mod = None, 'none'
    runner.start(resume=False)
    return runner.hf_all


def _figure(age, power, paper_error, hand_error):
    """Power [W] against age [Gyr], and its differences [fraction] to both answers."""
    import matplotlib.pyplot as plt

    fig, (top, low) = plt.subplots(
        2, 1, figsize=(6.6, 6.4), sharex=True, height_ratios=(3, 2), layout='constrained'
    )
    line = np.linspace(0.05, TODAY, 40)
    # Rounded values keep the files equal between platforms.
    paper = np.round(_heating(MCDONOUGH, line) * PAPER_MASS / 1e12, 1)
    top.plot(line, paper, '-', color='C0', label='McDonough et al. (2020)')
    today = {'fmt': 'D', 'color': 'C2', 'mfc': 'none', 'capsize': 4}
    top.errorbar(TODAY, 19.9, 3.0, label='printed there for today', **today)
    top.plot(age, np.round(power / 1e12, 1), 'o', color='C1', mfc='none', label='PROTEUS')
    for error, limit, marker, color, label in (
        (paper_error, PAPER_RTOL, 'o', 'C0', 'published budget'),
        (hand_error, HAND_RTOL, 's', 'C3', 'hand calculation'),
    ):
        low.plot(age, np.round(100 * error, 1), marker, color=color, mfc='none', label=label)
        for bound in (-100 * limit, 100 * limit):
            low.axhline(bound, color=color, lw=0.8)
    top.set(ylabel='power [TW]', ylim=(0, None))
    low.set(xlabel='age of the star [Gyr]', ylabel='difference [%]')
    fig.canvas.draw()
    for ax, columns in ((top, 1), (low, 2)):
        legend = ax.legend(
            loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=columns
        )
        fig.canvas.draw()
        box = legend.get_window_extent()
        assert box.y0 >= ax.bbox.y1 and 0 < box.x0 and box.x1 < fig.bbox.x1
    assert top.yaxis.label.get_window_extent().y0 > low.yaxis.label.get_window_extent().y1
    return fig


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_radiogenic_power_is_that_of_the_silicate_earth(
    tmp_path, validation_plot, record_property
):
    """The power of each row agrees with McDonough et al. (2020), Table 3, to 2 %, and with the
    decay data of Ruedas (2017), Table 2, times the mantle mass by hand to 0.3 %.

    The tables of McDonough et al. give the 19.9 TW that the paper prints for today, less the
    0.1 TW of Rb and Sm. A calculation that counts the neutrinos as heat, takes the planet for
    the mantle, applies the amounts at the start of the run or takes the atom fraction of 40K as
    a mass fraction falls outside the limits.
    """
    ages = np.array(AGES)
    today = _heating(MCDONOUGH, TODAY) * PAPER_MASS / 1e12
    assert today == pytest.approx(19.8, abs=0.05)
    hand = _heating(RUEDAS, ages)
    wrong = {
        'neutrinos': _heating(RUEDAS, ages, neutrinos=1.0),
        'planet mass': hand / (1 - CORE_FRACTION),
        'start of the run': _heating(RUEDAS, TODAY),
        # 39.9640 g/mol is 40K, so this reads its atom fraction as a mass fraction.
        'atom fraction of 40K': hand + _heating(RUEDAS[:1], ages) * (39.0983 / 39.9640 - 1),
    }
    for name, heating in wrong.items():
        assert np.all(np.abs(heating / hand - 1) > HAND_RTOL), name

    plotted = []
    for age in AGES:
        rows = _run(tmp_path / f'start_{age}', age)
        assert len(rows) >= 5 and rows['Time'].iloc[-1] == pytest.approx(150.0)
        power = rows['Q_radio_W'].to_numpy()
        now = age + rows['Time'].to_numpy() * 1e-9
        paper_error = power / (_heating(MCDONOUGH, now) * PAPER_MASS) - 1
        hand_error = power / (_heating(RUEDAS, now) * HAND_MASS) - 1
        for name, error in (('paper', paper_error), ('hand', hand_error)):
            record_property(f'{name}_{age}', np.round(100 * error, 4).tolist())
        np.testing.assert_allclose(paper_error, 0.0, atol=PAPER_RTOL)
        np.testing.assert_allclose(hand_error, 0.0, atol=HAND_RTOL)
        largest = (error[np.argmax(np.abs(error))] for error in (paper_error, hand_error))
        plotted.append((power[-1], *largest))
    validation_plot(
        lambda: _figure(ages, *np.array(plotted).T), 'interior_energetics_radiogenic_power'
    )
