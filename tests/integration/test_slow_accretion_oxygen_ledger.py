"""Slow test: the oxygen of an impactor under ``planet.fO2_source = 'from_mantle_redox'``.

Source: ``proteus.accretion.wrapper.apply_impact`` with
``proteus.outgas.wrapper.outgassing_derives_o_kg_total``. Under from_mantle_redox
CALLIOPE fixes the fO2 at the offset of the melt redox state and derives ``O_kg_total``
on every call, so oxygen added to that budget is replaced at the next call. A short
Earth run with 1 dummy impact checks where the oxygen of the impactor goes.

Contract clauses checked:
  - the accreted rock equals the impact mass: the oxygen of the impactor is in it
  - ``M_volatile_change`` takes none of the impactor oxygen, which no volatile reservoir
    holds once the outgassing derives ``O_kg_total`` again
"""

from __future__ import annotations

import numpy as np
import pytest

from proteus import Proteus
from proteus.utils.constants import M_earth
from proteus.utils.data import download_sufficient_data

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

# One impact of 0.01 Earth masses with 1000 ppmw oxygen and no atmosphere loss.
IMPACT_MASS = 0.01 * M_earth
IMPACT_O = 1000.0e-6 * IMPACT_MASS

CONFIG = """config_version = "3.1"
[params]
[params.dt]
minimum = 100.0
rtol = 0.2
[params.stop]
[params.stop.solid]
phi_crit = 0.0001
[params.stop.iters]
minimum = 1
maximum = 13
[params.out]
path = "{path}"
plot_mod = "none"
archive_mod = "none"
[orbit]
semimajoraxis = 1.0
[planet]
mass_tot = 1.0
volatile_mode = "elements"
fO2_source = "from_mantle_redox"
[planet.elements]
O_mode = "ic_chemistry"
H_mode = "oceans"
H_budget = 0.5
C_mode = "kg"
C_budget = 2.73e+20
[interior_struct]
[interior_struct.zalmoxis]
update_interval = 0.0
# The mantle stays liquid and above 2000 K, so the low-T solid table is never read.
lowt_extension = false
[outgas]
module = "calliope"
fO2_shift_IW = 2
[atmos_clim]
module = "dummy"
rayleigh = false
cloud_enabled = false
p_top = 1e-06
[escape]
module = "dummy"
[escape.dummy]
rate = 0.0
[accretion]
module = "dummy"
impactor_volatiles = "ppmw"
impactor_O_ppmw = 1000.0
[accretion.dummy]
mass_accreted = 0.01
num_impacts = 1
time_last = 1000.0
timescale = 1000.0
"""


@pytest.fixture(scope='module')
def impact_rows(tmp_path_factory):
    """Run the Earth case past its impact; return the helpfile rows before and after it."""
    run_dir = tmp_path_factory.mktemp('o_ledger')
    config_path = run_dir / 'config.toml'
    config_path.write_text(CONFIG.format(path=run_dir / 'out'))
    runner = Proteus(config_path=config_path)
    # Fetch the reference data here; the run itself starts offline.
    runner.config.params.offline = False
    try:
        download_sufficient_data(runner.config)
    finally:
        runner.config.params.offline = True
    runner.start(resume=False, offline=True)
    hf = runner.hf_all
    hit = np.flatnonzero(hf['n_impacts_applied'].to_numpy(float) > 0)
    assert hit.size, 'the run ended before the impact'
    assert hit[0] > 0, 'the impact is on the first row, so no row precedes it'
    return hf.iloc[hit[0] - 1], hf.iloc[-1], hf.iloc[hit[0]]


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_oxygen_of_an_impactor_goes_into_the_rock(impact_rows, validation_plot):
    """Mass conservation of the impact: with no atmosphere loss, the accreted rock is the
    whole impact mass, 5.972e22 kg, and holds the 5.972e19 kg of impactor oxygen. Rock
    without that oxygen misses the impact mass by 1e-3 of it, far outside 1e-12. The
    volatile ledger M_volatile_change takes less than 1e-3 of the impactor oxygen; booked
    as a volatile, it would take all of it. On the impact row the oxygen total is the one
    the outgassing derives, the sum of its atmosphere, melt and solid parts."""
    pre, last, post = impact_rows
    rock = float(last['M_accreted_rock'])
    assert rock == pytest.approx(IMPACT_MASS, rel=1e-12)
    in_rock = rock - (IMPACT_MASS - IMPACT_O)
    in_ledger = float(post['M_volatile_change']) - float(pre['M_volatile_change'])
    assert abs(in_ledger) < 1e-3 * IMPACT_O
    # Checks the derivation: the next outgassing call overwrites O_kg_total under both
    # bookings, so the M_volatile_change assertion above is the one that checks the booking.
    parts = sum(float(post[f'O_kg_{r}']) for r in ('atm', 'liquid', 'solid'))
    assert float(post['O_kg_total']) == pytest.approx(parts, rel=1e-12)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(
            ['In the accreted rock', 'Added to M_volatile_change'],
            # Rounded to the drawing resolution; the asserts above hold the tolerances.
            [round(in_rock / 1e19, 2), round(in_ledger / 1e19, 2)],
            width=0.5,
            label='This run',
        )
        line = ax.axhline(IMPACT_O / 1e19, ls='--', label='Oxygen of the impactor')
        ax.set_ylim(-0.5, 9.0)
        ax.set_ylabel(r'Impactor oxygen [$10^{19}$ kg]')
        legend = ax.legend(loc='upper right')
        fig.tight_layout()
        fig.canvas.draw()
        box = legend.get_window_extent()
        y_line = ax.transData.transform((0.0, line.get_ydata()[0]))[1]
        assert not box.y0 <= y_line <= box.y1, 'the legend covers the impactor line'
        return fig

    validation_plot(figure, 'accretion_wrapper_oxygen_ledger')
