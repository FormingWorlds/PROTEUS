"""Slow validation: a coupled planet with long steps and a heat loss that follows the magma.

The planet of ``input/tutorials/tutorial_heat_loss.toml`` cools for 20 kyr with the real Aragog
and AGNI. Its steps grow up to 1.8 kyr. The reference is the same planet with the held heat loss
and steps of at most 25 yr, short enough that the way the flux changes inside a step does not
matter. This run takes more than an hour, so its rows are stored. The file also holds the run
with the long steps and the held heat loss, which shows what the limits of the test tell apart, and
the rows of the run of the test. The plot comes from the file, because the last digits of a run
differ between Linux and macOS; the test compares its run with the stored rows.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from helpers import PROTEUS_ROOT

pytestmark = [pytest.mark.slow, pytest.mark.timeout(5400)]

STORED = PROTEUS_ROOT / 'tests/validation/data/surface_flux_law/grey_planet_20kyr.csv'
END, LATE = 2.0e4, 1.0e4  # [yr] end of the run, and the time after which rows are compared
T_LIMIT = 5.0  # [K] distance of T_magma from the reference
HEAT_RTOL = 0.01  # distance of the heat lost from the reference
T_SAME = 0.05  # [K] distance of T_magma from the stored row of the same run
SAME_RTOL = 1e-3  # distance of the time, the heat loss and the heat lost from that row


def _heat(rows):
    """Heat lost up to each row [W m-2 yr]; F_int is the mean of the step before."""
    return np.cumsum(rows['F_int'] * np.diff(rows['Time'], prepend=0.0))


def _late_miss(rows, reference):
    """Time [yr] of each row after LATE, and its T_magma minus that of the reference [K]."""
    late = rows[(rows['Time'] > LATE) & (rows['Time'] <= END)]
    T_ref = np.interp(late['Time'], reference['Time'], reference['T_magma'])
    return late['Time'], late['T_magma'] - T_ref


def _draw(stored):
    """T_magma of the 3 stored runs, and the distance of the 2 with long steps from the one with
    short steps."""
    import matplotlib.pyplot as plt

    fig, (top, low) = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True)
    ref = stored['short']
    line = ref.iloc[::4]  # 1 point per 100 yr keeps the file small
    top.plot(line['Time'] / 1e3, line['T_magma'], '-', lw=4, alpha=0.4, label='25 yr steps')
    low.axhspan(-T_LIMIT, T_LIMIT, alpha=0.2, lw=0)
    for law in ('follow', 'held'):
        rows = stored[law][stored[law]['Time'] <= END]
        (dots,) = top.plot(rows['Time'] / 1e3, rows['T_magma'], '.-', ms=5, lw=1, label=law)
        time, miss = _late_miss(rows, ref)
        low.plot(time / 1e3, miss, '.-', ms=5, lw=1, color=dots.get_color())
    top.set_ylabel(r'$T_\mathrm{magma}$ [K]')
    low.set_ylabel('Difference [K]')
    low.set_xlabel('Time [kyr]')
    top.set_title('(a)')
    low.set_title('(b)')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(*top.get_legend_handles_labels(), loc='upper center', ncols=3)
    return fig


@pytest.mark.skipif(
    os.environ.get('PROTEUS_CI_NIGHTLY', '0') != '1',
    reason='needs the Julia AGNI install (PROTEUS_CI_NIGHTLY=1)',
)
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_long_steps_with_the_law_follow_the_planet_with_short_steps(request, validation_plot):
    """Validation: with steps of up to 1.8 kyr the law keeps T_magma within 5 K and the heat lost
    within 1 % of the run with short steps after 10 kyr, and the magma never warms. The stored run
    with the held heat loss and the same rule for the steps is off by more than 45 K, so the
    limit of 5 K tells the 2 laws apart."""
    from proteus import Proteus
    from proteus.utils.data import download_sufficient_data

    table = pd.read_csv(STORED, comment='#')
    stored = {run: rows.reset_index(drop=True) for run, rows in table.groupby('run')}
    assert set(stored) == {'short', 'held', 'follow'} and not table.isna().any(axis=None)
    # SOCRATES reads file names of at most 132 bytes, so the output is not under tmp_path
    folder = tempfile.TemporaryDirectory(prefix='law')
    request.addfinalizer(folder.cleanup)
    planet = Proteus(config_path=PROTEUS_ROOT / 'input/tutorials/tutorial_heat_loss.toml')
    planet.config.params.out.path = str(Path(folder.name) / 'out')
    planet.config.params.stop.time.maximum = END
    planet.init_directories()
    download_sufficient_data(planet.config)
    planet.start(offline=True)

    rows = planet.hf_all[planet.hf_all['Time'] > 0.0].reset_index(drop=True)
    ref = stored['short']
    assert END <= rows['Time'].iloc[-1] < END + 1.0 and np.diff(rows['Time']).max() > 1000.0
    assert np.diff(rows['T_magma']).max() < 1.0
    assert np.abs(_late_miss(rows, ref)[1]).max() < T_LIMIT
    for t in (LATE, 1.5e4, END):
        lost = [np.interp(t, run['Time'], _heat(run)) for run in (rows, ref)]
        assert lost[0] == pytest.approx(lost[1], rel=HEAT_RTOL), t
    assert np.abs(_late_miss(stored['held'], ref)[1]).max() > 9.0 * T_LIMIT
    same, left = stored['follow'], f'the run left the rows of follow in {STORED.name}'
    np.testing.assert_allclose(rows['Time'], same['Time'], rtol=SAME_RTOL, err_msg=left)
    np.testing.assert_allclose(rows['T_magma'], same['T_magma'], 0.0, T_SAME, err_msg=left)
    np.testing.assert_allclose(rows['F_int'], same['F_int'], rtol=SAME_RTOL, err_msg=left)
    np.testing.assert_allclose(_heat(rows), _heat(same), rtol=SAME_RTOL, err_msg=left)
    validation_plot(lambda: _draw(stored), 'interior_energetics_surface_flux_law')
