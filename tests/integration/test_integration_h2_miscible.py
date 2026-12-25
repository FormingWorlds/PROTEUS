"""Integration test: a run in which H2 and melt are 1 fluid goes on, also after a resume.

``input/dummy.toml`` with CALLIOPE, the law 'basalt_gilmore26' and an H budget of 10 wt% of
the mantle starts below 2 GPa. As it cools, H2 leaves the melt, the pressure passes 2 GPa, and
later the melt cools below the critical temperature. The first leg stops between the two, and
a second leg resumes it from the helpfile.

Contract clauses checked:
  - H2_miscible goes 0, 1, 0, and the run goes on past both changes
  - a leg in the state logs 1 warning, not 1 per step, and a leg after it logs none
  - the resumed run keeps the flag of the stored rows
  - a planet that starts in the state logs its first row, not a trial of the structure solve

See also:
- docs/How-to/testing.md
- docs/Explanations/test_framework.md
"""

from __future__ import annotations

import numpy as np
import pytest
from helpers import PROTEUS_ROOT

from proteus import Proteus

pytest.importorskip('calliope')

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300)]


def _leg(output, stop_time, resume, H_ppmw=1.0e5):
    """Run the planet to ``stop_time`` [yr]; return the helpfile and the warnings of this leg."""
    runner = Proteus(config_path=PROTEUS_ROOT / 'input' / 'dummy.toml')
    config = runner.config
    config.params.out.path, config.params.out.plot_mod = str(output), None
    config.params.out.archive_mod = 'none'
    runner.init_directories()
    config.params.stop.time.minimum, config.params.stop.time.maximum = 1.0, stop_time
    config.params.dt.initial = config.params.dt.minimum = 50.0
    config.params.dt.maximum = 200.0
    config.outgas.module, config.outgas.fO2_shift_IW = 'calliope', -3.0
    config.outgas.calliope.solubility_H2 = 'basalt_gilmore26'
    config.planet.elements.H_budget = H_ppmw
    before = {p: p.stat().st_size for p in output.glob('proteus_*.log')}
    runner.start(resume=resume, offline=True)
    text = ''.join(p.read_text()[before.get(p, 0) :] for p in output.glob('proteus_*.log'))
    return runner.hf_all, [line for line in text.splitlines() if 'are 1 fluid' in line]


@pytest.mark.physics_invariant
def test_a_miscible_run_goes_on_and_keeps_its_marks_after_a_resume(tmp_path):
    """The stored flags are unchanged after the resume, and the state ends as the melt cools."""
    first, warned = _leg(tmp_path / 'run', 1.0e3, resume=False)
    assert first['H2_miscible'].iloc[[0, -1]].tolist() == [0.0, 1.0]
    assert first['P_surf'].iloc[-1] > 2.0e4
    assert len(warned) == 1

    both, warned = _leg(tmp_path / 'run', 2.6e3, resume=True)
    assert len(warned) == 1
    np.testing.assert_array_equal(both['H2_miscible'][: len(first)], first['H2_miscible'])
    after = both.iloc[len(first) :]
    assert after['H2_miscible'].iloc[[0, -1]].tolist() == [1.0, 0.0]
    assert (np.diff(after['H2_miscible']) <= 0.0).all()  # the cooling run leaves it once
    assert after['T_magma'].iloc[-1] < after['T_magma'].iloc[0]

    _, warned = _leg(tmp_path / 'run', 2.8e3, resume=True)  # resumed after the state ended
    assert warned == []


def test_a_planet_that_starts_miscible_logs_its_first_row(tmp_path):
    """The start of the dummy structure solves the chemistry at trial masses of the interior,
    at other pressures than row 0; the log holds the pressure of row 0 only."""
    rows, warned = _leg(tmp_path / 'run', 50.0, resume=False, H_ppmw=3.0e5)
    assert rows['H2_miscible'].iloc[:2].tolist() == [1.0, 1.0]
    assert len(warned) == 1
    first = rows.iloc[0]
    place = f't = 0 yr (T_magma = {first.T_magma:.0f} K, P_vol = {first.P_vol:.5g} bar)'
    assert place in warned[0]
