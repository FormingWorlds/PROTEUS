"""Crystallisation of a mantle with the equilibrium MgSiO3 melting curve.

The coupled planet cools through the onset of crystal separation. The solidus in
Aragog must follow the same curve as the structure and the recorded settings.
"""

from __future__ import annotations

import os
import tempfile
import tomllib
from pathlib import Path

import numpy as np
import pytest

from proteus import Proteus
from proteus.interior_struct import table_options, zalmoxis
from proteus.interior_struct.melting_curve_check import TABLE_TOLERANCE
from tests.integration.test_slow_aragog_resume import STATE_RTOL, _ensure_aragog_data

pytestmark = [
    pytest.mark.slow,
    pytest.mark.timeout(3600),
    pytest.mark.skipif(
        os.environ.get('PROTEUS_CI_NIGHTLY') != '1',
        reason='requires AGNI and SOCRATES (PROTEUS_CI_NIGHTLY=1)',
    ),
]
PLANET = Path(__file__).parents[1] / 'data' / 'first_crystals' / 'planet.toml'


@pytest.fixture
def planet():
    """Run to 85 percent melt and restore the table options of this process."""
    before = {opt: table_options.selected_value(opt) for opt in table_options.OPTIONS}
    try:
        # SOCRATES limits the length of spectral file paths to 132 bytes.
        with tempfile.TemporaryDirectory(prefix='melt') as folder:
            out = Path(folder) / 'run'
            config = Path(folder) / 'planet.toml'
            text = PLANET.read_text()
            assert text.count('path = "auto"') == 1
            config.write_text(text.replace('path = "auto"', f'path = "{out}"'))
            runner = Proteus(config_path=config)
            _ensure_aragog_data(runner)
            runner.start(resume=False, offline=True)
            yield runner, tomllib.loads((out / 'init_coupler.toml').read_text())
    finally:
        for option, value in before.items():
            table_options.use_value(option, value)
        zalmoxis._clear_superliquidus_cache()


@pytest.mark.physics_invariant
def test_first_crystals_follow_the_equilibrium_solidus(planet):
    """Check the solidus at 10 and 25 GPa and the cumulative mantle heat budget.

    The solidus is 0.8 times the Zalmoxis equilibrium liquidus. The published
    PALEOS curve gives 2416.8 and 3067.0 K at these pressures. The tolerance
    covers interpolation in the pressure-entropy tables.
    """
    runner, record = planet
    solver = runner.interior_o.aragog_solver
    pressure = np.array([10.0, 25.0]) * 1.0e9
    eos = solver.entropy_eos
    solidus = eos.temperature(pressure, eos.solidus_entropy(pressure))
    np.testing.assert_allclose(solidus, [1952.5, 2400.1], atol=TABLE_TOLERANCE, rtol=0)
    settings = record['interior_struct']['zalmoxis']
    assert settings['mantle_melting_curve'] == 'equilibrium'
    assert settings['liquidus_curve'] == 'exact'
    energy = solver.parameters.energy
    assert energy.gravitational_separation and energy.separation_subcell
    mixed = solver.parameters.phase_mixed
    assert mixed.rheological_transition_melt_fraction == pytest.approx(0.36)
    assert mixed.rheological_transition_width == pytest.approx(0.05)
    solid = solver.parameters.phase_solid
    law = solid.rheology
    assert law.enabled and solid.viscosity == pytest.approx(1.0e18)
    assert (law.g_homologous, law.t_sol_0, law.arrhenius_t_ref) == pytest.approx(
        (13.18, 1464.8, 1464.8)
    )

    rows = runner.hf_all
    melt = rows['Phi_global'].to_numpy()
    assert np.all((0 <= melt) & (melt <= 1))
    assert melt[0] >= 0.96 and melt[-1] <= 0.85
    assert np.any((melt < 0.97) & (melt > 0.85))
    assert (rows['interior_converged'] >= 0).all()
    assert (rows.loc[rows['Time'] > 0, 'interior_converged'] == 1).all()
    heat = rows['E_state_heat_cons_J'].iloc[-1]
    assert np.isfinite(heat) and heat < 0
    assert rows['dE_predicted_cons_J'].iloc[-1] == pytest.approx(heat, rel=STATE_RTOL)
