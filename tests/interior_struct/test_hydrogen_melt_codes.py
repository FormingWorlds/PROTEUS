"""Dissolved H2 in CALLIOPE, which gives the gas, and in Zalmoxis, which gives the structure.

Both solve the activity model of Gilmore & Stixrude (2026), doi:10.1038/s41586-025-09970-4, with
their own code. Different contents of the melt would make H2 appear or vanish between them.
"""

from __future__ import annotations

import inspect
import itertools

import numpy as np
import pytest

h2_melt = pytest.importorskip('calliope.h2_melt')
saturation = pytest.importorskip('zalmoxis.hydrogen_saturation')

pytestmark = [
    pytest.mark.unit,
    pytest.mark.timeout(30),
    pytest.mark.skipif(
        'x' not in inspect.signature(h2_melt.is_miscible).parameters,
        reason='CALLIOPE before 26.12.28 has no limit of 1 fluid below 2 GPa',
    ),
]

BAR = 1.0e5  # Pa
SHARES = (1.0, 0.9)  # mole fraction of H2 in the gas
PRESSURES = (500.0, 2e3, 5e3, 1e4, 1.5e4, 1.99e4, 2.01e4, 3e4, 5e4, 9e4)  # bar
TEMPERATURES = (1800.0, 2500.0, 3000.0, 3300.0, 3480.0, 3495.0, 3600.0, 3700.0, 4000.0, 5000.0)


def _calliope(share, pressure, temperature):
    """Mole fraction of H2 and kg of H2 per kg of dry melt, NaN for one fluid."""
    x = h2_melt.h2_mole_fraction(share * pressure, pressure, temperature)
    if h2_melt.is_miscible(pressure, temperature, x):
        return np.nan, np.nan
    return x, 1e-6 * h2_melt.h2_ppmw(share * pressure, pressure, temperature)


def _zalmoxis(share, pressure, temperature, a):
    """The same from Zalmoxis with the parameter ``a`` in J/mol."""
    law = saturation.GILMORE2026._replace(a=a)
    pair = saturation.coexisting_fluids(pressure * BAR, temperature, share, law)
    if pair.one_fluid:
        return np.nan, np.nan
    return pair.x_melt, pair.w_melt / (1.0 - pair.w_melt)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_both_codes_dissolve_the_same_hydrogen():
    """At 200 states from 0.05 to 9 GPa and 1800 to 5000 K both codes find the same number of
    fluids, the same mole fraction to 1e-9 and the same mass per dry melt to 1e-4 (their molar
    masses of MgSiO3 differ by 3e-5). The parameter of the paper, 75 kJ/mol, on one side only
    misses by more than 5 %."""
    states = list(itertools.product(SHARES, PRESSURES, TEMPERATURES))
    gas = np.array([_calliope(*state) for state in states])
    structure = np.array([_zalmoxis(*state, h2_melt.A) for state in states])
    one_fluid = np.isnan(gas[:, 0])
    assert len(states) == 200 and 0 < one_fluid.sum() < 100
    np.testing.assert_array_equal(np.isnan(structure[:, 0]), one_fluid)
    both = ~one_fluid
    np.testing.assert_allclose(structure[both, 0], gas[both, 0], rtol=1e-9)
    np.testing.assert_allclose(structure[both, 1], gas[both, 1], rtol=1e-4)
    assert np.all((gas[both] > 0) & (gas[both] < 1))
    other, _ = _zalmoxis(1.0, 5e3, 3000.0, 75000.0)
    assert h2_melt.A > 80000.0
    assert other / _calliope(1.0, 5e3, 3000.0)[0] - 1.0 > 0.05


@pytest.mark.physics_invariant
def test_both_codes_change_at_the_same_critical_temperature():
    """At 1.9 GPa both contents run through the critical temperature of 2 GPa without a jump, and
    at 2 GPa both codes have one fluid from there on."""
    critical = h2_melt.critical_temperature(2e4)
    law = saturation.GILMORE2026._replace(a=h2_melt.A)
    assert saturation.critical_temperature(2e9, law) == pytest.approx(critical, rel=1e-9)
    for temperature, fluids in ((critical - 1.0, 2), (critical + 1.0, 1)):
        x, _ = _calliope(1.0, 2e4, temperature)
        y, _ = _zalmoxis(1.0, 2e4, temperature, h2_melt.A)
        assert np.isnan(x) == np.isnan(y) == (fluids == 1)
    near = [_calliope(1.0, 1.9e4, critical + d)[0] for d in (-1.0, 1.0)]
    mine = [_zalmoxis(1.0, 1.9e4, critical + d, h2_melt.A)[0] for d in (-1.0, 1.0)]
    np.testing.assert_allclose(mine, near, rtol=1e-9)
    assert abs(near[1] / near[0] - 1.0) < 0.02
