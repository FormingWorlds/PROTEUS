"""Fe metal saturation against the liquid Fe - liquid FeO buffer IW*
(``src/proteus/interior_chem/metal_iwstar.py``).

Covers the 'iwstar' metal model of the melt redox tracker: the IW* buffer of
Hirschmann (2022) Eq 8, the metal activity implied by a melt fO2 against it, and
the reaction extent that brings a supersaturated cell to equilibrium with metal.

Invariants and contract clauses exercised here:

* Published benchmark: IW* reproduces the IW* of Hirschmann (2022) Table 1 for
  Earth (2250-4100 K, 28-53 GPa), and the saturation Delta-IW* reproduces his
  -1.91 for the bulk-silicate-Earth FeO content and a McDonough (2003) core alloy.
* Pressure term: dropping int (V_FeO - V_Fe) dP moves IW* by several log units
  at core-formation pressures, so the benchmark discriminates it.
* Alloy activity: a metal of activity a shifts the saturation Delta-IW* by
  exactly -2 log10(a), and forms more metal from the same melt.
* Mass balance: the extent conserves Fe and O identically, and leaves the
  tested cell exactly on the saturation line (log10 a_Fe = 0).
* Monotonicity: a more supersaturated melt forms more metal; an
  undersaturated one forms none.
* Limit and error contracts: an empty reservoir gives no reaction; T <= 0, a
  metal activity outside (0, 1] and a non-positive slope raise.
"""

from __future__ import annotations

import numpy as np
import pytest

from proteus.interior_chem.metal_iwstar import (
    log10_activity_fe,
    log10_fO2_iwstar,
    saturation_dIW,
    solve_extent,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# Hirschmann (2022) Table 1, Earth with the McDonough (2003) core (a_Fe = 0.791):
# T [K], P [GPa], log10 fO2, Delta-IW*. IW* = log10 fO2 - Delta-IW*.
_H22_EARTH = [
    (2250.0, 28.0, -0.47, -1.91),
    (4100.0, 40.0, 2.49, -1.91),
    (3250.0, 50.0, 4.00, -1.91),
    (3600.0, 53.0, 4.25, -1.91),
    (3300.0, 35.0, 1.75, -1.91),
]
# Eq 21 slope 1 / a of the tracker (redox._A = 0.19317)
_SLOPE = 1.0 / 0.19317
# BSE-like melt on a single-cation basis, f = 0.1, asymmetric so swapped
# Fe2+ and Fe3+ slots cannot pass by symmetry.
_N_FET, _N_SIL = 0.1089, 1.9684
_N2, _N3 = 0.9 * _N_FET, 0.1 * _N_FET


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_iwstar_reproduces_hirschmann_2022_table1_for_earth():
    """IW* at the five Earth core-formation conditions of Hirschmann (2022)
    Table 1 matches his IW* (log10 fO2 - Delta-IW*) within 0.03 log units.
    His buffer uses Komabayashi (2014) liquid Gibbs energies and JANAF O2,
    this one Kowalski & Spencer (1995) and the SGTE O2 of Schaefer et al.'s
    script, hence the tolerance."""
    for T, P, lf, dws in _H22_EARTH:
        iw = float(log10_fO2_iwstar(T, P))
        assert iw == pytest.approx(lf - dws, abs=0.03), (T, P)
        # Guard: without the pressure term the buffer is several log units lower.
        assert iw - float(log10_fO2_iwstar(T, 1.0e-4)) > 3.0
        assert np.isfinite(iw)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_saturation_dIW_reproduces_hirschmann_2022_table1():
    """Hirschmann (2022) Table 1: X_FeO = 0.056 (8 wt% FeO), gamma_FeO = 1.55 and
    a_Fe = 0.791 give Delta-IW* = -1.91. A pure-Fe metal would give -2.12, and a
    missing factor 2 about -0.96, both outside the tolerance."""
    sat = saturation_dIW(0.056, 1.0, 0.791)
    assert sat == pytest.approx(-1.91, abs=0.015)
    assert abs(saturation_dIW(0.056, 1.0, 1.0) - (-1.91)) > 0.15
    assert abs(0.5 * sat - (-1.91)) > 0.5
    assert sat < 0.0


@pytest.mark.physics_invariant
def test_alloy_activity_shifts_the_saturation_by_minus_two_log_a():
    """Metal of activity a coexists with the melt at a Delta-IW* higher by
    -2 log10(a): 0.602 for a = 0.5, not 0.301 (exponent 1) or 0."""
    shift = saturation_dIW(_N2, _N_SIL, 0.5) - saturation_dIW(_N2, _N_SIL, 1.0)
    assert shift == pytest.approx(-2.0 * np.log10(0.5), rel=1e-12)
    assert abs(shift - 0.301) > 0.2


@pytest.mark.physics_invariant
def test_activity_is_zero_on_the_saturation_line_and_positive_below_it():
    """log10 a_Fe = 0 exactly where Delta-IW* equals the saturation value; a
    melt 1 log unit more reduced is supersaturated by +0.5 (the 1/2 of the IW
    reaction), one 1 log unit more oxidised undersaturated by -0.5."""
    iw = 3.0
    sat = saturation_dIW(_N2, _N_SIL)
    on = float(log10_activity_fe(iw + sat, iw, _N2, _N_SIL))
    below = float(log10_activity_fe(iw + sat - 1.0, iw, _N2, _N_SIL))
    above = float(log10_activity_fe(iw + sat + 1.0, iw, _N2, _N_SIL))
    assert on == pytest.approx(0.0, abs=1e-12)
    assert below == pytest.approx(0.5, rel=1e-12)
    assert above == pytest.approx(-0.5, rel=1e-12)


def _log_afe_after(xi, lf0, iw, a_fe_metal=1.0):
    """log10 a_Fe of the cell after the reaction, with Eq 21 updated by its slope."""
    n2, n3, n_sil = _N2 - 3.0 * xi, _N3 + 2.0 * xi, _N_SIL - xi
    lf = lf0 + _SLOPE * (np.log10(n3 / n2) - np.log10(_N3 / _N2))
    return float(log10_activity_fe(lf, iw, n2, n_sil, a_fe_metal))


@pytest.mark.physics_invariant
def test_extent_brings_the_cell_to_saturation_and_conserves_iron_and_oxygen():
    """A cell 2 log units below its saturation line (6000 K, 100 GPa buffer)
    forms metal until log10 a_Fe = 0; Fe (n2 + n3 + xi) and O (n2 + 1.5 n3) are
    unchanged, and Fe3+/FeT rises because Fe leaves as metal."""
    iw = float(log10_fO2_iwstar(6000.0, 100.0))
    lf0 = iw + saturation_dIW(_N2, _N_SIL) - 2.0
    xi = solve_extent(lf0, iw, _N2, _N3, _N_SIL, _SLOPE)
    n2, n3 = _N2 - 3.0 * xi, _N3 + 2.0 * xi
    assert 0.0 < xi < _N2 / 3.0
    assert _log_afe_after(xi, lf0, iw) == pytest.approx(0.0, abs=1e-9)
    assert n2 + n3 + xi == pytest.approx(_N_FET, rel=1e-12)
    assert n2 + 1.5 * n3 == pytest.approx(_N2 + 1.5 * _N3, rel=1e-12)
    assert n3 / (n2 + n3) > 0.1


@pytest.mark.physics_invariant
def test_more_supersaturated_melt_and_lower_metal_activity_form_more_metal():
    """The extent grows with the supersaturation (0.5, 1, 2 log units below the
    line) and with a lower metal activity (alloy) at fixed melt fO2."""
    iw = 5.0
    sat = saturation_dIW(_N2, _N_SIL)
    xis = [solve_extent(iw + sat - d, iw, _N2, _N3, _N_SIL, _SLOPE) for d in (0.5, 1.0, 2.0)]
    assert xis[0] < xis[1] < xis[2]
    lf0 = iw + sat - 0.5
    pure = solve_extent(lf0, iw, _N2, _N3, _N_SIL, _SLOPE, 1.0)
    alloy = solve_extent(lf0, iw, _N2, _N3, _N_SIL, _SLOPE, 0.79)
    assert alloy > pure > 0.0
    assert _log_afe_after(alloy, lf0, iw, 0.79) == pytest.approx(0.0, abs=1e-9)


def test_undersaturated_or_empty_melt_forms_no_metal():
    """Above the saturation line, with no Fe3+, no Fe2+ or a non-finite fO2 the
    extent is 0 (forward reaction only)."""
    iw = 5.0
    lf_above = iw + saturation_dIW(_N2, _N_SIL) + 0.3
    assert solve_extent(lf_above, iw, _N2, _N3, _N_SIL, _SLOPE) == 0.0
    lf_below = iw + saturation_dIW(_N2, _N_SIL) - 1.0
    assert solve_extent(lf_below, iw, _N2, 0.0, _N_SIL, _SLOPE) == 0.0
    assert solve_extent(lf_below, iw, 0.0, _N3, _N_SIL, _SLOPE) == 0.0
    assert solve_extent(float('nan'), iw, _N2, _N3, _N_SIL, _SLOPE) == 0.0


def test_one_bar_and_below_carry_no_pressure_term():
    """At and below 1 bar the buffer is the standard-state value: 0 GPa and
    1e-4 GPa agree, and 1 GPa lies above both (V_FeO > V_Fe)."""
    T = np.array([2500.0, 2500.0, 2500.0])
    iw = log10_fO2_iwstar(T, np.array([0.0, 1.0e-4, 1.0]))
    assert iw[0] == pytest.approx(iw[1], abs=1e-12)
    assert iw[2] > iw[1]
    assert np.all(np.isfinite(iw))


def test_invalid_inputs_raise():
    """T <= 0, a metal activity outside (0, 1], a non-positive Eq 21 slope and
    an empty reservoir in the saturation line are rejected."""
    with pytest.raises(ValueError, match='T > 0'):
        log10_fO2_iwstar(0.0, 10.0)
    for bad in (0.0, -0.1, 1.2):
        with pytest.raises(ValueError, match='a_fe_metal'):
            saturation_dIW(_N2, _N_SIL, bad)
    with pytest.raises(ValueError, match='slope'):
        solve_extent(0.0, 1.0, _N2, _N3, _N_SIL, 0.0)
    with pytest.raises(ValueError, match='n2 > 0'):
        saturation_dIW(0.0, _N_SIL)
