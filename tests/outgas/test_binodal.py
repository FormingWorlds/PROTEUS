"""Unit tests for the binodal H2 partitioning module
(``proteus.outgas.binodal``).

Exercises early-return guards, the names and the unit of the Zalmoxis
weight function, the sigma plumbing, and
the bookkeeping that recomputes partial pressures, VMRs, and the
atmospheric mean molecular weight after redistribution.

Anti-happy-path coverage:

- Each early-return guard (H2 not included, zero H2 mass, missing
  state variables) is tested individually so a regression that
  drops one of them is caught.
- Sigma is mocked at three discriminating values (0, 0.5, 1) to
  verify the linear partition ``H2_kg_liquid = sigma * H2_kg_total``
  and the H2_solid := 0 invariant.
- VMR closure is checked: the new ``H2_vmr`` plus the other
  species' VMRs must sum to 1.0 exactly within float precision.
- Adversarial inputs: zero ``M_mantle``, zero ``R_int``, and zero
  ``gravity`` must all trip the guard, leaving ``hf_row``
  unchanged.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest

from proteus.outgas import binodal
from proteus.outgas.binodal import apply_binodal_h2
from proteus.utils.constants import gas_list

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _make_config(h2_included: bool = True) -> Any:
    """Minimal Config stub exposing ``config.outgas.calliope.is_included``."""
    calliope = SimpleNamespace(
        is_included=lambda species: h2_included if species == 'H2' else False
    )
    outgas = SimpleNamespace(calliope=calliope)
    return cast(Any, SimpleNamespace(outgas=outgas))


def _make_hf_row(
    *,
    H2_kg_total: float = 1e18,
    H2_kg_atm: float = 1e18,
    H2_kg_liquid: float = 0.0,
    T_magma: float = 3000.0,
    P_surf_bar: float = 100.0,
    M_mantle: float = 4e24,
    R_int: float = 6.371e6,
    gravity: float = 9.81,
    extra: dict | None = None,
) -> dict:
    row = {
        'H2_kg_total': H2_kg_total,
        'H2_kg_atm': H2_kg_atm,
        'H2_kg_liquid': H2_kg_liquid,
        'T_magma': T_magma,
        'P_surf': P_surf_bar,
        'M_mantle': M_mantle,
        'R_int': R_int,
        'gravity': gravity,
        # Seed the other species so VMR closure can be checked.
        'H2O_bar': 100.0,
    }
    for s in gas_list:
        row.setdefault(s + '_bar', 0.0)
    if extra:
        row.update(extra)
    return row


# ---------------------------------------------------------------------------
# Early-return guards
# ---------------------------------------------------------------------------


def test_returns_early_when_h2_not_included_in_calliope():
    """If CALLIOPE does not include H2 the function must return without
    touching ``hf_row``."""
    cfg = _make_config(h2_included=False)
    hf_row = _make_hf_row()
    snapshot = dict(hf_row)
    apply_binodal_h2(hf_row, cfg)
    assert hf_row == snapshot
    # No-side-effect discriminator: the binodal partition writes the
    # bookkeeping keys H2_mol_total, H2_kg_solid, atm_kg_per_mol when
    # the partition path runs. A regression that bypassed the guard
    # would seed at least one of these keys on hf_row even if the
    # numerical state happened to equal the input.
    assert 'H2_mol_total' not in hf_row
    assert 'atm_kg_per_mol' not in hf_row


def test_returns_early_for_zero_h2_total_mass():
    """Zero total H2 mass: no partitioning, no log noise."""
    cfg = _make_config()
    hf_row = _make_hf_row(H2_kg_total=0.0)
    snapshot = dict(hf_row)
    apply_binodal_h2(hf_row, cfg)
    assert hf_row == snapshot
    # No-side-effect discriminator: as in the not-included guard, the
    # zero-mass guard must short-circuit before the bookkeeping block
    # that would otherwise seed H2_mol_total / atm_kg_per_mol.
    assert 'H2_mol_total' not in hf_row
    assert 'atm_kg_per_mol' not in hf_row


@pytest.mark.parametrize(
    'override',
    [
        {'T_magma': 0.0},
        {'M_mantle': 0.0},
        {'R_int': 0.0},
        {'gravity': 0.0},
        {'T_magma': -10.0},  # negative is treated identically to zero
    ],
)
def test_returns_early_when_any_state_variable_is_non_physical(override):
    """Each adversarial-zero (or negative) state variable must trip the
    guard separately. A regression that dropped one of these checks
    would let the function continue into a divide-by-zero or NaN path.
    """
    cfg = _make_config()
    hf_row = _make_hf_row(**override)
    snapshot = dict(hf_row)
    apply_binodal_h2(hf_row, cfg)
    assert hf_row == snapshot
    # No-side-effect discriminator: a regression that downgraded any
    # of these adversarial-zero checks to a warning would have entered
    # the partition path and seeded the bookkeeping keys, even if the
    # numerical state happened to round-trip back to the input.
    assert 'H2_mol_total' not in hf_row
    assert 'atm_kg_per_mol' not in hf_row


# ---------------------------------------------------------------------------
# Zalmoxis weight function: name and unit of the composition
# ---------------------------------------------------------------------------


def _load_with_zalmoxis_names(*names):
    """Load a second copy of the module against a Zalmoxis with only these functions.

    Each function records its keyword arguments and returns 0.25.
    """
    calls: list[tuple[str, dict]] = []
    stub = ModuleType('zalmoxis.binodal')
    for name in names:
        setattr(stub, name, lambda _name=name, **kw: calls.append((_name, kw)) or 0.25)
    spec = importlib.util.spec_from_file_location('binodal_copy', binodal.__file__)
    copy = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'zalmoxis.binodal': stub}):
        spec.loader.exec_module(copy)
        hf_row = _make_hf_row()
        copy.apply_binodal_h2(hf_row, _make_config())
    return calls, hf_row


@pytest.mark.parametrize(
    'names, used',
    [
        (['h2_silicate_weight'], 'h2_silicate_weight'),
        (['rogers2025_suppression_weight'], 'rogers2025_suppression_weight'),
        (['rogers2025_suppression_weight', 'h2_silicate_weight'], 'h2_silicate_weight'),
    ],
    ids=['new name', 'old name', 'both names'],
)
def test_each_zalmoxis_name_gets_pressure_in_pa_and_mass_fractions(names, used):
    """Either name of the weight function is called once with 100 bar = 1e7 Pa, 3000 K
    and the mass fractions of 1e18 kg H2 in 4e24 kg of mantle, and its weight is used."""
    calls, hf_row = _load_with_zalmoxis_names(*names)
    assert [name for name, _ in calls] == [used]
    w_h2 = 1e18 / (4e24 + 1e18)
    expected = {'P_Pa': 1e7, 'T_K': 3000.0, 'w_H2': w_h2, 'w_sil': 1.0 - w_h2}
    assert calls[0][1] == pytest.approx(expected, rel=1e-12, abs=0)
    assert hf_row['H2_kg_liquid'] == pytest.approx(0.25e18, rel=1e-12)


def test_any_h2_and_mantle_mass_give_mass_fractions():
    """From a trace of H2 to 1e7 times the mantle mass, the weight function gets the mass
    fractions of H2 and silicate, the pressure in Pa and the temperature in K."""
    hypothesis = pytest.importorskip('hypothesis')
    st = hypothesis.strategies

    @hypothesis.settings(max_examples=200, deadline=None, derandomize=True)
    @hypothesis.given(
        log_h2=st.floats(10.0, 27.0),
        log_mantle=st.floats(20.0, 26.0),
        pressure=st.floats(0.0, 1e7),
        temperature=st.floats(1.0, 1e5),
    )
    def check(log_h2, log_mantle, pressure, temperature):
        h2, mantle = 10.0**log_h2, 10.0**log_mantle
        row = _make_hf_row(
            H2_kg_total=h2, M_mantle=mantle, P_surf_bar=pressure, T_magma=temperature
        )
        with patch('proteus.outgas.binodal.h2_silicate_weight', return_value=0.5) as weight:
            apply_binodal_h2(row, _make_config())
        got = weight.call_args.kwargs
        assert got['w_H2'] * (mantle + h2) == pytest.approx(h2, rel=1e-12, abs=0)
        # 1 - w_H2 keeps about 9 digits at 1e7 times more H2 than mantle
        assert got['w_sil'] * (mantle + h2) == pytest.approx(mantle, rel=1e-6, abs=0)
        assert got['P_Pa'] == pytest.approx(pressure * 1e5, rel=1e-12, abs=0)
        assert got['T_K'] == temperature

    check()


# Separation temperature [K] of 0.2 % H2 by mass in MgSiO3 at 5 GPa, calculated without Zalmoxis:
# Rogers et al. (2025) Eqs. A3 and A7; Gilmore & Stixrude (2026) Eq. 8 by the lower convex hull.
_T_SEPARATION = {'rogers2025_suppression_weight': 953.9, 'h2_silicate_weight': 1765.9}


@pytest.mark.physics_invariant
def test_the_composition_is_a_mass_fraction_not_a_mole_fraction():
    """At the calculated separation temperature half of the H2 dissolves.

    0.2 % H2 by mass is a mole fraction of (0.002 / 2.016) / (0.002 / 2.016 + 0.998 / 100.39)
    = 0.0907. Read as a mass fraction, 0.0907 separates 1400 K (Gilmore & Stixrude) or
    2600 K (Rogers et al.) higher, so nothing dissolves. A mass fraction read as a mole
    fraction separates at least 250 K lower, so more than 99 % dissolves.
    """
    temperature = _T_SEPARATION[binodal.h2_silicate_weight.__name__]
    w_h2, m_mantle = 0.002, 4e24
    x_h2 = (w_h2 / 2.016) / (w_h2 / 2.016 + (1.0 - w_h2) / 100.39)
    assert x_h2 == pytest.approx(0.0907, abs=1e-4)

    def dissolved(fraction):
        """Dissolved share of the H2 when it is this mass fraction of mantle plus H2."""
        total = fraction / (1.0 - fraction) * m_mantle
        row = _make_hf_row(
            H2_kg_total=total, M_mantle=m_mantle, T_magma=temperature, P_surf_bar=5e4
        )
        apply_binodal_h2(row, _make_config())
        assert row['H2_kg_liquid'] + row['H2_kg_atm'] == pytest.approx(total, rel=1e-12)
        return row['H2_kg_liquid'] / total

    assert dissolved(w_h2) == pytest.approx(0.5, abs=0.01)
    assert dissolved(x_h2) < 1e-9
    # The mass fraction that has the mole fraction 0.002, i.e. the opposite mix-up
    w_low = 0.002 * 2.016 / (0.002 * 2.016 + 0.998 * 100.39)
    assert dissolved(w_low) > 0.99


# ---------------------------------------------------------------------------
# Sigma plumbing: partition between dissolved and atmospheric reservoirs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'sigma,expected_liquid_frac,expected_atm_frac',
    [
        (0.0, 0.0, 1.0),  # Fully immiscible: everything in the atmosphere
        (0.5, 0.5, 0.5),  # Equal split
        (1.0, 1.0, 0.0),  # Fully miscible: everything dissolved
    ],
)
@pytest.mark.physics_invariant
def test_sigma_partitions_h2_linearly(sigma, expected_liquid_frac, expected_atm_frac):
    """``H2_kg_liquid = sigma * H2_kg_total`` and
    ``H2_kg_atm = (1 - sigma) * H2_kg_total``: linear partition.
    """
    cfg = _make_config()
    hf_row = _make_hf_row(H2_kg_total=1e18)
    with patch('proteus.outgas.binodal.h2_silicate_weight', return_value=sigma):
        apply_binodal_h2(hf_row, cfg)
    assert hf_row['H2_kg_liquid'] == pytest.approx(expected_liquid_frac * 1e18, rel=1e-12)
    assert hf_row['H2_kg_atm'] == pytest.approx(expected_atm_frac * 1e18, rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'h2_atm, h_atm, sigma, floored',
    [
        (1e21, 1e21 * (1.0 - 0.5e-12), 1.0, True),
        (1e21, 1e21 * (1.0 - 1.5e-12), 1.0, False),
        (1e21, 1e21 * (1.0 - 2e-12), 1.0, False),
        (1e21, 1e21 * (1.0 - 1e-9), 1.0, False),
        (1e21, 0.5e21, 1.0, False),
        (1e21, float('nan'), 1.0, False),
        (0.0, -1e21 * (1.0 + 0.5e-12), 0.0, True),
    ],
    ids=['0.5e-12', '1.5e-12', '2e-12', '1e-9', '0.5', 'nan', 'new H2 larger'],
)
def test_only_a_round_off_negative_h_atm_is_floored(h2_atm, h_atm, sigma, floored):
    """A negative H_kg_atm within 1e-12 of the larger of the old and new 1e21 kg H2
    atmosphere becomes 0; a larger shortfall or a NaN marks a ledger defect and is
    kept as it is."""
    hf_row = _make_hf_row(
        H2_kg_total=1e21, H2_kg_atm=h2_atm, extra={'H_kg_atm': h_atm, 'H_kg_liquid': 0.0}
    )
    with patch('proteus.outgas.binodal.h2_silicate_weight', return_value=sigma):
        apply_binodal_h2(hf_row, _make_config())
    expected = 0.0 if floored else h_atm + (1.0 - sigma) * 1e21 - h2_atm
    assert hf_row['H_kg_atm'] == pytest.approx(expected, rel=1e-6, abs=0.0, nan_ok=True)
    assert hf_row['H_kg_liquid'] == pytest.approx(sigma * 1e21, rel=1e-12)


@pytest.mark.physics_invariant
def test_a_shortfall_exactly_at_the_round_off_bound_is_floored():
    """1e12 kg of H2 dissolved from an H_kg_atm of 1e12 - 1 kg leaves -1 kg, which
    equals the 1e-12 bound and is floored to 0."""
    hf_row = _make_hf_row(
        H2_kg_total=1e12, H2_kg_atm=1e12, extra={'H_kg_atm': 1e12 - 1.0, 'H_kg_liquid': 0.0}
    )
    with patch('proteus.outgas.binodal.h2_silicate_weight', return_value=1.0):
        apply_binodal_h2(hf_row, _make_config())
    assert hf_row['H_kg_atm'] == 0.0
    assert hf_row['H_kg_liquid'] == pytest.approx(1e12, rel=1e-12)


@pytest.mark.physics_invariant
def test_an_infinite_h2_atmosphere_is_not_floored_away():
    """A non-finite old H2_kg_atm gives an infinite round-off scale; the
    resulting -inf H_kg_atm is kept, not floored to 0."""
    cfg = _make_config()
    hf_row = _make_hf_row(
        H2_kg_total=1e21, H2_kg_atm=float('inf'), extra={'H_kg_atm': 1e21, 'H_kg_liquid': 0.0}
    )
    with patch('proteus.outgas.binodal.h2_silicate_weight', return_value=1.0):
        apply_binodal_h2(hf_row, cfg)
    assert hf_row['H_kg_atm'] == -math.inf
    assert hf_row['H2_kg_atm'] == pytest.approx(0.0, abs=0.0)


@pytest.mark.physics_invariant
def test_solid_h2_reservoir_is_always_zero():
    """H2 does not partition into solid silicate; the solid reservoir
    must be zeroed regardless of sigma."""
    cfg = _make_config()
    hf_row = _make_hf_row(extra={'H2_kg_solid': 1e20})  # stale junk to be cleared
    with patch('proteus.outgas.binodal.h2_silicate_weight', return_value=0.3):
        apply_binodal_h2(hf_row, cfg)
    assert hf_row['H2_kg_solid'] == pytest.approx(0.0, abs=1e-12)
    assert hf_row['H2_mol_solid'] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_h2_mole_total_uses_h2_molecular_mass_per_rogers2025(validation_plot):
    """Pin the molar-mass conversion the binodal partition applies to
    every H2 reservoir, against an independent computation that uses
    scipy.constants.Avogadro and ``M(H2) = 2.016e-3 kg/mol`` (Rogers et
    al. 2025 Section 3.2; the partition leaves the chemistry-side molar
    bookkeeping untouched, so ``H2_mol_total = H2_kg_total / M_H2 /
    N_av``).

    The kg-closure ``atm + liquid + solid = total`` is structurally
    trivial here (``sigma * T + (1-sigma) * T + 0 = T`` for the
    source's three assignments), so the discriminating assertion is the
    molar-mass pin: a regression that mistook M(H2) for M(H) (the H
    atomic mass, 1.008e-3 kg/mol, a recurring confusion in legacy
    geochemistry code) would inflate the mol total by a factor of two
    and would be caught by the rel=1e-12 pin below.

    See ``docs/Validation/outgas/binodal.md`` for the validation
    registry entry.
    """
    import scipy.constants as const

    cfg = _make_config()
    budget = 5e17
    hf_row = _make_hf_row(H2_kg_total=budget)
    with patch('proteus.outgas.binodal.h2_silicate_weight', return_value=0.4):
        apply_binodal_h2(hf_row, cfg)

    # kg closure (still required, but it's a sanity rail not a discrimination guard).
    assert hf_row['H2_kg_atm'] + hf_row['H2_kg_liquid'] + hf_row[
        'H2_kg_solid'
    ] == pytest.approx(budget, rel=1e-12)

    # Molar-mass pin: H2 molecular mass 2.016 g/mol, NOT H atomic mass 1.008 g/mol.
    M_H2 = 2.016e-3
    expected_mol_total = budget / M_H2 / const.Avogadro
    assert hf_row['H2_mol_total'] == pytest.approx(expected_mol_total, rel=1e-12)

    # Mole closure across reservoirs.
    assert hf_row['H2_mol_atm'] + hf_row['H2_mol_liquid'] + hf_row[
        'H2_mol_solid'
    ] == pytest.approx(expected_mol_total, rel=1e-12)

    # Discrimination guard: with M(H2)=2.016e-3 the mol_total lands at
    # ~4.12e-4; a regression to M(H)=1.008e-3 would land at ~8.24e-4
    # (factor of 2). The bracket [3e-4, 5e-4] catches the latter.
    lo, hi = 3e-4, 5e-4
    assert lo < hf_row['H2_mol_total'] < hi
    # Sign guards on reservoirs.
    assert hf_row['H2_kg_atm'] >= 0.0
    assert hf_row['H2_kg_liquid'] >= 0.0
    assert hf_row['H2_kg_solid'] == pytest.approx(
        0.0, abs=1e-12
    )  # H2 has no solid silicate sink

    def figure():
        import matplotlib.pyplot as plt

        fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4))
        bottom = 0.0
        for key, name in (
            ('H2_kg_atm', 'Gas'),
            ('H2_kg_liquid', 'Melt'),
            ('H2_kg_solid', 'Solid'),
        ):
            left.bar(['Reservoirs'], [hf_row[key]], bottom=bottom, width=0.5, label=name)
            bottom += hf_row[key]
        left.axhline(budget, ls='--', label='Budget 5e17 kg')
        left.set_ylabel('H$_2$ mass [kg]')
        left.set_ylim(0.0, 8e17)
        left.legend(fontsize=8, ncol=2, loc='upper center')
        right.axhspan(lo, hi, alpha=0.15, label='Asserted bracket')
        right.plot(
            [0], [expected_mol_total], 's', mfc='none', ms=12, label='Mass / M(H$_2$) / $N_A$'
        )
        right.plot([0], [budget / 1.008e-3 / const.Avogadro], 'x', ms=10, label='With M(H)')
        right.plot([0], [hf_row['H2_mol_total']], 'o', zorder=3, label='Code mole total')
        right.set_xticks([])
        right.set_ylabel('H2_mol_total')
        right.set_ylim(2e-4, 1.2e-3)
        right.legend(fontsize=8, loc='upper left')
        fig.tight_layout()
        return fig

    validation_plot(figure, 'outgas_binodal_h2_moles')


# ---------------------------------------------------------------------------
# Bookkeeping: partial pressure, VMRs, MMW
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
def test_h2_partial_pressure_uses_g_over_area_in_pa_to_bar():
    """``P_H2 = m * g / (4 pi R^2)`` then ``/ 1e5`` to convert Pa to bar."""
    import math

    cfg = _make_config()
    hf_row = _make_hf_row(
        H2_kg_total=1e18,
        R_int=6.371e6,
        gravity=9.81,
        extra={'H2O_bar': 0.0},  # isolate H2 contribution
    )
    with patch('proteus.outgas.binodal.h2_silicate_weight', return_value=0.0):
        # sigma=0 → all H2 in the atmosphere
        apply_binodal_h2(hf_row, cfg)
    area = 4.0 * math.pi * 6.371e6**2
    expected_bar = 1e18 * 9.81 / area / 1e5
    assert hf_row['H2_bar'] == pytest.approx(expected_bar, rel=1e-12)
    # Positivity (tests/AGENTS.md, Physics modules): with all H2 in the atmosphere its
    # partial pressure is positive; a sign error on g would give a negative bar.
    assert hf_row['H2_bar'] > 0.0
    # Unit-scale guard: the /1e5 Pa-to-bar conversion is the
    # off-by-five-orders-of-magnitude failure mode that has bitten the
    # outgas pipeline before. Expected lands at ~0.193 bar; without
    # the /1e5 the value would be ~19 300 bar. The bracket below
    # rules that bug class out independently of the pin above.
    assert 0.01 < hf_row['H2_bar'] < 1.0


@pytest.mark.physics_invariant
def test_vmr_closure_after_partition():
    """Volume mixing ratios must sum to 1.0 once ``P_surf`` is rebuilt."""
    cfg = _make_config()
    hf_row = _make_hf_row(H2_kg_total=1e18, extra={'H2O_bar': 50.0, 'CO2_bar': 25.0})
    with patch('proteus.outgas.binodal.h2_silicate_weight', return_value=0.5):
        apply_binodal_h2(hf_row, cfg)
    vmr_sum = sum(hf_row[s + '_vmr'] for s in gas_list)
    assert vmr_sum == pytest.approx(1.0, rel=1e-12)
    # Boundedness (tests/AGENTS.md, Physics modules): each VMR lies in [0, 1]; a negative
    # VMR for an absent species can still sum to 1.0 when a positive one compensates.
    for s in gas_list:
        assert 0.0 <= hf_row[s + '_vmr'] <= 1.0


@pytest.mark.physics_invariant
def test_atmospheric_mmw_recomputed_when_h2_mass_changes():
    """Redistributing H2 (lighter than H2O) into the dissolved phase
    must increase the atmospheric MMW, not decrease it.
    """
    cfg = _make_config()
    hf_row = _make_hf_row(H2_kg_total=1e18, extra={'H2O_bar': 50.0})
    # sigma=0 → H2-dominated atmosphere → light MMW
    with patch('proteus.outgas.binodal.h2_silicate_weight', return_value=0.0):
        apply_binodal_h2(hf_row, cfg)
        mmw_h2_heavy = hf_row['atm_kg_per_mol']

    # Reset hf_row to the same starting state but with sigma=1
    hf_row2 = _make_hf_row(H2_kg_total=1e18, extra={'H2O_bar': 50.0})
    with patch('proteus.outgas.binodal.h2_silicate_weight', return_value=1.0):
        apply_binodal_h2(hf_row2, cfg)
        mmw_h2_dissolved = hf_row2['atm_kg_per_mol']

    # With H2 dissolved (sigma=1), only H2O remains in the atmosphere
    # → MMW should be heavier (closer to 18 g/mol vs 2 g/mol).
    assert mmw_h2_dissolved > mmw_h2_heavy
    # Boundedness (tests/AGENTS.md, Physics modules): MMW in kg/mol stays within H2 ~ 2e-3
    # and H2O ~ 18e-3 for any partition; MMW in g/mol would land near 18, 1000x too high.
    assert 1.0e-3 < mmw_h2_dissolved < 2.0e-2
    assert 1.0e-3 < mmw_h2_heavy < 2.0e-2
    # H2O-saturation discriminator: with sigma=1 every H2 atom is
    # dissolved, so the atmosphere is pure H2O. The MMW must pin
    # against the H2O molecular mass 18.015 g/mol. A regression that
    # left a residual H2 contribution in the atmosphere at sigma=1
    # would land mmw_h2_dissolved measurably below 18.015e-3.
    assert mmw_h2_dissolved == pytest.approx(18.015e-3, rel=1e-3)
