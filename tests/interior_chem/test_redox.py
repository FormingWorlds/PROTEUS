"""Melt Fe3+/Fe2+ redox tracking (``src/proteus/interior_chem/redox.py``).

Covers the initial ferric fraction ``f_0`` now that it is a user-settable
config field (``planet.interior_chem.ferric_fraction_initial``) rather than a module
constant. Contract clauses exercised here:

* Step 1-2 (Eq 1-3): Fe2+ is seeded from the ferrous FeO fraction,
  ``W_FET * M_melt / MU_FEO``, and Fe3+ is added on top so that the ferric
  fraction equals the value the caller asked for.
* The open-interval domain of ``f_0``: the tracker forms ``f/(1-f)``, so
  the endpoints are rejected rather than silently producing a degenerate
  or infinite redox ratio.
* End-to-end propagation: a non-default value in the config reaches
  ``hf_row['ferric_frac_mantle']`` on the first coupling step.
* The no-op contract: the tracker does nothing unless
  ``planet.fO2_source == 'from_mantle_redox'``.
* Persistence: the Fe-metal diagnostics are helpfile schema columns and
  survive the write to and read from ``runtime_helpfile.csv``.

See docs/How-to/testing.md and docs/Explanations/test_framework.md.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from proteus.interior_chem.disproportionation import activity_Fe_metal
from proteus.interior_chem.redox import (
    BULK_D_FE2,
    BULK_D_FE3,
    BULK_P_BOUNDS_GPA,
    D_FE2_BRG,
    D_FE2_SHALLOW,
    D_FE3_BRG,
    D_FE3_SHALLOW,
    METAL_MODELS,
    MU_FEO,
    MU_FEO15,
    P_CUTOFF_GPA,
    W_FET,
    _fe_into_new_solid,
    _init_state,
    _kd_cells,
    _metal_saturation_step,
    _partition_coefficients,
    update_melt_redox,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


# Asymmetric mesh: one fully molten cell, one half molten, one solid, with
# unequal cell masses. Symmetric or all-equal input would let a bug that
# drops the phi weighting still reproduce the right melt mass.
_PHI = np.array([1.0, 0.5, 0.0])
_MASS = np.array([2.0e21, 4.0e21, 6.0e21])
# Straddles P_CUTOFF_GPA so both the Cpx/Opx and bridgmanite branches of
# the partition-coefficient split are exercised in every test.
_PRES = np.array([10.0e9, 30.0e9, 50.0e9])
# Monotonically increasing with depth and spanning 1200 K, so the coolest and
# hottest cells give clearly different equilibrium constants and the binding
# cell the metal step selects is unambiguous.
_TEMP = np.array([2200.0, 2800.0, 3400.0])

# Melt inventory for the direct chemistry comparisons below: bulk-silicate
# iron on a single-cation oxide basis, in moles per 100 g of melt.
_N_FET_TEST = 7.82 / 71.844
_N_SIL_TEST = _N_FET_TEST + 1.85945

# M_melt = 1.0*2e21 + 0.5*4e21 + 0.0*6e21 = 4e21 kg
_M_MELT = 4.0e21


def _batch(s, D):
    """Share of a cell's iron that a new solid, a fraction s of the cell's
    melt, takes up in equilibrium with the residual melt at ratio D."""
    return s * D / (1.0 - s + s * D)


def _iw_oneill_eggins_2002(T):
    """Return log10 fO2 for Fe(s) + 0.5 O2 = FeO(liq) at 1 bar, with T in K.

    O'Neill & Eggins (2002), Table 6, p. 163, give the liquid FeO reference.
    They cite Barin et al. (1989) and O'Neill & Pownceby (1993), whose
    Eqs. 8a-c (p. 308) describe the solid iron-wüstite buffer.
    """
    return 2 * (-244118 + 115.559 * T - 8.474 * T * np.log(T)) / (np.log(10) * 8.31441 * T)


def _make_config(
    f_0: float,
    source: str = 'from_mantle_redox',
    metal_saturation: bool = True,
    redox_dV_eos: str = 'deng2020',
    fO2_pressure_term: bool = False,
    metal_saturation_cell: str = 'base',
    feo_volume: str = 'komabayashi2014',
    metal_saturation_relaxation: str = 'none',
    mixing_length: str = 'constant',
    metal_saturation_model: str = 'disproportionation',
    metal_activity: float = 1.0,
    metal_saturation_at_start: bool = False,
) -> MagicMock:
    """Minimal config exposing only the fields the tracker reads."""
    config = MagicMock()
    # Set explicitly: a MagicMock attribute would be truthy and not a model name.
    config.planet.interior_chem.metal_saturation_model = metal_saturation_model
    config.planet.interior_chem.metal_activity = metal_activity
    config.planet.interior_chem.metal_saturation_at_start = metal_saturation_at_start
    config.planet.fO2_source = source
    config.planet.interior_chem.ferric_fraction_initial = f_0
    config.planet.interior_chem.metal_saturation = metal_saturation
    config.planet.interior_chem.partition_coefficients = 'mgsio3'
    config.planet.interior_chem.redox_dV_eos = redox_dV_eos
    config.planet.interior_chem.fO2_pressure_term = fO2_pressure_term
    config.planet.interior_chem.metal_saturation_cell = metal_saturation_cell
    config.planet.interior_chem.feo_volume = feo_volume
    config.planet.interior_chem.metal_saturation_relaxation = metal_saturation_relaxation
    config.interior_energetics.mixing_length = mixing_length
    config.outgas.T_floor = 700.0  # the outgassing temperature floor default
    return config


def _make_interior() -> MagicMock:
    """Interior_t stand-in carrying the three radial profiles and no state."""
    interior = MagicMock()
    interior.phi = _PHI
    interior.mass = _MASS
    interior.pres = _PRES
    interior.temp = _TEMP
    interior.redox_state = None
    return interior


@pytest.mark.physics_invariant
def test_init_state_splits_the_melt_iron_inventory_by_the_requested_ferric_fraction():
    """Step 1-2: the ferrous FeO fraction fixes Fe2+ at W_FET * M_melt / MU_FEO,
    and Fe3+ is added on top so that Fe3+ / (Fe2+ + Fe3+) equals f_0.

    Uses f_0 = 0.25 rather than 0.5 so a swapped Fe3+/Fe2+ assignment lands
    at 0.75 and cannot pass, and so the two readings of W_FET (ferrous only
    versus total iron) differ by a factor 1 / (1 - f_0) = 1.33 in total iron.
    """
    f_0 = 0.25
    state = _init_state(_PHI, _MASS, _PRES, f_0)

    n_fe2_expected = W_FET * _M_MELT / MU_FEO  # mol of Fe2+ in the melt
    n_total = state.n_fe3_melt + state.n_fe2_melt

    # Fe2+ is set by the ferrous FeO fraction alone.
    assert state.n_fe2_melt == pytest.approx(n_fe2_expected, rel=1e-12)
    # The split is the requested fraction, not the module default of 0.1.
    assert state.n_fe3_melt / n_total == pytest.approx(f_0, rel=1e-12)
    assert state.ferric_frac == pytest.approx(f_0, rel=1e-12)
    # Closure: total iron is Fe2+ / (1 - f_0), i.e. Fe3+ sits on top of the
    # ferrous inventory rather than being carved out of it.
    assert n_total == pytest.approx(n_fe2_expected / (1.0 - f_0), rel=1e-12)
    # Discrimination guard: reading W_FET as total iron would give a total of
    # n_fe2_expected, 25% below the correct value, far outside rel=1e-12.
    assert abs(n_total / n_fe2_expected - 1.0) > 0.3
    # The FeO1.5 mass fraction carried into the metal step matches Fe3+.
    assert state.w_feo15 == pytest.approx(state.n_fe3_melt * MU_FEO15 / _M_MELT, rel=1e-12)
    # Swapped-assignment guard: Fe2+ is the majority reservoir at f_0 = 0.25,
    # so a transposed split would put 0.75 here and miss by 0.5.
    assert abs(state.n_fe3_melt / n_total - (1.0 - f_0)) > 0.4
    # Sign guard: mole counts are physical amounts, never negative.
    assert state.n_fe3_melt > 0
    assert state.n_fe2_melt > 0
    # Scale guard: ~5.9e21 mol, not ~5.9e18 (a g-vs-kg slip in MU_FEO) or
    # ~5.9e24 (dropping the phi weighting and using the whole mantle mass).
    assert 1e21 < n_total < 1e22


@pytest.mark.physics_invariant
def test_redox_ratio_is_the_odds_form_of_the_configured_ferric_fraction():
    """The seeded redox ratio is f/(1-f), and it increases monotonically with
    f_0. Pins the mapping the Hirschmann fO2 expression consumes via log10.

    f_0 = 0.2 gives 0.25 and f_0 = 0.8 gives 4.0: a factor of 16 apart, so a
    regression that returned f_0 itself (0.2 vs 0.8, factor 4) cannot pass.
    """
    low = _init_state(_PHI, _MASS, _PRES, 0.2)
    high = _init_state(_PHI, _MASS, _PRES, 0.8)

    assert low.redox_ratio == pytest.approx(0.2 / 0.8, rel=1e-12)
    assert high.redox_ratio == pytest.approx(0.8 / 0.2, rel=1e-12)
    # Monotonicity: a more oxidised melt has the larger Fe3+/Fe2+ ratio.
    assert high.redox_ratio > low.redox_ratio
    # Discrimination: returning f_0 unchanged would give 0.2 and 0.8, a
    # ratio of 4; the odds form gives 0.25 and 4.0, a ratio of 16.
    assert high.redox_ratio / low.redox_ratio == pytest.approx(16.0, rel=1e-12)
    # Both ratios are strictly positive, so log10 in the fO2 term is defined.
    assert low.redox_ratio > 0


@pytest.mark.parametrize('bad_f0', [0.0, 1.0, -0.1, 1.5, 2.0])
def test_init_state_rejects_a_ferric_fraction_outside_the_open_unit_interval(bad_f0):
    """Error contract: the endpoints and any value outside (0, 1) raise rather
    than seeding a degenerate state.

    f_0 = 1 divides by zero forming f/(1-f); f_0 = 0 sends log10(ratio) to
    -inf inside the fO2 expression. Both would otherwise propagate as a nan
    or inf Delta-IW several steps downstream of the real mistake.
    """
    with pytest.raises(ValueError, match=r'\(0, 1\)'):
        _init_state(_PHI, _MASS, _PRES, bad_f0)


def test_init_state_accepts_values_just_inside_the_open_interval():
    """Edge case: the interval is open, not empty. Values adjacent to the
    rejected endpoints are valid and produce a finite redox ratio.

    Pairs with the rejection test above: together they pin the boundary at
    exactly 0 and 1 rather than at some wider interior margin.
    """
    near_zero = _init_state(_PHI, _MASS, _PRES, 1e-6)
    near_one = _init_state(_PHI, _MASS, _PRES, 1.0 - 1e-6)

    assert np.isfinite(near_zero.redox_ratio)
    assert np.isfinite(near_one.redox_ratio)
    # The odds form diverges at 1, so the near-one ratio is enormous but
    # still finite; near zero it is tiny but still strictly positive.
    assert near_zero.redox_ratio > 0
    assert near_one.redox_ratio > 1e5


@pytest.mark.physics_invariant
def test_partition_coefficients_switch_at_the_bridgmanite_pressure_cutoff():
    """Step 1-2: the per-cell Fe2+ and Fe3+ partition coefficients take the
    bridgmanite values at and below the cutoff depth and the Cpx/Opx means
    above it.

    The mesh straddles P_CUTOFF_GPA (10, 30, 50 GPa against a 22 GPa cutoff),
    so a dropped or inverted comparison changes at least one cell.
    """
    state = _init_state(_PHI, _MASS, _PRES, 0.3)

    # 10 GPa is shallower than the 22 GPa cutoff: Cpx/Opx assemblage.
    assert state.D_fe3_cell[0] == pytest.approx(D_FE3_SHALLOW, rel=1e-12)
    assert state.D_fe2_cell[0] == pytest.approx(D_FE2_SHALLOW, rel=1e-12)
    # 30 and 50 GPa are deeper: bridgmanite.
    assert state.D_fe3_cell[1] == pytest.approx(D_FE3_BRG, rel=1e-12)
    assert state.D_fe3_cell[2] == pytest.approx(D_FE3_BRG, rel=1e-12)
    np.testing.assert_allclose(state.D_fe2_cell[1:], D_FE2_BRG, rtol=1e-12)
    # Bridgmanite takes up Fe3+ more readily than Fe2+ and the pyroxenes the
    # reverse, so Fe3+/FeT falls in the lower mantle and rises above it.
    assert np.all(state.D_fe3_cell[1:] > state.D_fe2_cell[1:] + 0.2)
    assert state.D_fe2_cell[0] > state.D_fe3_cell[0] + 0.1
    # Guard: the bulk peridotite D(FeO) = 0.85 would invert the deep order.
    assert np.all(state.D_fe2_cell < 0.6)
    # Inverted-comparison guard: the two branches differ by ~0.4, far beyond
    # any tolerance, so a flipped >= would fail the assertions above.
    assert abs(D_FE3_BRG - D_FE3_SHALLOW) > 0.3
    # Partition coefficients are bounded fractions, not free parameters.
    assert 0.0 < D_FE3_SHALLOW < 1.0
    assert _PRES[1] > P_CUTOFF_GPA * 1e9


@pytest.mark.parametrize('f_0', [0.02, 0.1, 0.45])
def test_configured_ferric_fraction_reaches_the_helpfile_on_the_first_step(f_0):
    """End-to-end: planet.interior_chem.ferric_fraction_initial is what the tracker seeds and
    reports, so a parameter sweep over it actually varies the model.

    Sweeps a reducing, the default, and a strongly oxidised melt. Before this
    field existed every case would have reported 0.1.
    """
    interior = _make_interior()
    hf_row = {'T_magma': 2000.0}

    update_melt_redox(interior, hf_row, _make_config(f_0))

    assert hf_row['ferric_frac_mantle'] == pytest.approx(f_0, rel=1e-12)
    # The state really was seeded from it, not just echoed into hf_row.
    assert interior.redox_state.ferric_frac == pytest.approx(f_0, rel=1e-12)
    # Delta-IW is finite and physically sized: magma-ocean surface values sit
    # within a few log units of the buffer, not at nan or hundreds.
    assert np.isfinite(hf_row['fO2_shift_IW_mantle'])
    assert -20.0 < hf_row['fO2_shift_IW_mantle'] < 20.0


def test_a_more_oxidised_initial_melt_gives_a_higher_surface_delta_iw():
    """Monotonicity across the new parameter: raising f_0 at fixed T_magma
    raises the surface Delta-IW, because Delta-IW goes as log10(f/(1-f))/a
    with a > 0 in Hirschmann Eq 21.

    This is the property a parameter study over f_0 relies on; a wiring bug
    that ignored the config would make the two runs identical.
    """
    hf_reduced: dict = {'T_magma': 2000.0}
    hf_oxidised: dict = {'T_magma': 2000.0}

    update_melt_redox(_make_interior(), hf_reduced, _make_config(0.05))
    update_melt_redox(_make_interior(), hf_oxidised, _make_config(0.40))

    assert hf_oxidised['fO2_shift_IW_mantle'] > hf_reduced['fO2_shift_IW_mantle']
    # Discrimination: the separation is log10(odds ratio)/a, which for these
    # two fractions is over 4 log units. A config that failed to propagate
    # would give exactly 0.0 separation.
    separation = hf_oxidised['fO2_shift_IW_mantle'] - hf_reduced['fO2_shift_IW_mantle']
    assert separation > 1.0
    # Same temperature, so the IW buffer term cancels and the difference is
    # attributable to the redox ratio alone.
    assert hf_reduced['T_magma'] == pytest.approx(hf_oxidised['T_magma'], rel=1e-12)


@pytest.mark.parametrize('source', ['user_constant', 'from_O_budget'])
def test_tracker_is_a_no_op_and_writes_nothing_under_other_fo2_sources(source):
    """Error/guard contract: under any fO2_source other than from_mantle_redox
    the tracker returns without seeding state or writing helpfile columns.

    Verifies the guard has no side effect, not merely that it returns: a
    partially seeded state would make a later switch of source inconsistent.
    """
    interior = _make_interior()
    hf_row = {'T_magma': 2000.0}

    update_melt_redox(interior, hf_row, _make_config(0.25, source=source))

    assert interior.redox_state is None
    assert 'ferric_frac_mantle' not in hf_row
    assert 'fO2_shift_IW_mantle' not in hf_row


# ── Fe metal saturation (Steps 9a-9h) ──────────────────────────────────────


def _crystallise(f_0, n_steps=6, metal_saturation=True):
    """Run the tracker through a solidifying mantle and return (state, rows).

    Melt fraction falls monotonically so Fe3+ is progressively partitioned
    into the solid, which is what drives the melt towards or away from the
    metal saturation boundary.
    """
    config = _make_config(f_0, metal_saturation=metal_saturation)
    interior = _make_interior()
    rows = []
    for step in range(n_steps):
        interior.phi = np.clip(_PHI - np.array([0.12, 0.07, 0.0]) * step, 0.0, None)
        hf_row = {'T_magma': 2200.0}
        update_melt_redox(interior, hf_row, config)
        rows.append(hf_row)
    return interior.redox_state, rows


@pytest.mark.physics_invariant
def test_reduced_melt_saturates_in_metal_and_becomes_more_oxidised():
    """A melt below the saturation threshold exsolves iron metal, and doing so
    raises its ferric fraction because the metal removes iron while leaving the
    oxygen behind."""
    f_0 = 0.005
    reduced, rows = _crystallise(f_0)

    assert rows[-1]['n_fe_metal_mantle'] > 0.0
    # The reaction brought the melt down onto the saturation boundary: it
    # started an order of magnitude supersaturated and must not be left so.
    assert rows[-1]['a_fe_max_mantle'] <= 1.0
    # Discriminating against partitioning alone, which lowers the ferric
    # fraction on this mesh; only the metal reaction can double it.
    assert reduced.ferric_frac > 2.0 * f_0


@pytest.mark.physics_invariant
def test_disabled_metal_saturation_skips_the_metal_check(monkeypatch):
    """planet.interior_chem.metal_saturation = False: the same reduced melt that exsolves
    metal above forms none, a_Fe is never evaluated (the activity function
    is not called, the columns hold 0 and -1), and the melt ends below f_0.
    Without metal only partitioning acts: each step the 30 GPa bridgmanite
    cell crystallises 2.8e20 kg with D(Fe3+) - D(Fe2+) = 0.31, which outweighs
    the 2.4e20 kg of the 10 GPa pyroxene cell with D(Fe2+) - D(Fe3+) = 0.15."""
    from proteus.interior_chem import redox

    f_0 = 0.005
    on, rows_on = _crystallise(f_0)

    def _not_called(*args, **kwargs):
        raise AssertionError('metal or EOS code called with metal_saturation off')

    # No metal step, no disproportionation constant, no Deng EOS pressure term.
    monkeypatch.setattr(redox, '_metal_saturation_step', _not_called)
    for name in ('activity_Fe_metal', 'K_eq', 'solve_extent'):
        monkeypatch.setattr(redox.dispro, name, _not_called)
    monkeypatch.setattr(redox.eos_deng, 'int_dV_dP_oxidation', _not_called)
    off, rows = _crystallise(f_0, metal_saturation=False)

    # Only crystallisation acts: replay the batch partitioning by hand.
    D2, D3 = np.array([D_FE2_SHALLOW, D_FE2_BRG]), np.array([D_FE3_SHALLOW, D_FE3_BRG])
    n2 = W_FET * _M_MELT / MU_FEO
    n3 = n2 * f_0 / (1.0 - f_0)
    phi_prev = _PHI[:2]
    for step in range(1, 6):
        phi = np.clip(_PHI[:2] - np.array([0.12, 0.07]) * step, 0.0, None)
        m_prev = phi_prev * _MASS[:2]
        share, s = m_prev / m_prev.sum(), (phi_prev - phi) / phi_prev
        n2 -= n2 * np.sum(share * _batch(s, D2))
        n3 -= n3 * np.sum(share * _batch(s, D3))
        phi_prev = phi
    assert off.n_fe2_melt == pytest.approx(n2, rel=1e-12)
    assert off.n_fe3_melt == pytest.approx(n3, rel=1e-12)
    assert off.ferric_frac == pytest.approx(n3 / (n2 + n3), rel=1e-12)
    assert rows[-1]['ferric_frac_mantle'] == off.ferric_frac

    for row in rows:
        assert row['n_fe_metal_step_mantle'] == 0.0
        assert row['n_fe_metal_mantle'] == 0.0
        assert row['fe_metal_kg_mantle'] == 0.0
        assert row['a_fe_max_mantle'] == 0.0
        assert row['a_fe_max_cell_mantle'] == -1.0
    np.testing.assert_array_equal(off.n_fe_metal_cell, 0.0)
    np.testing.assert_array_equal(off.a_fe_cell, 0.0)
    assert off.a_fe_max_cell == -1
    # Discrimination guard: with saturation on, the same melt does report a_Fe.
    assert rows_on[-1]['a_fe_max_mantle'] > 0.0
    # Partitioning alone reduces this melt; the metal reaction oxidises it.
    assert off.ferric_frac < f_0 < on.ferric_frac


@pytest.mark.physics_invariant
def test_metal_diagnostics_reach_the_helpfile_csv(tmp_path, caplog):
    """The Fe-metal diagnostics the tracker writes into hf_row are
    helpfile schema columns, so they pass the row filter, are written to
    runtime_helpfile.csv and read back unchanged.

    Uses the reduced melt (f_0 = 0.005) so metal actually forms and the
    columns carry non-zero values; an all-zero column would also pass a
    presence check if the values were being dropped and re-seeded with 0.
    """
    from proteus.utils.coupler import (
        CreateHelpfileFromDict,
        ExtendHelpfile,
        ReadHelpfileFromCSV,
        WriteHelpfileToCSV,
        ZeroHelpfileRow,
    )

    metal_keys = (
        'a_fe_max_mantle',
        'a_fe_max_cell_mantle',
        'fe_metal_kg_mantle',
        'n_fe_metal_mantle',
        'n_fe_metal_step_mantle',
    )
    config = _make_config(0.005)
    interior = _make_interior()
    rows = []
    hf_all = None
    with caplog.at_level('WARNING'):
        for step in range(6):
            interior.phi = np.clip(_PHI - np.array([0.12, 0.07, 0.0]) * step, 0.0, None)
            hf_row = ZeroHelpfileRow()
            hf_row['Time'] = float(step)
            hf_row['T_magma'] = 2200.0
            update_melt_redox(interior, hf_row, config)
            rows.append(hf_row)
            hf_all = (
                CreateHelpfileFromDict(hf_row)
                if hf_all is None
                else ExtendHelpfile(hf_all, hf_row)
            )
    # The row filter no longer reports the metal keys as unknown.
    assert not any('not declared in GetHelpfileKeys' in r.message for r in caplog.records)

    WriteHelpfileToCSV(str(tmp_path), hf_all)
    csv = ReadHelpfileFromCSV(str(tmp_path))
    for key in metal_keys:
        assert key in csv.columns
        # Round trip: every step's value survives, not just the column.
        # rel=1e-9 because the CSV stores 11 significant digits (%.10e).
        np.testing.assert_allclose(
            csv[key].to_numpy(), [r[key] for r in rows], rtol=1e-9, atol=0.0
        )

    # Edge case: the first call runs no metal check, so all three are zero.
    assert csv['n_fe_metal_mantle'].iloc[0] == pytest.approx(0.0, abs=1e-30)
    assert csv['a_fe_max_mantle'].iloc[0] == pytest.approx(0.0, abs=1e-30)
    # No cell is tested on the first call, so the index is the -1 sentinel,
    # not 0 (which would name a real cell).
    assert csv['a_fe_max_cell_mantle'].iloc[0] == -1.0
    # Metal formed and was recorded, so a zero-filled column cannot pass.
    assert csv['n_fe_metal_mantle'].iloc[-1] > 0.0
    # Conservation: with no redissolution, the cumulative metal equals the
    # running sum of the per-step metal. A column holding a different
    # quantity (for example the metal activity) would break this closure.
    np.testing.assert_allclose(
        csv['n_fe_metal_mantle'].to_numpy(),
        np.cumsum(csv['n_fe_metal_step_mantle'].to_numpy()),
        rtol=1e-9,
        atol=0.0,
    )
    assert np.all(np.diff(csv['n_fe_metal_mantle'].to_numpy()) >= 0.0)

    # The mass column is the cumulative moles times the molar mass of Fe
    # metal, 0.055845 kg/mol.
    kg = csv['fe_metal_kg_mantle'].to_numpy()
    mol = csv['n_fe_metal_mantle'].to_numpy()
    np.testing.assert_allclose(kg, mol * 0.055845, rtol=1e-9, atol=0.0)
    # Discrimination guard: using the FeO molar mass (0.07184 kg/mol) instead
    # would overstate the mass by 29 %, far outside rtol=1e-9.
    assert abs(kg[-1] / (mol[-1] * 0.07184) - 1.0) > 0.2

    # Error contract: the schema is enforced, so a row that lacks one of the
    # metal columns is rejected rather than written with a gap.
    broken = dict(rows[-1])
    del broken['n_fe_metal_step_mantle']
    with pytest.raises(Exception, match='missing expected keys'):
        ExtendHelpfile(hf_all, broken)


@pytest.mark.physics_invariant
def test_surface_delta_iw_is_eq13_at_1_bar_and_the_outgassing_temperature(caplog):
    """The offset handed to the outgassing is Schaefer et al.'s surface fO2
    (fO2lowP_H22.m): Eq 13 at 1 bar, int(dV dP) = 0, with the melt ratio,
    minus IW, both at T_out = max(T_magma, outgas.T_floor) -- the
    temperature CALLIOPE and atmodeller solve at. 302 K is a surface
    temperature an interior step can return; at that temperature the
    relation gives an offset about 8 dex below the 700 K one.
    IW is Hirschmann (2021) at 1 bar, Schaefer et al.'s convention.
    """
    from proteus.interior_chem.redox import _iw_buffer, _log10_fO2_surface

    def diw_at(T, state):
        return _log10_fO2_surface(state.redox_ratio, T, state.X) - float(_iw_buffer(T, 1.0e-4))

    config = _make_config(0.1344)
    results = {}
    for T in (302.342, 700.0, 2200.0, 3500.0):
        interior = _make_interior()
        hf_row = {'T_magma': T}
        caplog.clear()
        with caplog.at_level('WARNING'):
            update_melt_redox(interior, hf_row, config)
        warned = any('below outgas.T_floor' in r.message for r in caplog.records)
        results[T] = (hf_row['fO2_shift_IW_mantle'], interior.redox_state, warned)

    for T, (diw, state, warned) in results.items():
        T_out = max(T, 700.0)
        assert diw == pytest.approx(diw_at(T_out, state), rel=1e-12), T
        assert warned == (T < 700.0)
    # Discrimination guard: at the raw 302 K the offset is far lower, so a
    # value evaluated at T_magma itself could not pass the check above.
    cold, cold_state, _ = results[302.342]
    assert diw_at(302.342, cold_state) < cold - 5.0
    # Using the extrapolated liquid FeO reference instead of H21 at 3500 K
    # would raise the offset by 1.1 dex.
    hot, hot_state, _ = results[3500.0]
    bower = _log10_fO2_surface(hot_state.redox_ratio, 3500.0, hot_state.X)
    assert bower - _iw_oneill_eggins_2002(3500.0) > hot + 1.0
    # The temperature genuinely enters: at a fixed ratio the offset differs
    # between 700, 2200 and 3500 K (it is not monotonic in T, so only
    # distinctness is asserted).
    vals = [results[T][0] for T in (700.0, 2200.0, 3500.0)]
    assert min(abs(x - y) for i, x in enumerate(vals) for y in vals[i + 1 :]) > 0.5


@pytest.mark.physics_invariant
def test_freezing_the_shallow_melt_does_not_shift_the_surface_delta_iw():
    """Regression for the uppermost-melt-cell convention, which jumped by
    tens of log units once the shallow cells froze: the deepest remaining
    melt cell then carried a large int(dV dP) against a 1-bar buffer. The
    melt is homogeneous, so the surface offset may depend only on its
    Fe3+/Fe2+ and T_out, not on where melt remains. On the first call the
    ratio is exactly f_0 whatever phi is, so the two meshes below carry the
    same melt redox state.
    """
    config = _make_config(0.1)
    pres = np.array([0.3e9, 30.0e9, 80.0e9])
    temp = np.array([2000.0, 3200.0, 3900.0])
    mass = np.array([1.0e21, 3.0e21, 5.0e21])
    out = {}
    for name, phi in (
        ('molten', np.array([1.0, 1.0, 1.0])),
        ('shallow frozen', np.array([0.0, 0.0, 1.0])),
    ):
        interior = _make_interior()
        interior.phi, interior.pres, interior.temp, interior.mass = phi, pres, temp, mass
        hf_row = {'T_magma': 2500.0}
        update_melt_redox(interior, hf_row, config)
        out[name] = (hf_row['fO2_shift_IW_mantle'], interior.redox_state)

    (d_m, s_m), (d_f, s_f) = out['molten'], out['shallow frozen']
    assert s_m.redox_ratio == pytest.approx(s_f.redox_ratio, rel=1e-15)
    assert d_f == pytest.approx(d_m, rel=1e-12)
    # Discrimination guard: the diagnostic profile does see the deep cell,
    # whose fO2 sits many log units above the 1-bar value at the same ratio,
    # so evaluating Delta-IW there would have failed the check above.
    assert s_f.fO2_cell == 2
    assert s_f.log10_fO2_cell[2] - s_m.log10_fO2_cell[0] > 5.0


@pytest.mark.physics_invariant
def test_eq13_pressure_term_matches_the_uncompressed_volume_analytic_limit():
    """At the Deng reference temperature T0 both endmembers sit at V0 at
    1 bar, so for small P dV(FeO1.5 - FeO) is the uncompressed value
    dV0 = (V0_ox - V0_red)/2 and Eq 13 shifts log10 fO2 by
    dV0 (P - P0) / (a R T ln10) relative to 1 bar. The expectation is
    built by hand from that closed form.
    """
    import math

    from proteus.interior_chem import eos_deng
    from proteus.interior_chem.redox import _A, _R, _log10_fO2_profile, _log10_fO2_surface

    T = eos_deng._T0
    P = np.array([1.0e-4, 0.02, 0.05])  # compression of order P/K0 ~ 0.2 % at most
    dV0 = 0.5 * (eos_deng._V0[1] - eos_deng._V0[0])
    ratio = 0.1 / 0.9
    state = _init_state(_PHI, _MASS, _PRES, 0.1)
    prof, valid = _log10_fO2_profile(ratio, np.full(3, T), P, state.X)
    assert np.all(valid)
    shift = dV0 * (P - 1.0e-4) / (_A * _R * T * math.log(10))
    expected = _log10_fO2_surface(ratio, T, state.X) + shift
    # 1 % of the shift covers the neglected compression of dV.
    np.testing.assert_allclose(prof, expected, rtol=0, atol=0.01 * shift[-1] + 1e-12)
    # P -> 1 bar recovers the surface relation (pressure term vanishes).
    assert prof[0] == pytest.approx(_log10_fO2_surface(ratio, T, state.X), abs=1e-9)
    # Order of magnitude guard: ~0.03 log units at 0.05 GPa here.
    assert 0.01 < prof[2] - prof[0] < 0.1


@pytest.mark.physics_invariant
def test_fo2_profile_is_resolved_per_melt_cell_and_nan_in_solid():
    """The Step 10 profile covers every melt cell at its own (T, P); solid
    cells carry NaN. At a uniform ratio and fixed T, fO2 rises with P
    because dV(FeO1.5 - FeO) > 0 over the mantle range."""
    from proteus.interior_chem.redox import _log10_fO2_profile

    config = _make_config(0.1)
    interior = _make_interior()
    update_melt_redox(interior, {'T_magma': 2200.0}, config)
    prof = interior.redox_state.log10_fO2_cell
    assert prof.shape == _PHI.shape
    assert np.all(np.isfinite(prof[_PHI > 0]))
    assert np.all(np.isnan(prof[_PHI == 0]))
    # Same (T, P) per cell as a direct call.
    direct, _ = _log10_fO2_profile(
        interior.redox_state.redox_ratio, _TEMP, _PRES / 1e9, interior.redox_state.X
    )
    np.testing.assert_allclose(prof[_PHI > 0], direct[_PHI > 0], rtol=1e-12)

    flat, _ = _log10_fO2_profile(
        0.1 / 0.9, np.full(4, 3000.0), np.array([0.1, 5.0, 25.0, 100.0]), interior.redox_state.X
    )
    assert np.all(np.diff(flat) > 0)


@pytest.mark.physics_invariant
def test_uppermost_melt_cell_index_is_found_whatever_the_grid_order():
    """fO2_top_index (diagnostic) is the lowest-pressure melt cell whether
    the backend orders cells surface-first (SPIDER) or CMB-first (Aragog),
    and a solid lid is skipped; the surface offset does not depend on the
    order either."""
    config = _make_config(0.1)
    phi = np.array([0.0, 1.0, 0.5])  # solid lid on top
    pres = np.array([0.5e9, 3.0e9, 30.0e9])
    temp = np.array([1600.0, 2500.0, 3300.0])
    mass = np.array([1.0e21, 3.0e21, 5.0e21])

    offsets = []
    for order in (slice(None), slice(None, None, -1)):
        interior = _make_interior()
        interior.phi, interior.pres = phi[order], pres[order]
        interior.temp, interior.mass = temp[order], mass[order]
        hf_row = {'T_magma': 2000.0}
        update_melt_redox(interior, hf_row, config)
        assert interior.pres[interior.redox_state.fO2_cell] == pytest.approx(3.0e9)
        offsets.append(hf_row['fO2_shift_IW_mantle'])
    assert offsets[0] == pytest.approx(offsets[1], rel=1e-12)


def test_oxidised_melt_stays_below_metal_saturation():
    """A melt at the published bulk-silicate ferric fraction sits far from the
    saturation boundary and forms no metal even with the check enabled.

    This is the boundary case on the other side of the threshold: the physics
    is on, and the answer is still zero.
    """
    state, rows = _crystallise(0.10)

    assert rows[-1]['n_fe_metal_mantle'] == pytest.approx(0.0, abs=1e-30)
    # The diagnostic activity is reported and is well under unity, so the
    # zero comes from an evaluated criterion, not a skipped branch.
    assert 0.0 < rows[-1]['a_fe_max_mantle'] < 1.0


# An Aragog adiabat (bottom to top): with the Komabayashi FeO volume log10 K is
# -2.77 at 100.9 GPa and -2.52 at 28.2 GPa, so the shallower cell has the larger a_Fe.
_ADIABAT_P = np.array([100.9e9, 28.2e9, 7.1e9])
_ADIABAT_T = np.array([4651.0, 3321.0, 2421.0])
_ADIABAT_PHI = np.ones(3)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('location', 'expected_cell'),
    [('base', 0), ('max_afe', 1)],
    ids=['schaefer_magma_ocean_base', 'largest_activity'],
)
def test_metal_step_reacts_at_the_configured_cell(location, expected_cell):
    """A reduced melt saturated in every cell of an adiabat: 'base' tests and
    deposits metal in the deepest melt cell (Schaefer et al. 2024 evaluate at
    the magma-ocean base), 'max_afe' in the cell with the largest a_Fe, which
    on this adiabat is the 28 GPa cell, not the base. Fe and O are conserved."""
    state = _init_state(_ADIABAT_PHI, _MASS, _ADIABAT_P, 0.005)
    fe_before = state.n_fe2_melt + state.n_fe3_melt
    o_before = state.n_fe2_melt + 1.5 * state.n_fe3_melt

    xi = _metal_saturation_step(
        state, _ADIABAT_T, _ADIABAT_P, _ADIABAT_PHI, _MASS, 'deng2020', location
    )

    # The two modes differ only if the largest a_Fe is not at the base.
    assert int(np.argmax(state.a_fe_cell)) == 1
    assert state.a_fe_max_cell == expected_cell
    assert xi > 0.0
    assert state.n_fe_metal_cell[expected_cell] == pytest.approx(xi, rel=1e-12)
    assert np.count_nonzero(state.n_fe_metal_cell) == 1
    fe_after = state.n_fe2_melt + state.n_fe3_melt + float(np.sum(state.n_fe_metal_cell))
    assert fe_after == pytest.approx(fe_before, rel=1e-12)
    assert state.n_fe2_melt + 1.5 * state.n_fe3_melt == pytest.approx(o_before, rel=1e-12)


@pytest.mark.physics_invariant
def test_lange_carmichael_feo_volume_reaches_the_metal_step():
    """config feo_volume = 'lange_carmichael' reaches the metal step: on the
    adiabat at f0 = 0.1, a_Fe at the 100.9 GPa base rises by the archived-code
    pressure term, log10 K(LC) - log10 K(Komabayashi), and only there, since
    the composition factor is the same."""
    from proteus.interior_chem.disproportionation import K_eq

    a_fe = {}
    for feo in ('komabayashi2014', 'lange_carmichael'):
        state = _init_state(_ADIABAT_PHI, _MASS, _ADIABAT_P, 0.1)
        _metal_saturation_step(
            state, _ADIABAT_T, _ADIABAT_P, _ADIABAT_PHI, _MASS, 'deng2020', 'base', feo
        )
        a_fe[feo] = state.a_fe_cell.copy()
    shift = np.log10(a_fe['lange_carmichael'] / a_fe['komabayashi2014'])
    P_gpa = _ADIABAT_P / 1e9
    K_lc, _ = K_eq(_ADIABAT_T, P_gpa, True, 'deng2020', 'lange_carmichael')
    K_ko, _ = K_eq(_ADIABAT_T, P_gpa, True, 'deng2020')
    np.testing.assert_allclose(shift, np.log10(K_lc / K_ko), rtol=0, atol=1e-10)
    # The archived volume favours metal far more at depth than near the surface.
    assert shift[0] > 2.5 and abs(shift[2]) < 0.2


def test_base_outside_the_eos_envelope_skips_the_metal_step(caplog):
    """'base' with deng2020 and the deepest melt cell above 136 GPa: no cell is
    tested and no metal forms, even though shallower melt cells inside the
    envelope are saturated (the step does not move to them)."""
    pres = np.array([150.0e9, 28.2e9, 7.1e9])
    state = _init_state(_ADIABAT_PHI, _MASS, pres, 0.005)
    n2 = state.n_fe2_melt
    with caplog.at_level('WARNING'):
        xi = _metal_saturation_step(
            state, _ADIABAT_T, pres, _ADIABAT_PHI, _MASS, 'deng2020', 'base'
        )
    assert xi == 0.0
    assert state.a_fe_max_cell == -1
    assert state.n_fe2_melt == n2 and not np.any(state.n_fe_metal_cell)
    assert 'magma-ocean base cell' in caplog.text
    # Guard: 'max_afe' does react in the shallower saturated cells.
    other = _init_state(_ADIABAT_PHI, _MASS, pres, 0.005)
    assert (
        _metal_saturation_step(
            other, _ADIABAT_T, pres, _ADIABAT_PHI, _MASS, 'deng2020', 'max_afe'
        )
        > 0.0
    )


def test_unknown_metal_saturation_cell_raises():
    """A location the step does not implement fails instead of picking a cell."""
    state = _init_state(_ADIABAT_PHI, _MASS, _ADIABAT_P, 0.005)
    n2 = state.n_fe2_melt
    with pytest.raises(ValueError, match="'top'"):
        _metal_saturation_step(
            state, _ADIABAT_T, _ADIABAT_P, _ADIABAT_PHI, _MASS, 'deng2020', 'top'
        )
    assert state.n_fe2_melt == n2 and not np.any(state.n_fe_metal_cell)


@pytest.mark.physics_invariant
def test_iwstar_metal_step_leaves_the_tested_cell_on_the_saturation_line():
    """'iwstar' (Hirschmann 2022): a reduced melt (f0 = 0.02) on the adiabat forms
    metal in the cell with the largest a_Fe until its Eq 13 fO2 against IW* sits
    on 2 log10(1.55 X_FeO); a second call forms none, finds a_Fe = 1 there and
    no cell above it (the melt is uniform, so one line bounds every cell).
    Fe and O are conserved and Fe3+/FeT rises."""
    state = _init_state(_ADIABAT_PHI, _MASS, _ADIABAT_P, 0.02)
    fe0 = state.n_fe2_melt + state.n_fe3_melt
    o0 = state.n_fe2_melt + 1.5 * state.n_fe3_melt
    args = (state, _ADIABAT_T, _ADIABAT_P, _ADIABAT_PHI, _MASS, 'deng2020', 'max_afe')
    xi = _metal_saturation_step(*args, model='iwstar')
    cell = state.a_fe_max_cell
    assert xi > 0.0 and cell >= 0
    # The root lands within the solver tolerance of the line, on either side.
    assert _metal_saturation_step(*args, model='iwstar') <= 1e-12 * xi
    assert state.a_fe_cell[cell] == pytest.approx(1.0, rel=1e-8)
    assert float(np.max(state.a_fe_cell)) <= 1.0 + 1e-8
    fe1 = state.n_fe2_melt + state.n_fe3_melt + float(np.sum(state.n_fe_metal_cell))
    assert fe1 == pytest.approx(fe0, rel=1e-12)
    assert state.n_fe2_melt + 1.5 * state.n_fe3_melt == pytest.approx(o0, rel=1e-12)
    assert state.n_fe3_melt / (state.n_fe2_melt + state.n_fe3_melt) > 0.02


@pytest.mark.physics_invariant
def test_lower_metal_activity_forms_more_metal_from_the_same_melt():
    """An alloy (a_Fe = 0.79, Hirschmann 2022 Table 1) coexists with the melt at
    a higher fO2 than pure Fe, so the same melt forms more metal and ends more
    oxidised."""
    out = {}
    for a in (1.0, 0.79):
        state = _init_state(_ADIABAT_PHI, _MASS, _ADIABAT_P, 0.02)
        out[a] = _metal_saturation_step(
            state,
            _ADIABAT_T,
            _ADIABAT_P,
            _ADIABAT_PHI,
            _MASS,
            'deng2020',
            'max_afe',
            model='iwstar',
            a_fe_metal=a,
        )
        out[(a, 'f')] = state.n_fe3_melt / (state.n_fe2_melt + state.n_fe3_melt)
    assert out[0.79] > out[1.0] > 0.0
    assert out[(0.79, 'f')] > out[(1.0, 'f')]


def test_unknown_metal_saturation_model_raises():
    """A metal model the step does not implement fails, naming the models it
    does, before any reservoir changes."""
    state = _init_state(_ADIABAT_PHI, _MASS, _ADIABAT_P, 0.005)
    n2 = state.n_fe2_melt
    with pytest.raises(ValueError) as exc:
        _metal_saturation_step(
            state,
            _ADIABAT_T,
            _ADIABAT_P,
            _ADIABAT_PHI,
            _MASS,
            'deng2020',
            'base',
            model='kowalski',
        )
    assert str(METAL_MODELS) in str(exc.value)
    assert state.n_fe2_melt == n2 and not np.any(state.n_fe_metal_cell)


@pytest.mark.physics_invariant
def test_metal_saturation_at_start_reacts_on_the_first_call():
    """metal_saturation_at_start: the first tracker call already brings a reduced
    melt (f0 = 0.005) to metal saturation, raising Fe3+/FeT above f0; with the
    default the first call forms no metal (Schaefer et al. 2024 check only
    after the first solid forms)."""
    rows = {}
    for at_start in (True, False):
        config = _make_config(
            0.005,
            metal_saturation_cell='max_afe',
            metal_saturation_model='iwstar',
            metal_saturation_at_start=at_start,
        )
        interior = _make_interior()
        rows[at_start] = {'T_magma': 2200.0}
        update_melt_redox(interior, rows[at_start], config)
    assert rows[True]['n_fe_metal_mantle'] > 0.0
    assert rows[True]['ferric_frac_mantle'] > 0.005
    assert rows[False]['n_fe_metal_mantle'] == pytest.approx(0.0, abs=1e-30)
    assert rows[False]['ferric_frac_mantle'] == pytest.approx(0.005, rel=1e-12)


@pytest.mark.physics_invariant
def test_iwstar_snapshot_has_no_melt_cell_below_the_saturation_line(tmp_path):
    """After an equilibrating first call with 'iwstar', the snapshot holds
    dIW_star_s, the profile against IW*, and its saturation value: every melt
    cell lies at or above it (metal would have formed otherwise), the tested
    cell on it, and the solid cell is NaN."""
    import netCDF4 as nc

    from proteus.interior_chem.redox import write_fO2_profile_ncdf

    config = _make_config(
        0.005,
        metal_saturation_cell='max_afe',
        metal_saturation_model='iwstar',
        metal_saturation_at_start=True,
    )
    interior = _make_interior()
    update_melt_redox(interior, {'T_magma': 2200.0}, config)
    fpath = str(tmp_path / '0_int.nc')
    _make_int_snapshot(fpath, _PHI.size)
    assert write_fO2_profile_ncdf(fpath, interior.redox_state)
    with nc.Dataset(fpath) as ds:
        d = np.asarray(ds['dIW_star_s'][:], dtype=float)
        sat = float(ds['dIW_star_s'].getncattr('saturation_dIW_star'))
    melt = _PHI > 0
    assert np.isnan(d[~melt]).all() and np.isfinite(d[melt]).all()
    assert np.all(d[melt] >= sat - 1e-9)
    assert float(np.min(d[melt])) == pytest.approx(sat, abs=1e-9)
    assert sat < -1.0


@pytest.mark.physics_invariant
def test_metal_step_conserves_iron_and_oxygen():
    """Exsolving metal moves iron out of the melt without creating or
    destroying iron or oxygen.

    Conservation closure is the primary assertion, so it also serves as the
    exponent guard: any stoichiometric coefficient error breaks it.
    """
    state, _ = _crystallise(0.005, n_steps=3)
    fe_before = state.n_fe2_melt + state.n_fe3_melt + float(np.sum(state.n_fe_metal_cell))
    o_before = state.n_fe2_melt + 1.5 * state.n_fe3_melt

    xi = _metal_saturation_step(state, _TEMP, _PRES, _PHI, _MASS)

    fe_after = state.n_fe2_melt + state.n_fe3_melt + float(np.sum(state.n_fe_metal_cell))
    o_after = state.n_fe2_melt + 1.5 * state.n_fe3_melt

    assert fe_after == pytest.approx(fe_before, rel=1e-12)
    assert o_after == pytest.approx(o_before, rel=1e-12)
    assert np.isfinite(xi)


def test_metal_is_deposited_in_a_single_cell_not_smeared_across_the_mantle():
    """Metal accumulates where it formed rather than being distributed over
    every cell, because only the most supersaturated cell hosts equilibrium
    while the melt itself is homogeneous.

    The resulting radial field is what a later transport model consumes, so
    the locality matters as much as the total.
    """
    state, _ = _crystallise(0.005, n_steps=3)
    occupied = int(np.count_nonzero(state.n_fe_metal_cell))

    assert occupied == 1
    # The occupied cell is one that actually holds melt: a solid cell cannot
    # exsolve metal from a liquid.
    assert state.n_fe_metal_cell[np.argmax(state.n_fe_metal_cell)] > 0.0
    assert float(np.sum(state.n_fe_metal_cell)) > 0.0


@pytest.mark.reference_pinned
def test_the_pressure_term_moves_metal_formation_away_from_the_coolest_cell():
    """The reaction volume change relocates the most supersaturated cell off
    the shallow cool end of the mantle and down into it.

    Anchor: Schaefer et al. (2024) JGR Planets 129, e2023JE008262, Section
    3.1.1, where metal forms at the base of the whole-mantle magma ocean and
    not at all in the 500 km models. On standard-state energies alone the
    activity depends on temperature only and the trend runs the other way,
    which is why the pressure term is not optional. The comparison is driven
    through the chemistry directly, since the model always includes it.
    """
    n2, n3 = 0.99 * _N_FET_TEST, 0.01 * _N_FET_TEST
    without_P, _ = activity_Fe_metal(
        _TEMP, n2, n3, _N_SIL_TEST, P_gpa=_PRES / 1e9, use_P_term=False
    )
    with_P, _ = activity_Fe_metal(
        _TEMP, n2, n3, _N_SIL_TEST, P_gpa=_PRES / 1e9, use_P_term=True
    )

    assert int(np.argmax(without_P)) == 0
    assert int(np.argmax(with_P)) > 0
    # Both are live comparisons rather than an artefact of one being all-zero.
    assert float(np.max(without_P)) > 0.0
    assert float(np.max(with_P)) > 0.0


def test_metal_saturation_does_not_run_before_any_crystallisation():
    """The first coupling step seeds the reservoirs and forms no metal, since
    no solid has yet grown to drive the melt anywhere.

    This is the limit-input contract at the start of a run: Schaefer likewise
    begins checking only after the first solid layer appears.
    """
    config = _make_config(0.005)
    interior = _make_interior()
    hf_row = {'T_magma': 2200.0}
    update_melt_redox(interior, hf_row, config)

    assert hf_row['n_fe_metal_mantle'] == pytest.approx(0.0, abs=1e-30)
    # The reservoirs were still seeded, so the step was skipped rather than
    # the whole tracker having been short-circuited.
    assert interior.redox_state.n_fe3_melt > 0.0


@pytest.mark.physics_invariant
def test_a_fe_max_cell_is_the_cell_that_receives_the_metal():
    """The binding-cell index names the cell holding the largest a_Fe, and on
    every step that forms metal it is exactly the cell whose inventory grew.
    A column filled with argmax over the wrong array, or left stale from an
    earlier step, would fail one of the two checks."""
    config = _make_config(0.005)
    interior = _make_interior()
    formed_any = False
    for step in range(6):
        interior.phi = np.clip(_PHI - np.array([0.12, 0.07, 0.0]) * step, 0.0, None)
        before = (
            None
            if interior.redox_state is None
            else interior.redox_state.n_fe_metal_cell.copy()
        )
        hf_row = {'T_magma': 2200.0}
        update_melt_redox(interior, hf_row, config)
        idx = hf_row['a_fe_max_cell_mantle']
        state = interior.redox_state
        if before is None:
            assert idx == -1.0
            continue
        assert idx == float(np.argmax(state.a_fe_cell))
        assert state.a_fe_cell[int(idx)] == hf_row['a_fe_max_mantle']
        grown = np.flatnonzero(state.n_fe_metal_cell > before)
        if hf_row['n_fe_metal_step_mantle'] > 0.0:
            formed_any = True
            np.testing.assert_array_equal(grown, [int(idx)])
        else:
            assert grown.size == 0
    # Guard against a fixture that never saturates, which would make the
    # metal-location check above vacuous.
    assert formed_any


def _make_int_snapshot(path, n_stag):
    """Minimal Aragog-style _int.nc: a staggered dimension and one field."""
    import netCDF4 as nc

    with nc.Dataset(path, mode='w') as ds:
        ds.createDimension('staggered', n_stag)
        v = ds.createVariable('temp_s', np.float64, ('staggered',))
        v[:] = np.arange(n_stag, dtype=float)


def test_fo2_profile_round_trips_through_the_interior_snapshot(tmp_path):
    """The Step 10 profile appended to an _int.nc reads back cell for cell,
    NaN (solid) included, with the top-cell index; the backend's own fields
    are untouched, and a second append overwrites rather than failing."""
    import netCDF4 as nc

    from proteus.interior_chem.redox import write_fO2_profile_ncdf

    fpath = str(tmp_path / '1000_int.nc')
    _make_int_snapshot(fpath, _PHI.size)
    interior = _make_interior()
    update_melt_redox(interior, {'T_magma': 2200.0}, _make_config(0.1))
    state = interior.redox_state

    assert write_fO2_profile_ncdf(fpath, state)
    with nc.Dataset(fpath) as ds:
        got = np.asarray(ds['log10_fO2_s'][:], dtype=float)
        assert ds['log10_fO2_s'].units == 'log10(bar)'
        assert int(ds['fO2_top_index'][...]) == state.fO2_cell
        np.testing.assert_array_equal(ds['temp_s'][:], np.arange(_PHI.size))
    np.testing.assert_array_equal(np.isnan(got), _PHI == 0)
    np.testing.assert_allclose(got[_PHI > 0], state.log10_fO2_cell[_PHI > 0], rtol=0, atol=0)

    # The Schaefer-convention profile: log10_fO2_s minus IW_H21 at each cell's
    # (T, P), with the same NaN cells.
    from proteus.interior_chem.redox import _iw_buffer

    with nc.Dataset(fpath) as ds:
        diw = np.asarray(ds['dIW_H21_s'][:], dtype=float)
        assert ds['dIW_H21_s'].units == 'log10 units rel. IW'
    np.testing.assert_array_equal(np.isnan(diw), np.isnan(got))
    expected = got - _iw_buffer(_TEMP, _PRES / 1e9)
    np.testing.assert_allclose(diw[_PHI > 0], expected[_PHI > 0], rtol=0, atol=1e-12)

    # Second step on the same file: values replaced, no duplicate-variable error.
    state.log10_fO2_cell = state.log10_fO2_cell + 1.0
    assert write_fO2_profile_ncdf(fpath, state)
    with nc.Dataset(fpath) as ds:
        again = np.asarray(ds['log10_fO2_s'][:], dtype=float)
    np.testing.assert_allclose(again[_PHI > 0], got[_PHI > 0] + 1.0, rtol=0, atol=1e-12)
    assert ds_attr(fpath, 'log10_fO2_s', 'pressure_term') == 1


def ds_attr(fpath, var, attr):
    """Read one attribute of one variable from a NetCDF file."""
    import netCDF4 as nc

    with nc.Dataset(fpath) as ds:
        return ds[var].getncattr(attr)


@pytest.mark.physics_invariant
def test_without_metal_saturation_the_fo2_profiles_are_pressure_free(tmp_path):
    """metal_saturation = False: log10_fO2_cell is Eq 13 at each cell's T with
    int(dV dP) = 0, and dIW_H21 is taken against IW_H21 at 1 bar, so both sides
    drop their pressure dependence. A cell above the Deng envelope (7000 K) is
    no longer NaN, since no EOS is evaluated."""
    from proteus.interior_chem.redox import (
        P_1BAR_GPA,
        _iw_buffer,
        _log10_fO2_surface,
        write_fO2_profile_ncdf,
    )

    temp = np.array([2200.0, 3500.0, 7000.0])
    profiles = {}
    for react in (False, True):
        interior = _make_interior()
        interior.phi = np.array([1.0, 0.5, 0.4])
        interior.temp = temp
        update_melt_redox(
            interior, {'T_magma': 2200.0}, _make_config(0.1, metal_saturation=react)
        )
        profiles[react] = interior.redox_state
    off, on = profiles[False], profiles[True]

    expected = np.array([_log10_fO2_surface(off.redox_ratio, T, off.X) for T in temp])
    np.testing.assert_allclose(off.log10_fO2_cell, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        off.dIW_H21_cell,
        expected - _iw_buffer(temp, P_1BAR_GPA),
        rtol=0,
        atol=1e-12,
    )
    assert not off.profile_pressure_term and on.profile_pressure_term
    # Discrimination guard: with the pressure term the 30 GPa cell sits several
    # log units higher, and the 7000 K cell is outside the Deng envelope.
    assert on.log10_fO2_cell[1] - off.log10_fO2_cell[1] > 2.0
    assert np.isnan(on.log10_fO2_cell[2]) and np.isfinite(off.log10_fO2_cell[2])

    fpath = str(tmp_path / '1000_int.nc')
    _make_int_snapshot(fpath, temp.size)
    assert write_fO2_profile_ncdf(fpath, off)
    assert ds_attr(fpath, 'log10_fO2_s', 'pressure_term') == 0
    assert ds_attr(fpath, 'dIW_H21_s', 'pressure_term') == 0
    assert '1 bar' in ds_attr(fpath, 'dIW_H21_s', 'long_name')


@pytest.mark.physics_invariant
def test_fo2_pressure_term_without_metal_saturation_changes_only_the_profile(
    monkeypatch, tmp_path
):
    """metal_saturation = False with fO2_pressure_term = True: the radial profile
    is Eq 13 at each cell's T and P with the oxidation int(dV dP), and Delta-IW
    is taken against IW_H21 at the cell pressure, while the metal step stays
    off and Fe3+/FeT and the 1 bar surface Delta-IW for the outgassing are the
    same as without the option (the profile is a diagnostic)."""
    import proteus.interior_chem.redox as redox
    from proteus.interior_chem import eos_deng
    from proteus.interior_chem.redox import _iw_buffer, write_fO2_profile_ncdf

    def _not_called(*args, **kwargs):
        raise AssertionError('metal step called with metal_saturation off')

    monkeypatch.setattr(redox, '_metal_saturation_step', _not_called)
    # 2200 K at 10 GPa, 3500 K at 30 GPa (from _make_interior), inside the Deng
    # envelope; 7000 K is above it, so the pressure term leaves that cell NaN.
    temp = np.array([2200.0, 3500.0, 7000.0])
    runs = {}
    for with_p in (False, True):
        interior = _make_interior()
        interior.phi = np.array([1.0, 0.5, 0.4])
        interior.temp = temp
        hf_row = {'T_magma': 2200.0}
        config = _make_config(0.1, metal_saturation=False, fO2_pressure_term=with_p)
        update_melt_redox(interior, hf_row, config)
        runs[with_p] = (interior.redox_state, hf_row)
    (off, hf_off), (on, hf_on) = runs[False], runs[True]

    P_gpa = np.asarray(_make_interior().pres, dtype=float) / 1e9
    I_ox, valid = eos_deng.int_dV_dP_oxidation(temp, P_gpa, model='deng2020')
    assert list(valid) == [True, True, False]
    # Eq 13: the pressure term enters as int(dV dP) / (a R T ln10) at fixed ratio.
    shift = I_ox[:2] / (redox._A * redox._R * temp[:2] * np.log(10))
    np.testing.assert_allclose(
        on.log10_fO2_cell[:2], off.log10_fO2_cell[:2] + shift, rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        on.dIW_H21_cell[:2],
        on.log10_fO2_cell[:2] - _iw_buffer(temp[:2], P_gpa[:2]),
        rtol=0,
        atol=1e-12,
    )
    assert np.isnan(on.log10_fO2_cell[2]) and np.isfinite(off.log10_fO2_cell[2])
    # Discrimination guard: dropping the term (or the 1 bar buffer) at 30 GPa
    # misses by more than a log unit, so the comparison above is not trivial.
    assert shift[1] > 1.0
    assert on.profile_pressure_term and not off.profile_pressure_term
    # The tracker itself is untouched: same ratio, same surface Delta-IW, no metal.
    assert on.ferric_frac == pytest.approx(off.ferric_frac, rel=0, abs=0)
    assert hf_on['fO2_shift_IW_mantle'] == pytest.approx(hf_off['fO2_shift_IW_mantle'], abs=0)
    assert hf_on['a_fe_max_mantle'] == 0.0 and hf_on['n_fe_metal_mantle'] == 0.0

    fpath = str(tmp_path / '1000_int.nc')
    _make_int_snapshot(fpath, temp.size)
    assert write_fO2_profile_ncdf(fpath, on)
    assert ds_attr(fpath, 'dIW_H21_s', 'pressure_term') == 1


@pytest.mark.physics_invariant
def test_delta_iw_profile_is_nan_above_100_gpa_and_flags_cells_above_3000_k(tmp_path):
    """The Hirschmann (2021) fit is calibrated to 100 GPa and 3000 K. With the
    pressure term, a melt cell at 120 GPa keeps its log10 fO2 but has no
    Delta-IW, a cell at exactly 100 GPa keeps both, and a cell above 3000 K
    is kept and flagged in the T_extrapolated attribute (3000 K itself is not).
    Without the pressure term the buffer is taken at 1 bar, so the 120 GPa cell
    has a Delta-IW again. Cells: (10 GPa, 3000 K), (100 GPa, 3500 K),
    (120 GPa, 4000 K), all inside the deng2020 EOS envelope (136 GPa, 6500 K)."""
    from proteus.interior_chem.redox import IW_P_MAX_GPA, _iw_buffer, write_fO2_profile_ncdf

    temp = np.array([3000.0, 3500.0, 4000.0])
    pres = np.array([10.0e9, 100.0e9, 120.0e9])
    runs = {}
    for with_p in (False, True):
        interior = _make_interior()
        interior.phi = np.array([1.0, 0.5, 0.4])
        interior.temp = temp
        interior.pres = pres
        config = _make_config(0.1, metal_saturation=False, fO2_pressure_term=with_p)
        update_melt_redox(interior, {'T_magma': 2200.0}, config)
        runs[with_p] = interior.redox_state
    off, on = runs[False], runs[True]

    assert IW_P_MAX_GPA == pytest.approx(100.0, abs=0)
    assert np.all(np.isfinite(on.log10_fO2_cell))
    np.testing.assert_array_equal(np.isnan(on.dIW_H21_cell), [False, False, True])
    np.testing.assert_allclose(
        on.dIW_H21_cell[:2],
        on.log10_fO2_cell[:2] - _iw_buffer(temp[:2], pres[:2] / 1e9),
        rtol=0,
        atol=1e-12,
    )
    # Discrimination guard: unmasked, the 120 GPa cell would have a finite value.
    assert np.isfinite(on.log10_fO2_cell[2] - _iw_buffer(temp[2], 120.0))
    assert np.all(np.isfinite(off.dIW_H21_cell))
    np.testing.assert_array_equal(on.iw_T_extrapolated_cell, [False, True, False])
    np.testing.assert_array_equal(off.iw_T_extrapolated_cell, [False, True, True])

    fpath = str(tmp_path / '1000_int.nc')
    _make_int_snapshot(fpath, temp.size)
    assert write_fO2_profile_ncdf(fpath, on)
    np.testing.assert_array_equal(ds_attr(fpath, 'dIW_H21_s', 'T_extrapolated'), [0, 1, 0])
    assert ds_attr(fpath, 'dIW_H21_s', 'P_calibration_max_GPa') == pytest.approx(100.0, abs=0)
    assert ds_attr(fpath, 'dIW_H21_s', 'T_calibration_max_K') == pytest.approx(3000.0, abs=0)
    assert ds_attr(fpath, 'dIW_H21_s', 'pressure_term') == 1


@pytest.mark.physics_invariant
def test_one_bar_iw_buffer_stays_on_the_fcc_branch_above_8148_k():
    """At 1 bar the fcc-hcp boundary of Hirschmann (2021) Eq 18, evaluated at
    the cell T, falls below 1 bar above about 8148 K. The buffer must stay on
    the fcc/bcc branch there, continuous with its value just below, and equal
    to CALLIOPE's 1 bar dispatcher, so the surface Delta-IW and the profile
    convert back to the same absolute fO2 that CALLIOPE uses. Guard: the hcp
    branch at 8149 K and 1 bar lies about 42 log units lower."""
    from calliope.oxygen_fugacity import OxygenFugacity

    from proteus.interior_chem.redox import P_1BAR_GPA, _iw_buffer

    T = np.array([8100.0, 8148.0, 8149.0, 9000.0, 10873.0])
    iw = _iw_buffer(T, P_1BAR_GPA)
    one_bar = OxygenFugacity('hirschmann')
    np.testing.assert_allclose(iw, [one_bar(t) for t in T], rtol=0, atol=1e-9)
    assert abs(float(iw[2] - iw[1])) < 0.01  # no jump across 8148 K
    assert np.all(np.diff(iw) > 0.0)  # IW rises with T at 1 bar
    assert np.all((iw > 0.0) & (iw < 5.0))  # scale guard: hcp branch gives -40 to -57
    # The hcp coefficient set evaluated at 8149 K and 1 bar, as without the T hold.
    hcp = (
        8.463095 - 3.000307e-3 * 1e-4,
        1.148738e-3,
        -7.448624e-4 + 1.830014e-4 * 1e-2,
        -2.782082e4,
    )
    t = 8149.0
    hcp_value = hcp[0] + hcp[1] * t + hcp[2] * t * np.log(t) + hcp[3] / t
    assert float(iw[2]) - hcp_value > 40.0


@pytest.mark.parametrize('T', [300.0, 1000.0, 2500.0, 8149.0, 1.0e5])
def test_the_iw_buffer_is_sastre27_and_equals_hirschmann_at_1_bar(T):
    """PROTEUS names the sastre27 IW buffer. Its 1 bar dispatcher, CALLIOPE's sastre27 method at
    1 bar and the pressure-dependent Hirschmann (2021) fit at 1 bar give the same value."""
    from proteus.interior_chem.redox import _IW, IW_BUFFER

    assert IW_BUFFER == 'sastre27'
    fit = float(_IW.hirschmann(T, 1.0))
    assert _IW(T, -2.5) == pytest.approx(fit - 2.5, rel=0, abs=1e-12)
    assert float(_IW.sastre27(T, 1.0)) == pytest.approx(fit, rel=0, abs=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_hirschmann_iw_buffer_matches_oneill_eggins_at_one_bar_and_the_solid_volume_slope():
    """Compare the Hirschmann (2021) IW buffer with the liquid FeO reference.

    At 1 bar and 1500 K the two values differ by about 0.22 dex. The IW
    buffer uses solid wüstite, whereas O'Neill & Eggins (2002), Table 6,
    use liquid FeO.

    At 2000 K the IW pressure slope is approximately 2 dV/(R T ln10)
    for Fe + 1/2 O2 = FeO with the ambient molar volumes of wüstite
    (12.06 cm3/mol) and iron (7.09 cm3/mol). The estimate neglects
    compression and thermal expansion, hence the 25 % tolerance.
    """
    import math

    from proteus.interior_chem.redox import _iw_buffer

    T = 1500.0
    h21 = float(_iw_buffer(T, 1.0e-4))
    assert h21 == pytest.approx(_iw_oneill_eggins_2002(T), abs=0.3)
    # Scale guard: IW at 1500 K sits near log10 fO2 = -10 to -11.
    assert -12.0 < h21 < -9.0

    T = 2000.0
    slope = float(_iw_buffer(T, 11.0) - _iw_buffer(T, 9.0)) / 2.0
    expected = 2.0 * (12.06 - 7.09) * 1e3 / (8.31447 * T * math.log(10))  # cm3 GPa = 1e3 J
    assert slope == pytest.approx(expected, rel=0.25)
    assert slope > 0.0  # IW rises with pressure


@pytest.mark.physics_invariant
def test_hirschmann_iw_buffer_is_continuous_at_the_iron_phase_switch_and_broadcasts():
    """The fcc/bcc and hcp coefficient sets meet at the transition pressure
    within a few hundredths of a log unit, and array input of mixed branches
    gives the same values as scalar calls."""
    from proteus.interior_chem.redox import _iw_buffer

    for T in (2000.0, 3000.0):
        p_tr = -18.640 + 0.04359 * T - 5.069e-6 * T**2
        jump = float(_iw_buffer(T, p_tr + 1e-6) - _iw_buffer(T, p_tr - 1e-6))
        assert abs(jump) < 0.05

    T = np.array([1500.0, 2500.0, 3500.0])
    P = np.array([1.0e-4, 30.0, 90.0])  # fcc, fcc, hcp at these temperatures
    vec = _iw_buffer(T, P)
    assert vec.shape == (3,)
    np.testing.assert_allclose(
        vec, [float(_iw_buffer(t, p)) for t, p in zip(T, P)], rtol=0, atol=1e-12
    )


def test_fo2_profile_is_not_written_to_a_missing_or_mismatched_snapshot(tmp_path):
    """No fO2 profile is written to a missing file, without a tracker state,
    or to a snapshot whose staggered grid has a different length, which is
    left without log10_fO2_s."""
    import netCDF4 as nc

    from proteus.interior_chem.redox import write_fO2_profile_ncdf

    interior = _make_interior()
    update_melt_redox(interior, {'T_magma': 2200.0}, _make_config(0.1))
    state = interior.redox_state

    assert not write_fO2_profile_ncdf(str(tmp_path / 'absent_int.nc'), state)
    assert not write_fO2_profile_ncdf(str(tmp_path / 'x_int.nc'), None)

    fpath = str(tmp_path / 'wrong_int.nc')
    _make_int_snapshot(fpath, _PHI.size + 2)
    assert not write_fO2_profile_ncdf(fpath, state)
    with nc.Dataset(fpath) as ds:
        assert 'log10_fO2_s' not in ds.variables


def test_standalone_redox_snapshot_is_self_contained(tmp_path):
    """SPIDER has no _int.nc, so its <time>_redox.nc must carry the profile
    together with the P, T, phi it was computed on and the step's scalars,
    so the file alone can reproduce the reported offset's input cell."""
    import netCDF4 as nc

    from proteus.interior_chem.redox import write_redox_ncdf

    interior = _make_interior()
    hf_row = {'T_magma': 2200.0}
    update_melt_redox(interior, hf_row, _make_config(0.1))
    state = interior.redox_state

    fpath = str(tmp_path / '884p700_redox.nc')
    assert write_redox_ncdf(fpath, state, 884.7, interior, hf_row)
    with nc.Dataset(fpath) as ds:
        assert len(ds.dimensions['staggered']) == _PHI.size
        np.testing.assert_allclose(ds['pres_s'][:], _PRES / 1e9, rtol=1e-15)
        assert ds['pres_s'].units == 'GPa'
        np.testing.assert_array_equal(ds['temp_s'][:], _TEMP)
        np.testing.assert_array_equal(ds['phi_s'][:], _PHI)
        got = np.asarray(ds['log10_fO2_s'][:], dtype=float)
        top = int(ds['fO2_top_index'][...])
        assert float(ds['time'][...]) == pytest.approx(884.7)
        assert float(ds['fO2_shift_IW_mantle'][...]) == hf_row['fO2_shift_IW_mantle']
        assert float(ds['ferric_frac_mantle'][...]) == hf_row['ferric_frac_mantle']
        P_top = float(ds['pres_s'][top])
    np.testing.assert_array_equal(np.isnan(got), _PHI == 0)
    np.testing.assert_allclose(got[_PHI > 0], state.log10_fO2_cell[_PHI > 0], rtol=0, atol=0)
    # The stored top index points at the lowest-pressure melt cell.
    assert P_top == pytest.approx(np.min(_PRES[_PHI > 0]) / 1e9)
    assert not write_redox_ncdf(str(tmp_path / 'none_redox.nc'), None, 0.0, interior, hf_row)


@pytest.mark.physics_invariant
def test_cells_below_the_solid_threshold_carry_no_melt_iron():
    """phi < PHI_SOLID counts as solid: such a cell is left out of the
    initial melt inventory exactly as a phi = 0 cell is."""
    from proteus.interior_chem.redox import PHI_SOLID

    phi_trace = np.array([1.0, 0.5, 0.5 * PHI_SOLID])
    phi_zero = np.array([1.0, 0.5, 0.0])
    out = []
    for phi in (phi_trace, phi_zero):
        interior = _make_interior()
        interior.phi = phi
        update_melt_redox(interior, {'T_magma': 2200.0}, _make_config(0.1))
        out.append(interior.redox_state)
    assert out[0].n_fe2_melt == pytest.approx(out[1].n_fe2_melt, rel=1e-15)
    assert out[0].n_fe2_melt == pytest.approx(W_FET * _M_MELT / MU_FEO, rel=1e-12)
    # The interior's own phi is not modified.
    assert interior.phi is phi_zero


@pytest.mark.physics_invariant
def test_a_trace_melt_cell_is_not_tested_for_metal_and_has_no_fo2():
    """A deep, hot cell with phi just below PHI_SOLID would otherwise be
    the binding cell (the pressure term favours depth); as solid it is
    skipped by the metal check and left NaN in the fO2 profile."""
    from proteus.interior_chem.redox import PHI_SOLID

    pres = np.array([10.0e9, 30.0e9, 60.0e9])
    # A gentle T rise with depth keeps the deepest cell the most saturated
    # (log10 K = -2.48, -1.83, -1.73 with the Komabayashi FeO and Fe volumes).
    temp = np.array([2200.0, 2500.0, 2800.0])
    mass = np.array([2.0e21, 4.0e21, 6.0e21])
    config = _make_config(0.01)

    def run(phi_deep):
        interior = _make_interior()
        interior.pres, interior.temp, interior.mass = pres, temp, mass
        interior.phi = np.array([1.0, 1.0, 1.0])
        update_melt_redox(interior, {'T_magma': 2200.0}, config)
        interior.phi = np.array([0.95, 0.95, phi_deep])
        update_melt_redox(interior, {'T_magma': 2200.0}, config)
        return interior.redox_state

    st_melt = run(2.0 * PHI_SOLID)
    st_trace = run(0.5 * PHI_SOLID)
    # Discrimination guard: as melt, the deep cell is the most saturated one.
    assert st_melt.a_fe_max_cell == 2
    assert st_trace.a_fe_cell[2] == 0.0
    assert st_trace.a_fe_max_cell != 2
    assert np.isnan(st_trace.log10_fO2_cell[2])
    assert np.isfinite(st_melt.log10_fO2_cell[2])


@pytest.mark.physics_invariant
def test_crossing_the_solid_threshold_crystallises_the_remaining_melt():
    """A cell dropping from phi = 0.5 to just below PHI_SOLID crystallises
    all of its remaining melt that step: the reservoirs end up the same as
    for a drop straight to phi = 0."""
    from proteus.interior_chem.redox import PHI_SOLID

    out = []
    for phi_last in (0.8 * PHI_SOLID, 0.0):
        interior = _make_interior()
        update_melt_redox(interior, {'T_magma': 2200.0}, _make_config(0.1))
        interior.phi = np.array([1.0, phi_last, 0.0])
        update_melt_redox(interior, {'T_magma': 2200.0}, _make_config(0.1))
        st = interior.redox_state
        out.append(
            (st.n_fe2_melt + float(np.sum(st.n_fe_metal_cell)), st.n_fe3_melt, st.phi_prev[1])
        )
    (fe2_a, fe3_a, prev_a), (fe2_b, fe3_b, prev_b) = out
    assert prev_a == 0.0 and prev_b == 0.0
    assert fe2_a == pytest.approx(fe2_b, rel=1e-12)
    assert fe3_a == pytest.approx(fe3_b, rel=1e-12)


@pytest.mark.physics_invariant
def test_without_metal_saturation_a_trace_melt_cell_keeps_its_iron():
    """metal_saturation = False drops the PHI_SOLID threshold: a cell at
    phi = PHI_SOLID / 2 joins the initial melt inventory with its real melt
    mass, whereas with saturation on it counts as solid."""
    from proteus.interior_chem.redox import PHI_SOLID

    phi_deep = 0.5 * PHI_SOLID
    phi = np.array([1.0, 0.5, phi_deep])
    n_fe2 = {}
    for react in (False, True):
        interior = _make_interior()
        interior.phi = phi
        update_melt_redox(
            interior, {'T_magma': 2200.0}, _make_config(0.1, metal_saturation=react)
        )
        n_fe2[react] = interior.redox_state.n_fe2_melt
    m_melt_real = _M_MELT + phi_deep * _MASS[2]
    assert n_fe2[False] == pytest.approx(W_FET * m_melt_real / MU_FEO, rel=1e-12)
    assert n_fe2[True] == pytest.approx(W_FET * _M_MELT / MU_FEO, rel=1e-12)


@pytest.mark.physics_invariant
def test_without_metal_saturation_crystallisation_follows_the_real_melt_fraction():
    """With metal_saturation = False a cell dropping from phi = 0.5 to
    0.8 * PHI_SOLID crystallises only that decrease (Eq 12-19), not its whole
    remaining melt, and phi_prev keeps the solver value."""
    from proteus.interior_chem.redox import PHI_SOLID

    f_0, phi_last = 0.1, 0.8 * PHI_SOLID
    config = _make_config(f_0, metal_saturation=False)
    interior = _make_interior()
    update_melt_redox(interior, {'T_magma': 2200.0}, config)
    interior.phi = np.array([1.0, phi_last, 0.0])
    update_melt_redox(interior, {'T_magma': 2200.0}, config)
    st = interior.redox_state

    n2_0 = W_FET * _M_MELT / MU_FEO
    n3_0 = n2_0 * f_0 / (1.0 - f_0)
    # Cell 1 (30 GPa, bridgmanite D) holds half the melt and freezes s of it.
    s = (0.5 - phi_last) / 0.5
    assert st.n_fe2_melt == pytest.approx(n2_0 - 0.5 * n2_0 * _batch(s, D_FE2_BRG), rel=1e-12)
    assert st.n_fe3_melt == pytest.approx(n3_0 - 0.5 * n3_0 * _batch(s, D_FE3_BRG), rel=1e-12)
    assert st.phi_prev[1] == phi_last
    assert np.all(st.n_fe_metal_cell == 0.0)
    # Discrimination guard: the thresholded drop to 0 empties the cell's half.
    assert st.n_fe2_melt > 0.5 * n2_0 * (1.0 + 1e-3)


# ---------------------------------------------------------------------------
# Edge states: no iron, no melt, melt outside the EOS, a solidified mantle
# ---------------------------------------------------------------------------


def test_ratios_are_left_unchanged_when_the_melt_holds_no_iron():
    """f = n3/(n2+n3) is undefined with no iron, so the last ratios stand."""
    from proteus.interior_chem.redox import _update_ratios

    state = _init_state(_PHI, _MASS, _PRES, 0.1)
    state.n_fe2_melt = state.n_fe3_melt = 0.0
    _update_ratios(state)
    assert state.ferric_frac == pytest.approx(0.1, rel=1e-15)


def test_metal_step_does_nothing_without_melt():
    """With no melt in any cell the metal step forms no metal (xi = 0) and
    records no binding cell (a_fe_max_cell = -1)."""
    state = _init_state(_PHI, _MASS, _PRES, 0.01)
    xi = _metal_saturation_step(state, _TEMP, _PRES, np.zeros(3), _MASS)
    assert xi == 0.0 and state.a_fe_max_cell == -1


def test_melt_hotter_than_the_eos_ceiling_is_not_tested_and_warned_once(caplog):
    """All melt above T_CEILING: no cell can be tested, so no metal forms,
    a_Fe stays 0 everywhere, and the warning is logged once per run."""
    import logging

    from proteus.interior_chem.eos_deng import T_CEILING

    state = _init_state(_PHI, _MASS, _PRES, 0.001)
    hot = np.full(3, T_CEILING + 500.0)
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.interior_chem.redox'):
        for _ in range(2):
            n2 = state.n_fe2_melt
            assert _metal_saturation_step(state, hot, _PRES, _PHI, _MASS) == 0.0
            assert state.n_fe2_melt == n2
    assert np.all(state.a_fe_cell == 0.0) and state.a_fe_max_cell == -1
    warned = [r for r in caplog.records if 'envelope' in r.message]
    assert len(warned) == 1


# ---------------------------------------------------------------------------
# store_profile_snapshot: which file, for which interior module
# ---------------------------------------------------------------------------


def _snapshot_config(module, source='from_mantle_redox'):
    config = _make_config(0.1, source=source)
    config.interior_energetics.module = module
    return config


def test_snapshot_appends_to_the_aragog_int_file(tmp_path):
    """With Aragog the fO2 profile goes into the existing _int.nc of the
    step, and no standalone _redox.nc is written."""
    import netCDF4 as nc

    from proteus.interior_chem.redox import store_profile_snapshot

    (tmp_path / 'data').mkdir()
    fpath = tmp_path / 'data' / '884p700_int.nc'
    _make_int_snapshot(str(fpath), _PHI.size)
    interior = _make_interior()
    hf_row = {'T_magma': 2200.0}
    update_melt_redox(interior, hf_row, _snapshot_config('aragog'))

    out = store_profile_snapshot(
        _snapshot_config('aragog'), {'output': str(tmp_path)}, 884.7, interior, hf_row
    )
    assert out == str(fpath)
    with nc.Dataset(fpath) as ds:
        assert 'log10_fO2_s' in ds.variables
    assert not (tmp_path / 'data' / '884p700_redox.nc').exists()


def test_snapshot_writes_a_standalone_file_for_spider(tmp_path):
    """With SPIDER, which writes no _int.nc, the profile goes into a
    standalone _redox.nc named by the step time, which it also stores."""
    import netCDF4 as nc

    from proteus.interior_chem.redox import store_profile_snapshot

    (tmp_path / 'data').mkdir()
    interior = _make_interior()
    hf_row = {'T_magma': 2200.0}
    update_melt_redox(interior, hf_row, _snapshot_config('spider'))

    out = store_profile_snapshot(
        _snapshot_config('spider'), {'output': str(tmp_path)}, 884.7, interior, hf_row
    )
    assert out == str(tmp_path / 'data' / '884p700_redox.nc')
    with nc.Dataset(out) as ds:
        assert float(ds['time'][...]) == pytest.approx(884.7)


def test_snapshot_writes_nothing_for_other_sources_modules_or_missing_files(tmp_path):
    """Nothing is stored under another fO2 source, for an interior module
    without radial output, or for an Aragog step that wrote no snapshot."""
    from proteus.interior_chem.redox import store_profile_snapshot

    (tmp_path / 'data').mkdir()
    interior = _make_interior()
    hf_row = {'T_magma': 2200.0}
    update_melt_redox(interior, hf_row, _snapshot_config('aragog'))
    dirs = {'output': str(tmp_path)}
    # Another fO2 source: the tracker never ran, nothing to store.
    assert (
        store_profile_snapshot(
            _snapshot_config('aragog', 'user_constant'), dirs, 1.0, interior, hf_row
        )
        is None
    )
    # A module without radial output.
    assert (
        store_profile_snapshot(_snapshot_config('dummy'), dirs, 1.0, interior, hf_row) is None
    )
    # Aragog step that wrote no snapshot (dt_write throttle).
    assert (
        store_profile_snapshot(_snapshot_config('aragog'), dirs, 1.0, interior, hf_row) is None
    )
    assert list((tmp_path / 'data').iterdir()) == []


def test_a_saturated_cell_with_no_reaction_extent_leaves_the_melt_unchanged(monkeypatch):
    """If the extent solver finds nothing to react (xi <= 0, e.g. a melt
    exactly at a_Fe = 1), no metal is deposited and the reservoirs stand."""
    from proteus.interior_chem import redox

    state = _init_state(_PHI, _MASS, _PRES, 0.001)  # strongly supersaturated
    monkeypatch.setattr(redox.dispro, 'solve_extent', lambda *a, **k: 0.0)
    n2, n3 = state.n_fe2_melt, state.n_fe3_melt
    xi = _metal_saturation_step(state, _TEMP, _PRES, _PHI, _MASS)
    assert xi == 0.0
    assert state.a_fe_cell[state.a_fe_max_cell] >= 1.0  # the check did run
    assert (state.n_fe2_melt, state.n_fe3_melt) == (n2, n3)
    assert np.all(state.n_fe_metal_cell == 0.0)


# ── Tracker state in the snapshot, restored on resume ──────────────────────


def _phi_at(step):
    """Melt fraction of the solidifying three-cell mantle at ``step``."""
    return np.clip(_PHI - np.array([0.12, 0.07, 0.0]) * step, 0.0, None)


def _resume_config(module='aragog'):
    """A reduced melt (f_0 = 0.005) with metal saturation on, so the state
    carries metal as well as crystallization history."""
    config = _make_config(0.005, metal_saturation=True)
    config.interior_energetics.module = module
    return config


def _run_steps(interior, config, steps):
    for step in steps:
        interior.phi = _phi_at(step)
        update_melt_redox(interior, {'T_magma': 2200.0}, config)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['aragog', 'spider'])
def test_a_resume_continues_the_tracker_exactly_as_an_unbroken_run(tmp_path, module):
    """A run stored at step 3 and resumed from its snapshot reaches the same
    reservoirs, metal and Fe3+/FeT after step 6 as a run that never stopped.
    Without the restore the tracker reseeds from f_0 and loses the history."""
    from proteus.interior_chem.redox import restore_tracker_state, store_profile_snapshot

    config = _resume_config(module)
    dirs = {'output': str(tmp_path)}
    (tmp_path / 'data').mkdir()
    if module == 'aragog':
        _make_int_snapshot(str(tmp_path / 'data' / '1722p000_int.nc'), _PHI.size)

    unbroken = _make_interior()
    _run_steps(unbroken, config, range(6))

    first = _make_interior()
    _run_steps(first, config, range(3))
    assert store_profile_snapshot(
        config,
        dirs,
        1722.0,
        first,
        {'fO2_shift_IW_mantle': 0.0, 'ferric_frac_mantle': first.redox_state.ferric_frac},
    )
    resumed = _make_interior()
    assert restore_tracker_state(config, dirs, 1722.0, resumed)
    _run_steps(resumed, config, range(3, 6))

    a, b = unbroken.redox_state, resumed.redox_state
    assert b.n_fe2_melt == pytest.approx(a.n_fe2_melt, rel=1e-12)
    assert b.n_fe3_melt == pytest.approx(a.n_fe3_melt, rel=1e-12)
    assert b.ferric_frac == pytest.approx(a.ferric_frac, rel=1e-12)
    np.testing.assert_allclose(b.n_fe_metal_cell, a.n_fe_metal_cell, rtol=1e-12, atol=0)
    assert np.sum(a.n_fe_metal_cell) > 0.0  # the history being carried includes metal

    # Discrimination guard: a reseeded tracker ends 10 % from the unbroken run,
    # far outside the 1e-12 above.
    reseeded = _make_interior()
    _run_steps(reseeded, config, range(3, 6))
    assert abs(reseeded.redox_state.ferric_frac - a.ferric_frac) > 0.05 * a.ferric_frac


def test_restored_state_matches_every_stored_field(tmp_path):
    """read_tracker_state returns each MeltRedoxState field the tracker
    carries between steps, with types preserved (flags as bool, indices as
    int); the per-step fO2 profiles are not stored."""
    from proteus.interior_chem.redox import read_tracker_state, write_fO2_profile_ncdf

    interior = _make_interior()
    _run_steps(interior, _resume_config(), range(4))
    st = interior.redox_state
    st.melt_exhausted, st.eos_coverage_logged = True, True  # non-default flags
    st.n_sio2_free_melt = 3.0e18  # non-default, as after metal forms under 'mgsio3_kd'
    fpath = str(tmp_path / '1_int.nc')
    _make_int_snapshot(fpath, _PHI.size)
    assert write_fO2_profile_ncdf(fpath, st)

    got = read_tracker_state(fpath)
    assert np.sum(st.n_fe2_solid_cell) > 0.0  # the solid iron being stored is not trivial
    for name in (
        'phi_prev',
        'D_fe3_cell',
        'D_fe2_cell',
        'n_fe_metal_cell',
        'm_solid_cell',
        'n_fe2_solid_cell',
        'n_fe3_solid_cell',
        'a_fe_cell',
    ):
        np.testing.assert_array_equal(getattr(got, name), getattr(st, name))
    for name in (
        'n_fe3_melt',
        'n_fe2_melt',
        'ferric_frac',
        'redox_ratio',
        'w_feo15',
        'n_sio2_free_melt',
    ):
        assert getattr(got, name) == getattr(st, name), name
    assert (got.a_fe_max_cell, got.fO2_cell) == (st.a_fe_max_cell, st.fO2_cell)
    assert got.melt_exhausted is True and got.eos_coverage_logged is True
    assert got.profile_pressure_term is st.profile_pressure_term
    assert got.log10_fO2_cell is None


def test_a_state_stored_without_per_cell_d_fe2_rebuilds_it_from_the_d_fe3_regime(
    tmp_path, monkeypatch, caplog
):
    """A snapshot written before D(Fe2+) was a per-cell field still resumes:
    each cell gets the D(Fe2+) of the assemblage its stored D(Fe3+) marks,
    and the substitution is logged."""
    from proteus.interior_chem import redox

    interior = _make_interior()
    _run_steps(interior, _resume_config(), range(2))
    st = interior.redox_state
    fpath = str(tmp_path / '1_int.nc')
    _make_int_snapshot(fpath, _PHI.size)
    with monkeypatch.context() as m:
        m.delitem(redox._STATE_CELL, 'D_fe2_cell')
        assert redox.write_fO2_profile_ncdf(fpath, st)

    with caplog.at_level('WARNING'):
        got = redox.read_tracker_state(fpath)
    np.testing.assert_array_equal(got.D_fe2_cell, st.D_fe2_cell)
    # The shallow cell takes the Cpx/Opx value, not the bridgmanite one.
    assert got.D_fe2_cell[0] == pytest.approx(D_FE2_SHALLOW, rel=1e-12)
    assert abs(got.D_fe2_cell[0] - D_FE2_BRG) > 0.02
    assert got.n_fe2_melt == st.n_fe2_melt
    assert sum('no per-cell D(Fe2+)' in r.message for r in caplog.records) == 1


def test_a_snapshot_without_state_warns_and_leaves_the_tracker_unset(tmp_path, caplog):
    """A resume onto a snapshot written before the state was stored (or a
    missing file) cannot restore: it says so and the tracker restarts."""
    from proteus.interior_chem.redox import restore_tracker_state

    config = _resume_config()
    (tmp_path / 'data').mkdir()
    _make_int_snapshot(str(tmp_path / 'data' / '1722p000_int.nc'), _PHI.size)
    interior = _make_interior()
    with caplog.at_level('WARNING'):
        assert not restore_tracker_state(config, {'output': str(tmp_path)}, 1722.0, interior)
        assert not restore_tracker_state(config, {'output': str(tmp_path)}, 99.0, interior)
    assert interior.redox_state is None
    assert sum('no melt-redox tracker state' in r.message for r in caplog.records) == 2
    # Another fO2 source never looks for a state.
    other = _resume_config()
    other.planet.fO2_source = 'user_constant'
    assert not restore_tracker_state(other, {'output': str(tmp_path)}, 1722.0, interior)


def test_a_restored_state_on_a_different_grid_is_refused():
    """A state whose cell count differs from the interior grid cannot be
    continued; update_melt_redox raises instead of broadcasting."""
    config = _resume_config()
    interior = _make_interior()
    _run_steps(interior, config, range(2))
    interior.phi = np.array([1.0, 0.5, 0.2, 0.0])
    interior.mass = np.full(4, 1.0e21)
    interior.pres = np.linspace(1.0e9, 6.0e10, 4)
    interior.temp = np.full(4, 2500.0)
    n2 = interior.redox_state.n_fe2_melt
    with pytest.raises(ValueError, match='3 cells but the interior grid has 4'):
        update_melt_redox(interior, {'T_magma': 2200.0}, config)
    assert interior.redox_state.n_fe2_melt == n2


def test_a_state_stored_without_solid_iron_resumes_with_none_and_warns(
    tmp_path, monkeypatch, caplog
):
    """A snapshot written before the solid iron was stored still resumes: the
    solid of every cell starts with no tracked iron, and this is logged."""
    from proteus.interior_chem import redox

    interior = _make_interior()
    _run_steps(interior, _resume_config(), range(2))
    st = interior.redox_state
    fpath = str(tmp_path / '1_int.nc')
    _make_int_snapshot(fpath, _PHI.size)
    with monkeypatch.context() as m:
        for name in ('m_solid_cell', 'n_fe2_solid_cell', 'n_fe3_solid_cell'):
            m.delitem(redox._STATE_CELL, name)
        assert redox.write_fO2_profile_ncdf(fpath, st)

    with caplog.at_level('WARNING'):
        got = redox.read_tracker_state(fpath)
    for name in ('m_solid_cell', 'n_fe2_solid_cell', 'n_fe3_solid_cell'):
        assert np.all(getattr(got, name) == 0.0), name
    assert got.n_fe2_solid_cell.shape == st.phi_prev.shape
    assert got.n_fe2_melt == st.n_fe2_melt
    assert sum('no solid iron per cell' in r.message for r in caplog.records) == 1


# ── Remelting returns the iron of the remelted solid (Step 3b) ─────────────


def _remelt_run(phis, f_0=0.1):
    """Tracker without metal saturation through the melt-fraction profiles
    ``phis``; returns the interior after the last one."""
    config = _make_config(f_0, metal_saturation=False)
    interior = _make_interior()
    for phi in phis:
        interior.phi = np.asarray(phi, dtype=float)
        update_melt_redox(interior, {'T_magma': 2200.0}, config)
    return interior


def _fe_total(st):
    return st.n_fe2_melt + st.n_fe3_melt + np.sum(st.n_fe2_solid_cell + st.n_fe3_solid_cell)


@pytest.mark.physics_invariant
def test_iron_is_conserved_between_melt_and_solid_through_freezing_and_remelting():
    """Without metal, melt plus solid Fe2+ and Fe3+ stay at the initial melt
    inventory on every step of a freeze then remelt, and each species is
    conserved on its own."""
    phis = [_PHI, [0.7, 0.3, 0.0], [0.4, 0.1, 0.0], [0.6, 0.35, 0.0], [0.9, 0.5, 0.0]]
    n2_0 = W_FET * _M_MELT / MU_FEO
    n3_0 = n2_0 * 0.1 / 0.9
    for k in range(1, len(phis) + 1):
        st = _remelt_run(phis[:k]).redox_state
        assert _fe_total(st) == pytest.approx(n2_0 + n3_0, rel=1e-12)
        assert st.n_fe2_melt + np.sum(st.n_fe2_solid_cell) == pytest.approx(n2_0, rel=1e-12)
        assert np.all(st.n_fe2_solid_cell >= 0.0) and np.all(st.n_fe3_solid_cell >= 0.0)
    # Guard: the remelt steps put iron back; dropping it leaves the melt short.
    frozen = _remelt_run(phis[:3]).redox_state
    assert st.n_fe2_melt > frozen.n_fe2_melt * 1.2


@pytest.mark.physics_invariant
def test_remelting_back_to_the_initial_melt_fraction_restores_the_initial_ferric_fraction():
    """Solid that formed from the melt and remelts completely returns all its
    iron, so the reservoirs and Fe3+/FeT go back to their initial values
    whatever D the solid took up."""
    st = _remelt_run([_PHI, [0.6, 0.2, 0.0], [0.3, 0.05, 0.0], _PHI]).redox_state
    n2_0 = W_FET * _M_MELT / MU_FEO
    assert st.n_fe2_melt == pytest.approx(n2_0, rel=1e-12)
    assert st.n_fe3_melt == pytest.approx(n2_0 * 0.1 / 0.9, rel=1e-12)
    assert st.ferric_frac == pytest.approx(0.1, rel=1e-12)
    np.testing.assert_allclose(st.n_fe2_solid_cell, 0.0, atol=1e-12 * n2_0)
    # Guard: before the remelt the ratio had moved well away from f_0.
    frozen = _remelt_run([_PHI, [0.6, 0.2, 0.0], [0.3, 0.05, 0.0]]).redox_state
    assert abs(frozen.ferric_frac - 0.1) > 0.002
    # Guard: spreading the iron of cell 1 over its initial solid as well
    # returns only 0.45 / 0.95 of it, 5 % of n2_0 short.
    diluted = (
        frozen.n_fe2_melt
        + frozen.n_fe2_solid_cell[0]
        + 0.45 / 0.95 * frozen.n_fe2_solid_cell[1]
    )
    assert n2_0 - diluted > 0.01 * n2_0


@pytest.mark.physics_invariant
def test_a_partial_remelt_returns_the_remelted_fraction_of_the_cell_solid():
    """A cell at phi = 0.2 that rises to 0.6 has remelted half of its solid,
    (0.6 - 0.2) / (1 - 0.2), and returns half of the iron that solid holds;
    the other cells are untouched."""
    before = _remelt_run([_PHI, [0.2, 0.5, 0.0]]).redox_state
    s2, s3 = before.n_fe2_solid_cell.copy(), before.n_fe3_solid_cell.copy()
    st = _remelt_run([_PHI, [0.2, 0.5, 0.0], [0.6, 0.5, 0.0]]).redox_state

    assert st.n_fe2_melt == pytest.approx(before.n_fe2_melt + 0.5 * s2[0], rel=1e-12)
    assert st.n_fe3_melt == pytest.approx(before.n_fe3_melt + 0.5 * s3[0], rel=1e-12)
    assert st.n_fe2_solid_cell[0] == pytest.approx(0.5 * s2[0], rel=1e-12)
    np.testing.assert_array_equal(st.n_fe2_solid_cell[1:], s2[1:])
    # Guard: returning (phi - phi_prev) = 0.4 of the solid iron instead is 20 % short.
    assert abs(st.n_fe2_melt - (before.n_fe2_melt + 0.4 * s2[0])) > 0.05 * s2[0]


@pytest.mark.physics_invariant
def test_solid_present_at_the_first_step_returns_no_iron_on_remelting():
    """The deep cell starts solid with no tracked iron: remelting it adds melt
    mass but no iron, so the reservoirs and Fe3+/FeT stay as they were. A
    cell remelting past the solid the tracker formed returns that iron once."""
    before = _remelt_run([_PHI]).redox_state
    st = _remelt_run([_PHI, [1.0, 0.5, 0.5]]).redox_state
    assert (st.n_fe2_melt, st.n_fe3_melt) == (before.n_fe2_melt, before.n_fe3_melt)
    assert st.ferric_frac == before.ferric_frac
    assert np.all(st.m_solid_cell == 0.0)

    # Edge: remelting past the tracked solid of a cell returns all of its iron
    # once, and the initial solid underneath adds none.
    frozen = _remelt_run([_PHI, [1.0, 0.2, 0.0]]).redox_state
    over = _remelt_run([_PHI, [1.0, 0.2, 0.0], [1.0, 0.9, 0.0]]).redox_state
    assert over.n_fe2_melt == pytest.approx(
        frozen.n_fe2_melt + frozen.n_fe2_solid_cell[1], rel=1e-12
    )
    assert over.m_solid_cell[1] == 0.0 and over.n_fe2_solid_cell[1] == 0.0
    assert frozen.m_solid_cell[1] == pytest.approx(0.3 * _MASS[1], rel=1e-12)


# ---------------------------------------------------------------------------
# Crystallisation step against Schaefer et al. (2024)
# ---------------------------------------------------------------------------

# One converged run of the archived Schaefer et al. (2024) 1000 km model;
# fixtures/make_schaefer2024_replay.py writes it from their output.mat.
_SCHAEFER = np.loadtxt(
    Path(__file__).parent / 'fixtures' / 'schaefer2024_1000km_replay.csv', delimiter=','
)
_SCH_P, _SCH_S, _SCH_D2, _SCH_D3, _SCH_F = _SCHAEFER[:, 1:].T


def _replay(D_fe2, D_fe3, f_0=0.1):
    """Molar Fe3+/FeT of one well-mixed melt after each step of the Schaefer
    sequence, crystallised with _fe_into_new_solid; the magma ocean mass
    shrinks by the solid fraction s of each step, which is s of one cell."""
    n2, n3, M, out = 1.0 - f_0, f_0, 1.0, []
    for s, d2, d3 in zip(_SCH_S, D_fe2, D_fe3):
        dn2, dn3 = _fe_into_new_solid(
            n2, n3, np.array([M]), np.array([s * M]), np.array([d2]), np.array([d3])
        )
        n2, n3, M = n2 - dn2, n3 - dn3, M * (1.0 - s)
        out.append(n3 / (n2 + n3))
    return np.array(out)


@pytest.mark.physics_invariant
def test_new_solid_equilibrates_with_the_residual_melt_of_its_cell():
    """Step 4-6: with two melt cells of unequal mass and D, each cell's share
    of the iron splits between its new solid and its residual melt at ratio
    D (s D / (1 - s + s D) to the solid), a cell without melt contributes
    nothing, and no new solid moves no iron."""
    M = np.array([3.0e21, 1.0e21, 0.0])  # kg of melt per cell
    m_new = np.array([0.6e21, 0.5e21, 2.0e21])  # kg of new solid per cell
    D2, D3 = np.array([0.3, 0.9, 5.0]), np.array([0.7, 0.2, 5.0])
    dn2, dn3 = _fe_into_new_solid(100.0, 10.0, M, m_new, D2, D3)

    # Shares 3/4 and 1/4, s = 0.2 and 0.5: 75 x 0.06 / 0.86 + 25 x 0.45 / 0.95 = 17.07 mol.
    assert dn2 == pytest.approx(75.0 * 0.06 / 0.86 + 25.0 * 0.45 / 0.95, rel=1e-12)
    assert dn3 == pytest.approx(7.5 * _batch(0.2, 0.7) + 2.5 * _batch(0.5, 0.2), rel=1e-12)
    # Guard: the first-order form, D times the pre-step concentration, gives 15.75.
    assert abs(dn2 - 100.0 * (0.3 * 0.6 + 0.9 * 0.5) / 4.0) > 1.0
    # Guard: equilibrium against the melt before the step, s D / (1 + s D), gives 14.3.
    assert abs(dn2 - (75.0 * 0.06 / 1.06 + 25.0 * 0.45 / 1.45)) > 2.0
    assert _fe_into_new_solid(100.0, 10.0, M, np.zeros(3), D2, D3) == (0.0, 0.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'D', [0.0, 0.44, 1.0, 1.60], ids=['no_uptake', 'brg', 'unit', 'bulk_tz']
)
def test_freezing_a_whole_layer_moves_all_of_its_iron_into_the_solid(D):
    """A step that freezes all the melt of a cell (s = 1) moves that cell's
    whole share of the iron into its solid for any D, including D = 0 and
    the bulk_BSE transition-zone D(Fe3+) = 1.60, and leaves the other
    cell's share in the melt: the reservoirs stay in [0, n]."""
    M = np.array([3.0e21, 1.0e21])
    n2, n3 = 100.0, 10.0
    dn2, dn3 = _fe_into_new_solid(
        n2, n3, M, np.array([0.0, 1.0e21]), np.full(2, D), np.full(2, D)
    )

    assert dn2 == pytest.approx(25.0, rel=1e-12)
    assert dn3 == pytest.approx(2.5, rel=1e-12)
    # A cell frozen in full leaves no iron in a melt of zero mass.
    whole = _fe_into_new_solid(n2, n3, M, M, np.full(2, D), np.full(2, D))
    assert whole == pytest.approx((n2, n3), rel=1e-12)
    # Guard: the first-order form, D C dM, removes D times the cell share,
    # so with D = 1.60 a whole frozen melt takes 160 of the 100 mol.
    if D != 1.0:
        assert abs(D * 25.0 - dn2) > 5.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('coefficients', ['mgsio3', 'bulk_BSE'])
def test_melt_iron_oxide_stays_below_the_melt_mass_as_the_mantle_freezes(
    coefficients, monkeypatch
):
    """Freezing the mantle to zero melt in coarse steps, the FeO + FeO1.5
    the tracker holds stays below its melt mass at every step, and the
    tracker holds its state from the step the global melt fraction drops
    below MELT_FRACTION_MIN. Fractional crystallisation with constant
    D < 1 enriches the melt as F**(D - 1), so without the cutoff the melt
    iron oxide exceeds the melt mass before the melt is gone."""
    import proteus.interior_chem.redox as redox

    def freeze(steps):
        config = _make_config(0.1, metal_saturation=False)
        config.planet.interior_chem.partition_coefficients = coefficients
        interior = _make_interior()
        ratios = []
        for F in steps:
            interior.phi = np.full(3, F)
            update_melt_redox(interior, {'T_magma': 2200.0}, config)
            st = interior.redox_state
            m_melt = float(np.sum(st.phi_prev * _MASS))
            oxide = st.n_fe2_melt * MU_FEO + st.n_fe3_melt * MU_FEO15
            ratios.append(oxide / m_melt if m_melt > 0 else np.inf)
            assert st.n_fe2_melt >= 0.0 and st.n_fe3_melt >= 0.0
        return interior.redox_state, np.array(ratios)

    # Coarse late steps: 0.3 -> 0.1 -> 0.06 -> 0.02 -> 0.
    steps = [1.0, 0.6, 0.3, 0.1, 0.06, 0.02, 0.0]
    st, ratios = freeze(steps)
    assert np.all(ratios < 1.0)
    assert st.melt_exhausted
    np.testing.assert_array_equal(st.phi_prev, np.full(3, 0.06))
    # Without the cutoff, in steps fine enough to approach the fractional
    # limit down to 0.003, Step 3d holds the tracker before the melt iron oxide
    # passes the melt mass, after enrichment close to it.
    monkeypatch.setattr(redox, 'MELT_FRACTION_MIN', 0.0)
    held, uncut = freeze(np.geomspace(1.0, 0.003, 40))
    assert np.all(uncut <= 1.0) and uncut.max() > 0.8
    assert held.phi_prev[0] > 0.003
    # Guard: with Step 3d off as well, the same freeze passes the melt mass.
    monkeypatch.setattr(redox, '_melt_iron_oxide_exceeds_melt', lambda *a: False)
    _, unchecked = freeze(np.geomspace(1.0, 0.003, 40))
    assert unchecked[-1] > 1.0


@pytest.mark.physics_invariant
def test_melt_fraction_cutoff_holds_the_state_and_resumes_from_it(caplog):
    """Below MELT_FRACTION_MIN the reservoirs, the ratio and phi_prev are
    held, the metal check is skipped and the surface offset is evaluated
    from the held ratio. Back above it, the first call applies the whole
    change since the last tracked profile, conserving iron."""
    import logging

    from proteus.interior_chem.redox import MELT_FRACTION_MIN, global_melt_fraction

    config = _make_config(0.1, metal_saturation=False)
    interior = _make_interior()
    update_melt_redox(interior, {'T_magma': 2200.0}, config)
    interior.phi = np.array([0.4, 0.1, 0.0])  # 0.10 of the mantle mass
    update_melt_redox(interior, {'T_magma': 2200.0}, config)
    st = interior.redox_state
    held = (st.n_fe2_melt, st.n_fe3_melt, st.ferric_frac)
    total = _fe_total(st)
    assert not st.melt_exhausted

    low = np.array([0.15, 0.05, 0.0])  # 0.042 of the mantle mass
    assert global_melt_fraction(low, _MASS) == pytest.approx(0.5 / 12.0, rel=1e-12)
    assert global_melt_fraction(low, _MASS) < MELT_FRACTION_MIN
    hf_row = {'T_magma': 2200.0}
    with caplog.at_level(logging.INFO, logger='fwl.proteus.interior_chem.redox'):
        for phi in (low, np.zeros(3)):
            interior.phi = phi
            update_melt_redox(interior, hf_row, config)
    assert st.melt_exhausted
    assert (st.n_fe2_melt, st.n_fe3_melt, st.ferric_frac) == held
    np.testing.assert_array_equal(st.phi_prev, [0.4, 0.1, 0.0])
    assert hf_row['ferric_frac_mantle'] == held[2]
    assert hf_row['a_fe_max_cell_mantle'] == -1.0
    assert np.isfinite(hf_row['fO2_shift_IW_mantle'])
    assert 'not checked (melt fraction below' in ' '.join(r.message for r in caplog.records)

    # Back above the cutoff: cell 0 froze further, cell 1 remelted past its start.
    interior.phi = np.array([0.3, 0.6, 0.0])
    with caplog.at_level(logging.INFO, logger='fwl.proteus.interior_chem.redox'):
        update_melt_redox(interior, {'T_magma': 2200.0}, config)
    assert not st.melt_exhausted
    assert _fe_total(st) == pytest.approx(total, rel=1e-12)
    assert st.m_solid_cell[0] == pytest.approx(0.7 * _MASS[0], rel=1e-12)
    assert st.m_solid_cell[1] == 0.0
    assert any('tracking resumes' in r.message for r in caplog.records)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_crystallisation_step_replays_the_schaefer_2024_run():
    """The tracker's crystallisation step, fed the bulk D(FeO), D(FeO1.5)
    and solid fractions of a run of Schaefer et al. (2024, archived Earth
    code, 1000 km, Fe3+/FeT = 0.1), reproduces its liquid Fe3+/FeT.

    Both equilibrate the solid of a step with the residual liquid, so they
    agree to round-off over the 96 steps (the fixture holds 1e-10).
    """
    f = _replay(_SCH_D2, _SCH_D3)

    # The fixture is Schaefer's equilibrium mass balance step by step.
    n2, n3 = np.cumprod((1 - _SCH_S) / (1 - _SCH_S + _SCH_S * np.stack([_SCH_D2, _SCH_D3])), 1)
    np.testing.assert_allclose(0.1 * n3 / (0.9 * n2 + 0.1 * n3), _SCH_F, rtol=1e-10)
    np.testing.assert_allclose(f, _SCH_F, rtol=1e-10)
    # Guards: D times the melt before the step (first order in s) or
    # Rayleigh within each step miss by 1.7e-3 and 8e-4; the bulk peridotite
    # D(FeO) = 0.85, or the two D swapped, by more than 0.05.
    s, D2, D3 = _SCH_S, _SCH_D2, _SCH_D3
    for left2, left3 in ((1 - s * D2, 1 - s * D3), ((1 - s) ** D2, (1 - s) ** D3)):
        n2, n3 = 0.9 * np.cumprod(left2), 0.1 * np.cumprod(left3)
        assert np.max(np.abs(n3 / (n2 + n3) - _SCH_F)) > 5e-4
    assert np.max(np.abs(_replay(np.full_like(_SCH_D2, 0.85), _SCH_D3) - _SCH_F)) > 0.05
    assert np.max(np.abs(_replay(_SCH_D3, _SCH_D2) - _SCH_F)) > 0.05


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_bridgmanite_coefficients_follow_schaefer_2024_in_the_lower_mantle():
    """With the tracker's own MgSiO3 coefficients on the Schaefer et al.
    (2024) crystallisation sequence, the lower mantle (P >= 22 GPa) loses
    ferric iron as in their run: Fe3+/FeT falls monotonically, by 60-100 %
    of their drop, and stays within 5e-3 of it (3.4e-3 at 22 GPa). The drop
    is smaller because their layer averages D(Fe3+) over truncated random
    draws (bulk 0.87, against 0.75 here) and holds 5 % magnesiowuestite.
    """
    deep = _SCH_P >= P_CUTOFF_GPA
    D2 = np.where(deep, D_FE2_BRG, D_FE2_SHALLOW)
    D3 = np.where(deep, D_FE3_BRG, D_FE3_SHALLOW)
    f = _replay(D2, D3)[deep]

    assert np.all(np.diff(f) < 0.0) and f[0] < 0.1
    drop_ratio = (0.1 - f[-1]) / (0.1 - _SCH_F[deep][-1])
    assert 0.6 < drop_ratio < 1.0
    assert np.max(np.abs(f - _SCH_F[deep])) < 5e-3
    # Guard: the former D(Fe2+) = 0.85 raises Fe3+/FeT where Schaefer's falls.
    old = _replay(np.full_like(D2, 0.85), D3)[deep]
    assert old[-1] > 0.1 and old[-1] - _SCH_F[deep][-1] > 0.01


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_pyroxene_coefficients_give_the_shallow_rise_of_schaefer_2024():
    """Below 15 GPa Fe3+/FeT rises in the Schaefer et al. (2024) run (mainly
    olivine, which takes up no Fe3+), and with the tracker's pyroxene
    coefficients it rises too, because their Table S1 D(FeO) exceeds D(Fe3+).
    The turning point sits at the 22 GPa cutoff here and near 15 GPa in
    their run, since the transition-zone phases are absent; the rise is
    larger here (0.019 against 0.008 from 15 to 2.5 GPa).
    """
    deep = _SCH_P >= P_CUTOFF_GPA
    shallow = (_SCH_P < 15.0) & (_SCH_P >= 2.5)
    D3 = np.where(deep, D_FE3_BRG, D_FE3_SHALLOW)
    f = _replay(np.where(deep, D_FE2_BRG, D_FE2_SHALLOW), D3)

    rise, rise_sch = f[shallow][-1] - f[shallow][0], _SCH_F[shallow][-1] - _SCH_F[shallow][0]
    assert rise_sch > 0.0
    assert np.all(np.diff(f[shallow]) > 0.0)
    assert rise_sch < rise < 3.0 * rise_sch
    assert 15.0 <= _SCH_P[np.argmin(_SCH_F)] < _SCH_P[np.argmin(f)] < 23.0
    # Guard: the pyroxene D(FeO) her model produces against a magma-ocean
    # liquid (Cpx 0.33, Opx 0.36) lies below D(Fe3+) and gives a fall instead.
    model_run = _replay(np.where(deep, D_FE2_BRG, 0.345), D3)
    assert model_run[shallow][-1] < model_run[shallow][0]


@pytest.mark.physics_invariant
def test_bulk_prescription_takes_the_schaefer_layer_of_each_cell():
    """'bulk_BSE' gives each cell the bulk D of the Schaefer et al. (2024)
    layer that holds its pressure; a boundary pressure belongs to the deeper
    layer, and the layer below 1 GPa repeats the 1-2.5 GPa values."""
    P_gpa = np.array([0.5, 1.0, 2.0, 2.5, 10.0, 15.0, 17.0, 18.0, 20.0, 22.0, 60.0])
    D2, D3 = _partition_coefficients(P_gpa * 1e9, 'bulk_BSE')

    layer = np.array([0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
    np.testing.assert_array_equal(D2, np.asarray(BULK_D_FE2)[layer])
    np.testing.assert_array_equal(D3, np.asarray(BULK_D_FE3)[layer])
    assert BULK_P_BOUNDS_GPA == (1.0, 2.5, 15.0, 18.0, 22.0)
    # Transition-zone layers hold Fe3+ more strongly than the melt; the
    # 2.5-15 GPa layer (olivine-rich) rejects it.
    assert np.all(D3[5:9] > 1.0) and D3[4] < D2[4]
    # Guard: the mgsio3 prescription differs at 17 GPa (no transition-zone phase).
    assert abs(_partition_coefficients(17e9, 'mgsio3')[1] - D3[6]) > 0.5


def test_an_unknown_prescription_is_refused_before_the_tracker_starts():
    """A prescription name the tracker does not know raises, and the
    interior keeps no half-built state."""
    with pytest.raises(ValueError, match='unknown partition-coefficient set'):
        _init_state(_PHI, _MASS, _PRES, 0.1, 'bulk_bse')
    interior = _make_interior()
    config = _make_config(0.1)
    config.planet.interior_chem.partition_coefficients = 'schaefer'
    with pytest.raises(ValueError, match="'schaefer'"):
        update_melt_redox(interior, {'T_magma': 2200.0}, config)
    assert interior.redox_state is None


@pytest.mark.physics_invariant
def test_configured_prescription_sets_the_coefficients_of_the_run():
    """planet.interior_chem.partition_coefficients = 'bulk_BSE' reaches the tracker state:
    the 10 GPa cell takes the 2.5-15 GPa bulk values and the 30 and 50 GPa
    cells the lower-mantle ones, and the first crystallisation step uses them."""
    config = _make_config(0.1, metal_saturation=False)
    config.planet.interior_chem.partition_coefficients = 'bulk_BSE'
    interior = _make_interior()
    update_melt_redox(interior, {'T_magma': 2200.0}, config)
    st = interior.redox_state
    np.testing.assert_array_equal(st.D_fe2_cell, [BULK_D_FE2[2], BULK_D_FE2[5], BULK_D_FE2[5]])
    np.testing.assert_array_equal(st.D_fe3_cell, [BULK_D_FE3[2], BULK_D_FE3[5], BULK_D_FE3[5]])

    n2_0, n3_0 = st.n_fe2_melt, st.n_fe3_melt
    interior.phi = np.array([0.8, 0.5, 0.0])  # 0.2 x 2e21 kg crystallises at 10 GPa
    update_melt_redox(interior, {'T_magma': 2200.0}, config)
    # The 10 GPa cell holds half the melt and freezes s = 0.2 of it.
    assert st.n_fe2_melt == pytest.approx(
        n2_0 * (1 - 0.5 * _batch(0.2, BULK_D_FE2[2])), rel=1e-12
    )
    assert st.n_fe3_melt == pytest.approx(
        n3_0 * (1 - 0.5 * _batch(0.2, BULK_D_FE3[2])), rel=1e-12
    )
    # Guard: with the mgsio3 pyroxene D(Fe3+) the Fe3+ loss differs by 22 %.
    assert abs(BULK_D_FE3[2] - D_FE3_SHALLOW) / D_FE3_SHALLOW > 0.2


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_bulk_prescription_follows_the_schaefer_2024_run(validation_plot):
    """With 'bulk_BSE' on the Schaefer et al. (2024) crystallisation
    sequence, Fe3+/FeT falls through the lower mantle and transition zone to
    a minimum between 12 and 18 GPa and then rises, as in their run, and
    stays within 0.01 of run 570 at every step (constant layer medians
    against the per-step values of one draw; their mean is within 0.005).
    The plot shows both prescriptions against their run.
    """
    P = _SCH_P * 1e9
    f = _replay(*_partition_coefficients(P, 'bulk_BSE'))

    assert np.max(np.abs(f - _SCH_F)) < 0.01
    assert 12.0 < _SCH_P[np.argmin(f)] < 18.0
    assert 12.0 < _SCH_P[np.argmin(_SCH_F)] < 18.0
    assert f[-1] > f.min() + 0.01
    # Guard: the mgsio3 coefficients miss by more than 0.02 and turn at 22 GPa.
    f_mg = _replay(*_partition_coefficients(P, 'mgsio3'))
    assert np.max(np.abs(f_mg - _SCH_F)) > 0.02
    assert _SCH_P[np.argmin(f_mg)] > 21.0

    def figure():
        import matplotlib.pyplot as plt

        k = np.r_[0 : _SCH_P.size : 4, _SCH_P.size - 1]  # every fourth step and the last
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.fill_between(
            _SCH_P[k],
            _SCH_F[k] - 0.01,
            _SCH_F[k] + 0.01,
            alpha=0.25,
            lw=0,
            label='run 570 $\\pm$ 0.01',
        )
        ax.plot(
            _SCH_P[k],
            _SCH_F[k],
            'o',
            mfc='none',
            ms=5,
            label='Schaefer et al. (2024), run 570',
        )
        ax.plot(_SCH_P[k], f[k], label="PROTEUS, 'bulk_BSE'")
        ax.plot(_SCH_P[k], f_mg[k], '--', label="PROTEUS, 'mgsio3'")
        ax.axvline(22.0, color='0.5', lw=0.8, ls=':')
        ax.invert_xaxis()
        ax.set_xlabel('Pressure of the crystallising layer [GPa]')
        ax.set_ylabel('Melt Fe$^{3{+}}$/Fe$_{\\rm T}$ [mol/mol]')
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'redox_schaefer2024_crystallisation')


@pytest.mark.usefixtures('keane_table')
@pytest.mark.physics_invariant
def test_fo2_profile_uses_the_configured_melt_eos():
    """planet.interior_chem.redox_dV_eos reaches the Step 10 profile: with 'keane_table' the
    stored profile is the one computed with that model, and it differs from
    the deng2020 profile by the difference of the two pressure terms. A
    super-Earth cell (10000 K, 1 TPa) outside the deng2020 envelope is NaN
    with deng2020 and finite with the table."""
    import math

    from proteus.interior_chem import eos_deng
    from proteus.interior_chem.redox import _A, _R, _log10_fO2_profile

    interior_d, interior_k = _make_interior(), _make_interior()
    update_melt_redox(interior_d, {'T_magma': 2200.0}, _make_config(0.1))
    update_melt_redox(
        interior_k, {'T_magma': 2200.0}, _make_config(0.1, redox_dV_eos='keane_table')
    )
    melt = _PHI > 0
    prof_d = interior_d.redox_state.log10_fO2_cell[melt]
    prof_k = interior_k.redox_state.log10_fO2_cell[melt]
    I_d, _ = eos_deng.int_dV_dP_oxidation(_TEMP[melt], _PRES[melt] / 1e9)
    I_k, _ = eos_deng.int_dV_dP_oxidation(_TEMP[melt], _PRES[melt] / 1e9, model='keane_table')
    expected = (I_k - I_d) / (_A * _R * _TEMP[melt] * math.log(10))
    np.testing.assert_allclose(prof_k - prof_d, expected, rtol=1e-9, atol=1e-12)

    X = interior_k.redox_state.X
    hot_d, ok_d = _log10_fO2_profile(0.1 / 0.9, np.array([10000.0]), np.array([1000.0]), X)
    hot_k, ok_k = _log10_fO2_profile(
        0.1 / 0.9, np.array([10000.0]), np.array([1000.0]), X, eos_model='keane_table'
    )
    assert not ok_d[0] and np.isnan(hot_d[0])
    assert ok_k[0] and np.isfinite(hot_k[0])


# Schaefer et al. (2024) archived 1000 km Earth run (output.mat, mean of the
# Monte Carlo draws) at steps 0, 50 and 90: the adiabat temperature of
# makefigures_Earth.m [K], the melt X_FeO1.5/X_FeO, the single-cation melt
# mole fractions, and log10 fO2 and Delta-IW from a numpy port of
# fO2lowP_H22.m and IW_H21.m (1 bar).
_SCHAEFER_EQ13 = [
    (
        2447.7202,
        0.1111111111,
        {
            'SiO2': 0.3838155551,
            'TiO2': 0,
            'MgO': 0.4815314514,
            'CaO': 0.03240409652,
            'Na2O': 0,
            'K2O': 0,
            'P2O5': 0,
            'Al2O3': 0.04470815277,
            'FeO': 0.05178666981,
            'FeO15': 0.005754074424,
        },
        -3.870463898,
        0.7021200351,
    ),
    (
        1950.7319,
        0.08067254901,
        {
            'SiO2': 0.3823572403,
            'TiO2': 0,
            'MgO': 0.4485085519,
            'CaO': 0.05125271805,
            'Na2O': 0,
            'K2O': 0,
            'P2O5': 0,
            'Al2O3': 0.0422320932,
            'FeO': 0.07000214506,
            'FeO15': 0.005647251478,
        },
        -6.376437409,
        1.021658771,
    ),
    (
        1390.0348,
        0.08239021931,
        {
            'SiO2': 0.3360004098,
            'TiO2': 0,
            'MgO': 0.2285510278,
            'CaO': 0.1533578828,
            'Na2O': 0,
            'K2O': 0,
            'P2O5': 0,
            'Al2O3': 0.1081062166,
            'FeO': 0.1607409785,
            'FeO15': 0.01324348447,
        },
        -11.43260114,
        1.639745524,
    ),
]


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize(
    ('T', 'ratio', 'X', 'log10_fo2', 'dIW'),
    _SCHAEFER_EQ13,
    ids=['step0_2448K', 'step50_1951K', 'step90_1390K'],
)
def test_surface_fo2_reproduces_schaefer_fo2lowp_h22_on_their_melt(T, ratio, X, log10_fo2, dIW):
    """Eq 13 at 1 bar and the Hirschmann (2021) buffer reproduce Schaefer et
    al. (2024)'s fO2lowP_H22.m and IW_H21.m on the melt composition, adiabat
    temperature and Fe3+/Fe2+ of their archived 1000 km run, to 1e-6 (the
    stored temperatures are rounded to 1e-4 K, and d log fO2/dT is ~4e-3 per
    K). Guard:
    the fixed BSE composition the tracker carries misses their evolving melt
    by more than 0.3 log units late in the freeze (step 90), the composition
    term of Eq 13 that the tracker does not follow."""
    from proteus.interior_chem.redox import (
        P_1BAR_GPA,
        _compute_mole_fractions,
        _iw_buffer,
        _log10_fO2_surface,
    )

    value = _log10_fO2_surface(ratio, T, X)
    assert value == pytest.approx(log10_fo2, abs=1e-6)
    assert value - float(_iw_buffer(T, P_1BAR_GPA)) == pytest.approx(dIW, abs=1e-6)
    fixed = _log10_fO2_surface(ratio, T, _compute_mole_fractions())
    if T < 1500.0:
        assert abs(fixed - log10_fo2) > 0.3


def _overflowing_state():
    """A tracker started fully molten, with every D set to 0 so all iron stays
    in the melt: freezing to a global melt fraction of 0.06 (above
    MELT_FRACTION_MIN) leaves the melt's ~0.09 iron-oxide mass fraction in
    0.06 of the mass, 1.5 times the melt mass."""
    phi0 = np.ones(3)
    state = _init_state(phi0, _MASS, _PRES, 0.1)
    state.D_fe2_cell = np.zeros(3)
    state.D_fe3_cell = np.zeros(3)
    return state, np.full(3, 0.06)


def test_a_step_that_overfills_the_melt_with_iron_oxide_is_held(caplog):
    """Step 3d: a crystallisation step that would leave more FeO + FeO1.5 in
    the melt than the melt mass is not applied. The reservoirs, the solid
    record and phi_prev keep their values, a warning gives the mass ratio
    once per episode, and the step applies once the melt can carry its iron."""
    from proteus.interior_chem.redox import MU_FEO, MU_FEO15, _advance_or_hold

    state, phi_low = _overflowing_state()
    n2, n3, phi_prev = state.n_fe2_melt, state.n_fe3_melt, state.phi_prev.copy()
    oxide_frac = (n2 * MU_FEO + n3 * MU_FEO15) / float(np.sum(_MASS))
    assert 0.08 < oxide_frac < 0.1  # so 0.06 of the mass cannot hold it

    with caplog.at_level('WARNING'):
        _advance_or_hold(state, phi_low, _MASS)
        _advance_or_hold(state, phi_low, _MASS)
    assert (state.n_fe2_melt, state.n_fe3_melt) == (n2, n3)
    assert not np.any(state.m_solid_cell) and not np.any(state.n_fe2_solid_cell)
    np.testing.assert_array_equal(state.phi_prev, phi_prev)
    assert caplog.text.count('is not applied') == 1
    assert 'ratio 1.5' in caplog.text

    # A smaller step the melt can carry is applied and ends the episode.
    _advance_or_hold(state, np.full(3, 0.5), _MASS)
    assert state.n_fe2_melt == pytest.approx(n2, rel=1e-12)  # D = 0 keeps it
    np.testing.assert_array_equal(state.phi_prev, np.full(3, 0.5))
    assert state.iron_overflow_logged is False


@pytest.mark.physics_invariant
def test_the_same_freeze_with_compatible_iron_is_applied_and_conserves_iron():
    """Guard for Step 3d: with the mgsio3 D the same freeze to 0.06 puts most
    iron into the solid, the melt stays below its own mass of iron oxide, and
    the step applies with melt + solid iron conserved."""
    from proteus.interior_chem.redox import MU_FEO, MU_FEO15, _advance_or_hold

    state = _init_state(np.ones(3), _MASS, _PRES, 0.1)
    fe_before = state.n_fe2_melt + state.n_fe3_melt
    _advance_or_hold(state, np.full(3, 0.06), _MASS)
    oxide = state.n_fe2_melt * MU_FEO + state.n_fe3_melt * MU_FEO15
    assert 0.0 < oxide < 0.06 * float(np.sum(_MASS))
    fe_after = (
        state.n_fe2_melt
        + state.n_fe3_melt
        + float(np.sum(state.n_fe2_solid_cell + state.n_fe3_solid_cell))
    )
    assert fe_after == pytest.approx(fe_before, rel=1e-12)
    np.testing.assert_array_equal(state.phi_prev, np.full(3, 0.06))


# 'mgsio3_kd': lower-mantle temperatures inside the bridgmanite K_D fit
# (3000-6500 K), so no cell is clamped and K_D differs between the two deep cells.
_TEMP_KD = np.array([2200.0, 3600.0, 4800.0])


def _kd_expected_d_fe2(state, P_pa, T):
    """Hand-built D(Fe2+) of an infinitesimal solid from the uniform melt,
    (Mg,Fe)SiO3 basis, the solid's Fe3+ at the 'mgsio3' bridgmanite D."""
    from proteus.interior_chem.partitioning import MU_FESIO3

    M = _M_MELT
    n2, n3 = state.n_fe2_melt, state.n_fe3_melt
    n_mg = (M - n2 * MU_FESIO3 - n3 * MU_FEO15) / 0.100389
    x_l = n2 / (n2 + n_mg)
    kd = np.exp(-(-19.66e3 + P_pa * 0.53e-6) / (8.314462618 * T) - 12.04 / 8.314462618)
    x_s = kd * x_l / (1 - (1 - kd) * x_l)
    c3_s = D_FE3_BRG * n3 / M
    c2_s = x_s * (1 - c3_s * MU_FEO15) / (x_s * MU_FESIO3 + (1 - x_s) * 0.100389)
    return c2_s / (n2 / M)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_mgsio3_kd_replaces_only_the_lower_mantle_ferrous_coefficient():
    """'mgsio3_kd' at the first call: below 22 GPa the Cpx/Opx values of
    'mgsio3' stay, D(Fe3+) is the 'mgsio3' one everywhere, and the
    bridgmanite D(Fe2+) follows K_D(P, T) of Dragulet & Stixrude (2024,
    Fig. 4) for the starting melt, rebuilt here by hand."""
    state = _init_state(_PHI, _MASS, _PRES, 0.1, 'mgsio3_kd', _TEMP_KD)
    ref = _init_state(_PHI, _MASS, _PRES, 0.1, 'mgsio3')

    np.testing.assert_array_equal(state.D_fe3_cell, ref.D_fe3_cell)
    assert state.D_fe2_cell[0] == pytest.approx(D_FE2_SHALLOW, rel=1e-12)
    for i in (1, 2):
        expected = _kd_expected_d_fe2(state, _PRES[i], _TEMP_KD[i])
        assert state.D_fe2_cell[i] == pytest.approx(expected, rel=1e-6)
    # K_D falls with depth faster than it rises with T here: D(50 GPa) < D(30 GPa)
    assert state.D_fe2_cell[2] < state.D_fe2_cell[1]
    # Below the constant Schaefer Table S1 value 0.44: ~0.30 at 30 GPa, ~0.23 at 50 GPa
    assert np.all(state.D_fe2_cell[1:] < 0.75 * D_FE2_BRG)
    assert state.D_fe2_cell[2] < 0.6 * D_FE2_BRG
    assert state.kd_clamp_logged is False


def test_mgsio3_kd_without_temperatures_is_rejected_before_any_change():
    """The K_D set needs the cell temperatures: _init_state and
    _advance_or_hold raise ValueError, and the state is left as it was."""
    from proteus.interior_chem.redox import _advance_or_hold

    with pytest.raises(ValueError, match='temperatures'):
        _init_state(_PHI, _MASS, _PRES, 0.1, 'mgsio3_kd')
    state = _init_state(np.ones(3), _MASS, _PRES, 0.1, 'mgsio3_kd', _TEMP_KD)
    n2, phi_prev = state.n_fe2_melt, state.phi_prev.copy()
    with pytest.raises(ValueError, match='temperatures'):
        _advance_or_hold(state, np.full(3, 0.5), _MASS, _PRES, None, 'mgsio3_kd')
    assert state.n_fe2_melt == n2
    np.testing.assert_array_equal(state.phi_prev, phi_prev)


@pytest.mark.physics_invariant
def test_mgsio3_kd_step_conserves_iron_and_keeps_more_fe2_in_the_melt():
    """One crystallisation step to half melt: Fe2+ and Fe3+ in melt plus
    solid are conserved, Fe3+ moves exactly as under 'mgsio3', and with the
    lower K_D-based D(Fe2+) more Fe2+ stays in the melt than under 'mgsio3'."""
    from proteus.interior_chem.redox import _advance_or_hold

    phi1 = np.full(3, 0.5)
    kd = _init_state(np.ones(3), _MASS, _PRES, 0.1, 'mgsio3_kd', _TEMP_KD)
    ref = _init_state(np.ones(3), _MASS, _PRES, 0.1, 'mgsio3')
    n2_0, n3_0 = kd.n_fe2_melt, kd.n_fe3_melt
    _advance_or_hold(kd, phi1, _MASS, _PRES, _TEMP_KD, 'mgsio3_kd')
    _advance_or_hold(ref, phi1, _MASS)

    assert kd.n_fe2_melt + float(np.sum(kd.n_fe2_solid_cell)) == pytest.approx(n2_0, rel=1e-12)
    assert kd.n_fe3_melt + float(np.sum(kd.n_fe3_solid_cell)) == pytest.approx(n3_0, rel=1e-12)
    np.testing.assert_allclose(kd.n_fe3_solid_cell, ref.n_fe3_solid_cell, rtol=1e-12)
    # Shallow cell: same constant Cpx/Opx split in both sets
    assert kd.n_fe2_solid_cell[0] == pytest.approx(ref.n_fe2_solid_cell[0], rel=1e-12)
    # Deep cells: less Fe2+ in the solid (D ~ 0.2-0.3 against 0.44 gives a
    # share s D / (1 - s + s D) about 0.65-0.8 of the 'mgsio3' one at s = 0.5)
    assert np.all(kd.n_fe2_solid_cell[1:] < 0.85 * ref.n_fe2_solid_cell[1:])
    assert kd.n_fe2_melt > ref.n_fe2_melt
    # Less Fe2+ but the same Fe3+ leaves the melt, so its Fe3+/FeT falls further
    assert kd.ferric_frac < ref.ferric_frac < 0.1


@pytest.mark.physics_invariant
def test_mgsio3_path_is_unchanged_by_the_new_arguments():
    """'mgsio3' with cell pressures and temperatures passed gives bit-identical
    reservoirs to the call without them: the new arguments reach only the K_D set."""
    from proteus.interior_chem.redox import _advance_or_hold

    a = _init_state(np.ones(3), _MASS, _PRES, 0.1)
    b = _init_state(np.ones(3), _MASS, _PRES, 0.1)
    for phi in (np.full(3, 0.7), np.array([0.6, 0.3, 0.2])):
        _advance_or_hold(a, phi, _MASS)
        _advance_or_hold(b, phi, _MASS, _PRES, _TEMP_KD, 'mgsio3')
    assert (a.n_fe2_melt, a.n_fe3_melt) == (b.n_fe2_melt, b.n_fe3_melt)
    np.testing.assert_array_equal(a.D_fe2_cell, b.D_fe2_cell)
    assert a.n_fe2_melt < float(np.sum(_MASS)) * W_FET / MU_FEO  # iron did crystallise


@pytest.mark.physics_invariant
def test_step_3d_counts_ferrous_iron_as_fesio3_for_the_kd_set():
    """Step 3d with mu_fe2 = MU_FESIO3: a melt whose FeO fits in its mass but
    whose FeSiO3 does not is held under 'mgsio3_kd' and passes under the FeO
    count, the basis-dependent edge of the check."""
    from proteus.interior_chem.partitioning import MU_FESIO3
    from proteus.interior_chem.redox import _melt_iron_oxide_exceeds_melt

    state = _init_state(_PHI, _MASS, _PRES, 0.1)
    M = 1.0
    n2 = 1.05 / MU_FESIO3  # 1.05 kg as FeSiO3, 0.57 kg as FeO
    n3 = 0.1 / MU_FEO15
    assert not _melt_iron_oxide_exceeds_melt(state, n2, n3, M)
    assert _melt_iron_oxide_exceeds_melt(state, n2, n3, M, MU_FESIO3)
    assert n2 * MU_FEO + n3 * MU_FEO15 < 0.75 * M  # the FeO count is far from the edge


@pytest.mark.physics_invariant
def test_metal_step_in_the_fesio3_basis_counts_cations_from_the_current_melt():
    """Step 9b with fesio3_basis: n_sil = FeO + FeO1.5 + MgO + SiO2, where
    SiO2 is that of MgSiO3 and FeSiO3, from the current reservoirs. a_Fe
    must match activity_Fe_metal with that n_sil, and differ from the
    default count, which uses the initial FeO fraction."""
    from proteus.interior_chem.partitioning import MU_FESIO3

    state = _init_state(_PHI, _MASS, _PRES, 0.01)
    n2, n3 = state.n_fe2_melt, state.n_fe3_melt
    n_mg = (_M_MELT - n2 * MU_FESIO3 - n3 * MU_FEO15) / 0.100389
    n_sil = n2 + n3 + n_mg + (n_mg + n2)
    _metal_saturation_step(state, _TEMP, _PRES, _PHI, _MASS, fesio3_basis=True)
    a_kd = state.a_fe_cell.copy()
    expected, valid = activity_Fe_metal(
        _TEMP, n2, n3, n_sil, P_gpa=_PRES / 1e9, use_P_term=True
    )
    melt = (_PHI > 0) & valid
    np.testing.assert_allclose(a_kd[melt], expected[melt], rtol=1e-10)

    default = _init_state(_PHI, _MASS, _PRES, 0.01)
    _metal_saturation_step(default, _TEMP, _PRES, _PHI, _MASS)
    # At the starting composition the two counts differ by ~1%; a dropped
    # FeSiO3 SiO2 term (n_sil short by n2) would shift a_Fe by ~6%
    ratio = a_kd[melt] / default.a_fe_cell[melt]
    assert np.all(np.abs(ratio - 1.0) > 0.005) and np.all(np.abs(ratio - 1.0) < 0.03)


@pytest.mark.physics_invariant
def test_update_melt_redox_runs_the_kd_set_end_to_end():
    """partition_coefficients = 'mgsio3_kd' through update_melt_redox: three
    freezing steps keep Fe3+/FeT in (0, 1) and falling, and the stored deep
    D(Fe2+) rises as the melt enriches in iron (D_molar = K_D / (1 - (1 - K_D) x))."""
    config = _make_config(0.1, metal_saturation=False)
    config.planet.interior_chem.partition_coefficients = 'mgsio3_kd'
    interior = _make_interior()
    interior.temp = _TEMP_KD
    fracs, d_deep = [], []
    for F in (1.0, 0.6, 0.3):
        interior.phi = np.full(3, F)
        hf_row = {'T_magma': 2200.0}
        update_melt_redox(interior, hf_row, config)
        fracs.append(hf_row['ferric_frac_mantle'])
        d_deep.append(interior.redox_state.D_fe2_cell[2])
    assert all(0.0 < f < 1.0 for f in fracs)
    assert fracs[0] == pytest.approx(0.1, rel=1e-12)
    assert fracs[2] < fracs[1] < fracs[0]
    assert d_deep[2] > d_deep[1] > d_deep[0]
    assert d_deep[2] < D_FE2_BRG


@pytest.mark.physics_invariant
def test_kd_clamp_warning_counts_only_crystallising_cells(caplog):
    """A deep cell colder than the bridgmanite fit (2000 K < 3000 K) that forms
    no solid this step does not use up the once-per-run clamp warning; the
    first crystallising clamped cell does. The mask changes no K_D value."""
    import logging

    from proteus.interior_chem.partitioning import kd_fe_mg

    state = _init_state(_PHI, _MASS, _PRES, 0.1, 'mgsio3_kd', _TEMP_KD)
    assert state.kd_clamp_logged is False
    temp = np.array([2000.0, 2000.0, 2000.0])
    logger = 'fwl.proteus.interior_chem.redox'
    with caplog.at_level(logging.WARNING, logger=logger):
        kd_idle = _kd_cells(state, _PRES, temp, np.array([True, False, False]))
    # The shallow cell crystallises but uses the Cpx/Opx D, so it is not counted
    assert state.kd_clamp_logged is False
    assert not caplog.records
    with caplog.at_level(logging.WARNING, logger=logger):
        kd_used = _kd_cells(state, _PRES, temp, np.array([False, False, True]))
        _kd_cells(state, _PRES, temp, np.array([False, True, True]))
    assert state.kd_clamp_logged is True
    warned = [r.getMessage() for r in caplog.records if 'outside the fitted K_D' in r.message]
    assert len(warned) == 1
    assert warned[0].startswith('Melt redox (mgsio3_kd): 1 crystallising cell(s)')
    np.testing.assert_array_equal(kd_idle, kd_used)
    assert np.isnan(kd_used[0])
    # Clamped to 3000 K: K_D at 50 GPa is the 3000 K value, not the 2000 K one
    kd_3000, _ = kd_fe_mg(50.0, 3000.0)
    assert kd_used[2] == pytest.approx(float(kd_3000), rel=1e-12)


@pytest.mark.physics_invariant
def test_metal_separation_in_the_fesio3_basis_creates_no_magnesium():
    """3 FeSiO3 = 2 FeO1.5 + Fe + 3 SiO2 under 'mgsio3_kd': the metal leaves
    the melt and the 3 SiO2 stay in it, so the Mg implied by the remaining
    melt mass is unchanged. Without that mass the same melt would gain
    (3 MU_FESIO3 - 2 MU_FEO15) / MU_MGSIO3 = 2.35 mol of Mg per mole of metal."""
    from proteus.interior_chem.partitioning import MU_FESIO3, MU_MGSIO3, melt_n_mg
    from proteus.interior_chem.redox import _free_sio2_mass, _metal_mass

    state = _init_state(_ADIABAT_PHI, _MASS, _ADIABAT_P, 0.005)
    M = float(np.sum(_ADIABAT_PHI * _MASS))
    mg_before = float(melt_n_mg(M, state.n_fe2_melt, state.n_fe3_melt))

    xi = _metal_saturation_step(
        state, _ADIABAT_T, _ADIABAT_P, _ADIABAT_PHI, _MASS, fesio3_basis=True
    )

    assert xi > 0.0
    assert state.n_sio2_free_melt == pytest.approx(3.0 * xi, rel=1e-12)
    m_other = _metal_mass(state) + _free_sio2_mass(state)
    # Fe metal (55.845 g/mol) plus 3 SiO2 (60.084 g/mol), independent of the code's form
    assert _metal_mass(state) == pytest.approx(xi * 0.055845, rel=1e-4)
    assert m_other == pytest.approx(xi * (0.055845 + 3.0 * 0.060084), rel=1e-4)
    mg_after = float(melt_n_mg(M - m_other, state.n_fe2_melt, state.n_fe3_melt))
    assert mg_after == pytest.approx(mg_before, rel=1e-12)
    # The uncorrected count, the bug this guards against
    phantom = float(melt_n_mg(M, state.n_fe2_melt, state.n_fe3_melt)) - mg_before
    assert phantom == pytest.approx(xi * (3.0 * MU_FESIO3 - 2.0 * MU_FEO15) / MU_MGSIO3)
    assert phantom > 2.3 * xi

    default = _init_state(_ADIABAT_PHI, _MASS, _ADIABAT_P, 0.005)
    xi_default = _metal_saturation_step(default, _ADIABAT_T, _ADIABAT_P, _ADIABAT_PHI, _MASS)
    assert xi_default > 0.0
    assert default.n_sio2_free_melt == 0.0  # the FeO basis keeps no free SiO2


@pytest.mark.physics_invariant
def test_metal_step_counts_the_free_silica_and_the_reduced_magnesium():
    """Step 9b in the (Mg,Fe)SiO3 basis after metal has formed: n_sil adds
    the free SiO2 and takes the MgSiO3 from the melt mass less the separated
    metal and SiO2. a_Fe must match activity_Fe_metal with that count."""
    from proteus.interior_chem.partitioning import MU_FESIO3, MU_MGSIO3
    from proteus.interior_chem.redox import _free_sio2_mass, _metal_mass

    state = _init_state(_PHI, _MASS, _PRES, 0.01)
    state.n_sio2_free_melt = 0.05 * state.n_fe2_melt  # as after ~1.7% of Fe2+ reacted
    state.n_fe_metal_cell[1] = state.n_sio2_free_melt / 3.0
    n2, n3 = state.n_fe2_melt, state.n_fe3_melt
    m_other = _metal_mass(state) + _free_sio2_mass(state)
    n_mg = (_M_MELT - m_other - n2 * MU_FESIO3 - n3 * MU_FEO15) / MU_MGSIO3
    n_free = state.n_sio2_free_melt
    n_sil = n2 + n3 + 2.0 * n_mg + n2 + n_free
    _metal_saturation_step(state, _TEMP, _PRES, _PHI, _MASS, fesio3_basis=True)
    expected, valid = activity_Fe_metal(
        _TEMP, n2, n3, n_sil, P_gpa=_PRES / 1e9, use_P_term=True
    )
    melt = (_PHI > 0) & valid
    np.testing.assert_allclose(state.a_fe_cell[melt], expected[melt], rtol=1e-10)
    # Guard: the count that ignores the separated mass (n_sil larger by
    # 2 * m_other / MU_MGSIO3 - free SiO2) gives a lower a_Fe
    wrong, _ = activity_Fe_metal(
        _TEMP,
        n2,
        n3,
        n_sil + 2.0 * m_other / MU_MGSIO3 - n_free,
        P_gpa=_PRES / 1e9,
        use_P_term=True,
    )
    assert np.all(state.a_fe_cell[melt] > wrong[melt] * (1.0 + 1e-4))


def test_step_3d_counts_the_separated_mass_for_the_kd_set():
    """Step 3d with m_other: a melt whose FeSiO3 and FeO1.5 fit in its mass
    is held once the free SiO2 and the separated metal no longer do."""
    from proteus.interior_chem.partitioning import MU_FESIO3
    from proteus.interior_chem.redox import _melt_iron_oxide_exceeds_melt

    state = _init_state(_PHI, _MASS, _PRES, 0.1)
    n2, n3 = 0.8 / MU_FESIO3, 0.1 / MU_FEO15  # 0.9 kg of 1 kg
    assert not _melt_iron_oxide_exceeds_melt(state, n2, n3, 1.0, MU_FESIO3, 0.05)
    assert _melt_iron_oxide_exceeds_melt(state, n2, n3, 1.0, MU_FESIO3, 0.15)
    assert state.iron_overflow_logged is True


def test_a_state_stored_before_free_silica_resumes_with_none(tmp_path, monkeypatch):
    """A snapshot written before n_sio2_free_melt existed resumes with no free
    SiO2, the value of every run until metal forms under 'mgsio3_kd'."""
    from proteus.interior_chem import redox

    interior = _make_interior()
    _run_steps(interior, _resume_config(), range(2))
    st = interior.redox_state
    st.n_sio2_free_melt = 1.0e18
    fpath = str(tmp_path / '1_int.nc')
    _make_int_snapshot(fpath, _PHI.size)
    with monkeypatch.context() as m:
        m.delitem(redox._STATE_FLOAT, 'n_sio2_free_melt')
        assert redox.write_fO2_profile_ncdf(fpath, st)

    got = redox.read_tracker_state(fpath)
    assert got.n_sio2_free_melt == 0.0
    assert got.n_fe2_melt == st.n_fe2_melt


@pytest.mark.physics_invariant
@pytest.mark.parametrize('coefficient_set', ['mgsio3', 'bulk_BSE'])
def test_metal_leaves_the_melt_for_the_constant_d_sets(coefficient_set):
    """'mgsio3' and 'bulk_BSE': metal formed by 3 FeO = 2 FeO1.5 + Fe leaves
    the melt. The next crystallisation step spreads the iron over the melt
    left after separation, so the same solid takes a larger fraction of it;
    the metal step keeps its MgSiO3 count, since the metal took none. The
    iron oxides and the metal keep their total mass exactly."""
    from proteus.interior_chem.redox import (
        _advance_or_hold,
        _fe_into_new_solid_cells,
        _metal_mass,
    )

    phi = _ADIABAT_PHI.copy()
    state = _init_state(phi, _MASS, _ADIABAT_P, 0.005, coefficient_set)
    ox_before = state.n_fe2_melt * MU_FEO + state.n_fe3_melt * MU_FEO15
    xi = _metal_saturation_step(state, _ADIABAT_T, _ADIABAT_P, phi, _MASS)
    assert xi > 0.0
    ox_after = state.n_fe2_melt * MU_FEO + state.n_fe3_melt * MU_FEO15
    assert ox_after + _metal_mass(state) == pytest.approx(ox_before, rel=1e-13)
    assert state.n_sio2_free_melt == 0.0

    # Step 9b after separation: the non-iron count is that of the interior's melt
    n2_pre, n3_pre = state.n_fe2_melt, state.n_fe3_melt
    n_sil = 2.0 * float(np.sum(phi * _MASS)) * (1.0 - W_FET - state.w_feo15) / 0.100389
    n_sil += n2_pre + n3_pre
    _metal_saturation_step(state, _ADIABAT_T, _ADIABAT_P, phi, _MASS)
    expected, valid = activity_Fe_metal(
        _ADIABAT_T,
        n2_pre,
        n3_pre,
        n_sil,
        P_gpa=_ADIABAT_P / 1e9,
        use_P_term=True,
    )
    melt = (phi > 0) & valid
    np.testing.assert_allclose(state.a_fe_cell[melt], expected[melt], rtol=1e-10)

    # Crystallisation over the melt left after separation
    n2, n3 = state.n_fe2_melt, state.n_fe3_melt
    m_metal = _metal_mass(state)
    phi_new = phi * 0.7
    M_cell = phi * _MASS
    new_solid = _MASS * (phi - phi_new)
    M_left_cell = M_cell * (1.0 - m_metal / float(np.sum(M_cell)))
    exp2, exp3 = _fe_into_new_solid_cells(
        n2, n3, M_left_cell, new_solid, state.D_fe2_cell, state.D_fe3_cell
    )
    old2, _ = _fe_into_new_solid_cells(
        n2, n3, M_cell, new_solid, state.D_fe2_cell, state.D_fe3_cell
    )
    _advance_or_hold(state, phi_new, _MASS, coefficient_set=coefficient_set)
    np.testing.assert_allclose(state.n_fe2_solid_cell, exp2, rtol=1e-12)
    np.testing.assert_allclose(state.n_fe3_solid_cell, exp3, rtol=1e-12)
    assert state.n_fe2_melt == pytest.approx(n2 - float(np.sum(exp2)), rel=1e-12)
    # The interior's melt mass would put less Fe2+ in the solid
    assert float(np.sum(exp2)) > float(np.sum(old2)) * (1.0 + 1e-6)


# Convective delivery time of the metal step (metal_relaxation.py). The test
# mesh runs from the surface down; radii with unequal shells (0.5, 0.3, 0.2 Mm).
_RADIUS_B = np.array([6.0e6, 5.5e6, 5.2e6, 5.0e6])


def _kappa_for_tau(tau_s: float) -> np.ndarray:
    """Uniform kappa_h [m2 s-1] giving delivery time ``tau_s`` from cell 0 (top
    of the melt) to cell 1 (base): constant l = 0.25 * 1 Mm, v = kappa / l,
    tau = (0.5 + 0.3) Mm / v."""
    ell = 0.25 * 1.0e6
    return np.full(_RADIUS_B.size, 0.8e6 * ell / tau_s)


@pytest.mark.physics_invariant
def test_relaxed_metal_step_applies_one_minus_exp_of_the_equilibrium_extent():
    """With dt = tau the step forms 1 - 1/e of the metal the instantaneous
    step forms from the same supersaturated melt, and iron and oxygen are
    still conserved. A linear dt/tau would form all of it."""
    import copy

    base = _init_state(_PHI, _MASS, _PRES, 0.005)  # an order of magnitude supersaturated
    eq, relaxed = copy.deepcopy(base), copy.deepcopy(base)
    xi_eq = _metal_saturation_step(eq, _TEMP, _PRES, _PHI, _MASS)
    fe0 = relaxed.n_fe2_melt + relaxed.n_fe3_melt
    o0 = relaxed.n_fe2_melt + 1.5 * relaxed.n_fe3_melt
    xi = _metal_saturation_step(
        relaxed, _TEMP, _PRES, _PHI, _MASS, transit=lambda i: 3.0e7, dt_s=3.0e7
    )
    assert xi_eq > 0.0
    assert xi == pytest.approx((1.0 - np.exp(-1.0)) * xi_eq, rel=1e-12)
    assert xi < 0.7 * xi_eq  # linear relaxation would give xi_eq
    assert relaxed.tau_metal_s == pytest.approx(3.0e7, rel=1e-14)
    fe1 = relaxed.n_fe2_melt + relaxed.n_fe3_melt + float(np.sum(relaxed.n_fe_metal_cell))
    assert fe1 == pytest.approx(fe0, rel=1e-12)
    assert relaxed.n_fe2_melt + 1.5 * relaxed.n_fe3_melt == pytest.approx(o0, rel=1e-12)
    # 2 Fe3+ per metal Fe, from the scaled extent, not the equilibrium one
    assert relaxed.n_fe3_melt == pytest.approx(base.n_fe3_melt + 2.0 * xi, rel=1e-12)


def _two_steps(relaxation: str, kappa=None, dt=1.0):
    """Seed the tracker, then take one crystallisation step with the metal
    check; returns the hf_row of the second step and the interior."""
    config = _make_config(0.005, metal_saturation_relaxation=relaxation)
    interior = _make_interior()
    interior.radius = _RADIUS_B
    interior.eddy_diff_b = kappa
    update_melt_redox(interior, {'T_magma': 2200.0}, config, dt=dt)
    interior.phi = np.clip(_PHI - np.array([0.12, 0.07, 0.0]), 0.0, None)
    hf_row = {'T_magma': 2200.0}
    update_melt_redox(interior, hf_row, config, dt=dt)
    return hf_row, interior


@pytest.mark.physics_invariant
def test_convective_transit_slows_the_metal_step_by_the_delivery_time():
    """Through update_melt_redox: with kappa_h set for tau = dt = 1 yr the
    metal formed is 1 - 1/e of the instantaneous run's, the helpfile carries
    tau in years, and 'none' reports -1."""
    from proteus.utils.constants import secs_per_year

    row_eq, _ = _two_steps('none')
    row, _ = _two_steps('convective_transit', _kappa_for_tau(secs_per_year), dt=1.0)
    assert row_eq['n_fe_metal_step_mantle'] > 0.0
    assert row['n_fe_metal_step_mantle'] == pytest.approx(
        (1.0 - np.exp(-1.0)) * row_eq['n_fe_metal_step_mantle'], rel=1e-10
    )
    assert row['tau_metal_mantle'] == pytest.approx(1.0, rel=1e-12)
    assert row_eq['tau_metal_mantle'] == pytest.approx(-1.0, abs=0.0)


@pytest.mark.physics_invariant
def test_convective_transit_forms_no_metal_without_convection_or_time():
    """Limit inputs: kappa_h = 0 (no convection) gives an infinite delivery
    time and no metal; dt = 0 forms none either, while a fast flow
    (tau = 1e-6 dt) recovers the instantaneous result."""
    from proteus.utils.constants import secs_per_year

    row_eq, _ = _two_steps('none')
    still, _ = _two_steps('convective_transit', np.zeros(_RADIUS_B.size))
    assert still['n_fe_metal_step_mantle'] == pytest.approx(0.0, abs=0.0)
    assert still['tau_metal_mantle'] == float('inf')
    frozen, _ = _two_steps('convective_transit', _kappa_for_tau(secs_per_year), dt=0.0)
    assert frozen['n_fe_metal_step_mantle'] == pytest.approx(0.0, abs=0.0)
    fast, _ = _two_steps('convective_transit', _kappa_for_tau(1e-6 * secs_per_year))
    assert fast['n_fe_metal_step_mantle'] == pytest.approx(
        row_eq['n_fe_metal_step_mantle'], rel=1e-12
    )


def test_convective_transit_without_eddy_diffusivity_raises_before_any_change():
    """An interior without kappa_h (SPIDER, JAX Aragog) or a call without dt is
    refused before the tracker seeds or advances its state."""
    config = _make_config(0.005, metal_saturation_relaxation='convective_transit')
    interior = _make_interior()
    interior.eddy_diff_b = None
    with pytest.raises(ValueError, match='Aragog'):
        update_melt_redox(interior, {'T_magma': 2200.0}, config, dt=1.0)
    assert interior.redox_state is None
    interior.eddy_diff_b = np.ones(_RADIUS_B.size)
    with pytest.raises(ValueError, match='needs dt'):
        update_melt_redox(interior, {'T_magma': 2200.0}, config)
    assert interior.redox_state is None


def test_unknown_metal_saturation_relaxation_raises():
    """A relaxation mode the tracker does not implement is refused, not run
    as the instantaneous step."""
    config = _make_config(0.005, metal_saturation_relaxation='nucleation')
    interior = _make_interior()
    with pytest.raises(ValueError, match='metal_saturation_relaxation'):
        update_melt_redox(interior, {'T_magma': 2200.0}, config, dt=1.0)
    assert interior.redox_state is None


def test_a_calliope_without_the_sastre27_buffer_fails_the_import_with_the_floor(monkeypatch):
    """A CALLIOPE older than 26.12.5 has no sastre27 buffer: importing redox names the floor and
    the installed version instead of CALLIOPE's bare ValueError."""
    import importlib

    import calliope
    import calliope.oxygen_fugacity as fo2

    import proteus.interior_chem.redox as redox

    monkeypatch.setattr(fo2, 'FO2_MODELS', ('hirschmann', 'fischer', 'oneill'))
    monkeypatch.setattr(calliope, '__version__', '26.11.8', raising=False)
    try:
        with pytest.raises(Exception) as err:
            importlib.reload(redox)
        assert err.type is ImportError, err.value
        assert 'fwl-calliope>=26.12.5' in str(err.value) and '26.11.8' in str(err.value)
    finally:
        monkeypatch.undo()
        importlib.reload(redox)
    assert redox.IW_BUFFER == 'sastre27'
