"""Unit tests for ``proteus.outgas.trapping``.

Solid-phase volatile trapping buries volatiles into the crystallising mantle at
the effective partition coefficient ``D_eff = (1 - F_tl) * D_Z + F_tl``, moving
mass from ``{sp}_kg_liquid`` into ``{sp}_kg_solid`` while the whole-planet total
stays put. These tests exercise:

* the melt-fraction form of the crystallised mass, which is what makes the step
  robust to a structure re-solve that changes the mantle mass,
* an incompatible species at ``D_Z = 0`` still trapping through the
  interstitial-melt term alone,
* per-element closure across the three reservoirs, before and after the step,
* the melt concentration taken as the chemistry solver computed it, on the melt
  it dissolved the volatiles into,
* the start condition, so the first step with no previous row traps nothing,
* the initialisation stage, whose steps do not advance the mantle, trapping
  nothing and recording no diagnostics,
* the trapped share of the solid reservoirs surviving a chemistry solve that
  writes them as zero, and adding to condensed graphite rather than competing
  with it,
* species totals rebuilt from each fresh partition rather than restored, so
  they follow the chemistry instead of freezing,
* desiccation keeping the trapped mass and emptying the totals with nothing
  left, so the closure holds on the desiccated row,
* escape and the desiccation gate both seeing only the reachable inventory,
* the drainage integral run on an interior-solver profile, including a front
  that rests on the core-mantle boundary, and the warning every step on the
  no-drainage upper bound emits with its cause and the mass it buried,
* the front draining under the interior solver's per-node gravity, with the
  structure profile and then the surface value as fallbacks.

See ``docs/How-to/testing.md`` and ``docs/Explanations/test_framework.md``
for the test framework.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import patch

import attrs
import numpy as np
import pandas as pd
import pytest

from proteus.config._outgas import Outgas
from proteus.escape.wrapper import calc_new_elements, escapable_mass, reservoir_mass
from proteus.outgas.compaction import BRANCH_DARCY, BRANCH_GUARD, volume_to_mass_fraction
from proteus.outgas.trapping import (
    TrappingStep,
    critical_melt_fraction,
    crystallised_mass_from_phi,
    derived_total_elements,
    effective_partition,
    escapable_inventory,
    locked_solid_mass,
    remelted_fraction,
    restore_trapped_mass,
    run_trapping,
    trapped_mass,
    trapped_mass_withheld,
    withhold_trapped_mass,
)
from proteus.outgas.wrapper import check_desiccation
from proteus.utils.coupler import assert_mass_conservation
from proteus.utils.helper import eval_gas_mmw

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# Hand-built step: the melt fraction falls from 0.45 to 0.40, so dM_RM = 4e24 *
# 0.05 = 2e23 kg out of 1.8e24 kg of melt, and the dissolved masses give melt
# concentrations of exactly 1e-3 (H2O) and 2e-3 (CO2).
_M_MANTLE = 4.0e24
_PHI_PREV = 0.45
_PHI_NOW = 0.40
_DM_RM = 2.0e23
_MELT_MASS = 1.8e24


def _config(rfront_loc: float = 0.5, **overrides):
    """Config double carrying only the fields the trapping step reads.

    A SimpleNamespace rather than a MagicMock because the partition-coefficient
    lookup is a ``getattr`` with a zero default: a Mock would auto-create every
    ``D_const_*`` attribute as a Mock object and the float conversion would
    fail, hiding the very default the physics relies on. ``rfront_loc`` is the
    interior solver's rheological transition, which is also the disaggregation
    melt fraction the trapped fraction is bounded by.
    """
    outgas = SimpleNamespace(
        trap_mode='front',
        D_const_H2O=0.0017,
        mass_thresh=1e16,
    )
    for key, value in overrides.items():
        setattr(outgas, key, value)
    return SimpleNamespace(
        outgas=outgas, interior_energetics=SimpleNamespace(rfront_loc=rfront_loc)
    )


def _hf_row(**overrides) -> dict:
    """Current helpfile row at the trapping seam."""
    row = {
        'Time': 2.0e4,
        'M_mantle': _M_MANTLE,
        'Phi_global': _PHI_NOW,
        'T_pot': 1999.99,
        'H2O_kg_liquid': 1.8e21,
        'H2O_kg_atm': 0.0,
        'H2O_kg_solid': 0.0,
        'CO2_kg_liquid': 3.6e21,
        'CO2_kg_atm': 0.0,
        'CO2_kg_solid': 0.0,
        'H_kg_liquid': 2.0141e20,
        'H_kg_atm': 0.0,
        'H_kg_solid': 0.0,
        'O_kg_liquid': 4.2039e21,
        'O_kg_atm': 0.0,
        'O_kg_solid': 0.0,
        'C_kg_liquid': 9.8244e20,
        'C_kg_atm': 0.0,
        'C_kg_solid': 0.0,
    }
    # Element totals as the chemistry leaves them, so every element is carried.
    for element in ('H', 'O', 'C'):
        row[f'{element}_kg_total'] = row[f'{element}_kg_liquid']
    row.update(overrides)
    return row


def _hf_all(**overrides) -> pd.DataFrame:
    """Single previous row, which is all the step differences against."""
    prev = {'Time': 1.0e4, 'M_mantle': _M_MANTLE, 'Phi_global': _PHI_PREV, 'T_pot': 2000.0}
    prev.update(overrides)
    return pd.DataFrame([prev])


@pytest.fixture
def fixed_front():
    """Front scheme held at F_tl = 0.02, the round value the bookkeeping pins use.

    The bracket and the reservoir bookkeeping are pinned with round numbers
    here; the front that sets F_tl is tested on its own further down, on
    interior-solver profiles.
    """

    def front(*_args, **_kwargs):
        return TrappingStep(
            mode='front', dm_rm=0.0, f_tl=0.02, melt_mass=0.0, branch=BRANCH_DARCY
        )

    with patch('proteus.outgas.trapping._drainage_fraction', side_effect=front) as mocked:
        yield mocked


# Drainage profile: 41 uniform basic nodes from a core-mantle boundary at 3500 km
# to a surface at 6300 km, phase-boundary densities 4000 and 3600 kg/m3 at each.
_N_BASIC = 41
_R_CMB = 3.5e6
_R_SURF = 6.3e6
_RHO_SOLID = 4000.0
_RHO_MELT = 3600.0


def _aragog_interior(
    phi_b: np.ndarray,
    porosity: np.ndarray | None = None,
    gravity: float | np.ndarray | None = 9.8,
    rho_melt: float | np.ndarray = _RHO_MELT,
) -> SimpleNamespace:
    """Interior double carrying the basic-node profiles the drainage integral reads.

    These are the arrays the aragog interior stores from its solver output on
    every step (``phi_basic``, ``rho_basic``, ``rho_solid_b``, ``rho_melt_b``,
    ``g_b``). The mixture density follows the lever rule on ``porosity``, so the
    porosity read back from it is exactly that; it defaults to the melt
    fraction. ``gravity`` of ``None`` leaves the solver's gravity unset.
    """
    phi_b = np.asarray(phi_b, dtype=float)
    por = phi_b if porosity is None else np.asarray(porosity, dtype=float)
    rho_s = np.full(_N_BASIC, _RHO_SOLID)
    rho_l = np.broadcast_to(np.asarray(rho_melt, dtype=float), (_N_BASIC,)).copy()
    g_b = None
    if gravity is not None:
        g_b = np.broadcast_to(np.asarray(gravity, dtype=float), (_N_BASIC,)).copy()
    return SimpleNamespace(
        radius=np.linspace(_R_CMB, _R_SURF, _N_BASIC),
        phi_b=phi_b,
        rho_b=rho_s - por * (rho_s - rho_l),
        rho_solid_b=rho_s,
        rho_melt_b=rho_l,
        g_b=g_b,
    )


def _drainage_config():
    """Front trapping with the drainage integral over the resolved front.

    The interior doubles give no solid viscosity, so the matrix compacts at
    ``solid_log10visc``, 1e20 Pa s.
    """
    config = _config(
        trap_phi_min=0.01,
        trap_mush_log10visc=-1.0,
        trap_n_front_min=3,
        trap_max_front_fraction=1.0,
    )
    config.interior_energetics = SimpleNamespace(
        rfront_loc=0.5,
        grain_size=1.0e-3,
        melt_log10visc=2.0,
        solid_log10visc=20.0,
        aragog=SimpleNamespace(
            separation_buoyancy='mixture', rheology=SimpleNamespace(enabled=False)
        ),
    )
    return config


@pytest.mark.physics_invariant
def test_crystallised_mass_follows_melt_fraction_through_a_remesh():
    """dM_RM = M_mantle * [Phi(t-1) - Phi(t)]. Phi is a mass fraction and so
    intensive, which is what makes the increment survive a structure re-solve
    that changes the mantle mass: the same 5% of melt lost gives an increment
    that scales with the mantle it is measured against, with no spurious jump
    from the mesh itself."""
    dm = crystallised_mass_from_phi(_M_MANTLE, _PHI_PREV, _PHI_NOW)
    assert dm == pytest.approx(_DM_RM, rel=1e-12)
    # Factor guard: differencing the solid mass instead would need
    # M_mantle_solid, and a regression that used (1 - Phi) rather than the
    # difference would land at 2.4e24 kg, an order of magnitude out.
    assert abs(dm - _M_MANTLE * (1.0 - _PHI_NOW)) > 1.0e24
    # Scale guard: ~1e23 kg, not ~1e21 (a per-cent/fraction mix-up).
    assert 1.0e23 < dm < 1.0e24

    # A remesh that grows the mantle by 10% at the same melt fractions scales
    # the increment by the same 10% and injects nothing else.
    dm_remeshed = crystallised_mass_from_phi(1.1 * _M_MANTLE, _PHI_PREV, _PHI_NOW)
    assert dm_remeshed == pytest.approx(1.1 * _DM_RM, rel=1e-12)

    # Edge case: an unchanged melt fraction crystallises nothing, which is what
    # the prevent-warming clamp asserts when it pins Phi_global.
    still = crystallised_mass_from_phi(_M_MANTLE, _PHI_NOW, _PHI_NOW)
    assert still == pytest.approx(0.0, abs=1.0e-6)

    # Remelting is the same increment with the sign reversed, which the step
    # applies as a release from the trapped reservoir.
    back = crystallised_mass_from_phi(_M_MANTLE, _PHI_NOW, _PHI_PREV)
    assert back == pytest.approx(-_DM_RM, rel=1e-12)

    # Error contract: a non-finite or absent mantle mass yields no increment
    # rather than propagating a NaN into every trapped mass downstream.
    for bad in (float('nan'), 0.0, -1.0):
        dm_bad = crystallised_mass_from_phi(bad, _PHI_PREV, _PHI_NOW)
        assert dm_bad == pytest.approx(0.0, abs=1.0e-6)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_incompatible_species_traps_through_the_interstitial_melt_alone(validation_plot):
    """Sim, Hirschmann and Hier-Majumder (2024), JGR Planets 129, e2024JE008346,
    Eq. 6: a species at D_Z = 0 takes no place in the crystal lattice, but the
    melt buried between the crystals carries it down regardless, so it still
    traps F_tl * C_Z * dM_RM. With F_tl = 0.02, C_Z = 2e-3 and dM_RM = 2e23 kg
    that is 8e18 kg of CO2, while H2O at D_Z = 0.0017 traps 4.3332e18 kg from a
    melt half as concentrated. The bracket's analytic limits, D_Z at F_tl = 0
    and 1 at F_tl = 1, are pinned as well."""
    f_case = 0.02
    co2_case = (0.0, 2.0e-3, 3.6e21, 'CO$_2$, $D_Z$ = 0')
    h2o_case = (0.0017, 1.0e-3, 1.8e21, 'H$_2$O, $D_Z$ = 0.0017')
    carbon, carbon_capped = trapped_mass(co2_case[0], f_case, co2_case[1], _DM_RM, co2_case[2])
    assert carbon == pytest.approx(8.0e18, rel=1e-12)
    assert not carbon_capped
    # This is the whole point: a zero partition coefficient is not zero
    # trapping. A regression that short-circuited D_Z = 0 would give 0.0 here.
    assert carbon > 0.0
    # Scale guard: ~1e19 kg, not ~1e22 (melt mass mistaken for concentration).
    assert 1.0e18 < carbon < 1.0e19

    water, _ = trapped_mass(h2o_case[0], f_case, h2o_case[1], _DM_RM, h2o_case[2])
    assert water == pytest.approx(4.3332e18, rel=1e-12)
    # Weight guard: dropping the (1 - F_tl) factor lands at 4.34e18 kg.
    assert abs(water - 0.0217 * 1.0e-3 * _DM_RM) > 1.0e15

    # The bracket is bounded below by F_tl and above by 1 for any physical D_Z,
    # so at equal concentration water can only ever outrun carbon.
    assert trapped_mass(0.0017, 0.02, 2.0e-3, _DM_RM, 3.6e21)[0] > carbon
    # A remelting increment buries nothing; release is a separate path.
    assert trapped_mass(0.0017, 0.02, 1.0e-3, -_DM_RM, 1.8e21)[0] == pytest.approx(0.0, abs=0.0)

    # Edge case: the supply cap binds when a long step asks for more than the
    # melt holds, so no step buries more of a species than exists.
    capped, was_capped = trapped_mass(0.0, 0.5, 1.0e-2, _DM_RM, 1.0e18)
    assert capped == pytest.approx(1.0e18, rel=1e-12)
    assert was_capped
    assert capped < 0.5 * 1.0e-2 * _DM_RM

    # Analytic limits of the bracket: no retained melt leaves the lattice term,
    # and a fully retained melt buries the species at the melt concentration.
    assert effective_partition(0.0, 0.0017) == pytest.approx(0.0017, rel=1e-12)
    assert effective_partition(1.0, 0.0017) == pytest.approx(1.0, rel=1e-12)

    def figure():
        import matplotlib.pyplot as plt

        f_tl = np.linspace(0.0, 0.1, 41)
        fig, ax = plt.subplots(figsize=(6, 4))
        for d_z, c_z, supply, name in (co2_case, h2o_case):
            ax.plot(
                f_tl,
                [trapped_mass(d_z, f, c_z, _DM_RM, supply)[0] for f in f_tl],
                label=f'trapped_mass, {name}',
            )
            ax.plot(
                f_tl[::8],
                ((1 - f_tl[::8]) * d_z + f_tl[::8]) * c_z * _DM_RM,
                's',
                mfc='none',
                ms=9,
            )
        ax.plot(
            [f_case, f_case],
            [carbon, water],
            'o',
            zorder=3,
            label='Asserted values at $F_\\mathrm{tl}$ = 0.02',
        )
        ax.set_xlabel('Trapped melt fraction $F_\\mathrm{tl}$')
        ax.set_ylabel('Buried mass in the step [kg]')
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'outgas_trapping_interstitial_melt')

    # Error contract: an unphysical partition coefficient or trapped fraction
    # is refused rather than moving mass on it.
    with pytest.raises(ValueError, match='D_Z'):
        trapped_mass(-0.1, 0.02, 1.0e-3, _DM_RM, 1.8e21)
    with pytest.raises(ValueError, match='F_tl'):
        trapped_mass(0.0017, 1.5, 1.0e-3, _DM_RM, 1.8e21)


@pytest.mark.physics_invariant
def test_trapping_step_moves_mass_between_reservoirs_and_conserves_each_element(fixed_front):
    """The step buries 4.3332e18 kg of H2O and 8e18 kg of CO2, taking each out
    of the liquid and putting it into the solid. The whole-planet total of every
    element is untouched, so the three reservoirs still close against it."""
    row = _hf_row(M_planet=6.0e24, M_atm=0.0, M_vol_atm=0.0)
    for element in ('H', 'O', 'C'):
        row[f'{element}_kg_total'] = (
            row[f'{element}_kg_atm'] + row[f'{element}_kg_liquid'] + row[f'{element}_kg_solid']
        )
    totals_before = {e: row[f'{e}_kg_total'] for e in ('H', 'O', 'C')}

    step = run_trapping(_config(), row, _hf_all())

    assert step is not None
    assert step.trapped_kg['H2O'] == pytest.approx(4.3332e18, rel=1e-12)
    assert step.trapped_kg['CO2'] == pytest.approx(8.0e18, rel=1e-12)
    assert row['H2O_kg_solid'] == pytest.approx(4.3332e18, rel=1e-12)
    assert row['H2O_kg_liquid'] == pytest.approx(1.8e21 - 4.3332e18, rel=1e-12)
    # The same mass is recorded as trapping's own share of the solid, per
    # species and per element, which is what later solves leave alone.
    assert row['H2O_kg_trapped'] == pytest.approx(4.3332e18, rel=1e-12)
    assert row['H_kg_trapped'] == pytest.approx(row['H_kg_solid'], rel=1e-12)
    assert row['C_kg_trapped'] == pytest.approx(row['C_kg_solid'], rel=1e-12)

    # Conservation: the per-element closure the runtime invariant asserts.
    for element, total in totals_before.items():
        parts = (
            row[f'{element}_kg_atm'] + row[f'{element}_kg_liquid'] + row[f'{element}_kg_solid']
        )
        assert parts == pytest.approx(total, rel=1e-12)
        assert row[f'{element}_kg_solid'] > 0.0
    assert_mass_conservation(row, check_element_closure=True, require_atm_le_planet=False)

    # The element split carries exactly the species mass it came from.
    element_gain = sum(row[f'{e}_kg_solid'] for e in ('H', 'O', 'C'))
    assert element_gain == pytest.approx(step.total_trapped, rel=1e-9)

    # Edge case: a mantle already solid at the previous solve dissolved nothing,
    # so the step is a no-op rather than a division by zero.
    dry = _hf_row(Phi_global=0.0)
    dry_step = run_trapping(_config(), dry, _hf_all(Phi_global=0.0))
    assert dry_step.total_trapped == pytest.approx(0.0, abs=1e-30)
    assert np.isfinite(dry['H2O_kg_liquid'])


@pytest.mark.physics_invariant
def test_melt_concentration_is_the_one_the_chemistry_last_solved_for(fixed_front):
    """The dissolved masses in the row come from the previous chemistry solve,
    which spread them over the previous step's melt. Trapping uses that
    concentration as it is: dividing by the current, smaller melt would inflate
    it by Phi(t-1) / Phi(t), 12.5% on this step. A structure re-solve between
    the two solves scales the crystallised mass but not the concentration, and
    the step that freezes the last of the melt still buries its share."""
    step = run_trapping(_config(), _hf_row(), _hf_all())
    # CALLIOPE's concentration of CO2 is 3.6e21 / (4e24 * 0.45) = 2e-3, so at
    # D_Z = 0 and F_tl = 0.02 the step buries 8e18 kg.
    assert step.trapped_kg['CO2'] == pytest.approx(0.02 * 2.0e-3 * _DM_RM, rel=1e-12)
    assert step.melt_mass == pytest.approx(_MELT_MASS, rel=1e-12)
    # Discrimination guard: the current melt, 4e24 * 0.40, would give 9e18 kg.
    inflated = 0.02 * 3.6e21 / (_M_MANTLE * _PHI_NOW) * _DM_RM
    assert abs(step.trapped_kg['CO2'] - inflated) > 5.0e17

    # A re-solve grew the mantle 10% since the chemistry ran: dM_RM follows the
    # current mantle, the concentration stays the one the solver computed.
    grown = run_trapping(_config(), _hf_row(M_mantle=1.1 * _M_MANTLE), _hf_all())
    assert grown.trapped_kg['CO2'] == pytest.approx(0.02 * 2.0e-3 * 1.1 * _DM_RM, rel=1e-12)

    # Edge case: the last of the melt freezes in one step, Phi 0.45 -> 0. The
    # crystallised 1.8e24 kg held CO2 at 2e-3, and F_tl of it is buried; a
    # concentration taken on the current melt would see none and bury nothing.
    frozen = run_trapping(_config(), _hf_row(Phi_global=0.0), _hf_all())
    assert frozen.dm_rm == pytest.approx(_MELT_MASS, rel=1e-12)
    assert frozen.trapped_kg['CO2'] == pytest.approx(0.02 * 2.0e-3 * _MELT_MASS, rel=1e-12)
    assert 0.0 < frozen.trapped_kg['CO2'] < 3.6e21


def test_trapping_waits_for_a_previous_step_and_for_an_enabled_mode(fixed_front):
    """There is no dM_RM without a previous row, so the first step
    traps nothing and leaves the solid reservoir untouched. The none mode does
    the same at every step, which is the default so an existing run is
    unchanged until trapping is asked for."""
    first = _hf_row()
    assert run_trapping(_config(), first, None) is None
    assert first['H2O_kg_solid'] == pytest.approx(0.0, abs=1e-30)

    empty = _hf_row()
    assert run_trapping(_config(), empty, pd.DataFrame([])) is None
    assert empty['H2O_kg_liquid'] == pytest.approx(1.8e21, rel=1e-12)

    # Time must have advanced past zero before anything is buried.
    at_zero = _hf_row(Time=0.0)
    assert run_trapping(_config(), at_zero, _hf_all()) is None
    assert at_zero['H2O_kg_solid'] == pytest.approx(0.0, abs=1e-30)

    off = _hf_row()
    assert run_trapping(_config(trap_mode='none'), off, _hf_all()) is None
    assert off['H2O_kg_solid'] == pytest.approx(0.0, abs=1e-30)
    assert off['H2O_kg_liquid'] == pytest.approx(1.8e21, rel=1e-12)

    # A step that does run on the same inputs proves the guards above are the
    # reason nothing moved, not an inert calculation.
    live = _hf_row()
    assert run_trapping(_config(), live, _hf_all()).total_trapped > 0.0


@pytest.mark.physics_invariant
def test_the_initialisation_stage_buries_nothing_and_writes_no_diagnostics(fixed_front):
    """The initialisation iterations advance the clock but not the mantle, and
    the time is reset to zero after each, so a step flagged as one traps
    nothing and records nothing, even on inputs that would otherwise trap. The
    same inputs outside it bury [(1 - F_tl) D + F_tl] C dM_RM of water and
    record the drainage diagnostics at their front-scheme values."""
    held = _hf_row()
    assert run_trapping(_config(), held, _hf_all(), init_stage=True) is None
    assert held['H2O_kg_solid'] == pytest.approx(0.0, abs=0.0)
    assert held['H2O_kg_liquid'] == pytest.approx(1.8e21, rel=1e-12)
    assert 'trap_branch' not in held
    assert 'trap_n_front' not in held

    # Outside the initialisation stage: (0.98 * 0.0017 + 0.02) * 1e-3 * 2e23.
    live = _hf_row()
    run_trapping(_config(), live, _hf_all(), init_stage=False)
    expected = (0.98 * 0.0017 + 0.02) * 1.0e-3 * _DM_RM
    assert live['H2O_kg_solid'] == pytest.approx(expected, rel=1e-9)
    # Dropping the interstitial-melt term would bury about 12 times less.
    assert 0.98 * 0.0017 * 1.0e-3 * _DM_RM < 0.1 * expected
    assert live['H2O_kg_solid'] + live['H2O_kg_liquid'] == pytest.approx(1.8e21, rel=1e-12)
    assert live['trap_F_tl'] == pytest.approx(0.02, rel=1e-9)


@pytest.mark.physics_invariant
def test_trapped_mass_survives_a_chemistry_solve_that_rewrites_the_solid_columns():
    """CALLIOPE writes every _kg_solid field as a hard zero and atmodeller
    writes its condensed graphite there. The trapped share, recorded in
    _kg_trapped, is taken out of the solid columns for the solve and added back
    afterwards, so it survives a solve that zeroes them and adds to condensate
    instead of competing with it."""
    trapped = {'H2O': 4.3332e18, 'CO2': 8.0e18, 'H': 4.849e17, 'C': 2.1818e18}
    row = _hf_row()
    for name, mass in trapped.items():
        row[f'{name}_kg_solid'] = mass
        row[f'{name}_kg_trapped'] = mass

    with trapped_mass_withheld(row):
        # Inside the solve the backend holds only its own share of the solid.
        assert row['H2O_kg_solid'] == pytest.approx(0.0, abs=0.0)
        assert row['C_kg_solid'] == pytest.approx(0.0, abs=0.0)
        # Stand in for a solve that zeroes the species solids and condenses
        # 3e18 kg of carbon as graphite, as atmodeller writes it.
        for name in ('H2O', 'CO2', 'H'):
            row[f'{name}_kg_solid'] = 0.0
        row['C_kg_solid'] = 3.0e18

    assert row['H2O_kg_solid'] == pytest.approx(4.3332e18, rel=1e-12)
    assert row['CO2_kg_solid'] == pytest.approx(8.0e18, rel=1e-12)
    assert row['H_kg_solid'] == pytest.approx(4.849e17, rel=1e-12)
    # Condensed and trapped carbon add. Keeping the larger of the two, the
    # previous rule, would leave 3e18 kg and lose the trapped share.
    assert row['C_kg_solid'] == pytest.approx(3.0e18 + 2.1818e18, rel=1e-12)
    assert abs(row['C_kg_solid'] - 3.0e18) > 1.0e18
    # The record of what trapping owns is never touched by the solve.
    assert row['C_kg_trapped'] == pytest.approx(2.1818e18, rel=1e-12)

    # Error contract: a solve that raises still has the trapped mass put back,
    # so the row is never left carrying only the reachable inventory.
    with pytest.raises(RuntimeError, match='solver failed'):
        with trapped_mass_withheld(row):
            raise RuntimeError('solver failed')
    assert row['H2O_kg_solid'] == pytest.approx(4.3332e18, rel=1e-12)
    assert row['C_kg_solid'] == pytest.approx(5.1818e18, rel=1e-12)

    # Edge case: a row that never trapped anything leaves the backend's
    # graphite exactly as the backend wrote it, as before trapping existed.
    plain = _hf_row(C_kg_solid=3.0e18)
    with trapped_mass_withheld(plain):
        assert plain['C_kg_solid'] == pytest.approx(3.0e18, rel=1e-12)
        plain['C_kg_solid'] = 2.5e18
    assert plain['C_kg_solid'] == pytest.approx(2.5e18, rel=1e-12)


@pytest.mark.physics_invariant
def test_escape_cannot_reach_mass_locked_in_the_solid_mantle():
    """Escape debits the whole-planet total, so without the exclusion it would
    strip volatiles physically locked in the mantle. The mass it may draw on is
    the total less the solid reservoir, and the debit floors at the solid
    reservoir rather than at zero."""
    row = {f'{e}_kg_total': 0.0 for e in ('H', 'O', 'C', 'N', 'S')}
    row['H_kg_total'] = 1.0e20
    row['H_kg_solid'] = 4.0e19
    row['H_kg_trapped'] = 4.0e19
    row['H_kg_atm'] = 1.0e19

    # Sizing: the bulk reservoir sees only the reachable 6e19 kg.
    assert reservoir_mass(row, 'H', '_kg_total') == pytest.approx(6.0e19, rel=1e-12)
    assert escapable_mass(row, 'bulk') == pytest.approx(6.0e19, rel=1e-12)
    # Discrimination: the unexcluded answer is 1e20 kg, well clear of it.
    assert abs(escapable_mass(row, 'bulk') - 1.0e20) > 1.0e19
    # The atmospheric reservoir never holds solid mass, so it is untouched.
    assert reservoir_mass(row, 'H', '_kg_atm') == pytest.approx(1.0e19, rel=1e-12)
    assert escapable_mass(row, 'outgas') == pytest.approx(1.0e19, rel=1e-12)

    # Debiting: an oversized request under the default outgas reservoir cannot
    # drive the total below the locked mass.
    target = calc_new_elements(row, dt=1.0, reservoir='outgas', esc_mass=9.0e19)
    assert target['H'] == pytest.approx(4.0e19, rel=1e-12)
    assert target['H'] >= locked_solid_mass(row, 'H')
    # Without the floor the total would land at 1e19 kg, or be zeroed outright
    # by the minimum-mass threshold; neither is reachable now.
    assert abs(target['H'] - 1.0e19) > 1.0e19

    # Condensate the chemistry owns is not locked: atmodeller's graphite in
    # C_kg_solid stays within reach of escape, as it was before trapping.
    row['C_kg_total'] = 5.0e18
    row['C_kg_solid'] = 5.0e18
    assert locked_solid_mass(row, 'C') == pytest.approx(0.0, abs=0.0)
    assert reservoir_mass(row, 'C', '_kg_total') == pytest.approx(5.0e18, rel=1e-12)

    # Edge case: with nothing locked, the floor is zero and behaviour is
    # unchanged from before trapping existed.
    free = {f'{e}_kg_total': 0.0 for e in ('H', 'O', 'C', 'N', 'S')}
    free['H_kg_total'] = 1.0e20
    free['H_kg_atm'] = 1.0e20
    unlocked = calc_new_elements(free, dt=1.0, reservoir='outgas', esc_mass=9.0e19)
    assert unlocked['H'] == pytest.approx(1.0e19, rel=1e-12)
    # The whole request lands, because with nothing locked the floor is zero;
    # the same request against the locked row above stopped at 4e19 kg.
    assert unlocked['H'] < free['H_kg_total']
    assert escapable_mass(free, 'bulk') == pytest.approx(1.0e20, rel=1e-12)


def test_desiccation_ignores_the_reservoir_nothing_can_reach():
    """A planet whose atmosphere and melt have both emptied is desiccated even
    with a full solid reservoir, because trapped mass can neither escape nor
    outgas. Testing the whole-planet total instead would hold it above the
    threshold forever and the run would never terminate."""
    config = _config()
    config.outgas.mass_thresh = 1e16
    config.params = SimpleNamespace(stop=SimpleNamespace(escape=SimpleNamespace(enabled=False)))

    locked = {}
    for element in ('H', 'O', 'C', 'N', 'S', 'He', 'Ne', 'Ar', 'Kr', 'Xe'):
        locked[f'{element}_kg_total'] = 0.0
        locked[f'{element}_kg_solid'] = 0.0
    locked['H_kg_total'] = 5.0e19
    locked['H_kg_solid'] = 5.0e19
    locked['H_kg_trapped'] = 5.0e19

    assert escapable_inventory(locked, 'H') == pytest.approx(0.0, abs=1e-30)
    assert locked['H_kg_total'] > config.outgas.mass_thresh
    assert check_desiccation(config, locked)

    # The same inventory reachable rather than locked is not desiccated.
    reachable = dict(locked, H_kg_solid=0.0, H_kg_trapped=0.0, H_kg_atm=5.0e19)
    assert escapable_inventory(reachable, 'H') == pytest.approx(5.0e19, rel=1e-12)
    assert not check_desiccation(config, reachable)

    # Condensate is reachable too: a solid reservoir the chemistry owns does
    # not hold the planet in the desiccated state.
    condensed = dict(locked, H_kg_trapped=0.0)
    assert escapable_inventory(condensed, 'H') == pytest.approx(5.0e19, rel=1e-12)
    assert not check_desiccation(config, condensed)

    # Edge case: a partially locked inventory is judged on the remainder alone.
    partial = dict(locked, H_kg_total=5.0e19, H_kg_solid=4.99e19, H_kg_trapped=4.99e19)
    assert escapable_inventory(partial, 'H') == pytest.approx(1.0e17, rel=1e-9)
    assert not check_desiccation(config, partial)


@pytest.mark.physics_invariant
def test_reservoir_closure_invariant_catches_a_debit_without_its_credit(fixed_front):
    """The per-element closure is the check that would actually catch a
    trapping bug. A step that takes mass out of the liquid without crediting the
    solid breaks total == atm + liquid + solid, and the invariant refuses the
    row by name rather than letting the run drift."""
    row = _hf_row(M_planet=6.0e24, M_atm=0.0, M_vol_atm=0.0)
    for element in ('H', 'O', 'C'):
        row[f'{element}_kg_total'] = (
            row[f'{element}_kg_atm'] + row[f'{element}_kg_liquid'] + row[f'{element}_kg_solid']
        )
    run_trapping(_config(), row, _hf_all())
    assert_mass_conservation(row, check_element_closure=True, require_atm_le_planet=False)
    assert row['H_kg_solid'] > 0.0

    # Drop the credit and the closure fails, naming the element.
    broken = dict(row)
    broken['H_kg_solid'] = 0.0
    with pytest.raises(RuntimeError, match='closure failed for H'):
        assert_mass_conservation(
            broken, check_element_closure=True, require_atm_le_planet=False
        )

    # Edge case: an element the run never carried has every field at zero and
    # is skipped rather than dividing by a zero total.
    untouched = dict(row)
    untouched['N_kg_total'] = 0.0
    untouched['N_kg_liquid'] = 0.0
    assert_mass_conservation(untouched, check_element_closure=True, require_atm_le_planet=False)

    # A drift under the tolerance is admitted, so float rounding in the element
    # split does not fire the check on every physically sound step.
    nudged = dict(row)
    nudged['H_kg_liquid'] = row['H_kg_liquid'] * (1.0 + 1.0e-9)
    assert_mass_conservation(nudged, check_element_closure=True, require_atm_le_planet=False)


@pytest.mark.physics_invariant
def test_chemistry_cannot_redissolve_what_the_mantle_has_buried():
    """Every outgassing backend partitions a whole-planet inventory between melt
    and atmosphere and has no solid reservoir of its own. The trapped mass is
    withheld from the element totals for the duration of the solve, so the
    chemistry shares out only what it can reach, and the full total is put back
    afterwards; without this the reservoirs over-count by exactly the solid. A
    species total is an output of the solve, so it is rebuilt from the fresh
    partition plus the trapped share rather than restored, and it follows the
    chemistry from one solve to the next instead of freezing."""
    mmw = eval_gas_mmw('H2O')
    row = _hf_row(H_kg_total=2.0e20, H_kg_solid=4.0e19, H2O_kg_total=1.8e21)
    row.update(H_kg_trapped=4.0e19, H2O_kg_solid=3.6e20, H2O_kg_trapped=3.6e20)

    def solve(h2o_atm: float, h2o_liquid: float) -> None:
        """Stand in for the solve: split the reachable hydrogen 1:3 between
        atmosphere and melt, write the water partition, and zero the solids."""
        row['H_kg_atm'] = 0.25 * row['H_kg_total']
        row['H_kg_liquid'] = 0.75 * row['H_kg_total']
        row['H_kg_solid'] = 0.0
        row.update(H2O_kg_atm=h2o_atm, H2O_kg_liquid=h2o_liquid, H2O_kg_solid=0.0)
        row['H2O_kg_total'] = h2o_atm + h2o_liquid
        row.update(H2O_mol_atm=h2o_atm / mmw, H2O_mol_liquid=h2o_liquid / mmw)
        row.update(H2O_mol_solid=0.0, H2O_mol_total=(h2o_atm + h2o_liquid) / mmw)

    withhold_trapped_mass(row)
    # The chemistry now sees the reachable hydrogen alone.
    assert row['H_kg_total'] == pytest.approx(1.6e20, rel=1e-12)
    assert abs(row['H_kg_total'] - 2.0e20) > 1.0e19
    solve(3.6e20, 1.08e21)
    restore_trapped_mass(row)
    assert row['H_kg_total'] == pytest.approx(2.0e20, rel=1e-12)

    # Closure, per element and per species: the reachable split plus the
    # trapped solid is the whole planet, in mass and in moles.
    parts = row['H_kg_atm'] + row['H_kg_liquid'] + row['H_kg_solid']
    assert parts == pytest.approx(row['H_kg_total'], rel=1e-12)
    assert row['H2O_kg_total'] == pytest.approx(3.6e20 + 1.08e21 + 3.6e20, rel=1e-12)
    assert row['H2O_mol_solid'] == pytest.approx(3.6e20 / mmw, rel=1e-12)
    mol_parts = row['H2O_mol_atm'] + row['H2O_mol_liquid'] + row['H2O_mol_solid']
    assert row['H2O_mol_total'] == pytest.approx(mol_parts, rel=1e-12)

    # A second solve turns some water into other species, so the reachable
    # water falls to 1.2e21 kg. The species total follows it to 1.56e21 kg;
    # restoring the total saved before the solve would freeze it at 1.8e21.
    withhold_trapped_mass(row)
    solve(4.0e20, 8.0e20)
    restore_trapped_mass(row)
    assert row['H2O_kg_total'] == pytest.approx(1.56e21, rel=1e-12)
    assert abs(row['H2O_kg_total'] - 1.8e21) > 1.0e20
    assert row['H2O_kg_solid'] == pytest.approx(3.6e20, rel=1e-12)

    # Edge case: with nothing trapped every total is untouched, so a run with
    # trapping disabled hands the chemistry exactly the inventory it had.
    plain = _hf_row(H_kg_total=2.0e20, H2O_kg_total=1.8e21)
    withhold_trapped_mass(plain)
    assert plain['H_kg_total'] == pytest.approx(2.0e20, rel=1e-12)
    restore_trapped_mass(plain)
    assert plain['H2O_kg_total'] == pytest.approx(1.8e21, rel=1e-12)

    # Error contract: an element whose total is not finite is left alone rather
    # than having a NaN propagated into the chemistry input, and a non-finite
    # trapped record counts as nothing trapped.
    broken = _hf_row(H_kg_total=float('nan'), H_kg_trapped=4.0e19)
    withhold_trapped_mass(broken)
    assert np.isnan(broken['H_kg_total'])
    stale = _hf_row(H_kg_total=2.0e20, H_kg_trapped=float('nan'))
    withhold_trapped_mass(stale)
    assert stale['H_kg_total'] == pytest.approx(2.0e20, rel=1e-12)


@pytest.mark.physics_invariant
def test_the_melt_redox_source_derives_the_oxygen_total_too():
    """Under ``fO2_source = 'from_mantle_redox'`` the chemistry holds the fO2 at the offset of
    the melt redox state, so it writes the oxygen total as under ``'user_constant'``. The
    closure check skips that total: a row whose oxygen total is 10 % above its reservoirs
    passes, and the same row fails when oxygen is held to the closure."""
    redox = SimpleNamespace(
        planet=SimpleNamespace(fO2_source='from_mantle_redox'),
        outgas=SimpleNamespace(module='calliope'),
    )
    assert derived_total_elements(redox) == ('O',)
    row = _hf_row(M_planet=6.0e24, M_atm=0.0, M_vol_atm=0.0)
    row['O_kg_total'] = 1.1 * row['O_kg_liquid']
    kw = dict(check_element_closure=True, require_atm_le_planet=False)
    assert_mass_conservation(row, derived_elements=derived_total_elements(redox), **kw)
    with pytest.raises(RuntimeError, match='closure failed for O'):
        assert_mass_conservation(row, **kw)


@pytest.mark.parametrize('module', ['calliope', 'atmodeller', 'dummy'])
@pytest.mark.parametrize('source', ['user_constant', 'from_mantle_redox', 'from_O_budget'])
def test_the_closure_skips_oxygen_where_the_chemistry_derives_it_or_the_dummy_ties_it_to_no_budget(
    module, source
):
    """The closure check skips the oxygen total where CALLIOPE or atmodeller derive it under a
    held buffer offset, and for the dummy outgassing, whose oxygen reservoirs are the
    stoichiometric O of its species and are not tied to the total. The accretion and structure
    rule ``outgassing_derives_o_kg_total`` stays false for the dummy."""
    from proteus.outgas.wrapper import outgassing_derives_o_kg_total

    cfg = SimpleNamespace(
        planet=SimpleNamespace(fO2_source=source), outgas=SimpleNamespace(module=module)
    )
    derives = module != 'dummy' and source != 'from_O_budget'
    assert outgassing_derives_o_kg_total(cfg) is derives
    assert derived_total_elements(cfg) == (('O',) if derives or module == 'dummy' else ())


@pytest.mark.physics_invariant
@pytest.mark.parametrize('source', ['user_constant', 'from_mantle_redox'])
def test_the_dummy_oxygen_reservoirs_pass_the_closure_with_a_user_oxygen_budget(source):
    """The dummy outgassing builds its O reservoirs from the O of H2O, CO2 and SO2 and keeps
    a user O budget as given, so the two differ by construction; the closure passes on its real
    output. A leak in another element still stops it, so the check stays on."""
    from unittest.mock import MagicMock

    from proteus.outgas.dummy import calc_surface_pressures_dummy
    from proteus.utils.constants import element_list, vol_gas_list

    row = {'T_magma': 3000.0, 'Phi_global': 0.5, 'gravity': 9.81, 'R_int': 6.371e6}
    row.update({f'{e}_kg_total': 0.0 for e in element_list})
    row.update(H_kg_total=1e20, C_kg_total=1e19, N_kg_total=1e18, S_kg_total=1e17)
    row['O_kg_total'] = 1e18  # user budget, far below the stoichiometric O of the species
    calc_surface_pressures_dummy({'output': '/tmp/test'}, MagicMock(), row, initial=False)
    o_reservoirs = row['O_kg_atm'] + row['O_kg_liquid']
    assert row['O_kg_total'] == 1e18 and o_reservoirs > 100 * row['O_kg_total']

    cfg = SimpleNamespace(
        planet=SimpleNamespace(fO2_source=source), outgas=SimpleNamespace(module='dummy')
    )
    row.update(
        M_planet=6.0e24, M_atm=0.0, M_vol_atm=sum(row[f'{g}_kg_atm'] for g in vol_gas_list)
    )
    kw = dict(check_element_closure=True, require_atm_le_planet=False)
    assert_mass_conservation(row, derived_elements=derived_total_elements(cfg), **kw)
    row['H_kg_liquid'] *= 1.1
    with pytest.raises(RuntimeError, match='closure failed for H'):
        assert_mass_conservation(row, derived_elements=derived_total_elements(cfg), **kw)


def test_the_oxygen_total_is_the_whole_planets_under_either_fo2_source():
    """Holding the oxygen fugacity at a fixed buffer offset requires the
    chemistry to move oxygen, so under ``fO2_source = 'user_constant'`` it
    writes the oxygen total itself, as its atmosphere plus melt. Trapping
    treats that total like any other: the trapped oxygen is withheld before
    the solve and added to what the solve writes, so ``O_kg_total`` is the
    whole planet's oxygen and escape and desiccation, which subtract the
    trapped share, see exactly the chemistry's oxygen. Under
    ``'from_O_budget'`` the budget is withheld and restored the same way."""
    calliope = SimpleNamespace(module='calliope')
    buffered = SimpleNamespace(
        planet=SimpleNamespace(fO2_source='user_constant'), outgas=calliope
    )
    budgeted = SimpleNamespace(
        planet=SimpleNamespace(fO2_source='from_O_budget'), outgas=calliope
    )
    assert derived_total_elements(buffered) == ('O',)
    assert derived_total_elements(budgeted) == ()
    # Only oxygen is ever chemistry-owned; hydrogen and carbon are escape-owned
    # in both modes, so a regression widening this would be caught here.
    assert 'H' not in derived_total_elements(buffered)
    assert 'C' not in derived_total_elements(buffered)

    row = _hf_row(H_kg_total=2.0e20, H_kg_solid=4.0e19, O_kg_total=1.6e21, O_kg_solid=3.2e20)
    row.update(H_kg_trapped=4.0e19, O_kg_trapped=3.2e20)
    withhold_trapped_mass(row)
    # The chemistry sees the reachable hydrogen and oxygen alone.
    assert row['H_kg_total'] == pytest.approx(1.6e20, rel=1e-12)
    assert row['O_kg_total'] == pytest.approx(1.28e21, rel=1e-12)
    assert row['O_kg_solid'] == pytest.approx(0.0, abs=0.0)
    # Stand in for a buffered solve, which writes its own oxygen split and
    # total from the fugacity constraint, here 1.3e21 kg.
    row.update(O_kg_atm=3.0e20, O_kg_liquid=1.0e21, O_kg_total=1.3e21)
    restore_trapped_mass(row)
    # The total is the solve's oxygen plus the trapped oxygen, and closes.
    assert row['O_kg_total'] == pytest.approx(1.3e21 + 3.2e20, rel=1e-12)
    parts = row['O_kg_atm'] + row['O_kg_liquid'] + row['O_kg_solid']
    assert parts == pytest.approx(row['O_kg_total'], rel=1e-12)
    # Discrimination: a total left at the solve's value would leave out the
    # trapped oxygen, and escape would subtract it a second time.
    assert abs(row['O_kg_total'] - 1.3e21) > 1.0e20
    assert escapable_inventory(row, 'O') == pytest.approx(1.3e21, rel=1e-12)
    assert row['H_kg_total'] == pytest.approx(2.0e20, rel=1e-12)

    # Edge case: a solve that writes no oxygen total leaves it where it was.
    idle = _hf_row(O_kg_total=1.6e21, O_kg_solid=3.2e20, O_kg_trapped=3.2e20)
    withhold_trapped_mass(idle)
    restore_trapped_mass(idle)
    assert idle['O_kg_total'] == pytest.approx(1.6e21, rel=1e-12)

    # With the budget authoritative, oxygen is withheld like everything else.
    row2 = _hf_row(O_kg_total=1.6e21, O_kg_solid=3.2e20, O_kg_trapped=3.2e20)
    withhold_trapped_mass(row2)
    assert row2['O_kg_total'] == pytest.approx(1.28e21, rel=1e-12)
    # Discrimination: the unwithheld total is 1.6e21, well clear of 1.28e21.
    assert abs(row2['O_kg_total'] - 1.6e21) > 1.0e20
    restore_trapped_mass(row2)
    assert row2['O_kg_total'] == pytest.approx(1.6e21, rel=1e-12)

    # The closure invariant skips a chemistry-owned total and still enforces
    # every other element, which is what keeps the check live where it applies.
    broken = _hf_row(M_planet=6.0e24, M_atm=0.0, M_vol_atm=0.0)
    broken['O_kg_total'] = 1.0e21
    broken['O_kg_atm'] = 0.0
    broken['O_kg_liquid'] = 0.0
    broken['O_kg_solid'] = 3.0e20  # deliberately does not close
    for element in ('H', 'C'):
        broken[f'{element}_kg_total'] = (
            broken[f'{element}_kg_atm'] + broken[f'{element}_kg_liquid']
        )
    assert_mass_conservation(
        broken, check_element_closure=True, require_atm_le_planet=False, derived_elements=('O',)
    )
    with pytest.raises(RuntimeError, match='closure failed for O'):
        assert_mass_conservation(
            broken, check_element_closure=True, require_atm_le_planet=False
        )


def _closure_row(parts_over_total: float) -> dict:
    """Row whose sulfur reservoirs miss the carried total by a given fraction.

    Sulfur carries no trapped mass here, so any mismatch is the chemistry
    solver's residual rather than a trapping debit.
    """
    total = 8.729082e20
    row = _hf_row(M_planet=6.0e24, M_atm=0.0, M_vol_atm=0.0)
    for element in ('H', 'O', 'C'):
        row[f'{element}_kg_total'] = (
            row[f'{element}_kg_atm'] + row[f'{element}_kg_liquid'] + row[f'{element}_kg_solid']
        )
    row['S_kg_total'] = total
    row['S_kg_solid'] = 0.0
    row['S_kg_liquid'] = 8.590e17
    row['S_kg_atm'] = total * parts_over_total - row['S_kg_liquid']
    return row


def test_reservoir_closure_is_held_to_the_chemistry_solvers_own_tolerance():
    """The atmospheric and liquid reservoirs are outputs of a nonlinear
    chemistry solve that converges to ``solver_rtol``, while the total is carried
    forward by the escape chain, so they can agree no more tightly than the
    solver does. The three mismatches below are the ones a real coupled run
    produced: a trapping-free run at 1.49e-6, the same run with trapping at
    2.49e-5, and a genuine oxygen debit fault at 3.27e-4. Held to the solver's
    1e-4 the first two pass and the fault is still refused."""
    solver_rtol = 1.0e-4

    # A healthy run with trapping disabled, which the bare 1e-6 wrongly refused.
    healthy = _closure_row(1.0 - 1.49e-6)
    with pytest.raises(RuntimeError, match='closure failed for S'):
        assert_mass_conservation(
            healthy, check_element_closure=True, require_atm_le_planet=False
        )
    assert_mass_conservation(
        healthy,
        check_element_closure=True,
        require_atm_le_planet=False,
        closure_rtol=solver_rtol,
    )

    # The same configuration with trapping on, still inside the solver's reach.
    trapped = _closure_row(1.0 + 2.49e-5)
    assert_mass_conservation(
        trapped,
        check_element_closure=True,
        require_atm_le_planet=False,
        closure_rtol=solver_rtol,
    )

    # Discrimination: a real bookkeeping fault three times the solver tolerance
    # is still caught, which is what keeps the relaxation from blinding the check.
    fault = _closure_row(1.0 + 3.27e-4)
    with pytest.raises(RuntimeError, match='closure failed for S'):
        assert_mass_conservation(
            fault,
            check_element_closure=True,
            require_atm_le_planet=False,
            closure_rtol=solver_rtol,
        )

    # The solver tolerance only ever loosens the closure: a tighter value leaves
    # atol_frac in charge, so the healthy row is refused exactly as before.
    with pytest.raises(RuntimeError, match='closure failed for S'):
        assert_mass_conservation(
            healthy,
            check_element_closure=True,
            require_atm_le_planet=False,
            closure_rtol=1.0e-9,
        )

    # The species-sum invariant keeps its own atol_frac: a stale M_vol_atm is
    # refused however loose the closure tolerance is.
    stale = _closure_row(1.0)
    stale['M_vol_atm'] = 1.0e20
    stale['H2O_kg_atm'] = 5.0e19
    with pytest.raises(RuntimeError, match='M_vol_atm bookkeeping'):
        assert_mass_conservation(
            stale, check_element_closure=True, require_atm_le_planet=False, closure_rtol=1.0e-1
        )


@pytest.mark.physics_invariant
def test_an_element_the_run_does_not_carry_is_neither_buried_nor_checked(fixed_front):
    """With a nitrogen budget of zero the chemistry can still leave dust-level
    nitrogen in the melt. Burying it would make a positive total out of mass
    the planet never held, and the closure check would then stop the run on
    a hundredth of a kilogram. Such a species is not buried, and the closure
    admits a mismatch of up to 1 kg, the dust, while still refusing any break
    above that, however small the element's total."""
    # 6.7e-2 kg of N2 and 1e-2 kg of NH3 in the melt, N_kg_total = 0.
    row = _hf_row(N2_kg_liquid=6.7e-2, NH3_kg_liquid=1.0e-2, N_kg_liquid=7.5e-2)
    row.update(N_kg_total=0.0, N_kg_atm=0.0, N_kg_solid=0.0)
    run_trapping(_config(), row, _hf_all())
    for name in ('N2', 'NH3', 'N'):
        assert row.get(f'{name}_kg_trapped', 0.0) == pytest.approx(0.0, abs=0.0)
    assert row['N2_kg_liquid'] == pytest.approx(6.7e-2, rel=1e-12)
    # NH3 carries hydrogen too, but one absent element is enough to skip it.
    assert row['NH3_kg_liquid'] == pytest.approx(1.0e-2, rel=1e-12)
    # Discrimination: water, whose elements are carried, is still buried.
    assert row['H2O_kg_trapped'] == pytest.approx(
        (0.98 * 0.0017 + 0.02) * 1.0e-3 * _DM_RM, rel=1e-12
    )

    # The row an Earth run with He and Ar stopped on: dust total, dust parts.
    dust = _closure_row(1.0)
    dust.update(N_kg_total=5.3e-5, N_kg_liquid=6.7e-2, N_kg_atm=0.0, N_kg_solid=0.0)
    assert_mass_conservation(dust, check_element_closure=True, require_atm_le_planet=False)
    # Error contract: with no absolute tolerance the same row is refused.
    with pytest.raises(RuntimeError, match='closure failed for N'):
        assert_mass_conservation(
            dust, check_element_closure=True, require_atm_le_planet=False, closure_atol_kg=0.0
        )
    # Edge cases: 2 kg on a dust total, 1e15 kg on 5e14 kg (below a mass_thresh
    # of 1e16 kg) and 10% of a planetary total are each refused.
    for total, liquid in ((5.3e-5, 2.0), (5.0e14, 1.5e15), (1.0e20, 1.1e20)):
        real = _closure_row(1.0)
        real.update(N_kg_total=total, N_kg_liquid=liquid, N_kg_atm=0.0, N_kg_solid=0.0)
        with pytest.raises(RuntimeError, match='closure failed for N'):
            assert_mass_conservation(
                real, check_element_closure=True, require_atm_le_planet=False
            )


def _reservoir_sums(hf_row: dict) -> dict[str, float]:
    """Per-element mass summed over the three reservoirs [kg]."""
    return {
        e: sum(hf_row[f'{e}_kg_{r}'] for r in ('atm', 'liquid', 'solid'))
        for e in ('H', 'O', 'C')
    }


@pytest.mark.physics_invariant
def test_a_front_resting_on_the_core_mantle_boundary_is_drained_not_bounded(caplog):
    """A mantle crystallising from the bottom up is still porous at its lowest
    node, which on the basic mesh is the core-mantle boundary itself, so its
    front rests on that boundary. The step integrates the drainage over that
    front instead of taking the no-drainage upper bound, measures the front
    from the boundary, and conserves every element it moves from the melt into
    the solid."""
    # Melt fraction 0.30 at the boundary rising to 1 at the surface: the front spans
    # nodes 0 to 11 and crosses 0.5 at 11.43 spacings of 70 km, 800 km up.
    phi_b = np.linspace(0.30, 1.0, _N_BASIC)
    # The solid mantle grows by the 2e23 kg crystallised over the 1e4 yr step.
    hf_row = _hf_row(M_mantle_solid=2.4e24, gravity=9.8)
    before = _reservoir_sums(hf_row)
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.trapping'):
        step = run_trapping(
            _drainage_config(),
            hf_row,
            _hf_all(M_mantle_solid=2.2e24),
            _aragog_interior(phi_b),
        )

    # Percolation-limited: the matrix closes in about 1 kyr, the melt needs
    # about 40 kyr to percolate out of an 800 km front.
    assert step.branch == BRANCH_DARCY
    assert step.tau_d > 10.0 * step.tau_s
    assert step.guard_reason == ''
    assert step.n_front == 12
    assert not any('could not be integrated' in rec.getMessage() for rec in caplog.records)

    # Thickness from the boundary at 3500 km to the interpolated crossing.
    dr = (_R_SURF - _R_CMB) / (_N_BASIC - 1)
    thickness = dr * 0.2 * 40.0 / 0.7
    assert step.l_front == pytest.approx(thickness, rel=1e-9)
    assert thickness == pytest.approx(8.0e5, rel=1e-12)
    # v_f dt / L with the new solid spread over the boundary sphere; the time
    # step cancels, leaving dM / (4 pi r_cmb^2 rho_s L).
    courant = 2.0e23 / (4.0 * np.pi * _R_CMB**2 * _RHO_SOLID * thickness)
    assert step.front_courant == pytest.approx(courant, rel=1e-9)
    assert 0.3 < step.front_courant < 0.5
    # The residence time is the step length over the Courant number [yr].
    assert step.t_res == pytest.approx(1.0e4 / courant, rel=1e-9)

    # The drained fraction is positive and well below the no-drainage bound
    # taken from the entry porosity, 0.471 as a mass fraction.
    bound = volume_to_mass_fraction(phi_b[11], _RHO_MELT, _RHO_SOLID)
    assert 0.0 < step.f_tl < 0.9 * bound

    # Conservation: each element only moved between reservoirs, and the water
    # buried is the effective partition coefficient of the drained F_tl.
    after = _reservoir_sums(hf_row)
    for element, total in before.items():
        assert after[element] == pytest.approx(total, rel=1e-12)
    h2o = ((1.0 - step.f_tl) * 0.0017 + step.f_tl) * 1.0e-3 * _DM_RM
    assert hf_row['H2O_kg_solid'] == pytest.approx(h2o, rel=1e-12)


@pytest.mark.physics_invariant
def test_the_drained_fraction_follows_the_front_speed_not_the_step_length():
    """The residence time t_res = L / v_f is set by how fast the front moves,
    so the same front crossed at the same speed drains the same F_tl however
    long the step: a step five times longer that crystallises five times the
    mass advances the front beyond its own thickness and is still integrated,
    not sent to the no-drainage bound."""
    phi_b = np.linspace(0.30, 1.0, _N_BASIC)
    short = run_trapping(
        _drainage_config(),
        _hf_row(M_mantle_solid=2.4e24, gravity=9.8),
        _hf_all(M_mantle_solid=2.2e24),
        _aragog_interior(phi_b),
    )
    # Phi 0.65 -> 0.40 over 5e4 yr: dM_RM = 1e24 kg, the same front speed.
    long_row = _hf_row(Time=6.0e4, M_mantle_solid=2.4e24, gravity=9.8)
    long = run_trapping(
        _drainage_config(),
        long_row,
        _hf_all(Phi_global=0.65, M_mantle_solid=1.4e24),
        _aragog_interior(phi_b),
    )
    assert long.dm_rm == pytest.approx(5.0 * short.dm_rm, rel=1e-12)
    assert long.v_front == pytest.approx(short.v_front, rel=1e-12)
    assert long.front_courant == pytest.approx(5.0 * short.front_courant, rel=1e-12)
    assert long.front_courant > 1.0
    assert long.branch == short.branch == BRANCH_DARCY
    assert long.t_res == pytest.approx(short.t_res, rel=1e-12)
    assert long.f_tl == pytest.approx(short.f_tl, rel=1e-12)
    # Discrimination: the no-drainage bound a step-length guard would take here
    # is 0.471, some 0.13 above the drained fraction of 0.340.
    bound = volume_to_mass_fraction(phi_b[11], _RHO_MELT, _RHO_SOLID)
    assert bound - long.f_tl > 0.1
    # Edge case: a step of zero length has no front speed and takes the bound.
    stalled = _hf_row(Time=1.0e4, M_mantle_solid=2.4e24, gravity=9.8)
    zero = run_trapping(
        _drainage_config(),
        stalled,
        _hf_all(Time=1.0e4, M_mantle_solid=2.2e24),
        _aragog_interior(phi_b),
    )
    assert zero.branch == BRANCH_GUARD
    assert zero.f_tl == pytest.approx(bound, rel=1e-12)


@pytest.mark.physics_invariant
def test_every_step_on_the_upper_bound_reports_its_cause_and_the_mass_it_buried(caplog):
    """A front the drainage integral cannot handle falls back to the
    no-drainage upper bound, which buries far more than drainage would. Every
    such step logs a warning naming the cause and the mass buried, the bound
    itself is the entry porosity converted to a mass fraction and capped at the
    critical melt fraction rfront_loc, and a step on which nothing crystallised
    moves nothing and reports no guard."""
    # A second porous layer near the surface splits the mush in two.
    phi_b = np.linspace(0.30, 1.0, _N_BASIC)
    phi_b[30:33] = 0.45
    interior = _aragog_interior(phi_b)
    hf_row = _hf_row(M_mantle_solid=2.4e24, gravity=9.8)
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.trapping'):
        step = run_trapping(
            _drainage_config(), hf_row, _hf_all(M_mantle_solid=2.2e24), interior
        )

    assert step.branch == BRANCH_GUARD
    assert step.guard_reason == 'the mush is split into 2 separate layers'
    assert hf_row['trap_branch'] == pytest.approx(float(BRANCH_GUARD), rel=1e-12)
    bound = volume_to_mass_fraction(phi_b[11], _RHO_MELT, _RHO_SOLID)
    assert step.f_tl == pytest.approx(bound, rel=1e-12)
    # At F_tl = 0.471 the water buried is 278 times the lattice-only term.
    lattice_only = 0.0017 * 1.0e-3 * _DM_RM
    h2o = ((1.0 - bound) * 0.0017 + bound) * 1.0e-3 * _DM_RM
    assert hf_row['H2O_kg_solid'] == pytest.approx(h2o, rel=1e-12)
    assert 250.0 < hf_row['H2O_kg_solid'] / lattice_only < 300.0
    guard_logs = [
        r.getMessage() for r in caplog.records if 'could not be integrated' in r.getMessage()
    ]
    assert len(guard_logs) == 1
    assert 'split into 2 separate layers' in guard_logs[0]
    assert f'{step.total_trapped:.3e} kg' in guard_logs[0]

    # The bound never exceeds the critical melt fraction: densities implying
    # porosity 0.6 at the top node (mass fraction 0.574) claim more melt than the
    # framework locks at the solver's transition, so rfront_loc = 0.5 holds.
    porous = phi_b.copy()
    porous[11] = 0.6
    capped = run_trapping(
        _drainage_config(),
        _hf_row(M_mantle_solid=2.4e24, gravity=9.8),
        _hf_all(M_mantle_solid=2.2e24),
        _aragog_interior(phi_b, porosity=porous),
    )
    assert capped.branch == BRANCH_GUARD
    assert capped.f_tl == pytest.approx(0.5, rel=1e-12)
    assert abs(capped.f_tl - volume_to_mass_fraction(0.6, _RHO_MELT, _RHO_SOLID)) > 0.05

    # Edge case: nothing crystallised over the step. Nothing moves, the front
    # is not evaluated, and no guard is reported for a step with no flux.
    caplog.clear()
    stalled = _hf_row(Phi_global=_PHI_PREV, M_mantle_solid=2.2e24, gravity=9.8)
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.trapping'):
        idle = run_trapping(
            _drainage_config(), stalled, _hf_all(M_mantle_solid=2.2e24), interior
        )
    assert idle.branch != BRANCH_GUARD
    assert idle.total_trapped == pytest.approx(0.0, abs=1e-30)
    assert stalled['H2O_kg_solid'] == pytest.approx(0.0, abs=1e-30)
    assert not any('could not be integrated' in r.getMessage() for r in caplog.records)


def test_the_disaggregation_fraction_is_the_solver_transition_and_nothing_else():
    """phi_c is interior_energetics.rfront_loc, so the rheology, the reported
    front and every trapping bound share one number. The outgassing section
    carries no melt-fraction threshold of its own, and a configuration without
    the interior value fails loudly instead of falling back to the paper's
    0.3."""
    names = [f.name for f in attrs.fields(Outgas)]
    assert 'trap_mode' in names
    assert not [n for n in names if 'phi_c' in n or 'rfront' in n or 'disaggregat' in n]
    # The accessor follows the configured transition, including values away
    # from both the default 0.5 and the paper's 0.3; 0.05 is the low edge a
    # run might use near full crystallisation.
    for rfront_loc in (0.5, 0.42, 0.05):
        assert critical_melt_fraction(_config(rfront_loc=rfront_loc)) == pytest.approx(
            rfront_loc, rel=1e-12
        )
    # Error contract: no silent default when the interior section is absent.
    with pytest.raises(AttributeError):
        critical_melt_fraction(SimpleNamespace(outgas=SimpleNamespace()))


@pytest.mark.physics_invariant
def test_the_front_drains_under_the_interior_solvers_per_node_gravity(caplog):
    """Both drainage timescales scale as 1/g, and a front near the core-mantle
    boundary sits where gravity is well above its surface value. The front
    drains under the interior solver's basic-node gravity ``g_b`` averaged over
    the front nodes, and only without a usable one under the surface gravity,
    with a warning."""
    phi_b = np.linspace(0.30, 1.0, _N_BASIC)  # front on nodes 0 to 11

    def matrix_time(interior, surface_g=8.0):
        step = run_trapping(
            _drainage_config(),
            _hf_row(M_mantle_solid=2.4e24, gravity=surface_g),
            _hf_all(M_mantle_solid=2.2e24),
            interior,
        )
        return step

    # tau_s = mu_s / (drho g L) [yr] with mu_s = 1e20 Pa s, drho = 400 kg/m3 and
    # the 800 km front of this profile.
    length = 8.0e5

    def expected_tau_s(g):
        return 1.0e20 / (400.0 * g * length) / 3.15576e7

    # The solver's own profile, 12 m/s2 at the base falling to 8 at the surface:
    # the front mean over nodes 0 to 11 is 12 - 4 * 5.5 / 40 = 11.45 m/s2.
    solver_g = np.linspace(12.0, 8.0, _N_BASIC)
    g_front = 12.0 - 4.0 * 5.5 / 40.0
    deep = matrix_time(_aragog_interior(phi_b, gravity=solver_g))
    assert deep.branch == BRANCH_DARCY
    assert deep.tau_s == pytest.approx(expected_tau_s(g_front), rel=1e-9)
    # Discrimination guard: the surface value would make tau_s 43% longer.
    assert deep.tau_s < 0.75 * expected_tau_s(8.0)

    # Invariant: both timescales scale as 1/g at a fixed front, so the uniform
    # 9.8 m/s2 run and the deep one agree on tau * g for each.
    uniform = matrix_time(_aragog_interior(phi_b, gravity=9.8), surface_g=9.8)
    assert uniform.tau_s * 9.8 == pytest.approx(deep.tau_s * g_front, rel=1e-9)
    assert uniform.tau_d * 9.8 == pytest.approx(deep.tau_d * g_front, rel=1e-9)

    # Edge case and error contract: an absent profile, a corrupt one and one
    # with a non-positive node each leave the surface gravity to stand in, loudly.
    corrupt = np.full(_N_BASIC, np.nan)
    for values in (None, corrupt, np.linspace(12.0, -1.0, _N_BASIC)):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.trapping'):
            bare = matrix_time(_aragog_interior(phi_b, gravity=values))
        assert bare.tau_s == pytest.approx(expected_tau_s(8.0), rel=1e-9)
        assert any('no usable basic-node gravity' in r.getMessage() for r in caplog.records)


@pytest.mark.physics_invariant
def test_the_front_drains_under_the_solvers_separation_buoyancy():
    """The drainage takes interior_energetics.aragog.separation_buoyancy, the law of the
    solver's own separation velocity. This front tops at a porosity of 0.4925, in the
    Rumpf-Gupte regime, and is percolation-limited, so its percolation time under
    'mixture' is longer by the mobility ratio, 1 / (1 - phi) = 1.97, and it holds more melt."""
    from aragog.eos import mobility_function

    phi_b = np.linspace(0.30, 1.0, _N_BASIC)  # front on nodes 0 to 11
    steps = {}
    for buoyancy in ('mixture', 'solid'):
        config = _drainage_config()
        config.interior_energetics.aragog.separation_buoyancy = buoyancy
        steps[buoyancy] = run_trapping(
            config,
            _hf_row(M_mantle_solid=2.4e24, gravity=9.8),
            _hf_all(M_mantle_solid=2.2e24),
            _aragog_interior(phi_b),
        )
    mixture, solid = steps['mixture'], steps['solid']
    assert mixture.branch == solid.branch == BRANCH_DARCY
    phi_top = phi_b[11]
    ratio = mobility_function(phi_top, 1.0e-3, 'solid') / mobility_function(
        phi_top, 1.0e-3, 'mixture'
    )
    assert mixture.tau_d / solid.tau_d == pytest.approx(ratio, rel=1e-9)
    # The Stokes tanh weight at the front top adds 1.07e-4 to the Rumpf-Gupte mobility.
    assert ratio == pytest.approx(1.0 / (1.0 - phi_top), rel=2e-4)
    assert solid.f_tl < mixture.f_tl
    # The matrix time and the front geometry do not depend on the buoyancy.
    assert mixture.tau_s == solid.tau_s
    assert mixture.l_front == solid.l_front


def _shallow_dense_melt(pressure: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Phase-boundary densities with the melt the denser phase below 5 GPa [kg m-3].

    The shallow phase-boundary tables of the Earth-analogue run read that way
    (3084 kg/m3 solid against 3456 kg/m3 melt at 1.9 GPa); deeper, the melt is
    the lighter phase, at the end-member densities of the other doubles.
    """
    shallow = np.asarray(pressure, dtype=float) < 5.0e9
    return np.where(shallow, 3084.0, _RHO_SOLID), np.where(shallow, 3456.0, _RHO_MELT)


@pytest.mark.physics_invariant
def test_a_mush_reaching_the_dense_shallow_mantle_takes_the_no_drainage_bound(caplog):
    """Once no node is above the transition, the mush runs to the surface,
    where the shallow tables make its melt denser than the solid. The front
    must include those porous nodes and take the guard branch at the entry
    porosity of the top node, rather than stop at the last node with lighter
    melt and integrate the drainage of a front cut short there."""
    phi = np.linspace(0.02, 0.45, _N_BASIC)
    pres = np.linspace(1.3e11, 1.0e5, _N_BASIC)
    rho_s, rho_l = _shallow_dense_melt(pres)
    rho = 1.0 / (phi / rho_l + (1.0 - phi) / rho_s)
    shallow = pres < 5.0e9
    assert 1 < shallow.sum() < _N_BASIC // 2  # a shallow band, not the whole column
    interior = SimpleNamespace(
        radius=np.linspace(_R_CMB, _R_SURF, _N_BASIC),
        phi_b=phi,
        rho_b=rho,
        rho_solid_b=rho_s,
        rho_melt_b=rho_l,
        g_b=np.full(_N_BASIC, 9.8),
    )
    row = _hf_row(M_mantle_solid=2.4e24, gravity=9.8)
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.trapping'):
        step = run_trapping(_drainage_config(), row, _hf_all(M_mantle_solid=2.2e24), interior)

    assert step.branch == BRANCH_GUARD
    assert 'denser than the solid' in step.guard_reason
    assert 'reaches the surface node' in step.guard_reason
    # Every node is porous mush, the dense ones included, so the front spans
    # the whole column; cut short, it would have ended below the shallow band.
    assert step.n_front == _N_BASIC
    # The bound is the entry porosity of the top node, its melt volume
    # fraction, converted to mass and capped at rfront_loc = 0.5.
    top_por = phi[-1] * rho[-1] / rho_l[-1]
    bound = volume_to_mass_fraction(top_por, float(np.mean(rho_l)), float(rho_s[0]))
    assert step.f_tl == pytest.approx(min(bound, 0.5), rel=1e-12)
    assert 0.3 < step.f_tl < 0.5
    assert any('denser than the solid' in r.getMessage() for r in caplog.records)


@pytest.mark.physics_invariant
def test_a_step_without_the_interior_profiles_buries_at_the_crystal_term_alone(caplog):
    """The front cannot be located without the interior solver's profiles. The
    crystals still take up D_Z of each species, so such a step buries at the
    partition coefficients alone, with F_tl = 0, on a branch of its own and
    with a warning, rather than inventing a trapped melt fraction."""
    from proteus.outgas.compaction import BRANCH_FALLBACK

    row = _hf_row(M_mantle_solid=2.4e24, gravity=9.8)
    bare = SimpleNamespace(radius=None)
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.trapping'):
        step = run_trapping(_config(), row, _hf_all(M_mantle_solid=2.2e24), bare)

    assert step.branch == BRANCH_FALLBACK
    assert step.f_tl == pytest.approx(0.0, abs=0.0)
    # Water is buried at D_Z * C_Z * dM_RM = 0.0017 * 1e-3 * 2e23 kg, and CO2,
    # with no lattice incorporation, not at all.
    assert row['H2O_kg_trapped'] == pytest.approx(0.0017 * 1.0e-3 * _DM_RM, rel=1e-12)
    assert row.get('CO2_kg_trapped', 0.0) == pytest.approx(0.0, abs=0.0)
    # Discrimination: burying at the no-drainage bound instead would take the
    # interstitial melt too, some two orders of magnitude more water.
    assert row['H2O_kg_trapped'] < 0.01 * 0.5 * 1.0e-3 * _DM_RM
    assert any('basic-node profiles' in r.getMessage() for r in caplog.records)

    # Edge cases: an interior carrying only the staggered profiles, and one whose
    # solid density is one node short, are no front either.
    staggered = SimpleNamespace(
        phi=np.linspace(0.3, 1.0, _N_BASIC - 1),
        density=np.full(_N_BASIC - 1, 3800.0),
        radius=np.linspace(_R_CMB, _R_SURF, _N_BASIC),
    )
    short = _aragog_interior(np.linspace(0.30, 1.0, _N_BASIC))
    short.rho_solid_b = short.rho_solid_b[:-1]
    for interior in (staggered, short):
        fallback_row = _hf_row(M_mantle_solid=2.4e24, gravity=9.8)
        fallback = run_trapping(_config(), fallback_row, _hf_all(), interior)
        assert fallback.branch == BRANCH_FALLBACK
        assert fallback_row['H2O_kg_trapped'] == pytest.approx(row['H2O_kg_trapped'], rel=1e-12)


@pytest.mark.physics_invariant
def test_remelting_returns_the_buried_mass_whatever_the_melt_has_done_since(fixed_front):
    """A remelting step releases what trapping buried, sized from the trapped
    reservoir and not from the melt concentration, so a mantle that freezes,
    degasses and then remelts completely gets every buried kilogram back. With
    a single previous row the ledger has no burial to replay, so the step
    releases the share of the solid that remelted, (Phi(t) - Phi(t-1)) / (1 -
    Phi(t-1)), of every species and element, helium included."""
    from proteus.outgas.compaction import BRANCH_REMELT

    he_mmw = eval_gas_mmw('He')
    # Freeze from Phi = 1 to 0.5: dM_RM = 2e24 kg at C_Z = 1e-3 buries
    # (0.98 * 0.0017 + 0.02) * 1e-3 * 2e24 kg of water, and 1.8e16 kg of He.
    start = _hf_row(Phi_global=0.5, H2O_kg_liquid=4.0e21, CO2_kg_liquid=8.0e21)
    start.update(He_kg_liquid=1.8e18, He_kg_total=1.8e18, He_kg_atm=0.0, He_kg_solid=0.0)
    start.update(He_mol_solid=0.0, He_mol_total=1.8e18 / he_mmw)
    frozen_step = run_trapping(_config(), start, _hf_all(Phi_global=1.0))
    buried = (0.98 * 0.0017 + 0.02) * 1.0e-3 * 2.0e24
    he_buried = 0.02 * (1.8e18 / 4.0e24) * 2.0e24
    assert start['H2O_kg_trapped'] == pytest.approx(buried, rel=1e-12)
    assert start['He_kg_trapped'] == pytest.approx(he_buried, rel=1e-12)
    assert frozen_step.trapped_kg['CO2'] > 0.0

    # The melt then degasses a hundredfold, so its concentration no longer
    # says anything about what the solid holds.
    degassed = dict(start, Time=3.0e4, H2O_kg_liquid=start['H2O_kg_liquid'] / 100.0)
    degassed['CO2_kg_liquid'] = start['CO2_kg_liquid'] / 100.0
    prev = pd.DataFrame([dict(degassed, Time=2.0e4)])

    # Partial remelt, Phi 0.5 -> 0.75: half of the solid, so half of the
    # trapped mass, of every species and element.
    half = dict(degassed, Phi_global=0.75)
    step = run_trapping(_config(), half, prev)
    assert step.branch == BRANCH_REMELT
    assert step.remelted
    for name in ('H2O', 'CO2', 'H', 'C', 'O'):
        assert half[f'{name}_kg_trapped'] == pytest.approx(
            0.5 * start[f'{name}_kg_trapped'], rel=1e-12
        )
    assert half['H2O_kg_liquid'] == pytest.approx(
        degassed['H2O_kg_liquid'] + 0.5 * buried, rel=1e-12
    )
    assert half['trap_kg_step'] < 0.0
    # Helium comes back once, half of it, and its moles follow the masses
    # once the chemistry solve has had the trapped share withheld and restored.
    assert half['He_kg_trapped'] == pytest.approx(0.5 * he_buried, rel=1e-12)
    assert half['He_kg_liquid'] == pytest.approx(1.8e18 - 0.5 * he_buried, rel=1e-12)
    with trapped_mass_withheld(half):
        assert half['He_kg_total'] == pytest.approx(1.8e18 - 0.5 * he_buried, rel=1e-12)
    assert half['He_kg_total'] == pytest.approx(1.8e18, rel=1e-12)
    assert half['He_mol_solid'] == pytest.approx(0.5 * he_buried / he_mmw, rel=1e-12)
    assert half['He_mol_total'] == pytest.approx(1.8e18 / he_mmw, rel=1e-12)

    # Full remelt, Phi 0.5 -> 1: everything comes back, although the degassed
    # melt would have sized a release a hundred times too small.
    full = dict(degassed, Phi_global=1.0)
    run_trapping(_config(), full, prev)
    for name in ('H2O', 'CO2', 'H', 'C', 'O'):
        assert full[f'{name}_kg_trapped'] == pytest.approx(0.0, abs=0.0)
        assert full[f'{name}_kg_solid'] == pytest.approx(0.0, abs=0.0)
    assert full['H2O_kg_liquid'] == pytest.approx(degassed['H2O_kg_liquid'] + buried, rel=1e-12)
    assert full['He_kg_trapped'] == pytest.approx(0.0, abs=0.0)
    assert full['He_kg_liquid'] == pytest.approx(1.8e18, rel=1e-12)
    # Discrimination: sizing the release from the degassed melt, as burial is
    # sized, would return 1.98% of what was buried and keep 98% trapped.
    c_degassed = degassed['H2O_kg_liquid'] / (_M_MANTLE * 0.5)
    from_melt = effective_partition(0.02, 0.0017) * c_degassed * 2.0e24
    assert from_melt / buried == pytest.approx(0.0198, abs=1.0e-4)
    # Conservation: moving mass back leaves every element total unchanged.
    for element in ('H', 'O', 'C'):
        parts = sum(full[f'{element}_kg_{r}'] for r in ('atm', 'liquid', 'solid'))
        before = sum(degassed[f'{element}_kg_{r}'] for r in ('atm', 'liquid', 'solid'))
        assert parts == pytest.approx(before, rel=1e-12)

    # Edge case: remelting a fully solid mantle, with no melt to size anything
    # from, still releases the share that remelted.
    solid = dict(degassed, Phi_global=0.1, H2O_kg_liquid=0.0, CO2_kg_liquid=0.0)
    run_trapping(_config(), solid, pd.DataFrame([dict(solid, Phi_global=0.0, Time=2.0e4)]))
    assert solid['H2O_kg_trapped'] == pytest.approx(0.9 * start['H2O_kg_trapped'], rel=1e-12)
    assert solid['H2O_kg_liquid'] == pytest.approx(0.1 * buried, rel=1e-12)

    # Error contract: nothing trapped, nothing to release.
    empty = _hf_row(Phi_global=0.45)
    idle = run_trapping(_config(), empty, _hf_all(Phi_global=0.40))
    assert idle.total_trapped == pytest.approx(0.0, abs=0.0)
    assert remelted_fraction(0.5, 0.75) == pytest.approx(0.5, rel=1e-12)
    assert remelted_fraction(0.5, 0.4) == pytest.approx(0.0, abs=0.0)


def _cycle(rows: list[dict], phis: list[float], history: bool) -> list[dict]:
    """Step a closed melt through ``phis``, appending each finished row.

    With ``history`` the trapping step sees every completed row, as in a run;
    without it only the last one, which leaves the burial ledger nothing to
    replay and falls back to releasing the mean of the solid.
    """
    for phi in phis:
        row = dict(rows[-1], Time=rows[-1]['Time'] + 1.0e3, Phi_global=phi)
        done = pd.DataFrame(rows if history else rows[-1:])
        run_trapping(_config(), row, done)
        rows.append(row)
    return rows


@pytest.mark.physics_invariant
def test_a_remelt_under_frozen_chemistry_gives_the_structure_the_water_once(fixed_front):
    """Outgassing is locked at a melt fraction of 0.05 when the mantle melts again to 0.55 and
    stays there. The remelt returns trapped water to the melt, and the water profile of the
    next structure solves holds the masses of the row, not a second share of the solid. A
    remelt that stays below the melt of the last outgassing, and a freeze, keep its melt."""
    from proteus.interior_struct.zalmoxis import build_volatile_profile

    m_mantle = _hf_row()['M_mantle']
    row = _hf_row(Phi_global=0.55, Phi_outgas=0.05, H2O_kg_liquid=2.0e20, CO2_kg_liquid=0.0)
    row.update({f'H2O_kg_{key}': 9.0e20 for key in ('trapped', 'solid')})
    before = pd.DataFrame([dict(row, Phi_global=0.05, Time=1.0e3)])
    step = run_trapping(_config(), row, before)
    assert step.remelted
    assert row['H2O_kg_solid'] == pytest.approx(9.0e20 * 0.45 / 0.95, rel=1e-12)

    later = dict(row, Time=2.0 * row['Time'])
    run_trapping(_config(), later, pd.DataFrame([row]))
    for state in (row, later):
        assert state['Phi_outgas'] == pytest.approx(0.55, rel=1e-15)
        profile = build_volatile_profile(state, 'PALEOS:MgSiO3')
        in_melt = profile.w_liquid['PALEOS:H2O'] * 0.55 * m_mantle
        in_rock = profile.w_solid['PALEOS:H2O'] * 0.45 * m_mantle
        assert in_melt == pytest.approx(row['H2O_kg_liquid'], rel=1e-12)
        assert in_rock == pytest.approx(row['H2O_kg_solid'], rel=1e-12)

    for phi_before, phi in ((0.5, 0.6), (0.6, 0.5)):
        kept = _hf_row(Phi_global=phi, Phi_outgas=0.7, H2O_kg_liquid=2.0e20)
        run_trapping(_config(), kept, _hf_all(Phi_global=phi_before))
        assert kept['Phi_outgas'] == pytest.approx(0.7, rel=1e-15)


@pytest.mark.physics_invariant
def test_freezing_and_remelting_the_same_interval_cancel(fixed_front):
    """A closed melt frozen from Phi = 0.6 to 0.4 and then cycled a hundred
    times between 0.41 and 0.40 ends where it started the cycles: each remelt
    returns what the freeze before it buried, from the solid that froze last.
    Releasing the mean of the solid instead moves the solid towards the
    present melt on every cycle, which here raises the trapped water by 4.4%
    a cycle and triples it in a hundred."""
    freeze = [round(0.6 - 0.01 * k, 10) for k in range(1, 21)]
    cycles = [0.41, 0.40] * 100
    start = _hf_row(Time=1.0e3, Phi_global=0.6, H2O_kg_liquid=2.4e21, CO2_kg_liquid=0.0)
    start.update(C_kg_liquid=0.0, C_kg_total=0.0, H_kg_liquid=2.4e21 * 2 * 1.008 / 18.015)
    start['O_kg_liquid'] = 2.4e21 - start['H_kg_liquid']
    for element in ('H', 'O'):
        start[f'{element}_kg_total'] = start[f'{element}_kg_liquid']
    rows = _cycle([start], freeze, history=True)
    at_041 = rows[-2]['H2O_kg_trapped']
    frozen_in = rows[-1]['H2O_kg_trapped']
    melt_in = rows[-1]['H2O_kg_liquid']
    rows = _cycle(rows, cycles, history=True)
    at_bottom = [
        r['H2O_kg_trapped'] for r in rows[-len(cycles) :] if abs(r['Phi_global'] - 0.40) < 1e-12
    ]
    assert len(at_bottom) == 100
    np.testing.assert_allclose(at_bottom, frozen_in, rtol=1e-12)
    assert rows[-1]['H2O_kg_liquid'] == pytest.approx(melt_in, rel=1e-12)
    # Each remelt to 0.41 returns the solid to its state at 0.41 on the way down.
    assert rows[-2]['Phi_global'] == pytest.approx(0.41, abs=0.0)
    assert rows[-2]['H2O_kg_trapped'] == pytest.approx(at_041, rel=1e-12)
    # Conservation: every element only moved between melt and solid.
    for element in ('H', 'O'):
        parts = sum(rows[-1][f'{element}_kg_{r}'] for r in ('atm', 'liquid', 'solid'))
        assert parts == pytest.approx(start[f'{element}_kg_total'], rel=1e-12)

    # Discrimination: the mean-of-the-solid release triples it in 100 cycles.
    drift = _cycle(_cycle([start], freeze, history=True), cycles, history=False)
    assert drift[-1]['H2O_kg_trapped'] / frozen_in > 2.5
    # Edge case: one cycle already separates the two.
    one = _cycle(_cycle([start], freeze, history=True), [0.41, 0.40], history=False)
    assert one[-1]['H2O_kg_trapped'] / frozen_in - 1.0 > 0.04


@pytest.mark.physics_invariant
def test_dissolved_noble_gases_are_buried_with_the_interstitial_melt(fixed_front):
    """Noble gases take no place in the crystal lattice, but the melt buried
    between the crystals carries them down with everything else dissolved in
    it, at F_tl C_Z dM_RM, and each is its own element."""
    row = _hf_row(He_kg_liquid=1.8e18, He_kg_solid=0.0, He_kg_total=1.8e18, He_kg_atm=0.0)
    run_trapping(_config(), row, _hf_all())
    # C_Z = 1.8e18 / 1.8e24 = 1e-6, so 0.02 * 1e-6 * 2e23 kg of helium.
    assert row['He_kg_trapped'] == pytest.approx(0.02 * 1.0e-6 * _DM_RM, rel=1e-12)
    assert row['He_kg_liquid'] + row['He_kg_solid'] == pytest.approx(1.8e18, rel=1e-12)
    assert row['He_kg_solid'] == pytest.approx(row['He_kg_trapped'], rel=1e-12)
    # The chemistry sees the reachable helium alone, and gets it back after.
    withhold_trapped_mass(row)
    assert row['He_kg_total'] == pytest.approx(1.8e18 - 4.0e15, rel=1e-12)
    restore_trapped_mass(row)
    assert row['He_kg_total'] == pytest.approx(1.8e18, rel=1e-12)


@pytest.mark.physics_invariant
def test_the_supply_cap_holds_a_step_to_what_the_melt_contains(fixed_front):
    """A species whose crystals take up more than the melt concentration
    (D_Z > 1) can ask a step that freezes the whole melt for more than the
    melt holds. The step buries what there is, no more, and names the species,
    while a species well inside its supply is buried in full."""
    from proteus.outgas.common import element_masses_from_species

    # The whole melt is buried here, so the element liquids must be exactly
    # the species split rather than the rounded values of the shared fixture.
    row = _hf_row(Phi_global=0.0)
    split = element_masses_from_species({'H2O': 1.8e21, 'CO2': 3.6e21})
    for element in ('H', 'O', 'C'):
        row[f'{element}_kg_liquid'] = split[element]
        row[f'{element}_kg_total'] = split[element]
    row.update(M_planet=6.0e24, M_atm=0.0, M_vol_atm=0.0)
    step = run_trapping(_config(D_const_H2O=2.0), row, _hf_all())

    # dM_RM is the whole previous melt, 1.8e24 kg, so the bracket asks for
    # (0.98 * 2 + 0.02) * 1e-3 * 1.8e24 = 3.564e21 kg of the 1.8e21 kg of water.
    assert step.supply_capped == ['H2O']
    assert row['H2O_kg_trapped'] == pytest.approx(1.8e21, rel=1e-12)
    assert row['H2O_kg_liquid'] == pytest.approx(0.0, abs=0.0)
    # Carbon at D_Z = 0 asks for 0.02 * 2e-3 * 1.8e24 = 7.2e19 kg and gets it.
    assert row['CO2_kg_trapped'] == pytest.approx(7.2e19, rel=1e-12)
    assert 'CO2' not in step.supply_capped
    assert_mass_conservation(row, check_element_closure=True, require_atm_le_planet=False)


@pytest.mark.physics_invariant
def test_the_front_speed_follows_the_crystallised_mass_not_the_solid_mass():
    """The front moves at the speed of the mass the step crystallises, the same
    increment the flux uses, so a step on which the solid mantle mass shrank
    while the melt fraction fell (a structure re-solve, or a released
    temperature clamp) is integrated like any other instead of being buried at
    the no-drainage bound."""
    phi_b = np.linspace(0.30, 1.0, _N_BASIC)
    grew = run_trapping(
        _drainage_config(),
        _hf_row(M_mantle_solid=2.4e24, gravity=9.8),
        _hf_all(M_mantle_solid=2.2e24),
        _aragog_interior(phi_b),
    )
    shrank = run_trapping(
        _drainage_config(),
        _hf_row(M_mantle_solid=2.0e24, gravity=9.8),
        _hf_all(M_mantle_solid=2.2e24),
        _aragog_interior(phi_b),
    )
    assert grew.branch == BRANCH_DARCY
    assert shrank.branch == BRANCH_DARCY
    assert shrank.v_front > 0.0
    assert shrank.v_front == pytest.approx(grew.v_front, rel=1e-12)
    assert shrank.f_tl == pytest.approx(grew.f_tl, rel=1e-12)
    # Discrimination: the no-drainage bound at this front is the entry
    # porosity as a mass fraction, far above the integrated value.
    bound = volume_to_mass_fraction(phi_b[11], _RHO_MELT, _RHO_SOLID)
    assert shrank.f_tl < 0.9 * bound


@pytest.mark.physics_invariant
def test_buried_and_released_mass_keeps_the_mole_columns_in_step_with_the_mass_columns():
    """Burying mass and releasing part of it moves the moles of a species and of a
    noble gas with the masses, so `mol * mmw` equals `kg` in the melt and in the
    solid with no chemistry solve after the step. The volatile elements carry no
    mole columns and get none. A move that changes the masses only leaves the solid
    at 0 mol, which the first assertion on the moles refuses."""
    from proteus.outgas.trap_bookkeeping import apply_to_reservoirs

    row = _hf_row(He_kg_liquid=4.0e16, He_kg_solid=0.0, He_kg_atm=0.0, He_kg_total=4.0e16)
    for name in ('H2O', 'CO2', 'He'):
        row[f'{name}_mol_liquid'] = row[f'{name}_kg_liquid'] / eval_gas_mmw(name)
        row[f'{name}_mol_solid'] = 0.0

    apply_to_reservoirs(row, {'H2O': 3.0e20, 'CO2': 1.0e20, 'He': 1.0e16})
    apply_to_reservoirs(row, {'H2O': -1.0e20})

    for name, solid, melt in (
        ('H2O', 2.0e20, 1.6e21),
        ('CO2', 1.0e20, 3.5e21),
        ('He', 1.0e16, 3.0e16),
    ):
        mmw = eval_gas_mmw(name)
        assert row[f'{name}_kg_solid'] == pytest.approx(solid, rel=1e-12)
        assert row[f'{name}_mol_solid'] * mmw == pytest.approx(solid, rel=1e-12)
        assert row[f'{name}_mol_liquid'] * mmw == pytest.approx(melt, rel=1e-12)
    assert not [key for key in row if key.startswith(('H_mol', 'O_mol', 'C_mol'))]


@pytest.mark.physics_invariant
def test_sealed_mass_is_unreachable_for_escape():
    """The mass the lid seal holds is beyond escape, as trapped mass is, and an
    unreadable sealed column counts as nothing."""
    row = {'H_kg_total': 5.0e19, 'H_kg_sealed': 3.0e19, 'H_kg_trapped': 1.0e19}
    assert escapable_inventory(row, 'H') == pytest.approx(1.0e19, rel=1e-12)
    row['H_kg_sealed'] = float('nan')
    assert escapable_inventory(row, 'H') == pytest.approx(4.0e19, rel=1e-12)


@pytest.mark.physics_invariant
def test_graphite_left_by_escape_is_beyond_reach_whatever_desaturation_says():
    """Graphite a frozen atmosphere condensed counts as unreachable for carbon.

    Physical scenario: a frozen planet holds 4e18 kg of carbon, 1e18 kg of it
    as graphite that escape left behind and 1e18 kg more as other condensate.
    Without prevent_desaturation only the graphite is beyond reach (3e18 kg
    reachable); with it the whole condensed column is (2e18 kg reachable),
    the graphite counted once. Other elements are unaffected.
    """
    row = {'C_kg_total': 4.0e18, 'C_kg_condensed': 2.0e18, 'esc_graphite_kg': 1.0e18}
    off = SimpleNamespace(outgas=SimpleNamespace(prevent_desaturation=False))
    on = SimpleNamespace(outgas=SimpleNamespace(prevent_desaturation=True))
    assert escapable_inventory(row, 'C', off) == pytest.approx(3.0e18, rel=1e-12)
    assert escapable_inventory(row, 'C', on) == pytest.approx(2.0e18, rel=1e-12)
    row_h = dict(row, H_kg_total=5.0e17)
    assert escapable_inventory(row_h, 'H', off) == pytest.approx(5.0e17, rel=1e-12)
    row['esc_graphite_kg'] = float('nan')
    assert escapable_inventory(row, 'C', off) == pytest.approx(4.0e18, rel=1e-12)


@pytest.mark.physics_invariant
def test_graphite_a_remelt_returned_to_the_gas_is_reachable_again():
    """Graphite counts as unreachable only while carbon is still condensed.

    Physical scenario: escape left 1e18 kg of graphite on a frozen planet
    holding 4e18 kg of carbon, and an impact remelt then returned the
    condensed carbon to the gas (C_kg_condensed = 0). All 4e18 kg is within
    reach again; with 5e17 kg still condensed, only that much is held. An
    unreadable condensed column does not let the graphite record count.
    """
    off = SimpleNamespace(outgas=SimpleNamespace(prevent_desaturation=False))
    row = {'C_kg_total': 4.0e18, 'C_kg_condensed': 0.0, 'esc_graphite_kg': 1.0e18}
    assert escapable_inventory(row, 'C', off) == pytest.approx(4.0e18, rel=1e-12)
    row['C_kg_condensed'] = 5.0e17
    assert escapable_inventory(row, 'C', off) == pytest.approx(3.5e18, rel=1e-12)
    row['C_kg_condensed'] = float('nan')
    assert escapable_inventory(row, 'C', off) == pytest.approx(4.0e18, rel=1e-12)
