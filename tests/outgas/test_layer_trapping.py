"""Unit tests for ``proteus.outgas.layer_trapping``.

The layer trapping step runs the per-node drainage of ``outgas.trap_mode =
'layers'`` on the Aragog mesh and moves the net locked mass between the melt
and the solid reservoirs of the helpfile row. These tests exercise:

* the node profiles: each staggered node takes the mean of its two basic-node
  densities and gravities, with the surface gravity and the node volume times
  density as fallbacks, and no profiles without the phase-boundary densities,
* a first freezing step through ``run_trapping``: the mass it locks, pinned to
  the pore melt of the mush nodes plus the crystals' share, moved with the
  species and element totals unchanged, and its diagnostics recorded,
* remelting decided per node: a node that turns liquid returns what it held
  while a node that stays in the mush keeps it, and a net return marks the
  step as a remelting step for escape and desiccation,
* the fallback without profiles, for freezing, an unchanged and a remelting
  mantle, without the front scheme's burial ledger,
* node masses rescaled to the mantle mass, the ocean melt the chemistry
  dissolves into, the layer diagnostics, and a user-set mush viscosity,
* returns capped at the trapped reservoir, and every return reported, also on
  a step that buries more,
* drainage under the configured separation buoyancy, and a concentration on
  the previous solve's mantle mass,
* the per-node record against the helpfile after every step of a 100 m surface
  cell whose second drainage stage would overdraw it, the report of a record
  apart from the helpfile, and the self-convergence of that case with the
  sub-step.

The resume path of the record is tested in ``test_layer_trapping_resume.py``.

See ``docs/How-to/testing.md`` and ``docs/Explanations/test_framework.md``
for the test framework.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from _layer_reference import kept_share

from proteus.outgas import layer_drainage, node_entry
from proteus.outgas.common import element_masses_from_species
from proteus.outgas.compaction import (
    BRANCH_FALLBACK,
    BRANCH_REMELT,
    darcy_velocity,
)
from proteus.outgas.layer_drainage import (
    PHASE_LIQUID,
    PHASE_MUSH,
    mass_fraction_of_volume,
    melt_volume_fraction,
    node_geometry,
)
from proteus.outgas.layer_trapping import (
    _capped_moves,
    _check_record,
    layer_profiles,
)
from proteus.outgas.node_record import RECORD_SPECIES, NodeRecord
from proteus.outgas.trap_bookkeeping import _FALLBACK_LOGGED, TRAPPED_SPECIES
from proteus.outgas.trapping import run_trapping, trapped_mass, trapping_returned_mass
from proteus.outgas.wrapper import run_outgassing
from proteus.utils.constants import gas_list, secs_per_year

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_R_SURF = 6.371e6
_G = 9.8
_COARSE_GRAIN = 1.0e-2  # 1 cm grains: fast percolation, so a thin node turns over in years
_TRAP_LOG = 'fwl.proteus.outgas.layer_trapping'

# Eight nodes of 1e23 kg between a core at 3500 km and a surface at 6300 km.
_N = 8
_M_NODE = 1.0e23
_M_MANTLE = _N * _M_NODE
_D_H2O = 0.0017
# The previous step left 7.6e20 kg of water in 0.95 of the mantle, a melt
# concentration of exactly 1e-3.
_PHI_PREV = 0.95
_H2O_LIQUID = 7.6e20
_C_H2O = 1.0e-3
# Hydrogen and oxygen mass fractions of water.
_H_FRAC = 2.01588 / 18.01528
_O_FRAC = 1.0 - _H_FRAC


def _config(resume: bool = False, melt_log10visc: float = 2.0, mixing: bool = False):
    """Config double with the fields the layer step reads, as SI and config units.

    A melt viscosity of 1e30 Pa s stops the pore melt from draining, which
    isolates what a step locks or returns from what the drainage moves. The
    interior double gives no solid viscosity, so the mush compacts at
    ``solid_log10visc``, 1e20 Pa s. The mush mixes only with ``mixing``, so the
    drainage tests see the drainage alone.
    """
    outgas = SimpleNamespace(
        trap_mode='layers',
        trap_phi_min=0.01,
        trap_mush_log10visc=-1.0,
        trap_mixing=mixing,
        D_const_H2O=_D_H2O,
        mass_thresh=1e16,
    )
    interior = SimpleNamespace(
        rfront_loc=0.5,
        grain_size=1.0e-3,
        melt_viscosity='constant',
        melt_log10visc=melt_log10visc,
        solid_log10visc=20.0,
        aragog=SimpleNamespace(
            separation_buoyancy='mixture', rheology=SimpleNamespace(enabled=False)
        ),
    )
    return SimpleNamespace(
        outgas=outgas, interior_energetics=interior, params=SimpleNamespace(resume=resume)
    )


def _interior(x, **overrides):
    """Aragog-like interior: staggered melt fraction and masses, basic-node profiles."""
    r = np.linspace(3.5e6, 6.3e6, _N + 1)
    fields = dict(
        phi=np.asarray(x, dtype=float),
        radius=r,
        mass=np.full(_N, _M_NODE),
        density=np.full(_N, 4000.0),
        rho_solid_b=np.linspace(4200.0, 3800.0, _N + 1),
        rho_melt_b=np.linspace(3800.0, 3400.0, _N + 1),
        g_b=np.linspace(10.5, 9.8, _N + 1),
        temp=np.full(_N, 2500.0),
        temp_melt=None,
        pres=np.zeros(_N),
        trap_record=None,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _hf_row(x, time: float = 2.0e4, **overrides) -> dict:
    """Helpfile row whose global melt fraction is the mass-weighted mean of ``x``."""
    row = {
        'Time': time,
        'M_mantle': _M_MANTLE,
        'Phi_global': float(np.mean(x)),
        'gravity': 9.8,
        'H2O_kg_liquid': _H2O_LIQUID,
        'H2O_kg_atm': 0.0,
        'H2O_kg_solid': 0.0,
        'H2O_kg_total': _H2O_LIQUID,
        'H_kg_liquid': _H_FRAC * _H2O_LIQUID,
        'H_kg_solid': 0.0,
        'H_kg_total': _H_FRAC * _H2O_LIQUID,
        'O_kg_liquid': _O_FRAC * _H2O_LIQUID,
        'O_kg_solid': 0.0,
        'O_kg_total': _O_FRAC * _H2O_LIQUID,
    }
    row.update(overrides)
    return row


def _hf_all(time: float = 1.0e4, phi: float = _PHI_PREV) -> pd.DataFrame:
    return pd.DataFrame([{'Time': time, 'M_mantle': _M_MANTLE, 'Phi_global': phi}])


# The two upper nodes in the mush at melt fractions of 0.2 and 0.4, the rest
# liquid; the asymmetry keeps a per-node remelt apart from a global one.
_X_FREEZE = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.4])
# Just below the transition at 0.5: a node there enters the mush at the end of its step.
_X_ENTRY = 0.5 * (1.0 - 1.0e-9)


@pytest.mark.physics_invariant
def test_node_profiles_are_the_mean_of_their_two_basic_nodes(caplog):
    """Each node takes the mean of the densities and gravities at its two
    boundaries, so a linear profile gives the value at the node midpoint; the
    surface gravity stands in for a missing gravity profile, the node volume
    times the density for missing masses, and without the phase-boundary
    densities there are no profiles."""
    interior = _interior(_X_FREEZE)
    profiles = layer_profiles({'gravity': 9.8}, interior)
    mid = np.linspace(4200.0, 3800.0, 2 * _N + 1)[1::2]
    np.testing.assert_allclose(profiles['rho_solid'], mid, rtol=1e-14)
    # Discrimination: the inner boundary value is 25 kg/m3 off the midpoint.
    assert abs(profiles['rho_solid'][0] - 4200.0) > 20.0
    np.testing.assert_allclose(profiles['gravity'], np.linspace(10.5, 9.8, 2 * _N + 1)[1::2])
    assert np.all(profiles['rho_melt'] < profiles['rho_solid'])

    caplog.set_level(logging.WARNING, logger='fwl.proteus.outgas.layer_trapping')
    no_gravity = layer_profiles({'gravity': 9.8}, _interior(_X_FREEZE, g_b=None))
    np.testing.assert_allclose(no_gravity['gravity'], 9.8)
    assert any('surface gravity' in r.getMessage() for r in caplog.records)

    no_mass = layer_profiles({'gravity': 9.8}, _interior(_X_FREEZE, mass=None))
    volume, _, _ = node_geometry(np.linspace(3.5e6, 6.3e6, _N + 1))
    np.testing.assert_allclose(no_mass['mass'], 4000.0 * volume, rtol=1e-14)

    # Error contract: a mesh whose density sits on the wrong nodes is refused.
    assert layer_profiles({}, _interior(_X_FREEZE, rho_melt_b=np.ones(_N))) is None
    assert layer_profiles({}, _interior(_X_FREEZE, rho_solid_b=None)) is None


@pytest.mark.physics_invariant
def test_a_first_freezing_step_buries_the_pore_melt_of_the_mush_it_finds():
    """The first layer step after initialisation finds two nodes in the mush
    with melt fractions of 0.2 and 0.4. Their pore melt buries C x m, all the
    water it held when it left the ocean, which moves from the melt to the
    solid with each species and element total unchanged. A new record knows no
    earlier melt fraction, so no crystals' share is taken at first sight."""
    config = _config()
    interior = _interior(_X_FREEZE)
    hf_row = _hf_row(_X_FREEZE)
    dm_rm = _M_MANTLE * (_PHI_PREV - float(np.mean(_X_FREEZE)))

    step = run_trapping(config, hf_row, _hf_all(), interior)

    expected = _C_H2O * (0.2 + 0.4) * _M_NODE
    assert step.mode == 'layers'
    assert step.trapped_kg['H2O'] == pytest.approx(expected, rel=1e-10)
    # Discrimination: the front formula D_eff C dM_RM at the mean fraction 0.3
    # traps 3.0e19 kg, and C taken on the current melt gives 6.9e19 kg.
    front = ((1.0 - 0.3) * _D_H2O + 0.3) * _C_H2O * dm_rm
    assert abs(step.trapped_kg['H2O'] - front) > 0.4 * expected
    c_now = _H2O_LIQUID / (_M_MANTLE * float(np.mean(_X_FREEZE)))
    current_melt = expected * c_now / _C_H2O
    assert abs(step.trapped_kg['H2O'] - current_melt) > 0.1 * expected
    assert hf_row['H2O_kg_solid'] == pytest.approx(expected, rel=1e-12)
    assert hf_row['H2O_kg_trapped'] == pytest.approx(expected, rel=1e-12)
    assert hf_row['H_kg_trapped'] == pytest.approx(_H_FRAC * expected, rel=1e-4)
    for name in ('H2O', 'H', 'O'):
        assert hf_row[f'{name}_kg_liquid'] + hf_row[f'{name}_kg_solid'] == pytest.approx(
            hf_row[f'{name}_kg_total'], rel=1e-12
        )
    assert int(hf_row['trap_n_front']) == 2
    assert int(hf_row['trap_n_exited']) == 0
    assert hf_row['trap_kg_step'] == pytest.approx(expected, rel=1e-12)
    # No node reached the floor; the share is 0, not NaN, so the helpfile stays quiet.
    assert hf_row['trap_frac_bound'] == pytest.approx(0.0, abs=0.0)
    record = interior.trap_record
    assert list(np.flatnonzero(record.phase == PHASE_MUSH)) == [6, 7]
    assert record.trapped('H2O') == pytest.approx(hf_row['H2O_kg_trapped'], rel=1e-12)


@pytest.mark.physics_invariant
def test_remelting_is_decided_node_by_node():
    """After the first step, node 6 turns liquid again while node 7 stays in
    the mush, with a melt that cannot drain. The global melt fraction rises
    from 0.825 to 0.925, and only node 6 returns what it held, pore melt and
    crystals' share, 33% of the trapped mass, while node 7 keeps its own. A
    remelt by the share of the solid that melted would return 57% instead. The net return
    marks the step as a remelting step."""
    config = _config(melt_log10visc=30.0)
    interior = _interior(_X_FREEZE)
    hf_row = _hf_row(_X_FREEZE)
    run_trapping(config, hf_row, _hf_all(), interior)
    held = interior.trap_record.pore['H2O'] + interior.trap_record.crystal['H2O']
    trapped_before = hf_row['H2O_kg_trapped']
    hf_all = pd.DataFrame([hf_row])

    x = _X_FREEZE.copy()
    x[6] = 1.0
    interior.phi = x
    row = dict(hf_row, Time=3.0e4, Phi_global=float(np.mean(x)))
    step = run_trapping(config, row, hf_all, interior)

    assert step.remelted
    assert step.branch == BRANCH_REMELT
    assert trapping_returned_mass(row)
    returned = trapped_before - row['H2O_kg_trapped']
    assert returned == pytest.approx(held[6], rel=1e-12)
    assert row['H2O_kg_trapped'] == pytest.approx(held[7], rel=1e-12)
    assert held[7] > 0.0
    # Discrimination: the share of the solid that remelted, applied globally.
    share = (row['Phi_global'] - hf_row['Phi_global']) / (1.0 - hf_row['Phi_global'])
    assert abs(returned - share * trapped_before) > 0.05 * returned
    assert interior.trap_record.phase[6] == PHASE_LIQUID
    for name in ('H2O', 'H', 'O'):
        assert row[f'{name}_kg_liquid'] + row[f'{name}_kg_solid'] == pytest.approx(
            row[f'{name}_kg_total'], rel=1e-12
        )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('mode', ['front', 'layers', 'none'])
@pytest.mark.parametrize('locked', [(0.2, 0.3, 0.3), (1.0, 1.0, 0.4, 0.4, 1.0, 1.0)])
def test_the_structure_holds_the_water_of_the_mantle_through_freezing_and_remelting(
    mode, locked
):
    """The mantle freezes to a melt fraction of 0.8 and 0.4 with outgassing on, then freezes and
    remelts with outgassing locked. The structure solve of each step, before trapping, holds the
    whole water of the mantle; with outgassing on, less the part of the melt that froze in the
    step. In a step without freezing or melting, melt and solid each hold their own. From the lock on, the mantle
    keeps the water it had at the lock."""
    from proteus.interior_struct.zalmoxis import build_volatile_profile

    def solve(_dirs, _config, row, *, initial):
        # The melt holds 1e-3 of its mass, the atmosphere the rest
        row.update(H2O_kg_liquid=_C_H2O * row['Phi_global'] * _M_MANTLE, H2O_kg_solid=0.0)

    def outgas(row):
        with patch('proteus.outgas.wrapper._solve_chemistry', side_effect=solve):
            run_outgassing({}, chemistry, row, initial=False)

    def x_of(phi):  # freezes node by node from the bottom
        return np.clip(_N * phi - np.arange(_N)[::-1], 0.0, 1.0)

    config, chemistry = _config(), MagicMock()
    config.outgas.trap_mode = mode
    chemistry.outgas.module, chemistry.outgas.trap_mode = 'calliope', mode
    chemistry.planet.fO2_source, chemistry.outgas.fO2_shift_IW = 'user_constant', 2.0
    gas = {f'{s}_{k}': 0.0 for s in gas_list for k in ('kg_atm', 'vmr', 'bar')}
    interior = _interior(x_of(1.0))
    rows = [gas | _hf_row(x_of(1.0), time=1.0e4, P_surf=0.0, atm_kg_per_mol=0.018)]
    outgas(rows[0])
    for i, phi in enumerate((0.8, 0.4, *locked)):
        last = rows[-1]
        row = last | {'Time': last['Time'] + 1.0e4, '_Phi_global_prev': last['Phi_global']}
        row['_Phi_frozen_below'] = 1.0 if i >= 2 else -1.0
        interior.phi = x_of(phi)
        row['Phi_global'] = float(np.mean(interior.phi))
        share = row['Phi_global'] / last['Phi_global']
        melt, rock = row['H2O_kg_liquid'], row['H2O_kg_solid']

        profile = build_volatile_profile(row, 'PALEOS:MgSiO3')
        in_melt = profile.w_liquid['PALEOS:H2O'] * row['Phi_global'] * _M_MANTLE
        in_rock = profile.w_solid['PALEOS:H2O'] * (1.0 - row['Phi_global']) * _M_MANTLE
        froze = (
            melt * max(0.0, 1.0 - share) if i < 2 else 0.0
        )  # its water goes to the outgassing
        held = in_melt + in_rock + froze
        assert held == pytest.approx(melt + rock, rel=1e-12), f'step {i}'
        if row['Phi_global'] == last['Phi_global']:
            assert in_melt == pytest.approx(melt, rel=1e-12)
            assert in_rock == pytest.approx(rock, abs=1e-12 * melt)

        run_trapping(config, row, pd.DataFrame(rows), interior)
        if i < 2:
            outgas(row)
            at_lock = row['H2O_kg_liquid'] + row['H2O_kg_solid']  # kg
        else:
            in_mantle = row['H2O_kg_liquid'] + row['H2O_kg_solid']
            assert in_mantle == pytest.approx(at_lock, rel=1e-12), f'step {i}'
        rows.append(row)
    trapped = [r['H2O_kg_solid'] for r in rows]
    assert (max(trapped) > 1.0e17) == (mode != 'none')


@pytest.mark.physics_invariant
def test_without_profiles_the_step_traps_without_the_burial_ledger():
    """An interior without the phase-boundary densities cannot drain node by
    node, and neither the front integral nor its burial ledger is used in its
    place. Freezing traps D C dM_RM alone on the fallback branch; an unchanged
    melt fraction moves nothing; remelting returns the remelted share of the
    solid and takes the same share out of the record, so the next step with
    profiles returns the rest and nothing twice."""
    config = _config(melt_log10visc=30.0)
    dm_rm = _M_MANTLE * (_PHI_PREV - float(np.mean(_X_FREEZE)))
    hf_row = _hf_row(_X_FREEZE)
    blind = _interior(_X_FREEZE, rho_solid_b=None)
    step = run_trapping(config, hf_row, _hf_all(), blind)
    assert step.branch == BRANCH_FALLBACK
    assert hf_row['trap_branch'] == float(BRANCH_FALLBACK)
    assert hf_row['H2O_kg_solid'] == pytest.approx(_D_H2O * _C_H2O * dm_rm, rel=1e-12)
    assert blind.trap_record is None
    assert hf_row['trap_Phi_ocean'] == pytest.approx(0.0, abs=0.0)

    flat = dict(hf_row, Time=2.5e4)
    still = run_trapping(config, flat, pd.DataFrame([hf_row]), blind)
    assert still.trapped_kg == {}
    assert flat['H2O_kg_trapped'] == pytest.approx(hf_row['H2O_kg_trapped'], rel=0.0)

    # A record from a step with profiles, then a remelt the interior cannot resolve.
    seen = _interior(_X_FREEZE)
    first = _hf_row(_X_FREEZE)
    run_trapping(config, first, _hf_all(), seen)
    trapped = first['H2O_kg_trapped']
    seen.rho_solid_b = None
    x = _X_FREEZE.copy()
    x[6] = 0.6
    up = dict(first, Time=3.0e4, Phi_global=float(np.mean(x)))
    run_trapping(config, up, pd.DataFrame([first]), seen)
    share = (up['Phi_global'] - first['Phi_global']) / (1.0 - first['Phi_global'])
    assert up['H2O_kg_trapped'] == pytest.approx((1.0 - share) * trapped, rel=1e-12)
    assert seen.trap_record.trapped('H2O') == pytest.approx(up['H2O_kg_trapped'], rel=1e-12)
    seen.rho_solid_b = np.linspace(4200.0, 3800.0, _N + 1)
    seen.phi = np.ones(_N)
    end = dict(up, Time=4.0e4, Phi_global=1.0)
    run_trapping(config, end, pd.DataFrame([up]), seen)
    assert end['H2O_kg_trapped'] == pytest.approx(0.0, abs=1e-9 * trapped)
    assert end['H2O_kg_liquid'] == pytest.approx(first['H2O_kg_liquid'] + trapped, rel=1e-12)


@pytest.mark.physics_invariant
def test_a_return_is_capped_at_the_trapped_reservoir():
    """A return larger than the trapped reservoir is limited to it, a smaller
    one and a burial are passed on whole, and a zero move is dropped."""
    moves = _capped_moves(
        {'H2O_kg_trapped': 1.0e18, 'CO2_kg_trapped': 0.0},
        {'H2O': -5.0e18, 'CO2': 2.0e17, 'N2': 0.0, 'Ar': -1.0},
    )
    assert moves == {'H2O': -1.0e18, 'CO2': 2.0e17}
    # A return within the reservoir passes unchanged.
    assert _capped_moves({'H2O_kg_trapped': 1.0e18}, {'H2O': -4.0e17}) == {'H2O': -4.0e17}


def _node_densities():
    """Solid and melt density of each node of ``_interior`` [kg m-3]."""
    interior = _interior(np.ones(_N))
    rho_s = 0.5 * (interior.rho_solid_b[:-1] + interior.rho_solid_b[1:])
    rho_l = 0.5 * (interior.rho_melt_b[:-1] + interior.rho_melt_b[1:])
    return rho_s, rho_l


def _freezing_profiles(step_yr: float, substeps: int):
    """Times [yr] and melt fractions of a mantle frozen one node at a time from the base.

    A first step finds the mantle molten and the next puts the base node into
    the mush just below the transition, at ``_X_ENTRY``, at the end of the
    step. Each node then freezes over ``step_yr`` in ``substeps`` coupling
    steps, along which its solver porosity falls linearly in time to zero, and
    the node above it enters the mush in the same way at the end of the last
    of them, so it drains from then on whatever the step. The flag marks the
    steps that end with a node frozen.
    """
    rho_s, rho_l = _node_densities()
    entry = np.where(np.arange(_N) == 0, _X_ENTRY, 1.0)
    out = [(step_yr, np.ones(_N), True), (2.0 * step_yr, entry, True)]
    for k in range(_N):
        phi0 = float(melt_volume_fraction(_X_ENTRY, rho_s[k], rho_l[k]))
        for j in range(1, substeps + 1):
            x = np.ones(_N)
            x[:k] = 0.0
            x[k] = float(
                mass_fraction_of_volume(phi0 * (1.0 - j / substeps), rho_l[k], rho_s[k])
            )
            if j == substeps and k + 1 < _N:
                x[k + 1] = _X_ENTRY
            out.append(((k + 2) * step_yr + j * step_yr / substeps, x, j == substeps))
    return out


def _freeze_bottom_up(config, step_yr: float = 1.0e4, substeps: int = 1):
    """Freeze the mantle of ``_freezing_profiles`` at a fixed melt concentration.

    Before each step the melt is reset to hold water at ``_C_H2O`` of the melt
    it was dissolved into, as a chemistry solve at a fixed concentration would
    leave it. Returns, at the steps that end with a node frozen, the
    crystallised fraction, the cumulative trapped water and the trapped water
    the front scheme's ``trapped_mass`` gives at the no-drainage bound for the
    same steps [kg].
    """
    interior = _interior(np.ones(_N))
    hf_row = _hf_row(np.ones(_N), time=0.0, H_kg_total=1e30, O_kg_total=1e30)
    hf_all = pd.DataFrame([hf_row])
    crystallised, layers, bound, front = [], [], [], 0.0
    for time, x, mark in _freezing_profiles(step_yr, substeps):
        # A solve dissolves into the ocean melt the previous layer step reported.
        last = hf_all.iloc[-1]
        ocean = float(last.get('trap_Phi_ocean', float('nan')))
        melt = _M_MANTLE * (ocean if np.isfinite(ocean) else float(last['Phi_global']))
        row = dict(last.to_dict(), Time=time, Phi_global=float(np.mean(x)))
        row['H2O_kg_liquid'] = _C_H2O * melt
        row['H2O_kg_total'] = row['H2O_kg_liquid'] + row['H2O_kg_solid']
        interior.phi = x
        step = run_trapping(config, row, hf_all, interior)
        front += trapped_mass(_D_H2O, 0.5, _C_H2O, step.dm_rm, float('inf'))[0]
        assert not step.supply_capped
        if mark:
            crystallised.append(1.0 - row['Phi_global'])
            layers.append(row.get('H2O_kg_trapped', 0.0))
            bound.append(front)
        hf_all = pd.DataFrame([row])
    return np.array(crystallised), np.array(layers), np.array(bound)


def _drained_reference(
    config, step_yr: float, partition: float, rate_scale: float = 1.0
) -> np.ndarray:
    """Water the mantle of ``_freezing_profiles`` traps, its nodes drained continuously [kg].

    Each node buries ``C F m`` in its pore melt on entry, at ``F = 0.5``, its
    crystals grown while liquid take ``D C m (1 - F)``, and it locks the share
    of its pore water the continuous drainage of ``tests/helpers`` keeps as its
    porosity falls from that of ``_X_ENTRY`` to zero over ``step_yr``, with pore
    crystals that keep ``partition`` times the melt's concentration and a
    drainage rate scaled by ``rate_scale``. Returns the
    cumulative trapped water at each step that ends with a node frozen, the
    pore water of the node then in the mush included.
    """
    rho_s, rho_l = _node_densities()
    interior = _interior(np.ones(_N))
    r = interior.radius
    volume, area, centre = node_geometry(r)
    gravity = 0.5 * (interior.g_b[:-1] + interior.g_b[1:])
    melt_visc = 10.0**config.interior_energetics.melt_log10visc
    entered = (0.5 + 0.5 * _D_H2O) * _C_H2O * _M_NODE
    locked = []
    for k in range(_N):
        drho = rho_s[k] - rho_l[k]
        mush_visc = 10.0**config.interior_energetics.solid_log10visc
        tau = mush_visc / (drho * gravity[k] * (r[k + 1] - centre[k]))

        def rate_of(f, k=k, drho=drho, tau=tau):
            w = darcy_velocity(
                f,
                config.interior_energetics.grain_size,
                drho,
                gravity[k],
                melt_visc,
                buoyancy='mixture',
            )
            return rate_scale * min(float(w) * area[k] / volume[k], 1.0 / tau)

        share = kept_share(
            rate_of,
            float(melt_volume_fraction(_X_ENTRY, rho_s[k], rho_l[k])),
            step_yr * secs_per_year,
            config.outgas.trap_phi_min,
            float(melt_volume_fraction(0.5, rho_s[k], rho_l[k])),
            partition=partition,
        )
        locked.append((0.5 * share + 0.5 * _D_H2O) * _C_H2O * _M_NODE)
    held = [entered if k < _N else 0.0 for k in range(1, _N + 1)]
    return np.concatenate(([0.0, entered], np.cumsum(locked) + np.array(held)))


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_undrained_mush_traps_the_front_schemes_no_drainage_bound(validation_plot):
    """Cross-check against the front scheme: with a melt that cannot drain, a
    mantle frozen node by node at a fixed melt concentration traps what
    ``trapped_mass`` of the front scheme gives at its no-drainage bound,
    F_tl = phi_c, Eq. 6 of Sim, Hirschmann and Hier-Majumder (2024), summed
    over the same steps: (D + phi_c (1 - D)) C M_mantle in all. The layer
    scheme buries the pore melt as each node enters and the front scheme traps
    it as it crystallises, so the two agree once every node has frozen.

    Cross-check against the continuous drainage: with a melt of 0.1 Pa s each
    node enters the mush at the end of a step, just below the transition, and
    drains while its solver porosity falls from there to zero over 1e4 yr, the
    melt that crystallises in its pores passing its water to
    the melt left, and the mantle traps what the continuous drainage of every
    node keeps, whether each node freezes in 1 coupling step or in 4. The
    tolerance of 5e-3 covers the sub-steps of one step per node.
    """
    x_stiff, stiff, bound = _freeze_bottom_up(_config(melt_log10visc=30.0))
    config = _config(melt_log10visc=-1.0)
    x_drain, drained, _ = _freeze_bottom_up(config)
    _, drained_4, _ = _freeze_bottom_up(config, substeps=4)
    reference = _drained_reference(config, 1.0e4, _D_H2O)
    total = (_D_H2O + 0.5 * (1.0 - _D_H2O)) * _C_H2O * _M_MANTLE
    assert x_stiff[-1] == pytest.approx(1.0, rel=1e-12)
    assert stiff[-1] == pytest.approx(bound[-1], rel=1e-10)
    assert bound[-1] == pytest.approx(total, rel=1e-12)
    # Discrimination: a trapped melt fraction of 0.3 in place of phi_c, and a
    # scheme without the crystals' share.
    assert abs(stiff[-1] - (_D_H2O + 0.3 * (1.0 - _D_H2O)) * _C_H2O * _M_MANTLE) > 0.3 * total
    assert abs(stiff[-1] - 0.5 * (1.0 - _D_H2O) * _C_H2O * _M_MANTLE) > 1e-3 * total
    np.testing.assert_allclose(drained, reference, rtol=5e-3, atol=1e-6 * total)
    np.testing.assert_allclose(drained_4, reference, rtol=5e-3, atol=1e-6 * total)
    assert _D_H2O * _C_H2O * _M_MANTLE < drained[-1] < 0.9 * stiff[-1]
    # Discrimination: a drainage rate off by 2, as a permeability or a matrix
    # time off by 2 would give, traps 27 % less.
    fast = _drained_reference(config, 1.0e4, _D_H2O, rate_scale=2.0)
    assert fast[-1] < 0.8 * reference[-1]
    # The last node's pore melt drains out at the surface with nothing entering
    # the mush after it, so the final step is a net return.
    assert drained[-1] < drained[-2]

    def figure():
        import matplotlib.pyplot as plt

        norm = _C_H2O * _M_MANTLE
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        ax.plot(x_stiff, bound / norm, '-', label='front scheme, F_tl = phi_c')
        ax.plot(x_stiff, stiff / norm, 'o', mfc='none', label='layers, melt 1e30 Pa s')
        ax.plot(x_drain, reference / norm, '-', color='C2', label='continuous drainage')
        ax.plot(x_drain, drained / norm, 's', mfc='none', label='layers, 0.1 Pa s, 1 step')
        ax.plot(x_drain, drained_4 / norm, '+', ms=8, label='layers, 0.1 Pa s, 4 steps')
        ax.plot([0.0, 1.0], [0.0, _D_H2O], ':', color='0.5', label='crystals alone, D')
        ax.set_xlabel('Crystallised fraction of the mantle')
        ax.set_ylabel('Trapped H2O / (C M)')
        ax.legend(fontsize=7)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'layer_trapping_no_drainage_bound')


@pytest.mark.physics_invariant
def test_node_masses_are_rescaled_to_the_mantle_mass():
    """The solver's node masses, density times a fixed volume, grow past the
    mantle mass as it cools. Masses summing to 1.4 M_mantle are rescaled, so
    the mush buries C x m of the true node mass; the raw masses would bury
    40 percent more."""
    heavy = _interior(_X_FREEZE, mass=np.full(_N, 1.4 * _M_NODE))
    profiles = layer_profiles(_hf_row(_X_FREEZE), heavy)
    assert float(np.sum(profiles['mass'])) == pytest.approx(_M_MANTLE, rel=1e-14)
    hf_row = _hf_row(_X_FREEZE)
    run_trapping(_config(), hf_row, _hf_all(), heavy)
    expected = _C_H2O * 0.6 * _M_NODE
    assert hf_row['H2O_kg_trapped'] == pytest.approx(expected, rel=1e-10)
    assert abs(hf_row['H2O_kg_trapped'] - 1.4 * expected) > 0.3 * expected
    # Unequal raw masses keep their shares: a node twice as heavy buries twice as much.
    lopsided = np.full(_N, _M_NODE)
    lopsided[7] = 2.0 * _M_NODE
    profiles = layer_profiles(_hf_row(_X_FREEZE), _interior(_X_FREEZE, mass=lopsided))
    assert profiles['mass'][7] == pytest.approx(2.0 * profiles['mass'][6], rel=1e-14)


@pytest.mark.physics_invariant
def test_the_chemistry_dissolves_into_the_ocean_melt_alone():
    """With nodes 6 and 7 in the mush at 0.2 and 0.4, the liquid nodes hold 6
    of the 6.6 node masses of melt, so of Phi_global = 0.825 the ocean melt is
    0.75 of the mantle. The step reports it, the chemistry sees it for the
    length of its solve only, and the next step takes its concentration on it."""
    from proteus.outgas.layer_trapping import ocean_melt_for_chemistry, ocean_melt_fraction

    config = _config(melt_log10visc=30.0)
    interior = _interior(_X_FREEZE)
    hf_row = _hf_row(_X_FREEZE)
    run_trapping(config, hf_row, _hf_all(), interior)
    assert hf_row['trap_Phi_ocean'] == pytest.approx(0.825 * 6.0 / 6.6, rel=1e-12)
    assert hf_row['trap_Phi_ocean'] == pytest.approx(0.75, rel=1e-12)
    assert ocean_melt_fraction(0.5, np.zeros(3), np.ones(3), 0.5) == pytest.approx(0.0, abs=0.0)

    with ocean_melt_for_chemistry(config, hf_row):
        assert hf_row['Phi_global'] == pytest.approx(0.75, rel=1e-12)
    assert hf_row['Phi_global'] == pytest.approx(0.825, rel=1e-12)
    with pytest.raises(RuntimeError), ocean_melt_for_chemistry(config, hf_row):
        raise RuntimeError('solver failed')
    assert hf_row['Phi_global'] == pytest.approx(0.825, rel=1e-12)
    front = SimpleNamespace(outgas=SimpleNamespace(trap_mode='front'))
    with ocean_melt_for_chemistry(front, hf_row):
        assert hf_row['Phi_global'] == pytest.approx(0.825, rel=1e-12)
    unset = dict(hf_row, trap_Phi_ocean=float('nan'))
    with ocean_melt_for_chemistry(config, unset):
        assert unset['Phi_global'] == pytest.approx(0.825, rel=1e-12)
    # A fresh row holds 0 in both columns, which no layer step wrote, and leaves the
    # solve the global melt; a step whose melt is all in the mush gives it none.
    fresh_row = dict(hf_row, trap_Phi_ocean=0.0, trap_n_mush=0.0)
    with ocean_melt_for_chemistry(config, fresh_row):
        assert fresh_row['Phi_global'] == pytest.approx(0.825, rel=1e-12)
    all_mush = dict(hf_row, trap_Phi_ocean=0.0, trap_n_mush=8.0)
    with ocean_melt_for_chemistry(config, all_mush):
        assert all_mush['Phi_global'] == pytest.approx(0.0, abs=0.0)

    # The next step's concentration is the dissolved mass over the ocean melt:
    # node 5 enters the mush and buries C' F m with C' = liquid / (0.75 M).
    x = _X_FREEZE.copy()
    x[5] = 0.3
    interior.phi = x
    liquid = 6.0e20
    row = dict(hf_row, Time=3.0e4, Phi_global=float(np.mean(x)), H2O_kg_liquid=liquid)
    before = row['H2O_kg_trapped']
    run_trapping(config, row, pd.DataFrame([hf_row]), interior)
    # The node's total, as the melt cannot drain: pore crystals grown in the step stay there.
    c_ocean = liquid / (0.75 * _M_MANTLE)
    rec = interior.trap_record
    node5 = rec.pore['H2O'][5] + rec.crystal['H2O'][5]
    assert node5 == pytest.approx(c_ocean * (0.5 + 0.5 * _D_H2O) * _M_NODE, rel=1e-12)
    c_global = liquid / (0.825 * _M_MANTLE)

    assert abs(node5 - c_global * (0.5 + 0.5 * _D_H2O) * _M_NODE) > 0.05 * (
        row['H2O_kg_trapped'] - before
    )

    # A previous row whose ocean melt the helpfile stored as 0, because no layer
    # step set it, takes the concentration on the global melt instead. A new
    # record buries its mush at first sight, node 5 at its own x = 0.3.
    unset_prev = dict(_hf_row(_X_FREEZE), trap_Phi_ocean=0.0)
    fresh = _interior(x)
    again = _hf_row(x, time=3.0e4, H2O_kg_liquid=liquid)
    run_trapping(config, again, pd.DataFrame([unset_prev]), fresh)
    expected = c_global * 0.3 * _M_NODE
    assert fresh.trap_record.pore['H2O'][5] == pytest.approx(expected, rel=1e-12)
    assert abs(fresh.trap_record.pore['H2O'][5] - c_ocean * 0.3 * _M_NODE) > 0.05 * expected


@pytest.mark.physics_invariant
def test_an_iteration_without_a_layer_step_leaves_the_chemistry_the_global_melt():
    """A row carries the ocean melt and the mush count of the last layer step.
    An iteration whose trapping takes no step, as in the initialisation stage,
    clears both before it returns, so the chemistry solves on the global melt,
    0.825 of the mantle. Left set, the ocean melt would hand the solve the
    melt of an earlier step, and the mush count alone would hand it none."""
    from proteus.outgas.layer_trapping import ocean_melt_for_chemistry

    config = _config()
    for stale in ((0.75, 2.0), (0.0, 2.0), (0.75, 0.0)):
        row = dict(_hf_row(_X_FREEZE), trap_Phi_ocean=stale[0], trap_n_mush=stale[1])
        step = run_trapping(config, row, _hf_all(), _interior(_X_FREEZE), init_stage=True)
        assert step is None, stale
        assert row['trap_Phi_ocean'] == pytest.approx(0.0, abs=0.0), stale
        assert row['trap_n_mush'] == pytest.approx(0.0, abs=0.0), stale
        with ocean_melt_for_chemistry(config, row):
            assert row['Phi_global'] == pytest.approx(0.825, rel=1e-12), stale


@pytest.mark.physics_invariant
def test_the_layer_diagnostics_describe_the_floor_exits_and_the_thickest_mush_layer():
    """Node 6 freezes after one step in the mush while node 7 stays: one node
    leaves through the floor after 1e4 yr, having drained, and node 7 alone is
    the thickest mush layer, whose base, thickness and solid density set the
    front speed and its Courant number. For water the crystals do not take,
    the node's trapped fraction is the water it locked over C m, and the
    return is the negative net move."""
    from proteus.outgas.trap_bookkeeping import front_speed

    config = _config()
    config.outgas.D_const_H2O = 0.0
    interior = _interior(_X_FREEZE)
    first = _hf_row(_X_FREEZE)
    run_trapping(config, first, _hf_all(), interior)
    x = _X_FREEZE.copy()
    x[6] = 0.0
    interior.phi = x
    row = dict(first, Time=3.0e4, Phi_global=float(np.mean(x)))
    run_trapping(config, row, pd.DataFrame([first]), interior)

    r = np.linspace(3.5e6, 6.3e6, _N + 1)
    rho_base = 0.5 * (
        np.linspace(4200.0, 3800.0, _N + 1)[7] + np.linspace(4200.0, 3800.0, _N + 1)[8]
    )
    dt_s = 1.0e4 * secs_per_year
    v = front_speed(_M_MANTLE * (first['Phi_global'] - row['Phi_global']), r[7], rho_base, dt_s)
    assert int(row['trap_n_exited']) == 1
    assert row['trap_n_mush'] == pytest.approx(1.0, rel=0.0)
    assert int(row['trap_n_front']) == 1
    assert row['trap_L_front'] == pytest.approx(r[8] - r[7], rel=1e-12)
    assert row['trap_t_res'] == pytest.approx(1.0e4, rel=1e-12)
    assert row['trap_frac_bound'] == pytest.approx(0.0, abs=0.0)
    assert row['trap_v_front'] == pytest.approx(v, rel=1e-3)
    assert row['trap_front_courant'] == pytest.approx(v * dt_s / (r[8] - r[7]), rel=1e-3)
    assert row['trap_w_matrix_over_vf'] == pytest.approx(0.0, abs=0.0)
    assert row['trap_n_substeps'] >= 1.0
    locked = interior.trap_record.crystal['H2O'][6]
    assert row['trap_F_tl'] == pytest.approx(locked / (_C_H2O * _M_NODE), rel=1e-9)
    assert 0.0 < row['trap_F_tl'] < 0.2
    assert row['trap_kg_returned'] == pytest.approx(max(-row['trap_kg_step'], 0.0), rel=1e-12)
    assert row['trap_Phi_ocean'] == pytest.approx(0.8 * 6.0 / 6.4, rel=1e-12)


@pytest.mark.physics_invariant
def test_a_set_mush_viscosity_sets_the_matrix_time_of_the_mush_layer():
    """``trap_mush_log10visc = 21`` gives the matrix time of the thickest mush
    layer, nodes 6 and 7, as 1e21 Pa s over |drho| g L, with drho 400 kg m-3
    and g the mean of their gravities; the solid viscosity of 1e20 Pa s it
    replaces would make it 10 times shorter."""
    config = _config()
    config.outgas.trap_mush_log10visc = 21.0
    hf_row = _hf_row(_X_FREEZE)
    run_trapping(config, hf_row, _hf_all(), _interior(_X_FREEZE))
    g = np.linspace(10.5, 9.8, 2 * _N + 1)[1::2]
    length = 2.0 * 3.5e5
    expected = 1.0e21 / (400.0 * float(np.mean(g[6:])) * length) / secs_per_year
    assert hf_row['trap_tau_s'] == pytest.approx(expected, rel=1e-6)
    assert abs(hf_row['trap_tau_s'] - 0.1 * expected) > 0.5 * expected


@pytest.mark.physics_invariant
def test_a_step_that_buries_more_than_it_returns_still_reports_the_return():
    """Nodes 4 and 5 enter the mush while nodes 6 and 7 drain back to the
    ocean: the step buries more than it returns, and ``trap_kg_returned`` holds
    the return, which escape and the desiccation check read. A return taken
    from the net move would be 0 on this step."""
    config = _config()
    first = _hf_row(_X_FREEZE)
    interior = _interior(_X_FREEZE)
    run_trapping(config, first, _hf_all(), interior)
    x = _X_FREEZE.copy()
    x[4:6] = 0.3
    interior.phi = x
    row = dict(first, Time=3.0e4, Phi_global=float(np.mean(x)))
    step = run_trapping(config, row, pd.DataFrame([first]), interior)
    assert row['trap_kg_step'] > 0.0
    assert row['trap_kg_returned'] > 0.0
    assert row['trap_kg_returned'] == pytest.approx(sum(step.returned_kg.values()), rel=1e-12)
    assert trapping_returned_mass(row)
    # Discrimination: no species has a negative net move.
    assert all(kg > 0.0 for kg in step.trapped_kg.values())


@pytest.mark.physics_invariant
def test_the_mush_drains_under_the_solvers_separation_buoyancy():
    """The step takes ``separation_buoyancy`` from the Aragog config. Under
    'solid' the melt rises on the whole density contrast and under 'mixture'
    on (1 - phi) of it, so over the same step the mush keeps less water under
    'solid'. A buoyancy fixed in the code would keep the same under both."""
    kept = {}
    for buoyancy in ('mixture', 'solid'):
        config = _config()
        config.interior_energetics.aragog.separation_buoyancy = buoyancy
        interior = _interior(_X_FREEZE)
        first = _hf_row(_X_FREEZE)
        run_trapping(config, first, _hf_all(), interior)
        row = dict(first, Time=3.0e4)
        run_trapping(config, row, pd.DataFrame([first]), interior)
        kept[buoyancy] = row['H2O_kg_trapped'] / first['H2O_kg_trapped']
    assert 0.0 < kept['solid'] < kept['mixture'] < 1.0
    assert (1.0 - kept['solid']) > 1.2 * (1.0 - kept['mixture'])


@pytest.mark.physics_invariant
def test_the_concentration_takes_the_mantle_mass_of_the_previous_solve():
    """The previous solve dissolved the water into its ocean melt, the previous
    row's mantle mass times its ocean fraction, so a mantle mass that changed
    since then does not change the concentration the burial takes. With the
    previous mantle at half the current mass, the burial is twice what the
    current mantle mass gives."""
    config = _config(melt_log10visc=30.0)
    prev = dict(_hf_row(_X_FREEZE, time=1.0e4), M_mantle=0.5 * _M_MANTLE)
    prev.update(trap_Phi_ocean=0.95, trap_n_mush=1.0)
    row = _hf_row(_X_FREEZE)
    run_trapping(config, row, pd.DataFrame([prev]), _interior(_X_FREEZE))
    c_prev = _H2O_LIQUID / (0.5 * _M_MANTLE * 0.95)
    assert row['H2O_kg_trapped'] == pytest.approx(c_prev * 0.6 * _M_NODE, rel=1e-12)
    # Discrimination: the current mantle mass gives half the burial.
    c_now = _H2O_LIQUID / (_M_MANTLE * 0.95)
    assert abs(row['H2O_kg_trapped'] - c_now * 0.6 * _M_NODE) > 0.4 * row['H2O_kg_trapped']


def _thin_surface_case(top=100.0):
    """A 79-cell mantle with a ``1.19 top`` and a ``top`` m cell at the surface, both in the mush.

    The prescribed profiles of the constructed case of the layer drainage: the
    two upper cells at a melt mass fraction of 0.395, the rest liquid, 1 cm
    grains and a matrix of 1e12 Pa s, every trapped species in the melt. The
    phase-boundary melt density of the third basic node from the top sits just
    above the solid density, so the lower mush cell is sealed in the first step.
    """
    cfg = _config()
    cfg.interior_energetics.rfront_loc = 0.4
    cfg.interior_energetics.grain_size = _COARSE_GRAIN
    cfg.outgas.trap_mush_log10visc = 12.0
    r = np.r_[np.linspace(3.48e6, _R_SURF - 2.19 * top, 78), _R_SURF - top, _R_SURF]
    volume = node_geometry(r)[0]
    x = np.r_[np.full(77, 0.8), 0.395, 0.395]
    melt_density = np.full(80, 4399.99)
    melt_density[-3:] = [4400.01, 3600.0, 3600.0]
    interior = _interior(
        x,
        radius=r,
        mass=volume * 3800.0,
        density=np.full(79, 3800.0),
        rho_solid_b=np.full(80, 4000.0),
        rho_melt_b=melt_density,
        g_b=np.full(80, _G),
    )
    row = _hf_row(x, M_mantle=float(np.sum(interior.mass)))
    species = {sp: (i + 1) * 1.0e17 for i, sp in enumerate(TRAPPED_SPECIES)}
    for name, kg in {**species, **element_masses_from_species(species)}.items():
        for where in ('total', 'liquid', 'atm', 'solid', 'trapped'):
            row[f'{name}_kg_{where}'] = kg if where in ('total', 'liquid') else 0.0
    row['Phi_global'] = float(np.average(x, weights=interior.mass))
    return cfg, interior, row, list(species)


def _thin_steps(top=100.0):
    """The start and two steps of 4000 yr of :func:`_thin_surface_case`, yielded after each.

    In the second step the lower mush cell turns from dense to buoyant melt (a
    contrast of +0.005 kg/m3 at its centre) and feeds the surface cell.
    """
    cfg, interior, row, species = _thin_surface_case(top)
    run_trapping(cfg, row, _hf_all(), interior)
    yield interior, row, species
    for contrast in (4400.01, 4399.99):
        interior.rho_melt_b[-3] = contrast
        prev = pd.DataFrame([row])
        row['Time'] += 4000.0
        run_trapping(cfg, row, prev, interior)
        yield interior, row, species


def _run_thin_case(top=100.0):
    """The state after the last step of :func:`_thin_steps`."""
    *_, last = _thin_steps(top)
    return last


def _spy(monkeypatch, **override):
    """Record each drainage of the coupled step as (duration [s], result), with ``override``."""
    calls = []

    def drain(*args, **kwargs):
        out = layer_drainage.drain_mush_layers(*args, **{**kwargs, **override})
        calls.append((args[6], out))
        return out

    monkeypatch.setattr(node_entry, 'drain_mush_layers', drain)
    return calls


def _ran_to_the_end(calls):
    """True when every recorded drainage integrated its full duration."""
    return bool(calls) and all(out.elapsed == pytest.approx(d, rel=1e-12) for d, out in calls)


@pytest.mark.physics_invariant
def test_the_record_equals_the_helpfile_after_every_step_of_a_thin_surface_cell(
    monkeypatch, caplog
):
    """Per species and per element, the record holds what the helpfile counts as trapped.

    The start, which buries the mush, and the two steps of :func:`_thin_steps`,
    in the second of which the second stage would overdraw the 100 m surface
    cell, so sub-steps are repeated. After every step the node sums equal the
    ``_kg_trapped`` columns within 1e-12 of them and nothing is reported;
    without the bound the record ends 13.6 % of what was trapped before the
    step above the helpfile.
    """
    calls = _spy(monkeypatch)
    caplog.set_level('WARNING', logger=_TRAP_LOG)
    trapped = []
    for interior, row, species in _thin_steps():
        record = {sp: interior.trap_record.trapped(sp) for sp in species}
        helpfile = [row[f'{sp}_kg_trapped'] for sp in species]
        np.testing.assert_allclose(list(record.values()), helpfile, rtol=1e-12)
        for element, kg in element_masses_from_species(record).items():
            assert kg == pytest.approx(row[f'{element}_kg_trapped'], rel=1e-12)
        trapped.append(row['H2O_kg_trapped'])
    # The mush buried water, and the second step drained part of it.
    assert 0.0 < trapped[2] < trapped[1] < row['H2O_kg_total']
    assert sum(out.repeated for _, out in calls) > 0
    assert _ran_to_the_end(calls)
    assert not caplog.records


@pytest.mark.physics_invariant
def test_the_bound_changes_nothing_where_no_second_stage_passes_the_fraction(monkeypatch):
    """Without the bound, steps that stay within it give the same record and row bit for bit.

    The 2000 m and 3000 m surface cells reach second-stage shares of 0.092
    and 0.088, below twice the sub-step fraction of 0.1, so the bound never acts and
    no sub-step is repeated: the record arrays and the helpfile row equal
    those of sub-steps with no bound on their second stage exactly. The 100 m
    cell needs the bound: without it a node ends below zero and the drainage
    stops with an error rather than clip it.
    """
    substep = layer_drainage._substep

    def unbounded(*args):
        # No bound inside the sub-step, and a share of 0 so the loop repeats nothing.
        return (*substep(*args[:-1], np.inf)[:-1], 0.0)

    for top in (2000.0, 3000.0):
        results = []
        for drain in (substep, unbounded):
            monkeypatch.setattr(layer_drainage, '_substep', drain)
            calls = _spy(monkeypatch)
            interior, row, _ = _run_thin_case(top)
            assert _ran_to_the_end(calls)
            assert not any(out.repeated for _, out in calls)
            results.append((vars(interior.trap_record), dict(row)))
        (a, row_a), (b, row_b) = results
        np.testing.assert_equal(a, b)
        np.testing.assert_equal(row_a, row_b)
        assert row_a['H2O_kg_trapped'] > 0.0
    monkeypatch.setattr(layer_drainage, '_substep', unbounded)
    with pytest.raises(RuntimeError, match='left a node at'):
        _run_thin_case(100.0)


@pytest.mark.physics_invariant
def test_a_record_apart_from_the_helpfile_is_reported(caplog):
    """A species whose record and helpfile differ beyond 1e-9 of its inventory is named.

    Water of 1e-8 of the inventory added to the record after the start is
    reported by the next coupled step, and only water. On the final state,
    each species in turn with 1e-8 of its inventory added to one node is
    reported alone, with both masses and the difference, and 1e-10 added is
    not.
    """
    caplog.set_level('WARNING', logger=_TRAP_LOG)
    steps = _thin_steps()
    interior, row, _ = next(steps)
    interior.trap_record.pore['H2O'][-2] += 1.0e-8 * row['H2O_kg_total']
    next(steps)
    assert len(caplog.records) == 1
    assert 'kg of H2O,' in caplog.records[0].getMessage()
    interior, row, _ = _run_thin_case()
    record = interior.trap_record
    caplog.clear()
    _check_record(record, row)
    assert not caplog.records
    for sp in RECORD_SPECIES:
        initial = record.pore[sp][-2]
        for extra, reported in ((1.0e-10, False), (1.0e-8, True)):
            caplog.clear()
            record.pore[sp][-2] = initial + extra * row[f'{sp}_kg_total']
            _check_record(record, row)
            held, raw = record.trapped(sp), row[f'{sp}_kg_trapped']
            expected = (
                f'Trapping: the record holds {held:.12g} kg of {sp}, the helpfile '
                f'{raw:.12g} kg, {abs(held - raw):.3g} kg apart.'
            )
            assert [r.getMessage() for r in caplog.records] == [expected] * reported
        record.pore[sp][-2] = initial


@pytest.mark.physics_invariant
def test_short_record_warns_before_the_missing_mass_enters_crystals(caplog):
    """Report each deficit above the inventory tolerance before the record takes it up."""
    caplog.set_level('WARNING', logger=_TRAP_LOG)
    steps = _thin_steps()
    interior, row, _ = next(steps)
    record = interior.trap_record
    for sp, fraction in (('H2O', 1e-8), ('CO2', 1e-10)):
        missing = fraction * row[f'{sp}_kg_total']
        assert record.pore[sp][-2] > missing
        record.pore[sp][-2] -= missing
    held, raw = record.trapped('H2O'), row['H2O_kg_trapped']
    next(steps)
    assert [r.getMessage() for r in caplog.records] == [
        f'Trapping: the record holds {held:.12g} kg of H2O, the helpfile '
        f'{raw:.12g} kg, {raw - held:.3g} kg apart.'
    ]
    for sp in ('H2O', 'CO2'):
        assert interior.trap_record.trapped(sp) == pytest.approx(
            row[f'{sp}_kg_trapped'], rel=1e-12
        )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('raw', [1e15, np.inf])
def test_an_all_liquid_record_warns_once_for_unassigned_water(caplog, raw):
    """No node can take the missing water, so the gap survives the step."""
    x = np.ones(_N)
    interior, row = _interior(x), _hf_row(x)
    run_trapping(_config(), row, _hf_all(phi=1.0), interior)
    assert np.all(interior.trap_record.phase == PHASE_LIQUID)
    current = dict(row, Time=3e4, H2O_kg_trapped=raw)
    run_trapping(_config(), current, pd.DataFrame([row]), interior)
    assert interior.trap_record.trapped('H2O') == 0.0
    assert [r.getMessage() for r in caplog.records] == [
        f'Trapping: the record holds 0 kg of H2O, the helpfile {raw:.12g} kg, {raw:.3g} kg apart.'
    ]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('excess', [False, True])
def test_full_remelt_reports_only_an_excess_in_the_initial_record(caplog, excess):
    """The return empties both stores even if the record holds twice the available mass."""
    config = _config(melt_log10visc=30.0)
    interior, row = _interior(_X_FREEZE), _hf_row(_X_FREEZE)
    run_trapping(config, row, _hf_all(), interior)
    held = interior.trap_record.trapped('H2O')
    raw = row['H2O_kg_trapped'] / (2 if excess else 1)
    assert raw > 0.0
    interior.phi = np.ones(_N)
    current = dict(row, Time=3e4, Phi_global=1.0, H2O_kg_trapped=raw)
    run_trapping(config, current, pd.DataFrame([row]), interior)
    assert interior.trap_record.trapped('H2O') == current['H2O_kg_trapped'] == 0.0
    assert [r.getMessage() for r in caplog.records] == [
        f'Trapping: the record holds {held:.12g} kg of H2O, the helpfile '
        f'{raw:.12g} kg, {held - raw:.3g} kg apart.'
    ] * excess


@pytest.mark.physics_invariant
@pytest.mark.parametrize('raw', [-1.0, np.nan])
def test_first_burial_reports_invalid_trapped_water_before_replacement(caplog, raw):
    """The first burial replaces the invalid mass with a positive mass."""
    row = _hf_row(_X_FREEZE, H2O_kg_trapped=raw)
    run_trapping(_config(), row, _hf_all(), _interior(_X_FREEZE))
    assert row['H2O_kg_trapped'] > 0.0
    assert len(caplog.records) == 1
    assert f'{raw:.12g} kg of H2O' in caplog.records[0].getMessage()


@pytest.mark.physics_invariant
def test_crystals_take_up_water_from_freezing_without_profiles_quietly(caplog):
    """The next step with profiles assigns the crystals their share of the water."""
    config = _config(melt_log10visc=30.0)
    interior, row = _interior(_X_FREEZE), _hf_row(_X_FREEZE)
    run_trapping(config, row, _hf_all(), interior)
    density = interior.rho_solid_b
    interior.rho_solid_b = None
    interior.phi = _X_FREEZE.copy()
    interior.phi[-2:] -= 0.1
    frozen = dict(row, Time=3e4, Phi_global=float(np.mean(interior.phi)))
    step = run_trapping(config, frozen, pd.DataFrame([row]), interior)
    assert step.branch == BRANCH_FALLBACK
    assert frozen['H2O_kg_trapped'] > interior.trap_record.trapped('H2O') > 0.0
    interior.rho_solid_b = density
    caplog.clear()
    current = dict(frozen, Time=4e4)
    run_trapping(config, current, pd.DataFrame([frozen]), interior)
    assert interior.trap_record.trapped('H2O') == pytest.approx(frozen['H2O_kg_trapped'])
    assert not caplog.records


def _empty_record():
    """One mush node with no trapped mass."""
    return NodeRecord.initial(np.array([PHASE_MUSH]), np.array([0.3]), np.array([0.3]), 0.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('bad', [-1.0, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('in_record', [True, False])
def test_a_record_or_helpfile_mass_that_is_not_a_mass_is_reported(caplog, bad, in_record):
    """Check the raw gap in kg even when the other reservoir is empty."""
    caplog.set_level('WARNING', logger=_TRAP_LOG)
    record, row = _empty_record(), {'CO2_kg_total': 1.0e17, 'CO2_kg_trapped': 0.0}
    _check_record(record, row)
    assert record.trapped('CO2') == 0.0
    assert not caplog.records
    held, raw = (bad, 0.0) if in_record else (0.0, bad)
    record.pore['CO2'][0] = held
    _check_record(record, {**row, 'CO2_kg_trapped': raw})
    assert [r.getMessage() for r in caplog.records] == [
        f'Trapping: the record holds {held:.12g} kg of CO2, the helpfile '
        f'{raw:.12g} kg, {abs(held - raw):.3g} kg apart.'
    ]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('total', [0.0, -1e28, np.inf, -np.inf, np.nan, 1e17])
def test_record_tolerance_uses_only_valid_inventories(caplog, total):
    """Check gaps on both sides of 1e-9 of the largest valid mass in kg."""
    caplog.set_level('WARNING', logger=_TRAP_LOG)
    record, row = _empty_record(), {}
    record.pore['CO2'][0] = 1e15
    scale = 1e17 if total > 0 and np.isfinite(total) else 1e15
    row['CO2_kg_total'] = total
    for relative, count in [(5e-10, 0), (2e-9, 1)]:
        caplog.clear()
        row['CO2_kg_trapped'] = 1e15 - relative * scale
        _check_record(record, row)
        assert len(caplog.records) == count
        assert all('kg of CO2,' in r.getMessage() for r in caplog.records)


@pytest.mark.physics_invariant
def test_trapped_mass_check_without_an_inventory(caplog):
    """The larger trapped mass sets the scale when the inventory is absent."""
    caplog.set_level('WARNING', logger=_TRAP_LOG)
    record, row = _empty_record(), {}
    _check_record(record, row)
    assert not caplog.records
    for held, reported in ((1.0, 2.0), (2.0, 1.0)):
        record.pore['CO2'][0] = held
        row['CO2_kg_trapped'] = reported
        _check_record(record, row, rtol=0.5)
        assert not caplog.records
        _check_record(record, row, rtol=0.499)
        assert len(caplog.records) == 1 and 'kg of CO2,' in caplog.records[0].getMessage()
        caplog.clear()
    record.pore['CO2'][0] = -1.0
    _check_record(record, {**row, 'CO2_kg_trapped': -1.0})
    assert len(caplog.records) == 1 and 'kg of CO2,' in caplog.records[0].getMessage()


@pytest.mark.physics_invariant
def test_an_emptied_record_with_rounding_left_in_the_helpfile_is_not_reported(caplog):
    """After a full remelt, rounding left in a ``_kg_trapped`` column is no difference.

    The record of every node is empty, and each column holds 4e-20 of the
    species inventory, the rounding left when a reservoir of 1e13 kg is
    returned. Measured against the inventory, nothing is reported.
    """
    caplog.set_level('WARNING', logger=_TRAP_LOG)
    record, row = _empty_record(), {}
    for sp in RECORD_SPECIES:
        row[f'{sp}_kg_total'] = 1e17
        row[f'{sp}_kg_trapped'] = 4.0e-20 * row[f'{sp}_kg_total']
    assert all(record.trapped(sp) == 0.0 < row[f'{sp}_kg_trapped'] for sp in RECORD_SPECIES)
    _check_record(record, row)
    assert not caplog.records


# Fraction: trapped water [kg], maximum relative record gap [1], retries.
# Regenerate with pytest -s tests/integration/test_layer_drainage_reference.py.
_FINE_STEPS = {
    0.003: (10226348921237.6, 1.0325074129013956e-14, 0),
    0.001: (10226348480359.992, 5.440092820663267e-15, 0),
    0.0003: (10226348433074.822, 8.43769498715119e-15, 0),
}


def _thin_convergence(monkeypatch, *, use_reference):
    """Check all six fractions, with stored or freshly calculated fine steps."""
    fractions = [layer_drainage.SUBSTEP_FRACTION, 0.03, 0.01, *_FINE_STEPS]
    water, worst, repeats = [], [], []
    for fraction in fractions:
        if use_reference and fraction in _FINE_STEPS:
            kg, gap, count = _FINE_STEPS[fraction]
            water.append(kg)
            worst.append(gap)
            repeats.append(count)
            continue
        budget = {} if fraction == fractions[0] else {'max_substeps': 10**6}
        calls = _spy(monkeypatch, substep_fraction=fraction, **budget)
        gaps = []
        for interior, row, species in _thin_steps():
            record = interior.trap_record
            gaps.append([record.trapped(sp) / row[f'{sp}_kg_trapped'] - 1.0 for sp in species])
        assert _ran_to_the_end(calls)
        water.append(row['H2O_kg_trapped'])
        worst.append(np.max(np.abs(gaps)))
        repeats.append(sum(out.repeated for _, out in calls))
    error = np.abs(np.array(water[:-1]) / water[-1] - 1.0)
    assert repeats == [1, 1, 0, 0, 0, 0]
    assert np.all(np.isfinite(error)) and np.all(np.isfinite(worst))
    assert error[0] < 4.0e-5
    assert np.all(np.diff(error) < 0.0)
    assert np.max(worst) < 1.0e-12
    order = np.diff(np.log(error)) / np.diff(np.log(fractions[:-1]))
    assert np.all((1.4 < order[:2]) & (order[:2] < 1.6))
    assert np.all((1.9 < order[2:]) & (order[2:] < 2.3))

    return fractions, water, worst, repeats, error


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_thin_cell_case_converges_with_the_sub_step(monkeypatch, validation_plot):
    """Measure consecutive orders for trapped water in the 100 m surface case.

    Against a fraction of 0.0003, the first two intervals give orders of
    1.51 and 1.45. Only the finer runs without retries approach second order.
    """
    fractions, _, worst, _, error = _thin_convergence(monkeypatch, use_reference=True)
    np.testing.assert_array_equal(fractions, [0.1, 0.03, 0.01, 0.003, 0.001, 0.0003])

    def figure():
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.2))
        x = np.array(fractions[:-1])
        ax1.loglog(x, error, 'o-', mfc='none', label='layer drainage')
        ax1.loglog(x, error[1] * (x / 0.03) ** 2, '--', label='second order')
        ax1.axhline(4.0e-5, color='C2', alpha=0.5, label='tolerance')
        ax1.set_ylim(1.0e-9, 1.0e-2)
        ax1.set_ylabel('error in water')
        ax1.legend(fontsize=8, loc='lower right')
        ax2.loglog(fractions, np.maximum(worst, 1e-14), 'o-', mfc='none')
        ax2.axhline(1.0e-12, color='C2', alpha=0.5)
        ax2.set_ylim(3.0e-15, 1.0e-11)
        ax2.set_ylabel('record error')
        for ax in (ax1, ax2):
            ax.set_xlabel('sub-step fraction')
            ax.minorticks_off()
        fig.tight_layout()
        fig.canvas.draw()
        box = ax1.get_legend().get_window_extent()
        for line in ax1.get_lines()[:2]:
            points = line.get_transform().transform(line.get_xydata())
            assert box.count_contains(points) == 0, line.get_label()
        return fig

    validation_plot(figure, 'layer_drainage_thin_cell_convergence')


def _two_steps(config, **interior_overrides):
    """A first layer step on ``_X_FREEZE`` and a second 1e4 yr later on the same profile."""
    first = _hf_row(_X_FREEZE)
    interior = _interior(_X_FREEZE, **interior_overrides)
    run_trapping(config, first, _hf_all(), interior)
    row = dict(first, Time=3.0e4)
    step = run_trapping(config, row, pd.DataFrame([first]), interior)
    return row, step, interior


@pytest.mark.physics_invariant
def test_the_mush_mixes_with_the_ocean_with_the_solvers_eddy_diffusivity():
    """With ``trap_mixing`` on, the two mush nodes under the ocean take up water from it
    at the solver's eddy diffusivity, 100 m2/s here: the second step moves more water
    into the solid than without mixing, and every species and element total still closes.
    The record holds what the helpfile counts as trapped."""
    kappa = np.full(_N + 1, 100.0)
    row, step, interior = _two_steps(_config(mixing=True), eddy_diff_b=kappa)
    plain, plain_step, _ = _two_steps(_config(), eddy_diff_b=kappa)
    assert step.trapped_kg['H2O'] > plain_step.trapped_kg['H2O']
    assert row['H2O_kg_trapped'] > plain['H2O_kg_trapped']
    for name in ('H2O', 'H', 'O'):
        assert row[f'{name}_kg_liquid'] + row[f'{name}_kg_solid'] == pytest.approx(
            row[f'{name}_kg_total'], rel=1e-12
        )
    assert interior.trap_record.trapped('H2O') == pytest.approx(
        row['H2O_kg_trapped'], rel=1e-12
    )


@pytest.mark.physics_invariant
def test_fast_mixing_leaves_the_mush_at_the_oceans_new_concentration():
    """At 1e9 m2/s the two mush nodes mix with the ocean within seconds of the 1e4 yr
    step, so they end at the melt concentration the ocean is left with: the water the
    helpfile keeps in the melt over the melt mass the step reports. The water the mush
    takes up leaves the ocean in the same step. An ocean held at its start leaves the
    mush about 35 % richer than that."""
    row, step, interior = _two_steps(_config(mixing=True), eddy_diff_b=np.full(_N + 1, 1.0e9))
    left = row['H2O_kg_liquid'] / step.melt_mass
    mush = interior.trap_record.species_profile('H2O')[6:] / interior.mass[6:]
    np.testing.assert_allclose(mush, left, rtol=1e-6)
    assert 'H2O' not in step.supply_capped


@pytest.mark.physics_invariant
def test_the_mush_mixes_with_the_melt_the_ocean_has_now():
    """The ocean's melt falls from the whole mantle to 0.6 of it in one step: two nodes
    enter the mush, six stay liquid at a melt fraction of 0.8. With fast mixing and no
    partitioning the mush ends at the mass fraction of the liquid nodes, their melt
    fraction times the water left in the melt over the melt the ocean has now.
    Discrimination: on the melt of the previous solve the mush ends 1.67 times lower."""
    config = _config(mixing=True, melt_log10visc=30.0)
    config.outgas.D_const_H2O = 0.0
    molten, x = np.ones(_N), np.array([0.8] * 6 + [0.3, 0.3])
    interior = _interior(molten, eddy_diff_b=np.full(_N + 1, 1.0e9))
    first = _hf_row(molten)
    run_trapping(config, first, _hf_all(phi=1.0), interior)
    interior.phi = x
    row = dict(first, Time=3.0e4, Phi_global=float(np.mean(x)))
    step = run_trapping(config, row, pd.DataFrame([first]), interior)
    assert row['trap_Phi_ocean'] == pytest.approx(0.6, rel=1e-12)
    liquid = 0.8 * row['H2O_kg_liquid'] / (0.6 * _M_MANTLE)
    mush = interior.trap_record.species_profile('H2O')[6:] / interior.mass[6:]
    np.testing.assert_allclose(mush, liquid, rtol=1e-6)
    assert step.melt_mass == pytest.approx(_M_MANTLE, rel=1e-12)
    assert row['H2O_kg_liquid'] + row['H2O_kg_solid'] == pytest.approx(
        row['H2O_kg_total'], rel=1e-12
    )


def test_mixing_without_an_eddy_diffusivity_warns_once_and_leaves_the_mush_alone(caplog):
    """An interior that gives no eddy diffusivity turns the mixing off, with one warning
    for the run, and the step is the step without mixing."""
    caplog.set_level(logging.WARNING, logger='fwl.proteus.outgas.trap_bookkeeping')
    _FALLBACK_LOGGED.discard('mixing absent')
    row, _, _ = _two_steps(_config(mixing=True))
    plain, _, _ = _two_steps(_config())
    warned = [r for r in caplog.records if 'eddy diffusivity' in r.getMessage()]
    assert len(warned) == 1
    assert row['H2O_kg_trapped'] == plain['H2O_kg_trapped']
