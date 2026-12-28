"""Unit tests for a column that cannot set the energy balance.

Covers ``nonphysical_column`` (the AGNI column check, including the AGNI fill
value for a non-finite SOCRATES flux) and ``carry_converged_fluxes`` with its
wiring through ``run_atmosphere``: such a column takes F_atm, F_olr, F_sct and
the albedo of the last converged solve, the surface keeps the offset of the
recorded skin solve (under a layer from convection its heat flux), and the run stops at the ``ATMOS_NONPHYSICAL_MAX``-th such
column since the last converged solve, or at once when no converged solve exists
to carry from. A rejected column without such a fault carries for the first
``ATMOS_REJECTED_CARRY_MAX`` solves in a row, and up to ``ATMOS_REJECTED_NEAR_MAX`` while
T_magma stays within ``ATMOS_REJECTED_NEAR_DT`` of the last converged solve, not under a
live lid. The restore of a resume is checked against the live run.

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import proteus.atmos_clim.agni as agni_mod
import proteus.atmos_clim.wrapper as atmos_wrapper
from proteus.atmos_clim.common import Atmos_t
from proteus.atmos_clim.flux_slope import first_heat_loss
from proteus.atmos_clim.surface_skin import update_surface_skin
from proteus.utils.helper import ReadStatus

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

FILL = 1.0  # AGNI FILL_FINITE_FLUX at the AGNI version PROTEUS pins
D_SKIN, K_SKIN = 0.01, 2.0  # m, W m-1 K-1
REJECTED_FLUX_RTOL = 0.15  # largest relative error of the flux written on a rejected solve
LONG_GAP_RTOL = 0.05  # the same over a long gap in which T_magma hardly moves


# ---------------------------------------------------------------------------
# nonphysical_column
# ---------------------------------------------------------------------------


def _fake_jl(fill):
    """Stand-in for juliacall that exposes only the AGNI fill value."""
    return SimpleNamespace(
        AGNI=SimpleNamespace(
            energy=SimpleNamespace(radtrans=SimpleNamespace(FILL_FINITE_FLUX=fill))
        )
    )


def _column(lw_top, sw_top=(3.0, 3.0)):
    """Struct with the upward band fluxes AGNI keeps, top level first."""
    lw, sw = np.asarray(lw_top, dtype=float), np.asarray(sw_top, dtype=float)
    return SimpleNamespace(
        band_u_lw=np.vstack([lw, lw + 10.0]), band_u_sw=np.vstack([sw, sw + 1.0])
    )


def test_nonphysical_column_accepts_a_healthy_column(monkeypatch):
    """Finite, positive fluxes with no band at the fill value give no reason; the
    same column with 1 band at the fill value gives one."""
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl(FILL))
    reason = agni_mod.nonphysical_column(_column([120.0, 140.0]), 240.0, 260.0, 3.0, 4085.0)
    assert reason == ''
    assert agni_mod.nonphysical_column(_column([FILL, 140.0]), 240.0, 260.0, 3.0, 4085.0)


def test_nonphysical_column_flags_every_band_at_the_fill_value(monkeypatch):
    """The pure-steam state at 270 bar: SOCRATES returns NaN in every band and
    AGNI stores its fill value, so F_olr equals the band count."""
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl(FILL))
    col = _column(np.full(64, FILL), np.full(64, 0.5))
    reason = agni_mod.nonphysical_column(col, -130.0, 64.0, 32.0, 2100.0)
    assert reason.startswith('64 longwave and 0 shortwave bands')
    assert 'fill value 1 W m-2' in reason


def test_nonphysical_column_reads_the_fill_value_from_agni(monkeypatch):
    """A changed AGNI constant moves the test with it: bands at 7 are flagged
    under a fill of 7, and bands at 1 are then ordinary fluxes."""
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl(7.0))
    assert agni_mod.nonphysical_column(_column([1.0, 1.0]), 50.0, 2.0, 3.0, 2000.0) == ''
    reason = agni_mod.nonphysical_column(_column([7.0, 9.0]), 50.0, 16.0, 3.0, 2000.0)
    assert reason.startswith('1 longwave')


@pytest.mark.parametrize('band', [math.nextafter(FILL, 2.0), math.nextafter(FILL, 0.0)])
def test_nonphysical_column_takes_only_the_exact_fill_value(monkeypatch, band):
    """A band 1 ulp off the fill value is an ordinary flux; the exact value is not."""
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl(FILL))
    assert agni_mod.nonphysical_column(_column([band, 5.0]), 5.0, 6.0, 3.0, 2000.0) == ''
    assert agni_mod.nonphysical_column(_column([FILL, 5.0]), 5.0, 6.0, 3.0, 2000.0)


def test_nonphysical_column_flags_a_shortwave_band_at_the_fill_value(monkeypatch):
    """The shortwave bands at the top are checked as well as the longwave ones."""
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl(FILL))
    reason = agni_mod.nonphysical_column(
        _column([5.0, 6.0], [FILL, 2.0]), 9.0, 11.0, 3.0, 2000.0
    )
    assert reason.startswith('0 longwave and 1 shortwave')
    assert agni_mod.nonphysical_column(_column([5.0, 6.0]), 9.0, 11.0, 3.0, 2000.0) == ''


@pytest.mark.parametrize(
    'values, start',
    [
        ((math.nan, 10.0, 1.0, 2000.0), 'not finite: F_atm'),
        ((5.0, math.inf, 1.0, 2000.0), 'not finite: F_olr'),
        ((5.0, 10.0, math.nan, 2000.0), 'not finite: F_sct'),
        ((5.0, 10.0, 1.0, math.nan), 'not finite: T_surf'),
        ((5.0, 10.0, 1.0, 0.0), 'T_surf 0 K'),
        ((5.0, 0.0, 1.0, 2000.0), 'F_olr 0 W m-2'),
    ],
)
def test_nonphysical_column_flags_values_that_cannot_be_used(monkeypatch, values, start):
    """Each non-finite value, and T_surf or F_olr not above 0, is named; the
    band check never runs on such a column."""
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl(FILL))
    reason = agni_mod.nonphysical_column(_column([5.0, 6.0]), *values)
    assert reason.startswith(start)
    assert 'bands' not in reason


def test_nonphysical_column_allows_a_negative_net_flux(monkeypatch):
    """A planet that absorbs more than it emits has F_atm < 0; that alone is physical."""
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl(FILL))
    assert agni_mod.nonphysical_column(_column([5.0, 6.0]), -40.0, 11.0, 3.0, 300.0) == ''
    assert agni_mod.nonphysical_column(_column([5.0, 6.0]), -40.0, 0.0, 3.0, 300.0)


# ---------------------------------------------------------------------------
# carry_converged_fluxes through run_atmosphere
# ---------------------------------------------------------------------------


def _config(
    surf_state='skin', surface_d=D_SKIN, interior='aragog', log10visc=-1.0, law='follow'
):
    """Config with the fields ``run_atmosphere`` reads for an AGNI call."""
    return SimpleNamespace(
        atmos_clim=SimpleNamespace(
            module='agni',
            albedo_pl=0.0,
            rayleigh=False,
            cloud_enabled=False,
            surf_state=surf_state,
            surface_d=surface_d,
            surface_k=K_SKIN,
            surface_convection_coefficient=0.089,
        ),
        interior_energetics=SimpleNamespace(
            module=interior,
            melt_viscosity='constant',
            melt_log10visc=log10visc,
            surface_flux_law=law,
        ),
    )


def _row(T_magma=4086.7):
    """Helpfile row before the atmosphere call."""
    return {
        'Time': 1.0e6,
        'T_magma': T_magma,
        'T_surf': T_magma - 1.0,
        'boundary_layer_thickness': D_SKIN,
        'boundary_layer_conductivity': K_SKIN,
        'M_planet': 5.0e25,
        'P_surf': 100.0,
        'F_int': 240.0,
        'F_atm': 240.0,
        'F_atm_slope': 0.0,
        'F_atm_T_magma': 0.0,
        'F_olr': 260.0,
        'F_sct': 3.0,
        'axial_period': 86400.0,
        'atm_kg_per_mol': 0.018,
        'R_int': 1.0e7,
        'R_star': 6.96e8,
        'F_ins': 30.0,
        'separation': 4.7e11,
        'semimajorax': 4.7e11,
        'eccentricity': 0.0,
        'gravity': 30.0,
        **{key: 1.1e7 for key in ('R_obs', 'R_xuv')},
        **{key: 1.0e-3 for key in ('p_obs', 'p_xuv')},
        **{key: 1500.0 for key in ('T_obs', 'T_xuv')},
        **{key: 30.0 for key in ('g_obs', 'g_xuv')},
    }


def _albedo(F_atm):
    """Albedo of the stand-in solve [1]: another value for each flux, below 1."""
    return abs(F_atm) / (abs(F_atm) + 5.0e3)


def _solve(F_atm, converged=True, nonphysical='', T_magma=4086.7, F_olr=None):
    """Module output of one AGNI call, with a surface on the skin balance."""
    return {
        'F_atm': F_atm,
        'F_olr': F_olr if F_olr is not None else F_atm + 20.0,
        'F_sct': 0.05 * abs(F_atm),
        'albedo': _albedo(F_atm),
        'T_surf': T_magma - F_atm * D_SKIN / K_SKIN,
        'agni_converged': converged,
        'atm_nonphysical': nonphysical,
    }


def _run(atmos_o, hf_row, out, tmp_path, hf_all=None, **config):
    """One ``run_atmosphere`` call that returns ``out`` as the AGNI output. Without ``hf_all``, the
    committed rows are those of the earlier calls with this struct."""
    if hf_all is None and atmos_o.committed:
        hf_all = pd.DataFrame(atmos_o.committed)
    if config.get('law', 'follow') == 'follow':
        out = {'F_atm_slope': 4.0 * abs(out['F_olr']) / hf_row['T_magma'], **out}
        out = {'F_atm_T_magma': hf_row['T_magma'], **out}
    with (
        patch('proteus.atmos_clim.agni.update_agni_atmos', side_effect=lambda a, *_, **__: a),
        patch('proteus.atmos_clim.agni.run_agni', return_value=(atmos_o._atm, dict(out))),
    ):
        atmos_wrapper.run_atmosphere(
            atmos_o,
            _config(**config),
            {'output': str(tmp_path)},
            {'total': 5},
            [1.0],
            [1.0],
            False,
            hf_all,
            hf_row,
        )
    atmos_o.committed.append(dict(hf_row))


def _atmos():
    """Fresh atmosphere struct, as at the start of a run or a resume."""
    atmos_o = Atmos_t()
    atmos_o._atm = object()
    atmos_o.committed = []
    return atmos_o


FILLED = '64 longwave and 0 shortwave bands at the top hold the AGNI fill value'


@pytest.mark.physics_invariant
def test_run_atmosphere_carries_the_fluxes_over_a_filled_column(tmp_path):
    """The failing-first case: a filled, rejected column (F_olr = band count,
    F_atm < 0) must not reach the row; F_atm, F_olr, F_sct and the albedo come
    from the last converged solve and the surface keeps that solve's offset
    T_magma - T_surf at this step's T_magma."""
    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(243.93), tmp_path)
    assert hf_row['atm_converged'] == 1
    assert hf_row['atm_fluxes_carried'] == 0.0

    hf_row['T_magma'] = 4086.47
    _run(atmos_o, hf_row, _solve(-130.0, False, FILLED, F_olr=64.0), tmp_path)
    assert hf_row['F_atm'] == pytest.approx(243.93, rel=1e-12)
    assert hf_row['F_olr'] == pytest.approx(263.93, rel=1e-12)
    assert hf_row['F_sct'] == pytest.approx(0.05 * 243.93, rel=1e-12)
    assert hf_row['bond_albedo'] == pytest.approx(_albedo(243.93), rel=1e-12)
    assert hf_row['F_net'] == pytest.approx(240.0 - 243.93, rel=1e-9)
    # the recorded offset is 243.93 d/k = 1.21965 K, applied at this step's T_magma
    assert hf_row['T_surf'] == pytest.approx(4086.47 - 243.93 * D_SKIN / K_SKIN, rel=1e-12)
    assert atmos_o.fluxes_converged['surface_offset'] == pytest.approx(1.21965, rel=1e-9)
    assert hf_row['atm_converged'] == -1
    assert hf_row['atm_fluxes_carried'] == 1
    assert atmos_o.converged is False
    assert atmos_o.nonphysical_iters == 1
    assert 'atm_nonphysical' not in hf_row


@pytest.mark.physics_invariant
def test_rows_keep_the_mass_factor_of_the_last_converged_column(tmp_path):
    """The gas mass factor is 0, no record, until a column has converged. A row with a rejected column
    keeps the factor and the flag of the last converged one, also over several steps."""
    atmos_o, hf_row = _atmos(), _row() | {'atm_mass_factor': 0.0, 'atm_extended': 0.0}
    seen = []
    for factor, extended in ((None, 0.0), (1.42, 1.0), (None, 0.0), (None, 0.0), (0.97, 0.0)):
        out = _solve(243.93, converged=factor is not None)
        if factor is not None:
            out |= {'atm_mass_factor': factor, 'atm_extended': extended}
        _run(atmos_o, hf_row, out, tmp_path)
        seen.append((hf_row['atm_mass_factor'], hf_row['atm_extended']))
        assert hf_row['atm_converged'] == (1.0 if factor is not None else -1.0)
    assert seen == [(0.0, 0.0), (1.42, 1.0), (1.42, 1.0), (1.42, 1.0), (0.97, 0.0)]


@pytest.mark.physics_invariant
def test_a_dropped_pass_leaves_the_carried_fluxes_of_the_next_rows_alone(tmp_path):
    """A row repeats its converged column for a new gas mass, and the second column is rejected
    and dropped. The row keeps its own solve and does not count as a rejected one: the next 3
    rejected rows still take its fluxes with T_magma 2 K away, and the fourth takes its own."""
    from proteus.proteus import Proteus

    atmos_o, hf_row = _atmos(), _row()
    committed, out = [], {}

    def column(**_kwargs):
        rows = pd.DataFrame(committed) if committed else None
        _run(atmos_o, p.hf_row, out['next'], tmp_path, rows)

    def outgassing(weight):
        p.hf_row['P_surf'] = 80.0

    p = SimpleNamespace(
        hf_row=hf_row,
        atmos_o=atmos_o,
        lid_sealed=False,
        desiccated=False,
        init_stage=False,
        config=None,
        _run_outgassing=outgassing,
        _solve_atmosphere=column,
    )
    start = dict(hf_row) | {'atm_mass_factor_used': 1.0, 'P_surf': 100.0}
    hf_row.update(start)
    _run(
        atmos_o,
        hf_row,
        _solve(243.93) | {'atm_mass_factor': 1.4, 'atm_extended': 0.0},
        tmp_path,
    )
    kept = dict(hf_row)
    out['next'] = _solve(900.0, converged=False)
    with (
        patch.object(agni_mod, 'keep_column', lambda atmos_o: dict(vars(atmos_o))),
        patch.object(agni_mod, 'restore_column', lambda atmos_o, k: vars(atmos_o).update(k)),
    ):
        assert Proteus._repeat_gas_and_column(p, start, False) is False
    assert hf_row == kept
    assert (hf_row['atm_converged'], hf_row['atm_fluxes_carried']) == (1.0, 0.0)
    assert hf_row['F_atm'] == pytest.approx(243.93, rel=1e-12)
    committed.append(dict(hf_row))
    hf_row['T_magma'] -= 2.0  # outside the 1 K of the longer carry
    seen = []
    for _ in range(4):
        column()
        seen.append((hf_row['F_atm'], hf_row['atm_fluxes_carried'], hf_row['atm_levels_stale']))
        committed.append(dict(hf_row))
    assert seen == [
        (243.93, 1.0, 1.0),
        (243.93, 1.0, 2.0),
        (243.93, 1.0, 3.0),
        (900.0, 0.0, 4.0),
    ]


def test_run_atmosphere_surface_follows_t_magma_over_carried_rows(tmp_path):
    """Over 2 carried rows the surface keeps the recorded offset while
    T_magma moves, so it stays continuous with the converged rows."""
    atmos_o, hf_row = _atmos(), _row()
    out = _solve(243.93)
    out['T_surf'] = hf_row['T_magma'] - 940.9  # a solve off the skin balance
    _run(atmos_o, hf_row, out, tmp_path)
    for n, T_magma in enumerate((4060.0, 4033.5), start=1):
        hf_row['T_magma'] = T_magma
        _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path)
        assert hf_row['T_surf'] == pytest.approx(T_magma - 940.9, rel=1e-12)
        assert atmos_o.nonphysical_iters == n


def test_run_atmosphere_keeps_the_input_surface_when_a_skin_is_gone(tmp_path):
    """A record from a skin solve carries no offset onto a step whose surface is
    fixed (a saturation skin without a layer): the surface stays T_magma."""
    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(243.93), tmp_path, surface_d='saturation')
    assert atmos_o.fluxes_converged['surface_offset'] > 1.0
    hf_row['boundary_layer_thickness'] = 0.0
    hf_row['T_magma'] = T_magma = 4070.0
    _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path, surface_d='saturation')
    assert hf_row['T_surf'] == T_magma
    assert hf_row['F_atm'] == pytest.approx(243.93, rel=1e-12)


def test_run_atmosphere_keeps_the_input_surface_when_the_offset_exceeds_t_magma(tmp_path):
    """An offset larger than this step's T_magma would give T_surf <= 0; the row
    keeps the input surface instead."""
    atmos_o, hf_row = _atmos(), _row()
    out = _solve(243.93)
    out['T_surf'] = hf_row['T_magma'] - 3000.0
    _run(atmos_o, hf_row, out, tmp_path)
    hf_row['T_magma'], hf_row['T_surf'] = 1500.0, 1480.0
    T_input = hf_row['T_surf']
    _run(atmos_o, hf_row, _solve(-130.0, False, FILLED, T_magma=1500.0), tmp_path)
    assert hf_row['T_surf'] == T_input
    assert hf_row['F_atm'] == pytest.approx(243.93, rel=1e-12)


def test_run_atmosphere_applies_a_negative_stored_offset(tmp_path):
    """A converged skin solve with a heating column (F_atm < 0) stores T_surf above
    T_magma. A carried row applies that negative offset as stored: its surface
    stays above this step's T_magma."""
    atmos_o, hf_row = _atmos(), _row()
    out = _solve(-40.0)
    out['T_surf'] = hf_row['T_magma'] + 0.8
    _run(atmos_o, hf_row, out, tmp_path)
    assert atmos_o.fluxes_converged['surface_offset'] == pytest.approx(-0.8, abs=1e-9)
    hf_row['T_magma'] = T_magma = 1995.0
    _run(atmos_o, hf_row, _solve(-130.0, False, FILLED, T_magma=T_magma), tmp_path)
    assert hf_row['T_surf'] == pytest.approx(T_magma + 0.8, abs=1e-9)
    assert hf_row['F_atm'] == pytest.approx(-40.0, rel=1e-12)


def _layer_step(atmos_o, hf_row, out, tmp_path, F_layer=None, log10visc=-1.0, law='follow'):
    """One call under a layer from convection; return the heat flux of the layer [W m-2].

    ``out`` is the output of the solve, with a surface that balances ``F_layer`` [W m-2], by
    default its ``F_atm``, over the layer that the last converged flux gives.
    """
    rows = pd.DataFrame(atmos_o.committed) if atmos_o.committed else None
    update_surface_skin(_config(surface_d='convection', log10visc=log10visc), hf_row, rows)
    d = hf_row['boundary_layer_thickness']
    F_layer = out['F_atm'] if F_layer is None else F_layer
    T_surf = hf_row['T_magma'] - F_layer * d / K_SKIN
    out = out | {'T_surf': T_surf, 'skin_balance': (F_layer, 1.0)}
    _run(atmos_o, hf_row, out, tmp_path, surface_d='convection', law=law)
    return K_SKIN * (hf_row['T_magma'] - hf_row['T_surf']) / d


@pytest.mark.physics_invariant
@pytest.mark.parametrize('resumed', [False, True], ids=['live', 'resumed'])
@pytest.mark.parametrize('nonphysical', ['', FILLED], ids=['rejected', 'unusable'])
@pytest.mark.parametrize(
    'F_atm, F_layer, law',
    [(3.0e5, 3.0e5, 'follow'), (1e-8, -4.0e4, 'held')],
    ids=['cooling', 'held-from-warming'],
)
def test_a_carried_row_keeps_the_heat_flux_of_a_layer_from_convection(
    tmp_path, F_atm, F_layer, law, nonphysical, resumed
):
    """The layer of a carried row has another thickness than that of the converged solve, because
    the heat loss of the row before and the gravity differ. In 2 carried rows in a series it
    still conducts the flux of that solve, live and after a resume at each row. This is the flux
    of the layer and not F_atm, which prevent_warming, only with the held flux, keeps at
    1e-8 W m-2 or above."""
    atmos_o, hf_row = _atmos(), _row(T_magma=2900.0) | {'F_atm': 6.0e5, 'gravity': 10.0}
    solve = _solve(F_atm, T_magma=2900.0)
    first = _layer_step(atmos_o, hf_row, solve, tmp_path, F_layer, law=law)
    assert first == pytest.approx(F_layer)
    d_solve, drop = hf_row['boundary_layer_thickness'], 2900.0 - hf_row['T_surf']
    line = (hf_row['F_atm_slope'], hf_row['F_atm_T_magma'])
    assert (min(line) > 0.0) == (law == 'follow')
    for T_magma, gravity in ((2880.0, 10.0), (2861.0, 12.0)):
        if resumed:
            rows, hf_row = atmos_o.committed, dict(atmos_o.committed[-1])
            atmos_o = _atmos()
            atmos_o.committed = rows
            atmos_wrapper.restore_atmos_counts(atmos_o, hf_row)
        hf_row.update(T_magma=T_magma, gravity=gravity)
        own = _solve(7.0e5, False, nonphysical, T_magma=T_magma)
        flux = _layer_step(atmos_o, hf_row, own, tmp_path, law=law)
        assert flux == pytest.approx(F_layer, rel=1e-12)
        assert (hf_row['F_atm'], hf_row['atm_fluxes_carried']) == (F_atm, 1)
        assert (hf_row['F_atm_slope'], hf_row['F_atm_T_magma']) == line
        # the drop of the converged solve would conduct another flux through this layer
        kept_drop = K_SKIN * drop / hf_row['boundary_layer_thickness']
        assert abs(kept_drop / F_layer - 1.0) > 0.1
        assert hf_row['boundary_layer_thickness'] > d_solve


@pytest.mark.physics_invariant
@pytest.mark.parametrize('resumed', [False, True], ids=['live', 'resumed'])
@pytest.mark.parametrize(
    'F, change, far',
    [(1e3, 0.05, 0), (1e3, 0.1, 1), (1e4, 0.01, 0), (1e4, 0.02, 1), (1e5, 0.01, 1)],
)
def test_a_layer_from_convection_does_not_end_a_long_carry(tmp_path, F, change, far, resumed):
    """The flux of the row before the last converged solve is larger by ``change``, so the layer
    of the carried rows is thicker than that of the solve and T_surf falls, in the ``far`` cases
    by more than the 1 K that would end a long carry. The magma cools by 0.01 K per row only, and
    30 rejected solves in a row carry the flux, live and after a resume at each row. The layer is
    the same in all of them and conducts this flux. The 31st row keeps its own flux."""
    atmos_o, hf_row = _atmos(), _row(T_magma=2500.0) | {'F_atm': F * (1 + change)}
    hf_row['gravity'] = 10.0
    _layer_step(atmos_o, hf_row, _solve(F), tmp_path, log10visc=2.0)
    solve = dict(hf_row)
    for i in range(1, 32):
        if resumed:
            rows, hf_row = atmos_o.committed, dict(atmos_o.committed[-1])
            atmos_o = _atmos()
            atmos_o.committed = rows
            atmos_wrapper.restore_atmos_counts(atmos_o, hf_row)
        hf_row['T_magma'] = 2500.0 - 0.01 * i
        flux = _layer_step(atmos_o, hf_row, _solve(0.4 * F, False), tmp_path, log10visc=2.0)
        d = hf_row['boundary_layer_thickness']
        assert d / solve['boundary_layer_thickness'] == pytest.approx((1 + change) ** 0.25)
        if i == 1:
            fall = solve['T_surf'] - hf_row['T_surf']
            assert (fall > atmos_wrapper.ATMOS_REJECTED_NEAR_DT) == far
        if i <= 30:
            assert (hf_row['F_atm'], hf_row['atm_fluxes_carried']) == (F, 1)
            assert flux == pytest.approx(F, rel=1e-12)
    assert (hf_row['F_atm'], hf_row['atm_fluxes_carried']) == (0.4 * F, 0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('n_impacts, n_carried', [(0.0, 3), (1.0, 0)], ids=['gap', 'impact'])
def test_a_rejected_flux_does_not_set_the_layer(tmp_path, n_impacts, n_carried):
    """From the fourth rejected solve in a row, and from the first one after an impact, a row on
    a planet that moves keeps its own flux. The layer still takes the last converged flux: with
    the flux of the rejected solve, 0.1 times as large, it would be 1.78 times as thick. It takes
    the gravity of its own row, which grows in the gap."""
    F = 3.0e5
    atmos_o, hf_row = _atmos(), _row(T_magma=2900.0) | {'F_atm': F, 'gravity': 10.0}
    _layer_step(atmos_o, hf_row, _solve(F), tmp_path)
    d = hf_row['boundary_layer_thickness']
    hf_row['n_impacts_applied'] = n_impacts
    marks = []
    for T_magma in (2890.0, 2880.0, 2870.0, 2860.0, 2850.0):
        hf_row |= {'T_magma': T_magma, 'gravity': 12.0}
        _layer_step(atmos_o, hf_row, _solve(0.1 * F, False), tmp_path)
        marks.append(hf_row['atm_fluxes_carried'])
        assert hf_row['F_atm'] == pytest.approx(F if marks[-1] else 0.1 * F)
        assert hf_row['boundary_layer_thickness'] == pytest.approx(d * (10 / 12) ** 0.25)
    assert marks == [1.0] * n_carried + [0.0] * (5 - n_carried)
    # A converged solve sets the layer of the next row
    hf_row['gravity'] = 10.0
    _layer_step(atmos_o, hf_row, _solve(2.0 * F), tmp_path)
    _layer_step(atmos_o, hf_row, _solve(F), tmp_path)
    assert hf_row['boundary_layer_thickness'] == pytest.approx(d / 2.0**0.25, rel=1e-12)


@pytest.mark.physics_invariant
def test_the_flux_check_of_the_layer_leaves_a_carried_row_to_the_record(tmp_path):
    """A rejected solve balances the layer with its own flux of 7e5 W m-2, and the row carries
    3e5 W m-2. The run goes on, although the 2 fluxes differ by far more than the limit of
    1 W m-2. A converged solve that misses its own flux by as much stops the run."""
    atmos_o, hf_row = _atmos(), _row(T_magma=2900.0) | {'gravity': 10.0}
    _layer_step(atmos_o, hf_row, _solve(3.0e5, T_magma=2900.0), tmp_path)
    flux = _layer_step(atmos_o, hf_row, _solve(7.0e5, False, T_magma=2900.0), tmp_path)
    assert (hf_row['F_atm'], hf_row['atm_fluxes_carried']) == (3.0e5, 1)
    assert abs(flux - 7.0e5) > 3.0e5
    assert ReadStatus(tmp_path) != 22
    missed = _solve(3.0e5, T_magma=2900.0) | {'skin_balance': (7.0e5, 1.0)}
    with pytest.raises(RuntimeError, match='does not carry'):
        _run(atmos_o, hf_row, missed, tmp_path, surface_d='convection')
    assert ReadStatus(tmp_path) == 22


@pytest.mark.physics_invariant
@pytest.mark.parametrize('surface_d', [D_SKIN, 'saturation'])
def test_a_carried_row_keeps_the_drop_of_a_skin_that_is_not_from_convection(
    tmp_path, surface_d
):
    """Without convection the surface takes the stored T_magma - T_surf to the last bit, also
    where an unusable column follows a condensate layer that has grown."""
    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(243.93), tmp_path, surface_d=surface_d)
    drop = 4086.7 - hf_row['T_surf']
    hf_row.update(T_magma=4086.13, boundary_layer_thickness=1.7 * D_SKIN)
    _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path, surface_d=surface_d)
    assert hf_row['T_surf'] == 4086.13 - drop
    assert hf_row['F_atm'] == pytest.approx(243.93, rel=1e-12)


def test_a_resume_from_a_row_without_a_layer_keeps_the_input_surface(tmp_path):
    """The run before the resume had a skin from saturation and no condensate, so its row has a
    layer of 0 m. Such a row gives no drop for a layer from convection: the carried row keeps
    the surface from which the solve started."""
    atmos_o, hf_row = _atmos(), _row()
    hf_row.update(boundary_layer_thickness=0.0, boundary_layer_conductivity=0.0)
    out = _solve(243.93) | {'T_surf': hf_row['T_magma']}
    _run(atmos_o, hf_row, out, tmp_path, surface_d='saturation')
    rows, atmos_o = atmos_o.committed, _atmos()
    atmos_o.committed = rows
    hf_row.update(T_magma=4080.0, T_surf=4079.0)
    _layer_step(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path)
    assert hf_row['boundary_layer_thickness'] > 0.0
    assert hf_row['T_surf'] == pytest.approx(4079.0, rel=1e-12)
    assert hf_row['F_atm'] == pytest.approx(243.93, rel=1e-12)


def test_run_atmosphere_keeps_the_input_surface_at_an_offset_equal_to_t_magma(tmp_path):
    """The edge: an offset equal to this step's T_magma gives T_surf = 0 K, which is not
    positive, so the row keeps the input surface."""
    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(243.93), tmp_path)
    offset = atmos_o.fluxes_converged['surface_offset']
    hf_row['T_magma'], hf_row['T_surf'] = offset, 1480.0
    T_input = hf_row['T_surf']
    _run(atmos_o, hf_row, _solve(-130.0, False, FILLED, T_magma=offset), tmp_path)
    assert hf_row['T_surf'] == T_input
    assert hf_row['atm_fluxes_carried'] == 1  # the fluxes are still carried


@pytest.mark.physics_invariant
def test_a_carried_row_keeps_the_heat_flux_of_a_layer_of_any_thickness(tmp_path):
    """The recorded flux holds in a carried row for each viscosity that the config accepts, so
    for layers from about 0.1 mm to far above 1 m, and for a drop of either sign."""
    hypothesis = pytest.importorskip('hypothesis')
    st = hypothesis.strategies
    thickness = []

    @hypothesis.settings(max_examples=60, deadline=None)
    @hypothesis.given(
        log10visc=st.floats(-6.0, 30.0),
        drop=st.floats(1.0, 2000.0) | st.floats(-2000.0, -1.0),
        F_before=st.floats(1.0e2, 1.0e7),
        change=st.floats(0.5, 2.0),
        gravity=st.floats(5.0, 20.0),
    )
    @hypothesis.example(log10visc=-6.0, drop=5.0, F_before=1e7, change=0.5, gravity=5.0)
    @hypothesis.example(log10visc=30.0, drop=5.0, F_before=1e2, change=0.5, gravity=5.0)
    def check(log10visc, drop, F_before, change, gravity):
        atmos_o, hf_row = _atmos(), _row(T_magma=2900.0) | {'F_atm': F_before, 'gravity': 10.0}
        update_surface_skin(_config(surface_d='convection', log10visc=log10visc), hf_row)
        F_layer = K_SKIN * drop / hf_row['boundary_layer_thickness']
        solve = _solve(F_before * change, T_magma=2900.0)
        _layer_step(atmos_o, hf_row, solve, tmp_path, F_layer, log10visc)
        hf_row['gravity'] = gravity
        own = _solve(7.0e5, False, FILLED, T_magma=2900.0)
        flux = _layer_step(atmos_o, hf_row, own, tmp_path, log10visc=log10visc)
        assert hf_row['atm_fluxes_carried'] == 1
        assert flux == pytest.approx(F_layer, rel=1e-11, abs=0.0)
        thickness.append(hf_row['boundary_layer_thickness'])

    check()
    assert min(thickness) < 1.3e-4 and max(thickness) > 1.0


def test_a_layer_too_thick_for_the_recorded_flux_keeps_the_input_surface(tmp_path):
    """A layer from convection can grow until the recorded flux needs a drop above T_magma,
    although the drop of the converged solve is below it. The row then keeps the input surface."""
    atmos_o, hf_row = _atmos(), _row(T_magma=2900.0) | {'F_atm': 6.0e5, 'gravity': 10.0}
    update_surface_skin(_config(surface_d='convection'), hf_row)
    d_solve = hf_row['boundary_layer_thickness']
    F_layer = 0.9 * 2900.0 * K_SKIN / d_solve
    _layer_step(atmos_o, hf_row, _solve(3.0e5, T_magma=2900.0), tmp_path, F_layer)
    assert hf_row['T_surf'] == pytest.approx(290.0)
    _layer_step(atmos_o, hf_row, _solve(7.0e5, False, FILLED, T_magma=2900.0), tmp_path)
    assert 0.9 * hf_row['boundary_layer_thickness'] / d_solve > 1.05
    assert hf_row['T_surf'] == pytest.approx(290.0)
    assert (hf_row['F_atm'], hf_row['atm_fluxes_carried']) == (3.0e5, 1)


def test_run_atmosphere_stop_counts_flagged_columns_since_a_converged_solve(tmp_path):
    """Rejected columns with usable fluxes between flagged ones do not reset the
    count: the 3rd flagged column since the last converged solve stops the run;
    a converged solve resets it."""
    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(243.93), tmp_path)
    for _ in range(atmos_wrapper.ATMOS_NONPHYSICAL_MAX - 1):
        _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path)
        _run(atmos_o, hf_row, _solve(500.0, converged=False), tmp_path)
    with pytest.raises(RuntimeError, match='in 3 solves since the last converged'):
        _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path)
    assert (tmp_path / 'status').read_text().splitlines()[0] == '22'

    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(243.93), tmp_path)
    _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path)
    _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path)
    _run(atmos_o, hf_row, _solve(250.0), tmp_path)
    assert atmos_o.nonphysical_iters == 0


def test_run_atmosphere_carries_the_same_surface_live_and_after_a_resume(tmp_path):
    """A converged solve without a skin layer records no offset; a flagged column after
    a saturation skin forms keeps the input surface, live and after a resume alike."""
    atmos_o, hf_row = _atmos(), _row()
    hf_row['boundary_layer_thickness'] = 0.0
    out = _solve(243.93)
    out['T_surf'] = hf_row['T_magma']
    _run(atmos_o, hf_row, out, tmp_path, surface_d='saturation')
    committed = {k: hf_row[k] for k in ('F_atm', 'F_olr', 'F_sct', 'T_magma', 'T_surf')}
    committed.update(bond_albedo=hf_row['bond_albedo'], atm_converged=1.0)
    committed['boundary_layer_thickness'] = 0.0

    surfaces, T_input = [], 4000.0
    for resumed in (False, True):
        if resumed:
            atmos_o = _atmos()
        row = dict(hf_row, boundary_layer_thickness=D_SKIN, T_magma=4070.0, T_surf=T_input)
        hf_all = pd.DataFrame([committed]) if resumed else None
        out = _solve(-130.0, False, FILLED)
        _run(atmos_o, row, out, tmp_path, hf_all, surface_d='saturation')
        surfaces.append(row['T_surf'])
        assert row['F_atm'] == pytest.approx(243.93, rel=1e-12)
    assert surfaces == [T_input, T_input]


def test_run_atmosphere_writes_the_count_and_the_carried_mark(tmp_path):
    """The count and the mark of a carried row reach the row, where the time step
    and a resume read them: a flagged column raises the count and is marked, a rejected
    column that carries keeps the count and is marked."""
    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(243.93), tmp_path)
    assert (hf_row['atm_nonphysical_iters'], hf_row['atm_fluxes_carried']) == (0, 0)
    _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path)
    assert (hf_row['atm_nonphysical_iters'], hf_row['atm_fluxes_carried']) == (1, 1)
    _run(atmos_o, hf_row, _solve(500.0, converged=False), tmp_path)
    assert (hf_row['atm_nonphysical_iters'], hf_row['atm_fluxes_carried']) == (1, 1)
    assert hf_row['atm_converged'] == -1


def test_run_atmosphere_stops_at_the_next_flagged_column_after_a_resume(tmp_path):
    """A resume that restored 2 flagged columns stops at the next one."""
    atmos_o, hf_row = _atmos(), _row()
    atmos_wrapper.restore_atmos_counts(atmos_o, {'atm_nonphysical_iters': 2.0})
    assert atmos_o.nonphysical_iters == 2
    hf_all = pd.DataFrame([{**_FLUX_ROW, 'atm_converged': 1.0}])
    with pytest.raises(RuntimeError, match='in 3 solves since the last converged'):
        _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path, hf_all=hf_all)


def test_run_atmosphere_carries_over_a_filled_column_that_converged(tmp_path):
    """The check applies to a converged solve too: it is then not converged."""
    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(243.93), tmp_path)
    _run(atmos_o, hf_row, _solve(-130.0, True, FILLED, F_olr=64.0), tmp_path)
    assert hf_row['F_atm'] == pytest.approx(243.93, rel=1e-12)
    assert hf_row['atm_converged'] == -1
    assert atmos_o.converged is False


def test_run_atmosphere_keeps_the_escape_column_of_the_last_physical_solve(tmp_path):
    """A filled column that converged must not become the escape column: the flux
    check marks it not converged before the column is stored, so the column of
    the last physical solve stays in place and is not current."""
    atmos_o, hf_row = _atmos(), _row()
    config = _config()
    config.escape = SimpleNamespace(uses_dispatcher=True)
    columns = iter([{'solve': 'physical'}, {'solve': 'filled'}])

    def run(out):
        with (
            patch(
                'proteus.atmos_clim.agni.update_agni_atmos', side_effect=lambda a, *_, **__: a
            ),
            patch('proteus.atmos_clim.agni.run_agni', return_value=(atmos_o._atm, dict(out))),
            patch(
                'proteus.atmos_clim.escape_profile._agni_column',
                side_effect=lambda _: next(columns),
            ),
            patch.object(atmos_wrapper, 'clip_radius_to_hill', side_effect=lambda c, r, x: x),
        ):
            atmos_wrapper.run_atmosphere(
                atmos_o,
                config,
                {'output': str(tmp_path)},
                {'total': 5},
                [1.0],
                [1.0],
                False,
                None,
                hf_row,
            )

    run(_solve(243.93))
    assert atmos_o.escape_profile == {'solve': 'physical'}
    assert atmos_o.escape_profile_current is True
    run(_solve(-130.0, True, FILLED, F_olr=64.0))
    assert atmos_o.converged is False
    assert atmos_o.escape_profile == {'solve': 'physical'}
    assert atmos_o.escape_profile_current is False


def test_run_atmosphere_keeps_the_input_surface_under_a_fixed_surface(tmp_path):
    """Under a fixed surface the AGNI input is T_surf = T_magma, and a carried
    row keeps that input rather than the column's surface."""
    atmos_o, hf_row = _atmos(), _row()
    out = _solve(243.93)
    out['T_surf'] = hf_row['T_magma']
    _run(atmos_o, hf_row, out, tmp_path, surf_state='fixed')
    assert 'surface_offset' not in atmos_o.fluxes_converged
    hf_row['T_magma'] = 4080.0
    out = _solve(-130.0, False, FILLED)
    out['T_surf'] = math.nan
    _run(atmos_o, hf_row, out, tmp_path, surf_state='fixed')
    assert hf_row['T_surf'] == pytest.approx(4080.0, rel=1e-12)
    assert hf_row['F_atm'] == pytest.approx(243.93, rel=1e-12)


@pytest.mark.physics_invariant
def test_run_atmosphere_carries_over_3_rejected_columns_in_a_row(tmp_path):
    """A rejected solve that lost over half of the flux writes the last converged flux, with
    the surface at the offset of that solve. The fourth in a row, with T_magma 1.08 K away, keeps
    its own flux, does not count as a flagged column and leaves the record; a converged solve
    starts the count again."""
    atmos_o, hf_row = _atmos(), _row(T_magma=1667.88)
    _run(atmos_o, hf_row, _solve(16.066, T_magma=1667.88), tmp_path)
    offset = 16.066 * D_SKIN / K_SKIN
    for F_own, T_magma, F_row in (
        (6.823, 1669.19, 16.066),
        (7.177, 1668.68, 16.066),
        (7.164, 1668.55, 16.066),
        (6.9, 1666.80, 6.9),
    ):
        hf_row['T_magma'] = T_magma
        _run(atmos_o, hf_row, _solve(F_own, False, T_magma=T_magma), tmp_path)
        assert hf_row['F_atm'] == pytest.approx(F_row, rel=1e-12)
        assert hf_row['F_olr'] == pytest.approx(F_row + 20.0, rel=1e-12)
        assert hf_row['F_sct'] == pytest.approx(0.05 * F_row, rel=1e-12)
        assert hf_row['bond_albedo'] == pytest.approx(_albedo(F_row), rel=1e-12)
        assert hf_row['atm_fluxes_carried'] == int(F_row != F_own)
        assert hf_row['atm_converged'] == -1
        if F_row != F_own:
            assert hf_row['T_surf'] == pytest.approx(T_magma - offset, rel=1e-12)
    assert atmos_o.nonphysical_iters == 0
    assert atmos_o.fluxes_converged['F_atm'] == pytest.approx(16.066, rel=1e-12)
    _run(atmos_o, hf_row, _solve(16.053), tmp_path)
    _run(atmos_o, hf_row, _solve(6.9, False), tmp_path)
    assert hf_row['F_atm'] == pytest.approx(16.053, rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('resumed', [False, True], ids=['live', 'resumed'])
@pytest.mark.parametrize('slope', [18.4, 0.0])
def test_carried_fluxes_keep_the_temperature_and_the_slope_of_their_solve(
    tmp_path, slope, resumed
):
    """A solve at 2000 K with 18.4 W/m2/K, then 2 rejected ones at 2020 and 2040 K: the mantle
    starts the next steps 368 and 736 W/m2 above F_atm. A law from the temperature of the row
    starts at F_atm, and a slope of 0 stays 0. A resume reads both from the row."""
    law = {'F_atm_slope': slope, 'F_atm_T_magma': 2000.0}
    atmos_o, hf_row = _atmos(), _row(T_magma=2000.0) | dict.fromkeys(law, 0.0)
    _run(atmos_o, hf_row, _solve(1.0e4, T_magma=2000.0) | law, tmp_path)
    assert first_heat_loss(hf_row) == pytest.approx(1.0e4, rel=1e-12)
    if resumed:
        rows, atmos_o = atmos_o.committed, _atmos()
        atmos_o.committed = rows
    for T_magma in (2020.0, 2040.0):
        hf_row['T_magma'] = T_magma
        own = {'F_atm_slope': 99.0, 'F_atm_T_magma': T_magma}
        _run(atmos_o, hf_row, _solve(-130.0, False, FILLED, T_magma=T_magma) | own, tmp_path)
        assert {key: hf_row[key] for key in law} == law
        first = 1.0e4 + slope * (T_magma - 2000.0)
        assert first_heat_loss(hf_row) == pytest.approx(first, abs=1e-6)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('resumed', [False, True], ids=['live', 'resumed'])
@pytest.mark.parametrize(
    'T_magma, law, nonphysical, carried',
    [
        (856.0, 'follow', '', True),
        (850.0, 'follow', '', False),
        (1050.0, 'follow', '', False),
        (850.0, 'held', '', True),
        (850.0, 'follow', FILLED, True),
    ],
)
def test_a_rejected_solve_far_from_the_record_uses_its_own_flux(
    tmp_path, T_magma, law, nonphysical, carried, resumed
):
    """After a solve at 950 K a step of 100 K leaves the 10 % in which its line holds. The interior
    would refuse the carried flux in each of the next 3 rows, and the third refusal ends the run.
    The own flux of the rejected solve belongs to the temperature of the row, so the mantle cools
    on. The held flux has no line, and an unusable column has no flux of its own."""
    pair = {'F_atm_slope': 4.0, 'F_atm_T_magma': 950.0}
    atmos_o, hf_row = _atmos(), _row(T_magma=950.0) | dict.fromkeys(pair, 0.0)
    _run(atmos_o, hf_row, _solve(1.0e3, T_magma=950.0) | pair, tmp_path)
    if resumed:
        rows, atmos_o = atmos_o.committed, _atmos()
        atmos_o.committed = rows
    for _ in range(1 if nonphysical else 3):
        hf_row['T_magma'] = T_magma
        own = _solve(600.0, False, nonphysical, T_magma=T_magma)
        own |= {'F_atm_slope': 4.0, 'F_atm_T_magma': T_magma} if law == 'follow' else {}
        _run(atmos_o, hf_row, own, tmp_path, law=law)
        assert hf_row['atm_fluxes_carried'] == carried
        assert hf_row['F_atm'] == pytest.approx(1.0e3 if carried else 600.0, rel=1e-12)
        if law == 'follow':
            assert hf_row['F_atm_T_magma'] == (950.0 if carried else T_magma)


@pytest.mark.parametrize('converged', [True, False])
def test_a_resume_with_the_held_flux_takes_no_slope_from_older_rows(tmp_path, converged):
    """The rows before the resume hold a slope. The solves of the held flux give none, so the next
    row has slope and reference temperature 0, also where a rejected solve takes their F_atm. With
    'follow' the row holds the law of its solve, or of the carried one."""
    law = {'F_atm_slope': 18.4, 'F_atm_T_magma': 2000.0}
    own = {'F_atm_slope': 9.0, 'F_atm_T_magma': 1990.0}
    old = {**_FLUX_ROW, 'atm_converged': 1.0, **law}
    for setting, given in (('held', {}), ('follow', own)):
        hf_row = _row() | law
        solve = (_solve(1.0e4) if converged else _solve(-130.0, False, FILLED)) | given
        _run(_atmos(), hf_row, solve, tmp_path, hf_all=pd.DataFrame([old]), law=setting)
        F_atm = 1.0e4 if converged else _FLUX_ROW['F_atm']
        assert hf_row['F_atm'] == pytest.approx(F_atm, rel=1e-12)
        expected = (own if converged else law) if given else dict.fromkeys(law, 0.0)
        assert {key: hf_row[key] for key in law} == expected


@pytest.mark.physics_invariant
def test_a_resume_that_starts_to_follow_takes_the_temperature_of_the_carried_solve(tmp_path):
    """The older rows were written with the held flux. A rejected solve 20 K above their last
    good one carries F_atm with the T_magma of that solve and the slope of a black body there,
    so the heat loss of the next step starts above F_atm."""
    old = {**_FLUX_ROW, 'atm_converged': 1.0, 'F_atm_slope': 0.0, 'F_atm_T_magma': 0.0}
    old['boundary_layer_thickness'] = D_SKIN
    hf_row = _row(T_magma=old['T_magma'] + 20.0) | {'F_atm_slope': 0.0, 'F_atm_T_magma': 0.0}
    solve = _solve(-130.0, False, FILLED, T_magma=hf_row['T_magma'])
    solve |= {'F_atm_slope': 99.0, 'F_atm_T_magma': hf_row['T_magma']}
    _run(_atmos(), hf_row, solve, tmp_path, hf_all=pd.DataFrame([old]))
    assert hf_row['F_atm_T_magma'] == old['T_magma']
    surface = 4.0 * old['F_olr'] / old['T_surf']
    slope = 1.0 / (1.0 / surface + D_SKIN / K_SKIN)
    assert hf_row['F_atm_slope'] == pytest.approx(slope, rel=1e-12)
    assert first_heat_loss(hf_row) == pytest.approx(old['F_atm'] + 20.0 * slope, rel=1e-12)


def _reject(atmos_o, hf_row, T_magma, tmp_path, F_own=214.0, hf_all=None, law='follow'):
    """Reject a solve at T_magma [K] with its own flux F_own [W m-2]; return the F_atm of the row."""
    hf_row['T_magma'] = T_magma
    # F_olr - F_atm = 7466 W m-2, as in the rejected solves of the stored gap long_gap_13
    out = _solve(F_own, False, T_magma=T_magma, F_olr=F_own + 7466.0)
    _run(atmos_o, hf_row, out, tmp_path, hf_all=hf_all, law=law)
    return hf_row['F_atm']


@pytest.mark.physics_invariant
@pytest.mark.parametrize('sign', [-1.0, 1.0], ids=['cooler', 'warmer'])
@pytest.mark.parametrize(
    'moved, law, n_carried',
    [
        (0.0, 'follow', 30),
        (0.02, 'follow', 30),
        (1.0, 'follow', 30),
        (1.0001, 'follow', 3),
        (650.0, 'held', 3),
        (650.0, 'follow', 0),
    ],
)
def test_run_atmosphere_carries_up_to_30_rejected_columns_near_the_record(
    tmp_path, moved, law, n_carried, sign
):
    """With T_magma at most 1 K from the last converged solve, the first 30 rejected solves in a
    row write its flux and the next one its own; beyond 1 K, only the first 3 do, and none with
    'follow' beyond 10 %. T_magma is measured from the converged solve and not from the row
    before."""
    atmos_o, hf_row = _atmos(), _row(T_magma=1672.0)
    _run(atmos_o, hf_row, _solve(13.66, T_magma=1672.0), tmp_path, law=law)
    T_magma = 1672.0 + sign * moved
    written = [
        _reject(atmos_o, hf_row, T_magma, tmp_path, law=law) for _ in range(n_carried + 1)
    ]
    assert written == [13.66] * n_carried + [214.0]
    assert (hf_row['atm_fluxes_carried'], hf_row['atm_converged']) == (0, -1)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('resumed', [False, True], ids=['live', 'resumed'])
@pytest.mark.parametrize('sign', [-1.0, 1.0], ids=['cooler', 'warmer'])
@pytest.mark.parametrize('moving', ['T_surf', 'T_magma'])
@pytest.mark.parametrize('moved, n_carried', [(1.0, 30), (1.0001, 3)])
def test_run_atmosphere_carries_near_a_surface_that_moves_on_its_own(
    tmp_path, moved, n_carried, moving, sign, resumed
):
    """The boundary interior steps T_surf by its own equation, far below T_magma, and AGNI starts
    from it. Either temperature more than 1 K from the converged solve ends the carry after 3
    solves although the other stands still, live and after a resume."""
    atmos_o, hf_row = _atmos(), _row(T_magma=1672.0) | {'T_surf': 1550.0}
    kw = {'surf_state': 'fixed', 'interior': 'boundary'}
    _run(atmos_o, hf_row, _solve(13.66) | {'T_surf': 1550.0}, tmp_path, **kw)
    if resumed:
        rows, atmos_o = atmos_o.committed, _atmos()
        atmos_o.committed = rows
    state = {'T_magma': 1672.0, 'T_surf': 1550.0}
    state[moving] += sign * moved
    T_surf, F_atm, surface = state['T_surf'], [], []
    for _ in range(n_carried + 1):
        hf_row.update(state)
        _run(atmos_o, hf_row, _solve(214.0, False) | {'T_surf': T_surf}, tmp_path, **kw)
        F_atm.append(hf_row['F_atm'])
        surface.append(hf_row['T_surf'])
    assert F_atm == [13.66] * n_carried + [214.0]
    assert surface == [T_surf] * (n_carried + 1)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('resumed', [False, True], ids=['live', 'resumed'])
@pytest.mark.parametrize(
    'old_d, old_k, d, k, carry',
    [
        (0.0, 0.0, 1.0, 2.0, False),
        (0.01, 2.0, 0.0, 0.0, False),
        (0.01, 2.0, 0.02, 2.0, False),
        (0.01, 2.0, 0.01, 1.0, False),
        (0.01, 2.0, 0.01, 2.0, True),
        (0.0, 0.0, 0.0, 0.0, True),
    ],
    ids=['forms', 'vanishes', 'thicker', 'less-conductive', 'same-skin', 'no-skin'],
)
def test_a_rejected_solve_needs_the_same_saturation_skin(
    tmp_path, resumed, old_d, old_k, d, k, carry
):
    """The surface drop [K] must carry the written heat flux through the present skin."""
    atmos_o, row = _atmos(), _row(T_magma=2000.0)
    row.update(boundary_layer_thickness=old_d, boundary_layer_conductivity=old_k)
    initial = _solve(200.0, T_magma=2000.0)
    initial['T_surf'] = 2000.0 - (200.0 * old_d / old_k if old_d else 0.0)
    _run(atmos_o, row, initial, tmp_path, surface_d='saturation')
    if resumed:
        rows, atmos_o = atmos_o.committed, _atmos()
        if old_d == 0.0:
            del rows[0]['boundary_layer_conductivity']
        atmos_o.committed = rows
    row.update(T_magma=1999.0, boundary_layer_thickness=d, boundary_layer_conductivity=k)
    rejected = _solve(40.0, False, T_magma=1999.0)
    rejected['T_surf'] = 1999.0 - (40.0 * d / k if d else 0.0)
    _run(atmos_o, row, rejected, tmp_path, surface_d='saturation')
    assert atmos_o.fluxes_converged['F_atm'] == pytest.approx(200.0)
    assert row['atm_fluxes_carried'] == int(carry)
    assert row['F_atm'] == pytest.approx(200.0 if carry else 40.0)
    assert row['T_surf'] == pytest.approx(1999.0 - (row['F_atm'] * d / k if d else 0.0))


@pytest.mark.physics_invariant
@pytest.mark.parametrize('resumed', [False, True], ids=['live', 'resumed'])
@pytest.mark.parametrize(
    'steps, written',
    [
        ([(1671.9, 'r')] * 4 + [(1668.5, 'r'), (1671.9, 'r'), (1671.9, 'r')], 'ccccooo'),
        ([(1671.9, 'r')] * 3 + [(1670.9, 'r'), (1671.9, 'u'), (1671.9, 'r')], 'cccoco'),
        ([(1671.9, 'dim'), (1671.9, 'r'), (1671.9, 'r'), (1671.9, 'r')], 'occo'),
        ([(1671.9, 'r'), (1671.9, 'r'), (1671.9, 'dim'), (1671.9, 'r')], 'ccoo'),
        ([(1671.9, 'r'), (1671.9, 'u')] + [(1671.9, 'r')] * 4, 'cccccc'),
    ],
    ids=['t-magma-back', 'unusable-column', 'dim-first', 'dim-last', 'unbroken'],
)
def test_run_atmosphere_does_not_carry_again_after_a_row_with_its_own_flux(
    tmp_path, steps, written, resumed
):
    """Once a rejected row has kept its own flux (o), that flux has changed the mantle. From the
    fourth rejected solve on, neither a T_magma back within 1 K, nor a carried row (c) of an
    unusable column, nor the star back at its scaling brings the recorded flux back, live and
    after a resume at any row. An unusable column alone does not end the carry. The own flux of
    60 W m-2 moves the surface by 0.3 K, so the limit of 1 K does not hide a missing history."""
    atmos_o, hf_row = _atmos(), _row(T_magma=1672.0) | {'bol_scale': 1.0}
    _run(atmos_o, hf_row, _solve(13.66, T_magma=1672.0), tmp_path)
    marks = ''
    for T_magma, kind in steps:
        if resumed:
            rows = atmos_o.committed
            atmos_o, hf_row = _atmos(), dict(rows[-1])
            atmos_o.committed = rows
            atmos_wrapper.restore_atmos_counts(atmos_o, hf_row)
        hf_row |= {'T_magma': T_magma, 'bol_scale': 0.65 if kind == 'dim' else 1.0}
        out = _solve(60.0, False, FILLED if kind == 'u' else '', T_magma=T_magma)
        _run(atmos_o, hf_row, out, tmp_path)
        marks += 'c' if hf_row['atm_fluxes_carried'] else 'o'
        assert hf_row['F_atm'] == pytest.approx({'c': 13.66, 'o': 60.0}[marks[-1]])
    assert marks == written

    _run(atmos_o, hf_row, _solve(13.60, T_magma=1671.9), tmp_path)
    assert [_reject(atmos_o, hf_row, 1671.88, tmp_path) for _ in range(5)] == [13.60] * 5


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'step, n_carried', [(0.0186, 30), (-0.0186, 30), (0.06, 16), (-0.06, 16)]
)
def test_a_resume_in_a_long_gap_continues_as_the_live_run(tmp_path, step, n_carried):
    """A gap of 33 rejected solves at 0.0186 K per row (30 rows carry) and 0.06 K per row (16 rows
    lie within 1 K of the converged solve), resumed after each of its rows: the count and T_magma
    of the last converged row come back, so every later row equals the live run."""
    n, fluxes = 33, ('F_atm', 'F_olr', 'F_sct', 'bond_albedo')
    keys = (*fluxes, 'T_surf', 'atm_fluxes_carried', 'atm_levels_stale')
    T_ok = 1672.123456789012
    T_magma = T_ok - step * np.arange(1, n + 1)
    own = np.where(np.arange(n) % 2, -134.0, 214.0)
    atmos_o, hf_row = _atmos(), _row(T_magma=T_ok)
    _run(atmos_o, hf_row, _solve(13.66, T_magma=T_ok), tmp_path)
    for T, F in zip(T_magma, own):
        _reject(atmos_o, hf_row, T, tmp_path, F)
    live = pd.DataFrame(atmos_o.committed)
    written = live[list(fluxes)].to_numpy()
    assert (written[1 : n_carried + 1] == written[0]).all()
    for row, F in zip(written[n_carried + 1 :], own[n_carried:]):
        assert row.tolist() == pytest.approx([F, F + 7466.0, 0.05 * abs(F), _albedo(F)])
    T_surf = T_magma - written[1:, 0] * D_SKIN / K_SKIN  # skin balance of the flux in the row
    assert live['T_surf'].to_numpy()[1:] == pytest.approx(T_surf, rel=1e-12)

    for k in range(1, n + 1):
        atmos_o, hf_row = _atmos(), live.iloc[k - 1].to_dict()
        atmos_wrapper.restore_atmos_counts(atmos_o, hf_row)
        for r in range(k, n + 1):
            _reject(atmos_o, hf_row, T_magma[r - 1], tmp_path, own[r - 1], live.iloc[:r])
            assert [hf_row[key] for key in keys] == live.loc[r, list(keys)].tolist()


def test_run_atmosphere_logs_the_start_and_the_end_of_a_gap(tmp_path, caplog):
    """The substitution of the fluxes gives 1 warning at the start of a gap and 1 at its end, with
    the flux of the row, for a gap that a converged solve ends and for one that ends when T_magma
    has moved too far. The rows inside are logged at debug level, an unusable column always as a
    warning."""
    atmos_o, hf_row = _atmos(), _row(T_magma=1672.0)
    with caplog.at_level('DEBUG', logger='fwl.proteus.atmos_clim.wrapper'):
        _run(atmos_o, hf_row, _solve(13.66, T_magma=1672.0), tmp_path)
        for n in range(12):
            _reject(atmos_o, hf_row, 1672.0 - 0.02 * n, tmp_path)
        _run(atmos_o, hf_row, _solve(13.4, T_magma=1671.8), tmp_path)
        _reject(atmos_o, hf_row, 1671.7, tmp_path)
        _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path)
        for T_magma in (1671.5, 1668.0, 1667.0):
            _reject(atmos_o, hf_row, T_magma, tmp_path)
    logged = [
        (r.levelname, r.getMessage()) for r in caplog.records if 'F_atm' in r.getMessage()
    ]
    first_gap = ['WARNING'] + ['DEBUG'] * 11 + ['WARNING']
    second_gap = ['WARNING', 'WARNING', 'DEBUG', 'WARNING']
    assert [level for level, _ in logged] == first_gap + second_gap
    assert all('214 -> 13.66 ' in x for _, x in logged[:12])
    assert 'after 12 ' in logged[12][1] and '13.4 ' in logged[12][1]
    assert '214 -> 13.4 ' in logged[13][1] and FILLED in logged[14][1]
    assert 'after 3 ' in logged[16][1] and '214 ' in logged[16][1]


_LID = {'lid_weight': 1.0, 'lid_conductance': 0.2, 'lid_T_base': 1600.0, 'lid_T_node': 1700.0}


@pytest.mark.physics_invariant
@pytest.mark.parametrize('resumed', [False, True], ids=['live', 'resumed'])
@pytest.mark.parametrize(
    'then, now',
    [
        (None, {}),
        ({}, _LID),
        (_LID | {'lid_weight': 0.1}, {'lid_weight': 0.0}),
        (_LID, {'lid_conductance': 0.02}),
        (_LID | {'lid_weight': 0.1}, {}),
        ({'n_impacts_applied': 1}, {'n_impacts_applied': 2}),
        ({'bol_scale': 1.0}, {'bol_scale': 0.0}),
        ({'bol_scale': 1.0}, {'bol_scale': 0.65}),
        ({'bol_scale': 0.65}, {'bol_scale': 1.0}),
    ],
    ids='no-record lid-forms lid-goes lid-thickens lid-stays impact star-off star-dims star-back'.split(),
)
def test_run_atmosphere_keeps_the_fluxes_of_a_rejected_column(tmp_path, then, now, resumed):
    """A rejected column keeps its own fluxes, and the run goes on, before the first converged
    solve of a run, under a live lid, and where the last converged one had a lid that is gone,
    another number of giant impacts or another scaling of the star. A lid of 0.2 W m-2 K-1 passes 20 W m-2 at 100 K, and the
    open skin of 200 W m-2 K-1 a thousand times more."""
    atmos_o, hf_row = _atmos(), _row() | (then or {})
    hf_all = None
    if then is not None and resumed:
        hf_all = pd.DataFrame([_FLUX_ROW | then | {'atm_converged': 1}])
    elif then is not None:
        _run(atmos_o, hf_row, _solve(123.1), tmp_path)
    hf_row |= now
    _run(atmos_o, hf_row, _solve(1.7, converged=False), tmp_path, hf_all=hf_all)
    if then is None:
        assert not atmos_o.fluxes_converged
    else:
        record = atmos_o.fluxes_converged
        assert record
        assert record['F_atm'] == pytest.approx(_FLUX_ROW['F_atm'] if resumed else 123.1)
        assert record['n_impacts'] == then.get('n_impacts_applied', 0)
        assert record['bol_scale'] == then.get('bol_scale', 1)
        assert record['lid'] == int(then.get('lid_weight', 0) > 0)
    own = _solve(1.7)
    for key in ('F_atm', 'F_olr', 'F_sct', 'T_surf'):
        assert hf_row[key] == pytest.approx(own[key], rel=1e-12)
    assert hf_row['bond_albedo'] == pytest.approx(own['albedo'], rel=1e-12)
    assert (hf_row['atm_converged'], hf_row['atm_fluxes_carried']) == (-1, 0)
    assert atmos_o.nonphysical_iters == 0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('prevent_warming', [False, True])
def test_a_rejected_solve_near_balance_does_not_end_the_run(tmp_path, prevent_warming):
    """Reject an apparent balance or a net heat gain after a failed AGNI solve.

    Without an earlier converged solve, the rejected one keeps its own flux. With warming
    disabled, the top flux is at its floor of 1e-8 W m-2. Tidal heat of 50 W m-2 puts the
    net loss outside the balance tolerance.
    """
    from proteus.utils.terminate import _check_radeqm

    flux = 1e-8 if prevent_warming else 0.9
    radeqm = SimpleNamespace(rtol=1e-3, atol=1.0)
    handler = SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(stop=SimpleNamespace(radeqm=radeqm)),
            planet=SimpleNamespace(prevent_warming=prevent_warming),
        ),
        directories={'output': str(tmp_path)},
    )
    atmos_o = _atmos()
    hf_row = {**_row(), 'F_tidal': 50.0 if prevent_warming else 0.0, 'F_radio': 0.0}
    for converged in (False, True):
        _run(atmos_o, hf_row, _solve(flux, converged=converged), tmp_path, law='held')
        assert hf_row['F_atm'] == pytest.approx(flux, rel=1e-12)
        assert hf_row['atm_fluxes_carried'] == 0
        handler.hf_row = hf_row
        assert _check_radeqm(handler) is converged
        assert (tmp_path / 'status').exists() is converged
    assert (tmp_path / 'status').read_text().splitlines()[0] == '14'


def test_run_atmosphere_stops_at_once_without_a_converged_solve(tmp_path):
    """A flagged first column has nothing to carry: status 22 at once."""
    atmos_o, hf_row = _atmos(), _row()
    with pytest.raises(RuntimeError, match='no converged solve exists'):
        _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path)
    assert (tmp_path / 'status').read_text().splitlines()[0] == '22'


_FLUX_ROW = {
    'F_atm': 244.0,
    'F_olr': 264.0,
    'F_sct': 3.0,
    'bond_albedo': 0.02,
    'T_magma': 4090.0,
    'T_surf': 4088.5,
}


def test_run_atmosphere_carries_from_the_last_converged_row_after_a_resume(tmp_path):
    """The record is empty after a resume, so the last committed +1 row is used,
    not a later rejected row; its offset T_magma - T_surf moves with T_magma."""
    hf_all = pd.DataFrame(
        [
            {**_FLUX_ROW, 'F_atm': 250.0, 'T_surf': 4080.0, 'atm_converged': 1.0},
            {**_FLUX_ROW, 'atm_converged': 1.0},
            {
                **_FLUX_ROW,
                'F_atm': 219.2,
                'F_olr': 239.2,
                'T_surf': 4083.0,
                'atm_converged': -1.0,
            },
        ]
    )
    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path, hf_all=hf_all)
    assert hf_row['F_atm'] == pytest.approx(244.0, rel=1e-12)
    assert hf_row['F_olr'] == pytest.approx(264.0, rel=1e-12)
    assert hf_row['bond_albedo'] == pytest.approx(0.02, rel=1e-12)
    assert hf_row['T_surf'] == pytest.approx(_row()['T_magma'] - 1.5, rel=1e-12)
    # a fresh struct starts the count at 0, so this is the first flagged column
    assert atmos_o.nonphysical_iters == 1
    assert hf_row['atm_nonphysical_iters'] == 1


@pytest.mark.physics_invariant
@pytest.mark.parametrize('resumed', [False, True], ids=['live', 'resumed'])
@pytest.mark.parametrize('state', [{'n_impacts_applied': 1}, {'bol_scale': 0.65}])
def test_run_atmosphere_carries_again_after_a_converged_solve_in_the_new_state(
    tmp_path, state, resumed
):
    """After an impact or a new scaling of the star, a rejected solve keeps its own flux. One
    converged solve then makes the record fit the planet again: the next rejected solve takes
    its flux, also when a resume reads it from the committed rows."""
    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(123.1), tmp_path)
    old = dict(hf_row)
    hf_row |= state
    _run(atmos_o, hf_row, _solve(2.1, converged=False), tmp_path)
    assert hf_row['F_atm'] == pytest.approx(2.1, rel=1e-12)
    _run(atmos_o, hf_row, _solve(244.0), tmp_path)
    hf_all = pd.DataFrame([old, hf_row])
    if resumed:
        atmos_o = _atmos()
    _run(atmos_o, hf_row, _solve(1.7, converged=False), tmp_path, hf_all=hf_all)
    assert hf_row['F_atm'] == pytest.approx(244.0, rel=1e-12)
    assert hf_row['atm_fluxes_carried'] == 1


@pytest.mark.parametrize(
    'rows',
    [
        [dict(_FLUX_ROW)],
        [{**_FLUX_ROW, 'atm_converged': -1.0}],
        [{**_FLUX_ROW, 'F_atm': math.nan, 'atm_converged': 1.0}],
        [{**_FLUX_ROW, 'T_surf': math.nan, 'atm_converged': 1.0}],
        [{**_FLUX_ROW, 'T_surf': 0.0, 'atm_converged': 1.0}],
        [{**_FLUX_ROW, 'F_olr': 0.0, 'atm_converged': 1.0}],
    ],
    ids=[
        'column-absent',
        'no-converged-row',
        'converged-row-not-finite',
        'surface-not-finite',
        'surface-not-positive',
        'olr-not-positive',
    ],
)
def test_run_atmosphere_stops_after_a_resume_without_a_usable_row(tmp_path, rows):
    """After a resume, a committed +1 row must pass the checks of a live column
    before its fluxes are carried; without one the run stops with status 22."""
    atmos_o, hf_row = _atmos(), _row()
    with pytest.raises(RuntimeError, match='no converged solve exists'):
        _run(
            atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path, hf_all=pd.DataFrame(rows)
        )
    assert (tmp_path / 'status').read_text().splitlines()[0] == '22'


@pytest.mark.parametrize('bad', [{'T_magma': math.nan}, {'T_magma': 0.0}, {'P_surf': math.nan}])
def test_a_row_without_a_melt_state_is_passed_over(bad):
    """The slope of a row with the held flux needs the viscosity of the melt at its T_magma and
    P_surf. A later +1 row without these numbers is passed over and stops nothing."""
    config = _config(surface_d='convection')
    config.interior_energetics.melt_viscosity = 'mgsio3'
    row = _FLUX_ROW | {'P_surf': 100.0, 'atm_converged': 1.0, 'boundary_layer_thickness': 0.01}
    record = atmos_wrapper._fluxes_from_rows(
        pd.DataFrame([row, row | {'F_atm': 9.0} | bad]), config
    )
    assert (record['F_atm'], record['F_atm_T_magma']) == (_FLUX_ROW['F_atm'], 4090.0)
    assert record['F_atm_slope'] > 0.0
    config.interior_energetics.melt_viscosity = 'constant'
    kept = atmos_wrapper._fluxes_from_rows(
        pd.DataFrame([row, row | {'F_atm': 9.0, 'P_surf': math.nan}]), config
    )
    assert kept['F_atm'] == 9  # the constant viscosity reads no pressure


@pytest.mark.parametrize('bad', [{'T_surf': 0.0}, {'F_olr': 0.0}], ids=['surface', 'olr'])
def test_run_atmosphere_resumes_from_the_last_usable_converged_row(tmp_path, bad):
    """A later +1 row that fails the checks of a live column is passed over; the fluxes
    come from the last +1 row that passes them, as the live record would hold."""
    hf_all = pd.DataFrame(
        [
            {**_FLUX_ROW, 'atm_converged': 1.0},
            {**_FLUX_ROW, 'F_atm': 219.2, **bad, 'atm_converged': 1.0},
        ]
    )
    record = atmos_wrapper._fluxes_from_rows(hf_all, _config())
    assert record.get('F_atm') == pytest.approx(_FLUX_ROW['F_atm'], rel=1e-12)
    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path, hf_all=hf_all)
    assert hf_row['F_atm'] == pytest.approx(_FLUX_ROW['F_atm'], rel=1e-12)
    assert hf_row['atm_fluxes_carried'] == 1


@pytest.mark.parametrize(
    ('row', 'expected'),
    [
        ({'atm_levels_stale': 4.0, 'atm_nonphysical_iters': 2.0}, (4, 2)),
        ({'atm_levels_stale': math.nan, 'atm_nonphysical_iters': math.inf}, (0, 0)),
        ({}, (0, 0)),
    ],
    ids=['stored', 'not-finite', 'absent'],
)
def test_restore_atmos_counts_reads_both_counts(row, expected):
    """Both counts come back from the last committed row; a count that is absent (an
    older helpfile) or not finite reads as 0."""
    atmos_o = _atmos()
    atmos_o.levels_stale_iters, atmos_o.nonphysical_iters = 9, 9
    atmos_wrapper.restore_atmos_counts(atmos_o, row)
    assert (atmos_o.levels_stale_iters, atmos_o.nonphysical_iters) == expected
    assert isinstance(atmos_o.nonphysical_iters, int)


@pytest.mark.parametrize(
    ('kind', 'expected'),
    [('filled', 1.0e3), ('rejected', 1.0e3), ('fourth-near', 1.0e3), ('fourth-far', 1.6e3)],
)
def test_the_time_step_reads_the_mark_the_atmosphere_writes(tmp_path, kind, expected):
    """The row that run_atmosphere writes, committed and read by next_step: a carried
    row holds dt, a rejected row with its own fluxes lets it grow."""
    n = 4 if kind.startswith('fourth') else 1
    from proteus.interior_energetics.timestep import next_step
    from tests.interior_energetics.test_timestep import (
        _make_config,
        _make_hf_all,
        _make_interior_o,
    )

    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(243.93), tmp_path)
    out = _solve(-130.0, False, FILLED) if kind == 'filled' else _solve(243.93, False)
    hf_row['T_magma'] -= 2.0 if kind == 'fourth-far' else 0.02
    for _ in range(n):
        _run(atmos_o, hf_row, out, tmp_path)
    hf_all = _make_hf_all(n_rows=12, dt_prev=1.0e3)
    hf_all.loc[hf_all.index[-1], 'atm_fluxes_carried'] = hf_row['atm_fluxes_carried']
    config = _make_config(hysteresis_iters=0, mushy_maximum=0.0)
    step_row = {'Time': 1e5, 'F_atm': 1.0e4, 'Phi_global': 1.0}
    dt = next_step(config, {}, step_row, hf_all, 1.0, interior_o=_make_interior_o())
    assert dt == pytest.approx(expected, rel=1e-9)
    assert hf_row['atm_fluxes_carried'] == int(kind != 'fourth-far')


def test_run_atmosphere_records_the_fluxes_of_a_module_without_the_check(tmp_path):
    """JANUS and dummy return no check result: their rows are as before."""
    atmos_o, hf_row = _atmos(), _row()
    out = _solve(243.93)
    del out['atm_nonphysical'], out['agni_converged']
    _run(atmos_o, hf_row, out, tmp_path)
    assert hf_row['F_atm'] == pytest.approx(243.93, rel=1e-12)
    assert hf_row['atm_converged'] == 1
    assert atmos_o.fluxes_converged['F_atm'] == pytest.approx(243.93, rel=1e-12)


# ---------------------------------------------------------------------------
# Property tests: any sequence of solves, live and resumed
# ---------------------------------------------------------------------------

_KINDS = ('ok', 'rejected', 'bad', 'bad_converged')
_ROW_KEYS = (
    'F_atm',
    'F_olr',
    'F_sct',
    'bond_albedo',
    'T_surf',
    'atm_converged',
    'atm_nonphysical_iters',
    'atm_fluxes_carried',
    'boundary_layer_thickness',
)


def _solve_of(kind, F, T_magma):
    """AGNI output of one solve of the given kind at flux F [W m-2]."""
    bad = kind.startswith('bad')
    out = _solve(
        F,
        converged=kind in ('ok', 'bad_converged'),
        nonphysical=FILLED if bad else '',
        T_magma=T_magma,
    )
    if bad:
        out.update({'F_atm': math.nan, 'F_olr': 64.0})
    return out


def _play(atmos_o, hf_row, steps, tmp, hf_all=None, surface_d=D_SKIN):
    """Run the solves in turn; return the committed rows and whether the run stopped."""
    rows = [] if hf_all is None else hf_all.to_dict('records')
    for kind, F, T_magma in steps:
        hf_row['T_magma'] = T_magma
        out = _solve_of(kind, F, T_magma)
        if surface_d == 'convection':
            update_surface_skin(
                _config(surface_d=surface_d), hf_row, pd.DataFrame(rows) if rows else None
            )
            out['T_surf'] = T_magma - F * hf_row['boundary_layer_thickness'] / K_SKIN
            out['skin_balance'] = (F, 1.0)
        try:
            _run(atmos_o, hf_row, out, tmp, pd.DataFrame(rows), surface_d=surface_d)
        except RuntimeError:
            return rows, True
        rows.append(dict(hf_row))
    return rows, False


@pytest.mark.physics_invariant
def test_rows_hold_the_invariants_for_any_sequence(tmp_path_factory):
    """For every row: F_atm, F_olr, F_sct and T_surf are finite; a converged,
    physical row equals its solve; a flagged row, and a rejected one of the first 3 solves
    in a row whose T_magma is in the range of the line of the converged one (within 10 %, and
    within 0.4 of the way to zero or 5.5 K), carries the last converged F_atm and is marked, and
    so does a rejected one up to the limit (6 here) when all rows since the converged solve are
    marked and T_magma and the input T_surf are within 1 K of that solve; the run stops exactly when a flagged row has nothing to carry or at the limit, counted since the
    last converged physical solve."""
    hypothesis = pytest.importorskip('hypothesis')
    st = hypothesis.strategies

    @hypothesis.settings(max_examples=60, deadline=None)
    @hypothesis.given(
        kinds=st.lists(st.sampled_from(_KINDS), min_size=1, max_size=12),
        fluxes=st.lists(st.floats(1.0, 2.0e5), min_size=12, max_size=12),
        temps=st.lists(
            st.one_of(st.floats(3999.0, 4001.0), st.floats(1.0e3, 6.0e3)),
            min_size=12,
            max_size=12,
        ),
    )
    @hypothesis.example(kinds=['ok', 'rejected'], fluxes=[1.0] * 12, temps=[4e3, 3970.0] * 6)
    @hypothesis.example(kinds=['ok', 'rejected'], fluxes=[1.0] * 12, temps=[4e3, 3985.0] * 6)
    @patch.object(atmos_wrapper, 'ATMOS_REJECTED_NEAR_MAX', 6)
    def check(kinds, fluxes, temps):
        tmp = tmp_path_factory.mktemp('seq')
        atmos_o, hf_row = _atmos(), _row()
        last_ok, T_ok, Ts_ok, streak, since, unbroken = None, math.nan, math.nan, 0, 0, True
        slope_ok = math.nan
        for kind, F, T_magma in zip(kinds, fluxes, temps):
            hf_row['T_magma'] = T_magma
            bad = kind.startswith('bad')
            since = 0 if kind == 'ok' else since + 1
            near = since <= 6 and unbroken and abs(T_magma - T_ok) <= 1.0
            near = near and abs(hf_row['T_surf'] - Ts_ok) <= 1.0
            on_line = last_ok is not None and abs(T_magma - T_ok) < 0.1 * T_ok
            on_line = on_line and abs(T_magma - T_ok) <= max(0.4 * last_ok / slope_ok, 5.5)
            carried = kind == 'rejected' and on_line and (since <= 3 or near)
            carried = bad or carried
            unbroken = kind == 'ok' or (unbroken and carried)
            out = _solve_of(kind, F, hf_row['T_magma'])
            if bad:
                streak += 1
                if last_ok is None or streak >= atmos_wrapper.ATMOS_NONPHYSICAL_MAX:
                    with pytest.raises(RuntimeError):
                        _run(atmos_o, hf_row, out, tmp)
                    return
            elif kind == 'ok':
                streak = 0  # only a converged physical solve resets the count
            _run(atmos_o, hf_row, out, tmp)
            assert np.isfinite([hf_row[k] for k in ('F_atm', 'F_olr', 'F_sct', 'T_surf')]).all()
            assert hf_row['atm_fluxes_carried'] == int(carried)
            if kind == 'ok':
                last_ok, T_ok, Ts_ok = F, T_magma, hf_row['T_surf']
                slope_ok = 4.0 * (F + 20.0) / T_magma  # that of `_run`
                assert (hf_row['F_atm'], hf_row['atm_converged']) == (F, 1)
            else:
                assert hf_row['F_atm'] == (last_ok if carried else F)
                assert hf_row['atm_converged'] == -1

    check()


@pytest.mark.physics_invariant
@pytest.mark.parametrize('surface_d', [D_SKIN, 'convection'])
def test_a_resume_at_any_row_continues_as_the_live_run(tmp_path_factory, surface_d):
    """Resumed after any committed row, with a fresh struct, the counts restored by
    ``restore_atmos_counts`` and the record read from the committed rows, the run
    writes the same fluxes, surface, counts and marks as the live run and stops
    at the same solve. Each row that is converged or carried conducts its own F_atm through
    the skin, with a fixed thickness and with one from convection."""
    hypothesis = pytest.importorskip('hypothesis')
    st = hypothesis.strategies

    @hypothesis.settings(max_examples=40, deadline=None)
    @hypothesis.given(
        kinds=st.lists(st.sampled_from(_KINDS), min_size=2, max_size=10),
        fluxes=st.lists(st.floats(1.0, 2.0e5), min_size=10, max_size=10),
        cooling=st.lists(
            st.one_of(st.floats(0.0, 0.4), st.floats(0.0, 50.0)), min_size=10, max_size=10
        ),
    )
    @patch.object(atmos_wrapper, 'ATMOS_REJECTED_NEAR_MAX', 6)
    def check(kinds, fluxes, cooling):
        # a converged first solve, so that most sequences reach a resume point
        steps = list(zip(['ok', *kinds], fluxes, 4086.7 - np.cumsum([0.0, *cooling])))
        tmp = tmp_path_factory.mktemp('resume')
        live, live_stopped = _play(_atmos(), _row(), steps, tmp, surface_d=surface_d)
        for row in live:
            if row['atm_converged'] == 1 or row['atm_fluxes_carried']:
                drop = row['F_atm'] * row['boundary_layer_thickness'] / K_SKIN
                assert row['T_magma'] - row['T_surf'] == pytest.approx(drop, abs=1e-9)
        for k in range(1, len(live) + 1):
            atmos_o = _atmos()
            atmos_wrapper.restore_atmos_counts(atmos_o, live[k - 1])
            hf_row = dict(live[k - 1])
            before = pd.DataFrame(live[:k])
            rows, stopped = _play(atmos_o, hf_row, steps[k:], tmp, before, surface_d)
            assert stopped == live_stopped
            assert len(rows) == len(live)
            for resumed_row, live_row in zip(rows[k:], live[k:]):
                assert [resumed_row[key] for key in _ROW_KEYS] == pytest.approx(
                    [live_row[key] for key in _ROW_KEYS], rel=1e-12, abs=1e-9
                )

    check()


@pytest.mark.physics_invariant
@pytest.mark.parametrize(('dT', 'last'), [(1.5, 3), (0.9, 30)], ids=['far', 'near'])
def test_the_carry_counts_the_short_rows_of_a_freezing_core_boundary(tmp_path, dT, last):
    """An interior step that ends where the lowest cell passes a melt level writes a row, so the
    model time between 2 rejected solves changes from 100 yr to 1 yr. The limits count
    rows: 3 at 1.5 K from the last converged solve and 30 at 0.9 K, not 4 and not 31. The next
    rejected row, with the other sign, ends the run."""
    from proteus.utils.solve_outcomes import stop_on_wrong_flux

    atmos_o, hf_row = (
        _atmos(),
        _row() | {'Phi_global': 0.013, 'n_impacts_applied': 0.0, 'bol_scale': 1.0},
    )
    _run(atmos_o, hf_row, _solve(200.0), tmp_path)
    hf_row['T_magma'] -= dT
    for n in range(1, last + 2):
        hf_row['Time'] += 1.0 if n % 3 else 100.0
        _run(atmos_o, hf_row, _solve(-9.5e4, converged=False, F_olr=3.0e5), tmp_path)
        rows = pd.DataFrame(atmos_o.committed[:-1])
        assert hf_row['atm_fluxes_carried'] == int(n <= last)
        if n <= last:
            stop_on_wrong_flux({'output': str(tmp_path)}, hf_row, rows, atmos_o)
            assert hf_row['F_atm'] == pytest.approx(200.0, rel=1e-12)
    with (
        patch('proteus.utils.coupler.WriteHelpfileToCSV'),
        pytest.raises(RuntimeError, match='from 200 to -95000 W'),
    ):
        stop_on_wrong_flux({'output': str(tmp_path)}, hf_row, rows, atmos_o)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('bad', [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize('key', ['T_magma', 'T_surf'])
def test_a_temperature_that_is_not_finite_is_not_near_the_record(key, bad):
    """A T_magma or T_surf that is not finite, on either side of the comparison, ends the carry
    after the third rejected solve, and at once for a T_magma with 'follow'. Equal finite values
    do not."""
    hf_all = pd.DataFrame({'atm_fluxes_carried': [0.0] + [1.0] * 3})
    row = {'T_magma': 4000.0, 'T_surf': 3900.0}
    flux = {'F_atm': 1.0e5, 'F_atm_slope': 100.0}
    record = atmos_wrapper._flux_regime({}, _config()) | row | flux
    carries = atmos_wrapper.rejected_row_carries
    assert carries(record, row, hf_all, 4, _config())
    for then, now in ((row[key], bad), (bad, row[key]), (bad, bad)):
        args = (record | {key: then}, row | {key: now}, hf_all)
        for law, third in (('held', True), ('follow', key == 'T_surf')):
            assert [carries(*args, n, _config(law=law)) for n in (3, 4)] == [third, False]


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'surface_d, carries', [(D_SKIN, False), ('saturation', False), ('convection', True)]
)
def test_a_surface_that_moves_with_its_layer_is_near_the_record(surface_d, carries):
    """T_surf is 3.5 K from the last converged solve and T_magma 0.01 K. A layer from convection
    moves T_surf by itself, so the fourth rejected solve still carries; under another
    skin something else has moved the surface. T_magma 1.1 K away ends every long carry."""
    hf_all = pd.DataFrame({'atm_fluxes_carried': [0.0] + [1.0] * 3})
    config = _config(surface_d=surface_d)
    row = {'boundary_layer_thickness': D_SKIN, 'boundary_layer_conductivity': K_SKIN}
    record = atmos_wrapper._flux_regime(row, config) | {'T_magma': 2500.0, 'T_surf': 1100.0}
    record |= {'F_atm': 1.0e5, 'F_atm_slope': 100.0}
    row |= {'T_magma': 2499.99, 'T_surf': 1096.5}
    assert atmos_wrapper.rejected_row_carries(record, row, hf_all, 4, config) is carries
    row['T_surf'] = 1100.0
    assert atmos_wrapper.rejected_row_carries(record, row, hf_all, 4, config)
    row['T_magma'] = 2498.9
    assert not atmos_wrapper.rejected_row_carries(record, row, hf_all, 4, config)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('slope, carries', [(37.0, True), (162.0, True), (400.0, False)])
def test_a_steep_flux_is_not_carried_far(slope, carries):
    """35 K below the temperature of its flux of 14250 W/m2, a line of 162 W/m2/K keeps 0.60 of it
    and one of 400 W/m2/K 0.02. The interior would refuse the last one, so the rejected solve
    keeps its own flux. 5 K below, each line is taken. With the held flux there is no line."""
    hf_all = pd.DataFrame({'atm_fluxes_carried': [0.0]})
    record = atmos_wrapper._flux_regime({}, _config()) | {
        'F_atm': 14250.0,
        'F_atm_slope': slope,
        'T_magma': 1401.0,
        'T_surf': 700.0,
    }
    far, near = {'T_magma': 1366.0, 'T_surf': 700.0}, {'T_magma': 1396.0, 'T_surf': 700.0}
    for law, takes in (('held', True), ('follow', carries)):
        args = (hf_all, 1, _config(law=law))
        assert atmos_wrapper.rejected_row_carries(record, far, *args) is takes
        assert atmos_wrapper.rejected_row_carries(record, near, *args) is True


# ---------------------------------------------------------------------------
# Stored rows of runs: the flux that a rejected solve writes
# ---------------------------------------------------------------------------

_LONG_GAPS = ('long_gap_13', 'long_gap_9', 'long_gap_7')


def _stored_rows():
    """Stored rows around the rejected solves of runs, grouped by gap."""
    path = Path(__file__).parents[1] / 'data' / 'atmos_clim' / 'rejected_solves.csv'
    return dict(list(pd.read_csv(path, comment='#').groupby('gap', sort=False)))


def _stored_solve(row):
    """AGNI output of a stored row."""
    out = {key: row[key] for key in ('F_atm', 'F_olr', 'F_sct', 'T_surf')}
    return out | {
        'albedo': row['bond_albedo'],
        'agni_converged': row['atm_converged'] == 1,
        'atm_nonphysical': '',
    }


def _replay(rows, T_magma, tmp_path):
    """F_atm [W m-2] that PROTEUS writes for the stored solves in ``rows`` at ``T_magma`` [K]."""
    atmos_o, hf_row = _atmos(), _row()
    for T, (_, row) in zip(T_magma, rows.iterrows()):
        hf_row['T_magma'] = T
        _run(atmos_o, hf_row, _stored_solve(row), tmp_path)
    return [row['F_atm'] for row in atmos_o.committed]


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_rejected_solve_writes_a_flux_near_its_converged_neighbours(
    tmp_path, validation_plot
):
    """Validation on 90 rejected solves of 26 stored runs. The reference is F_atm between the
    converged rows on both sides, linear in time. The written flux stays within 15 % of it,
    where the solve's own flux is off by over 25 % in 25 rows and by over 500 % at most."""
    own, written = [], []
    for name, gap in _stored_rows().items():
        if name in _LONG_GAPS:
            continue
        atmos_o, hf_row = _atmos(), _row()
        before, after = gap.iloc[0], gap.iloc[-1]
        for _, row in gap.iloc[:-1].iterrows():
            hf_row['T_magma'] = row['T_magma']
            _run(atmos_o, hf_row, _stored_solve(row), tmp_path)
            if row['atm_converged'] == 1:
                continue
            reference = np.interp(
                row['Time'], [before['Time'], after['Time']], [before['F_atm'], after['F_atm']]
            )
            own.append(abs(row['F_atm'] / reference - 1.0))
            written.append(abs(hf_row['F_atm'] / reference - 1.0))
            expected = row['T_surf']
            if hf_row['atm_fluxes_carried']:
                expected = row['T_magma'] - (before['T_magma'] - before['T_surf'])
            assert hf_row['T_surf'] == pytest.approx(expected, abs=1e-9)

    own, written = np.array(own), np.array(written)
    assert len(own) == 90
    assert written.max() < REJECTED_FLUX_RTOL
    assert np.sum(own > 0.25) == 25
    assert own.max() > 5.0

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        lo, hi = 1e-5, 20.0
        ax.loglog(
            [lo, hi],
            [lo, hi],
            ls=':',
            lw=1.2,
            alpha=0.6,
            color=plt.rcParams['text.color'],
            label='equal errors',
        )
        ax.axhline(REJECTED_FLUX_RTOL, ls='--', lw=1.2, color='C1', label='test limit')
        ax.loglog(own, written, 'o', ms=4, mfc='none', color='C0', label='rejected solve')
        ax.set(xlim=(lo, hi), ylim=(lo, 1.0))
        ax.minorticks_off()
        ax.set_xlabel('error of the own flux of the solve')
        ax.set_ylabel('error of the written flux')
        fig.legend(loc='outside upper center', ncols=3, fontsize=8)
        return fig

    validation_plot(figure, 'atmos_clim_rejected_solve_flux')


@pytest.mark.physics_invariant
def test_the_stored_hot_gap_keeps_its_own_fluxes_from_the_fourth_row(tmp_path):
    """A molten planet that cools by 650 K over 14 rejected solves: T_magma leaves the last
    converged state at once, so the recorded flux covers 3 rows and no more. It would be 36 %
    too high at the end of the gap."""
    gap = _stored_rows()['hot_gap_14']
    written = _replay(gap.iloc[:-1], gap['T_magma'], tmp_path)
    F_ok = gap['F_atm'].iloc[0]
    assert written == [F_ok] * 4 + gap['F_atm'].iloc[4:-1].tolist()
    assert len(written) == 15
    assert F_ok / gap['F_atm'].iloc[-1] - 1.0 == pytest.approx(0.36, abs=0.01)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_long_gap_writes_the_flux_of_the_converged_rows_at_the_same_t_magma(
    tmp_path, validation_plot
):
    """Validation on the 13 rejected solves in a row of a stored run whose T_magma falls by
    0.019 K per row under the carried flux. The reference is the line F_atm(T_magma) through the
    4 converged rows next to the gaps of the same planet from a perturbed start."""
    data = _stored_rows()
    twin = pd.concat([data[name] for name in _LONG_GAPS[1:]])
    twin = twin[twin['atm_converged'] == 1]
    T_mean = twin['T_magma'].mean()
    line = np.polyfit(twin['T_magma'] - T_mean, twin['F_atm'], 1)
    assert len(twin) == 4
    np.testing.assert_allclose(
        np.polyval(line, twin['T_magma'] - T_mean), twin['F_atm'], rtol=0.01
    )

    gap = data[_LONG_GAPS[0]]
    T_ok, F_ok = gap['T_magma'].iloc[0], gap['F_atm'].iloc[0]
    # the first rejected row has cooled for 1 step under the last converged flux
    n = np.arange(len(gap))
    T_magma = T_ok + (gap['T_magma'].iloc[1] - T_ok) * n
    written = _replay(gap, T_magma, tmp_path)
    reference = np.polyval(line, T_magma - T_mean)
    # all rejected rows are cooler than the coolest reference row, by at most 0.24 K
    coolest = twin['T_magma'].min()
    assert 0.0 < coolest - T_magma[1:].max() < 0.02
    assert coolest - T_magma.min() < 0.24
    error = np.abs(np.array(written) / reference - 1.0)
    own_error = np.abs(gap['F_atm'].to_numpy() / reference - 1.0)
    assert written == [F_ok] * 14
    assert error.max() < LONG_GAP_RTOL
    assert own_error[1:].min() > 10.0

    def figure():
        import matplotlib.pyplot as plt

        fig, (top, bot) = plt.subplots(2, 1, figsize=(6.4, 5.4), sharex=True)
        top.plot(n[1:], gap['F_atm'].iloc[1:], 's', ms=5, mfc='none', color='C1')
        top.plot(n, written, 'o', ms=5, color='C0')
        top.plot(n, reference, '-', lw=1.2, color=plt.rcParams['text.color'])
        top.set(ylabel='$F_\\mathrm{atm}$ [W m$^{-2}$]', ylim=(-180.0, 260.0))
        bot.semilogy(n[1:], 100.0 * own_error[1:], 's', ms=5, mfc='none', color='C1')
        bot.semilogy(n, 100.0 * error, 'o', ms=5, color='C0')
        bot.axhline(100.0 * LONG_GAP_RTOL, ls='--', lw=1.2, color='C2')
        bot.set(xlabel='solves since the last converged one', ylabel='error [%]')
        bot.set(ylim=(0.3, 1.0e4), xlim=(-0.6, 13.6))
        bot.minorticks_off()
        handles = [*top.lines[:3], bot.lines[2]]
        labels = ['own flux of the solve', 'written flux', 'reference', 'test limit']
        fig.legend(handles, labels, loc='outside upper center', ncols=4, fontsize=8)
        return fig

    validation_plot(figure, 'atmos_clim_long_rejected_gap')
