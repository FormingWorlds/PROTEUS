"""Unit tests for a column that cannot set the energy balance.

Covers ``nonphysical_column`` (the AGNI column check, including the AGNI fill
value for a non-finite SOCRATES flux) and ``carry_converged_fluxes`` with its
wiring through ``run_atmosphere``: such a column takes F_atm, F_olr, F_sct and
the albedo of the last converged solve, the surface temperature follows the
skin balance, and the run stops after ``ATMOS_NONPHYSICAL_MAX`` consecutive
columns or at once when no converged solve exists to carry from.

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import proteus.atmos_clim.agni as agni_mod
import proteus.atmos_clim.wrapper as atmos_wrapper
from proteus.atmos_clim.common import Atmos_t

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

FILL = 1.0  # AGNI FILL_FINITE_FLUX at the AGNI version PROTEUS pins
D_SKIN, K_SKIN = 0.01, 2.0  # m, W m-1 K-1


# ---------------------------------------------------------------------------
# nonphysical_column
# ---------------------------------------------------------------------------


def _fake_jl(fill):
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
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl(FILL))
    reason = agni_mod.nonphysical_column(_column([120.0, 140.0]), 240.0, 260.0, 3.0, 4085.0)
    assert reason == ''


def test_nonphysical_column_flags_every_band_at_the_fill_value(monkeypatch):
    """The pure-steam state at 270 bar: SOCRATES returns NaN in every band and
    AGNI stores its fill value, so F_olr equals the band count."""
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl(FILL))
    col = _column(np.full(64, FILL), np.full(64, 0.5))
    reason = agni_mod.nonphysical_column(col, -130.0, 64.0, 32.0, 2100.0)
    assert reason.startswith('64 longwave and 0 shortwave bands')


def test_nonphysical_column_reads_the_fill_value_from_agni(monkeypatch):
    """A changed AGNI constant moves the test with it: bands at 7 are flagged
    under a fill of 7, and bands at 1 are then ordinary fluxes."""
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl(7.0))
    assert agni_mod.nonphysical_column(_column([1.0, 1.0]), 50.0, 2.0, 3.0, 2000.0) == ''
    reason = agni_mod.nonphysical_column(_column([7.0, 9.0]), 50.0, 16.0, 3.0, 2000.0)
    assert reason.startswith('1 longwave')


@pytest.mark.parametrize('band', [math.nextafter(FILL, 2.0), math.nextafter(FILL, 0.0)])
def test_nonphysical_column_takes_only_the_exact_fill_value(monkeypatch, band):
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl(FILL))
    assert agni_mod.nonphysical_column(_column([band, 5.0]), 5.0, 6.0, 3.0, 2000.0) == ''


def test_nonphysical_column_flags_a_shortwave_band_at_the_fill_value(monkeypatch):
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl(FILL))
    reason = agni_mod.nonphysical_column(
        _column([5.0, 6.0], [FILL, 2.0]), 9.0, 11.0, 3.0, 2000.0
    )
    assert reason.startswith('0 longwave and 1 shortwave')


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
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl(FILL))
    assert agni_mod.nonphysical_column(_column([5.0, 6.0]), *values).startswith(start)


def test_nonphysical_column_allows_a_negative_net_flux(monkeypatch):
    """A planet that absorbs more than it emits has F_atm < 0; that alone is physical."""
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl(FILL))
    assert agni_mod.nonphysical_column(_column([5.0, 6.0]), -40.0, 11.0, 3.0, 300.0) == ''


# ---------------------------------------------------------------------------
# carry_converged_fluxes through run_atmosphere
# ---------------------------------------------------------------------------


def _config(surf_state='skin', surface_d=D_SKIN):
    return SimpleNamespace(
        atmos_clim=SimpleNamespace(
            module='agni',
            albedo_pl=0.0,
            rayleigh=False,
            cloud_enabled=False,
            surf_state=surf_state,
            surface_d=surface_d,
            surface_k=K_SKIN,
        ),
        interior_energetics=SimpleNamespace(module='aragog'),
    )


def _row(T_magma=4086.7):
    return {
        'Time': 1.0e6,
        'T_magma': T_magma,
        'T_surf': T_magma - 1.0,
        'boundary_layer_thickness': D_SKIN,
        'boundary_layer_conductivity': K_SKIN,
        'M_planet': 5.0e25,
        'F_int': 240.0,
        'F_atm': 240.0,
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


def _solve(F_atm, converged=True, nonphysical='', T_magma=4086.7, F_olr=None):
    """Module output of one AGNI call, with a surface on the skin balance."""
    return {
        'F_atm': F_atm,
        'F_olr': F_olr if F_olr is not None else F_atm + 20.0,
        'F_sct': 3.0,
        'albedo': 0.0125,
        'T_surf': T_magma - F_atm * D_SKIN / K_SKIN,
        'agni_converged': converged,
        'atm_nonphysical': nonphysical,
    }


def _run(atmos_o, hf_row, out, tmp_path, hf_all=None, surf_state='skin', surface_d=D_SKIN):
    with (
        patch('proteus.atmos_clim.agni.update_agni_atmos', side_effect=lambda a, *_, **__: a),
        patch('proteus.atmos_clim.agni.run_agni', return_value=(atmos_o._atm, dict(out))),
    ):
        atmos_wrapper.run_atmosphere(
            atmos_o,
            _config(surf_state, surface_d),
            {'output': str(tmp_path)},
            {'total': 5},
            [1.0],
            [1.0],
            False,
            hf_all,
            hf_row,
        )


def _atmos():
    atmos_o = Atmos_t()
    atmos_o._atm = object()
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
    assert hf_row['atm_converged'] == 1.0

    hf_row['T_magma'] = 4086.47
    _run(atmos_o, hf_row, _solve(-130.0, False, FILLED, F_olr=64.0), tmp_path)
    assert hf_row['F_atm'] == pytest.approx(243.93, rel=1e-12)
    assert hf_row['F_olr'] == pytest.approx(263.93, rel=1e-12)
    assert hf_row['F_sct'] == pytest.approx(3.0, rel=1e-12)
    assert hf_row['bond_albedo'] == pytest.approx(0.0125, rel=1e-12)
    assert hf_row['F_net'] == pytest.approx(240.0 - 243.93, rel=1e-9)
    # the recorded offset is 243.93 d/k = 1.21965 K, applied at this step's T_magma
    assert hf_row['T_surf'] == pytest.approx(4086.47 - 243.93 * D_SKIN / K_SKIN, rel=1e-12)
    assert atmos_o.fluxes_converged['surface_offset'] == pytest.approx(1.21965, rel=1e-9)
    assert hf_row['atm_converged'] == -1.0
    assert atmos_o.converged is False
    assert atmos_o.nonphysical_iters == 1
    assert 'atm_nonphysical' not in hf_row


def test_run_atmosphere_surface_follows_t_magma_over_carried_rows(tmp_path):
    """Over consecutive carried rows the surface keeps the recorded offset while
    T_magma moves, so it stays continuous with the converged rows."""
    atmos_o, hf_row = _atmos(), _row()
    out = _solve(243.93)
    out['T_surf'] = hf_row['T_magma'] - 940.9  # a solve off the skin balance
    _run(atmos_o, hf_row, out, tmp_path)
    for T_magma in (4060.0, 4033.5):
        hf_row['T_magma'] = T_magma
        _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path)
        assert hf_row['T_surf'] == pytest.approx(T_magma - 940.9, rel=1e-12)


def test_run_atmosphere_keeps_the_input_surface_when_a_skin_is_gone(tmp_path):
    """A record from a skin solve carries no offset onto a step whose surface is
    fixed (a saturation skin without a layer): the surface stays T_magma."""
    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(243.93), tmp_path, surface_d='saturation')
    assert atmos_o.fluxes_converged['surface_offset'] > 1.0
    hf_row['boundary_layer_thickness'] = 0.0
    hf_row['T_magma'] = 4070.0
    _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path, surface_d='saturation')
    assert hf_row['T_surf'] == 4070.0
    assert hf_row['F_atm'] == pytest.approx(243.93, rel=1e-12)


def test_run_atmosphere_keeps_the_input_surface_when_the_offset_exceeds_t_magma(tmp_path):
    """An offset larger than this step's T_magma would give T_surf <= 0; the row
    keeps the input surface instead."""
    atmos_o, hf_row = _atmos(), _row()
    out = _solve(243.93)
    out['T_surf'] = hf_row['T_magma'] - 3000.0
    _run(atmos_o, hf_row, out, tmp_path)
    hf_row['T_magma'], hf_row['T_surf'] = 1500.0, 1480.0
    _run(atmos_o, hf_row, _solve(-130.0, False, FILLED, T_magma=1500.0), tmp_path)
    assert hf_row['T_surf'] == 1480.0


def test_run_atmosphere_keeps_the_input_surface_at_an_offset_equal_to_t_magma(tmp_path):
    """The edge: an offset equal to this step's T_magma gives T_surf = 0 K, which is not
    positive, so the row keeps the input surface."""
    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(243.93), tmp_path)
    offset = atmos_o.fluxes_converged['surface_offset']
    hf_row['T_magma'], hf_row['T_surf'] = offset, 1480.0
    _run(atmos_o, hf_row, _solve(-130.0, False, FILLED, T_magma=offset), tmp_path)
    assert hf_row['T_surf'] == 1480.0


def test_run_atmosphere_takes_a_missing_reason_as_a_usable_column(tmp_path):
    """A module that returns None as the reason has flagged nothing."""
    atmos_o, hf_row = _atmos(), _row()
    out = _solve(243.93)
    out['atm_nonphysical'] = None
    _run(atmos_o, hf_row, out, tmp_path)
    assert hf_row['atm_converged'] == 1.0
    assert atmos_o.nonphysical_iters == 0


def test_run_atmosphere_stop_counts_flagged_columns_since_a_converged_solve(tmp_path):
    """Rejected columns with usable fluxes between flagged ones do not reset the
    count: the 3rd flagged column since the last converged solve stops the run;
    a converged solve resets it."""
    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(243.93), tmp_path)
    for _ in range(atmos_wrapper.ATMOS_NONPHYSICAL_MAX - 1):
        _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path)
        _run(atmos_o, hf_row, _solve(500.0, converged=False), tmp_path)
    with pytest.raises(RuntimeError, match='3 solves'):
        _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path)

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

    surfaces = []
    for resumed in (False, True):
        if resumed:
            atmos_o = _atmos()
        row = dict(hf_row, boundary_layer_thickness=D_SKIN, T_magma=4070.0, T_surf=4000.0)
        hf_all = _committed([committed]) if resumed else None
        _run(
            atmos_o, row, _solve(-130.0, False, FILLED), tmp_path, hf_all, 'skin', 'saturation'
        )
        surfaces.append(row['T_surf'])
    assert surfaces == [4000.0, 4000.0]


def test_run_atmosphere_writes_the_count_of_flagged_columns(tmp_path):
    """The count reaches the row, where a resume reads it back."""
    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(243.93), tmp_path)
    assert hf_row['atm_nonphysical_iters'] == 0.0
    _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path)
    _run(atmos_o, hf_row, _solve(500.0, converged=False), tmp_path)
    assert hf_row['atm_nonphysical_iters'] == 1.0


def test_run_atmosphere_stops_at_the_next_flagged_column_after_a_resume(tmp_path):
    """A resume that restored 2 flagged columns stops at the next one."""
    atmos_o, hf_row = _atmos(), _row()
    atmos_o.nonphysical_iters = 2
    hf_all = _committed([{**_FLUX_ROW, 'atm_converged': 1.0}])
    with pytest.raises(RuntimeError, match='in 3 solves since the last converged'):
        _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path, hf_all=hf_all)


def test_run_atmosphere_carries_over_a_filled_column_that_converged(tmp_path):
    """The check applies to a converged solve too: it is then not converged."""
    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(243.93), tmp_path)
    _run(atmos_o, hf_row, _solve(-130.0, True, FILLED, F_olr=64.0), tmp_path)
    assert hf_row['F_atm'] == pytest.approx(243.93, rel=1e-12)
    assert hf_row['atm_converged'] == -1.0
    assert atmos_o.converged is False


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


def test_run_atmosphere_stops_after_the_limit_of_consecutive_columns(tmp_path):
    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(243.93), tmp_path)
    for _ in range(atmos_wrapper.ATMOS_NONPHYSICAL_MAX - 1):
        _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path)
    with pytest.raises(RuntimeError, match='in 3 solves since the last converged'):
        _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path)
    assert (tmp_path / 'status').read_text().splitlines()[0] == '22'


def test_run_atmosphere_keeps_the_fluxes_of_a_rejected_physical_column(tmp_path):
    """A rejected column with usable fluxes keeps its own (copy vs carry is open)."""
    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(243.93), tmp_path)
    _run(atmos_o, hf_row, _solve(460.7, converged=False), tmp_path)
    assert hf_row['F_atm'] == pytest.approx(460.7, rel=1e-12)
    assert hf_row['atm_converged'] == -1.0
    # and does not replace the record of the last converged solve
    assert atmos_o.fluxes_converged['F_atm'] == pytest.approx(243.93, rel=1e-12)


def test_run_atmosphere_stops_at_once_without_a_converged_solve(tmp_path):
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


def _committed(rows):
    return pd.DataFrame(rows)


def test_run_atmosphere_carries_from_the_last_converged_row_after_a_resume(tmp_path):
    """The record is empty after a resume, so the last committed +1 row is used,
    not a later rejected row; its offset T_magma - T_surf moves with T_magma."""
    hf_all = _committed(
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
    assert hf_row['atm_nonphysical_iters'] == 1.0


@pytest.mark.parametrize(
    'rows',
    [
        [dict(_FLUX_ROW)],
        [{**_FLUX_ROW, 'atm_converged': -1.0}],
        [{**_FLUX_ROW, 'F_atm': math.nan, 'atm_converged': 1.0}],
        [{**_FLUX_ROW, 'T_surf': math.nan, 'atm_converged': 1.0}],
    ],
    ids=['column-absent', 'no-converged-row', 'converged-row-not-finite', 'surface-not-finite'],
)
def test_run_atmosphere_stops_after_a_resume_without_a_usable_row(tmp_path, rows):
    atmos_o, hf_row = _atmos(), _row()
    with pytest.raises(RuntimeError, match='no converged solve exists'):
        _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path, hf_all=_committed(rows))


def test_run_atmosphere_records_the_fluxes_of_a_module_without_the_check(tmp_path):
    """JANUS and dummy return no check result: their rows are as before."""
    atmos_o, hf_row = _atmos(), _row()
    out = _solve(243.93)
    del out['atm_nonphysical'], out['agni_converged']
    _run(atmos_o, hf_row, out, tmp_path)
    assert hf_row['F_atm'] == pytest.approx(243.93, rel=1e-12)
    assert hf_row['atm_converged'] == 1.0
    assert atmos_o.fluxes_converged['F_atm'] == pytest.approx(243.93, rel=1e-12)


# ---------------------------------------------------------------------------
# Property test: invariants over any sequence of solves
# ---------------------------------------------------------------------------

_KINDS = st.sampled_from(['ok', 'rejected', 'bad', 'bad_converged'])


@settings(max_examples=60, deadline=None)
@given(
    kinds=st.lists(_KINDS, min_size=1, max_size=12),
    fluxes=st.lists(st.floats(1.0, 2.0e5), min_size=12, max_size=12),
)
def test_rows_hold_the_invariants_for_any_sequence(tmp_path_factory, kinds, fluxes):
    """For every row: F_atm, F_olr, F_sct and T_surf are finite; a converged,
    physical row equals its solve; a non-physical row carries the last converged
    F_atm; the run stops exactly when there is nothing to carry or at the limit,
    counted since the last converged physical solve."""
    tmp = tmp_path_factory.mktemp('seq')
    atmos_o, hf_row = _atmos(), _row()
    last_ok, streak = None, 0
    for kind, F in zip(kinds, fluxes):
        bad = kind.startswith('bad')
        out = _solve(
            F, converged=kind in ('ok', 'bad_converged'), nonphysical=FILLED if bad else ''
        )
        if bad:
            out.update({'F_atm': math.nan, 'F_olr': 64.0})
            streak += 1
            if last_ok is None or streak >= atmos_wrapper.ATMOS_NONPHYSICAL_MAX:
                with pytest.raises(RuntimeError):
                    _run(atmos_o, hf_row, out, tmp)
                return
        elif kind == 'ok':
            streak = 0  # only a converged physical solve resets the count
        _run(atmos_o, hf_row, out, tmp)
        for key in ('F_atm', 'F_olr', 'F_sct', 'T_surf'):
            assert np.isfinite(hf_row[key]), key
        if kind == 'ok':
            last_ok = F
            assert hf_row['F_atm'] == F
            assert hf_row['atm_converged'] == 1.0
        elif bad:
            assert hf_row['F_atm'] == last_ok
            assert hf_row['atm_converged'] == -1.0
        else:
            assert hf_row['F_atm'] == F
