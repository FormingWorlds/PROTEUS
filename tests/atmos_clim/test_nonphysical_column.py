"""Unit tests for a column that cannot set the energy balance.

Covers ``nonphysical_column`` (the AGNI column check, including the AGNI fill
value for a non-finite SOCRATES flux) and ``carry_converged_fluxes`` with its
wiring through ``run_atmosphere``: such a column takes F_atm, F_olr, F_sct and
the albedo of the last converged solve, the surface keeps the offset of the
recorded skin solve, and the run stops at the ``ATMOS_NONPHYSICAL_MAX``-th such
column since the last converged solve, or at once when no converged solve exists
to carry from. The restore of a resume is checked against the live run.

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


def _config(surf_state='skin', surface_d=D_SKIN):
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
        ),
        interior_energetics=SimpleNamespace(module='aragog'),
        outgas=SimpleNamespace(surface_pressure='thin'),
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
    """One ``run_atmosphere`` call that returns ``out`` as the AGNI output."""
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
    """Fresh atmosphere struct, as at the start of a run or a resume."""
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
    assert hf_row['atm_converged'] == 1
    assert hf_row['atm_fluxes_carried'] == 0.0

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
    assert hf_row['atm_converged'] == -1
    assert hf_row['atm_fluxes_carried'] == 1
    assert atmos_o.converged is False
    assert atmos_o.nonphysical_iters == 1
    assert 'atm_nonphysical' not in hf_row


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
        _run(
            atmos_o, row, _solve(-130.0, False, FILLED), tmp_path, hf_all, 'skin', 'saturation'
        )
        surfaces.append(row['T_surf'])
        assert row['F_atm'] == pytest.approx(243.93, rel=1e-12)
    assert surfaces == [T_input, T_input]


def test_run_atmosphere_writes_the_count_and_the_carried_mark(tmp_path):
    """The count and the mark of a carried row reach the row, where the time step
    and a resume read them: a rejected column with its own fluxes keeps the count
    and is not marked, a flagged column raises the count and is marked."""
    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(243.93), tmp_path)
    assert (hf_row['atm_nonphysical_iters'], hf_row['atm_fluxes_carried']) == (0, 0)
    _run(atmos_o, hf_row, _solve(-130.0, False, FILLED), tmp_path)
    assert (hf_row['atm_nonphysical_iters'], hf_row['atm_fluxes_carried']) == (1, 1)
    _run(atmos_o, hf_row, _solve(500.0, converged=False), tmp_path)
    assert (hf_row['atm_nonphysical_iters'], hf_row['atm_fluxes_carried']) == (1, 0)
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


@pytest.mark.parametrize('option', ['column', 'thin'])
def test_run_atmosphere_keeps_the_profile_of_the_last_physical_solve(tmp_path, option):
    """For ``outgas.surface_pressure = 'column'`` the temperatures of a converged physical column
    are stored, and a filled column that converged does not replace them. The thin relation
    stores none."""
    atmos_o, hf_row = _atmos(), _row()
    config = _config()
    config.outgas.surface_pressure = option
    column = SimpleNamespace(
        p=[1.0, 1.0e5], tmp=[900.0, 2000.0], transparent=False, hill_radius=1.0e9,
        hydrograv_maxdr=6.4e6, r=[7.1e6], rl=[7.2e6, 7.0e6], **{'layer_ρ': [1.0]},
    )  # fmt: skip

    def run(out, temperature):
        column.tmp = [temperature, 2000.0]
        atmos_o._atm = column
        with (
            patch('proteus.atmos_clim.agni.update_agni_atmos', side_effect=lambda a, *_: a),
            patch('proteus.atmos_clim.agni.run_agni', return_value=(atmos_o._atm, dict(out))),
            patch.object(atmos_wrapper, 'clip_radius_to_hill', side_effect=lambda c, r, x: x),
        ):
            atmos_wrapper.run_atmosphere(
                atmos_o, config, {'output': str(tmp_path)}, {'total': 5},
                [1.0], [1.0], False, None, hf_row,
            )  # fmt: skip

    run(_solve(243.93), 900.0)
    expected = ([1.0, 1.0e5], [900.0, 2000.0]) if option == 'column' else None
    assert atmos_o.column_profile == expected
    run(_solve(-130.0, True, FILLED, F_olr=64.0), 300.0)
    assert atmos_o.converged is False
    assert atmos_o.column_profile == expected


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


def test_run_atmosphere_keeps_the_fluxes_of_a_rejected_physical_column(tmp_path):
    """A rejected column with usable fluxes keeps its own."""
    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(243.93), tmp_path)
    _run(atmos_o, hf_row, _solve(460.7, converged=False), tmp_path)
    assert hf_row['F_atm'] == pytest.approx(460.7, rel=1e-12)
    assert hf_row['atm_converged'] == -1
    # and does not replace the record of the last converged solve
    assert atmos_o.fluxes_converged['F_atm'] == pytest.approx(243.93, rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('prevent_warming', [False, True])
def test_a_rejected_solve_near_balance_does_not_end_the_run(tmp_path, prevent_warming):
    """Reject an apparent balance or a net heat gain after a failed AGNI solve.

    With warming disabled, the top flux is at its floor of 1e-8 W m-2.
    Tidal heat of 50 W m-2 puts the net loss outside the balance tolerance.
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
    _run(atmos_o, hf_row, _solve(243.93), tmp_path)
    for converged in (False, True):
        _run(atmos_o, hf_row, _solve(flux, converged=converged), tmp_path)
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
    ('kind', 'expected'), [('filled', 1.0e3), ('rejected', 1.6e3)], ids=['carried', 'own']
)
def test_the_time_step_reads_the_mark_the_atmosphere_writes(tmp_path, kind, expected):
    """The row that run_atmosphere writes, committed and read by next_step: a carried
    row holds dt, a rejected row with its own fluxes lets it grow."""
    from proteus.interior_energetics.timestep import next_step
    from tests.interior_energetics.test_timestep import (
        _make_config,
        _make_hf_all,
        _make_interior_o,
    )

    atmos_o, hf_row = _atmos(), _row()
    _run(atmos_o, hf_row, _solve(243.93), tmp_path)
    out = _solve(-130.0, False, FILLED) if kind == 'filled' else _solve(243.93, False)
    _run(atmos_o, hf_row, out, tmp_path)
    hf_all = _make_hf_all(n_rows=12, dt_prev=1.0e3)
    hf_all.loc[hf_all.index[-1], 'atm_fluxes_carried'] = hf_row['atm_fluxes_carried']
    config = _make_config(hysteresis_iters=0, mushy_maximum=0.0)
    step_row = {'Time': 1e5, 'F_atm': 1.0e4, 'Phi_global': 1.0}
    dt = next_step(config, {}, step_row, hf_all, 1.0, interior_o=_make_interior_o())
    assert dt == pytest.approx(expected, rel=1e-9)
    assert hf_row['atm_fluxes_carried'] == int(kind == 'filled')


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


def _play(atmos_o, hf_row, steps, tmp, hf_all=None):
    """Run the solves in turn; return the committed rows and whether the run stopped."""
    rows = [] if hf_all is None else hf_all.to_dict('records')
    for kind, F, T_magma in steps:
        hf_row['T_magma'] = T_magma
        try:
            _run(atmos_o, hf_row, _solve_of(kind, F, T_magma), tmp, pd.DataFrame(rows))
        except RuntimeError:
            return rows, True
        rows.append(dict(hf_row))
    return rows, False


@pytest.mark.physics_invariant
def test_rows_hold_the_invariants_for_any_sequence(tmp_path_factory):
    """For every row: F_atm, F_olr, F_sct and T_surf are finite; a converged,
    physical row equals its solve; a flagged row carries the last converged
    F_atm and is marked; the run stops exactly when there is nothing to carry or
    at the limit, counted since the last converged physical solve."""
    hypothesis = pytest.importorskip('hypothesis')
    st = hypothesis.strategies

    @hypothesis.settings(max_examples=60, deadline=None)
    @hypothesis.given(
        kinds=st.lists(st.sampled_from(_KINDS), min_size=1, max_size=12),
        fluxes=st.lists(st.floats(1.0, 2.0e5), min_size=12, max_size=12),
    )
    def check(kinds, fluxes):
        tmp = tmp_path_factory.mktemp('seq')
        atmos_o, hf_row = _atmos(), _row()
        last_ok, streak = None, 0
        for kind, F in zip(kinds, fluxes):
            bad = kind.startswith('bad')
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
            assert hf_row['atm_fluxes_carried'] == int(bad)
            if kind == 'ok':
                last_ok = F
                assert (hf_row['F_atm'], hf_row['atm_converged']) == (F, 1)
            else:
                assert hf_row['F_atm'] == (last_ok if bad else F)
                assert hf_row['atm_converged'] == -1

    check()


@pytest.mark.physics_invariant
def test_a_resume_at_any_row_continues_as_the_live_run(tmp_path_factory):
    """Resumed after any committed row, with a fresh struct, the counts restored by
    ``restore_atmos_counts`` and the record read from the committed rows, the run
    writes the same fluxes, surface, counts and marks as the live run and stops
    at the same solve."""
    hypothesis = pytest.importorskip('hypothesis')
    st = hypothesis.strategies

    @hypothesis.settings(max_examples=40, deadline=None)
    @hypothesis.given(
        kinds=st.lists(st.sampled_from(_KINDS), min_size=2, max_size=10),
        fluxes=st.lists(st.floats(1.0, 2.0e5), min_size=10, max_size=10),
        cooling=st.lists(st.floats(0.0, 50.0), min_size=10, max_size=10),
    )
    def check(kinds, fluxes, cooling):
        # a converged first solve, so that most sequences reach a resume point
        steps = list(zip(['ok', *kinds], fluxes, 4086.7 - np.cumsum([0.0, *cooling])))
        tmp = tmp_path_factory.mktemp('resume')
        live, live_stopped = _play(_atmos(), _row(), steps, tmp)
        for k in range(1, len(live) + 1):
            atmos_o = _atmos()
            atmos_wrapper.restore_atmos_counts(atmos_o, live[k - 1])
            hf_row = dict(live[k - 1])
            rows, stopped = _play(atmos_o, hf_row, steps[k:], tmp, pd.DataFrame(live[:k]))
            assert stopped == live_stopped
            assert len(rows) == len(live)
            for resumed_row, live_row in zip(rows[k:], live[k:]):
                assert [resumed_row[key] for key in _ROW_KEYS] == pytest.approx(
                    [live_row[key] for key in _ROW_KEYS], rel=1e-12, abs=1e-9
                )

    check()
