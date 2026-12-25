"""Unit tests for proteus.atmos_clim.janus module.

Covers the JANUS-side atmosphere-wrapper functions without booting
the real JANUS / SOCRATES stack. The actual JANUS imports happen
inside each function body and are mocked via unittest.mock.patch so
the wrapper logic (overlap-method dispatch, unit conversions, branch
selection, error contracts) is exercised in isolation.

Module under test ships these public callables:

- ``InitStellarSpectrum``: write the merged stellar spectrum into
  the SOCRATES spectral file. The wrapper delegates to
  ``janus.utils.PrepareStellarSpectrum`` /
  ``janus.utils.InsertStellarSpectrum`` and removes the staged file.
- ``InitAtm``: build the ``janus.utils.atmos`` object and dispatch
  ``atm.overlap_type`` from ``config.atmos_clim.overlap_method``
  (``'ro'`` -> 2, ``'ee'`` -> 4, ``'rorr'`` -> 8, otherwise raise
  ``ValueError``).
- ``UpdateStateAtm``: push the current iteration state into the
  ``atmos`` mutable. Tests cover the bar -> Pa pressure conversion,
  the rock-vapour warning branch keyed off ``vap_list[gas]_vmr >
  1e-5``, and the ``tropopause='skin'`` vs default branch.

Invariants asserted:

- Overlap-method dispatch is a 3-of-4 enumerated map (positivity +
  pinned distinct values 2 / 4 / 8 act as the discrimination guard
  against a regression that homogenises the codes).
- Surface-pressure conversion uses the 1e5 bar -> Pa factor; pinned
  with a discriminating value (10 bar -> 1e6 Pa, not 1e2 Pa or 1e8
  Pa).
- Rock-vapour warning fires only when at least one ``vap_list``
  species sits above the ``1e-5`` mixing-ratio threshold.

See also:
- docs/How-to/testing.md
- docs/Explanations/test_framework.md
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from proteus.atmos_clim import janus as janus_mod
from proteus.atmos_clim.janus import (
    InitAtm,
    InitStellarSpectrum,
    RunJANUS,
    UpdateStateAtm,
    write_atmos_ncdf,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _build_overlap_config(overlap_method: str) -> SimpleNamespace:
    """Build a minimal Config object that drives ``InitAtm``.

    Only the fields read inside ``InitAtm`` need to exist; everything
    else stays unset so a regression that started reading new fields
    would surface as an ``AttributeError`` rather than silently
    picking up a default.
    """
    return SimpleNamespace(
        atmos_clim=SimpleNamespace(
            p_top=1e-5,
            num_levels=40,
            cloud_enabled=False,
            surf_greyalbedo=0.3,
            tmp_minimum=50.0,
            overlap_method=overlap_method,
            surface_d=0.0,
            surface_k=0.0,
            janus=SimpleNamespace(
                cloud_alpha=1.0,
                tmp_maximum=3500.0,
            ),
        ),
        orbit=SimpleNamespace(zenith_angle=48.0, s0_factor=1.0),
    )


def _build_update_config() -> SimpleNamespace:
    """Build a Config object for ``UpdateStateAtm``."""
    return SimpleNamespace(
        atmos_clim=SimpleNamespace(p_top=1e-5, surface_d=0.01, surface_k=2.0),
    )


def _build_update_hf_row(*, T_surf=1500.0, P_surf=10.0, vap_vmr=0.0):
    """Construct an hf_row dict with all keys ``UpdateStateAtm``
    consumes. ``vap_vmr`` controls the rock-vapour threshold path.
    """
    from proteus.utils.constants import vap_list, vol_list

    hf_row = {
        'T_surf': T_surf,
        'P_surf': P_surf,
        'R_int': 6.371e6,
        'M_int': 5.972e24,
        'F_ins': 1361.0,
        'albedo_pl': 0.3,
        'T_magma': 2000.0,
        'T_skin': 250.0,
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
    }
    for gas in vol_list:
        hf_row[gas + '_vmr'] = 1.0 / len(vol_list)
    for vap in vap_list:
        hf_row[vap + '_vmr'] = vap_vmr
    return hf_row


@pytest.mark.unit
@pytest.mark.physics_invariant
@patch('janus.utils.atmos')
@patch('janus.utils.ReadBandEdges')
def test_init_atm_overlap_method_ro_maps_to_2(mock_read, mock_atmos):
    """Overlap method ``'ro'`` must drive ``atm.overlap_type = 2``.

    JANUS / SOCRATES expects the integer overlap code, not the string;
    the wrapper does the translation. ``'ro'`` is the random-overlap
    method, pinned to overlap_type 2 in the SOCRATES spectral handler.
    """
    fake_atm = MagicMock()
    mock_atmos.return_value = fake_atm

    cfg = _build_overlap_config('ro')
    result = InitAtm({'output': '/tmp/run/'}, cfg)

    assert result is fake_atm
    assert result.overlap_type == 2
    # Discrimination guard: a regression to a homogenised dispatch
    # (e.g. always 8, or always 0) would not satisfy the pinned value.
    assert result.overlap_type != 4
    assert result.overlap_type != 8


@pytest.mark.unit
@pytest.mark.physics_invariant
@patch('janus.utils.atmos')
@patch('janus.utils.ReadBandEdges')
def test_init_atm_overlap_method_ee_maps_to_4(mock_read, mock_atmos):
    """Overlap method ``'ee'`` (equivalent-extinction) maps to 4."""
    fake_atm = MagicMock()
    mock_atmos.return_value = fake_atm

    cfg = _build_overlap_config('ee')
    result = InitAtm({'output': '/tmp/run/'}, cfg)

    assert result.overlap_type == 4
    # Discrimination guard.
    assert result.overlap_type != 2
    assert result.overlap_type != 8


@pytest.mark.unit
@pytest.mark.physics_invariant
@patch('janus.utils.atmos')
@patch('janus.utils.ReadBandEdges')
def test_init_atm_overlap_method_rorr_maps_to_8(mock_read, mock_atmos):
    """Overlap method ``'rorr'`` maps to 8 (random-overlap with
    resorting-and-rebinning)."""
    fake_atm = MagicMock()
    mock_atmos.return_value = fake_atm

    cfg = _build_overlap_config('rorr')
    result = InitAtm({'output': '/tmp/run/'}, cfg)

    assert result.overlap_type == 8
    # Discrimination guard.
    assert result.overlap_type != 2
    assert result.overlap_type != 4


@pytest.mark.unit
@patch('janus.utils.atmos')
@patch('janus.utils.ReadBandEdges')
def test_init_atm_unknown_overlap_method_raises(mock_read, mock_atmos):
    """Unknown overlap methods must hit the ``case _`` raise branch.

    The wrapper accepts only the documented enum; any other string is
    a config-side mistake and the ``match/case`` default arm raises
    ``ValueError``. Picking ``'rrr'`` (a plausible typo for ``'rorr'``)
    confirms the error contract fires for near-miss inputs rather
    than silently falling through to a default code.
    """
    mock_atmos.return_value = MagicMock()

    cfg = _build_overlap_config('rrr')
    with pytest.raises(ValueError, match='Invalid overlap method selected for SOCRATES/JANUS!'):
        InitAtm({'output': '/tmp/run/'}, cfg)

    # Discrimination: switching to a valid overlap method on the same
    # config scaffold must succeed. Rules out a regression that
    # hard-raises regardless of the method string.
    cfg_valid = _build_overlap_config('ro')
    result = InitAtm({'output': '/tmp/run/'}, cfg_valid)
    assert result is not None


@pytest.mark.unit
@pytest.mark.physics_invariant
@patch('janus.utils.atmos')
@patch('janus.utils.ReadBandEdges')
def test_init_atm_passes_top_pressure_in_pa(mock_read, mock_atmos):
    """The wrapper feeds ``atmos`` the top pressure in Pa, not bar.

    The Config holds ``p_top`` in bar. JANUS' ``atmos`` constructor
    expects SI Pa. The conversion is the third positional argument:
    ``p_top * 1e5``. Pinning the value 1e-3 bar -> 1e2 Pa
    discriminates from a regression that forgot the conversion
    (would land at 1e-3) or applied it twice (would land at 1e7).
    """
    mock_atmos.return_value = MagicMock()

    cfg = _build_overlap_config('ro')
    cfg.atmos_clim.p_top = 1e-3
    InitAtm({'output': '/tmp/run/'}, cfg)

    args, _ = mock_atmos.call_args
    p_top_arg = args[2]
    assert p_top_arg == pytest.approx(1e2, rel=1e-12)
    # Discrimination guard: a bar-to-Pa regression would land 5 orders
    # of magnitude lower; a double-conversion would land 5 orders higher.
    assert p_top_arg > 1.0
    assert p_top_arg < 1e6


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_update_state_atm_converts_surface_pressure_to_pa():
    """``setSurfacePressure`` receives bar -> Pa conversion x 1e5.

    Pin P_surf = 10 bar (= 1e6 Pa). A regression that dropped the
    1e5 factor would land at 10; a regression that used 1e3 instead
    would land at 1e4. The cross-magnitude gap is large enough that
    pytest.approx with default tolerance discriminates trivially.
    """
    fake_atm = MagicMock()
    hf_row = _build_update_hf_row(P_surf=10.0)
    cfg = _build_update_config()

    UpdateStateAtm(fake_atm, cfg, hf_row, tropopause=None)

    # max(P_surf, p_top * 1.1) = max(10, 1.1e-5) = 10 bar -> 1e6 Pa
    assert fake_atm.setSurfacePressure.call_count == 1
    pa_arg = fake_atm.setSurfacePressure.call_args.args[0]
    assert pa_arg == pytest.approx(1e6, rel=1e-12)
    # Discrimination guard: rule out the missing-conversion regression
    # (would be 10) and the double-conversion regression (would be 1e11).
    assert pa_arg > 1e3
    assert pa_arg < 1e9
    # Also confirm the surface temperature was set, with the pinned value.
    fake_atm.setSurfaceTemperature.assert_called_once_with(1500.0)


@pytest.mark.unit
def test_update_state_atm_warns_on_rock_vapours(caplog):
    """Rock-vapour warning fires only when ``vap_list`` species exceed
    1e-5 mixing ratio.

    The threshold is the limit-input behaviour. The test pairs two
    cases inside one function as a threshold-discrimination guard:
    first the above-threshold value 2e-5 must trigger exactly one
    warning record; then 0.0 must not. Splitting the pair into two
    tests would let a regression that fires the warning
    unconditionally pass the above-threshold half silently.
    """
    import logging

    fake_atm = MagicMock()
    hf_row = _build_update_hf_row(vap_vmr=2e-5)
    cfg = _build_update_config()

    with caplog.at_level(logging.WARNING, logger='fwl.proteus.atmos_clim.janus'):
        UpdateStateAtm(fake_atm, cfg, hf_row, tropopause=None)

    # At least one warning record was emitted, and its text mentions
    # the wrapper's documented intent of neglecting rock vapours.
    rock_records = [rec for rec in caplog.records if 'rock vapour' in rec.getMessage().lower()]
    assert len(rock_records) == 1
    # Discrimination guard against a regression that fires the warning
    # unconditionally: the call below uses vap_vmr = 0 and must NOT
    # warn. Running in the same caplog context to keep one fixture.
    caplog.clear()
    hf_row_clean = _build_update_hf_row(vap_vmr=0.0)
    UpdateStateAtm(fake_atm, cfg, hf_row_clean, tropopause=None)
    rock_records_clean = [
        rec for rec in caplog.records if 'rock vapour' in rec.getMessage().lower()
    ]
    assert len(rock_records_clean) == 0


@pytest.mark.unit
def test_update_state_atm_skin_tropopause_uses_t_skin():
    """``tropopause='skin'`` plumbs ``hf_row['T_skin']`` into ``atm.trppT``.

    The non-skin branch falls back to the literal 0.5 (an arbitrary
    floor used when no skin model is active). Pinning T_skin = 250 K
    discriminates from the floor value clearly.
    """
    fake_atm = MagicMock()
    hf_row = _build_update_hf_row()
    cfg = _build_update_config()

    UpdateStateAtm(fake_atm, cfg, hf_row, tropopause='skin')

    assert fake_atm.trppT == pytest.approx(250.0, rel=1e-12)
    # Discrimination guard: the fallback floor is 0.5; the skin path
    # must not pick that up.
    assert fake_atm.trppT > 1.0


@pytest.mark.unit
def test_update_state_atm_default_tropopause_uses_floor():
    """Anything other than ``'skin'`` (including ``None``) yields the
    0.5 K floor on ``atm.trppT``.

    The behaviour is intentional: JANUS still needs a finite floor
    value when no skin model is active. A regression that propagated
    ``T_skin`` regardless of the tropopause flag would lift the value
    well above 0.5.
    """
    fake_atm = MagicMock()
    hf_row = _build_update_hf_row()
    cfg = _build_update_config()

    UpdateStateAtm(fake_atm, cfg, hf_row, tropopause=None)

    assert fake_atm.trppT == pytest.approx(0.5, rel=1e-12)
    # Discrimination guard: a regression that picked up T_skin here
    # would land at 250.0 K, three orders of magnitude above the floor.
    assert fake_atm.trppT < 10.0


def _build_run_config(*, hill_clamp=False):
    """Config namespace covering the fields ``RunJANUS`` reads."""
    return SimpleNamespace(
        atmos_clim=SimpleNamespace(
            p_obs=1e-3,  # bar
            rayleigh=False,
            surf_state='fixed',
            surface_d=0.01,  # m
            surface_k=2.0,  # W m-1 K-1
            janus=SimpleNamespace(tropopause=None, F_atm_bc=0),
        ),
        planet=SimpleNamespace(prevent_warming=False),
        escape=SimpleNamespace(
            xuv_defined_by_radius=False, effective_hill_clamp=hill_clamp, hill_clamp_frac=1.0
        ),
    )


def _build_run_atm(*, g_surf, z_obs_height, stale_grav):
    """Fake ``atmos`` returned by the (mocked) JANUS solver.

    ``grav_z`` is deliberately populated with a stale/wrong profile so the
    test fails if ``RunJANUS`` ever reads gravity off that array again instead
    of deriving it from the returned radius.
    """
    atm = SimpleNamespace()
    # Height array (m above surface); the observed level is the last entry via
    # the patched interpolation below.
    atm.z = np.array([0.0, z_obs_height * 0.5, z_obs_height], dtype=float)
    atm.grav_z = np.array([stale_grav, stale_grav, stale_grav], dtype=float)
    atm.tmp = np.array([1400.0, 900.0, 500.0], dtype=float)
    atm.p = np.array([1e6, 1e4, 1e2], dtype=float)
    atm.net_flux = np.array([120.0, 80.0, 40.0], dtype=float)
    atm.LW_flux_up = np.array([110.0, 70.0, 30.0], dtype=float)
    atm.SW_flux_up = np.array([5.0, 4.0, 3.0], dtype=float)
    atm.SW_flux_down = np.array([200.0, 150.0, 100.0], dtype=float)
    atm.clfr = np.array([0.0, 0.0, 0.0], dtype=float)
    atm.ps = 1.0e6  # Pa
    atm.ts = 1400.0  # K
    atm.height_error = False
    atm.x_gas = {}
    atm.write_ncdf = lambda path: None
    return atm


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_run_janus_gobs_inverse_square_of_robs(monkeypatch, tmp_path):
    """RunJANUS returns g_obs consistent with R_obs via the inverse-square law."""
    g_surf = 9.81
    R_int = 6.371e6
    z_obs_height = 8.0e4  # m; observed level sits this far above the surface

    solved_atm = _build_run_atm(g_surf=g_surf, z_obs_height=z_obs_height, stale_grav=g_surf)
    # The seed the caller holds between iterations. JANUS deep-copies it before
    # integrating and resamples the copy, so the solved column is always a
    # different object; keeping them distinct here is what lets the return
    # value below tell the two apart.
    seed_atm = SimpleNamespace()

    # Solver is mocked to return the solved column, not the seed it was given.
    monkeypatch.setattr('janus.modules.MCPA', lambda *a, **kw: solved_atm)
    # State push and hydrostatic solve are covered by their own unit tests.
    monkeypatch.setattr(janus_mod, 'UpdateStateAtm', lambda *a, **kw: None)
    # Deterministic "observed level" = last array entry, independent of p_obs.
    monkeypatch.setattr(
        janus_mod, 'get_oarr_from_parr', lambda p_arr, o_arr, val: (0, o_arr[-1])
    )

    config = _build_run_config()
    hf_row = {
        'Time': 100.0,
        'R_int': R_int,
        'gravity': g_surf,
        'p_xuv': 1e-3,  # bar
        'T_surf': 1400.0,
    }
    dirs = {'output': str(tmp_path), 'temp': str(tmp_path)}

    # Run JANUS. The solved column comes back alongside the outputs; it is what
    # a snapshot must be written from, so the caller can reach it.
    solved, output = RunJANUS(seed_atm, dirs, config, hf_row, None)

    # Discrimination: the seed and the solved column are different objects, so
    # handing back the seed, which is what the caller used to be left holding,
    # fails here rather than passing an is-not-None check.
    assert solved is solved_atm
    assert solved is not seed_atm

    # Check additive radii
    R_obs_expected = R_int + z_obs_height
    assert output['R_obs'] == pytest.approx(R_obs_expected, rel=1e-12)

    # Check gravity scales as inverse square.
    g_obs_expected = g_surf * (R_int / R_obs_expected) ** 2
    assert output['g_obs'] == pytest.approx(g_obs_expected, rel=1e-10)

    # The observed level is above the surface, so gravity must be weaker there.
    assert output['R_obs'] > R_int
    assert output['g_obs'] < g_surf

    # Discrimination guard: the stale grav_z value is the surface gravity
    assert output['g_obs'] != pytest.approx(g_surf, rel=1e-3)

    # The XUV level follows the same conventions: temperature off the profile
    # (patched interpolation returns the last entry) and gravity by the
    # inverse-square law at r_xuv, which the patch also pins to the last entry
    # of the radius array, so it coincides with the observed level here.
    assert output['T_xuv'] == pytest.approx(500.0, rel=1e-12)
    assert output['g_xuv'] == pytest.approx(g_obs_expected, rel=1e-10)
    assert output['g_xuv'] != pytest.approx(g_surf, rel=1e-3)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_run_janus_integrates_heights_without_a_snapshot(monkeypatch, tmp_path):
    """Without a snapshot, R_obs comes from heights integrated with gravity.

    The JANUS solver leaves heights from dz = -dp/rho, which omit gravity and run about g times too high. Writing a snapshot integrates them, so a step that writes none must integrate them too. Here the solver's heights are ten times the integrated ones, and R_obs must follow the integrated ones.
    """
    pytest.importorskip('janus.utils.height')
    R_int = 6.371e6
    z_true = 8.0e4  # m
    solved_atm = _build_run_atm(g_surf=9.81, z_obs_height=10.0 * z_true, stale_grav=9.81)
    solved_atm.planet_mass = 5.97e24
    solved_atm.planet_radius = R_int
    solved_atm.write_ncdf = lambda path: pytest.fail('no snapshot on this step')
    calls = []

    def fake_integrate(atm, mass, radius):
        calls.append((mass, radius))
        z = np.array([0.0, 0.5 * z_true, z_true])
        return z, np.zeros(4), False

    monkeypatch.setattr('janus.modules.MCPA', lambda *a, **kw: solved_atm)
    monkeypatch.setattr('janus.utils.height.integrate_heights', fake_integrate)
    monkeypatch.setattr(janus_mod, 'UpdateStateAtm', lambda *a, **kw: None)
    monkeypatch.setattr(
        janus_mod, 'get_oarr_from_parr', lambda p_arr, o_arr, val: (0, o_arr[-1])
    )
    hf_row = {'Time': 100.0, 'R_int': R_int, 'gravity': 9.81, 'p_xuv': 1e-3, 'T_surf': 1400.0}
    dirs = {'output': str(tmp_path), 'temp': str(tmp_path)}

    solved, output = RunJANUS(
        SimpleNamespace(), dirs, _build_run_config(), hf_row, None, write_data=False
    )

    assert calls == [(5.97e24, R_int)]
    assert output['R_obs'] == pytest.approx(R_int + z_true, rel=1e-12)
    np.testing.assert_allclose(solved.z, [0.0, 0.5 * z_true, z_true], rtol=1e-15)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_run_janus_failed_hydrostatic_falls_back_to_surface_values(monkeypatch, tmp_path):
    """A failed hydrostatic integration leaves the heights unusable, so the
    XUV-level outputs fall back to the surface values instead of dividing by a
    height the solver never produced.

    With `atm.z` zeroed by the failure, `r_arr = z + R_int` puts every level at
    the surface, and the patched interpolation returns the last entry, so a
    regression that skipped the fallback would compute g_xuv from r_xuv = R_int
    and still pass a positivity check; the discriminating signal is that T_xuv
    reads the surface temperature rather than the top of the stale profile.
    """
    g_surf = 9.81
    R_int = 6.371e6

    solved_atm = _build_run_atm(g_surf=g_surf, z_obs_height=8.0e4, stale_grav=g_surf)
    solved_atm.height_error = True
    solved_atm.z = np.zeros(3, dtype=float)

    monkeypatch.setattr('janus.modules.MCPA', lambda *a, **kw: solved_atm)
    monkeypatch.setattr(janus_mod, 'UpdateStateAtm', lambda *a, **kw: None)
    monkeypatch.setattr(
        janus_mod, 'get_oarr_from_parr', lambda p_arr, o_arr, val: (0, o_arr[-1])
    )

    config = _build_run_config()
    hf_row = {
        'Time': 100.0,
        'R_int': R_int,
        'gravity': g_surf,
        'p_xuv': 1e-3,  # bar
        'T_surf': 1400.0,
    }

    _, output = RunJANUS(
        SimpleNamespace(),
        {'output': str(tmp_path), 'temp': str(tmp_path)},
        config,
        hf_row,
        None,
    )

    # Surface fallbacks on both levels, not values read off the failed column.
    assert output['R_obs'] == pytest.approx(R_int, rel=1e-12)
    assert output['T_obs'] == pytest.approx(1400.0, rel=1e-12)
    assert output['T_xuv'] == pytest.approx(1400.0, rel=1e-12)
    assert output['g_xuv'] == pytest.approx(g_surf, rel=1e-12)
    # Discrimination: the stale profile top is far from the surface temperature.
    assert output['T_xuv'] != pytest.approx(500.0, rel=1e-2)


@pytest.mark.unit
@patch('proteus.atmos_clim.janus.os.remove')
@patch('janus.utils.InsertStellarSpectrum')
@patch('janus.utils.PrepareStellarSpectrum')
def test_init_stellar_spectrum_calls_janus_utilities_in_order(
    mock_prepare, mock_insert, mock_remove
):
    """The wrapper stages a SOCRATES spectrum file then inserts it.

    Both janus.utils helpers must run, in order, with the stage path
    that the wrapper composes from ``dirs['output']``. The staged
    file is removed afterwards to keep the run directory clean.
    """
    dirs = {'output': '/tmp/runXYZ/'}
    wl = [100.0, 200.0, 300.0]
    fl = [1e-3, 2e-3, 3e-3]

    InitStellarSpectrum(dirs, wl, fl, '/tmp/spectral.nostar')

    mock_prepare.assert_called_once()
    mock_insert.assert_called_once()
    # PrepareStellarSpectrum stages to dirs['output'] + 'socrates_star.txt'
    prep_args = mock_prepare.call_args.args
    assert prep_args[0] is wl
    assert prep_args[1] is fl
    assert prep_args[2] == '/tmp/runXYZ/socrates_star.txt'
    # InsertStellarSpectrum reads from the staged file and writes the
    # merged spectrum back into the output dir.
    ins_args = mock_insert.call_args.args
    assert ins_args[0] == '/tmp/spectral.nostar'
    assert ins_args[1] == '/tmp/runXYZ/socrates_star.txt'
    assert ins_args[2] == '/tmp/runXYZ/'
    # Discrimination guard: the staged file must be removed exactly
    # once; a regression that forgot the cleanup would leave the
    # staged file behind.
    mock_remove.assert_called_once_with('/tmp/runXYZ/socrates_star.txt')


# ---------------------------------------------------------------------------
# write_atmos_ncdf: JANUS NetCDF snapshot writer
# ---------------------------------------------------------------------------


def test_write_atmos_ncdf_uses_subyear_time_convention(tmp_path):
    """The JANUS writer builds ``<output>/data/<format_subyear_time(time)>_atm.nc`` and calls
    ``atm.write_ncdf()`` with it.

    The filename uses ``format_subyear_time(time)`` sub-year precision, matching the AGNI writer and
    the read side so a snapshot written by either module is found by the same
    name. Discrimination: time=1000.7 writes ``1000p700_atm.nc``, keeping the
    fraction so two snapshots less than a year apart do not collide. A
    regression to whole-year ``%.0f`` naming would round this to 1001.
    """
    atm = MagicMock()
    dirs = {'output': str(tmp_path)}

    write_atmos_ncdf(atm, dirs, 1000.7)

    atm.write_ncdf.assert_called_once_with(str(tmp_path / 'data' / '1000p700_atm.nc.partial'))
    # A regression to whole-year rounding would have produced 1001_atm.nc.
    assert '1001_atm.nc' not in str(atm.write_ncdf.call_args)
    # Discrimination on the directory: the file lands under data/, not output/.
    assert atm.write_ncdf.call_args.args[0].endswith('/data/1000p700_atm.nc.partial')


def test_write_atmos_ncdf_leaves_no_snapshot_when_the_janus_write_fails(tmp_path):
    """A JANUS write that fails part way leaves no file under the snapshot name and keeps an
    earlier complete snapshot of that name; the error still stops the run."""
    (tmp_path / 'data').mkdir()
    final = tmp_path / 'data' / '1000p700_atm.nc'

    def write_part_then_fail(path):
        with open(path, 'wb') as fh:
            fh.write(b'part')
        raise OSError('NetCDF: HDF error')

    atm = MagicMock()
    atm.write_ncdf.side_effect = write_part_then_fail
    with pytest.raises(OSError, match='HDF error'):
        write_atmos_ncdf(atm, {'output': str(tmp_path)}, 1000.7)
    assert list((tmp_path / 'data').iterdir()) == []

    final.write_bytes(b'complete')
    with pytest.raises(OSError, match='HDF error'):
        write_atmos_ncdf(atm, {'output': str(tmp_path)}, 1000.7)
    assert final.read_bytes() == b'complete'
    assert [p.name for p in (tmp_path / 'data').iterdir()] == ['1000p700_atm.nc']


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_run_janus_clips_the_xuv_radius_to_the_hill_radius(monkeypatch, tmp_path):
    """With the clip enabled and a Hill radius inside the unclipped XUV level,
    JANUS reports the level at the Hill radius with gravity re-derived there.

    The patched interpolation pins the unclipped level to the top of the
    column at 6.451e6 m; the Hill radius at 6.4e6 m is below it, so R_xuv
    must come back at exactly the Hill radius and g_xuv at the inverse-square
    value for that radius, not for the column top.
    """
    g_surf = 9.81
    R_int = 6.371e6

    solved_atm = _build_run_atm(g_surf=g_surf, z_obs_height=8.0e4, stale_grav=g_surf)
    monkeypatch.setattr('janus.modules.MCPA', lambda *a, **kw: solved_atm)
    monkeypatch.setattr(janus_mod, 'UpdateStateAtm', lambda *a, **kw: None)
    monkeypatch.setattr(
        janus_mod, 'get_oarr_from_parr', lambda p_arr, o_arr, val: (0, o_arr[-1])
    )

    config = _build_run_config(hill_clamp=True)
    hf_row = {
        'Time': 100.0,
        'R_int': R_int,
        'gravity': g_surf,
        'p_xuv': 1e-3,  # bar
        'T_surf': 1400.0,
        'hill_radius': 6.4e6,
    }

    _, output = RunJANUS(
        SimpleNamespace(),
        {'output': str(tmp_path), 'temp': str(tmp_path)},
        config,
        hf_row,
        None,
    )

    assert output['R_xuv'] == pytest.approx(6.4e6, rel=1e-12)
    expected_g = g_surf * (R_int / 6.4e6) ** 2
    assert output['g_xuv'] == pytest.approx(expected_g, rel=1e-10)
    # Discrimination: the unclipped column top gives a discriminably weaker g.
    assert output['g_xuv'] != pytest.approx(g_surf * (R_int / 6.451e6) ** 2, rel=1e-3)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_update_state_atm_pushes_the_saturation_skin_only_once_a_layer_forms():
    """With surface_d = surface_k = 'saturation', each call copies the skin the skin
    step wrote into the row onto the JANUS column: zeros while the surface is fixed,
    and the graphite skin (5.9 m, 2.89 W/m/K) once a layer has formed."""
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        atmos_clim=SimpleNamespace(
            p_top=1e-5, surface_d='saturation', surface_k='saturation', surf_state='skin'
        )
    )
    atm = SimpleNamespace(
        skin_d=0.01,  # JANUS default [m]
        skin_k=2.0,  # JANUS default [W m-1 K-1]
        setSurfaceTemperature=lambda T: None,
        setSurfacePressure=lambda P: None,
        setPlanetProperties=lambda R, M: None,
        setVolatiles=lambda v: None,
    )
    hf_row = _build_update_hf_row()
    hf_row.update(boundary_layer_thickness=0.0, boundary_layer_conductivity=0.0)
    UpdateStateAtm(atm, cfg, hf_row, tropopause=None)
    # Zeros while the surface is fixed; the fixed-surface solver never reads them
    assert (atm.skin_d, atm.skin_k) == (0.0, 0.0)

    hf_row.update(boundary_layer_thickness=5.9, boundary_layer_conductivity=2.89)
    UpdateStateAtm(atm, cfg, hf_row, tropopause=None)
    assert atm.skin_d == pytest.approx(5.9, rel=1e-12)
    assert atm.skin_k == pytest.approx(2.89, rel=1e-12)
    # The flux the column would conduct follows the new skin, not the default
    assert atm.skin_k / atm.skin_d * 100.0 == pytest.approx(48.983, rel=1e-4)


@pytest.mark.unit
@pytest.mark.physics_invariant
@patch('janus.utils.atmos')
@patch('janus.utils.ReadBandEdges')
@pytest.mark.parametrize(
    ('surface_d', 'surface_k'), [('saturation', 'saturation'), ('convection', 3.0)]
)
def test_init_atm_leaves_a_skin_without_a_fixed_thickness_to_the_row(
    mock_read, mock_atmos, surface_d, surface_k
):
    """A skin whose thickness changes in time has no number in the config, so InitAtm keeps
    the JANUS skin, which UpdateStateAtm replaces from the row; a numeric skin is set."""
    mock_atmos.side_effect = lambda *a, **kw: SimpleNamespace(skin_d=0.01, skin_k=2.0)
    cfg = _build_overlap_config('ro')
    cfg.atmos_clim.surface_d, cfg.atmos_clim.surface_k = surface_d, surface_k
    atm = InitAtm({'output': '/tmp/run/'}, cfg)
    assert (atm.skin_d, atm.skin_k) == (0.01, 2.0)

    hf_row = _build_update_hf_row()
    hf_row.update(boundary_layer_thickness=4.9e-3, boundary_layer_conductivity=3.0)
    for name in ('SurfaceTemperature', 'SurfacePressure', 'PlanetProperties', 'Volatiles'):
        setattr(atm, f'set{name}', lambda *values: None)
    UpdateStateAtm(atm, cfg, hf_row, tropopause=None)
    assert atm.skin_d == pytest.approx(4.9e-3, rel=1e-12)
    assert atm.skin_k == pytest.approx(3.0, rel=1e-12)

    cfg.atmos_clim.surface_d, cfg.atmos_clim.surface_k = 0.05, 1.5
    fixed = InitAtm({'output': '/tmp/run/'}, cfg)
    assert (fixed.skin_d, fixed.skin_k) == pytest.approx((0.05, 1.5), rel=1e-12)


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('thickness', 'solver'),
    [(0.0, 'MCPA'), (5.9, 'MCPA_CBL')],
    ids=['no-layer-fixed-surface', 'graphite-layer-conductive-lid'],
)
def test_run_janus_picks_the_solver_from_the_saturation_skin(
    monkeypatch, tmp_path, thickness, solver
):
    """With surface_d = surface_k = 'saturation' and surf_state = 'skin', RunJANUS
    solves the fixed-surface column (MCPA) while no layer has formed and the
    conductive-lid column (MCPA_CBL) once the skin step has written a thickness."""
    calls = []
    solved_atm = _build_run_atm(g_surf=3.7, z_obs_height=5.0e4, stale_grav=3.7)
    monkeypatch.setattr(
        'janus.modules.MCPA', lambda *a, **kw: calls.append('MCPA') or solved_atm
    )
    monkeypatch.setattr(
        'janus.modules.MCPA_CBL', lambda *a, **kw: calls.append('MCPA_CBL') or solved_atm
    )
    monkeypatch.setattr(janus_mod, 'UpdateStateAtm', lambda *a, **kw: None)
    monkeypatch.setattr(
        janus_mod, 'get_oarr_from_parr', lambda p_arr, o_arr, val: (0, o_arr[-1])
    )
    config = _build_run_config()
    config.atmos_clim.surf_state = 'skin'
    config.atmos_clim.surface_d = 'saturation'
    config.atmos_clim.surface_k = 'saturation'
    hf_row = {
        'Time': 0.0,
        'R_int': 2.4397e6,
        'gravity': 3.7,
        'p_xuv': 1e-3,  # bar
        'T_surf': 1400.0,
        'boundary_layer_thickness': thickness,  # m
        'boundary_layer_conductivity': 2.89 if thickness > 0 else 0.0,  # W m-1 K-1
    }

    RunJANUS(
        SimpleNamespace(),
        {'output': str(tmp_path), 'temp': str(tmp_path)},
        config,
        hf_row,
        None,
    )

    assert calls == [solver]
    # The configured surf_state alone would pick the conductive lid in both cases
    assert (solver == 'MCPA_CBL') is (thickness > 0)


def _run_janus_hf_row(time):
    """Helpfile row with the fields RunJANUS reads, for an Earth-sized planet."""
    return {'Time': time, 'R_int': 6.371e6, 'gravity': 9.81, 'p_xuv': 1e-3, 'T_surf': 1400.0}


def _patch_run_janus_helpers(monkeypatch):
    """Mock the state push and the observed-level lookup, covered by their own tests."""
    monkeypatch.setattr(janus_mod, 'UpdateStateAtm', lambda *a, **kw: None)
    monkeypatch.setattr(
        janus_mod, 'get_oarr_from_parr', lambda p_arr, o_arr, val: (0, o_arr[-1])
    )


@pytest.mark.unit
@pytest.mark.parametrize('solver_fails', [False, True], ids=['solve-succeeds', 'solver-raises'])
def test_run_janus_removes_its_socrates_folder_and_restores_cwd(
    monkeypatch, tmp_path, solver_fails
):
    """SOCRATES runs in a folder under ``dirs['temp']`` that is gone after the call.

    The working directory is restored and the folder removed whether the solve
    returns or raises; a raise used to leave the process inside the folder and
    the folder on disk.
    """
    run_temp = tmp_path / 'run_temp'
    run_temp.mkdir()
    seen = {}

    def _solver(*a, **kw):
        seen['cwd'] = os.getcwd()
        # SOCRATES leaves working files in the current directory
        open('currentsw.mtx', 'w').close()
        if solver_fails:
            raise RuntimeError('SOCRATES failed')
        return _build_run_atm(g_surf=9.81, z_obs_height=5.0e4, stale_grav=9.81)

    monkeypatch.setattr('janus.modules.MCPA', _solver)
    _patch_run_janus_helpers(monkeypatch)
    hf_row = _run_janus_hf_row(100.0)
    dirs = {'output': str(tmp_path / 'out'), 'temp': str(run_temp)}
    cwd_before = os.getcwd()

    if solver_fails:
        with pytest.raises(RuntimeError, match='SOCRATES failed'):
            RunJANUS(SimpleNamespace(), dirs, _build_run_config(), hf_row, None)
    else:
        _, output = RunJANUS(SimpleNamespace(), dirs, _build_run_config(), hf_row, None)
        assert output['T_surf'] == pytest.approx(1400.0, rel=1e-12)

    assert Path(seen['cwd']).parent == run_temp.resolve()
    assert os.getcwd() == cwd_before
    assert os.listdir(run_temp) == []


@pytest.mark.unit
def test_run_janus_refuses_an_unknown_surface_state_and_cleans_up(monkeypatch, tmp_path):
    """A surface state JANUS cannot solve writes status 20 and raises.

    The SOCRATES folder is removed and the working directory restored even so.
    """
    run_temp = tmp_path / 'run_temp'
    run_temp.mkdir()
    _patch_run_janus_helpers(monkeypatch)
    status = []
    monkeypatch.setattr(janus_mod, 'UpdateStatusfile', lambda dirs, code: status.append(code))
    config = _build_run_config()
    config.atmos_clim.surf_state = 'mixed_layer'
    dirs = {'output': str(tmp_path / 'out'), 'temp': str(run_temp)}
    cwd_before = os.getcwd()

    with pytest.raises(Exception, match='Invalid surface state'):
        RunJANUS(SimpleNamespace(), dirs, config, _run_janus_hf_row(1e3), None)

    assert status == [20]
    assert os.getcwd() == cwd_before
    assert os.listdir(run_temp) == []


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('time', 'with_history', 'prevent_warming', 'atol', 'guess', 't_surf_max'),
    [
        (1e3, True, False, 1e-4 * 250.0 + 1e-5, 1849.0, -1.0),
        (1e3, True, True, 1e-4 * 250.0 + 1e-5, 1849.0, 1850.0),
        (0.0, True, True, 0.1, -2.0, -1.0),
        (1e3, False, True, 0.1, -2.0, -1.0),
    ],
    ids=['interior-may-warm', 'interior-warming-capped', 'first-step', 'no-history'],
)
def test_run_janus_conductive_lid_starts_from_the_previous_step(
    monkeypatch, tmp_path, time, with_history, prevent_warming, atol, guess, t_surf_max
):
    """The conductive-lid solve starts from the previous step when there is one.

    After the first step the tolerance is 1e-4 * |F_atm| + 1e-5 W m-2 from the
    last row, the initial guess is 1 K below its T_surf, and prevent_warming caps
    the solution at that T_surf so the interior does not heat up. At Time = 0 or
    without earlier rows the tolerance is 0.1 W m-2, the guess -2 K (the unset
    -1 K minus 1 K) and there is no cap.
    """
    seen = {}

    def _mcpa_cbl(*a, **kw):
        seen.update(kw)
        return _build_run_atm(g_surf=9.81, z_obs_height=5.0e4, stale_grav=9.81)

    monkeypatch.setattr('janus.modules.MCPA_CBL', _mcpa_cbl)
    _patch_run_janus_helpers(monkeypatch)
    config = _build_run_config()
    config.atmos_clim.surf_state = 'skin'
    config.planet.prevent_warming = prevent_warming
    # A cooling planet: negative net flux, so a missing abs() gives a negative tolerance
    history = pd.DataFrame({'T_surf': [1900.0, 1850.0], 'F_atm': [-300.0, -250.0]})
    dirs = {'output': str(tmp_path), 'temp': str(tmp_path)}

    RunJANUS(
        SimpleNamespace(),
        dirs,
        config,
        _run_janus_hf_row(time),
        history if with_history else None,
    )

    assert seen['atol'] == pytest.approx(atol, rel=1e-12)
    assert seen['atol'] > 0
    assert seen['T_surf_guess'] == pytest.approx(guess, rel=1e-12)
    assert seen['T_surf_max'] == pytest.approx(t_surf_max, rel=1e-12)
    # The cap, when set, is the last row's T_surf and not an earlier one
    assert seen['T_surf_max'] != pytest.approx(1900.0, rel=1e-6)
