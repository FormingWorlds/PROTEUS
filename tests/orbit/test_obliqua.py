"""Unit tests for proteus.orbit.obliqua: the Obliqua tidal heating wrapper.

Obliqua is the Julia-backed tidal heating module for the joint
solid/mushy/fluid interior tidal response. The Python wrapper in
``src/proteus/orbit/obliqua.py`` packages PROTEUS interior arrays and
config into Julia types via ``juliacall``, calls
``Obliqua.run_tides``, and writes the per-cell tidal power density
back into ``Interior_t.tides`` and the Love-number spectrum into
``Tides_t``.

These unit tests mock the Julia side (``jl.Obliqua.*`` and
``juliacall.convert``) so the wrapper's orchestration logic executes
without a real Julia + Obliqua install, following the same approach
as ``test_lovepy_mocked.py`` for the sibling LovePy module. The real
``Tides_t`` container from ``proteus.orbit.common`` is used
unmocked, since it is pure Python dataclass logic, not a Julia
boundary.

Exercises:

- ``import_obliqua``: single ``jl.seval('using Obliqua')`` call.
- ``to_julia_dict``: recursive dict/list conversion, nesting preserved.
- ``_jlarr`` / ``_jlsca_float`` / ``_jlsca_prec``: ``juliacall.convert``
  destination-type contract.
- ``run_obliqua`` dispatch by ``config.orbit.perturber`` (star vs.
  satellite orbital state) and by ``interior_energetics.module``
  (dummy two-cell construction; SPIDER array reversal on the way in
  and back out; direct aragog-style write with no reversal).
- ``run_obliqua``: total tidal power is conserved (sum-invariant)
  under the SPIDER reversal, since reversal is a permutation.
- ``run_obliqua``: ``juliacall.JuliaError`` is wrapped into
  ``RuntimeError``, with ``UpdateStatusfile`` called with code 26.
- ``run_obliqua``: results are stored into ``tides_o`` under
  ``primary='planet'`` keyed by the configured perturber.
- ``lookup_from_interior``: JSON IC -> Obliqua call -> netCDF lookup
  table round trip, including the core-density/core-mass split
  (density[0] becomes ``core_density``; the rest is passed as
  ``rho``).
- ``LN_from_lookup``: pure NumPy/SciPy post-processing with no Julia
  boundary, so these are genuine, mock-free physics tests: exact
  interpolation at a lookup node, the Love-number reality/symmetry
  condition (a real-valued response function must satisfy
  ``LNk(-sigma) == conj(LNk(sigma))``), the missing-degree error
  contract, the negative-(m,k) zeroing convention, the forcing
  frequency formula ``sigma_s = m*axial_freq - k*orbit_freq``, and the
  lookup-table cache/regeneration dispatch (``.json`` triggers
  ``lookup_from_interior`` once and caches the result; ``.nc`` loads
  directly with no regeneration).
- ``read_ncdf``/``read_ncdfs``: netCDF variable round trip, and that
  ``read_ncdfs`` orders its output by the caller's ``times`` list, not
  filesystem order.
- ``_padded_obliqua_k_range``: the look-ahead k-range padding applied to
  the satellite-perturber adaptive spectrum while
  ``tides_o.evection_zone_active`` is set -- a pure-Python helper with no
  Julia boundary, tested directly (no ``jl`` mocking needed for these
  cases).
- ``setup_logging``: ``jl.Obliqua.setup_logging`` call-argument
  contract (log path, verbosity passthrough).
- ``sync_log_files``: copy-and-clear contract, the missing-file
  fallback, and a pinned discrepancy in the *return value* (see
  below).

Known testability gap (not worked around): the aragog/non-SPIDER
branch scales a bulk-averaged tidal power by ``sum(mass)`` purely for
a ``log.debug`` line; the scaled value has no other observable
effect, so it is not independently pinned here (log-line-only
assertions are an explicitly discouraged pattern -- see
``tests/AGENTS.md``, "Patterns that passed CI and were wrong"). The test for
that branch only confirms the division executes without raising and
that the unflipped profile is written to ``interior_o.tides``.

A second, similar gap is pinned rather than worked around in
``sync_log_files``: the function's docstring says it "returns the
list of lines that were copied," but the returned list is the
*original* lines as read, not the NULL-prefix-cleaned lines actually
written to the PROTEUS logfile (the cleaned text is a locally
rebound loop variable, never written back into the list). A caller
scanning the returned lines for a failure-mode marker at the start
of line 0 would see the uncleaned text.

See also:
- docs/How-to/test_infrastructure.md
- docs/How-to/test_building.md
- docs/How-to/test_categorization.md
"""

from __future__ import annotations

import json
import os
import types
from pathlib import Path
from unittest.mock import MagicMock, call

import netCDF4 as nc
import numpy as np
import pytest

pytest.importorskip('juliacall')

from proteus.config._orbit import Obliqua, ObliquaFluid
from proteus.orbit.common import Tides_t

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _make_interior_t(nlev_s: int):
    """Minimal Interior_t-like stand-in with nlev_s cells (nlev_s + 1
    radius edges), matching the layout in
    ``proteus.interior_energetics.common.Interior_t``.
    """
    interior_o = types.SimpleNamespace()
    interior_o.nlev_s = nlev_s
    interior_o.density = np.linspace(3000.0, 5000.0, nlev_s)
    interior_o.visc = np.full(nlev_s, 1e20)
    interior_o.bulk_visc = np.full(nlev_s, 3e21)
    interior_o.shear = np.full(nlev_s, 6e10)
    interior_o.bulk = np.full(nlev_s, 2e11)
    interior_o.phi = np.zeros(nlev_s)
    interior_o.perm = np.full(nlev_s, 1e-12)
    # bulk modulus profiles the interior rheology sets: drained and melt
    interior_o.bulkd = np.full(nlev_s, 1.5e11)
    interior_o.bulk_liq = np.full(nlev_s, 2e10)  # a PALEOS-like melt bulk modulus ('nur')
    interior_o.porosity = None  # the melt mass fraction phi stands in
    interior_o.mass = np.full(nlev_s, 1e20)
    interior_o.radius = np.linspace(3.0e6, 6.4e6, nlev_s + 1)
    interior_o.tides = np.zeros(nlev_s)
    return interior_o


def _make_config(module: str, perturber: str, star_planet_model: str | None = None):
    """Fake Config namespace exposing exactly the attribute paths that
    ``run_obliqua`` reads. ``orbit.obliqua`` must be a REAL attrs-decorated
    ``Obliqua`` instance (not a duck-typed stand-in): ``_obliqua_module_cfg``
    builds Obliqua's cfg dict via ``attrs.asdict(config.orbit.obliqua)``,
    which requires an actual attrs class.
    """
    cfg = types.SimpleNamespace()
    cfg.orbit = types.SimpleNamespace()
    cfg.orbit.perturber = perturber
    cfg.orbit.star_planet_model = star_planet_model

    # visc_l/visc_s are no longer part of Obliqua's own config (they are
    # patched in by _obliqua_module_cfg from
    # config.interior_energetics.melt_log10visc/solid_log10visc instead --
    # see below), so only the fields the real Obliqua/ObliquaFluid classes
    # still declare are overridden here.
    cfg.orbit.obliqua = Obliqua(
        store_3D=False,
        enforce_ec=True,
        optimize_scales=False,
        solid_shell=True,
        min_frac=0.02,
        visc_lus=5e5,
        visc_sus=5e5,
        n=[2],
        m=[0, 2],
        k_min='none',
        k_max='none',
        evection_padding_factor=2.0,
        material_mu='andrade',
        material_k='andrade',
        alpha=0.3,
        module_solid='solid0d',
        module_mushy='none',
        module_fluid='fluid0d',
        fluid=ObliquaFluid(
            sigma_R=1e-3,
            sigma_R_factor=0.5,
            sigma_R_prf='exp',
            H_R=1e4,
            efficiency=0.3,
        ),
    )

    cfg.interior_energetics = types.SimpleNamespace()
    cfg.interior_energetics.module = module
    cfg.interior_energetics.grain_size = 1e-3
    # 10**2.0 == 1e2 Pa s, 10**22.0 == 1e22 Pa s: reproduces the old
    # visc_l=1e2/visc_s=1e22 test values through the new log10 fields.
    cfg.interior_energetics.melt_log10visc = 2.0
    cfg.interior_energetics.solid_log10visc = 22.0
    cfg.interior_energetics.boundary = types.SimpleNamespace(
        core_density=1e4,
        core_shear=8e10,
        core_bulk=1.4e11,
    )
    cfg.interior_struct = types.SimpleNamespace(core_density=1e4)
    return cfg


def _make_fake_jl(power_prf, power_blk, nmk, sigma, lnk):
    """Fake ``jl`` with the ``Obliqua`` namespace ``run_obliqua`` calls
    directly: ``interior.get_permeability/limit_porosity/get_drained_bulk``
    and ``run_tides``.
    """
    fake_jl = MagicMock(name='jl')
    fake_jl.Obliqua.interior.get_permeability = MagicMock(return_value='perm')
    # Scaled copies, so each limited profile is told apart from its input and from the other
    fake_jl.Obliqua.interior.limit_porosity = MagicMock(
        side_effect=lambda perm, phi, cfg: (
            np.asarray(perm, float) * 7.0,
            np.asarray(phi, float) * 0.5,
        )
    )
    fake_jl.Obliqua.interior.get_drained_bulk = MagicMock(return_value='bulkd')
    fake_jl.Obliqua.run_tides = MagicMock(return_value=(power_prf, power_blk, nmk, sigma, lnk))
    return fake_jl


def _write_lookup_netcdf(path, nmk_rows, sigma, lnk):
    """Write a minimal real netCDF lookup file in the schema
    ``Tides_t.add_from_file`` / ``lookup_from_interior`` use: integer
    ``n``/``m``/``k`` mode-index variables plus float ``sigma`` and
    ``LNk_real``/``LNk_imag``, all on a single ``mode`` dimension.
    """
    nmk_rows = np.asarray(nmk_rows, dtype=np.int64)
    sigma = np.asarray(sigma, dtype=np.float64)
    lnk = np.asarray(lnk, dtype=np.complex128)
    with nc.Dataset(path, 'w', format='NETCDF4') as ds:
        ds.createDimension('mode', len(sigma))
        ds.createVariable('n', 'i4', ('mode',))[:] = nmk_rows[:, 0]
        ds.createVariable('m', 'i4', ('mode',))[:] = nmk_rows[:, 1]
        ds.createVariable('k', 'i4', ('mode',))[:] = nmk_rows[:, 2]
        ds.createVariable('sigma', 'f8', ('mode',))[:] = sigma
        ds.createVariable('LNk_real', 'f8', ('mode',))[:] = np.real(lnk)
        ds.createVariable('LNk_imag', 'f8', ('mode',))[:] = np.imag(lnk)


def _seed_satellite_dict_cache(tides_o: Tides_t, nmk_rows, sigma, lnk):
    """Populate the ``('satellite_dict', 'planet')`` cache entry
    directly (bypassing file I/O), matching what
    ``Tides_t.add_from_file`` would have produced.
    """
    entry = tides_o.add(primary='satellite_dict', perturber='planet')
    entry.nmk = np.asarray(nmk_rows, dtype=int)
    entry.sigma = np.asarray(sigma, dtype=float)
    entry.LNk = np.asarray(lnk, dtype=complex)
    return entry


def _seed_planet_modes(tides_o: Tides_t, nmk_rows):
    """Populate the ``('planet', 'satellite')`` mode table that
    ``LN_from_lookup`` reads as its starting point (normally written
    earlier by ``run_obliqua``'s satellite-perturber branch).
    """
    entry = tides_o.add(primary='planet', perturber='satellite')
    entry.nmk = np.asarray(nmk_rows, dtype=int)
    return entry


def _make_satellite_config(love_number_sat):
    """Fake Config namespace exposing only
    ``config.orbit.satellite.love_number_sat``, the single field
    ``lookup_from_interior``/``LN_from_lookup`` read from ``config``
    directly (the rest comes from ``config.orbit.obliqua``, covered by
    ``_make_config`` above for the tests that also call ``run_tides``).
    """
    cfg = _make_config(module='aragog', perturber='satellite')
    cfg.orbit.satellite = types.SimpleNamespace(love_number_sat=love_number_sat)
    return cfg


def _patch_identity_conversions(monkeypatch, obliqua_mod):
    """Patch the Julia-conversion helpers to identity so run_obliqua
    tests can inspect plain numpy/Python values in call args, and
    isolate the orchestration logic from the dedicated conversion
    tests below.
    """
    monkeypatch.setattr(obliqua_mod, '_jlarr', np.asarray)
    monkeypatch.setattr(obliqua_mod, '_jlsca_float', lambda s: s)
    monkeypatch.setattr(obliqua_mod, '_jlsca_prec', lambda s: s)
    monkeypatch.setattr(obliqua_mod, 'to_julia_dict', lambda cfg: cfg)
    monkeypatch.setattr(obliqua_mod, 'sync_log_files', lambda outdir: [])


# ---------------------------------------------------------------------------
# run_love_spectrum: the Love number over a range of frequencies.
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
def test_love_spectrum_covers_the_range_and_leaves_the_heating(monkeypatch, tmp_path):
    """One Obliqua call samples degree 2 from the lowest to the highest frequency. The result
    comes back with increasing frequency, and the heating of the interior stays."""
    from proteus.orbit import obliqua as obliqua_mod

    _patch_identity_conversions(monkeypatch, obliqua_mod)
    interior_o = _make_interior_t(3)
    interior_o.tides[:] = 4e-9
    hf_row = {
        'Time': 10.0,
        'axial_period': 2.0e5,
        'orbital_period': 8.0e5,
        'eccentricity': 0.1,
        'semimajorax': 1.5e10,
        'M_star': 2.0e30,
        'core_density': 1.1e4,
    }
    # Obliqua returns the shortest period, the highest frequency, first
    fake_jl = _make_fake_jl(
        power_prf=np.full(3, 7.0),
        power_blk=1.0,
        nmk=[(2, 2, 1)] * 3,
        sigma=[1e-4, 1e-8, 1e-12],
        lnk=[0.3 - 0.01j, 0.5 - 0.2j, 0.9 - 0.05j],
    )
    monkeypatch.setattr(obliqua_mod, 'jl', fake_jl)

    sigma, love = obliqua_mod.run_love_spectrum(
        hf_row,
        {'output/data': str(tmp_path), 'output': str(tmp_path)},
        interior_o,
        _make_config(module='aragog', perturber='star', star_planet_model='sp1d'),
        1e-12,
        1e-4,
        3,
    )

    np.testing.assert_array_equal(sigma, [1e-12, 1e-8, 1e-4])
    np.testing.assert_array_equal(love, [0.9 - 0.05j, 0.5 - 0.2j, 0.3 - 0.01j])
    np.testing.assert_array_equal(interior_o.tides, np.full(3, 4e-9))
    arguments = fake_jl.Obliqua.run_tides.call_args[0]
    np.testing.assert_allclose(
        arguments[:5], [2 * np.pi / 8.0e5, 2 * np.pi / 2.0e5, 0.1, 1.5e10, 2.0e30]
    )
    options = arguments[-1]['orbit']['obliqua']
    assert (options['spectrum'], options['n'], options['m']) == ('full', [2], [2])
    assert options['N_sigma'] == 3
    # Periods in kyr give back the requested range in rad/s
    periods = 10 ** np.array([options['p_max'], options['p_min']]) * 3.15576e10
    np.testing.assert_allclose(2 * np.pi / periods, [1e-12, 1e-4], rtol=1e-12)


def test_love_spectrum_stops_when_obliqua_fails(monkeypatch, tmp_path):
    """A Julia error during the spectrum writes status 26 and stops the run."""
    from proteus.orbit import obliqua as obliqua_mod

    class FakeJuliaError(Exception):
        """Stand-in for the exception of juliacall."""

    _patch_identity_conversions(monkeypatch, obliqua_mod)
    monkeypatch.setattr(obliqua_mod.juliacall, 'JuliaError', FakeJuliaError)
    status = MagicMock()
    monkeypatch.setattr(obliqua_mod, 'UpdateStatusfile', status)
    fake_jl = _make_fake_jl(None, None, None, None, None)
    fake_jl.Obliqua.run_tides.side_effect = FakeJuliaError('singular matrix')
    monkeypatch.setattr(obliqua_mod, 'jl', fake_jl)
    hf_row = dict.fromkeys(('axial_period', 'orbital_period'), 8e5)
    hf_row |= {'Time': 1.0, 'eccentricity': 0.1, 'semimajorax': 1.5e10, 'M_star': 2e30}
    dirs = {'output/data': str(tmp_path), 'output': str(tmp_path)}
    with pytest.raises(RuntimeError, match='Obliqua'):
        obliqua_mod.run_love_spectrum(
            hf_row, dirs, _make_interior_t(3), _make_config('aragog', 'star'), 1e-9, 1e-5, 4
        )
    status.assert_called_once_with(dirs, 26)


# ---------------------------------------------------------------------------
# run_obliqua: spectrum selection (sp0d -> legacy, else adaptive).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'star_planet_model,expected_spectrum',
    [('sp0d', 'legacy'), ('sp1d', 'adaptive'), (None, 'adaptive')],
)
def test_run_obliqua_spectrum_is_legacy_only_for_sp0d(
    monkeypatch, tmp_path, star_planet_model, expected_spectrum
):
    """``run_obliqua`` sets ``spectrum='legacy'`` (mimicking lovepy's
    spin-orbit-synchronised, small-eccentricity assumption) only when
    ``orbit.star_planet_model == 'sp0d'``; every other model, including
    no star-planet model at all, gets the full ``'adaptive'`` spectrum."""
    from proteus.orbit import obliqua as obliqua_mod

    _patch_identity_conversions(monkeypatch, obliqua_mod)

    interior_o = _make_interior_t(3)
    cfg = _make_config(module='dummy', perturber='star', star_planet_model=star_planet_model)
    hf_row = {
        'Time': 10.0,
        'axial_period': 86400.0,
        'orbital_period': 86400.0 * 365.0,
        'eccentricity': 0.1,
        'semimajorax': 1.5e11,
        'M_star': 2.0e30,
    }
    fake_jl = _make_fake_jl(
        power_prf=np.array([0.0, 5e-7]),
        power_blk=1.0,
        nmk=[(2, 0, 1)],
        sigma=[1e-6],
        lnk=[0.01 - 0.02j],
    )
    monkeypatch.setattr(obliqua_mod, 'jl', fake_jl)

    obliqua_mod.run_obliqua(
        hf_row,
        dirs={'output/data': str(tmp_path), 'output': str(tmp_path)},
        interior_o=interior_o,
        tides_o=Tides_t(),
        config=cfg,
    )

    cfg_arg = fake_jl.Obliqua.run_tides.call_args[0][-1]
    assert cfg_arg['orbit']['obliqua']['spectrum'] == expected_spectrum


def test_run_obliqua_passes_the_interior_drained_bulk_profile(monkeypatch, tmp_path):
    """The drained bulk modulus of each layer comes from the interior rheology and reaches
    run_tides as given; Obliqua's own drained law is not called."""
    from proteus.orbit import obliqua as obliqua_mod

    _patch_identity_conversions(monkeypatch, obliqua_mod)
    interior_o = _make_interior_t(3)
    interior_o.bulkd = np.array([2e11, 5e10, 0.0])
    cfg = _make_config(module='aragog', perturber='star', star_planet_model='sp1d')
    hf_row = {
        'Time': 10.0,
        'axial_period': 86400.0,
        'orbital_period': 86400.0 * 365.0,
        'eccentricity': 0.1,
        'semimajorax': 1.5e11,
        'M_star': 2.0e30,
    }
    fake_jl = _make_fake_jl(
        power_prf=np.array([1e-7, 2e-7, 3e-7]), power_blk=1.0, nmk=[(2, 0, 1)], sigma=[1e-6],
        lnk=[0.01 - 0.02j],
    )  # fmt: skip
    monkeypatch.setattr(obliqua_mod, 'jl', fake_jl)
    obliqua_mod.run_obliqua(
        hf_row,
        dirs={'output/data': str(tmp_path), 'output': str(tmp_path)},
        interior_o=interior_o,
        tides_o=Tides_t(),
        config=cfg,
    )
    args = fake_jl.Obliqua.run_tides.call_args[0]
    # bulk viscosity right after the shear viscosity, then shear and grain bulk moduli
    np.testing.assert_allclose(args[7], 1e20)
    np.testing.assert_allclose(args[8], 3e21)
    np.testing.assert_allclose(args[9], 6e10)
    np.testing.assert_allclose(args[11], [2e11, 5e10, 0.0])
    fake_jl.Obliqua.interior.get_drained_bulk.assert_not_called()
    # the permeability profile is the interior's, passed through Obliqua's porosity limit
    np.testing.assert_allclose(fake_jl.Obliqua.interior.limit_porosity.call_args[0][0], 1e-12)
    fake_jl.Obliqua.interior.get_permeability.assert_not_called()


def _run_args(monkeypatch, tmp_path, interior_o, module='aragog'):
    """Run ``run_obliqua`` for the star perturber; return the run_tides arguments and the
    fake Julia namespace."""
    from proteus.orbit import obliqua as obliqua_mod

    _patch_identity_conversions(monkeypatch, obliqua_mod)
    cfg = _make_config(module=module, perturber='star', star_planet_model='sp1d')
    hf_row = {'Time': 10.0, 'axial_period': 86400.0, 'orbital_period': 86400.0 * 365.0,
              'eccentricity': 0.1, 'semimajorax': 1.5e11, 'M_star': 2.0e30}  # fmt: skip
    fake_jl = _make_fake_jl(
        power_prf=np.zeros(3), power_blk=1.0, nmk=[(2, 0, 1)], sigma=[1e-6], lnk=[0.01 - 0.02j]
    )
    monkeypatch.setattr(obliqua_mod, 'jl', fake_jl)
    dirs = {'output/data': str(tmp_path), 'output': str(tmp_path)}
    obliqua_mod.run_obliqua(
        hf_row, dirs=dirs, interior_o=interior_o, tides_o=Tides_t(), config=cfg
    )
    return fake_jl.Obliqua.run_tides.call_args[0], fake_jl


def test_run_obliqua_passes_the_interior_melt_bulk_profile(monkeypatch, tmp_path):
    """The melt bulk modulus of each layer comes from the interior rheology (PALEOS for
    'nur', zero for the one-phase 'kervazo' fits) and reaches run_tides after the drained
    bulk modulus; Obliqua's config carries no scalar melt bulk modulus."""
    interior_o = _make_interior_t(3)
    interior_o.bulk_liq = np.array([500e9, 100e9, 300e9])
    args, _ = _run_args(monkeypatch, tmp_path, interior_o)
    np.testing.assert_allclose(args[12], [500e9, 100e9, 300e9])
    assert not np.allclose(args[12], args[10])  # not the grain bulk modulus
    assert 'bulk_l' not in args[-1]['orbit']['obliqua']['solid']


@pytest.mark.parametrize('profile', ['bulkd', 'bulk_liq'])
def test_run_obliqua_without_a_rheology_profile_raises(monkeypatch, tmp_path, profile):
    """An interior whose rheology set no drained or melt bulk modulus (the
    'none' profile) is refused with the tides error status (26), naming the missing profile
    and the elastic profiles that set it; with the profile back, the run proceeds."""
    from proteus.utils.helper import ReadStatus

    interior_o = _make_interior_t(3)
    kept = getattr(interior_o, profile)
    setattr(interior_o, profile, None)
    with pytest.raises(ValueError, match=f"{profile} profile.*'nur' or 'kervazo'"):
        _run_args(monkeypatch, tmp_path, interior_o)
    assert ReadStatus(tmp_path) == 26
    setattr(interior_o, profile, kept)
    args, _ = _run_args(monkeypatch, tmp_path, interior_o)
    assert len(args) == 16


@pytest.mark.parametrize('module', ['aragog', 'spider'])
def test_run_obliqua_passes_the_bulk_profiles_in_order(monkeypatch, tmp_path, module):
    """Drained and melt bulk moduli reach run_tides in that order after the
    grain bulk modulus, each from its own interior profile, and are reversed with the other
    arrays for SPIDER (centre first)."""
    interior_o = _make_interior_t(3)
    interior_o.bulk = np.array([3.0e11, 2.9e11, 2.8e11])
    interior_o.bulkd = np.array([2.0e11, 5.0e10, 0.0])
    interior_o.bulk_liq = np.array([2.0e10, 2.1e10, 2.2e10])
    args, _ = _run_args(monkeypatch, tmp_path, interior_o, module=module)
    order = slice(None, None, -1) if module == 'spider' else slice(None)
    for slot, name in ((10, 'bulk'), (11, 'bulkd'), (12, 'bulk_liq')):
        np.testing.assert_allclose(args[slot], getattr(interior_o, name)[order], err_msg=name)
    assert not np.allclose(args[12], args[11]) and not np.allclose(args[11], args[10])
    # 16 arguments: no undrained modulus between the melt bulk modulus and the porosity
    assert len(args) == 16


def test_run_obliqua_passes_the_limited_porosity_and_permeability_in_their_slots(
    monkeypatch, tmp_path
):
    """Obliqua's porosity limit returns the permeability first and the porosity second;
    run_tides takes the porosity at slot 13 and the permeability at slot 14. The fake limit
    halves the porosity and multiplies the permeability by 7, so a swap of either pair is
    caught, also in a layer without melt."""
    interior_o = _make_interior_t(3)
    interior_o.porosity = np.array([0.0, 0.12, 0.35])
    interior_o.perm = np.array([0.0, 2e-12, 3e-12])
    args, fake_jl = _run_args(monkeypatch, tmp_path, interior_o)
    sent_perm, sent_phi = fake_jl.Obliqua.interior.limit_porosity.call_args[0][:2]
    np.testing.assert_allclose(sent_perm, interior_o.perm, rtol=1e-12)
    np.testing.assert_allclose(sent_phi, interior_o.porosity, rtol=1e-12)
    np.testing.assert_allclose(args[13], [0.0, 0.06, 0.175], rtol=1e-12)
    np.testing.assert_allclose(args[14], [0.0, 1.4e-11, 2.1e-11], rtol=1e-12)
    # porosity and permeability differ by ten orders of magnitude: a swap cannot pass
    assert np.max(args[14]) < 1e-9 < np.max(args[13])


@pytest.mark.parametrize('module', ['aragog', 'spider'])
def test_run_obliqua_hands_the_melt_volume_fraction_to_obliqua(monkeypatch, tmp_path, module):
    """Obliqua takes the melt volume fraction (porosity) as phi: the interior's porosity
    replaces its mass fraction phi, and is reversed with the other arrays for SPIDER.

    A melt 20 % lighter than the crystals makes the volume fraction exceed the mass
    fraction (0.12 against 0.1 at phi = 0.1); without a porosity, phi is passed.
    """
    interior_o = _make_interior_t(3)
    interior_o.phi = np.array([0.0, 0.1, 0.3])
    interior_o.porosity = np.array([0.0, 0.1 / 0.82, 0.3 / 0.86])  # rho_liq = 0.8 rho_sol
    _, fake_jl = _run_args(monkeypatch, tmp_path, interior_o, module=module)
    sent = np.asarray(fake_jl.Obliqua.interior.limit_porosity.call_args[0][1])
    expect = interior_o.porosity[::-1] if module == 'spider' else interior_o.porosity
    np.testing.assert_allclose(sent, expect, rtol=1e-12)
    assert sent[1] > 0.12 - 1e-3 and not np.allclose(sent, interior_o.phi)
    np.testing.assert_allclose(interior_o.phi, [0.0, 0.1, 0.3])  # the interior is unchanged
    interior_o.porosity = None
    _, fake_jl = _run_args(monkeypatch, tmp_path, interior_o)
    sent = np.asarray(fake_jl.Obliqua.interior.limit_porosity.call_args[0][1])
    np.testing.assert_allclose(sent, interior_o.phi, rtol=1e-12)


def test_run_obliqua_stores_lnk_and_sigma_as_real_numpy_arrays(monkeypatch, tmp_path):
    """``jl.Obliqua.run_tides`` returns raw PythonCall-wrapped Julia
    values for ``sigma``/``LNk`` in production; simulated here with
    plain Python lists, which -- like a real PythonCall ``JlArray`` --
    do not support boolean-mask fancy indexing. ``run_obliqua`` must
    convert both to genuine numpy arrays before storing them on
    ``tides_o``, matching ``Tides_t``'s own declared field types
    (``NDArray[floating]``, ``NDArray[complexfloating]``).
    """
    from proteus.orbit import obliqua as obliqua_mod

    _patch_identity_conversions(monkeypatch, obliqua_mod)

    interior_o = _make_interior_t(3)
    cfg = _make_config(module='dummy', perturber='star', star_planet_model='sp1d')
    hf_row = {
        'Time': 10.0,
        'axial_period': 86400.0,
        'orbital_period': 86400.0 * 365.0,
        'eccentricity': 0.1,
        'semimajorax': 1.5e11,
        'M_star': 2.0e30,
    }
    fake_jl = _make_fake_jl(
        power_prf=np.array([0.0, 5e-7]),
        power_blk=1.0,
        nmk=[(2, 0, 1), (2, 2, 3)],
        sigma=[1e-6, 2e-6],  # plain list, NOT an ndarray, mimics a raw JlArray
        lnk=[0.01 - 0.02j, 0.03 - 0.04j],  # plain list, NOT an ndarray
    )
    monkeypatch.setattr(obliqua_mod, 'jl', fake_jl)

    tides_o = Tides_t()
    obliqua_mod.run_obliqua(
        hf_row,
        dirs={'output/data': str(tmp_path), 'output': str(tmp_path)},
        interior_o=interior_o,
        tides_o=tides_o,
        config=cfg,
    )

    stored = tides_o.get(primary='planet', perturber='star')
    assert isinstance(stored.LNk, np.ndarray)
    assert isinstance(stored.sigma, np.ndarray)
    assert np.issubdtype(stored.sigma.dtype, np.floating)
    assert np.issubdtype(stored.LNk.dtype, np.complexfloating)

    # Discrimination: the exact operation that crashed in production,
    # boolean-mask indexing, must now work without raising.
    mask = np.array([True, False])
    picked = stored.LNk[mask]
    assert picked.shape == (1,)
    assert picked[0] == pytest.approx(0.01 - 0.02j)


class _FakeJuliaPrecisionScalar:
    """Mimics a PythonCall-boxed Julia high-precision scalar (e.g.
    ``DoubleFloats.Double64``, a 2-``Float64`` hi/lo struct): ``np.sign()``
    on a real instance can pick up numpy's array/buffer-protocol
    duck-typing over that memory layout instead of treating it as a
    scalar, silently returning a non-0-d array. ``float()`` still
    extracts the correct scalar via the wrapped value's own real-number
    conversion, which is the actual production fix.
    """

    def __init__(self, value):
        self._value = value

    def __array__(self, dtype=None):
        return np.array([self._value, 0.0], dtype=dtype)

    def __float__(self):
        return float(self._value)


def test_run_obliqua_returns_a_genuine_scalar_when_omega_is_julia_boxed(monkeypatch):
    """Regression test for a production crash: ``run_orbit`` logs the
    returned ``Imk`` via ``'%.1e' % Imk``, which raises "only
    0-dimensional arrays can be converted to Python scalars" if
    ``run_obliqua``'s return expression ends up array-shaped.
    ``omega`` is passed through ``_jlsca_prec`` (a real Julia
    high-precision scalar in production, identity in the other tests
    here via ``_patch_identity_conversions`` -- which does NOT exercise
    this bug). Using ``_FakeJuliaPrecisionScalar`` in place of the
    identity patch reproduces the exact failure mode: a regression that
    reintroduced ``np.sign(omega)`` (the boxed value) instead of
    ``np.sign(float(omega))`` would make this return a shape-(2,) array.
    """
    from proteus.orbit import obliqua as obliqua_mod

    monkeypatch.setattr(obliqua_mod, '_jlarr', np.asarray)
    monkeypatch.setattr(obliqua_mod, '_jlsca_float', lambda s: s)
    monkeypatch.setattr(obliqua_mod, '_jlsca_prec', _FakeJuliaPrecisionScalar)
    monkeypatch.setattr(obliqua_mod, 'to_julia_dict', lambda cfg: cfg)
    monkeypatch.setattr(obliqua_mod, 'sync_log_files', lambda outdir: [])

    interior_o = _make_interior_t(3)
    cfg = _make_config(module='dummy', perturber='star', star_planet_model='sp1d')
    hf_row = {
        'Time': 10.0,
        'axial_period': 86400.0,
        'orbital_period': 86400.0 * 365.0,
        'eccentricity': 0.1,
        'semimajorax': 1.5e11,
        'M_star': 2.0e30,
    }
    fake_jl = _make_fake_jl(
        power_prf=np.array([0.0, 5e-7]),
        power_blk=1.0,
        nmk=[(2, 0, 1), (2, 2, 3)],
        sigma=[1e-6, 2e-6],
        lnk=[0.01 - 0.02j, 0.03 - 0.04j],
    )
    monkeypatch.setattr(obliqua_mod, 'jl', fake_jl)

    result = obliqua_mod.run_obliqua(
        hf_row,
        dirs={'output/data': '/unused', 'output': '/unused'},
        interior_o=interior_o,
        tides_o=Tides_t(),
        config=cfg,
    )

    # Discrimination: a shape-(2,) array would pass a bare truthiness/
    # non-None check but fail exactly like the production crash here.
    assert np.ndim(result) == 0
    assert '%.1e' % result  # must not raise TypeError, as it did in production

    # Value check: orbital_period > 0 => omega > 0 => sign is -1.
    expected = -1.0 * np.mean(np.abs(np.imag([0.01 - 0.02j, 0.03 - 0.04j])))
    assert float(result) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# import_obliqua.
# ---------------------------------------------------------------------------


def test_import_obliqua_activates_its_own_project_before_importing(monkeypatch):
    """``import_obliqua`` must activate Obliqua's own cloned-and-instantiated
    Julia project (``dirs['obliqua']``) before ``using Obliqua`` -- mirroring
    ``atmos_clim.agni.activate_julia``'s ``Pkg.activate(dirs['agni'])``
    pattern, rather than relying on a separately juliapkg-managed
    registration. A regression that dropped the activate call, used the
    wrong dict key, or activated the wrong path would leave ``Obliqua``
    unresolvable (or resolve a stale/different clone) even though
    ``get_obliqua.sh`` instantiated the right one.
    """
    from proteus.orbit import obliqua as obliqua_mod

    fake_jl = MagicMock(name='jl')
    monkeypatch.setattr(obliqua_mod, 'jl', fake_jl)
    dirs = {'obliqua': '/some/path/Obliqua', 'output': '/some/path/output'}
    obliqua_mod.import_obliqua(dirs)

    fake_jl.Pkg.activate.assert_called_once_with('/some/path/Obliqua')
    fake_jl.seval.assert_any_call('using Obliqua')
    # Discrimination: activate must happen BEFORE `using Obliqua`, not
    # after -- an ordering bug would still pass the two assertions above.
    activate_index = fake_jl.mock_calls.index(call.Pkg.activate('/some/path/Obliqua'))
    using_obliqua_index = fake_jl.mock_calls.index(call.seval('using Obliqua'))
    assert activate_index < using_obliqua_index


# ---------------------------------------------------------------------------
# to_julia_dict: recursive conversion.
# ---------------------------------------------------------------------------


def test_to_julia_dict_recursively_converts_nested_dict_and_list(monkeypatch):
    """``to_julia_dict`` recurses into nested dicts and lists,
    converting every dict level via ``jl.Dict()`` while leaving
    scalars untouched. Standing in the real Python ``dict`` for
    ``jl.Dict`` makes the recursion observable directly: a regression
    that stopped recursing into list elements, or that converted a
    list itself into a Julia object instead of mapping over it, would
    change the returned structure.

    ``to_julia_dict`` lives in ``proteus.utils.julia_common`` (shared
    with lovepy.py); ``jl`` is patched there, not on ``obliqua_mod``,
    for the same reason as the ``_jlarr``/``_jlsca_*`` tests below.
    """
    from proteus.orbit import obliqua as obliqua_mod

    fake_jl = types.SimpleNamespace(Dict=dict)
    monkeypatch.setattr('proteus.utils.julia_common.jl', fake_jl)

    nested = {
        'a': 1.0,
        'b': [1, {'c': 2.0}, 3],
        'd': {'e': {'f': 'leaf'}},
    }
    out = obliqua_mod.to_julia_dict(nested)

    assert out == nested
    # Discrimination: an empty-list edge case must round-trip to an
    # empty list, not be dropped or replaced with None.
    assert obliqua_mod.to_julia_dict({'empty': []}) == {'empty': []}


# ---------------------------------------------------------------------------
# _jlarr / _jlsca_float / _jlsca_prec: julia type conversion contract.
# ---------------------------------------------------------------------------


def test_jlarr_flattens_and_converts_without_reordering(monkeypatch):
    """``_jlarr`` flattens the numpy array and converts it via
    ``juliacall.convert`` targeting ``jl.Array[jl.Obliqua.prec, 1]``.

    Pins the *current* implementation: despite the inline source
    comment claiming the array is reversed ("Make copy of array,
    reverse order..."), the implementation does not reverse element
    order. An asymmetric input (strictly increasing, not a palindrome)
    is used so this test would fail if reversal were silently added
    or removed.

    ``_jlarr`` is bound (via ``make_julia_converters('Obliqua')``) from
    ``proteus.utils.julia_common``, so ``jl``/``juliacall`` are patched
    there, not on ``obliqua_mod`` -- the converter closures resolve
    those names in the module they were defined in, not the caller's.
    """
    from proteus.orbit import obliqua as obliqua_mod

    fake_juliacall = MagicMock(name='juliacall')
    fake_juliacall.convert = MagicMock(return_value='converted_array')
    fake_jl = MagicMock(name='jl')
    fake_jl.Array = MagicMock()
    fake_jl.Obliqua = MagicMock()
    fake_jl.Obliqua.prec = 'prec_sentinel'
    fake_jl.Array.__getitem__ = MagicMock(return_value='destination_type')
    monkeypatch.setattr('proteus.utils.julia_common.juliacall', fake_juliacall)
    monkeypatch.setattr('proteus.utils.julia_common.jl', fake_jl)

    arr = np.array([1.0, 2.0, 3.0])  # asymmetric: catches accidental reversal
    out = obliqua_mod._jlarr(arr)

    fake_jl.Array.__getitem__.assert_called_once_with(('prec_sentinel', 1))
    fake_juliacall.convert.assert_called_once()
    call_args, _ = fake_juliacall.convert.call_args
    assert call_args[0] == 'destination_type'
    np.testing.assert_array_equal(call_args[1], arr)
    assert out == 'converted_array'


def test_jlsca_float_converts_to_julia_float64_type(monkeypatch):
    """``_jlsca_float`` converts via
    ``juliacall.convert(jl.Obliqua.Float64, sca)``. Pins the
    destination-type argument so a regression that swapped in the
    ``prec`` type (used by ``_jlsca_prec`` instead) would surface.

    See ``test_jlarr_flattens_and_converts_without_reordering`` for why
    ``jl``/``juliacall`` are patched on ``proteus.utils.julia_common``.
    """
    from proteus.orbit import obliqua as obliqua_mod

    fake_juliacall = MagicMock(name='juliacall')
    fake_juliacall.convert = MagicMock(return_value='converted_float64')
    fake_jl = MagicMock(name='jl')
    fake_jl.Obliqua = MagicMock()
    fake_jl.Obliqua.Float64 = 'float64_sentinel'
    monkeypatch.setattr('proteus.utils.julia_common.juliacall', fake_juliacall)
    monkeypatch.setattr('proteus.utils.julia_common.jl', fake_jl)

    out = obliqua_mod._jlsca_float(0.5)
    fake_juliacall.convert.assert_called_once_with('float64_sentinel', 0.5)
    assert out == 'converted_float64'


def test_jlsca_prec_converts_to_julia_prec_type(monkeypatch):
    """``_jlsca_prec`` converts via
    ``juliacall.convert(jl.Obliqua.prec, sca)`` -- a distinct
    destination type from ``_jlsca_float``. Pinning both destination
    sentinels separately discriminates a regression that merged or
    swapped the two conversion helpers.

    See ``test_jlarr_flattens_and_converts_without_reordering`` for why
    ``jl``/``juliacall`` are patched on ``proteus.utils.julia_common``.
    """
    from proteus.orbit import obliqua as obliqua_mod

    fake_juliacall = MagicMock(name='juliacall')
    fake_juliacall.convert = MagicMock(return_value='converted_prec')
    fake_jl = MagicMock(name='jl')
    fake_jl.Obliqua = MagicMock()
    fake_jl.Obliqua.prec = 'prec_sentinel'
    monkeypatch.setattr('proteus.utils.julia_common.juliacall', fake_juliacall)
    monkeypatch.setattr('proteus.utils.julia_common.jl', fake_jl)

    out = obliqua_mod._jlsca_prec(0.5)
    fake_juliacall.convert.assert_called_once_with('prec_sentinel', 0.5)
    assert out == 'converted_prec'


# ---------------------------------------------------------------------------
# run_obliqua: perturber dispatch (star vs. satellite orbital state).
# ---------------------------------------------------------------------------


def test_run_obliqua_star_perturber_reads_star_orbital_state(monkeypatch, tmp_path):
    """Under ``config.orbit.perturber == 'star'``, ``run_obliqua``
    reads the star-planet orbital state (``orbital_period``,
    ``eccentricity``, ``semimajorax``, ``M_star``), not the satellite
    fields. Discrimination: pin that ``omega`` derives from
    ``orbital_period`` (not ``axial_period``, which feeds the
    separate ``axial`` argument), and that ``M_pert`` is ``M_star``.
    """
    from proteus.orbit import obliqua as obliqua_mod

    _patch_identity_conversions(monkeypatch, obliqua_mod)

    nlev_s = 3
    interior_o = _make_interior_t(nlev_s)
    cfg = _make_config(module='dummy', perturber='star')

    hf_row = {
        'Time': 100.0,
        'axial_period': 86400.0,
        'orbital_period': 86400.0 * 365.0,
        'eccentricity': 0.1,
        'semimajorax': 1.5e11,
        'M_star': 2.0e30,
    }

    power_prf = np.array([0.0, 5e-7])
    fake_jl = _make_fake_jl(
        power_prf=power_prf,
        power_blk=1.0,
        nmk=[(2, 0, 1), (2, 2, 3)],
        sigma=[1e-6, 2e-6],
        lnk=[0.01 - 0.02j, 0.03 - 0.04j],
    )
    monkeypatch.setattr(obliqua_mod, 'jl', fake_jl)

    tides_o = Tides_t()
    obliqua_mod.run_obliqua(
        hf_row,
        dirs={'output/data': str(tmp_path), 'output': str(tmp_path)},
        interior_o=interior_o,
        tides_o=tides_o,
        config=cfg,
    )

    fake_jl.Obliqua.run_tides.assert_called_once()
    call_args = fake_jl.Obliqua.run_tides.call_args[0]
    omega, axial, ecc, sma, m_pert = call_args[:5]

    assert omega == pytest.approx(2 * np.pi / hf_row['orbital_period'], rel=1e-12)
    # Discrimination: omega must not have been derived from axial_period.
    assert omega != pytest.approx(2 * np.pi / hf_row['axial_period'], rel=1e-6)
    assert axial == pytest.approx(2 * np.pi / hf_row['axial_period'], rel=1e-12)
    assert ecc == pytest.approx(0.1, rel=1e-12)
    assert sma == pytest.approx(1.5e11, rel=1e-12)
    assert m_pert == pytest.approx(2.0e30, rel=1e-12)


def test_run_obliqua_satellite_perturber_reads_satellite_orbital_state(monkeypatch, tmp_path):
    """Under ``config.orbit.perturber == 'satellite'``, ``run_obliqua``
    reads the satellite-suffixed fields
    (``orbital_period_sat``/``eccentricity_sat``/``semimajorax_sat``/
    ``M_sat``) instead of the star fields. Edge case: eccentricity is
    exercised at the boundary value 0.0 (circular orbit).
    """
    from proteus.orbit import obliqua as obliqua_mod

    _patch_identity_conversions(monkeypatch, obliqua_mod)

    nlev_s = 3
    interior_o = _make_interior_t(nlev_s)
    cfg = _make_config(module='dummy', perturber='satellite')

    hf_row = {
        'Time': 50.0,
        'axial_period': 86400.0,
        'orbital_period_sat': 86400.0 * 27.3,
        'eccentricity_sat': 0.0,
        'semimajorax_sat': 3.84e8,
        'M_sat': 7.3e22,
    }

    power_prf = np.array([0.0, 2e-8])
    fake_jl = _make_fake_jl(
        power_prf=power_prf,
        power_blk=1.0,
        nmk=[(2, 0, 1)],
        sigma=[1e-7],
        lnk=[0.005 - 0.001j],
    )
    monkeypatch.setattr(obliqua_mod, 'jl', fake_jl)

    tides_o = Tides_t()
    obliqua_mod.run_obliqua(
        hf_row,
        dirs={'output/data': str(tmp_path), 'output': str(tmp_path)},
        interior_o=interior_o,
        tides_o=tides_o,
        config=cfg,
    )

    call_args = fake_jl.Obliqua.run_tides.call_args[0]
    omega, _axial, ecc, sma, m_pert = call_args[:5]

    assert ecc == pytest.approx(0.0, abs=1e-15)
    assert omega == pytest.approx(2 * np.pi / hf_row['orbital_period_sat'], rel=1e-12)
    assert sma == pytest.approx(3.84e8, rel=1e-12)
    assert m_pert == pytest.approx(7.3e22, rel=1e-12)


# ---------------------------------------------------------------------------
# _padded_obliqua_k_range: pure-Python, no Julia boundary
# ---------------------------------------------------------------------------


@pytest.fixture
def _fast_k_range_table(monkeypatch):
    """Narrow, fast eccentricity grid for the module-global [kmin, kmax]
    table (mirrors the fixture of the same name in
    tests/orbit/test_hansen.py): the default build costs on the order of
    a minute of wall time, far outside the unit tier's budget.
    """
    from proteus.orbit import hansen as hansen_mod

    monkeypatch.setattr(hansen_mod, '_k_range_table', None)
    hansen_mod.init_k_range_table(e_grid=np.array([0.0, 0.2, 0.4, 0.6, 0.8]), force=True)


def test_padded_obliqua_k_range_passes_through_unpadded_outside_the_zone(_fast_k_range_table):
    """Outside the evection zone (``tides_o.evection_zone_active`` False),
    the function must return ``config.orbit.obliqua.k_min``/``k_max``
    VERBATIM -- typically ``'none'`` -- at zero cost, not silently apply
    padding.
    """
    from proteus.orbit.obliqua import _padded_obliqua_k_range

    config = _make_config(module='aragog', perturber='satellite')
    interior_o = types.SimpleNamespace(dt=100.0)
    tides_o = Tides_t(evection_zone_active=False)
    hf_row = {'Time': 500.0, 'eccentricity_sat': 0.30}
    assert _padded_obliqua_k_range(hf_row, interior_o, tides_o, config) == ('none', 'none')
    # No cursor should be written when the padding path never runs.
    assert '_obliqua_prev_ecc' not in hf_row


def test_padded_obliqua_k_range_widens_when_zone_active_and_rate_observed(_fast_k_range_table):
    """Inside the zone, with a prior eccentricity cursor already recorded
    (simulating the second-and-later real call), the resulting window
    must be at least as wide as the unpadded ``kmin_kmax_for_e(e_now)``
    window, and here strictly wider given the chosen rate/step-size
    combination. Also checks the cursor is advanced for the next call.
    """
    from proteus.orbit.hansen import kmin_kmax_for_e
    from proteus.orbit.obliqua import _padded_obliqua_k_range

    config = _make_config(module='aragog', perturber='satellite')
    interior_o = types.SimpleNamespace(dt=20.0)
    tides_o = Tides_t(evection_zone_active=True)
    hf_row = {
        'Time': 520.0,
        'eccentricity_sat': 0.20,
        '_obliqua_prev_ecc': 0.10,
        '_obliqua_prev_time': 500.0,
    }
    # de/dt = (0.20 - 0.10) / (520 - 500) = 5.0e-3 /yr

    unpadded = kmin_kmax_for_e(0.20)
    k_min, k_max = _padded_obliqua_k_range(hf_row, interior_o, tides_o, config)

    assert k_max >= unpadded[1]
    assert k_min <= unpadded[0]
    # Discrimination: the padded window must be a genuinely different
    # (strictly wider) bucket here, not merely the unpadded one again.
    assert (k_min, k_max) != unpadded

    # Cursor advanced to THIS call's (e, Time) for the next call.
    assert hf_row['_obliqua_prev_ecc'] == pytest.approx(0.20)
    assert hf_row['_obliqua_prev_time'] == pytest.approx(520.0)


def test_padded_obliqua_k_range_treats_a_missing_cursor_as_zero_rate(_fast_k_range_table):
    """The FIRST call while the zone is active has no prior
    ``_obliqua_prev_ecc``/``_obliqua_prev_time`` cursor yet (``hf_row.get``
    returns ``None``), which must fall back to ``de_dt_yr=0.0`` -- the
    unpadded window for the current eccentricity, not raise (a bare
    subtraction against ``None`` would ``TypeError``) or silently widen as
    if a real rate had been observed. The cursor must still be seeded
    afterward so the SECOND call has something to difference against.
    """
    from proteus.orbit.hansen import kmin_kmax_for_e
    from proteus.orbit.obliqua import _padded_obliqua_k_range

    config = _make_config(module='aragog', perturber='satellite')
    interior_o = types.SimpleNamespace(dt=20.0)
    tides_o = Tides_t(evection_zone_active=True)
    hf_row = {'Time': 500.0, 'eccentricity_sat': 0.20}  # no _obliqua_prev_* keys

    unpadded = kmin_kmax_for_e(0.20)
    result = _padded_obliqua_k_range(hf_row, interior_o, tides_o, config)

    # Discrimination: de_dt_yr=0 gives exactly the unpadded window.
    assert result == unpadded

    # Cursor now seeded from this call, for the next one to difference against.
    assert hf_row['_obliqua_prev_ecc'] == pytest.approx(0.20)
    assert hf_row['_obliqua_prev_time'] == pytest.approx(500.0)


def test_padded_obliqua_k_range_never_narrows_past_an_explicit_user_override(
    _fast_k_range_table,
):
    """An explicit user-supplied ``k_min``/``k_max`` (an int, not
    ``'none'``) must only ever be WIDENED by the padding, never narrowed
    past what the user configured -- someone who deliberately asked for
    extra headroom must not have it silently clawed back.
    """
    from proteus.orbit.obliqua import _padded_obliqua_k_range

    config = _make_config(module='aragog', perturber='satellite')
    config.orbit.obliqua.k_min = -500
    config.orbit.obliqua.k_max = 500
    interior_o = types.SimpleNamespace(dt=20.0)
    tides_o = Tides_t(evection_zone_active=True)
    hf_row = {
        'Time': 520.0,
        'eccentricity_sat': 0.20,
        '_obliqua_prev_ecc': 0.10,
        '_obliqua_prev_time': 500.0,
    }

    k_min, k_max = _padded_obliqua_k_range(hf_row, interior_o, tides_o, config)
    assert k_min == -500
    assert k_max == 500


def test_padded_obliqua_k_range_disabled_by_zero_padding_factor(_fast_k_range_table):
    """``evection_padding_factor=0`` must reduce to the unpadded
    ``config.orbit.obliqua.k_min``/``k_max`` passthrough even while the
    zone is active -- the opt-out switch documented on the field.
    """
    from proteus.orbit.obliqua import _padded_obliqua_k_range

    config = _make_config(module='aragog', perturber='satellite')
    config.orbit.obliqua.evection_padding_factor = 0.0
    interior_o = types.SimpleNamespace(dt=20.0)
    tides_o = Tides_t(evection_zone_active=True)
    hf_row = {
        'Time': 520.0,
        'eccentricity_sat': 0.20,
        '_obliqua_prev_ecc': 0.10,
        '_obliqua_prev_time': 500.0,
    }

    assert _padded_obliqua_k_range(hf_row, interior_o, tides_o, config) == ('none', 'none')

    # Discrimination: the identical zone-active state with a positive
    # padding factor DOES widen (config.orbit.obliqua.k_min/k_max is
    # 'none' there too), so the passthrough above follows from
    # padding_factor=0, not from this hf_row/config combination never
    # triggering padding at all.
    config.orbit.obliqua.evection_padding_factor = 2.0
    padded = _padded_obliqua_k_range(dict(hf_row), interior_o, tides_o, config)
    assert padded != ('none', 'none')


def test_run_obliqua_rejects_an_unrecognized_perturber(monkeypatch, tmp_path):
    """Neither 'star' nor 'satellite': must raise a clear ``ValueError``
    up front, not silently fall through and fail later with an
    ``UnboundLocalError`` on ``omega``/``ecc``/``sma``/``M_pert``
    (which are only ever assigned inside the 'star'/'satellite'
    branches).

    ``config._config.obliqua_requires_perturber`` already rejects
    ``orbit.module = 'obliqua'`` with an unset ``orbit.perturber`` at
    config-load time for any real, attrs-validated ``Config`` -- this
    covers a direct/programmatic call that bypasses that validator
    (the fake config here is a bare ``SimpleNamespace``, exactly such
    a bypass).
    """
    from proteus.orbit import obliqua as obliqua_mod

    _patch_identity_conversions(monkeypatch, obliqua_mod)

    interior_o = _make_interior_t(3)
    cfg = _make_config(module='dummy', perturber=None)
    hf_row = {'Time': 100.0, 'axial_period': 86400.0}
    tides_o = Tides_t()

    with pytest.raises(ValueError, match='perturber') as excinfo:
        obliqua_mod.run_obliqua(
            hf_row,
            dirs={'output/data': str(tmp_path), 'output': str(tmp_path)},
            interior_o=interior_o,
            tides_o=tides_o,
            config=cfg,
        )
    # Discrimination: the message names the actual bad value received
    # (None here), not a generic "invalid config" -- and the raise
    # happens up front, before any tides_o.add(...) call downstream.
    assert 'None' in str(excinfo.value)
    assert tides_o.interactions == []


# ---------------------------------------------------------------------------
# run_obliqua: interior-module branching (dummy / spider / aragog-like).
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'rates',
    [(1e-9, 7e-7), (1e-9, 0.0), (0.0, 7e-7), (0.0, 0.0)],
    ids=['both_shells', 'inner_only', 'outer_only', 'no_heating'],
)
def test_run_obliqua_dummy_interior_conserves_shell_power(monkeypatch, tmp_path, rates):
    """The dummy mantle must absorb the power of both equal-thickness shells."""
    from proteus.orbit import obliqua as obliqua_mod

    _patch_identity_conversions(monkeypatch, obliqua_mod)

    interior_o = _make_interior_t(nlev_s=1)
    cfg = _make_config(module='dummy', perturber='star')
    hf_row = {
        'Time': 0.0,
        'axial_period': 86400.0,
        'orbital_period': 86400.0 * 365.0,
        'eccentricity': 0.05,
        'semimajorax': 1.5e11,
        'M_star': 2.0e30,
    }

    # The midpoint at 2 Mm gives shell volumes in the ratio 7 to 19.
    interior_o.radius = np.array([1e6, 3e6])
    expected = (7 * rates[0] + 19 * rates[1]) / 26
    fake_jl = _make_fake_jl(
        power_prf=np.array(rates),
        power_blk=1.0,
        nmk=[(2, 0, 1)],
        sigma=[1e-6],
        lnk=[0.01 - 0.02j],
    )
    monkeypatch.setattr(obliqua_mod, 'jl', fake_jl)

    tides_o = Tides_t()
    obliqua_mod.run_obliqua(
        hf_row,
        dirs={'output/data': str(tmp_path), 'output': str(tmp_path)},
        interior_o=interior_o,
        tides_o=tides_o,
        config=cfg,
    )

    assert interior_o.tides.shape == (1,)
    assert interior_o.tides[0] == pytest.approx(expected, rel=1e-12, abs=0)
    if rates[0] != rates[1]:
        assert expected != pytest.approx(rates[1], rel=1e-12, abs=0)
        assert expected != pytest.approx(np.mean(rates), rel=1e-12, abs=0)


def test_run_obliqua_spider_interior_reverses_and_conserves_total_power(monkeypatch, tmp_path):
    """Under ``interior_energetics.module == 'spider'``, arrays are
    reversed on the way into Obliqua (so index 0 sits at the CMB) and
    the returned profile is reversed again on write-back, mirroring
    the LovePy SPIDER convention.

    Physics invariant: reversal is a permutation, so the total tidal
    power dissipated (``sum(interior_o.tides)``) must equal
    ``sum(power_prf)`` exactly -- a regression that instead dropped or
    duplicated an entry during the flip would break this sum even
    though it might still "look like" the right values individually.
    """
    from proteus.orbit import obliqua as obliqua_mod

    _patch_identity_conversions(monkeypatch, obliqua_mod)

    nlev_s = 4
    interior_o = _make_interior_t(nlev_s)
    cfg = _make_config(module='spider', perturber='star')
    hf_row = {
        'Time': 0.0,
        'axial_period': 86400.0,
        'orbital_period': 86400.0 * 365.0,
        'eccentricity': 0.1,
        'semimajorax': 1.5e11,
        'M_star': 2.0e30,
    }

    power_prf = np.array([1e-6, 2e-6, 3e-6, 4e-6])
    fake_jl = _make_fake_jl(
        power_prf=power_prf,
        power_blk=1.0,
        nmk=[(2, 0, 1)],
        sigma=[1e-6],
        lnk=[0.02 - 0.03j],
    )
    monkeypatch.setattr(obliqua_mod, 'jl', fake_jl)

    tides_o = Tides_t()
    obliqua_mod.run_obliqua(
        hf_row,
        dirs={'output/data': str(tmp_path), 'output': str(tmp_path)},
        interior_o=interior_o,
        tides_o=tides_o,
        config=cfg,
    )

    # Input side: rho/radius must have been reversed before being passed to
    # run_tides (call_args[0][5] is rho, [0][6] is radius -- see the
    # positional run_tides(...) call in obliqua.py), not just the output.
    call_args = fake_jl.Obliqua.run_tides.call_args[0]
    rho_passed = call_args[5]
    np.testing.assert_allclose(rho_passed, interior_o.density[::-1], rtol=1e-12)
    # Discrimination: input was not left in surface-first order.
    assert not np.allclose(rho_passed, interior_o.density)

    np.testing.assert_allclose(interior_o.tides, power_prf[::-1], rtol=1e-12)
    assert np.sum(interior_o.tides) == pytest.approx(np.sum(power_prf), rel=1e-12)


def test_run_obliqua_aragog_like_interior_writes_direct_profile(monkeypatch, tmp_path):
    """Under a non-dummy, non-spider ``interior_energetics.module``
    (e.g. ``'aragog'``), the profile is written directly with no
    reversal: ``interior_o.tides[:] = power_prf[:]``.

    This branch also computes ``power_blk / sum(mass)`` purely for a
    ``log.debug`` line (see module docstring for the testability
    gap); this test only confirms that division executes on a
    realistic non-zero mass array without raising, alongside the
    direct (unflipped) tides write.
    """
    from proteus.orbit import obliqua as obliqua_mod

    _patch_identity_conversions(monkeypatch, obliqua_mod)

    nlev_s = 4
    interior_o = _make_interior_t(nlev_s)
    cfg = _make_config(module='aragog', perturber='star')
    hf_row = {
        'Time': 0.0,
        'axial_period': 86400.0,
        'orbital_period': 86400.0 * 365.0,
        'eccentricity': 0.1,
        'semimajorax': 1.5e11,
        'M_star': 2.0e30,
    }

    power_prf = np.array([1e-6, 2e-6, 3e-6, 4e-6])
    fake_jl = _make_fake_jl(
        power_prf=power_prf,
        power_blk=1e4,
        nmk=[(2, 0, 1)],
        sigma=[1e-6],
        lnk=[0.02 - 0.03j],
    )
    monkeypatch.setattr(obliqua_mod, 'jl', fake_jl)

    tides_o = Tides_t()
    obliqua_mod.run_obliqua(
        hf_row,
        dirs={'output/data': str(tmp_path), 'output': str(tmp_path)},
        interior_o=interior_o,
        tides_o=tides_o,
        config=cfg,
    )

    np.testing.assert_allclose(interior_o.tides, power_prf, rtol=1e-12)
    # Discrimination: unlike SPIDER, the profile is NOT reversed.
    assert not np.allclose(interior_o.tides, power_prf[::-1])


# ---------------------------------------------------------------------------
# run_obliqua: error handling.
# ---------------------------------------------------------------------------


def test_run_obliqua_julia_error_wrapped_into_runtime_error(monkeypatch, tmp_path):
    """``juliacall.JuliaError`` raised from ``run_tides`` is caught and
    re-raised as ``RuntimeError``. ``UpdateStatusfile`` is called with
    status code 26 before the re-raise, matching the LovePy failure
    contract.
    """
    import juliacall as real_juliacall

    from proteus.orbit import obliqua as obliqua_mod

    _patch_identity_conversions(monkeypatch, obliqua_mod)

    interior_o = _make_interior_t(nlev_s=3)
    cfg = _make_config(module='dummy', perturber='star')
    hf_row = {
        'Time': 0.0,
        'axial_period': 86400.0,
        'orbital_period': 86400.0 * 365.0,
        'eccentricity': 0.1,
        'semimajorax': 1.5e11,
        'M_star': 2.0e30,
    }

    fake_jl = MagicMock(name='jl')
    fake_jl.Obliqua.interior.get_permeability = MagicMock(return_value='perm')
    fake_jl.Obliqua.interior.limit_porosity = MagicMock(return_value=('perm', 'phi'))
    fake_jl.Obliqua.interior.get_drained_bulk = MagicMock(return_value='bulkd')
    fake_jl.Obliqua.run_tides = MagicMock(
        side_effect=real_juliacall.JuliaError('mock Obliqua crash')
    )
    monkeypatch.setattr(obliqua_mod, 'jl', fake_jl)

    updates: list[tuple] = []
    monkeypatch.setattr(
        obliqua_mod,
        'UpdateStatusfile',
        lambda dirs, code: updates.append((dirs, code)),
    )

    tides_o = Tides_t()
    with pytest.raises(RuntimeError, match=r'(?i)obliqua'):
        obliqua_mod.run_obliqua(
            hf_row,
            dirs={'output/data': str(tmp_path), 'output': str(tmp_path)},
            interior_o=interior_o,
            tides_o=tides_o,
            config=cfg,
        )

    assert len(updates) == 1
    assert updates[0][1] == 26


# ---------------------------------------------------------------------------
# run_obliqua: storage into tides_o.
# ---------------------------------------------------------------------------


def test_run_obliqua_stores_love_spectrum_keyed_by_configured_perturber(monkeypatch, tmp_path):
    """Results are stored in ``tides_o`` under
    ``primary='planet', perturber=config.orbit.perturber``: the
    ``nmk`` mode table (stacked to an integer array), the forcing
    frequencies ``sigma``, and the complex Love numbers ``LNk``. The
    return value is ``mean(imag(LNk))``, pinned with a sign
    discrimination guard (the real part carries no dissipative
    information under this convention).
    """
    from proteus.orbit import obliqua as obliqua_mod

    _patch_identity_conversions(monkeypatch, obliqua_mod)

    interior_o = _make_interior_t(nlev_s=3)
    cfg = _make_config(module='dummy', perturber='star')
    hf_row = {
        'Time': 0.0,
        'axial_period': 86400.0,
        'orbital_period': 86400.0 * 365.0,
        'eccentricity': 0.1,
        'semimajorax': 1.5e11,
        'M_star': 2.0e30,
    }

    nmk = [(2, 0, 1), (2, 2, 3)]
    sigma = [1e-6, 2e-6]
    lnk = np.array([0.01 - 0.02j, 0.03 - 0.06j])
    fake_jl = _make_fake_jl(
        power_prf=np.array([0.0, 5e-7]),
        power_blk=1.0,
        nmk=nmk,
        sigma=sigma,
        lnk=lnk,
    )
    monkeypatch.setattr(obliqua_mod, 'jl', fake_jl)

    tides_o = Tides_t()
    out = obliqua_mod.run_obliqua(
        hf_row,
        dirs={'output/data': str(tmp_path), 'output': str(tmp_path)},
        interior_o=interior_o,
        tides_o=tides_o,
        config=cfg,
    )

    storage = tides_o.get(primary='planet', perturber='star')
    np.testing.assert_array_equal(storage.nmk, np.array(nmk, dtype=int))
    np.testing.assert_allclose(storage.sigma, sigma, rtol=1e-12)
    np.testing.assert_allclose(storage.LNk, lnk, rtol=1e-12)

    expected = np.mean(np.imag(lnk))
    assert out == pytest.approx(expected, rel=1e-12)
    # Sign discrimination: this Im(k2) convention is negative here; a
    # regression that returned mean(real(LNk)) instead would be
    # positive and would fail this sign check.
    assert out < 0.0


# ---------------------------------------------------------------------------
# lookup_from_interior: JSON IC -> netCDF lookup table.
# ---------------------------------------------------------------------------


def _write_interior_json(path, density, radius, visc, shear, bulk, phi, **extra):
    payload = {
        'omega': 1e-6,
        'axial': 7e-5,
        'ecc': 0.05,
        'sma': 3.8e8,
        'S_mass': 7.3e22,
        'density': density,
        'radius': radius,
        'visc': visc,
        'shear': shear,
        'bulk': bulk,
        'phi': phi,
        **extra,
    }
    with open(path, 'w') as f:
        json.dump(payload, f)


def test_lookup_from_interior_raises_when_love_number_path_unset(tmp_path):
    """``lookup_from_interior`` raises ``ValueError`` immediately when
    ``config.orbit.satellite.love_number_sat`` is unset, before
    touching any file or the Julia boundary. Edge case: empty string
    is treated the same as ``None`` (both are falsy). Also pins that
    the status file is updated (Tides/orbit-model error code) before
    the raise, matching the JuliaError failure contract.
    """
    from proteus.orbit import obliqua as obliqua_mod

    dirs = {'output/data': str(tmp_path), 'output': str(tmp_path)}

    cfg = _make_satellite_config(love_number_sat=None)
    with pytest.raises(ValueError, match=r'love_number_sat'):
        obliqua_mod.lookup_from_interior(dirs=dirs, config=cfg)
    assert (tmp_path / 'status').read_text().splitlines()[0] == '26'

    cfg_empty = _make_satellite_config(love_number_sat='')
    with pytest.raises(ValueError, match=r'love_number_sat'):
        obliqua_mod.lookup_from_interior(dirs=dirs, config=cfg_empty)


def test_lookup_from_interior_splits_core_density_from_mantle_profile(monkeypatch, tmp_path):
    """The first entry of the JSON ``density`` array is extracted as
    ``core_density`` (used only in ``cfg['struct']['core_density']``)
    and excluded from ``rho`` -- the array actually passed to
    ``run_tides`` covers the mantle only. An asymmetric density
    profile discriminates a regression that passed the full array
    (including the core) as ``rho``, or dropped the wrong end.
    """
    from proteus.orbit import obliqua as obliqua_mod

    _patch_identity_conversions(monkeypatch, obliqua_mod)

    json_path = tmp_path / 'interior.json'
    _write_interior_json(
        json_path,
        density=[8000.0, 4000.0, 4200.0, 4500.0],  # [0]=core, [1:]=mantle
        radius=[3.0e6, 3.8e6, 4.6e6, 5.4e6],
        visc=[1e20, 1e19, 1e18],
        shear=[6e10, 5e10, 4e10],
        bulk=[2e11, 1.9e11, 1.8e11],
        phi=[0.0, 0.0, 0.05],
    )
    cfg = _make_satellite_config(love_number_sat=str(json_path))

    fake_jl = _make_fake_jl(
        power_prf=np.array([1e-6]),
        power_blk=1.0,
        nmk=[(2, 0, 1)],
        sigma=[1e-6],
        lnk=[0.01 - 0.02j],
    )
    monkeypatch.setattr(obliqua_mod, 'jl', fake_jl)

    obliqua_mod.lookup_from_interior(dirs={'output/data': str(tmp_path)}, config=cfg)

    call_args = fake_jl.Obliqua.run_tides.call_args[0]
    rho_passed, cfg_passed = call_args[5], call_args[-1]

    np.testing.assert_allclose(rho_passed, [4000.0, 4200.0, 4500.0], rtol=1e-12)
    # Discrimination: the core entry must not leak into rho.
    assert not np.any(np.isclose(rho_passed, 8000.0))
    assert cfg_passed['struct']['core_density'] == pytest.approx(8000.0, rel=1e-12)


def test_lookup_from_interior_writes_netcdf_matching_run_tides_output(monkeypatch, tmp_path):
    """The written ``sat_tides.nc`` lookup file exactly reproduces
    the ``(nmk, sigma, LNk)`` triple returned by ``run_tides`` --
    a round trip through real netCDF I/O (not mocked), pinned against
    an asymmetric two-mode result so a column swap (e.g. writing ``m``
    into the ``k`` variable) would be caught.
    """
    from proteus.orbit import obliqua as obliqua_mod

    _patch_identity_conversions(monkeypatch, obliqua_mod)

    json_path = tmp_path / 'interior.json'
    _write_interior_json(
        json_path,
        density=[8000.0, 4000.0],
        radius=[3.0e6, 4.0e6],
        visc=[1e20],
        shear=[6e10],
        bulk=[2e11],
        phi=[0.0],
    )
    cfg = _make_satellite_config(love_number_sat=str(json_path))

    nmk = [(2, 0, 1), (2, 2, 3)]
    sigma = [1e-6, 2e-6]
    lnk = [0.01 - 0.02j, 0.03 - 0.04j]
    fake_jl = _make_fake_jl(
        power_prf=np.array([1e-6]), power_blk=1.0, nmk=nmk, sigma=sigma, lnk=lnk
    )
    monkeypatch.setattr(obliqua_mod, 'jl', fake_jl)

    obliqua_mod.lookup_from_interior(dirs={'output/data': str(tmp_path)}, config=cfg)

    out = obliqua_mod.read_ncdf(str(tmp_path / 'sat_tides.nc'))
    np.testing.assert_array_equal(out['n'], [2, 2])
    np.testing.assert_array_equal(out['m'], [0, 2])
    np.testing.assert_array_equal(out['k'], [1, 3])
    np.testing.assert_allclose(out['sigma'], sigma, rtol=1e-12)
    np.testing.assert_allclose(out['LNk_real'], np.real(lnk), rtol=1e-12)
    np.testing.assert_allclose(out['LNk_imag'], np.imag(lnk), rtol=1e-12)


def _lookup_args(monkeypatch, tmp_path, cfg, **extra):
    """Run ``lookup_from_interior`` on a three-layer interior; return the run_tides arguments.

    Layers of 4000, 4200 and 4500 kg/m3 between radii 3.0, 3.8, 4.6 and 5.4 Mm, with melt
    fractions 0, 0.1 and 0.3.
    """
    from proteus.orbit import obliqua as obliqua_mod

    _patch_identity_conversions(monkeypatch, obliqua_mod)
    json_path = tmp_path / 'interior.json'
    _write_interior_json(
        json_path,
        density=[8000.0, 4000.0, 4200.0, 4500.0],
        radius=[3.0e6, 3.8e6, 4.6e6, 5.4e6],
        visc=[1e20, 1e19, 1e18],
        shear=[6e10, 5e10, 4e10],
        bulk=[2e11, 1.9e11, 1.8e11],
        phi=[0.0, 0.1, 0.3],
        **extra,
    )
    cfg.orbit.satellite = types.SimpleNamespace(love_number_sat=str(json_path))
    fake_jl = _make_fake_jl(
        power_prf=np.array([1e-6]), power_blk=1.0, nmk=[(2, 0, 1)], sigma=[1e-6],
        lnk=[0.01 - 0.02j],
    )  # fmt: skip
    monkeypatch.setattr(obliqua_mod, 'jl', fake_jl)
    dirs = {'output/data': str(tmp_path), 'output': str(tmp_path)}
    obliqua_mod.lookup_from_interior(dirs=dirs, config=cfg)
    return fake_jl.Obliqua.run_tides.call_args[0]


def test_lookup_keeps_the_segment_viscosities_when_the_run_uses_fluid1d_relax(
    monkeypatch, tmp_path
):
    """The lookup runs the 0-D models, which split the interior into solid and fluid layers
    by viscosity, so it keeps the configured hand-off (5e5 Pa s) even when the run itself
    uses fluid1d-relax. Infinite thresholds would make every layer fluid and leave solid0d
    without a layer."""
    cfg = _make_satellite_config(love_number_sat=None)
    cfg.orbit.obliqua.module_fluid = 'fluid1d-relax'
    sent = _lookup_args(monkeypatch, tmp_path, cfg)[-1]['orbit']['obliqua']
    assert sent['visc_lus'] == pytest.approx(5e5) and sent['visc_sus'] == pytest.approx(5e5)
    assert np.isfinite(sent['visc_lus']) and np.isfinite(sent['visc_sus'])
    assert sent['module_solid'] == 'solid0d' and sent['module_fluid'] == 'fluid0d'
    # the mantle viscosities 1e20, 1e19 and 1e18 Pa s all lie above the hand-off: solid
    assert min(1e20, 1e19, 1e18) > sent['visc_sus']


def test_lookup_passes_zero_profiles_the_0d_models_do_not_read(monkeypatch, tmp_path):
    """solid0d reads only the shear modulus and viscosity, fluid0d only the density and
    radius, so the lookup hands Obliqua zero drained and melt bulk moduli and a
    zero permeability, one per layer, and computes none of them.

    Melt profiles in the interior file are ignored, and the file's porosity and grain bulk
    modulus reach run_tides unchanged; Obliqua's config carries no scalar melt bulk modulus.
    """
    cfg = _make_satellite_config(love_number_sat=None)
    args = _lookup_args(
        monkeypatch, tmp_path, cfg,
        bulk_liq=[500e9, 100e9, 300e9], bulkd=[2.1e11, 1.2e11, 6.0e10],
    )  # fmt: skip
    for slot, name in ((11, 'bulkd'), (12, 'bulk_liq'), (14, 'perm')):
        assert np.shape(args[slot]) == (3,), name
        np.testing.assert_array_equal(args[slot], 0.0, err_msg=name)
    np.testing.assert_allclose(args[10], [2e11, 1.9e11, 1.8e11], rtol=1e-12)  # grain bulk
    np.testing.assert_allclose(args[13], [0.0, 0.1, 0.3], rtol=1e-12)  # file porosity
    # distinct arrays: an in-place change Obliqua makes to one profile reaches no other
    assert len({id(args[k]) for k in (11, 12, 14)}) == 3
    assert 'bulk_l' not in args[-1]['orbit']['obliqua']['solid']


def test_lookup_takes_the_bulk_viscosity_from_the_file_else_eta_over_phi(monkeypatch, tmp_path):
    """A bulk viscosity in the interior file reaches run_tides as given. Without one, the
    lookup uses eta / phi: 1e20 / 1e-15 in the layer without melt, 1e19 / 0.1 and
    1e18 / 0.3 above it. The Simpson et al. form (4/3) eta (1 - phi) / phi would give 1.2e20
    in the middle layer, 20 % above eta / phi."""
    cfg = _make_satellite_config(love_number_sat=None)
    args = _lookup_args(monkeypatch, tmp_path, cfg, bulk_visc=[7e35, 3e21, 2e20])
    np.testing.assert_allclose(args[8], [7e35, 3e21, 2e20], rtol=1e-12)
    args = _lookup_args(monkeypatch, tmp_path, cfg)
    expect = np.array([1e20 / 1e-15, 1e19 / 0.1, 1e18 / 0.3])
    np.testing.assert_allclose(args[8], expect, rtol=1e-12)
    simpson = 4.0 / 3.0 * 1e19 * 0.9 / 0.1
    assert abs(simpson - args[8][1]) > 0.1 * args[8][1]
    assert np.all(np.asarray(args[8]) > 0)


def test_lookup_calls_no_obliqua_interior_law(monkeypatch, tmp_path):
    """The lookup leaves Obliqua's permeability, porosity-limit and drained laws uncalled:
    the fake porosity limit would replace phi with a placeholder, so the file porosity
    reaching run_tides as given shows it was not applied."""
    from proteus.orbit import obliqua as obliqua_mod

    cfg = _make_satellite_config(love_number_sat=None)
    args = _lookup_args(monkeypatch, tmp_path, cfg)
    fake_interior = obliqua_mod.jl.Obliqua.interior
    fake_interior.get_permeability.assert_not_called()
    fake_interior.limit_porosity.assert_not_called()
    fake_interior.get_drained_bulk.assert_not_called()
    np.testing.assert_allclose(args[13], [0.0, 0.1, 0.3], rtol=1e-12)


def test_lookup_from_interior_julia_error_wrapped_into_runtime_error(monkeypatch, tmp_path):
    """``juliacall.JuliaError`` raised from ``run_tides`` during
    lookup-table generation is caught and re-raised as
    ``RuntimeError``, with ``UpdateStatusfile`` called with code 26,
    matching the ``run_obliqua`` failure contract.
    """
    import juliacall as real_juliacall

    from proteus.orbit import obliqua as obliqua_mod

    _patch_identity_conversions(monkeypatch, obliqua_mod)

    json_path = tmp_path / 'interior.json'
    _write_interior_json(
        json_path,
        density=[8000.0, 4000.0],
        radius=[3.0e6, 4.0e6],
        visc=[1e20],
        shear=[6e10],
        bulk=[2e11],
        phi=[0.0],
    )
    cfg = _make_satellite_config(love_number_sat=str(json_path))

    fake_jl = MagicMock(name='jl')
    fake_jl.Obliqua.interior.get_permeability = MagicMock(return_value='perm')
    fake_jl.Obliqua.interior.limit_porosity = MagicMock(return_value=('perm', 'phi'))
    fake_jl.Obliqua.interior.get_drained_bulk = MagicMock(return_value='bulkd')
    fake_jl.Obliqua.run_tides = MagicMock(side_effect=real_juliacall.JuliaError('mock crash'))
    monkeypatch.setattr(obliqua_mod, 'jl', fake_jl)

    updates: list[tuple] = []
    monkeypatch.setattr(
        obliqua_mod, 'UpdateStatusfile', lambda dirs, code: updates.append((dirs, code))
    )

    with pytest.raises(RuntimeError, match=r'(?i)obliqua'):
        obliqua_mod.lookup_from_interior(dirs={'output/data': str(tmp_path)}, config=cfg)

    assert len(updates) == 1
    assert updates[0][1] == 26


# ---------------------------------------------------------------------------
# LN_from_lookup: pure NumPy/SciPy post-processing, no Julia boundary.
# ---------------------------------------------------------------------------


def _default_lookup_table():
    """Degree-2 lookup table used by most ``LN_from_lookup`` tests:
    three positive forcing frequencies with distinct, asymmetric
    complex Love numbers so interpolation/symmetry bugs are visible.
    """
    nmk_lookup = [(2, 0, 1), (2, 0, 2), (2, 0, 3)]
    sigma_lookup = [1e-6, 2e-6, 3e-6]
    lnk_lookup = [0.01 - 0.02j, 0.02 - 0.03j, 0.03 - 0.05j]
    return nmk_lookup, sigma_lookup, lnk_lookup


@pytest.mark.physics_invariant
def test_ln_from_lookup_interpolates_exact_value_at_lookup_node():
    """At a forcing frequency that lands exactly on a tabulated
    ``sigma`` node, linear interpolation must reproduce that node's
    Love number exactly (up to float rounding). ``m=2, k=0`` with
    ``axial_freq_s = 1e-6`` puts ``sigma_s`` exactly on the table's
    second node.
    """
    from proteus.orbit import obliqua as obliqua_mod

    tides_o = Tides_t()
    _seed_planet_modes(tides_o, [(2, 2, 0)])
    nmk_lookup, sigma_lookup, lnk_lookup = _default_lookup_table()
    _seed_satellite_dict_cache(tides_o, nmk_lookup, sigma_lookup, lnk_lookup)

    hf_row = {
        'axial_period_sat': 2 * np.pi / 1e-6,
        'orbital_period_sat': 86400.0 * 27.3,
    }
    cfg = _make_satellite_config(love_number_sat='unused.nc')

    obliqua_mod.LN_from_lookup(hf_row, dirs={}, tides_o=tides_o, config=cfg)

    storage = tides_o.get(primary='satellite', perturber='planet')
    assert storage.LNk[0] == pytest.approx(0.02 - 0.03j, rel=1e-9)
    # Discrimination: not a neighboring node's value.
    assert abs(storage.LNk[0] - (0.01 - 0.02j)) > 1e-4
    assert abs(storage.LNk[0] - (0.03 - 0.05j)) > 1e-4


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_ln_from_lookup_enforces_love_number_reality_symmetry(validation_plot):
    """Physical invariant: the tidal Love number is the frequency
    response of a real-valued physical system, so it must satisfy
    the reality/symmetry condition ``LNk(-sigma) == conj(LNk(sigma))``.
    Evaluating at ``m=-2, k=0`` (sigma_s = -2e-6, the negative of the
    node used in the previous test) must return the complex conjugate
    of that node's Love number, not the same value or its negative.
    """
    from proteus.orbit import obliqua as obliqua_mod

    tides_o = Tides_t()
    _seed_planet_modes(tides_o, [(2, -2, 0)])
    nmk_lookup, sigma_lookup, lnk_lookup = _default_lookup_table()
    _seed_satellite_dict_cache(tides_o, nmk_lookup, sigma_lookup, lnk_lookup)

    hf_row = {
        'axial_period_sat': 2 * np.pi / 1e-6,
        'orbital_period_sat': 86400.0 * 27.3,
    }
    cfg = _make_satellite_config(love_number_sat='unused.nc')

    obliqua_mod.LN_from_lookup(hf_row, dirs={}, tides_o=tides_o, config=cfg)

    storage = tides_o.get(primary='satellite', perturber='planet')
    node = lnk_lookup[1]
    expected = np.conj(node)
    assert storage.LNk[0] == pytest.approx(expected, rel=1e-9)
    # Discrimination: not the un-conjugated value (sign of imaginary
    # part flipped relative to a same-sigma, no-symmetry bug).
    assert storage.LNk[0].imag > 0.0

    def figure():
        import matplotlib.pyplot as plt

        got = complex(storage.LNk[0])
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.axhline(0.0, ls='--', label='Real axis, the mirror line')
        ax.plot(
            [node.real],
            [node.imag],
            'x',
            ms=10,
            label='Table node, $\\sigma = +2\\times10^{-6}$',
        )
        ax.plot(
            [expected.real],
            [expected.imag],
            's',
            mfc='none',
            ms=12,
            label='Conjugate of the node',
        )
        ax.plot(
            [got.real], [got.imag], 'o', zorder=3, label='Code at $\\sigma = -2\\times10^{-6}$'
        )
        ax.set_xlim(0.0, 0.07)
        ax.set_ylim(-0.05, 0.05)
        ax.set_xlabel('Re $k$')
        ax.set_ylabel('Im $k$')
        ax.legend(fontsize=8, loc='center right')
        fig.tight_layout()
        return fig

    validation_plot(figure, 'orbit_obliqua_love_number_symmetry')


def test_ln_from_lookup_raises_for_degree_missing_from_lookup_table(tmp_path):
    """A planet-side mode at a tidal degree absent from the lookup
    table raises ``ValueError`` naming the missing degree, rather
    than silently returning zero or extrapolating across degrees
    (Love numbers are not comparable across different ``n``). Also
    pins that the status file is updated before the raise.
    """
    from proteus.orbit import obliqua as obliqua_mod

    tides_o = Tides_t()
    _seed_planet_modes(tides_o, [(3, 2, 0)])  # degree 3: not in the lookup
    nmk_lookup, sigma_lookup, lnk_lookup = _default_lookup_table()  # degree 2 only
    _seed_satellite_dict_cache(tides_o, nmk_lookup, sigma_lookup, lnk_lookup)

    hf_row = {'axial_period_sat': 2 * np.pi / 1e-6, 'orbital_period_sat': 86400.0 * 27.3}
    cfg = _make_satellite_config(love_number_sat='unused.nc')

    with pytest.raises(ValueError, match=r'degree n = 3'):
        obliqua_mod.LN_from_lookup(
            hf_row, dirs={'output': str(tmp_path)}, tides_o=tides_o, config=cfg
        )
    assert (tmp_path / 'status').read_text().splitlines()[0] == '26'


def test_ln_from_lookup_zeroes_only_the_negative_m_and_k_modes():
    """The ``(m < 0) & (k < 0)`` convention zeroes exactly the modes
    with both indices negative; a sibling mode with the same degree
    but non-negative ``k`` in the same call is interpolated normally,
    discriminating a regression that zeroed every mode (or none).
    """
    from proteus.orbit import obliqua as obliqua_mod

    tides_o = Tides_t()
    _seed_planet_modes(tides_o, [(2, -1, -3), (2, 2, 0)])
    nmk_lookup, sigma_lookup, lnk_lookup = _default_lookup_table()
    _seed_satellite_dict_cache(tides_o, nmk_lookup, sigma_lookup, lnk_lookup)

    hf_row = {
        'axial_period_sat': 2 * np.pi / 1e-6,
        'orbital_period_sat': 86400.0 * 27.3,
    }
    cfg = _make_satellite_config(love_number_sat='unused.nc')

    obliqua_mod.LN_from_lookup(hf_row, dirs={}, tides_o=tides_o, config=cfg)

    storage = tides_o.get(primary='satellite', perturber='planet')
    assert storage.LNk[0] == pytest.approx(0.0 + 0.0j, abs=1e-15)
    # The sibling mode (m=2, k=0) lands on the same exact node as in
    # the first interpolation test and must NOT be zeroed.
    assert storage.LNk[1] == pytest.approx(0.02 - 0.03j, rel=1e-9)


@pytest.mark.physics_invariant
def test_ln_from_lookup_forcing_frequency_matches_m_axial_minus_k_orbital():
    """``sigma_s = m * axial_freq_s - k * orbital_freq_s``, pinned
    with sign and column-order discrimination guards: a formula that
    swapped ``m``/``k`` or used ``+`` instead of ``-`` would land on a
    different value than the one asserted here.
    """
    from proteus.orbit import obliqua as obliqua_mod

    tides_o = Tides_t()
    _seed_planet_modes(tides_o, [(2, 3, 5)])
    nmk_lookup, sigma_lookup, lnk_lookup = _default_lookup_table()
    _seed_satellite_dict_cache(tides_o, nmk_lookup, sigma_lookup, lnk_lookup)

    axial_freq_s = 1e-6
    orbit_freq_s = 4e-7
    hf_row = {
        'axial_period_sat': 2 * np.pi / axial_freq_s,
        'orbital_period_sat': 2 * np.pi / orbit_freq_s,
    }
    cfg = _make_satellite_config(love_number_sat='unused.nc')

    obliqua_mod.LN_from_lookup(hf_row, dirs={}, tides_o=tides_o, config=cfg)

    storage = tides_o.get(primary='satellite', perturber='planet')
    expected = 3 * axial_freq_s - 5 * orbit_freq_s  # = 1e-6
    assert storage.sigma[0] == pytest.approx(expected, rel=1e-12)
    # Discrimination: m/k swapped (5*axial - 3*orbit = 3.8e-6).
    assert storage.sigma[0] != pytest.approx(5 * axial_freq_s - 3 * orbit_freq_s, rel=1e-6)
    # Discrimination: sign flipped to '+' (3*axial + 5*orbit = 5e-6).
    assert storage.sigma[0] != pytest.approx(3 * axial_freq_s + 5 * orbit_freq_s, rel=1e-6)


def test_ln_from_lookup_generates_lookup_once_from_json_path_and_caches_it(
    monkeypatch, tmp_path
):
    """When ``love_number_sat`` points at a ``.json`` IC file and no
    lookup is cached yet, ``LN_from_lookup`` calls
    ``lookup_from_interior`` once to generate ``sat_tides.nc``, then
    caches the loaded table under ``('satellite_dict', 'planet')``. A
    second call on the same ``tides_o`` must reuse the cache rather
    than regenerating it.
    """
    from proteus.orbit import obliqua as obliqua_mod

    nmk_lookup, sigma_lookup, lnk_lookup = _default_lookup_table()
    nc_path = tmp_path / 'sat_tides.nc'

    calls: list[tuple] = []

    def fake_lookup_from_interior(dirs, config):
        calls.append((dirs, config))
        _write_lookup_netcdf(nc_path, nmk_lookup, sigma_lookup, lnk_lookup)

    monkeypatch.setattr(obliqua_mod, 'lookup_from_interior', fake_lookup_from_interior)

    tides_o = Tides_t()
    _seed_planet_modes(tides_o, [(2, 2, 0)])
    cfg = _make_satellite_config(love_number_sat=str(tmp_path / 'interior_source.json'))
    hf_row = {'axial_period_sat': 2 * np.pi / 1e-6, 'orbital_period_sat': 86400.0 * 27.3}
    dirs = {'output/data': str(tmp_path)}

    obliqua_mod.LN_from_lookup(hf_row, dirs=dirs, tides_o=tides_o, config=cfg)
    assert len(calls) == 1
    storage = tides_o.get(primary='satellite', perturber='planet')
    assert storage.LNk[0] == pytest.approx(0.02 - 0.03j, rel=1e-9)

    # Second call: cache already populated, must not regenerate.
    _seed_planet_modes(tides_o, [(2, 2, 0)])
    obliqua_mod.LN_from_lookup(hf_row, dirs=dirs, tides_o=tides_o, config=cfg)
    assert len(calls) == 1


def test_ln_from_lookup_loads_nc_path_directly_without_regenerating(monkeypatch, tmp_path):
    """When ``love_number_sat`` already points at a ``.nc`` lookup
    file, ``LN_from_lookup`` must load it directly and must NOT call
    ``lookup_from_interior`` at all (that branch is a no-op ``pass``
    in the source; regenerating on an ``.nc`` path would be wasted
    Julia work at best, or silently overwrite a hand-provided table).
    """
    from proteus.orbit import obliqua as obliqua_mod

    def fail_if_called(dirs, config):
        raise AssertionError('lookup_from_interior must not be called for a .nc path')

    monkeypatch.setattr(obliqua_mod, 'lookup_from_interior', fail_if_called)

    nc_path = tmp_path / 'provided_lookup.nc'
    nmk_lookup, sigma_lookup, lnk_lookup = _default_lookup_table()
    _write_lookup_netcdf(nc_path, nmk_lookup, sigma_lookup, lnk_lookup)

    tides_o = Tides_t()
    _seed_planet_modes(tides_o, [(2, 2, 0)])
    cfg = _make_satellite_config(love_number_sat=str(nc_path))
    hf_row = {'axial_period_sat': 2 * np.pi / 1e-6, 'orbital_period_sat': 86400.0 * 27.3}

    obliqua_mod.LN_from_lookup(hf_row, dirs={}, tides_o=tides_o, config=cfg)

    storage = tides_o.get(primary='satellite', perturber='planet')
    assert storage.LNk[0] == pytest.approx(0.02 - 0.03j, rel=1e-9)


def test_ln_from_lookup_loads_an_unrecognized_extension_path_unchanged(monkeypatch, tmp_path):
    """When ``love_number_sat`` ends in neither ``.nc`` nor ``.json``,
    ``LN_from_lookup`` must fall through both branches unchanged and
    still pass the ORIGINAL path straight to ``add_from_file`` (not
    regenerate via ``lookup_from_interior``, and not raise) -- the same
    contract as the ``.nc`` case above, just reached via neither
    explicit branch.
    """
    from proteus.orbit import obliqua as obliqua_mod

    def fail_if_called(dirs, config):
        raise AssertionError('lookup_from_interior must not be called for this path')

    monkeypatch.setattr(obliqua_mod, 'lookup_from_interior', fail_if_called)

    # Real netCDF content behind an unrecognized extension: the fallthrough
    # must pass this exact path through to add_from_file unmodified.
    odd_path = tmp_path / 'provided_lookup.dat'
    nmk_lookup, sigma_lookup, lnk_lookup = _default_lookup_table()
    _write_lookup_netcdf(odd_path, nmk_lookup, sigma_lookup, lnk_lookup)

    tides_o = Tides_t()
    _seed_planet_modes(tides_o, [(2, 2, 0)])
    cfg = _make_satellite_config(love_number_sat=str(odd_path))
    hf_row = {'axial_period_sat': 2 * np.pi / 1e-6, 'orbital_period_sat': 86400.0 * 27.3}

    obliqua_mod.LN_from_lookup(hf_row, dirs={}, tides_o=tides_o, config=cfg)

    # Discrimination: the lookup entry must have actually been registered
    # (add_from_file really ran on the unchanged path) -- a broken
    # fallthrough that silently skipped loading entirely would still
    # leave this test looking like it "did nothing wrong" without this
    # check, since no exception would fire either way.
    lookup = tides_o.get(primary='satellite_dict', perturber='planet')
    assert lookup.nmk.shape[0] == len(sigma_lookup)

    storage = tides_o.get(primary='satellite', perturber='planet')
    assert storage.LNk[0] == pytest.approx(0.02 - 0.03j, rel=1e-9)


def test_ln_from_lookup_raises_when_path_unset_and_no_cache(tmp_path):
    """With no cached lookup table and no ``love_number_sat`` path,
    ``LN_from_lookup`` raises ``ValueError`` rather than silently
    returning an empty or default Love-number spectrum. Also pins
    that the status file is updated before the raise.
    """
    from proteus.orbit import obliqua as obliqua_mod

    tides_o = Tides_t()
    _seed_planet_modes(tides_o, [(2, 2, 0)])
    cfg = _make_satellite_config(love_number_sat=None)
    hf_row = {'axial_period_sat': 2 * np.pi / 1e-6, 'orbital_period_sat': 86400.0 * 27.3}

    with pytest.raises(ValueError, match=r'love_number_sat'):
        obliqua_mod.LN_from_lookup(
            hf_row, dirs={'output': str(tmp_path)}, tides_o=tides_o, config=cfg
        )
    assert (tmp_path / 'status').read_text().splitlines()[0] == '26'


# ---------------------------------------------------------------------------
# read_ncdf / read_ncdfs.
# ---------------------------------------------------------------------------


def test_read_ncdf_returns_all_variables_as_a_dict(tmp_path):
    """``read_ncdf`` returns every variable in the file as a dict
    entry, keyed by variable name, values matching exactly. Uses
    asymmetric non-repeating values so a column/key mixup is visible.
    """
    from proteus.orbit import obliqua as obliqua_mod

    nc_path = tmp_path / 'lookup.nc'
    nmk = [(2, 0, 1), (3, 1, 2)]
    sigma = [1e-6, 5e-6]
    lnk = [0.01 - 0.02j, 0.07 - 0.11j]
    _write_lookup_netcdf(nc_path, nmk, sigma, lnk)

    out = obliqua_mod.read_ncdf(str(nc_path))

    assert set(out.keys()) == {'n', 'm', 'k', 'sigma', 'LNk_real', 'LNk_imag'}
    np.testing.assert_array_equal(out['n'], [2, 3])
    np.testing.assert_array_equal(out['m'], [0, 1])
    np.testing.assert_array_equal(out['k'], [1, 2])
    np.testing.assert_allclose(out['sigma'], sigma, rtol=1e-12)
    np.testing.assert_allclose(out['LNk_real'], np.real(lnk), rtol=1e-12)
    np.testing.assert_allclose(out['LNk_imag'], np.imag(lnk), rtol=1e-12)


def test_read_ncdfs_orders_output_by_requested_times_not_filesystem_order(tmp_path):
    """``read_ncdfs`` returns files in the order given by ``times``,
    not filesystem/lexical-name order. ``times=[2, 10]`` is chosen so
    lexical filename order ('10_obliqua.nc' < '2_obliqua.nc', since
    '1' < '2') is the *opposite* of the requested numeric order: a
    regression that globbed and sorted filenames as strings instead
    of indexing by the given ``times`` list would return the t=10
    entry first and the t=2 entry second -- the reverse of what this
    test asserts.
    """
    from proteus.orbit import obliqua as obliqua_mod

    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    _write_lookup_netcdf(data_dir / '2_obliqua.nc', [(2, 0, 1)], [1e-6], [0.01 - 0.02j])
    _write_lookup_netcdf(data_dir / '10_obliqua.nc', [(2, 0, 1)], [1e-6], [0.09 - 0.09j])

    out = obliqua_mod.read_ncdfs(str(tmp_path), times=[2, 10])

    assert len(out) == 2
    np.testing.assert_allclose(out[0]['LNk_real'], [0.01], rtol=1e-12)  # t=2
    np.testing.assert_allclose(out[1]['LNk_real'], [0.09], rtol=1e-12)  # t=10


# ---------------------------------------------------------------------------
# setup_logging.
# ---------------------------------------------------------------------------


def test_setup_logging_calls_jl_with_joined_path_and_verbosity(monkeypatch, tmp_path):
    """``setup_logging`` calls ``jl.Obliqua.setup_logging`` with the
    joined ``dirs['output']``/``Obliqua_LOGFILE_NAME`` path and the
    verbosity value passed straight through. A non-default verbosity
    (2) discriminates a regression that hardcoded a default instead
    of forwarding the argument.
    """
    from proteus.orbit import obliqua as obliqua_mod

    fake_jl = MagicMock(name='jl')
    monkeypatch.setattr(obliqua_mod, 'jl', fake_jl)

    obliqua_mod.setup_logging(dirs={'output': str(tmp_path)}, verbosity=2)

    expected_path = os.path.join(str(tmp_path), obliqua_mod.Obliqua_LOGFILE_NAME)
    fake_jl.Obliqua.setup_logging.assert_called_once_with(expected_path, 2)


# ---------------------------------------------------------------------------
# sync_log_files.
# ---------------------------------------------------------------------------


def test_sync_log_files_returns_empty_list_when_obliqua_logfile_missing(tmp_path):
    """When the Obliqua logfile does not exist yet (e.g. before the
    first tidal-heating call of a run), ``sync_log_files`` catches the
    resulting ``OSError`` and returns an empty list rather than
    raising, and does not touch the destination PROTEUS logfile.
    """
    from proteus.orbit import obliqua as obliqua_mod

    proteus_log = tmp_path / 'proteus_00.log'
    proteus_log.write_text('pre-existing content\n')

    assert obliqua_mod.sync_log_files(str(tmp_path)) == []
    # Discrimination: the early OSError return must not partially
    # execute the copy (e.g. opening the destination in append mode
    # before the source read is attempted).
    assert proteus_log.read_text() == 'pre-existing content\n'


def test_sync_log_files_copies_cleaned_text_but_returns_uncleaned_first_line(tmp_path):
    """Pins the observed (not necessarily intended) contract: the
    on-disk PROTEUS logfile receives the first line with its leading
    NULL-character prefix stripped (any text before the first ``[``
    is dropped), but the list this function *returns* is the
    original, uncleaned lines -- see the module docstring's
    "Known testability gap" note. This test documents that mismatch
    rather than silently assuming the return value is safe to scan
    for failure markers.
    """
    from proteus.orbit import obliqua as obliqua_mod

    (tmp_path / 'proteus_00.log').write_text('')  # so GetCurrentLogfileIndex resolves to 0
    obliqua_log = tmp_path / obliqua_mod.Obliqua_LOGFILE_NAME
    raw_first_line = '\x00\x00[2024-01-01] line one\n'
    obliqua_log.write_text(raw_first_line + 'line two\n')

    out = obliqua_mod.sync_log_files(str(tmp_path))

    proteus_log_text = (tmp_path / 'proteus_00.log').read_text()
    assert proteus_log_text == '[2024-01-01] line one\nline two\n'
    # Obliqua's own logfile is cleared after the copy.
    assert obliqua_log.read_text() == ''
    # Pinned discrepancy: the returned lines still carry the raw,
    # uncleaned first line, not the cleaned text written above.
    assert out[0] == raw_first_line
    assert out[1] == 'line two\n'


def test_sync_log_files_copies_first_line_unchanged_when_no_bracket_present(tmp_path):
    """Edge case: if the first line contains no ``[`` at all, the
    NULL-stripping branch is not taken and the line is copied
    through unchanged (not truncated or dropped), and the return
    value matches the same unchanged text (unlike the NULL-prefixed
    case, there is no cleaning for the return value to omit).
    """
    from proteus.orbit import obliqua as obliqua_mod

    (tmp_path / 'proteus_00.log').write_text('')
    obliqua_log = tmp_path / obliqua_mod.Obliqua_LOGFILE_NAME
    obliqua_log.write_text('no bracket on this line\n')

    out = obliqua_mod.sync_log_files(str(tmp_path))

    assert (tmp_path / 'proteus_00.log').read_text() == 'no bracket on this line\n'
    assert out == ['no bracket on this line\n']
    # Obliqua's own logfile is cleared after the copy, same as the
    # bracket-present case.
    assert obliqua_log.read_text() == ''


def test_module_cfg_gives_fluid1d_relax_one_segment_and_keeps_segments_otherwise():
    """fluid1d-relax needs one fluid segment: the cfg dict gets infinite visc_lus/visc_sus.

    The segment models keep the configured hand-off viscosities, the Config itself is not
    changed, and the fluid1d-relax options (n_sub, loss criterion) reach Obliqua unchanged.
    """
    from proteus.orbit.obliqua import _obliqua_module_cfg

    cfg = _make_config('dummy', 'none')
    seg = _obliqua_module_cfg(cfg)
    assert seg['visc_lus'] == pytest.approx(5e5) and seg['visc_sus'] == pytest.approx(5e5)

    cfg.orbit.obliqua.module_fluid = 'fluid1d-relax'
    col = _obliqua_module_cfg(cfg)
    assert np.isposinf(col['visc_lus']) and np.isposinf(col['visc_sus'])
    # any finite mantle viscosity lies below the hand-off, so every layer is one fluid segment
    assert 1e30 < col['visc_lus']
    assert cfg.orbit.obliqua.visc_lus == pytest.approx(5e5)  # Config untouched
    assert col['fluid']['n_sub'] == 10
    assert col['fluid']['visc_fluid'] == pytest.approx(1e8)
    assert 'loss_tan' not in col['fluid']
    assert 'mu_reg' not in col['fluid'] and 'K_min' not in col['fluid']
    # sigma_R_inf is still derived as sigma_R_factor * sigma_R
    assert col['fluid']['sigma_R_inf'] == pytest.approx(0.5 * 1e-3)
    # a call that runs another fluid model (the 0-D lookup) keeps the configured hand-off
    lookup = _obliqua_module_cfg(cfg, module_fluid='fluid0d')
    assert lookup['visc_lus'] == pytest.approx(5e5) and lookup['visc_sus'] == pytest.approx(5e5)
    assert lookup['module_fluid'] == 'fluid1d-relax'  # the configured name is not rewritten


def _check_tidal_plot(fig):
    """Set the label size and check that labels and legends clear the data."""
    for ax in fig.axes:
        ax.tick_params(labelsize=10)
        for text in (ax.title, ax.xaxis.label, ax.yaxis.label, *ax.get_legend().get_texts()):
            text.set_fontsize(10)
    fig.canvas.draw()
    for ax in fig.axes:
        legend = ax.get_legend().get_window_extent()
        assert legend.y0 > 0 and legend.y1 < ax.xaxis.label.get_window_extent().y0
        boxes = [
            legend,
            *(text.get_window_extent() for text in (ax.xaxis.label, ax.yaxis.label, ax.title)),
        ]
        for line in ax.lines:
            points = line.get_transform().transform(line.get_xydata())
            assert not any(box.contains(x, y) for box in boxes for x, y in points)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_obliqua_heat_with_depth(validation_plot):
    """Integrate two Obliqua profiles against shell mass and check the uniform-volume limit."""
    from proteus.interior_energetics.resolved_mantle import tidal_power

    path = Path(__file__).parents[1] / 'validation/data/tidal_depth.csv'
    inner, outer, uniform, radial = np.loadtxt(path, delimiter=',', skiprows=1).T
    np.testing.assert_array_equal(inner[1:], outer[:-1])
    assert np.all(outer > inner)
    mass = 4500 * (4 * np.pi / 3) * (outer**3 - inner**3)
    # P_T_blk from the two Obliqua spectra (W), separate from the radial profiles.
    bulk = 2.0806271203676108e20
    radial_bulk = 1.3932850153825367e20
    np.testing.assert_allclose(uniform, bulk / mass.sum(), rtol=1e-10, atol=0)
    assert tidal_power(uniform, mass) == pytest.approx(bulk, rel=1e-10)
    assert tidal_power(radial, mass) == pytest.approx(radial_bulk, rel=1e-10)
    assert tidal_power(radial[::-1], mass) != pytest.approx(radial_bulk, rel=1e-10)

    def figure():
        """Compare specific power at shell centres, from surface to core."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        fig.subplots_adjust(bottom=0.36, left=0.17, right=0.96, top=0.95)
        depth = (outer[-1] - (outer + inner) / 2) / 1000
        ax.plot(depth, uniform * 1e6, 'o-', ms=4, label='solid0d')
        ax.plot(depth, radial * 1e6, 's-', ms=4, label='solid1d-relax')
        ax.set(xlabel='Depth (km)', ylabel='Specific power ($10^{-6}$ W/kg)', ylim=(0, None))
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False)
        _check_tidal_plot(fig)
        return fig

    validation_plot(figure, 'orbit_tidal_depth')


def _interval_heat(profiles, case, step, rows):
    """Integrate constant SPIDER shell rates or sampled Aragog phase power to get heat (J)."""
    from proteus.interior_energetics.resolved_mantle import tidal_power
    from proteus.utils.constants import secs_per_year

    heat = []
    for i, row in enumerate(rows):
        profile = profiles[f'{case}_{step}_{i}']
        start, end = row['start_yr'], row['end_yr']
        if case.startswith('spi'):
            rates, masses = profile  # W/kg and kg
            assert np.all(masses > 0)
            energy = tidal_power(rates, masses) * (end - start) * secs_per_year
        else:
            years, watts = profile
            np.testing.assert_allclose(years[[0, -1]], [start, end], rtol=0, atol=1e-10)
            assert np.all(np.diff(years) > 0)
            energy = np.trapezoid(watts, years) * secs_per_year
        heat.append(energy)
    return np.array(heat)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_obliqua_coupled_energy(validation_plot):
    """Compare the flux integral at the mantle top and applied heat with tidal work (J)."""
    from proteus.utils.constants import secs_per_year

    path = Path(__file__).parents[1] / 'validation/data/tidal_energy.csv'
    data = np.genfromtxt(path, delimiter=',', names=True, dtype=None, encoding='utf-8')
    with np.load(path.with_name('tidal_profiles.npz')) as archive:
        profiles = dict(archive)
    cases = {
        'spi_sp': 'SPIDER, star',
        'spi_ps': 'SPIDER, satellite',
        'ara_sp': 'Aragog, star',
        'ara_ps': 'Aragog, satellite',
    }
    assert len(data) == len(profiles) == 42
    assert set(data['case']) == set(cases)
    # Energies (J) by case, step size and channel (loss, flux integral, interior heat).
    totals = np.empty((len(cases), 2, 3))
    for i, case in enumerate(cases):
        for j, step in enumerate((4, 2)):
            rows = data[(data['case'] == case) & (data['step_yr'] == step)]
            start, end = rows['start_yr'], rows['end_yr']
            assert len(rows) == (16 if case.startswith('spi') else 12) // step
            np.testing.assert_array_equal(start[1:], end[:-1])
            np.testing.assert_allclose(end - start, step, rtol=0, atol=1e-10)
            if j == 0:
                span = (start[0], end[-1])
            else:
                np.testing.assert_allclose([start[0], end[-1]], span, rtol=0, atol=1e-10)
            flux = rows['flux_W_m2'] * rows['area_m2'] * (end - start) * secs_per_year
            heat = _interval_heat(profiles, case, step, rows)
            np.testing.assert_allclose(heat, rows['heat_J'], rtol=1e-12, atol=0)
            loss = rows['loss_J']
            assert np.all(loss > 0)
            for energy in (flux, heat):
                assert np.max(np.abs(energy / loss - 1)) < (0.01 if step == 4 else 0.005)
            totals[i, j] = loss.sum(), flux.sum(), heat.sum()
            # Omitting the last interval must exceed the full error allowance.
            assert abs(heat[:-1].sum() / totals[i, j, 0] - 1) > 0.01

    error = totals[:, :, 2] / totals[:, :, 0] - 1
    change = totals[:, 0] / totals[:, 1] - 1
    assert np.max(np.abs(change)) < 0.005

    def figure():
        """Show heat errors and the sensitivity of the energy integrals to step size."""
        import matplotlib.pyplot as plt

        fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4.7), sharey=True)
        fig.subplots_adjust(left=0.21, right=0.98, bottom=0.39, top=0.88, wspace=0.17)
        y = np.arange(len(cases))[::-1]
        a.plot(100 * error[:, 0], y + 0.09, 'o', label='4 yr')
        a.plot(100 * error[:, 1], y - 0.09, 's', label='2 yr')
        b.plot(100 * change[:, 0], y + 0.09, 'o', label='Mechanical loss')
        b.plot(100 * change[:, 2], y - 0.09, 's', label='Interior heat')
        a.set_yticks(y, list(cases.values()))
        a.set(title='(a) Heat relative to loss', xlabel='Heat / loss $-1$ (%)')
        b.set(title='(b) Step size', xlabel='4 yr result / 2 yr result $-1$ (%)')
        for ax in (a, b):
            ax.set_ylim(-0.4, 3.4)
            ax.margins(x=0.12)
            ax.set_xticks([0, 0.02, 0.04])
            ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.33), frameon=False)
        _check_tidal_plot(fig)
        return fig

    validation_plot(figure, 'orbit_tidal_energy')


def test_high_eccentricity_needs_both_orders_without_evection_padding(monkeypatch):
    """Use the current orbit even when there is no forecast."""
    from proteus.orbit import hansen
    from proteus.orbit.obliqua import _padded_obliqua_k_range

    monkeypatch.setattr(hansen, '_k_range_table', None)
    hansen.init_k_range_table(np.array([0.9, 0.95]))
    config = _make_config(module='aragog', perturber='satellite')
    config.orbit.planet_satellite_model = 'ps1d_evec'
    interior = types.SimpleNamespace(dt=1.0)
    tides = Tides_t(evection_zone_active=False)
    row = {'eccentricity_sat': 0.95, '_obliqua_prev_ecc': np.nan}
    assert _padded_obliqua_k_range(row, interior, tides, config) == (-1062, 1432)
    assert np.isnan(row['_obliqua_prev_ecc'])
    row['eccentricity_sat'] = np.nextafter(0.95, 1)
    with pytest.raises(hansen.HansenEccentricityError, match='Hansen limit 0.95'):
        _padded_obliqua_k_range(row, interior, tides, config)
    row['eccentricity_sat'] = 0.9
    assert _padded_obliqua_k_range(row, interior, tides, config) == ('none', 'none')
    config.orbit.planet_satellite_model = 'ps0d'
    row['eccentricity_sat'] = 0.95
    assert _padded_obliqua_k_range(row, interior, tides, config) == ('none', 'none')


def _run_synchronous_star_tide(monkeypatch, tmp_path, model, modes, sigma, response):
    """Return the mean and the stored Love numbers of ``run_obliqua`` for a faked response."""
    from proteus.orbit import obliqua

    _patch_identity_conversions(monkeypatch, obliqua)
    row = dict(
        Time=0.0,
        axial_period=86400.0,
        orbital_period=86400.0,
        eccentricity=0.1,
        semimajorax=3e9,
        M_star=2e30,
    )
    jl = _make_fake_jl(np.full(3, 1e-7), 1.0, modes, sigma, response)
    monkeypatch.setattr(obliqua, 'jl', jl)
    tides = Tides_t()
    mean = obliqua.run_obliqua(
        row,
        dirs={'output/data': str(tmp_path), 'output': str(tmp_path)},
        interior_o=_make_interior_t(3),
        tides_o=tides,
        config=_make_config(module='aragog', perturber='star', star_planet_model=model),
    )
    return mean, tides.get('planet', 'star').LNk


@pytest.mark.physics_invariant
@pytest.mark.parametrize('model', ['sp0d', 'sp1d'])
def test_solid_star_static_modes(monkeypatch, tmp_path, model):
    """The synchronous solid has no static dissipation, even at a spin resonance."""
    freq = 2 * np.pi / 86400.0
    # Mode, forcing frequency (rad/s), supplied and stored Love numbers.
    cases = [
        ((2, 0, 1), -freq, 0.36 + 0.005j, 0.36 + 0.005j),
        ((2, 2, 1), freq, 0.36 - 0.005j, 0.36 - 0.005j),
        ((2, 2, 3), -freq, 0.36 + 0.005j, 0.36 + 0.005j),
    ]
    if model == 'sp1d':
        missing = complex(np.nan, np.nan)
        cases += [
            ((1, 0, 0), 0.0, missing, 0j),
            ((2, 0, 0), 0.0, missing, 1.5 + 0j),
            ((2, 2, 2), -0.0, missing, 1.5 + 0j),
            ((3, 0, 0), 0.0, missing, 0.75 + 0j),
            ((3, 2, 2), 0.0, complex(np.inf, 0.1), 0.75 + 0j),
            ((4, 2, 2), 0.0, 0.8 + 0.1j, 0.8 + 0j),
            ((2, 2, 4), -1e-30, 0.25 + 0.02j, 0.25 + 0.02j),
        ]
    modes, sigma, response, expected = zip(*cases, strict=True)
    raw = np.array(response)
    raw.flags.writeable = False
    mean, stored = _run_synchronous_star_tide(monkeypatch, tmp_path, model, modes, sigma, raw)
    np.testing.assert_array_equal(stored, expected)
    assert mean == pytest.approx(-np.mean(np.abs(np.imag(expected))))


@pytest.mark.physics_invariant
def test_missing_response_at_nonzero_frequency_stays_missing(monkeypatch, tmp_path):
    """Only a static mode gets a placeholder; a failed tidal response stays visible."""
    missing = np.full(2, complex(np.nan, np.nan))
    mean, stored = _run_synchronous_star_tide(
        monkeypatch, tmp_path, 'sp1d', [(2, 0, 0), (2, 2, 1)], [0.0, 1e-30], missing
    )
    # numpy counts 1.5 + nan*j as nan, so compare the two parts on their own
    np.testing.assert_array_equal(stored.real, [1.5, np.nan])
    np.testing.assert_array_equal(stored.imag, [0.0, np.nan])
    assert np.isnan(mean)


@pytest.fixture
def _high_k_range_table(monkeypatch):
    """Build the harmonic ranges only at the grid nodes that the tests above 0.9 use."""
    from proteus.orbit import hansen

    monkeypatch.setattr(hansen, '_k_range_table', None)
    hansen.init_k_range_table(np.array([0.9, 0.92, 0.95]))


def _tidal_call(monkeypatch, folder, model, nmk=((2, 0, 1),), **orbit_state):
    """Prepare one Obliqua call for an orbit model and return its config, a runner and the tides."""
    from proteus.orbit import obliqua as obliqua_mod

    _patch_identity_conversions(monkeypatch, obliqua_mod)
    star = model == 'sp1d'
    config = _make_config('dummy', 'star' if star else 'satellite', model if star else None)
    config.orbit.planet_satellite_model = None if star else model
    row = dict(
        Time=10.0,
        axial_period=8.64e4,
        orbital_period=2.8e6,
        semimajorax=3.0e10,
        M_star=2.0e30,
        orbital_period_sat=2.4e6,
        semimajorax_sat=3.8e8,
        M_sat=7.3e22,
    )
    row.update(orbit_state)
    fake = _make_fake_jl(
        np.array([0.0, 5e-7]), 1.0, list(nmk), [1e-6] * len(nmk), [0.01 - 0.02j] * len(nmk)
    )
    monkeypatch.setattr(obliqua_mod, 'jl', fake)
    tides = Tides_t()
    dirs = {'output/data': str(folder), 'output': str(folder)}

    def run():
        """Return the harmonic limits that Obliqua received."""
        obliqua_mod.run_obliqua(row, dirs, _make_interior_t(3), tides, config)
        options = fake.Obliqua.run_tides.call_args[0][-1]['orbit']['obliqua']
        return options['s_min'], options['s_max']

    return config, run, tides


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'eccentricity,expected',
    [
        (0.9, ('none', 'none')),
        (np.nextafter(0.9, 1), (-485, 664)),
        (0.92, (-485, 664)),
        (0.95, (-1062, 1432)),
        # The orbit step reports an orbit outside the grid, not the tidal call.
        (np.nextafter(0.95, 1), ('none', 'none')),
    ],
)
def test_star_orbit_requests_the_harmonics_of_the_orbit_step(
    monkeypatch, tmp_path, _high_k_range_table, eccentricity, expected
):
    """Above 0.9 each sp1d call asks Obliqua for all harmonics that the orbit step sums."""
    config, run, _ = _tidal_call(
        monkeypatch, tmp_path, 'sp1d', eccentricity=eccentricity, eccentricity_sat=0.0
    )
    assert run() == expected
    # Without a harmonic sum the star orbit keeps the range of Obliqua.
    for other in (None, 'sp0d'):
        config.orbit.star_planet_model = other
        assert run() == ('none', 'none')


@pytest.mark.physics_invariant
def test_star_bounds_of_the_user_only_widen_the_range(_high_k_range_table):
    """No integer bound removes a required harmonic, and none changes below the threshold."""
    pytest.importorskip('hypothesis')
    from hypothesis import example, given, settings
    from hypothesis import strategies as st

    from proteus.orbit.hansen import kmin_kmax_for_e
    from proteus.orbit.obliqua import _star_k_range

    config = _make_config('dummy', 'star', 'sp1d')
    options = config.orbit.obliqua
    bound = st.one_of(st.just('none'), st.integers(-3000, 3000))
    either_side = st.one_of(st.floats(0.0, 0.9), st.floats(0.9, 0.95, exclude_min=True))

    @settings(max_examples=60, deadline=None)
    @example(0.92, 0, 0)
    @example(0.92, -3000, 3000)
    @given(either_side, bound, bound)
    def check(eccentricity, low, high):
        """Compare the request with the table and with the bounds of the user."""
        options.k_min, options.k_max = low, high
        requested = _star_k_range({'eccentricity': eccentricity}, config)
        assert (options.k_min, options.k_max) == (low, high)
        if eccentricity <= 0.9:
            assert requested == (low, high)
            return
        need = kmin_kmax_for_e(eccentricity)
        assert requested[0] == (need[0] if low == 'none' else min(low, need[0]))
        assert requested[1] == (need[1] if high == 'none' else max(high, need[1]))
        assert all(type(k) is int for k in requested)

    check()


@pytest.mark.parametrize(
    'bounds,expected',
    [
        ((0, 0), (-485, 664)),
        ((-3000, 3000), (-3000, 3000)),
        ((-3000, 'none'), (-3000, 664)),
    ],
)
def test_integer_bounds_only_widen_a_star_call(
    monkeypatch, tmp_path, _high_k_range_table, bounds, expected
):
    """Above 0.9 Obliqua receives the wider of the configured and the required range."""
    config, run, _ = _tidal_call(
        monkeypatch, tmp_path, 'sp1d', eccentricity=0.92, eccentricity_sat=0.95
    )
    options = config.orbit.obliqua
    options.k_min, options.k_max = bounds
    assert run() == expected
    assert (options.k_min, options.k_max) == bounds


@pytest.mark.parametrize('model', ['sp1d', 'ps1d', 'ps1d_evec'])
@pytest.mark.parametrize('eccentricity', [0.0, 0.42, 0.9])
@pytest.mark.parametrize('bounds', [('none', 'none'), (-7, 'none'), (-20, 35)])
def test_orbits_through_090_keep_the_configured_range(
    monkeypatch, tmp_path, model, eccentricity, bounds
):
    """Through 0.9 every orbit model passes the bounds of the config to Obliqua unchanged.

    The other orbit has a high eccentricity, so a mixed-up field changes the request.
    The harmonic table must stay unused: its construction alone takes seconds.
    """
    from proteus.orbit import hansen

    def unexpected(*args, **kwargs):
        """Fail if a call through 0.9 needs the table."""
        raise AssertionError('the harmonic table was read')

    monkeypatch.setattr(hansen, '_k_range_table', None)
    monkeypatch.setattr(hansen, 'init_k_range_table', unexpected)
    star = model == 'sp1d'
    config, run, tides = _tidal_call(
        monkeypatch,
        tmp_path,
        model,
        eccentricity=eccentricity if star else 0.95,
        eccentricity_sat=0.95 if star else eccentricity,
    )
    config.orbit.obliqua.k_min, config.orbit.obliqua.k_max = bounds
    assert run() == bounds
    assert tides.get('planet', 'star' if star else 'satellite').nmk.tolist() == [[2, 0, 1]]


def test_short_star_spectrum_gives_one_warning(
    monkeypatch, tmp_path, caplog, _high_k_range_table
):
    """A response without 1 requested harmonic is stored, and the log says so 1 time."""
    modes = [(2, 0, k) for k in range(665)] + [(2, 2, k) for k in range(-485, 665)]
    modes.remove((2, 2, -300))
    _, run, tides = _tidal_call(
        monkeypatch, tmp_path, 'sp1d', modes, eccentricity=0.92, eccentricity_sat=0.0
    )
    run()
    # Order 2 needs k = -258 to 664 at this eccentricity, so the spectrum is complete.
    assert not caplog.messages and not tides.short_response_warned
    modes.remove((2, 2, -121))
    _, run, tides = _tidal_call(
        monkeypatch, tmp_path, 'sp1d', modes, eccentricity=0.92, eccentricity_sat=0.0
    )
    run()
    run()
    assert len(caplog.messages) == 1
    text = caplog.messages[0]
    assert '0.92' in text and '-485' in text and '664' in text and str(len(modes)) in text
    np.testing.assert_array_equal(tides.get('planet', 'star').nmk, modes)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_star_range_holds_the_power_of_a_constant_time_lag(monkeypatch, validation_plot):
    """The request holds the harmonics of the step and all but a millionth of the tidal power.

    Correia & Laskar (2010), Eqs. 39, 41, 42, 46 and 48 with the energy balance of their
    Sect. 3.2.3, give the power of a planet with a constant time lag without a sum over
    harmonics: K n**2 (f3 - 2 f2 w + f1 w**2) for the spin w in units of the mean motion n.
    The range that Obliqua selects by itself fails both conditions at every eccentricity.
    """
    from pathlib import Path

    from proteus.orbit import hansen
    from proteus.orbit.obliqua import _star_k_range

    path = Path(__file__).parents[1] / 'validation/data/obliqua_harmonics/limits.csv'
    data = np.loadtxt(path, delimiter=',', skiprows=5)
    zonal, sectoral = (data[data[:, 1] == m] for m in (0, 2))
    e = zonal[:, 0]
    assert np.array_equal(e, sectoral[:, 0])
    assert e.min() > 0.9 and e.max() == hansen.HANSEN_LIMIT
    monkeypatch.setattr(hansen, '_k_range_table', None)
    hansen.init_k_range_table(hansen._FULL_GRID[hansen._FULL_GRID >= 0.9])
    config = _make_config('aragog', 'star', 'sp1d')
    requested = np.array([_star_k_range({'eccentricity': x}, config) for x in e])
    assert (requested[:, 0] < sectoral[:, 2]).all()
    assert (requested[:, 1] > np.maximum(zonal[:, 3], sectoral[:, 3])).all()

    share = {}
    for i, x in enumerate(e):
        q = 1 - x**2
        f1 = (1 + 3 * x**2 + 3 / 8 * x**4) / q**4.5
        f2 = (1 + 15 / 2 * x**2 + 45 / 8 * x**4 + 5 / 16 * x**6) / q**6
        f3 = (1 + 31 / 2 * x**2 + 255 / 8 * x**4 + 185 / 16 * x**6 + 25 / 64 * x**8) / q**7.5
        k0, x0 = hansen._resolved_spectrum(-3, 0, x)
        k2, x2 = hansen._resolved_spectrum(-3, 2, x)
        # Highest index of order 0, then the lowest and the highest index of order 2
        ranges = {
            'PROTEUS': (requested[i, 1], *requested[i]),
            'Obliqua': (zonal[i, 3], *sectoral[i, 2:]),
        }
        for name, (top, low, high) in ranges.items():
            nmk = [(2, 0, k) for k in range(int(top) + 1)]
            nmk += [(2, 2, k) for k in range(int(low), int(high) + 1)]
            held = hansen.response_covers(x, np.array(nmk), [0, 2])
            assert held is (name == 'PROTEUS')
        for spin, w in (('synchronous', 1.0), ('equilibrium', f2 / f1)):
            order0, order2 = (k0 * x0) ** 2 / 12, ((2 * w - k2) * x2) ** 2 / 4
            power = f3 - 2 * f2 * w + f1 * w**2
            assert order0.sum() + order2.sum() == pytest.approx(power, rel=1e-13)
            for name, (top, low, high) in ranges.items():
                left = order0[abs(k0) > top].sum() + order2[(k2 < low) | (k2 > high)].sum()
                share.setdefault((name, spin), []).append(left / power)
    for (name, spin), values in share.items():
        if name == 'PROTEUS':
            assert max(values) < 1e-6
        else:
            assert 1e-6 < min(values) and max(values) < 1e-4

    def chart(ylabel, scale, lines):
        """Return a figure factory for lines over the eccentricity."""

        def figure():
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(8, 5.5), layout='constrained')
            for label, values, style in lines:
                ax.plot(e[::5], values[::5], style, label=label)
            ax.set(xlabel='Eccentricity', ylabel=ylabel, yscale=scale)
            ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=2)
            fig.canvas.draw()
            box, legend = ax.get_window_extent(), ax.get_legend().get_window_extent()
            assert legend.y0 > box.y1 and box.x0 < legend.x0 < legend.x1 < box.x1
            return fig

        return figure

    limits = [
        (['PROTEUS, both orders', None], requested, 'C0-'),
        (['Obliqua, order 2', None], sectoral[:, 2:], 'C1-'),
        (['Obliqua, order 0', None], zonal[:, 2:], 'C1:'),
    ]
    validation_plot(
        chart('Lowest and highest harmonic index k', 'linear', limits),
        'orbit_obliqua_star_limits',
    )
    styles = {'PROTEUS': 'C0', 'Obliqua': 'C1', 'synchronous': '-', 'equilibrium': ':'}
    shares = [
        (f'{name}, {spin}', values, styles[name] + styles[spin])
        for (name, spin), values in share.items()
    ]
    shares.append(('Limit of the test', np.full(len(e), 1e-6), 'C2--'))
    validation_plot(
        chart('Share of tidal power left out', 'log', shares), 'orbit_obliqua_star_harmonics'
    )
