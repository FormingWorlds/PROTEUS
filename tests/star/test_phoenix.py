"""Unit tests for ``src/proteus/star/phoenix.py``.

- ``phoenix_params``: Teff, radius and log g from a stellar track or the config, and the mass
  guard. It is no solver, so the tests pin closed-form log g values.
- ``PhoenixGrid`` and ``ln_planck_ratio``: interpolation of toy files (``conftest.py``) whose
  value is known at every Teff and log g, the bins, and the light outside the grid.

See also:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

pytest.importorskip('hypothesis')
from hypothesis import given  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.observe.common import planck_lambda  # noqa: E402
from proteus.star.phoenix import (  # noqa: E402
    WL_BINS,
    WL_MID,
    PhoenixGrid,
    ln_planck_ratio,
    phoenix_params,
)
from tests.star.conftest import toy_surface  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _build_handler_with_track(
    *,
    Teff_override=None,
    radius_override=None,
    logg_override=None,
    tracks='spada',
    Mstar=1.0,
    FeH=0.0,
    alpha=0.0,
):
    """Build a MagicMock Proteus handler shaped like the live config tree."""
    handler = MagicMock()
    handler.config.star.mass = Mstar
    handler.config.star.mors.age_now = 4.567
    handler.config.star.mors.phoenix_FeH = FeH
    handler.config.star.mors.phoenix_alpha = alpha
    handler.config.star.mors.phoenix_Teff = Teff_override
    handler.config.star.mors.phoenix_radius = radius_override
    handler.config.star.mors.phoenix_log_g = logg_override
    handler.config.star.mors.tracks = tracks
    return handler


def test_phoenix_params_pulls_teff_and_radius_from_spada_track():
    """When config overrides are None and tracks='spada', phoenix_params
    must call ``Value(age_Myr, 'Teff')`` and ``Value(age_Myr, 'Rstar')``.

    Discriminating: a regression that swapped the keys, used the
    baraffe entry points, or called Value with the age in Gyr instead
    of Myr would land on different numbers. Pin Teff/radius to the
    mocked Value return and assert age_Myr was passed in the call.
    """
    handler = _build_handler_with_track(tracks='spada')

    track = MagicMock()
    track.Value.side_effect = lambda age_Myr, key: {'Teff': 5778.0, 'Rstar': 1.0}[key]
    params = phoenix_params(handler, stellar_track=track, age_yr=4.567e9)

    assert params['Teff'] == pytest.approx(5778.0, rel=1e-12)
    assert params['radius'] == pytest.approx(1.0, rel=1e-12)
    # Age conversion check: 4.567 Gyr -> 4567 Myr. The Value calls
    # must receive age_Myr (~4567), not age_Gyr (~4.6) or age_yr (~5e9).
    age_call_args = [call.args[0] for call in track.Value.call_args_list]
    assert all(abs(a - 4567.0) < 1.0 for a in age_call_args)
    # Discrimination guard: a regression to age_yr would land at 4.567e9.
    assert all(a < 1.0e6 for a in age_call_args)


def test_phoenix_params_pulls_from_baraffe_track_when_tracks_is_baraffe():
    """The baraffe branch (lines 84-85, 93-94) calls different methods
    on the track object: ``BaraffeStellarTeff(age_yr)`` and
    ``BaraffeStellarRadius(age_yr)``.

    Discriminating: assert these two methods were called and the
    spada ``Value`` was not. A regression that fell through to spada
    would leave the Baraffe methods uncalled and the spada ``Value``
    method called.
    """
    handler = _build_handler_with_track(tracks='baraffe', Mstar=0.5)

    track = MagicMock()
    track.BaraffeStellarTeff.return_value = 3500.0
    track.BaraffeStellarRadius.return_value = 0.4
    params = phoenix_params(handler, stellar_track=track, age_yr=1.0e9)

    assert params['Teff'] == pytest.approx(3500.0, rel=1e-12)
    assert params['radius'] == pytest.approx(0.4, rel=1e-12)
    # Branch dispatch: Baraffe entry points were called, spada was not.
    track.BaraffeStellarTeff.assert_called_once_with(1.0e9)
    track.BaraffeStellarRadius.assert_called_once_with(1.0e9)
    assert track.Value.call_count == 0


@pytest.mark.physics_invariant
def test_phoenix_params_computes_logg_from_mass_and_radius():
    """When logg is None and mass + radius are known, phoenix_params
    computes log g from g = G * M / R**2 (in cgs).

    Discriminating: pin log g for Solar parameters. The closed form
    is log10(G * M_sun / R_sun**2 * 100). A regression that forgot
    the *100 SI->cgs conversion would land at ~2.44 (m/s**2 in log)
    instead of ~4.44 (cm/s**2 in log), separated by exactly 2 dex.
    """
    from proteus.utils.constants import M_sun, R_sun, const_G

    handler = _build_handler_with_track(
        tracks='spada',
        Mstar=1.0,
        Teff_override=5778.0,
        radius_override=1.0,
    )
    params = phoenix_params(handler, stellar_track=None, age_yr=4.567e9)
    expected_g_cgs = const_G * M_sun / (R_sun**2) * 100.0
    expected_logg = float(np.log10(expected_g_cgs))
    assert params['logg'] == pytest.approx(expected_logg, rel=1e-12)
    # Order-of-magnitude guard. Solar log g is ~4.44 in cgs. A units
    # bug putting g in m/s^2 would land at ~2.44; pin within 0.5 dex
    # of the correct value to discriminate the 2-dex error.
    assert abs(params['logg'] - 4.44) < 0.5


@pytest.mark.physics_invariant
def test_phoenix_params_rejects_mass_outside_track_range():
    """phoenix_params must raise ValueError when stellar mass is
    outside the allowed range for the chosen track type.

    Edge: spada tracks span 0.10 - 1.25 M_sun. A 2.0 M_sun star
    must fail validation.

    Discriminating: the same star with its own log g needs no mass and passes.
    """
    handler = _build_handler_with_track(
        tracks='spada',
        Mstar=2.0,
        radius_override=2.0,  # provided so logg branch runs
    )
    with pytest.raises(ValueError, match='outside of'):
        phoenix_params(handler)
    handler.config.star.mors.phoenix_log_g = 4.2
    params = phoenix_params(handler)
    assert (params['radius'], params['logg']) == (pytest.approx(2.0), pytest.approx(4.2))


def test_phoenix_params_respects_explicit_config_overrides():
    """When all of phoenix_Teff, phoenix_radius, phoenix_log_g are
    set in the config, the resolver returns them verbatim and does
    not consult the stellar track.

    Edge: ensures the config-override path short-circuits the
    track-driven calculation.
    """
    handler = _build_handler_with_track(
        Teff_override=4200.0,
        radius_override=0.7,
        logg_override=4.65,
    )
    track = MagicMock()  # would raise if consulted with unmocked .Value
    params = phoenix_params(handler, stellar_track=track, age_yr=1.0e9)
    assert params['Teff'] == pytest.approx(4200.0, rel=1e-12)
    assert params['radius'] == pytest.approx(0.7, rel=1e-12)
    assert params['logg'] == pytest.approx(4.65, rel=1e-12)
    # Discrimination: the track was passed in but should NOT have
    # been queried for Teff or radius.
    assert track.Value.call_count == 0
    assert track.BaraffeStellarTeff.call_count == 0


# ---------------------------------------------------------------------------
# PHOENIX grid
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
def test_the_spectrum_at_a_grid_point_is_the_file_and_between_them_ln_flux_is_linear(grid):
    """At a grid point the grid returns the file; at a quarter of the way in Teff and a tenth in
    log g it returns the weighted mean of ln(flux) of the 4 files, not that of the flux."""
    wl, fl = grid.spectrum(5000.0, 4.5)
    np.testing.assert_allclose(fl, toy_surface(wl, 5000.0, 4.5), rtol=1e-7)
    corners = [
        (0.75 * 0.9, 5000.0, 4.0),
        (0.25 * 0.9, 5100.0, 4.0),
        (0.75 * 0.1, 5000.0, 4.5),
        (0.25 * 0.1, 5100.0, 4.5),
    ]
    _, fl = grid.spectrum(5025.0, 4.05)
    mean = np.exp(sum(w * np.log(toy_surface(wl, t, g)) for w, t, g in corners))
    np.testing.assert_allclose(fl, mean, rtol=1e-7)
    linear = sum(w * toy_surface(wl, t, g) for w, t, g in corners)
    assert np.abs(fl / linear - 1).max() > 2e-5


@pytest.mark.physics_invariant
def test_the_bins_hold_the_mean_flux_between_their_edges(grid):
    """ln_bins is ln of the mean flux in each bin, which keeps the light of the file: the bins
    add up to the light between the outer edges."""
    wl = np.geomspace(WL_BINS[0], WL_BINS[-1], 40001)
    light = np.trapezoid(toy_surface(wl, 5000.0, 4.5), wl)
    bins = np.exp(grid.ln_bins(5000.0, 4.5))
    assert (bins * np.diff(WL_BINS)).sum() == pytest.approx(light, rel=1e-5)
    np.testing.assert_allclose(bins, toy_surface(WL_MID, 5000.0, 4.5), rtol=5e-3)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('teff, edge', [(1200.0, 2300.0), (15000.0, 12000.0)])
def test_outside_the_grid_the_edge_changes_as_a_black_body(grid, teff, edge):
    """Below 2300 K and above 12000 K the spectrum is that of the edge times the ratio of two
    black bodies, and it has no jump at the edge."""
    wl, fl = grid.spectrum(teff, 5.5)
    ratio = planck_lambda(wl, teff) / planck_lambda(wl, edge)
    np.testing.assert_allclose(fl, toy_surface(wl, edge, 5.5) * ratio, rtol=1e-6)
    outside = grid.ln_bins(edge + 1e-6 * (teff - edge), 5.5)
    np.testing.assert_allclose(outside, grid.ln_bins(edge, 5.5), atol=1e-3)


@pytest.mark.physics_invariant
def test_a_star_of_1_myr_gets_the_spectrum_of_its_own_low_gravity(grid):
    """At log g 3.2, as for a star of 0.2 solar masses at 1 Myr, ln(flux) is between the files at
    3.0 and 3.5, not the file at 3.5."""
    wl, fl = grid.spectrum(2300.0, 3.2)
    low, high = (toy_surface(wl, 2300.0, logg) for logg in (3.0, 3.5))
    np.testing.assert_allclose(fl, low**0.6 * high**0.4, rtol=2e-7)
    assert np.abs(fl / high - 1).max() > 1e-2


def test_a_missing_file_of_the_grid_names_the_way_to_repair_it(phoenix_files):
    """A folder that holds only a part of the grid stops the run at the first missing file, with
    the command that fetches the grid again."""
    grid = PhoenixGrid(phoenix_files(teffs=(5700,), loggs=(4.5,)), 0.0, 0.0)
    assert grid.spectrum(5700.0, 4.5)[1].min() > 0
    with pytest.raises(FileNotFoundError, match='LTE_T05800.*proteus get phoenix --feh'):
        grid.spectrum(5750.0, 4.5)


def test_the_grid_reads_each_file_once(phoenix_files):
    """A run asks for the light of its star at many steps, so the grid keeps a file it has read:
    the same spectrum comes back after the file is gone, and a new file is still an error."""
    folder = phoenix_files(teffs=(5700,), loggs=(4.5,))
    grid = PhoenixGrid(folder, 0.0, 0.0)
    first = grid.ln_bins(5700.0, 4.5)
    for path in folder.iterdir():
        path.unlink()
    np.testing.assert_array_equal(grid.ln_bins(5700.0, 4.5), first)
    with pytest.raises(FileNotFoundError, match='LTE_T05800'):
        grid.ln_bins(5800.0, 4.5)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('logg, edge', [(2.0, 3.0), (7.5, 6.0)])
def test_a_log_g_outside_the_grid_takes_the_edge(grid, logg, edge):
    """A star larger or smaller than the grid covers gets the spectrum at log g 3 or 6."""
    np.testing.assert_array_equal(grid.ln_bins(2350.0, logg), grid.ln_bins(2350.0, edge))
    assert np.isfinite(grid.ln_bins(2350.0, logg)).all()


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'teff, logg', [(0.0, 4.5), (-5800.0, 4.5), (np.nan, 4.5), (np.inf, 4.5), (5800.0, np.nan)]
)
def test_a_star_without_a_valid_teff_or_log_g_is_refused(
    phoenix_files, monkeypatch, teff, logg
):
    """A Teff that is zero, negative or not finite, or a log g that is not finite, stops the run
    before any file is read."""
    grid = PhoenixGrid(phoenix_files(loggs=(4.5,)), 0.0, 0.0)
    assert grid.spectrum(5800.0, 4.5)[1].min() > 0
    monkeypatch.setattr(grid, '_read', lambda *_: pytest.fail('a file was read'))
    with pytest.raises(ValueError, match='Teff above 0'):
        grid.spectrum(teff, logg)


@pytest.mark.physics_invariant
@given(
    wl=st.floats(0.5, 1e6),
    teff=st.floats(1000.0, 15000.0),
    ref=st.floats(1000.0, 15000.0),
)
def test_the_ratio_of_two_black_bodies_is_finite_and_exact(wl, teff, ref):
    """ln of the ratio of two black bodies is finite from 0.5 nm to 1 mm, where the black body
    itself is below the smallest number, 0 for one Teff, and equal to the direct ratio where that
    exists. A hotter star is brighter at every wavelength."""
    ln_ratio = ln_planck_ratio(wl, teff, ref)
    assert np.isfinite(ln_ratio) and ln_ratio * (teff - ref) >= 0
    assert ln_planck_ratio(wl, ref, ref) == 0
    if wl * min(teff, ref) > 1.4388e7 / 500:
        direct = np.log(planck_lambda(wl, teff) / planck_lambda(wl, ref))
        assert ln_ratio == pytest.approx(direct, rel=1e-9, abs=1e-9)
