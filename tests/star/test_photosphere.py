"""Unit tests for ``src/proteus/star/photosphere.py`` and the PHOENIX grid it reads.

The spectra are toy files (``conftest.py``) whose value at every Teff and log g is known, and the
track is a toy star that warms and contracts. Invariants: the light of the spectrum is the
bolometric flux of the track; flux finite and not negative; one wavelength grid at all ages, up
to 1 mm; the shape today is that of the given spectrum; a black body above 2.5 um. The tests with
real spectra and tracks are in ``test_slow_photosphere_validation.py``.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

pytest.importorskip('hypothesis')
from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.observe.common import planck_lambda  # noqa: E402
from proteus.star.phoenix import (  # noqa: E402
    WL_BINS,
    WL_MID,
    PhoenixGrid,
    ln_planck_ratio,
    log_g,
)
from proteus.star.photosphere import StarLight  # noqa: E402
from tests.star.conftest import ToyTrack, toy_surface  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

NOW = 1.0e9  # age today of the toy star [yr]
ALL_TEFF = tuple(range(3700, 5901, 100))


@pytest.fixture
def grid(phoenix_files):
    """Toy PHOENIX grid for every age of the toy star, plus the cool and the hot edge."""
    phoenix_files(teffs=(2300, 2400), loggs=(3.5, 4.0, 5.5, 6.0))
    phoenix_files(teffs=(11800, 12000), loggs=(3.5, 4.0, 5.5, 6.0))
    return PhoenixGrid(phoenix_files(teffs=ALL_TEFF, loggs=(4.0, 4.5)), 0.0, 0.0)


def _today(grid, n_short=60):
    """Spectrum today at 1 au of the toy star, with a flat part from 1 to 300 nm."""
    teff, radius, _ = ToyTrack.at(NOW)
    wl, fl = grid.spectrum(teff, log_g(1.0, radius))
    fl = fl * (radius * 6.957e8 / 1.495978707e11) ** 2
    short = np.geomspace(1.0, 299.0, n_short)
    return np.append(short, wl), np.append(np.full(n_short, 1e-3 * fl[0]), fl)


def _light(grid, tracks='spada', **kwargs):
    """Light of the toy star."""
    return StarLight(ToyTrack(), tracks, 1.0, NOW, grid, *_today(grid), **kwargs)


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


@pytest.mark.parametrize('logg, edge', [(2.0, 3.5), (7.5, 6.0)])
def test_a_log_g_outside_the_grid_takes_the_edge(grid, logg, edge):
    """A star larger or smaller than the grid covers gets the spectrum at log g 3.5 or 6."""
    np.testing.assert_array_equal(grid.ln_bins(2350.0, logg), grid.ln_bins(2350.0, edge))
    assert np.isfinite(grid.ln_bins(2350.0, logg)).all()


@pytest.mark.parametrize(
    'teff, logg', [(0.0, 4.5), (-5800.0, 4.5), (np.nan, 4.5), (np.inf, 4.5), (5800.0, np.nan)]
)
def test_a_star_without_a_valid_teff_or_log_g_is_refused(grid, teff, logg):
    """A Teff that is zero, negative or not finite, or a log g that is not finite, stops the run
    before any file is read."""
    with pytest.raises(ValueError, match='Teff above 0'):
        grid.spectrum(teff, logg)
    assert grid._files == {}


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


# ---------------------------------------------------------------------------
# Light of the star
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
@settings(
    max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(log_age=st.floats(6.0, 10.0), tracks=st.sampled_from(['spada', 'baraffe']))
def test_at_every_age_the_light_is_that_of_the_track(grid, log_age, tracks):
    """At any age from 1 Myr to 10 Gyr the integral of the spectrum is the bolometric flux of the
    track at 1 au within 1e-6, the flux is finite and not negative, and the wavelengths are the
    same at each age, increase and reach 1 mm."""
    light = _light(grid, tracks)
    wl, fl = light.spectrum(10**log_age)
    expected = ToyTrack.at(10**log_age)[2] / (4 * np.pi * 1.495978707e13**2)
    assert np.trapezoid(fl, wl) == pytest.approx(expected, rel=1e-6)
    assert np.isfinite(fl).all() and fl.min() >= 0
    assert (np.diff(wl) > 0).all() and wl[-1] == pytest.approx(1e6, rel=1e-12)
    np.testing.assert_array_equal(wl, light.spectrum(NOW)[0])


@pytest.mark.physics_invariant
def test_today_the_spectrum_keeps_its_shape(grid):
    """At `age_now` every wavelength has the same factor on the given spectrum, within 1e-12."""
    light = _light(grid)
    wl, fl = light.spectrum(NOW)
    own = wl <= light.wl_black_body
    given_wl, given_fl = _today(grid)
    np.testing.assert_array_equal(wl[own], given_wl)
    factor = fl[own] / given_fl
    np.testing.assert_allclose(factor, factor[0], rtol=1e-12)
    assert factor[0] == pytest.approx(1.0, abs=0.1)  # the toy star has the light of its track


@pytest.mark.physics_invariant
@pytest.mark.parametrize('tracks', ['spada', 'baraffe'])
def test_the_change_of_each_part_of_the_spectrum(grid, tracks):
    """From 1 Gyr back to 10 Myr, before the scaling to L: X-ray, EUV1 and EUV2 follow their own
    light of a 'spada' track and all light of a 'baraffe' track, 92 to 300 nm follows all light,
    300 nm to 2.5 um the ratio of the two surface spectra times the ratio of the areas, and above
    2.5 um the ratio of two black bodies that starts where the PHOENIX ratio ends."""
    light = _light(grid, tracks)
    age, wl = 1e7, light.wl
    ratio = light.change(light.state(age))
    track = ToyTrack()
    names = ['Lx', 'Leuv1', 'Leuv2', 'Lbol'] if tracks == 'spada' else ['Lbol'] * 4
    expected = [track.Value(age / 1e6, n) / track.Value(NOW / 1e6, n) for n in names]
    for lo, hi, factor in zip((0, 12.5, 32, 92), (12.5, 32, 92, 300), expected):
        part = (wl >= lo) & (wl < hi)
        assert part.sum() > 5
        np.testing.assert_allclose(ratio[part], factor, rtol=1e-12)
    if tracks == 'spada':
        assert min(expected[0], expected[1]) > 1.5 * expected[3]  # the bands do differ

    (teff, radius, _), (teff0, radius0, _) = track.at(age), track.at(NOW)
    part = (wl > 310) & (wl < 2480)
    surface = grid.spectrum(teff, log_g(1.0, radius))[1]
    surface0 = grid.spectrum(teff0, log_g(1.0, radius0))[1]
    phoenix = (wl >= 300) & (wl <= light.wl_black_body)
    direct = np.interp(wl[part], wl[phoenix], surface / surface0) * (radius / radius0) ** 2
    np.testing.assert_allclose(ratio[part], direct, rtol=2e-3)

    far = wl > 2500
    black = planck_lambda(wl[far], teff) / planck_lambda(wl[far], teff0)
    slope = ratio[far] / black
    np.testing.assert_allclose(slope, slope[0], rtol=1e-10)
    assert ratio[far][0] == pytest.approx(ratio[~far][-1], rel=5e-3)


@pytest.mark.physics_invariant
def test_the_black_body_joins_the_level_of_the_spectrum(grid):
    """Above the end of the given spectrum the light today is a black body of the Teff of the
    star, at the median level of the last 6 % in wavelength, so 1 noisy last point does not set
    the level."""
    wl, fl = _today(grid)
    fl[-1] *= 0.5
    light = StarLight(ToyTrack(), 'spada', 1.0, NOW, grid, wl, fl)
    far = light.wl > light.wl_black_body
    assert light.wl_black_body == wl[-1] and far.sum() > 300
    level = light.fl_now[far] / planck_lambda(light.wl[far], ToyTrack.at(NOW)[0])
    np.testing.assert_allclose(level, level[0], rtol=1e-12)
    window = wl > wl[-1] / 1.06
    median = np.median(fl[window] / planck_lambda(wl[window], ToyTrack.at(NOW)[0]))
    assert level[0] == pytest.approx(median, rel=1e-12)


def test_a_spectrum_that_reaches_1_mm_gets_no_black_body(grid):
    """A given spectrum that ends at 1 mm, like `sun.txt`, keeps its own points only."""
    wl, fl = _today(grid)
    far = np.geomspace(wl[-1], 1e6, 200)[1:]
    fl = np.append(fl, fl[-1] * (far / wl[-1]) ** -4)
    wl = np.append(wl, far)
    light = StarLight(ToyTrack(), 'spada', 1.0, NOW, grid, wl, fl)
    np.testing.assert_array_equal(light.wl, wl)
    np.testing.assert_array_equal(light.fl_now, fl)
    assert light.wl_black_body == pytest.approx(1e6, rel=1e-12)


def test_an_observed_spectrum_with_gaps_is_cleaned(grid):
    """Zero, negative and missing fluxes get the floor of 1e-20, repeated wavelengths go, and the
    points are sorted, so the spectrum stays positive at every age."""
    wl, fl = _today(grid)
    fl[[3, 5, 7]] = 0.0, -1.0, np.nan
    order = np.r_[np.arange(len(wl))[::-1], 200, 201]
    light = StarLight(ToyTrack(), 'spada', 1.0, NOW, grid, wl[order], fl[order])
    np.testing.assert_array_equal(light.wl[: len(wl)], wl)
    np.testing.assert_array_equal(light.fl_now[[3, 5, 7]], 1e-20)
    assert light.spectrum(1e7)[1].min() > 0


@pytest.mark.parametrize(
    'part, value',
    [('flux', np.inf), ('wavelength', 0.0), ('wavelength', -5.0), ('wavelength', np.nan)],
)
def test_a_spectrum_out_of_range_is_refused(grid, part, value):
    """An infinite flux, or a wavelength that is zero, negative or missing, stops the run."""
    wl, fl = _today(grid)
    assert StarLight(ToyTrack(), 'spada', 1.0, NOW, grid, wl, fl).wl[2] == wl[2]
    (fl if part == 'flux' else wl)[2] = value
    with pytest.raises(ValueError, match='out of range'):
        StarLight(ToyTrack(), 'spada', 1.0, NOW, grid, wl, fl)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('factor', [0.5, 0.88, 0.95, 1.05, 1.15, 3.0])
def test_a_phoenix_star_must_have_the_light_of_its_track(grid, caplog, factor):
    """A PHOENIX spectrum with the Teff and radius of the track whose total differs by more than
    10 % from the track stops the run. An observed spectrum gets a warning and is scaled, and a
    difference of 5 % passes without either."""
    wl, fl = _today(grid)
    level = StarLight(ToyTrack(), 'spada', 1.0, NOW, grid, wl, fl)
    fl = fl * factor * level.spectrum(NOW)[1][0] / level.fl_now[0]  # total now factor times L
    args = (ToyTrack(), 'spada', 1.0, NOW, grid, wl, fl)
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.star.photosphere'):
        spectrum = StarLight(*args).spectrum(NOW)[1]
    np.testing.assert_allclose(spectrum, level.spectrum(NOW)[1], rtol=1e-10)
    wrong = abs(1 / factor - 1) > 0.1
    assert (f'is {factor:.3g} times that of the track' in caplog.text) == wrong
    calibrated = StarLight(*args, calibrated=True)
    if wrong:
        with pytest.raises(ValueError, match=f'is {factor:.3g} times that of the track'):
            calibrated.spectrum(NOW)
    else:
        np.testing.assert_array_equal(calibrated.spectrum(NOW)[1], spectrum)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'dteff, dradius, outdated',
    [
        (0.0, 1.0, False),
        (49.9, 1.0, False),
        (50.1, 1.0, True),
        (-50.1, 1.0, True),
        (0.0, 10 ** (0.0499), False),
        (0.0, 10 ** (0.0501), True),
        (0.0, 10 ** (-0.0501), True),
    ],
)
def test_the_star_needs_a_new_spectrum_after_50_k_or_0_1_dex(grid, dteff, dradius, outdated):
    """A change of Teff above 50 K or of log g above 0.1 dex, up or down, makes the spectrum
    outdated; log g changes by twice the change of log radius."""
    light = _light(grid)

    class Track(ToyTrack):
        def at(self, age):
            changed = age > 1.5e7
            return 5000 + dteff * changed, 1.0 * dradius**changed, 3.8e33

    light.track = Track()
    assert light.outdated(1e7, 2e7) is outdated
    assert light.outdated(1e7, 1.1e7) is False


@pytest.mark.physics_invariant
@pytest.mark.parametrize('value', [-5.0, np.nan])
def test_a_spectrum_with_a_negative_or_missing_flux_stops_the_run(grid, value):
    """A flux below 0 or a NaN that appears after the start of the run is not written: the check
    of the total and of the sign refuses the spectrum."""
    light = _light(grid)
    assert light.spectrum(1e7)[1].min() > 0
    light.fl_now[100] = value
    with pytest.raises(ValueError, match='flux below 0 or a total of'):
        light.spectrum(1e7)
