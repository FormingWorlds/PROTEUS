"""Unit tests for ``src/proteus/star/photosphere.py``.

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
from proteus.star.phoenix import log_g  # noqa: E402
from proteus.star.photosphere import StarLight  # noqa: E402
from tests.star.conftest import ToyTrack  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

NOW = 1.0e9  # age today of the toy star [yr]


def _today(grid, age=NOW):
    """Spectrum at 1 au of the toy star at `age` [yr], with a flat part from 1 to 300 nm that has
    a point on each edge of the bands and one just below 300 nm."""
    teff, radius, _ = ToyTrack.at(age)
    wl, fl = grid.spectrum(teff, log_g(1.0, radius))
    fl = fl * (radius * 6.957e8 / 1.495978707e11) ** 2
    short = np.union1d(np.geomspace(1.0, 299.0, 60), [12.5, 32.0, 92.0, 299.9, 300.0])
    return np.append(short, wl), np.append(np.full(short.size, 1e-3 * fl[0]), fl)


def _light(grid, tracks='spada', *, age=NOW):
    """Light of the toy star, whose known spectrum is that of `age` [yr]."""
    return StarLight(ToyTrack(), tracks, 1.0, age, grid, *_today(grid, age))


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
    2.5 um the ratio of two black bodies at the median level of the PHOENIX ratio over the last
    6 % in wavelength."""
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
        assert np.diff(np.sort(np.log(expected))).min() > 0.2  # the 4 factors do differ

    (teff, radius, _), (teff0, radius0, _) = track.at(age), track.at(NOW)
    part = (wl > 310) & (wl < 2480)
    surface = grid.spectrum(teff, log_g(1.0, radius))[1]
    surface0 = grid.spectrum(teff0, log_g(1.0, radius0))[1]
    phoenix = (wl > 300) & (wl <= light.wl_black_body)
    direct = np.interp(wl[part], wl[phoenix], surface / surface0) * (radius / radius0) ** 2
    np.testing.assert_allclose(ratio[part], direct, rtol=2e-3)
    first = (surface / surface0)[0] * (radius / radius0) ** 2
    assert ratio[wl == 300] == pytest.approx(first, rel=0.02)  # the mean of the first bin
    assert first < 0.8 * expected[3]  # the light at 300 nm fell more than all light

    far = wl > 2500
    black = planck_lambda(wl[far], teff) / planck_lambda(wl[far], teff0)
    level = ratio[far] / black
    np.testing.assert_allclose(level, level[0], rtol=1e-10)
    end = wl[phoenix] > 2500 / 1.06
    bodies = planck_lambda(wl[phoenix][end], teff) / planck_lambda(wl[phoenix][end], teff0)
    levels = (surface / surface0)[end] / bodies * (radius / radius0) ** 2
    median = np.median(levels)
    assert level[0] == pytest.approx(median, rel=5e-3)  # the bins are 0.5 % wide
    assert abs(np.mean(levels) / median - 1) > 0.01  # the mean of the band is another level
    end_level = ratio[~far][-1] / planck_lambda(2500.0, teff) * planck_lambda(2500.0, teff0)
    assert abs(end_level / median - 1) > 0.02  # and the last point another one


@pytest.mark.physics_invariant
def test_the_light_above_2500_nm_barely_depends_on_the_age_of_the_given_spectrum(grid):
    """A PHOENIX star at 30 Myr has within 0.5 % the same light above 2.5 um whether its known
    spectrum is that of 1 Gyr or that of 10 Myr, although the band at the end of the files changes
    with Teff. With real spectra the limit is 2 %."""
    old, young = _light(grid), _light(grid, age=1e7)
    wl, fl = old.spectrum(3e7)
    np.testing.assert_allclose(young.wl, wl, rtol=1e-12)
    far = wl > 2500
    np.testing.assert_allclose(young.spectrum(3e7)[1][far], fl[far], rtol=5e-3)
    assert np.trapezoid(fl[far], wl[far]) > 0.02 * np.trapezoid(fl, wl)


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


@pytest.mark.physics_invariant
@pytest.mark.parametrize('flux', [0.0, -1.0, np.nan])
def test_the_black_body_starts_at_the_last_wavelength_with_light(grid, flux):
    """A given spectrum whose last 100 points have no light, as an observed one can have, goes on
    as a black body from its last point with light, at the level of the points before it. The
    star keeps its light above 2.5 um."""
    wl, fl = _today(grid)
    whole = StarLight(ToyTrack(), 'spada', 1.0, NOW, grid, wl, fl).spectrum(NOW)
    fl[-100:] = flux
    light = StarLight(ToyTrack(), 'spada', 1.0, NOW, grid, wl, fl)
    assert light.wl_black_body == wl[-101]
    np.testing.assert_array_equal(light.wl[: wl.size - 100], wl[:-100])
    end = StarLight(ToyTrack(), 'spada', 1.0, NOW, grid, wl[:-100], fl[:-100])
    np.testing.assert_array_equal(light.fl_now, end.fl_now)
    at_5_um = [np.interp(5000.0, *s) for s in (light.spectrum(NOW), whole)]
    assert at_5_um[0] == pytest.approx(at_5_um[1], rel=0.2)


@pytest.mark.physics_invariant
@settings(
    max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(dark=st.sets(st.integers(-40, -2)), flux=st.sampled_from([0.0, -1.0, np.nan]))
def test_points_without_light_do_not_set_the_level_of_the_black_body(grid, dark, flux):
    """Whichever of the points before the last one have no light, the black body has the median
    level of the last 6 % of the points with light, which lies between the lowest and the highest
    level of the whole spectrum there. The points without light keep the floor."""
    wl, fl = _today(grid)
    window = wl > wl[-1] / 1.15
    levels = fl[window] / planck_lambda(wl[window], ToyTrack.at(NOW)[0])
    dark = np.array(sorted(dark), dtype=int) + wl.size
    lit = np.delete(np.arange(wl.size), dark)
    fl[dark] = flux
    light = StarLight(ToyTrack(), 'spada', 1.0, NOW, grid, wl, fl)
    far = light.wl > light.wl_black_body
    level = light.fl_now[far] / planck_lambda(light.wl[far], ToyTrack.at(NOW)[0])
    assert levels.min() * (1 - 1e-12) <= level[0] <= levels.max() * (1 + 1e-12)
    bright = StarLight(ToyTrack(), 'spada', 1.0, NOW, grid, wl[lit], fl[lit])
    np.testing.assert_array_equal(light.fl_now[far], bright.fl_now[-far.sum() :])
    np.testing.assert_array_equal(light.fl_now[dark], np.full(len(dark), 1e-20))


@pytest.mark.physics_invariant
@pytest.mark.parametrize('near', [1, 2])
def test_the_blue_light_does_not_set_the_level_of_the_black_body(grid, near):
    """With only 1 or 2 points in the last 6 %, the black body has their median level, and 100
    times more light below 400 nm changes nothing above the last point."""
    wl, fl = _today(grid)
    kept = (wl < 400) | (wl >= wl[-near])
    wl, fl = wl[kept], fl[kept]
    light = StarLight(ToyTrack(), 'spada', 1.0, NOW, grid, wl, fl)
    far = light.wl > light.wl_black_body
    level = light.fl_now[far] / planck_lambda(light.wl[far], ToyTrack.at(NOW)[0])
    levels = fl[-near:] / planck_lambda(wl[-near:], ToyTrack.at(NOW)[0])
    assert level == pytest.approx(np.full(far.sum(), np.median(levels)), rel=1e-12)
    blue = StarLight(ToyTrack(), 'spada', 1.0, NOW, grid, wl, np.where(wl < 400, 100 * fl, fl))
    np.testing.assert_array_equal(blue.fl_now[far], light.fl_now[far])


@pytest.mark.physics_invariant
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


@pytest.mark.physics_invariant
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


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'part, value',
    [('flux', np.inf), ('wavelength', 0.0), ('wavelength', -5.0), ('wavelength', np.nan)],
)
def test_a_spectrum_out_of_range_is_refused(grid, part, value):
    """A flux of plus infinity, or a wavelength that is zero, negative or missing, stops the
    run."""
    wl, fl = _today(grid)
    assert StarLight(ToyTrack(), 'spada', 1.0, NOW, grid, wl, fl).wl[2] == wl[2]
    (fl if part == 'flux' else wl)[2] = value
    with pytest.raises(ValueError, match='out of range'):
        StarLight(ToyTrack(), 'spada', 1.0, NOW, grid, wl, fl)


@pytest.mark.parametrize('flux', [0.0, -1.0, np.nan, -np.inf, None])
def test_a_spectrum_without_light_is_refused(grid, flux):
    """A spectrum whose flux is zero, negative or missing at every wavelength, or that has no
    points, stops the run: the floor of the flux must not become the light of the star."""
    wl, _ = _today(grid)
    wl = wl if flux is not None else wl[:0]
    with pytest.raises(ValueError, match='out of range'):
        StarLight(ToyTrack(), 'spada', 1.0, NOW, grid, wl, np.full(wl.size, flux or 0.0))
    assert _light(grid).fl_now.max() > 1.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('factor', [0.5, 0.899, 0.901, 1.099, 1.101, 3.0])
def test_a_phoenix_star_must_have_the_light_of_its_track(grid, caplog, factor):
    """A PHOENIX spectrum with the Teff and radius of the track whose total differs by more than
    10 % from the track stops the run. An observed spectrum gets a warning and is scaled, and a
    smaller difference passes without either."""
    wl, fl = _today(grid)
    level = StarLight(ToyTrack(), 'spada', 1.0, NOW, grid, wl, fl)
    fl = fl * factor * level.spectrum(NOW)[1][0] / level.fl_now[0]  # total now factor times L
    args = (ToyTrack(), 'spada', 1.0, NOW, grid, wl, fl)
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.star.photosphere'):
        spectrum = StarLight(*args).spectrum(NOW)[1]
    np.testing.assert_allclose(spectrum, level.spectrum(NOW)[1], rtol=1e-10)
    wrong = abs(factor - 1) > 0.1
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
        (50.0, 1.0, False),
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
