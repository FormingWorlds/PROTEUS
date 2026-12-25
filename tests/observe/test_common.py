"""Tests for proteus.observe.common: finding, reading and extending the stellar spectrum.

Invariants: the Planck curve peaks at Wien's wavelength and integrates to sigma T^4; past
the end of the run's spectrum the extension reproduces a Planck star rather than holding
the last value; a separate spectrum sets the shape and the run's spectrum the level.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
import scipy.constants as const

from proteus.observe.common import (
    black_body_start,
    check_stellar_spectrum,
    latest_sflux_path,
    planck_lambda,
    read_spectrum,
    stellar_spectrum,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

T_STAR = 3000.0  # [K]


def _write_planck_sflux(outdir, wl_max_nm, scale=1.0e-10, name='100'):
    """Write a .sflux that is a scaled 3000 K Planck curve from 300 nm to `wl_max_nm`."""
    data = outdir / 'data'
    data.mkdir(parents=True, exist_ok=True)
    wl = np.geomspace(300.0, wl_max_nm, 400)
    flux = scale * planck_lambda(wl, T_STAR)
    np.savetxt(
        data / f'{name}.sflux',
        np.column_stack([wl, flux]),
        header='WL(nm)\t Flux(ergs/cm**2/s/nm)',
    )
    return wl, flux


def test_latest_sflux_path_picks_largest_numeric_time(tmp_path):
    """The latest snapshot is chosen by numeric time, not by string order, and non-numeric
    names are ignored; string order would pick 9 over 10. A name with 3 decimals comes after the
    whole year in the name of an older run, and before the next one."""
    data = tmp_path / 'data'
    data.mkdir()
    for name, latest in (
        ('-1', '-1'),
        ('9', '9'),
        ('10', '10'),
        ('abc', '10'),
        ('10p000', '10p000'),
        ('10p250', '10p250'),
        ('9p999', '10p250'),
        ('11', '11'),
    ):
        (data / f'{name}.sflux').write_text('wl flux\n1 1\n')
        assert latest_sflux_path(str(tmp_path)) == data / f'{latest}.sflux'
    # 9p999 was written after 10p250, so the time in the name decides and not the age of the file
    (data / '11.sflux').unlink()
    assert latest_sflux_path(str(tmp_path)) == data / '10p250.sflux'


def test_latest_sflux_path_raises_without_files(tmp_path):
    """A run without any stellar spectrum raises a FileNotFoundError naming the folder."""
    (tmp_path / 'data').mkdir()
    with pytest.raises(FileNotFoundError, match='sflux'):
        latest_sflux_path(str(tmp_path))
    assert not list((tmp_path / 'data').iterdir())


def test_read_spectrum_skips_headers_and_sorts(tmp_path):
    """Both header styles in use are read: '#' comment lines (the FWL_DATA spectra) and a
    bare text header; rows come back sorted by wavelength."""
    commented = tmp_path / 'named.txt'
    commented.write_text('# Spectrum at 1 AU\n# WL(nm)\tFlux\n500 2\n400 1\n600 3\n')
    bare = tmp_path / 'bare.sflux'
    bare.write_text('wl flux\n400 1\n500 2\n')
    wl, flux = read_spectrum(commented)
    np.testing.assert_array_equal(wl, [400.0, 500.0, 600.0])
    np.testing.assert_array_equal(flux, [1.0, 2.0, 3.0])
    wl_b, flux_b = read_spectrum(bare)
    np.testing.assert_array_equal(wl_b, [400.0, 500.0])
    np.testing.assert_array_equal(flux_b, [1.0, 2.0])


@pytest.mark.physics_invariant
def test_planck_lambda_obeys_wien_and_stefan_boltzmann():
    """The Planck curve peaks at Wien's wavelength b/T and pi times its integral is sigma T^4.

    A curve written per unit frequency would peak at 1.76 times Wien's wavelength, and one
    missing the 2 in the prefactor integrates to half of sigma T^4.
    """
    wl = np.geomspace(50.0, 1.0e6, 200_000)
    b_lam = planck_lambda(wl, T_STAR)
    peak = wl[np.argmax(b_lam)]
    wien = const.Wien / T_STAR * 1.0e9
    assert peak == pytest.approx(wien, rel=1e-3)
    flux = np.pi * np.trapezoid(b_lam, wl * 1.0e-9)
    assert flux == pytest.approx(const.sigma * T_STAR**4, rel=1e-3)


def test_stellar_spectrum_unchanged_when_file_covers_range(tmp_path, caplog):
    """A file that reaches past the wavelength asked for is returned as written, with no
    Planck warning, also when a separate spectrum that goes further is given."""
    wl, flux = _write_planck_sflux(tmp_path, 3.0e4)
    longer = tmp_path / 'model.txt'
    np.savetxt(longer, np.column_stack([2 * wl, flux]))
    for extension in (None, str(longer)):
        with caplog.at_level(logging.WARNING, logger='fwl.proteus.observe.common'):
            got = stellar_spectrum(str(tmp_path), extension, T_STAR, 2.0e4, 'Test')
        assert got[0].size == wl.size
        np.testing.assert_allclose(got, [wl, flux])
    assert 'Planck' not in caplog.text


@pytest.mark.physics_invariant
def test_stellar_spectrum_planck_extension_follows_the_star(tmp_path, caplog):
    """A file that ends at 5.5 um, like the MUSCLES spectra, continues as a Planck curve.

    The file is itself a scaled 3000 K Planck curve, so the extension must reproduce the
    true flux at 10 um. Holding the last value constant, as np.interp does past the end,
    gives (10 / 5.5)^5 * expm1(hc/(10 um kT)) / expm1(hc/(5.5 um kT)), about 6 times too
    much at 10 um, far outside the tolerance. A warning names the gap and the remedy.
    """
    _write_planck_sflux(tmp_path, 5500.0, scale=2.0e-10)
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.observe.common'):
        wl, flux = stellar_spectrum(str(tmp_path), None, T_STAR, 1.4e4, 'MIRI test')
    assert wl[-1] >= 1.4e4
    assert np.all(np.diff(wl) > 0)
    truth = 2.0e-10 * planck_lambda(1.0e4, T_STAR)
    at_10um = np.interp(1.0e4, wl, flux)
    assert at_10um == pytest.approx(truth, rel=1e-3)
    held = 2.0e-10 * planck_lambda(5500.0, T_STAR)
    assert abs(held / truth - 1) > 1.0
    assert 'MIRI test needs the stellar spectrum up to 14.0 um' in caplog.text
    assert 'observe.stellar_spectrum' in caplog.text


@pytest.mark.physics_invariant
def test_stellar_spectrum_continues_a_black_body_of_the_star_module_past_its_end(tmp_path):
    """A file whose own spectrum ends at 2.5 um and whose black body ends at 1 mm goes on from
    1 mm when 1.1 mm is asked for: the points of the file stay, and the wavelengths increase."""
    wl, _ = _write_planck_sflux(tmp_path, 1.0e6)
    path = tmp_path / 'data' / '100.sflux'
    path.write_text(f'# black body above 2500.0 nm\n{path.read_text()}')
    assert black_body_start(path) == pytest.approx(2500.0, rel=1e-12)
    out_wl, out_flux = stellar_spectrum(str(tmp_path), None, T_STAR, 1.1e6, 'Test')
    np.testing.assert_allclose(out_wl[: wl.size], wl, rtol=1e-12)
    assert 1.1e6 <= out_wl[-1] < 1.1e6 * 1.002 and (np.diff(out_wl) > 0).all()
    np.testing.assert_allclose(out_flux, 1e-10 * planck_lambda(out_wl, T_STAR), rtol=1e-6)


@pytest.mark.physics_invariant
def test_stellar_spectrum_planck_tail_starts_where_the_spectrum_ends(tmp_path):
    """An M-dwarf spectrum ending at 2.5 um, like PHOENIX, lies below Planck in its last
    band (here 30 % over 2.3 to 2.5 um) and carries point-to-point noise like MUSCLES.

    The Planck tail must start within a few percent of the file's last 1 %. A scale taken
    over the reddest factor of 2 (1.25 to 2.5 um), where most points sit on the Planck
    curve, starts it about 40 % too high, a step inside the NIRSpec range.
    """
    wl = np.linspace(300.0, 2500.0, 20000)  # 0.11 nm, like PHOENIX R = 5000 at 2.5 um
    band = np.where(wl > 2300.0, 0.7, 1.0)
    noise = 1.0 + 0.08 * np.random.default_rng(1).standard_normal(len(wl))
    flux = 1.0e-10 * planck_lambda(wl, T_STAR) * band * noise
    data = tmp_path / 'data'
    data.mkdir()
    np.savetxt(data / '100.sflux', np.column_stack([wl, flux]), header='WL(nm) Flux')

    out_wl, out_flux = stellar_spectrum(str(tmp_path), None, T_STAR, 5.3e3, 'NIRSpec test')
    end_level = np.mean(flux[wl >= 2500.0 / 1.01])
    first_tail = out_flux[out_wl > 2500.0][0]
    assert first_tail / end_level == pytest.approx(1.0, abs=0.03)
    # The scale over the reddest factor of 2 gives the step the join must avoid.
    wide = np.median(flux[wl >= 1250.0] / planck_lambda(wl[wl >= 1250.0], T_STAR))
    step = wide * planck_lambda(2500.0, T_STAR) / end_level - 1
    assert step > 0.3


@pytest.mark.physics_invariant
def test_stellar_spectrum_separate_file_sets_shape_and_run_sets_level(tmp_path, caplog):
    """A separate spectrum continues the run's spectrum past its end, scaled to the run.

    The separate file is the same 3000 K star given 1000 times brighter (another distance)
    and with a power-law tail that is not a Planck curve. Its level must be scaled down to
    the run's, so the joined flux at 10 um equals the run level times the file's own shape;
    an unscaled join would be 1000 times too bright. No Planck warning is logged.
    """
    _write_planck_sflux(tmp_path, 5500.0, scale=1.0e-10)
    wl_x = np.geomspace(1000.0, 5.0e4, 600)
    shape = planck_lambda(wl_x, T_STAR) * (wl_x / 1000.0) ** -0.3
    path = tmp_path / 'model.txt'
    np.savetxt(path, np.column_stack([wl_x, 1.0e-7 * shape]), header='WL(nm) Flux')

    with caplog.at_level(logging.INFO, logger='fwl.proteus.observe.common'):
        wl, flux = stellar_spectrum(str(tmp_path), str(path), T_STAR, 1.4e4, 'Test')
    expected = 1.0e-10 * planck_lambda(1.0e4, T_STAR) * (1.0e4 / 1000.0) ** -0.3
    window = np.geomspace(2750.0, 5500.0, 50)
    expected /= np.median((window / 1000.0) ** -0.3)
    assert np.interp(1.0e4, wl, flux) == pytest.approx(expected, rel=2e-2)
    assert wl[-1] == pytest.approx(5.0e4)
    assert 'Planck' not in caplog.text
    assert 'continued from 5.50 um' in caplog.text


@pytest.mark.physics_invariant
def test_stellar_spectrum_separate_file_replaces_the_black_body_of_the_star_module(
    tmp_path, caplog
):
    """A .sflux file that continues to 1 mm as a black body, as its header line says, is cut
    where that starts, so a separate spectrum sets the light beyond.

    The separate file is 5 times brighter at 10 um than the black body of the .sflux file, and
    the joined spectrum equals that of the same .sflux file without the black body. Without a
    separate file the result is the .sflux file itself, the light that the climate step uses,
    although its black body is 20 % brighter than the end of the star's own spectrum.
    """
    wl_x = np.union1d(np.geomspace(1000.0, 5.0e4, 600), [5500.0])  # both have the point 5500 nm
    shape = planck_lambda(wl_x, T_STAR) * np.where(wl_x > 5500.0, 5.0, 1.0)
    path = tmp_path / 'model.txt'
    np.savetxt(path, np.column_stack([wl_x, shape]))
    short_wl, _ = _write_planck_sflux(tmp_path / 'short', 5500.0)
    data = tmp_path / 'long' / 'data'
    data.mkdir(parents=True)
    wl = np.append(short_wl, np.geomspace(short_wl[-1], 1.0e6, 300)[1:])
    flux = 1.0e-10 * planck_lambda(wl, T_STAR) * np.where(wl > 5500.0, 1.2, 1.0)
    np.savetxt(
        data / '100.sflux',
        np.column_stack([wl, flux]),
        header='WL(nm) Flux, t_star = 1.00e+07 yr, black body above 5.50000000e+03 nm',
    )

    got = stellar_spectrum(str(tmp_path / 'long'), str(path), T_STAR, 1.4e4, 'Test')
    want = stellar_spectrum(str(tmp_path / 'short'), str(path), T_STAR, 1.4e4, 'Test')
    np.testing.assert_allclose(got, want, rtol=1e-7)
    np.testing.assert_allclose(got[0][: short_wl.size], short_wl, rtol=1e-7)  # all its points
    assert np.diff(got[0]).min() > 0  # and each wavelength once
    expected = 5.0e-10 * planck_lambda(1.0e4, T_STAR)
    assert np.interp(1.0e4, *got) == pytest.approx(expected, rel=2e-2)
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.observe.common'):
        own = stellar_spectrum(str(tmp_path / 'long'), None, T_STAR, 1.4e4, 'Test')
    np.testing.assert_allclose(own, [wl, flux], rtol=1e-7)
    assert 'ends at 5.50 um' in caplog.text


def test_stellar_spectrum_separate_file_too_short_then_planck(tmp_path, caplog):
    """A separate spectrum that still ends before the wavelength asked for is used up to its
    end, and the Planck extension with its warning takes over from there."""
    _write_planck_sflux(tmp_path, 5500.0)
    wl_x = np.geomspace(1000.0, 8000.0, 200)
    path = tmp_path / 'short.txt'
    np.savetxt(path, np.column_stack([wl_x, planck_lambda(wl_x, T_STAR)]))
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.observe.common'):
        wl, _ = stellar_spectrum(str(tmp_path), str(path), T_STAR, 1.4e4, 'Test')
    assert wl[-1] >= 1.4e4
    assert 'ends at 8.00 um' in caplog.text


def test_stellar_spectrum_separate_file_without_overlap_raises(tmp_path):
    """A separate spectrum that starts past the end of the run's spectrum cannot be scaled to
    it, which raises rather than joining at an arbitrary level."""
    _write_planck_sflux(tmp_path, 5500.0)
    path = tmp_path / 'far.txt'
    np.savetxt(path, np.column_stack([[6000.0, 7000.0, 9.0e4], [1.0, 1.0, 1.0]]))
    with pytest.raises(ValueError, match='no overlap'):
        stellar_spectrum(str(tmp_path), str(path), T_STAR, 1.4e4, 'Test')
    assert path.is_file()


def test_stellar_spectrum_planck_needs_a_temperature(tmp_path):
    """Without a stellar temperature the extension cannot be made, which raises."""
    _write_planck_sflux(tmp_path, 5500.0)
    with pytest.raises(ValueError, match='T_star'):
        stellar_spectrum(str(tmp_path), None, None, 1.4e4, 'Test')
    assert latest_sflux_path(str(tmp_path)).is_file()


def test_check_stellar_spectrum_needs_a_file_after_expansion(tmp_path, monkeypatch):
    """The observe.stellar_spectrum check passes for none and for a file, also through ~
    and an environment variable, and refuses a missing path or a folder by key name."""
    spectrum = tmp_path / 'star.txt'
    spectrum.write_text('500 1\n')
    monkeypatch.setenv('STAR_DIR', str(tmp_path))
    monkeypatch.setenv('HOME', str(tmp_path))
    for ok in (None, str(spectrum), '$STAR_DIR/star.txt', '~/star.txt'):
        check_stellar_spectrum(ok)
    for bad in (str(tmp_path / 'absent.txt'), str(tmp_path), '$STAR_DIR/absent.txt'):
        with pytest.raises(FileNotFoundError, match='observe.stellar_spectrum'):
            check_stellar_spectrum(bad)
    assert not (tmp_path / 'absent.txt').exists()
