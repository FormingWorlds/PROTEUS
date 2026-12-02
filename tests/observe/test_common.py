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
    names are ignored; string order would pick 9 over 10."""
    data = tmp_path / 'data'
    data.mkdir()
    for name in ('9', '10', 'abc'):
        (data / f'{name}.sflux').write_text('wl flux\n1 1\n')
    path = latest_sflux_path(str(tmp_path))
    assert path.name == '10.sflux'
    assert path.parent == data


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
    Planck warning."""
    wl, flux = _write_planck_sflux(tmp_path, 3.0e4)
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.observe.common'):
        wl_out, flux_out = stellar_spectrum(str(tmp_path), None, T_STAR, 2.0e4, 'Test')
    np.testing.assert_allclose(wl_out, wl)
    np.testing.assert_allclose(flux_out, flux)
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
