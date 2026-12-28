"""Unit tests for ``proteus.observe.pandexo``.

PandExo itself is replaced by a stand-in module, so these tests check the
inputs PROTEUS builds for it (units, transit duration, stellar spectrum) and
the files it writes from its output.

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import logging
import os
import sys
import types
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.constants as const

from proteus.observe import pandexo as px

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

R_SUN = 6.957e8  # m
R_EARTH = 6.371e6  # m


def _hf_row(**kw):
    row = dict(
        R_star=R_SUN,
        R_obs=R_EARTH,
        R_int=0.9 * R_EARTH,
        semimajorax=const.au,
        orbital_period=365.25 * 86400.0,
        T_star=5772.0,
    )
    row.update(kw)
    return row


def _config(**pandexo_kw):
    p = dict(
        instruments=['MIRI LRS'],
        star_mag=8.0,
        ref_wave=2.22,
        n_occultations=2,
        baseline=1.0,
        noise_floor=0,
        sat_level=80,
        seed=3,
    )
    p.update(pandexo_kw)
    return SimpleNamespace(
        observe=SimpleNamespace(stellar_spectrum=None, pandexo=SimpleNamespace(**p))
    )


def _write_sflux(outdir, wl_nm, flux, name='0'):
    data = outdir / 'data'
    data.mkdir(parents=True, exist_ok=True)
    np.savetxt(data / f'{name}.sflux', np.column_stack([wl_nm, flux]), header='WL(nm)\tFlux')


def _write_synthesis(outdir, kind, wave_um, depth_ppm, source='outgas'):
    obs = outdir / 'observe'
    obs.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        obs / f'{kind}_{source}_synthesis.csv',
        np.column_stack([wave_um, depth_ppm]),
        delimiter='\t',
        header='Wavelength/um\tNone/ppm',
        comments='',
    )


class _FakeJdi:
    """Stand-in for pandexo.engine.justdoit: bins nothing, returns a fixed error."""

    def __init__(self, error=1e-4, warning=None):
        self.error = error
        self.warning = warning or {'Saturated?': 'All good'}
        self.calls = []
        self.depths_in = []

    def load_exo_dict(self):
        return {'star': {}, 'planet': {}, 'observation': {}}

    def run_pandexo(self, exo, instruments, save_file=True, verbose=True):
        self.calls.append((exo, list(instruments)))
        planet = exo['planet']['exopath']
        self.depths_in.append(np.array(planet['f'], dtype=float))
        wave, depth = np.asarray(planet['w']), np.asarray(planet['f'])
        planet['f'] = None  # PandExo changes its input; a reused dictionary would break
        return {
            'FinalSpectrum': {
                'wave': wave,
                'spectrum': depth,
                'error_w_floor': np.full(len(wave), self.error),
            },
            'warning': self.warning,
        }


def _install_fake_pandexo(monkeypatch, jdi):
    pkg, eng = types.ModuleType('pandexo'), types.ModuleType('pandexo.engine')
    justdoit = types.ModuleType('pandexo.engine.justdoit')
    justdoit.load_exo_dict = jdi.load_exo_dict
    justdoit.run_pandexo = jdi.run_pandexo
    pkg.engine, eng.justdoit = eng, justdoit
    monkeypatch.setitem(sys.modules, 'pandexo', pkg)
    monkeypatch.setitem(sys.modules, 'pandexo.engine', eng)
    monkeypatch.setitem(sys.modules, 'pandexo.engine.justdoit', justdoit)


@pytest.fixture
def pandeia_env(monkeypatch, tmp_path):
    for var in px.PANDEIA_ENV:
        d = tmp_path / 'env' / var
        d.mkdir(parents=True)
        monkeypatch.setenv(var, str(d))


@pytest.mark.physics_invariant
def test_transit_duration_of_the_earth_seen_against_the_sun_is_13_hours():
    """A central transit of the Earth across the Sun lasts about 13.1 h."""
    t = px.transit_duration(_hf_row())
    expected = 365.25 * 86400 / np.pi * np.arcsin((R_SUN + R_EARTH) / const.au)
    assert t == pytest.approx(expected, rel=1e-12)
    assert t / 3600 == pytest.approx(13.09, abs=0.02)
    # Discrimination: dropping the 1/pi or the planet radius moves it well outside.
    assert abs(t - 365.25 * 86400 * (R_SUN + R_EARTH) / const.au) / 3600 > 10
    assert abs(t - 365.25 * 86400 / np.pi * np.arcsin(R_SUN / const.au)) / 3600 > 0.1


@pytest.mark.physics_invariant
def test_transit_duration_keeps_the_arcsin_for_a_close_in_planet():
    """At a = 3 R_sun the arcsin is 2 % above its small-angle form, so it must be kept.

    (R_s + R_p) / a = 0.33639 gives arcsin = 0.34308; a period of 1 d sets
    T = 86400 / pi * 0.34308 s = 2.6209 h. Discrimination: the small-angle form gives 2.5698 h.
    """
    row = _hf_row(semimajorax=3.0 * R_SUN, orbital_period=86400.0)
    t = px.transit_duration(row)
    x = (R_SUN + R_EARTH) / (3.0 * R_SUN)
    assert t / 3600 == pytest.approx(2.6209, abs=1e-3)
    small_angle = 86400.0 / np.pi * x
    assert abs(t - small_angle) / t > 0.015


@pytest.mark.physics_invariant
def test_transit_duration_uses_r_int_while_r_obs_is_unset():
    """Before the first atmosphere step R_obs is 0, and the interior radius stands in."""
    t_int = px.transit_duration(_hf_row(R_obs=0.0))
    t_ref = px.transit_duration(_hf_row(R_obs=0.9 * R_EARTH))
    assert t_int == pytest.approx(t_ref, rel=1e-12)
    assert t_int < px.transit_duration(_hf_row())  # the smaller planet transits for less time


def test_transit_duration_refuses_a_star_wider_than_the_orbit():
    """An orbit inside the star, or with zero size, has no transit and raises."""
    with pytest.raises(ValueError, match='no transit'):
        px.transit_duration(_hf_row(semimajorax=0.5 * R_SUN))
    with pytest.raises(ValueError, match='no transit'):
        px.transit_duration(_hf_row(semimajorax=-const.au))


def test_red_edges_cover_every_known_mode():
    """Each mode the config accepts has a red edge, between the near-infrared modes and
    MIRI LRS, so the stellar spectrum is always extended far enough."""
    from proteus.config._observe import PANDEXO_INSTRUMENTS

    assert set(px.RED_EDGE_UM) == set(PANDEXO_INSTRUMENTS)
    assert all(1.5 < edge < 15.0 for edge in px.RED_EDGE_UM.values())
    assert max(px.RED_EDGE_UM, key=px.RED_EDGE_UM.get) == 'MIRI LRS'


@pytest.mark.physics_invariant
def test_stellar_spectrum_flam_converts_units_without_extension(tmp_path, caplog):
    """A file reaching past the red edge of MIRI LRS is converted from nm and per-nm flux
    to um and FLAM, and is not extended."""
    wl_nm = np.linspace(500.0, 20_000.0, 400)
    flux = 3.0 + wl_nm * 1e-3
    _write_sflux(tmp_path, wl_nm, flux)
    with caplog.at_level(logging.WARNING):
        star = px.stellar_spectrum_flam(str(tmp_path), _config(), 3700.0)
    np.testing.assert_allclose(star['w'], wl_nm * 1e-3, rtol=1e-12)
    # erg s-1 cm-2 nm-1 -> erg s-1 cm-2 A-1 divides by 10; a factor 10 the other way fails.
    np.testing.assert_allclose(star['f'], flux / 10, rtol=1e-12)
    assert 'Planck' not in caplog.text


@pytest.mark.physics_invariant
def test_stellar_spectrum_flam_extends_to_the_reddest_mode_only(tmp_path, caplog):
    """A 5.5 um file, like the MUSCLES spectra, covers NIRSpec G395H without a warning, but
    for MIRI LRS it is extended to 14 um with a Planck curve that follows the star, and a
    warning names PandExo. Holding the last value is about 10 times too bright at 10 um."""
    from proteus.observe.common import planck_lambda

    t = 3700.0
    wl_nm = np.geomspace(500.0, 5500.0, 2000)
    _write_sflux(tmp_path, wl_nm, 7.0 * planck_lambda(wl_nm, t))

    with caplog.at_level(logging.WARNING):
        near = px.stellar_spectrum_flam(
            str(tmp_path), _config(instruments=['NIRSpec G395H']), t
        )
    assert near['w'][-1] == pytest.approx(5.5, rel=1e-9)
    assert 'Planck' not in caplog.text

    with caplog.at_level(logging.WARNING):
        star = px.stellar_spectrum_flam(
            str(tmp_path), _config(instruments=['NIRSpec G395H', 'MIRI LRS']), t
        )
    assert star['w'][-1] >= 14.0
    assert 'PandExo needs the stellar spectrum up to 14.0 um' in caplog.text
    at10 = np.interp(10.0, star['w'], star['f'])
    assert at10 == pytest.approx(0.7 * planck_lambda(1.0e4, t), rel=1e-3)
    assert star['f'][star['w'] <= 5.5][-1] / at10 > 8


def test_check_environment_names_each_missing_variable(monkeypatch, tmp_path):
    """An unset variable and one pointing at no folder are both named; a good one is not."""
    monkeypatch.setenv('pandeia_refdata', str(tmp_path))
    monkeypatch.delenv('PSF_DIR', raising=False)
    monkeypatch.setenv('PYSYN_CDBS', str(tmp_path / 'absent'))
    with pytest.raises(EnvironmentError) as exc:
        px.check_environment()
    assert 'PSF_DIR' in str(exc.value) and 'PYSYN_CDBS' in str(exc.value)
    assert 'pandeia_refdata' not in str(exc.value)


def test_check_environment_passes_with_all_folders(pandeia_env):
    """With the three data folders present the check returns without an error."""
    assert px.check_environment() is None
    all_folders_exist = all(os.path.isdir(os.environ[v]) for v in px.PANDEIA_ENV)
    assert all_folders_exist


@pytest.mark.parametrize('kind, unit', [('transit', 'rp^2/r*^2'), ('eclipse', 'fp/f*')])
def test_build_input_sets_units_and_observation(kind, unit):
    """Transit depth goes in as (Rp/R*)^2, eclipse depth as Fp/F*, durations in s."""
    jdi = _FakeJdi()
    star, planet = {'w': [1.0], 'f': [1.0]}, {'w': [1.0], 'f': [1e-4]}
    exo = px.build_input(jdi, _config(noise_floor=np.float64(20.0)), star, planet, kind, 4500.0)
    assert exo['planet']['f_unit'] == unit
    assert exo['planet']['transit_duration'] == pytest.approx(4500.0, rel=1e-12)
    assert exo['planet']['td_unit'] == 's'
    assert exo['star']['f_unit'] == 'FLAM' and exo['star']['w_unit'] == 'um'
    assert exo['star']['mag'] == pytest.approx(8.0, rel=1e-12)
    assert exo['star']['ref_wave'] == pytest.approx(2.22, rel=1e-12)
    obs = exo['observation']
    assert obs['noccultations'] == 2 and obs['baseline_unit'] == 'frac'
    assert obs['baseline'] == pytest.approx(1.0, rel=1e-12)
    # PandExo ignores a floor that is not a Python float or int, such as a numpy float.
    assert type(obs['noise_floor']) is float
    assert obs['noise_floor'] == pytest.approx(20.0, rel=1e-12)


@pytest.mark.parametrize('baseline', [0.5, 2.0, 3.0], ids=['half', 'double', 'triple'])
def test_build_input_passes_pandexo_the_inverse_baseline(baseline):
    """observe.pandexo.baseline is out-of-occultation time over the occultation, while
    the 'frac' baseline of PandExo is in over out (jwst.py sets nint_out = nint_in / frac),
    so 2 hours out of a 1-hour transit goes to PandExo as 0.5, not as 2."""
    jdi = _FakeJdi()
    star, planet = {'w': [1.0], 'f': [1.0]}, {'w': [1.0], 'f': [1e-4]}
    exo = px.build_input(jdi, _config(baseline=baseline), star, planet, 'transit', 3600.0)
    obs = exo['observation']
    assert obs['baseline_unit'] == 'frac'
    assert obs['baseline'] == pytest.approx(1.0 / baseline, rel=1e-12)
    assert abs(obs['baseline'] - baseline) > 0.4  # the uninverted value


def test_simulate_logs_each_warning_that_is_not_all_good(caplog):
    """A saturation warning is logged; warnings PandExo reports as 'All good' are not."""
    jdi = _FakeJdi(warning={'Saturated?': 'Full saturation', 'Non linear?': 'All good'})
    exo = {'planet': {'exopath': {'w': [1.0, 2.0], 'f': [1e-4, 2e-4]}}}
    with caplog.at_level(logging.WARNING, logger=px.log.name):
        w, d, e = px.simulate(jdi, exo, 'NIRSpec Prism')
    assert 'Full saturation' in caplog.text and 'Non linear' not in caplog.text
    np.testing.assert_allclose(d, [1e-4, 2e-4])


@pytest.mark.physics_invariant
def test_observe_with_pandexo_writes_one_file_per_source_kind_and_mode(
    monkeypatch, tmp_path, pandeia_env, caplog
):
    """Each spectrum and mode gives a ppm file whose noisy draw scatters by its error."""
    jdi = _FakeJdi(error=50e-6)
    _install_fake_pandexo(monkeypatch, jdi)
    _write_sflux(tmp_path, np.linspace(500.0, 40_000.0, 50), np.ones(50))
    wave = np.linspace(5.0, 12.0, 400)
    _write_synthesis(tmp_path, 'transit', wave, np.full(400, 600.0))
    _write_synthesis(tmp_path, 'eclipse', wave, np.full(400, 80.0))
    cfg = _config(instruments=['MIRI LRS', 'NIRSpec G395H'], star_mag=9.5, n_occultations=3)
    with caplog.at_level(logging.INFO, logger=px.log.name):
        files = px.observe_with_pandexo(
            _hf_row(), cfg, {'output': str(tmp_path)}, ['outgas'], ['transit', 'eclipse']
        )
    # One line names the inputs that set the error, so a forgotten value shows in the log.
    lines = [r.message for r in caplog.records if 'Simulating JWST noise' in r.message]
    assert len(lines) == 1
    assert 'star_mag 9.5 at 2.22 um' in lines[0] and '3 occultation(s)' in lines[0]
    names = sorted(f.split('/')[-1] for f in files)
    assert names == [
        'eclipse_outgas_miri_lrs.csv',
        'eclipse_outgas_nirspec_g395h.csv',
        'transit_outgas_miri_lrs.csv',
        'transit_outgas_nirspec_g395h.csv',
    ]
    t = pd.read_csv(tmp_path / 'observe' / 'transit_outgas_miri_lrs.csv', sep=r'\s+')
    assert list(t.columns) == list(px.OUTPUT_HEADER)
    # The ppm file is read as a fraction and written back in ppm.
    np.testing.assert_allclose(t['Depth/ppm'], 600.0, rtol=1e-8)
    np.testing.assert_allclose(t['Error/ppm'], 50.0, rtol=1e-8)
    z = (t['Noisy/ppm'] - t['Depth/ppm']) / t['Error/ppm']
    assert abs(z.mean()) < 0.2 and z.std() == pytest.approx(1.0, abs=0.1)
    # Each mode gets its own input dictionary, as PandExo changes it.
    assert len(jdi.calls) == 4
    assert len({id(exo) for exo, _ in jdi.calls}) == 4
    # PandExo gets the depth as a fraction, not in ppm: 600 ppm transit, 80 ppm eclipse.
    kinds = [exo['planet']['f_unit'] for exo, _ in jdi.calls]
    for unit, depth_in in zip(kinds, jdi.depths_in):
        expected = 6.0e-4 if unit == 'rp^2/r*^2' else 8.0e-5
        np.testing.assert_allclose(depth_in, expected, rtol=1e-12)
    assert jdi.calls[0][0]['planet']['transit_duration'] == pytest.approx(
        px.transit_duration(_hf_row()), rel=1e-12
    )


def _noisy(monkeypatch, tmp_path, seed):
    """Noisy column of one PandExo file written with `seed`."""
    _install_fake_pandexo(monkeypatch, _FakeJdi())
    _write_sflux(tmp_path, np.linspace(500.0, 40_000.0, 50), np.ones(50))
    _write_synthesis(tmp_path, 'transit', np.linspace(1.0, 5.0, 50), np.full(50, 500.0))
    px.observe_with_pandexo(
        _hf_row(), _config(seed=seed), {'output': str(tmp_path)}, ['outgas'], ['transit']
    )
    path = tmp_path / 'observe' / 'transit_outgas_miri_lrs.csv'
    return pd.read_csv(path, sep=r'\s+')['Noisy/ppm'].to_numpy()


def test_each_source_kind_and_mode_gets_its_own_noise(monkeypatch, tmp_path, pandeia_env):
    """Two sources with the same spectrum, written in separate calls as the wrapper does,
    get uncorrelated residuals, so their difference keeps the noise of both."""
    _install_fake_pandexo(monkeypatch, _FakeJdi(error=50e-6))
    _write_sflux(tmp_path, np.linspace(500.0, 40_000.0, 50), np.ones(50))
    wave = np.linspace(5.0, 12.0, 2000)
    for source in ('outgas', 'profile'):
        _write_synthesis(tmp_path, 'transit', wave, np.full(2000, 600.0), source=source)
        _write_synthesis(tmp_path, 'eclipse', wave, np.full(2000, 600.0), source=source)
    cfg = _config(instruments=['MIRI LRS', 'NIRSpec G395H'], seed=5)
    for source in ('outgas', 'profile'):
        px.observe_with_pandexo(
            _hf_row(), cfg, {'output': str(tmp_path)}, [source], ['transit', 'eclipse']
        )

    def z(kind, source, mode):
        t = pd.read_csv(tmp_path / 'observe' / f'{kind}_{source}_{mode}.csv', sep=r'\s+')
        return ((t['Noisy/ppm'] - t['Depth/ppm']) / t['Error/ppm']).to_numpy()

    draws = [
        z(k, s, m)
        for s in ('outgas', 'profile')
        for k in ('transit', 'eclipse')
        for m in ('miri_lrs', 'nirspec_g395h')
    ]
    # One shared generator per call made the two sources identical (correlation 1).
    for i in range(len(draws)):
        for j in range(i + 1, len(draws)):
            assert abs(np.corrcoef(draws[i], draws[j])[0, 1]) < 0.1
    # The difference of the two sources scatters by sqrt(2) times one error.
    diff = z('transit', 'outgas', 'miri_lrs') - z('transit', 'profile', 'miri_lrs')
    assert diff.std() == pytest.approx(np.sqrt(2.0), rel=0.06)


def test_the_seed_fixes_the_noisy_draw(monkeypatch, tmp_path, pandeia_env):
    """The same seed repeats the noisy draw; another seed changes it."""
    a = _noisy(monkeypatch, tmp_path, 7)
    b = _noisy(monkeypatch, tmp_path, 7)
    c = _noisy(monkeypatch, tmp_path, 8)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_a_missing_pandexo_package_names_the_extra(monkeypatch, tmp_path, pandeia_env):
    """Without pandexo.engine the error names the extra to install and writes nothing."""
    monkeypatch.setitem(sys.modules, 'pandexo.engine.justdoit', None)
    with pytest.raises(ImportError, match=r'fwl-proteus\[pandexo\]'):
        px.observe_with_pandexo(
            _hf_row(), _config(), {'output': str(tmp_path)}, ['outgas'], ['transit']
        )
    assert not (tmp_path / 'observe').exists()


@pytest.mark.parametrize(
    'name, slug', [('MIRI LRS', 'miri_lrs'), ('NIRSpec G395H', 'nirspec_g395h')]
)
def test_instrument_slug_is_lowercase_with_underscores(name, slug):
    """Mode names become file name parts without spaces or capitals."""
    assert px.instrument_slug(name) == slug
    assert ' ' not in slug and slug == slug.lower()
