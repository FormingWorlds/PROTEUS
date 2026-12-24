"""Validation of the light of a star at any age, with real PHOENIX spectra and evolution tracks.

Source under test: ``src/proteus/star/photosphere.py``, called as a run calls it (``init_star``,
then the stellar step of the main loop, which writes the ``.sflux`` file). Invariants: the light
in the file is the bolometric flux of the track; the colour of a young star is that of real
stars; the share of the light above 2.5 um does not depend on the orbit; the spectrum today is
the observed one; a resumed run writes the same files. The reference tables are in
``tests/validation/data/star_light/``. See ``docs/Validation/star/photosphere.md``.

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import csv
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from proteus.utils.constants import L_sun

pytestmark = [pytest.mark.slow, pytest.mark.timeout(1200)]

ROOT = Path(__file__).parents[2]
DATA = ROOT / 'tests' / 'validation' / 'data' / 'star_light'
AU_CM = 1.495978707e13
PC_CM = 3.0856775814913673e18


# ---------------------------------------------------------------------------
# A star of a run
# ---------------------------------------------------------------------------


@pytest.fixture
def make_run(request):
    """Factory of a PROTEUS object with a star of an evolution track, ready for its stellar step."""

    def make(
        mass,
        source='phoenix',
        name=None,
        age_now=4.567,
        starspec=0.0,
        orbit=1.0,
        tracks='spada',
    ):
        from proteus import Proteus
        from proteus.star.wrapper import init_star
        from proteus.utils.coupler import ZeroHelpfileRow

        # SOCRATES reads file names of at most 132 bytes, so the output is not under tmp_path
        folder = tempfile.TemporaryDirectory(prefix='star')
        request.addfinalizer(folder.cleanup)
        run = Proteus(config_path=str(ROOT / 'input' / 'dummy.toml'))
        cfg = run.config
        cfg.params.out.path, cfg.params.offline = folder.name + '/out', True
        cfg.params.dt.starspec, cfg.params.dt.starinst = starspec, 0.0
        cfg.star.module, cfg.star.mass = 'mors', mass
        cfg.star.mors.star_name, cfg.star.mors.spectrum_source = name, source
        cfg.star.mors.age_now, cfg.star.mors.tracks = age_now, tracks
        run.init_directories()
        Path(run.directories['output/data']).mkdir(parents=True, exist_ok=True)
        run.loops = {'total': 0}
        run.hf_row = ZeroHelpfileRow()
        run.hf_row.update(semimajorax=orbit * AU_CM / 100, eccentricity=0.0)
        init_star(run)
        return run

    return make


def _step(run, age):
    """Run the stellar step at the star age `age` [yr]. Returns whether it made a new spectrum."""
    run.hf_row.update(Time=age, age_star=age)
    new = run._run_stellar_step()
    run.loops['total'] += 1
    return new


def _file(run, age):
    """Wavelength [nm] and flux [erg s-1 cm-2 nm-1] in the spectrum file written at `age` [yr]."""
    return np.loadtxt(f'{run.directories["output/data"]}/{age:.0f}.sflux', skiprows=1).T


def _spectrum(run, age):
    """Spectrum file at `age` [yr], written by the stellar step."""
    _step(run, age)
    return _file(run, age)


def _teff(run, age):
    """Effective temperature [K] of the Spada track at `age` [yr]."""
    return float(run.stellar_track.Value(age / 1e6, 'Teff'))


def _luminosity(run, age):
    """Luminosity [erg s-1] of the track at `age` [yr]."""
    if run.config.star.mors.tracks == 'spada':
        return float(run.stellar_track.Value(age / 1e6, 'Lbol'))
    return float(run.stellar_track.BaraffeLuminosity(age)) * L_sun * 1e7  # W to erg s-1


# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------


@lru_cache
def _table(name):
    """Columns of a reference table as arrays; text columns stay text."""
    with open(DATA / name) as handle:
        rows = list(csv.DictReader(line for line in handle if not line.startswith('#')))
    out = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        try:
            out[key] = np.array(values, dtype=float)
        except ValueError:
            out[key] = np.array(values)
    return out


ZERO_POINT = {'B': 6.132683e-08, 'V': 3.627081e-08, 'K': 4.269310e-10}  # erg s-1 cm-2 nm-1


def _mag(wl, fl, band):
    """Magnitude of a spectrum in the band B, V or K (2MASS Ks), against Vega."""
    table = _table('filters.csv')
    use = table['band'] == band
    response = np.interp(wl, table['wavelength_nm'][use], table['response'][use], 0, 0)
    mean = np.trapezoid(response * fl, wl) / np.trapezoid(response, wl)
    return -2.5 * np.log10(mean / ZERO_POINT[band])


@lru_cache
def _sun_offset(red):
    """Observed colour of the Sun minus that of the observed solar spectrum, B-V or V-Ks [mag].

    B-V = 0.653 from Ramirez et al. (2012), https://doi.org/10.1088/0004-637X/752/1/5;
    V-Ks = 1.560 from Casagrande et al. (2012), https://doi.org/10.1088/0004-637X/761/1/16.
    """
    from proteus.data import STELLAR_SPECTRA_SOLAR, dataset_dir
    from proteus.utils.data import GetFWLData

    path = dataset_dir(STELLAR_SPECTRA_SOLAR, data_root=GetFWLData()) / 'sun.txt'
    wl, fl = np.loadtxt(path, usecols=(0, 1)).T
    blue, observed = {'V': ('B', 0.653), 'K': ('V', 1.560)}[red]
    return observed - (_mag(wl, fl, blue) - _mag(wl, fl, red))


def _colour(wl, fl, red):
    """B-V (`red` = 'V') or V-Ks ('K') [mag], on the scale where the Sun has its observed colour."""
    return _mag(wl, fl, {'V': 'B', 'K': 'V'}[red]) - _mag(wl, fl, red) + _sun_offset(red)


def _black_body(wl, teff):
    """Black body at the stellar surface [erg s-1 cm-2 nm-1], `wl` in nm."""
    x = 1.438776877e7 / (wl * teff)
    return 3.741771852e19 / wl**5 / np.expm1(x)


def _legend(fig, ax, **options):
    """Put the legend of `ax` above it, and check that it covers no axis, line or label."""
    fig.tight_layout()
    legend = ax.legend(loc='lower center', bbox_to_anchor=(0.45, 1.01), **options)
    fig.tight_layout()
    fig.canvas.draw()
    legend.set_in_layout(False)
    assert not legend.get_window_extent().overlaps(ax.get_tightbbox())
    legend.set_in_layout(True)


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_light_in_the_file_is_the_luminosity_of_the_track(make_run, validation_plot):
    """The integral of the spectrum file is L / (4 pi a^2) within 1e-6 for 5 stars at 6 ages.

    The luminosity L comes from the track itself, and F_ins of the same row agrees with it. The
    star of 0.2 solar masses has a Baraffe track, the others have Spada tracks.
    """
    ages, curves = (5e6, 1e7, 5e7, 1e8, 1e9, 4.567e9), {}
    masses, kinds = (0.1, 0.2, 0.6, 1.0, 1.2), ('spada', 'baraffe', 'spada', 'spada', 'spada')
    for mass, tracks in zip(masses, kinds):
        run, total = make_run(mass, tracks=tracks), []
        for age in ages:
            wl, fl = _spectrum(run, age)
            total.append(np.trapezoid(fl, wl))
            flux = _luminosity(run, age) / (4 * np.pi * AU_CM**2)
            assert total[-1] == pytest.approx(flux, rel=1e-6), (mass, age)
            assert run.hf_row['F_ins'] == pytest.approx(flux * 1e-3, rel=1e-6), (mass, age)
            assert wl[-1] == pytest.approx(1e6, rel=1e-6) and fl.min() >= 0
        fine = np.geomspace(ages[0], ages[-1], 60)
        lum = [_luminosity(run, age) for age in fine]
        curves[mass] = fine, np.array(lum) / (4e3 * np.pi * AU_CM**2), np.array(total) * 1e-3

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.0, 4.8))
        for mass, (fine, track, total) in curves.items():
            (line,) = ax.loglog(fine / 1e6, track)
            ax.loglog(np.array(ages) / 1e6, total, 'o', color=line.get_color(), label=f'{mass}')
        ax.set(xlabel='Age [Myr]', ylabel='Light at 1 au [W m$^{-2}$]')
        _legend(fig, ax, ncols=5, title=r'Mass [M$_\odot$]')
        return fig

    validation_plot(figure, 'star_photosphere_total_light')


def _colour_of_young_stars(teff):
    """V-Ks [mag] of stars of 5 to 30 Myr at `teff` [K], Pecaut & Mamajek (2013), Table 6."""
    table = _table('pecaut_mamajek_2013_table6.csv')
    return np.interp(teff, table['teff_K'][::-1], table['V_Ks'][::-1])


def _colours(runs, age):
    """V-Ks [mag] of each star at `age` [yr]."""
    return np.array([_colour(*_spectrum(run, age), 'K') for run in runs])


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_star_of_10_myr_has_the_colour_of_real_young_stars(make_run, validation_plot):
    """V-Ks at 10 Myr agrees within 0.10 mag with Pecaut & Mamajek (2013), Table 6, at the Teff
    of the track, for 6 stars of 0.1 to 1.2 solar masses. The colour of the same stars today
    misses it by more than 0.2 mag, so the test can tell the two apart."""
    runs = [make_run(mass) for mass in (0.1, 0.4, 0.6, 0.8, 1.0, 1.2)]
    table = _table('pecaut_mamajek_2013_table6.csv')
    teff = np.array([_teff(run, 1e7) for run in runs])
    colour = _colours(runs, 1e7)
    published = _colour_of_young_stars(teff)
    np.testing.assert_allclose(colour, published, atol=0.10, rtol=0)
    today = _colours(runs, 4.567e9)
    assert np.abs(today - published).min() > 0.2

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.0, 4.8))
        use = (table['teff_K'] > 2800) & (table['teff_K'] < 6200)
        (line,) = ax.plot(
            table['teff_K'][use], table['V_Ks'][use], label='Pecaut & Mamajek (2013)'
        )
        ax.errorbar(teff, published, 0.10, fmt='none', color=line.get_color(), capsize=3)
        ax.plot(teff, colour, 'o', ms=4, label='10 Myr')
        ax.plot(teff, today, 'x', ms=6, label='4.6 Gyr, same star')
        ax.set(xlabel=r'$T_\mathrm{eff}$ at 10 Myr [K]', ylabel='V $-$ K$_s$ [mag]')
        _legend(fig, ax, ncols=3, columnspacing=1.2)
        return fig

    validation_plot(figure, 'star_photosphere_colour_10_myr')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_star_of_100_myr_has_the_colours_of_the_pleiades(make_run, validation_plot):
    """B-V and V-K at 100 Myr agree within 0.10 mag with the single-star sequence of the Pleiades
    (Kamai et al. 2014, Table 2) at the V magnitude of the model, for 0.6 to 1.2 solar masses;
    1 solar mass today has the observed B-V and V-Ks of the Sun.

    Distance 136.2 pc (Melis et al. 2014), E(B-V) = 0.04, A_V = 3.1 E(B-V), E(V-K) = 2.75 E(B-V).
    """
    table, e_bv, stars = _table('kamai_2014_table2.csv'), 0.04, []
    masses = (0.6, 0.8, 1.0, 1.2)
    for mass in masses:
        run = make_run(mass)
        wl, fl = _spectrum(run, 1e8)
        v = _mag(wl, fl * (AU_CM / (136.2 * PC_CM)) ** 2, 'V') + 3.1 * e_bv
        b_v = np.interp(v, table['V'], table['B_V']) - e_bv
        v_k = np.interp(v, table['V'], table['V_K']) - 2.75 * e_bv
        stars.append((v, _colour(wl, fl, 'V'), _colour(wl, fl, 'K'), b_v, v_k))
        assert stars[-1][1:3] == pytest.approx((b_v, v_k), abs=0.10), mass
        if mass == 1:
            sun = _spectrum(run, 4.567e9)
            assert _colour(*sun, 'V') == pytest.approx(0.653, abs=0.10)
            assert _colour(*sun, 'K') == pytest.approx(1.560, abs=0.10)
    stars = np.array(stars).T

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.4))
        red = {'B_V': e_bv, 'V_K': 2.75 * e_bv}
        use = (table['V'] > stars[0].min() - 0.5) & (table['V'] < stars[0].max() + 0.5)
        for ax, key, i in zip(axes, red, (1, 2)):
            (line,) = ax.plot(table['V'][use], table[key][use] - red[key], label='Pleiades')
            ax.errorbar(
                stars[0], stars[i + 2], 0.10, fmt='none', color=line.get_color(), capsize=3
            )
            ax.plot(stars[0], stars[i], 'o', ms=4, label='model, 100 Myr')
            ax.set(xlabel='V [mag]', ylabel=key.replace('_', ' $-$ ') + ' [mag]')
        fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncols=2)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        return fig

    validation_plot(figure, 'star_photosphere_pleiades')
    _plot_colour_over_age(make_run, validation_plot, dict(zip(masses, stars[4])))


def _plot_colour_over_age(make_run, validation_plot, pleiades):
    """Plot V-Ks from 3 Myr to today for 6 stars, with the published colours at 10 and 100 Myr;
    `pleiades` maps mass [M_sun] to V-K [mag] at 100 Myr."""
    ages = np.append(np.geomspace(3e6, 4e9, 60), 4.567e9)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.0, 5.4))
        for mass in (0.1, 0.4, 0.6, 0.8, 1.0, 1.2):
            light = make_run(mass).star_light
            colour = np.array([_colour(*light.spectrum(age), 'K') for age in ages])
            young = _colour_of_young_stars(light.state(1e7).teff)
            (line,) = ax.plot(ages / 1e6, colour, label=f'{mass}')
            style = {'color': line.get_color(), 'mfc': 'none', 'ms': 8, 'ls': 'none'}
            ax.plot(ages[[0, -1]] / 1e6, [colour[-1]] * 2, ':', lw=1.2, color=line.get_color())
            ax.plot(10, young, 'o', **style)
            if mass in pleiades:
                ax.plot(100, pleiades[mass], 's', **style)
        ax.set(xscale='log', xlabel='Age [Myr]', ylabel='V $-$ K$_s$ [mag]')
        _legend(fig, ax, ncols=6, columnspacing=1.0, title=r'Mass [M$_\odot$]')
        return fig

    validation_plot(figure, 'star_photosphere_colour_over_age')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_young_sun_agrees_with_claire_et_al(make_run, validation_plot):
    """The flux of the young Sun over that of the Sun today agrees within 2 % with the spectra of
    Claire et al. (2012), https://doi.org/10.1088/0004-637X/757/1/95, in 11 bands from 300 to
    2390 nm, 3.8, 1.8 and 0.6 Gyr ago."""
    from proteus.data import STELLAR_SPECTRA_SOLAR, dataset_dir
    from proteus.utils.data import GetFWLData

    edges = np.array([300, 350, 400, 450, 500, 600, 700, 850, 1000, 1300, 1700, 2390.0])
    folder = dataset_dir(STELLAR_SPECTRA_SOLAR, data_root=GetFWLData())

    def light(wl, fl):
        total = np.append(0.0, np.cumsum(0.5 * (fl[1:] + fl[:-1]) * np.diff(wl)))
        return np.diff(np.interp(edges, wl, total))

    run = make_run(1.0, source='solar', name='sunmodern', age_now=4.56)
    now = light(*_spectrum(run, 4.56e9))
    claire_now = light(*np.loadtxt(folder / 'SunModern.txt', usecols=(0, 1)).T)
    ratios = {}
    for name, ago in (('Sun3.8Ga', 3.8e9), ('Sun1.8Ga', 1.8e9), ('Sun0.6Ga', 0.6e9)):
        claire = light(*np.loadtxt(folder / f'{name}.txt', usecols=(0, 1)).T) / claire_now
        ratio = light(*_spectrum(run, 4.56e9 - ago)) / now
        np.testing.assert_allclose(ratio, claire, rtol=0.02, err_msg=name)
        ratios[f'{ago / 1e9} Gyr ago'] = ratio, claire
    # One factor for all wavelengths does not pass: the oldest Sun has another colour.
    assert np.ptp(ratios['3.8 Gyr ago'][1]) > 0.05

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.0, 4.8))
        middle = np.sqrt(edges[1:] * edges[:-1])
        for name, (ratio, claire) in ratios.items():
            (line,) = ax.plot(middle, claire)
            ax.errorbar(
                middle, ratio, 0.02 * ratio, fmt='o', ms=4, color=line.get_color(), label=name
            )
        ax.set(xscale='log', xlabel='Wavelength [nm]', ylabel='Flux over the flux today')
        ax.set_xticks([300, 500, 1000, 2000], ['300', '500', '1000', '2000'])
        ax.minorticks_off()
        _legend(fig, ax, ncols=3, columnspacing=1.2)
        return fig

    validation_plot(figure, 'star_photosphere_young_sun')


def _share_above(wl, fl):
    """Share of the light above 2500 nm."""
    total = np.append(0.0, np.cumsum(0.5 * (fl[1:] + fl[:-1]) * np.diff(wl)))
    return 1 - np.interp(2500.0, wl, total) / total[-1]


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_light_above_2500_nm_is_that_of_the_star_at_every_orbit(make_run, validation_plot):
    """The share of the light above 2.5 um is the same at 0.1 and 1 Earth flux within 1e-6. For 1
    solar mass it is 3.6 % today (3.2 % in the observed solar spectrum) and 7.6 % at 10 Myr,
    within 0.5 % of all light; a black body of the Teff of the track gives nearly the same.

    Cool stars of 10 Myr have there what the PHOENIX spectrum of the young star leaves of its
    light sigma Teff^4 below 2.5 um: 14.8 % for 0.1 and 9.9 % for 0.8 solar masses.
    """
    near, far = make_run(1.0), make_run(1.0, orbit=10**0.5)
    ages, wl = np.array([3e6, 1e7, 3e7, 1e8, 1e9, 4.567e9]), np.geomspace(100.0, 1e6, 20000)
    files = [[_spectrum(run, age) for age in ages] for run in (near, far)]
    light = [[np.trapezoid(fl, wl) for wl, fl in run] for run in files]
    np.testing.assert_allclose(light[1], np.array(light[0]) / 10, rtol=1e-6)
    shares = [[_share_above(*file) for file in run] for run in files]
    np.testing.assert_allclose(shares[1], shares[0], rtol=1e-6)
    assert shares[0][1] == pytest.approx(0.076, abs=0.005)
    assert shares[0][-1] == pytest.approx(0.036, abs=0.005)
    for mass, share in ((0.1, 0.148), (0.8, 0.099)):
        run = make_run(mass)
        star = run.star_light.state(1e7)
        grid_wl, surface = run.star_light.grid.spectrum(star.teff, star.logg)
        below = np.trapezoid(surface, grid_wl)
        rest = 1 - below / (5.670374419e-5 * star.teff**4)
        assert rest == pytest.approx(share, abs=5e-4)
        assert _share_above(*_spectrum(run, 1e7)) == pytest.approx(rest, abs=0.005), mass
    black = [_share_above(wl, _black_body(wl, _teff(near, age))) for age in ages]
    np.testing.assert_allclose(shares[0], black, atol=0.01, rtol=0)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.0, 4.8))
        fine = np.geomspace(ages[0], ages[-1], 60)
        teff = [_teff(near, age) for age in fine]
        ax.plot(fine / 1e6, [100 * _share_above(wl, _black_body(wl, t)) for t in teff])
        ax.lines[0].set_label('black body')
        ax.plot(ages / 1e6, 100 * np.array(shares[0]), 'o', ms=9, mfc='none', label='1 au')
        ax.plot(ages / 1e6, 100 * np.array(shares[1]), 'x', ms=5, label='3.16 au')
        ax.set(xscale='log', xlabel='Age [Myr]', ylabel=r'Light above 2.5 $\mu$m [%]')
        ax.set_ylim(0, None)
        _legend(fig, ax, ncols=3, columnspacing=1.2)
        return fig

    validation_plot(figure, 'star_photosphere_light_above_2500_nm')


@pytest.mark.physics_invariant
def test_the_light_above_2500_nm_barely_depends_on_the_age_of_the_known_spectrum(make_run):
    """A PHOENIX star of 1 solar mass has at 30 Myr and at 1 Gyr the same light above 2.5 um within
    2 %, or 0.1 % of all light, whether its known spectrum is that of 10 Myr or of 4.567 Gyr."""
    runs = [make_run(1.0, age_now=age) for age in (0.01, 4.567)]
    for age in (3e7, 1e9):
        light = [_share_above(*_spectrum(run, age)) for run in runs]
        assert light[0] == pytest.approx(light[1], rel=0.02, abs=0), age
        assert light[0] == pytest.approx(light[1], rel=0, abs=1e-3), age


@pytest.mark.physics_invariant
def test_a_phoenix_star_at_10_myr_has_the_library_spectrum_of_that_age(make_run):
    """The light at 10 Myr of a star whose known spectrum is that of 4.567 Gyr agrees with the
    PHOENIX spectrum at the Teff and log g of 10 Myr: the share of the light below 2.5 um within
    2e-4 in each of 6 wide bands, and the light in 60 narrow bands within 2 % (3.5 % in the first).
    The colour of today misses the first limit by a factor of more than 10."""
    wide = np.array([300.1, 400, 500, 700, 1000, 1500, 2499.7])
    narrow = np.geomspace(300.1, 2499.7, 61)

    def shares(wl, fl, edges):
        total = np.append(0.0, np.cumsum(0.5 * (fl[1:] + fl[:-1]) * np.diff(wl)))
        return np.diff(np.interp(edges, wl, total)) / np.ptp(
            np.interp(edges[[0, -1]], wl, total)
        )

    for mass in (0.1, 0.3, 0.6, 0.8, 1.0, 1.2):
        light = make_run(mass).star_light
        star = light.state(1e7)
        library = light.grid.spectrum(star.teff, star.logg)
        young, today = light.spectrum(1e7), light.spectrum(4.567e9)
        assert np.abs(shares(*young, wide) - shares(*library, wide)).max() < 2e-4, mass
        assert np.abs(shares(*today, wide) - shares(*library, wide)).max() > 2e-3, mass
        error = np.abs(shares(*young, narrow) / shares(*library, narrow) - 1)
        assert error[0] < 0.035 and error[1:].max() < 0.02, mass


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_spectrum_today_is_the_observed_one_times_one_number(make_run, validation_plot):
    """At `age_now` the light of the Sun is the observed solar spectrum times one number, within
    1e-12, so no wavelength of an observed star changes its share."""
    from proteus.data import STELLAR_SPECTRA_SOLAR, dataset_dir
    from proteus.utils.data import GetFWLData

    run = make_run(1.0, source='solar', name='sun')
    run.hf_row.update(star_spec_age=4.567e9, star_spec_dist=AU_CM / 100)
    run._set_stellar_spectrum()
    wl, fl = run.star_wl, run.star_fl
    folder = dataset_dir(STELLAR_SPECTRA_SOLAR, data_root=GetFWLData())
    observed = np.loadtxt(folder / 'sun.txt', usecols=(0, 1)).T
    np.testing.assert_array_equal(wl, observed[0])
    ratio = fl / observed[1]
    np.testing.assert_allclose(ratio, np.median(ratio), rtol=1e-12)
    # The Spada track has 1.08 solar luminosities at this age
    assert np.median(ratio) == pytest.approx(1.075, abs=0.005)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.0, 4.8))
        shown = np.unique(
            np.searchsorted(wl, np.geomspace(wl[0], wl[-1], 50)).clip(0, wl.size - 1)
        )
        ax.plot(wl[shown], ratio[shown], 'o', ms=3, label='spectrum in the run')
        ax.axhline(1.0, ls='--', lw=1, label='observed spectrum')
        ax.set(xscale='log', xlabel='Wavelength [nm]', ylabel='Flux over the observed flux')
        ax.set_ylim(0.95, 1.15)
        _legend(fig, ax, ncols=2, columnspacing=1.2)
        return fig

    validation_plot(figure, 'star_photosphere_sun_today')


def _shares(wl, fl, table):
    """Share of the light in each spectral band; light outside all bands goes to the outer ones."""
    total = np.append(0.0, np.cumsum(0.5 * (fl[1:] + fl[:-1]) * np.diff(wl)))
    lo, hi = table['lo_nm'].copy(), table['hi_nm'].copy()
    lo[np.argmin(lo)], hi[np.argmax(hi)] = 0.0, np.inf
    return (np.interp(hi, wl, total) - np.interp(lo, wl, total)) / total[-1]


def _absorbed_light_error(make_run, table, mass, start):
    """Largest error of the absorbed light over the light at the top of the atmosphere, from the
    age `start` [yr] to 1 Gyr: with the update rule, and with an update each 0.1 Gyr alone."""
    held = make_run(mass, starspec=1e8)
    light = held.star_light
    ages = np.append(np.geomspace(start, 2e8, 90), np.geomspace(2.2e8, 1e9, 12)).round()
    rule, alone, updates, age_alone = 0.0, 0.0, 0, -np.inf
    for age in ages:
        new = table['refl'] @ _shares(*light.spectrum(age), table)
        if _step(held, age):
            updates += 1
            last = table['refl'] @ _shares(held.star_wl, held.star_fl, table)
        if age - age_alone >= 1e8:
            age_alone, last_alone = age, new
        rule = max(rule, np.abs(new - last).max())
        alone = max(alone, np.abs(new - last_alone).max())
    assert 10 <= updates <= 60, (mass, start)
    return rule, alone


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_update_rule_keeps_the_absorbed_light(make_run, validation_plot):
    """From 3 or 10 Myr to 1 Gyr, the light that 24 planet states absorb with the spectrum of the
    last update differs by at most 1.5 % of the light at the top of the atmosphere from that with
    a new spectrum at each age. An update each 0.1 Gyr alone misses that limit for each star.

    The states are clear AGNI columns with Rayleigh scattering, solved for each spectral band
    (``reflected_share.npz``), of 4 gas mixtures, 10 to 1000 bar, 300 and 1700 K.
    """
    table, masses, starts = (
        np.load(DATA / 'reflected_share.npz'),
        (0.1, 0.4, 0.8, 1.2),
        (3e6, 1e7),
    )
    error = np.array(
        [[_absorbed_light_error(make_run, table, m, start) for m in masses] for start in starts]
    )
    rule, alone = error[..., 0], error[..., 1]
    assert rule.max() <= 0.015
    assert alone.min() > 0.015

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.0, 4.8))
        for i, start in enumerate(starts):
            name = f'from {start / 1e6:.0f} Myr'
            (line,) = ax.plot(masses, 100 * alone[i], 'x--', label=f'each 0.1 Gyr, {name}')
            ax.plot(masses, 100 * rule[i], 'o-', color=line.get_color(), label=f'rule, {name}')
        ax.axhline(1.5, ls=':', lw=1.2, label='limit of the test')
        ax.set(xlabel=r'Stellar mass [M$_\odot$]', ylabel='Largest error [% of the light]')
        ax.set(yscale='log')
        _legend(fig, ax, ncols=2, columnspacing=1.2)
        return fig

    validation_plot(figure, 'star_photosphere_update_rule')


@pytest.mark.physics_invariant
def test_a_resumed_run_writes_the_same_spectra(make_run):
    """A run stopped between two updates of the spectrum and resumed has the same light at each
    row as the run in one go, and writes the same bytes at the same rows, for a star that needs
    updates between the time intervals."""
    ages = np.geomspace(1e7, 3e7, 40).round()
    whole = make_run(1.0, starspec=1e8)
    rows, light = [], []
    for age in ages:
        _step(whole, age)
        rows.append(dict(whole.hf_row))
        light.append(whole.star_fl)
    spec = [row['star_spec_time'] for row in rows]
    stop = next(i for i in range(4, len(spec) - 1) if spec[i - 1] == spec[i] == spec[i + 1])
    resumed = make_run(1.0, starspec=1e8)
    resumed.hf_row, resumed.loops['total'] = dict(rows[stop]), stop + 1
    for i in range(stop + 1, len(ages)):
        _step(resumed, ages[i])
        for key in ('star_spec_time', 'F_ins'):
            assert resumed.hf_row[key] == rows[i][key]
        np.testing.assert_array_equal(resumed.star_fl, light[i])
    folders = [Path(run.directories['output/data']) for run in (whole, resumed)]
    late = {f.name for f in folders[0].glob('*.sflux') if int(f.stem) > ages[stop]}
    assert len(late) >= 3
    assert late == {f.name for f in folders[1].glob('*.sflux') if int(f.stem) > ages[stop]}
    for name in late:
        assert (folders[0] / name).read_bytes() == (folders[1] / name).read_bytes()
