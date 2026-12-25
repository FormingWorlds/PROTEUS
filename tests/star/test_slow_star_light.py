"""Validation of the light that a planet of a run gets from its star, with real spectra and tracks.

Source under test: ``src/proteus/star/wrapper.py`` and the stellar step of the main loop, which
write the ``.sflux`` file from the spectra of ``mors.StarLight``. Invariants: the light in the file
is the bolometric flux of the track; the share of the light above 2.5 um does not depend on the
orbit; the light that a planet absorbs follows the star between two updates; a resumed run writes
the same files. See ``docs/Validation/star/star_light.md``.

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from proteus.utils.constants import L_sun

pytestmark = [pytest.mark.slow, pytest.mark.timeout(1200)]

ROOT = Path(__file__).parents[2]
DATA = ROOT / 'tests' / 'validation' / 'data' / 'star_light'
AU_CM = 1.495978707e13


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
    return np.loadtxt(f'{run.directories["output/data"]}/{age:.0f}p000.sflux', skiprows=1).T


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


def _black_body(wl, teff):
    """Black body at the stellar surface [erg s-1 cm-2 nm-1], `wl` in nm."""
    x = 1.438776877e7 / (wl * teff)
    return 3.741771852e19 / wl**5 / np.expm1(x)


def _legend(fig, ax, **options):
    """Put the legend of `ax` above it, and check that it covers no line, tick or axis label.

    The ticks and the label of each axis are measured on their own, because `ax.get_tightbbox`
    leaves out a label that is longer than its axis in some versions of matplotlib."""
    fig.tight_layout()
    legend = ax.legend(loc='lower center', bbox_to_anchor=(0.45, 1.01), **options)
    fig.tight_layout()
    fig.canvas.draw()
    boxes = [ax.get_window_extent(), ax.xaxis.get_tightbbox(), ax.yaxis.get_tightbbox()]
    assert not legend.get_window_extent().count_overlaps(boxes)


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
@pytest.mark.parametrize('mass, tracks', [(0.2, 'baraffe'), (1.0, 'spada')])
def test_the_light_in_the_file_is_the_luminosity_of_the_track(make_run, mass, tracks):
    """The integral of the spectrum file is L / (4 pi a^2) within 1e-6 at 3 ages, with L from the
    track itself. F_ins of the same row agrees with it."""
    if tracks == 'baraffe':  # the CI data set holds the Spada tracks only
        from proteus.utils.data import download_stellar_tracks

        download_stellar_tracks('Baraffe')
    run = make_run(mass, tracks=tracks, orbit=0.3)
    for age in (5e6, 1e8, 4.567e9):
        wl, fl = _spectrum(run, age)
        flux = _luminosity(run, age) / (4 * np.pi * (0.3 * AU_CM) ** 2)
        assert np.trapezoid(fl, wl) == pytest.approx(flux, rel=1e-6), age
        assert run.hf_row['F_ins'] == pytest.approx(flux * 1e-3, rel=1e-6), age
        assert wl[-1] == pytest.approx(1e6, rel=1e-6) and fl.min() >= 0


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
        star = run.star_light.state(10.0)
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

    validation_plot(figure, 'star_light_above_2500_nm')


@pytest.mark.physics_invariant
def test_the_light_above_2500_nm_barely_depends_on_the_age_of_the_known_spectrum(make_run):
    """A PHOENIX star of 1 solar mass has at 30 Myr and at 1 Gyr the same light above 2.5 um within
    2 %, or 0.1 % of all light, whether its known spectrum is that of 10 Myr or of 4.567 Gyr."""
    runs = [make_run(1.0, age_now=age) for age in (0.01, 4.567)]
    for age in (3e7, 1e9):
        light = [_share_above(*_spectrum(run, age)) for run in runs]
        assert light[0] == pytest.approx(light[1], rel=0.02, abs=0), age
        assert light[0] == pytest.approx(light[1], rel=0, abs=1e-3), age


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
        new = table['refl'] @ _shares(*light.spectrum(age / 1e6), table)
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
        ax.set(xlabel=r'Stellar mass [M$_\odot$]', ylabel='Largest error [%]')
        ax.set(yscale='log')
        _legend(fig, ax, ncols=2, columnspacing=1.2)
        return fig

    validation_plot(figure, 'star_light_update_rule')


@pytest.mark.physics_invariant
def test_a_resumed_run_writes_the_same_spectra(make_run):
    """A run stopped between two updates of the spectrum and resumed from its output folder has
    the same light at each row as the run in one go, and ends with the same spectrum files, byte
    for byte. The resume removes the spectra after its row, and restores the one of its row."""
    from proteus.utils import archive
    from proteus.utils.coupler import (
        GetHelpfileKeys,
        ReadHelpfileFromCSV,
        WriteHelpfileToCSV,
        select_resumable_snapshot,
    )
    from proteus.utils.helper import spectrum_files

    def spectra(run):
        files = [Path(p) for _, p in spectrum_files(run.directories['output/data'])]
        return {p.name: p.read_bytes() for p in files}

    ages = np.geomspace(1e7, 3e7, 40).round()
    whole = make_run(1.0, starspec=1e8)
    rows, light, files = [], [], []
    for age in ages:
        _step(whole, age)
        rows.append(dict(whole.hf_row))
        light.append(whole.star_fl)
        files.append(sorted(spectra(whole)))
    spec = [row['star_spec_time'] for row in rows]
    stop = next(i for i in range(4, len(spec) - 1) if spec[i - 1] == spec[i] == spec[i + 1])

    # Resume in a copy of the finished output folder with the helpfile cut to the row `stop`
    resumed = make_run(1.0, starspec=1e8)
    output = resumed.directories['output']
    shutil.copytree(whole.directories['output'], output, dirs_exist_ok=True)
    WriteHelpfileToCSV(output, pd.DataFrame(rows[: stop + 1], columns=GetHelpfileKeys()))
    hf_all = ReadHelpfileFromCSV(output)
    archive.extract_latest(resumed.directories['output/data'])
    hf_all, _ = select_resumable_snapshot(
        output, hf_all, require_atm=False, interior_module='dummy'
    )
    assert len(hf_all) == stop + 1
    assert sorted(spectra(resumed)) == files[stop]
    resumed.hf_row, resumed.loops['total'] = hf_all.iloc[-1].to_dict(), len(hf_all)
    for i in range(stop + 1, len(ages)):
        _step(resumed, ages[i])
        for key in ('star_spec_time', 'F_ins'):
            assert resumed.hf_row[key] == rows[i][key]
        np.testing.assert_array_equal(resumed.star_fl, light[i])
    assert len(files[-1]) >= len(files[stop]) + 2
    assert spectra(resumed) == spectra(whole)
