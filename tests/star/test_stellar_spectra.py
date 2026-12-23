"""Tests of the choice of the stellar spectrum: the PHOENIX grid point and file name, the download
of a PHOENIX grid (faked), and the source that ``init_star`` takes (solar, MUSCLES, a file, PHOENIX).

They run offline and without the real mors module.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.star.conftest import TOY_WL, ToyTrack, toy_surface

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


# Helpers


def _write_spectrum_file(path: Path, wl=(100.0, 200.0), fl=(1.0, 2.0)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.column_stack([np.array(wl), np.array(fl)]))


def _make_handler_for_init_star(
    tmp_path: Path,
    *,
    spectrum_source,
    star_name='gj 876',
    tracks='baraffe',
    star_path=None,
    offline=True,
):
    mors = SimpleNamespace(
        star_path=star_path,
        star_name=star_name,
        spectrum_source=spectrum_source,
        tracks=tracks,
        age_now=4.6,  # Gyr
        rot_pcntle=50.0,
        rot_period=None,
        phoenix_FeH=0.0,
        phoenix_alpha=0.0,
        phoenix_Teff=None,
        phoenix_radius=None,
        phoenix_log_g=None,
    )
    star = SimpleNamespace(module='mors', mass=1.0, mors=mors, bol_scale=1.0)
    params = SimpleNamespace(offline=offline)
    config = SimpleNamespace(star=star, params=params)

    outdir = tmp_path / 'out'
    (outdir / 'data').mkdir(parents=True, exist_ok=True)

    handler = SimpleNamespace(
        config=config,
        directories={
            'fwl': str(tmp_path),
            'output': str(outdir),
            'output/data': str(outdir / 'data'),
        },
    )
    return handler


# phoenix_helper.py tests


@pytest.mark.unit
def test_phoenix_param_zero_formatting():
    """``phoenix_param(0.0)`` formats FeH as ``'-0.0'`` and alpha as
    ``'+0.0'``. The asymmetric sign convention matches the PHOENIX
    filename grid layout, where these two strings index distinct files.
    """
    from proteus.utils.phoenix_helper import phoenix_param

    assert phoenix_param(0.0, kind='FeH') == '-0.0'
    assert phoenix_param(0.0, kind='alpha') == '+0.0'


@pytest.mark.unit
def test_phoenix_to_grid_snaps_to_nearest():
    """``phoenix_to_grid`` snaps off-grid (FeH, alpha, Teff, logg)
    requests to the nearest tabulated PHOENIX grid value. Off-grid
    inputs like Teff=5873 land on the nearest 100-K node (5900 K).
    """
    from proteus.utils.phoenix_helper import phoenix_to_grid

    grid = phoenix_to_grid(FeH=-0.12, alpha=0.33, Teff=5873, logg=4.62)
    assert grid['FeH'] == pytest.approx(0.0, abs=1e-12)
    assert grid['alpha'] == pytest.approx(0.4)
    assert grid['Teff'] == pytest.approx(5900.0, rel=1e-12)
    assert grid['logg'] == pytest.approx(4.5, rel=1e-12)


@pytest.mark.unit
def test_phoenix_to_grid_disallows_alpha_when_feh_positive(caplog):
    """
    Use FeH that snaps to +0.5 so alpha is not allowed.
    (FeH=+0.2 would snap to 0.0, and then alpha *is* allowed.)
    """
    from proteus.utils.phoenix_helper import phoenix_to_grid

    caplog.set_level('WARNING')
    grid = phoenix_to_grid(FeH=+0.4, alpha=0.6, Teff=5800, logg=4.5)

    assert grid['FeH'] == pytest.approx(0.5, rel=1e-12)
    assert grid['alpha'] == pytest.approx(0.0, abs=1e-12)
    assert any('using [alpha/M]=0.0' in rec.message for rec in caplog.records)


@pytest.mark.unit
def test_phoenix_filename_format():
    """``phoenix_filename`` produces the canonical PHOENIX file naming
    pattern ``LTE_T<T>_logg<g>_FeH<x>_alpha<y>_phoenixMedRes_R05000.txt``
    used by the downloader and the FWL_DATA tree.
    """
    from proteus.utils.phoenix_helper import phoenix_filename

    name = phoenix_filename(Teff=2300, logg=1.0, FeH=0.0, alpha=0.0)
    assert name == 'LTE_T02300_logg1.00_FeH-0.0_alpha+0.0_phoenixMedRes_R05000.txt'
    # Discrimination: the Teff field is zero-padded to 5 digits, and a
    # different (Teff, logg, FeH, alpha) tuple must produce a distinct
    # filename with the same template. A regression that hard-coded the
    # T or logg slot (e.g. always 'T02300' or 'logg1.00') would fail here.
    other = phoenix_filename(Teff=5800, logg=4.5, FeH=0.5, alpha=0.2)
    assert other == 'LTE_T05800_logg4.50_FeH+0.5_alpha+0.2_phoenixMedRes_R05000.txt'
    assert other != name


# star/phoenix.py tests


def _grid_handler(tmp_path, *, offline, FeH=0.0, alpha=0.0):
    """Handler with the config fields and directories that `phoenix_grid` reads."""
    mors_cfg = SimpleNamespace(phoenix_FeH=FeH, phoenix_alpha=alpha)
    config = SimpleNamespace(
        star=SimpleNamespace(mors=mors_cfg), params=SimpleNamespace(offline=offline)
    )
    (tmp_path / 'out').mkdir(exist_ok=True)
    return SimpleNamespace(config=config, directories={'output': str(tmp_path / 'out')})


def test_phoenix_grid_offline_without_files_names_the_command(tmp_path, monkeypatch):
    """Offline and without the grid, a run stops with status 23 and the command that fetches the
    grid of its composition, and it starts no download."""
    import proteus.star.phoenix as phoenix

    monkeypatch.setattr(phoenix, 'GetFWLData', lambda: tmp_path)
    monkeypatch.setattr(phoenix, 'download_phoenix', lambda **_: pytest.fail('download'))
    handler = _grid_handler(tmp_path, offline=True, FeH=-1.0, alpha=0.4)
    with pytest.raises(
        FileNotFoundError, match=r'`proteus get phoenix --feh -1\.0 --alpha \+0\.4`.*relocate'
    ):
        phoenix.phoenix_grid(handler, [5000.0, 5800.0])
    assert (tmp_path / 'out' / 'status').read_text().splitlines()[0] == '23'


@pytest.mark.parametrize('works', [True, False])
def test_phoenix_grid_online_downloads_the_composition(
    tmp_path, monkeypatch, phoenix_files, works
):
    """Online and without the grid, the grid of the composition is downloaded; a failed download
    stops the run with status 23."""
    import proteus.star.phoenix as phoenix

    calls = []

    def download(**composition):
        calls.append(composition)
        if works:
            phoenix_files(composition=('-1.0', '+0.4'))
        return works

    monkeypatch.setattr(phoenix, 'download_phoenix', download)
    handler = _grid_handler(tmp_path, offline=False, FeH=-1.1, alpha=0.35)
    if works:
        grid = phoenix.phoenix_grid(handler, [5000.0, 5800.0])
        wl, fl = grid.spectrum(5800.0, 4.5)
        np.testing.assert_allclose(fl, toy_surface(wl, 5800.0, 4.5), rtol=1e-7)
    else:
        with pytest.raises(RuntimeError, match=r'\[Fe/H\]=-1\.0, \[alpha/M\]=\+0\.4'):
            phoenix.phoenix_grid(handler, [5000.0, 5800.0])
        assert (tmp_path / 'out' / 'status').read_text().splitlines()[0] == '23'
    assert calls == [{'FeH': -1.0, 'alpha': pytest.approx(0.4)}]


@pytest.mark.parametrize(
    'FeH, teffs, alpha',
    [
        (0.0, [3500.0, 8000.0], 0.4),
        (0.0, [3499.0, 5000.0], 0.0),
        (0.0, [5000.0, 8001.0], 0.0),
        (-3.0, [4000.0, 5000.0], 0.4),
        (-3.0, [3999.0, 5000.0], 0.0),
        (0.5, [5000.0, 5800.0], 0.0),
    ],
    ids=['edges', 'too_cool', 'too_hot', 'poor_edge', 'poor_too_cool', 'metal_rich'],
)
def test_phoenix_grid_has_one_composition_for_the_whole_track(
    tmp_path, caplog, phoenix_files, FeH, teffs, alpha
):
    """[alpha/M] = 0.4 stays only when the grid has it at each Teff of the track; else the star
    has [alpha/M] = 0 at all ages, with a warning."""
    from proteus.star.phoenix import phoenix_grid

    for name in ('+0.0', '+0.4'):
        phoenix_files(composition=(f'{FeH:+.1f}' if FeH else '-0.0', name), teffs=(5800,))
    grid = phoenix_grid(_grid_handler(tmp_path, offline=True, FeH=FeH, alpha=0.4), teffs)
    assert (grid.FeH, grid.alpha) == (FeH, pytest.approx(alpha))
    assert grid.folder.name.endswith(f'_alpha{alpha:+.1f}')
    assert any('[alpha/M]' in r.message for r in caplog.records) == (alpha == 0)


# init_star() spectrum selection tests


def _solar_dir(root):
    """Version directory of the solar spectra dataset below ``root``."""
    from proteus.data import STELLAR_SPECTRA_SOLAR, dataset_dir

    return dataset_dir(STELLAR_SPECTRA_SOLAR, data_root=root)


def _muscles_dir(root):
    """Version directory of the MUSCLES spectra dataset below ``root``."""
    from proteus.data import STELLAR_SPECTRA_MUSCLES, dataset_dir

    return dataset_dir(STELLAR_SPECTRA_MUSCLES, data_root=root)


@pytest.mark.unit
def test_init_star_source_none_prefers_muscles_when_available(tmp_path, star_data):
    """With ``spectrum_source=None``, ``init_star`` prefers MUSCLES over
    solar when BOTH files exist; pins the priority order in the spectrum
    fallback chain.
    """
    from proteus.star.wrapper import init_star

    handler = _make_handler_for_init_star(tmp_path, spectrum_source=None)

    star_file = 'gj876.txt'
    solar = _solar_dir(tmp_path) / star_file
    muscles = _muscles_dir(tmp_path) / star_file

    _write_spectrum_file(solar, fl=(10.0, 20.0))
    _write_spectrum_file(muscles, fl=(30.0, 40.0))

    init_star(handler)

    backup = tmp_path / 'out' / 'data' / '-1.sflux'
    arr = np.loadtxt(backup)
    assert np.allclose(arr[:, 1], np.array([30.0, 40.0]))
    # Discrimination: a regression that picked solar (the OTHER existing
    # file, flux=[10, 20]) would still pass a "is not None" check on the
    # backup. Pin the MUSCLES flux specifically and reject the solar flux.
    assert not np.allclose(arr[:, 1], np.array([10.0, 20.0]))


@pytest.mark.unit
def test_init_star_source_none_uses_muscles_when_solar_missing(tmp_path, star_data):
    """With ``spectrum_source=None`` and no solar file on disk,
    ``init_star`` falls through to MUSCLES rather than raising. Pairs
    with the preference test above to pin the full fallback chain.
    """
    from proteus.star.wrapper import init_star

    handler = _make_handler_for_init_star(tmp_path, spectrum_source=None)

    starname_proper = 'gj876.txt'
    muscles = _muscles_dir(tmp_path) / starname_proper
    _write_spectrum_file(muscles, fl=(30.0, 40.0))

    init_star(handler)

    backup = tmp_path / 'out' / 'data' / '-1.sflux'
    arr = np.loadtxt(backup)
    assert np.allclose(arr[:, 1], np.array([30.0, 40.0]))
    # Discrimination: the wavelength column is preserved verbatim from the
    # MUSCLES file (100, 200 nm), and the row count matches the source. A
    # regression that built a zero-flux fallback grid would fail both pins.
    assert np.allclose(arr[:, 0], np.array([100.0, 200.0]))
    assert arr.shape == (2, 2)


@pytest.mark.unit
def test_init_star_source_solar_falls_back_to_muscles_with_warning(tmp_path, star_data, caplog):
    """With ``spectrum_source='solar'`` but no solar file on disk,
    ``init_star`` falls back to MUSCLES AND emits a warning so the user
    sees that the requested source was unavailable.
    """
    from proteus.star.wrapper import init_star

    caplog.set_level('WARNING')
    handler = _make_handler_for_init_star(tmp_path, spectrum_source='solar')

    starname_proper = 'gj876.txt'
    muscles = _muscles_dir(tmp_path) / starname_proper
    _write_spectrum_file(muscles, fl=(30.0, 40.0))

    init_star(handler)

    assert any('Requested solar spectrum' in r.message for r in caplog.records)
    backup = tmp_path / 'out' / 'data' / '-1.sflux'
    arr = np.loadtxt(backup)
    assert np.allclose(arr[:, 1], np.array([30.0, 40.0]))


@pytest.mark.unit
def test_init_star_source_muscles_falls_back_to_solar_with_warning(tmp_path, star_data, caplog):
    """Symmetric to the solar->MUSCLES fallback: with
    ``spectrum_source='muscles'`` but no MUSCLES file on disk,
    ``init_star`` falls back to solar with a warning.
    """
    from proteus.star.wrapper import init_star

    caplog.set_level('WARNING')
    handler = _make_handler_for_init_star(tmp_path, spectrum_source='muscles')

    starname_proper = 'gj876.txt'
    solar = _solar_dir(tmp_path) / starname_proper
    _write_spectrum_file(solar, fl=(10.0, 20.0))

    init_star(handler)

    assert any('Requested MUSCLES spectrum' in r.message for r in caplog.records)
    backup = tmp_path / 'out' / 'data' / '-1.sflux'
    arr = np.loadtxt(backup)
    assert np.allclose(arr[:, 1], np.array([10.0, 20.0]))


@pytest.mark.unit
@pytest.mark.parametrize(
    'present, expected',
    [(('named',), 'named'), (('muscles', 'named'), 'muscles'), (('solar', 'named'), 'solar')],
)
def test_init_star_source_none_uses_named_last(tmp_path, star_data, present, expected):
    """With ``spectrum_source=None``, the Named spectrum is used only when neither MUSCLES
    nor solar holds the star, so a star in either keeps the spectrum it had before.
    """
    from proteus.data import STELLAR_SPECTRA_NAMED, dataset_dir
    from proteus.star.wrapper import init_star

    handler = _make_handler_for_init_star(tmp_path, spectrum_source=None, star_name='toi561')
    named = dataset_dir(STELLAR_SPECTRA_NAMED, data_root=tmp_path)
    dirs = {'muscles': _muscles_dir(tmp_path), 'solar': _solar_dir(tmp_path), 'named': named}
    flux = {'muscles': (30.0, 40.0), 'solar': (10.0, 20.0), 'named': (50.0, 60.0)}
    for name in present:
        _write_spectrum_file(dirs[name] / 'toi561.txt', fl=flux[name])

    init_star(handler)

    arr = np.loadtxt(tmp_path / 'out' / 'data' / '-1.sflux')
    assert np.allclose(arr[:, 1], flux[expected])


@pytest.mark.unit
@pytest.mark.parametrize(
    'star, command',
    [('gj1214', 'proteus get muscles --star gj1214'), ('sun', 'proteus get solar')],
)
def test_init_star_listed_star_never_switches_to_named(tmp_path, star_data, star, command):
    """A star the MUSCLES (gj1214) or solar (sun) registry lists whose local file is missing
    stops with the fetch error instead of using the Named file, a different spectrum.
    """
    from proteus.data import STELLAR_SPECTRA_NAMED, dataset_dir
    from proteus.star.wrapper import init_star

    handler = _make_handler_for_init_star(tmp_path, spectrum_source=None, star_name=star)
    named = dataset_dir(STELLAR_SPECTRA_NAMED, data_root=tmp_path) / f'{star}.txt'
    _write_spectrum_file(named, fl=(50.0, 60.0))

    with pytest.raises(FileNotFoundError, match=command):
        init_star(handler)


@pytest.mark.unit
def test_init_star_unknown_name_names_the_three_sets(tmp_path, star_data):
    """A star in none of MUSCLES, solar or Named stops with an error naming all three."""
    from proteus.star.wrapper import init_star

    handler = _make_handler_for_init_star(tmp_path, spectrum_source=None, star_name='nostar')
    with pytest.raises(FileNotFoundError, match="No MUSCLES, solar or Named .*'nostar'") as err:
        init_star(handler)
    assert '`proteus get stellar` fetches the Named spectra' in str(err.value)


@pytest.mark.unit
def test_init_star_named_lookup_keeps_the_file_case(tmp_path, star_data, caplog):
    """A Named file with capitals (HIP67522.txt) is found by its lowercase star_name, and the
    path used carries the real case, so the lookup also works on a case-sensitive filesystem.
    """
    from proteus.data import STELLAR_SPECTRA_NAMED, dataset_dir
    from proteus.star.wrapper import init_star

    caplog.set_level('INFO')
    handler = _make_handler_for_init_star(tmp_path, spectrum_source=None, star_name='HIP67522')
    named = dataset_dir(STELLAR_SPECTRA_NAMED, data_root=tmp_path) / 'HIP67522.txt'
    _write_spectrum_file(named, fl=(50.0, 60.0))

    init_star(handler)

    assert f'Using stellar spectrum file: {named}' in caplog.messages


@pytest.mark.unit
@pytest.mark.parametrize(
    'source, star, command',
    [
        (None, 'gj 876', 'proteus get muscles --star gj876'),
        ('solar', 'gj 876', 'proteus get muscles --star gj876'),
        ('muscles', 'gj 876', 'proteus get muscles --star gj876'),
        ('solar', 'Sun', 'proteus get solar'),
        ('muscles', '', 'proteus get muscles --star <name>'),
    ],
)
def test_init_star_missing_spectrum_names_its_catalogue_command(
    tmp_path, star_data, caplog, source, star, command
):
    """With neither solar nor MUSCLES on disk, ``init_star`` raises FileNotFoundError
    naming the one catalogue that holds the star, with its id, and ``fwl-io relocate``,
    rather than producing a silent zero-flux spectrum.
    """
    from proteus.star.wrapper import init_star

    handler = _make_handler_for_init_star(tmp_path, spectrum_source=source, star_name=star)

    with pytest.raises(FileNotFoundError, match=f'with `{command}`. .*`fwl-io relocate`'):
        init_star(handler)
    # The error is logged before the stop, and no log line names another --star.
    assert any(r.levelname == 'ERROR' for r in caplog.records)
    assert not [s for s in caplog.messages if 'muscles --star' in s and command not in s]

    # Discrimination: the raise must fire BEFORE any backup spectrum is
    # written. A regression that silently produced a zero-flux fallback
    # file and then raised (or that swallowed the raise) would corrupt
    # the downstream pipeline. The backup path must not exist.
    backup = tmp_path / 'out' / 'data' / '-1.sflux'
    assert not backup.exists()


@pytest.mark.unit
def test_init_star_star_path_override_is_used(tmp_path, star_data):
    """A user-supplied ``star_path`` takes precedence over the
    catalogue-based dispatch; the file at that path is loaded as the
    stellar spectrum verbatim.
    """
    from proteus.star.wrapper import init_star

    custom = tmp_path / 'custom_spectra' / 'my_star.txt'
    _write_spectrum_file(custom, fl=(111.0, 222.0))

    handler = _make_handler_for_init_star(tmp_path, spectrum_source=None, star_path=str(custom))

    init_star(handler)

    backup = tmp_path / 'out' / 'data' / '-1.sflux'
    arr = np.loadtxt(backup)
    assert np.allclose(arr[:, 1], np.array([111.0, 222.0]))
    # Discrimination: the override path's wavelength axis (100, 200 nm from
    # _write_spectrum_file) is preserved verbatim. A regression that
    # silently fell through to the catalogue dispatch (which has no file on
    # disk in this test) would either raise or produce a different grid.
    assert np.allclose(arr[:, 0], np.array([100.0, 200.0]))


@pytest.mark.unit
def test_init_star_star_path_missing_raises(tmp_path, star_data):
    """A user-supplied ``star_path`` that does not exist on disk raises
    FileNotFoundError with a 'Custom stellar spectrum path' message,
    so the user sees the typo rather than getting a silent fallback.
    """
    from proteus.star.wrapper import init_star

    missing = tmp_path / 'custom_spectra' / 'does_not_exist.txt'
    handler = _make_handler_for_init_star(
        tmp_path,
        spectrum_source=None,
        star_path=str(missing),
    )

    with pytest.raises(FileNotFoundError, match='Custom stellar spectrum path does not exist'):
        init_star(handler)

    # Discrimination: the raise must fire BEFORE any backup file is
    # produced. A regression that silently fell back to the catalogue
    # dispatch (with no MUSCLES or solar file on disk either) and then
    # raised a generic FileNotFoundError would still satisfy the match
    # pattern only by coincidence. Pin: the backup spectrum file must
    # not exist after the raise.
    backup = tmp_path / 'out' / 'data' / '-1.sflux'
    assert not backup.exists()


@pytest.mark.parametrize('tracks', ['spada', 'baraffe'])
def test_init_star_phoenix_takes_the_star_of_the_track(tmp_path, star_data, tracks):
    """With `spectrum_source = 'phoenix'` and no star name, the spectrum today is the PHOENIX one
    at the Teff, radius and log g of the track at `age_now`, and the handler gets the track and
    the light of the star."""
    from proteus.star.wrapper import init_star

    handler = _make_handler_for_init_star(
        tmp_path, spectrum_source='phoenix', star_name=None, tracks=tracks
    )
    init_star(handler)
    wl, fl = np.loadtxt(tmp_path / 'out' / 'data' / '-1.sflux', unpack=True)
    logg = np.log10(100 * 6.67428e-11 * 1.988416e30 / 6.957e8**2)
    weight = (logg - 4.0) / 0.5
    surface = np.exp(
        weight * np.log(toy_surface(wl, 5800.0, 4.5))
        + (1 - weight) * np.log(toy_surface(wl, 5800.0, 4.0))
    )
    np.testing.assert_allclose(fl, surface * (6.957e8 / 1.495978707e11) ** 2, rtol=1e-6)
    kind = {'spada': star_data.Star, 'baraffe': star_data.BaraffeTrack}[tracks]
    assert isinstance(handler.stellar_track, kind)
    assert handler.star_light.now.teff == pytest.approx(5800.0, rel=1e-12)
    assert handler.star_light.wl_black_body == pytest.approx(wl[-1], rel=1e-8)


@pytest.mark.physics_invariant
def test_two_phoenix_stars_on_one_grid_point_keep_their_own_flux(tmp_path, star_data):
    """Two stars with the same Teff and log g and radii of 1.0 and 1.2 R_sun, on the same data
    folder, have spectra today that differ by the factor 1.44 of their surface."""
    from proteus.star.wrapper import init_star

    flux = []
    for radius in (1.0, 1.2):
        handler = _make_handler_for_init_star(tmp_path, spectrum_source='phoenix')
        mors_cfg = handler.config.star.mors
        mors_cfg.phoenix_Teff, mors_cfg.phoenix_log_g = 5800.0, 4.5
        mors_cfg.phoenix_radius = radius
        init_star(handler)
        flux.append(np.loadtxt(tmp_path / 'out' / 'data' / '-1.sflux')[:, 1])
        np.testing.assert_allclose(
            handler.star_light.fl_now[: TOY_WL.size], flux[-1], rtol=1e-7
        )
    np.testing.assert_allclose(flux[1] / flux[0], 1.44, rtol=1e-7)
    # The spectrum is the one of the file at that grid point, at 1 au
    surface = toy_surface(TOY_WL, 5800.0, 4.5)
    np.testing.assert_allclose(flux[0], surface * (6.957e8 / 1.495978707e11) ** 2, rtol=1e-6)


def test_the_composition_of_a_phoenix_star_fits_its_own_teff(
    tmp_path, star_data, phoenix_files
):
    """A `phoenix_Teff` of 8500 K is outside the files with [alpha/M] = 0.4, although the track of
    the star is inside, so the star of today and at each age has [alpha/M] = 0."""
    from proteus.star.wrapper import init_star

    phoenix_files(composition=('-0.0', '+0.4'))
    phoenix_files(teffs=(5800, 8400, 8600))
    handler = _make_handler_for_init_star(tmp_path, spectrum_source='phoenix')
    mors_cfg = handler.config.star.mors
    mors_cfg.phoenix_alpha = 0.4
    init_star(handler)
    assert handler.star_light.grid.alpha == pytest.approx(0.4)
    mors_cfg.phoenix_Teff, mors_cfg.phoenix_log_g = 8500.0, 4.5
    init_star(handler)
    assert handler.star_light.grid.alpha == 0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('case', ['track', 'own Teff', 'own spectrum', 'metal-rich'])
def test_only_a_solar_phoenix_star_of_the_track_must_have_its_light(
    tmp_path, star_data, phoenix_files, caplog, case
):
    """With a track that is 30 % brighter than its Teff and radius give, a PHOENIX star of solar
    composition stops the run. A star with a Teff, spectrum or composition of the user gets a
    warning and the light of the track."""
    from proteus.star.wrapper import init_star

    class Bright(star_data.Star):
        @staticmethod
        def at(age):
            teff, radius, lum = ToyTrack.at(age)
            return teff, radius, 1.3 * lum

    star_data.Star = Bright
    handler = _make_handler_for_init_star(tmp_path, spectrum_source='phoenix', tracks='spada')
    if case == 'own Teff':
        handler.config.star.mors.phoenix_Teff = 5800.0
    elif case == 'metal-rich':
        phoenix_files(composition=('+0.5', '+0.0'))
        handler.config.star.mors.phoenix_FeH = 0.5
    elif case == 'own spectrum':
        init_star(handler)
        path = tmp_path / 'out' / 'data' / '-1.sflux'
        own = path.rename(tmp_path / 'star.txt')
        handler.config.star.mors.star_path = str(own)
    init_star(handler)
    if case == 'track':
        with pytest.raises(ValueError, match='is 0.724 times that of the track'):
            handler.star_light.spectrum(4.6e9)
    else:
        wl, fl = handler.star_light.spectrum(4.6e9)
        assert 'is 0.724 times that of the track' in caplog.text
        flux = 1.3 * ToyTrack.at(4.6e9)[2] / (4 * np.pi * 1.495978707e13**2)
        assert np.trapezoid(fl, wl) == pytest.approx(flux, rel=1e-6)


@pytest.mark.parametrize('pcntle, period, age', [(50.0, 7.0, 1.0), (None, 7.0, 4600.0)])
def test_init_star_gives_the_track_its_mass_and_rotation(
    tmp_path, star_data, caplog, pcntle, period, age
):
    """A star above the mass range gets the track of the largest mass, with a warning. A rotation
    percentile applies at 1 Myr and replaces the period; a period applies at `age_now`."""
    from proteus.star.wrapper import get_new_spectrum, init_star

    calls = []
    track_class = star_data.Star
    star_data.Star = lambda **kwargs: calls.append(kwargs) or track_class(**kwargs)
    handler = _make_handler_for_init_star(
        tmp_path, spectrum_source=None, tracks='spada', star_path=str(tmp_path / 'star.txt')
    )
    _write_spectrum_file(tmp_path / 'star.txt')
    handler.config.star.mass = 1.3
    handler.config.star.mors.rot_pcntle = pcntle
    handler.config.star.mors.rot_period = period
    init_star(handler)
    expected = {'percentile': pcntle, 'Prot': None if pcntle else period}
    assert calls == [{'Mstar': 1.25, 'Age': pytest.approx(age), **expected}]
    assert 'Clipped to 1.25 Msun' in caplog.text
    assert handler.star_light.mass == pytest.approx(1.25, rel=1e-12)
    got = get_new_spectrum(3e9, handler.config, star_light=handler.star_light)
    np.testing.assert_array_equal(got, handler.star_light.spectrum(3e9))


@pytest.mark.physics_invariant
def test_a_star_without_a_track_is_a_black_body_at_every_age():
    """The spectrum of the dummy star does not depend on its age and has the light of a black
    body of 5000 K and 0.8 R_sun at 1 au, sigma T^4 (R / a)^2."""
    from proteus.star.wrapper import get_new_spectrum

    dummy = SimpleNamespace(Teff=5000.0, radius=0.8, calculate_radius=False)
    config = SimpleNamespace(star=SimpleNamespace(module='dummy', mass=1.0, dummy=dummy))
    wl, fl = get_new_spectrum(1e7, config)
    flux = 5.670374e-5 * 5000.0**4 * (0.8 * 6.957e8 / 1.495978707e11) ** 2
    assert np.trapezoid(fl, wl) == pytest.approx(flux, rel=0.01)
    np.testing.assert_array_equal(fl, get_new_spectrum(4e9, config)[1])


@pytest.mark.parametrize('tracks', ['spada', 'baraffe'])
def test_init_star_reports_a_track_that_mors_refuses(tmp_path, star_data, tracks):
    """An error of the track stops the run with status 23 before a spectrum is read."""
    from proteus.star.wrapper import init_star

    def refuse(*_, **__):
        raise RuntimeError('age out of range')

    star_data.Star = star_data.BaraffeTrack = refuse
    handler = _make_handler_for_init_star(tmp_path, spectrum_source='phoenix', tracks=tracks)
    with pytest.raises(RuntimeError, match='age out of range'):
        init_star(handler)
    assert (tmp_path / 'out' / 'status').read_text().splitlines()[0] == '23'
    assert not (tmp_path / 'out' / 'data' / '-1.sflux').exists()


@pytest.mark.parametrize('case', ['a file is missing', 'the spectrum has no light'])
def test_init_star_reports_a_star_without_a_spectrum(tmp_path, star_data, case):
    """A PHOENIX folder without the file of the star, or a spectrum file of the user without
    light, stops the run with status 23."""
    from proteus.star.wrapper import init_star

    handler = _make_handler_for_init_star(tmp_path, spectrum_source='phoenix')
    if case == 'a file is missing':
        next(tmp_path.rglob('LTE_T05800_logg4.50*')).unlink()
        error, text = FileNotFoundError, 'LTE_T05800'
    else:
        _write_spectrum_file(tmp_path / 'star.txt', fl=(0.0, 0.0))
        handler.config.star.mors.star_path = str(tmp_path / 'star.txt')
        error, text = ValueError, 'out of range'
    with pytest.raises(error, match=text):
        init_star(handler)
    assert (tmp_path / 'out' / 'status').read_text().splitlines()[0] == '23'


@pytest.mark.parametrize('wl_black_body, start', [(2499.776, 2499.776), (None, np.inf)])
def test_the_spectrum_file_names_the_start_of_its_black_body(tmp_path, wl_black_body, start):
    """The header line of a .sflux file names the wavelength above which its light is a black
    body, exactly as the file holds that wavelength; without one the reader gets infinity."""
    from proteus.observe.common import black_body_start, read_spectrum
    from proteus.star.wrapper import write_spectrum

    (tmp_path / 'data').mkdir()
    wl = np.array([300.0, 2499.776, 5000.0])
    row = {'Time': 12.0, 'age_star': 1e7}
    write_spectrum(wl, np.ones(3), row, str(tmp_path), wl_black_body=wl_black_body)
    path = tmp_path / 'data' / '12.sflux'
    assert black_body_start(path) == start
    assert (read_spectrum(path)[0] <= black_body_start(path)).sum() == (2 if start < 5e3 else 3)
