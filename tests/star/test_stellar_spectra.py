# tests/test_stellar_spectra.py
#
# Tests for the PROTEUS stellar spectrum pipeline:
# - phoenix_helper grid/filename/param stuff
# - PHOENIX raw -> scaled to 1 AU path creation (fake downloads)
# - init_star() spectrum selection (solar / MUSCLES / star_path / PHOENIX)
#
# Can run offline and without the real mors module
from __future__ import annotations

import os
import signal
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.star.conftest import toy_surface

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


# Helpers


def _write_spectrum_file(path: Path, wl=(100.0, 200.0), fl=(1.0, 2.0)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.column_stack([np.array(wl), np.array(fl)]))


def _make_handler(
    *,
    tmp_path: Path,
    offline: bool,
    Teff: float = 5800.0,
    logg: float = 4.5,
    radius: float = 1.0,
    FeH: float = 0.0,
    alpha: float = 0.0,
    tracks: str = 'spada',
    age_now: float = 4.6,  # Gyr
    mass: float = 1.0,
):
    mors = SimpleNamespace(
        age_now=age_now,
        phoenix_FeH=FeH,
        phoenix_alpha=alpha,
        tracks=tracks,
        phoenix_Teff=Teff,
        phoenix_radius=radius,
        phoenix_log_g=logg,
    )
    star = SimpleNamespace(mass=mass, mors=mors)
    params = SimpleNamespace(offline=offline)
    config = SimpleNamespace(star=star, params=params)

    outdir = tmp_path / 'out'
    (outdir / 'data').mkdir(parents=True, exist_ok=True)

    handler = SimpleNamespace(
        config=config,
        directories={
            'fwl': str(tmp_path),
            'output': str(outdir),  # <-- add this
            'output/data': str(outdir / 'data'),  # <-- and this
        },
    )
    return handler


def _phoenix_dir(tmp_path: Path) -> Path:
    """Return the versioned PHOENIX dataset directory under a test data root."""
    from proteus.data import STELLAR_SPECTRA_PHOENIX, dataset_dir

    return dataset_dir(STELLAR_SPECTRA_PHOENIX, data_root=tmp_path)


def _raw_phoenix_path(tmp_path: Path, raw_name: str, FeH_str: str, alpha_str: str) -> Path:
    return _phoenix_dir(tmp_path) / f'FeH{FeH_str}_alpha{alpha_str}' / raw_name


def _install_fake_mors(monkeypatch):
    """
    Minimal fake 'mors' module so proteus.star.wrapper.init_star() can run
    through the Baraffe branch without the real mors install.
    """

    class FakeBaraffeTrack:
        def __init__(self, Mstar):
            self.Mstar = float(Mstar)

        def BaraffeLuminosity(self, age_yr):
            return 1.0

        # not required by init_star, but harmless if accessed
        def BaraffeSolarConstant(self, age_yr, sep_au):
            return 1361.0

        def BaraffeStellarRadius(self, age_yr):
            return 1.0

        def BaraffeStellarTeff(self, age_yr):
            return 5800.0

    def ModernSpectrumLoad(star_modern_path, star_backup_path):
        data = np.loadtxt(star_modern_path)
        return data[:, 0], data[:, 1]

    fake = SimpleNamespace(
        BaraffeTrack=FakeBaraffeTrack,
        ModernSpectrumLoad=ModernSpectrumLoad,
    )
    monkeypatch.setitem(sys.modules, 'mors', fake)
    return fake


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


@pytest.mark.unit
def test_get_phoenix_modern_spectrum_scales_to_1au(tmp_path, monkeypatch):
    """``get_phoenix_modern_spectrum`` scales the raw stellar-surface
    PHOENIX flux to 1 AU by ``(R_star / 1 AU)**2``. The wavelength axis
    is preserved unchanged.
    """
    import proteus.star.phoenix as phoenix_mod
    from proteus.star.phoenix import get_phoenix_modern_spectrum
    from proteus.utils.constants import AU, R_sun
    from proteus.utils.phoenix_helper import phoenix_filename, phoenix_param

    # MUST patch the imported symbol inside proteus.star.phoenix
    monkeypatch.setattr(phoenix_mod, 'GetFWLData', lambda: tmp_path)

    handler = _make_handler(tmp_path=tmp_path, offline=True, Teff=5800.0, logg=4.5, radius=1.0)

    raw_name = phoenix_filename(5800.0, 4.5, 0.0, 0.0)
    feh_str = phoenix_param(0.0, kind='FeH')
    alpha_str = phoenix_param(0.0, kind='alpha')
    raw_path = _raw_phoenix_path(tmp_path, raw_name, feh_str, alpha_str)
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    wl = np.array([100.0, 200.0])
    fl_surface = np.array([1.0e3, 2.0e3])
    np.savetxt(raw_path, np.column_stack([wl, fl_surface]))

    au_path = get_phoenix_modern_spectrum(handler, stellar_track=None)
    out = np.loadtxt(au_path)

    scale = ((1.0 * R_sun) / AU) ** 2
    assert np.allclose(out[:, 0], wl)
    assert np.allclose(out[:, 1], fl_surface * scale)


_KILLED_WRITER = """
import os, signal, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import proteus.star.phoenix as phoenix

root = Path(sys.argv[1])
params = dict(Teff=5800.0, logg=4.5, radius=1.0, FeH=0.0, alpha=0.0)
phoenix.GetFWLData = lambda: root
phoenix.phoenix_params = lambda *args, **kwargs: params


def killed(file, *args, **kwargs):
    file.write(b'100.0 1.0e3')
    file.flush()
    os.kill(os.getpid(), signal.SIGKILL)


phoenix.np.savetxt = killed
phoenix.get_phoenix_modern_spectrum(SimpleNamespace())
"""


@pytest.fixture
def raw_phoenix(tmp_path, monkeypatch):
    """Provide a raw spectrum with a surface flux of 1000 and 2000 erg/cm^2/s/nm."""
    import proteus.star.phoenix as phoenix_mod
    from proteus.utils.phoenix_helper import phoenix_filename

    monkeypatch.setattr(phoenix_mod, 'GetFWLData', lambda: tmp_path)
    name = phoenix_filename(5800.0, 4.5, 0.0, 0.0)
    raw = _raw_phoenix_path(tmp_path, name, '-0.0', '+0.0')
    _write_spectrum_file(raw, fl=(1.0e3, 2.0e3))
    return raw


@pytest.mark.unit
@pytest.mark.parametrize('stale', [False, True])
def test_phoenix_1au_file_is_complete_for_every_reader(
    tmp_path, monkeypatch, raw_phoenix, stale
):
    """While one run writes the 1 AU spectrum, others see the old file, a full new one or none.

    A second run that finishes first must neither expose nor lose data of the first.
    """
    import proteus.star.phoenix as phoenix_mod
    from proteus.utils.constants import AU, R_sun

    handler = _make_handler(tmp_path=tmp_path, offline=True)
    target = raw_phoenix.parents[1] / '1AU' / raw_phoenix.name
    old = b'old complete file'
    if stale:
        target.parent.mkdir()
        target.write_bytes(old)
        os.utime(target, (0, 0))
    write = np.savetxt
    seen = []

    def slow(file, data, **kwargs):
        """Stop halfway, look at the shared folder and let a second run write the file."""
        text = BytesIO()
        write(text, data, **kwargs)
        payload = text.getvalue()
        half = len(payload) // 2
        file.write(payload[:half])
        file.flush()
        seen.append(target.read_bytes() if target.exists() else None)
        monkeypatch.setattr(phoenix_mod.np, 'savetxt', write)
        phoenix_mod.get_phoenix_modern_spectrum(handler)
        seen.append(target.read_bytes())
        file.write(payload[half:])
        file.flush()
        seen.append(target.read_bytes())

    monkeypatch.setattr(phoenix_mod.np, 'savetxt', slow)
    mask = os.umask(0o022)
    try:
        path = phoenix_mod.get_phoenix_modern_spectrum(handler)
    finally:
        os.umask(mask)
    assert path == target
    assert seen[0] == (old if stale else None)
    assert seen[1] == seen[2] == target.read_bytes()
    assert [p.name for p in target.parent.iterdir()] == [target.name]
    assert target.stat().st_mode & 0o777 == 0o644
    flux = np.loadtxt(target, comments='#')[:, 1]
    assert flux == pytest.approx(np.array([1e3, 2e3]) * (R_sun / AU) ** 2, rel=1e-7)


@pytest.mark.unit
def test_killed_writer_leaves_no_phoenix_1au_file(tmp_path, raw_phoenix):
    """A process killed in the middle of the write leaves nothing under the final name."""
    done = subprocess.run([sys.executable, '-c', _KILLED_WRITER, str(tmp_path)])
    assert done.returncode == -signal.SIGKILL
    folder = raw_phoenix.parents[1] / '1AU'
    (left,) = folder.iterdir()  # the writer reached the folder before the kill
    assert left.name.startswith('.') and left.suffix == '.tmp'


@pytest.mark.unit
def test_get_phoenix_modern_spectrum_offline_missing_raw_raises(tmp_path, monkeypatch):
    """In offline mode with no raw PHOENIX file on disk,
    ``get_phoenix_modern_spectrum`` raises FileNotFoundError rather
    than attempting to download from Zenodo.
    """
    import proteus.star.phoenix as phoenix_mod
    from proteus.star.phoenix import get_phoenix_modern_spectrum

    monkeypatch.setattr(phoenix_mod, 'GetFWLData', lambda: tmp_path)
    handler = _make_handler(
        tmp_path=tmp_path, offline=True, Teff=5800.0, logg=4.5, radius=1.0, FeH=-1.0, alpha=0.4
    )

    with pytest.raises(
        FileNotFoundError, match=r'`proteus get phoenix --feh -1\.0 --alpha \+0\.4`.*relocate'
    ):
        get_phoenix_modern_spectrum(handler, stellar_track=None)
    assert (tmp_path / 'out' / 'status').read_text().splitlines()[0] == '23'

    # Discrimination: the offline branch must NOT silently emit a 1 AU file
    # before raising. A regression that wrote a zero-flux fallback to disk
    # and then raised (or that swallowed the raise) would corrupt the
    # downstream pipeline; assert no PHOENIX 1AU directory was created.
    one_au_dir = _phoenix_dir(tmp_path) / '1AU'
    assert not one_au_dir.exists() or not any(one_au_dir.iterdir())


@pytest.mark.unit
def test_get_phoenix_modern_spectrum_downloads_when_online(tmp_path, monkeypatch):
    """In online mode with no raw PHOENIX file present,
    ``get_phoenix_modern_spectrum`` calls ``download_phoenix`` to
    materialise the raw grid before producing the 1 AU file.
    """
    import proteus.star.phoenix as phoenix_mod
    from proteus.star.phoenix import get_phoenix_modern_spectrum
    from proteus.utils.phoenix_helper import phoenix_filename, phoenix_param

    monkeypatch.setattr(phoenix_mod, 'GetFWLData', lambda: tmp_path)
    handler = _make_handler(tmp_path=tmp_path, offline=False, Teff=5800.0, logg=4.5, radius=1.0)

    raw_name = phoenix_filename(5800.0, 4.5, 0.0, 0.0)
    feh_str = phoenix_param(0.0, kind='FeH')
    alpha_str = phoenix_param(0.0, kind='alpha')
    raw_path = _raw_phoenix_path(tmp_path, raw_name, feh_str, alpha_str)

    def fake_download_phoenix(*, alpha, FeH):
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            raw_path,
            np.column_stack([np.array([100.0, 200.0]), np.array([10.0, 20.0])]),
        )
        return True

    monkeypatch.setattr(phoenix_mod, 'download_phoenix', fake_download_phoenix)

    au_path = get_phoenix_modern_spectrum(handler, stellar_track=None)
    assert au_path.exists()
    assert raw_path.exists()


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
def test_init_star_source_none_prefers_muscles_when_available(tmp_path, monkeypatch):
    """With ``spectrum_source=None``, ``init_star`` prefers MUSCLES over
    solar when BOTH files exist; pins the priority order in the spectrum
    fallback chain.
    """
    from proteus.star.wrapper import init_star

    _install_fake_mors(monkeypatch)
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
def test_init_star_source_none_uses_muscles_when_solar_missing(tmp_path, monkeypatch):
    """With ``spectrum_source=None`` and no solar file on disk,
    ``init_star`` falls through to MUSCLES rather than raising. Pairs
    with the preference test above to pin the full fallback chain.
    """
    from proteus.star.wrapper import init_star

    _install_fake_mors(monkeypatch)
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
def test_init_star_source_solar_falls_back_to_muscles_with_warning(
    tmp_path, monkeypatch, caplog
):
    """With ``spectrum_source='solar'`` but no solar file on disk,
    ``init_star`` falls back to MUSCLES AND emits a warning so the user
    sees that the requested source was unavailable.
    """
    from proteus.star.wrapper import init_star

    caplog.set_level('WARNING')
    _install_fake_mors(monkeypatch)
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
def test_init_star_source_muscles_falls_back_to_solar_with_warning(
    tmp_path, monkeypatch, caplog
):
    """Symmetric to the solar->MUSCLES fallback: with
    ``spectrum_source='muscles'`` but no MUSCLES file on disk,
    ``init_star`` falls back to solar with a warning.
    """
    from proteus.star.wrapper import init_star

    caplog.set_level('WARNING')
    _install_fake_mors(monkeypatch)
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
def test_init_star_source_none_uses_named_last(tmp_path, monkeypatch, present, expected):
    """With ``spectrum_source=None``, the Named spectrum is used only when neither MUSCLES
    nor solar holds the star, so a star in either keeps the spectrum it had before.
    """
    from proteus.data import STELLAR_SPECTRA_NAMED, dataset_dir
    from proteus.star.wrapper import init_star

    _install_fake_mors(monkeypatch)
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
def test_init_star_listed_star_never_switches_to_named(tmp_path, monkeypatch, star, command):
    """A star the MUSCLES (gj1214) or solar (sun) registry lists whose local file is missing
    stops with the fetch error instead of using the Named file, a different spectrum.
    """
    from proteus.data import STELLAR_SPECTRA_NAMED, dataset_dir
    from proteus.star.wrapper import init_star

    _install_fake_mors(monkeypatch)
    handler = _make_handler_for_init_star(tmp_path, spectrum_source=None, star_name=star)
    named = dataset_dir(STELLAR_SPECTRA_NAMED, data_root=tmp_path) / f'{star}.txt'
    _write_spectrum_file(named, fl=(50.0, 60.0))

    with pytest.raises(FileNotFoundError, match=command):
        init_star(handler)


@pytest.mark.unit
def test_init_star_unknown_name_names_the_three_sets(tmp_path, monkeypatch):
    """A star in none of MUSCLES, solar or Named stops with an error naming all three."""
    from proteus.star.wrapper import init_star

    _install_fake_mors(monkeypatch)
    handler = _make_handler_for_init_star(tmp_path, spectrum_source=None, star_name='nostar')
    with pytest.raises(FileNotFoundError, match="No MUSCLES, solar or Named .*'nostar'") as err:
        init_star(handler)
    assert '`proteus get stellar` fetches the Named spectra' in str(err.value)


@pytest.mark.unit
def test_init_star_named_lookup_keeps_the_file_case(tmp_path, monkeypatch, caplog):
    """A Named file with capitals (HIP67522.txt) is found by its lowercase star_name, and the
    path used carries the real case, so the lookup also works on a case-sensitive filesystem.
    """
    from proteus.data import STELLAR_SPECTRA_NAMED, dataset_dir
    from proteus.star.wrapper import init_star

    caplog.set_level('INFO')
    _install_fake_mors(monkeypatch)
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
    tmp_path, monkeypatch, caplog, source, star, command
):
    """With neither solar nor MUSCLES on disk, ``init_star`` raises FileNotFoundError
    naming the one catalogue that holds the star, with its id, and ``fwl-io relocate``,
    rather than producing a silent zero-flux spectrum.
    """
    from proteus.star.wrapper import init_star

    _install_fake_mors(monkeypatch)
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
def test_init_star_star_path_override_is_used(tmp_path, monkeypatch):
    """A user-supplied ``star_path`` takes precedence over the
    catalogue-based dispatch; the file at that path is loaded as the
    stellar spectrum verbatim.
    """
    from proteus.star.wrapper import init_star

    _install_fake_mors(monkeypatch)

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
def test_init_star_star_path_missing_raises(tmp_path, monkeypatch):
    """A user-supplied ``star_path`` that does not exist on disk raises
    FileNotFoundError with a 'Custom stellar spectrum path' message,
    so the user sees the typo rather than getting a silent fallback.
    """
    from proteus.star.wrapper import init_star

    _install_fake_mors(monkeypatch)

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


@pytest.mark.unit
def test_init_star_phoenix_branch_uses_get_phoenix_modern_spectrum(tmp_path, monkeypatch):
    """With ``spectrum_source='phoenix'`` and ``tracks='baraffe'``,
    ``init_star`` dispatches to ``get_phoenix_modern_spectrum`` exactly
    once, passing the Baraffe track object, and attaches the track to
    the handler so the radiative-transfer pipeline can read it later.
    """
    import proteus.star.wrapper as wrapper_mod
    from proteus.star.wrapper import init_star

    fake_mors = _install_fake_mors(monkeypatch)

    phoenix_modern = _phoenix_dir(tmp_path) / '1AU' / 'fake_phoenix.txt'
    _write_spectrum_file(phoenix_modern, fl=(7.0, 8.0))

    calls = {'n': 0, 'track_type': None}

    def fake_get_phoenix_modern_spectrum(handler, stellar_track=None, age_yr=None):
        calls['n'] += 1
        calls['track_type'] = (
            type(stellar_track).__name__ if stellar_track is not None else None
        )
        return phoenix_modern

    monkeypatch.setattr(
        wrapper_mod, 'get_phoenix_modern_spectrum', fake_get_phoenix_modern_spectrum
    )

    handler = _make_handler_for_init_star(
        tmp_path, spectrum_source='phoenix', tracks='baraffe', offline=True
    )
    init_star(handler)

    assert calls['n'] == 1
    assert calls['track_type'] == 'FakeBaraffeTrack'

    backup = tmp_path / 'out' / 'data' / '-1.sflux'
    arr = np.loadtxt(backup)
    assert np.allclose(arr[:, 1], np.array([7.0, 8.0]))
    assert isinstance(handler.stellar_track, fake_mors.BaraffeTrack)


@pytest.mark.unit
def test_init_star_phoenix_branch_tolerates_star_name_none(tmp_path, monkeypatch):
    """PHOENIX synthesises its spectrum from the stellar track, so a
    user may leave ``star_name`` unset. With ``star_name=None`` and
    ``spectrum_source='phoenix'``, ``init_star`` must reach
    ``get_phoenix_modern_spectrum`` instead of crashing while building
    the (unused, for PHOENIX) catalogue file name from a None value.
    """
    import proteus.star.wrapper as wrapper_mod
    from proteus.star.wrapper import init_star

    _install_fake_mors(monkeypatch)

    phoenix_modern = _phoenix_dir(tmp_path) / '1AU' / 'fake_phoenix.txt'
    _write_spectrum_file(phoenix_modern, fl=(7.0, 8.0))

    calls = {'n': 0}

    def fake_get_phoenix_modern_spectrum(handler, stellar_track=None, age_yr=None):
        calls['n'] += 1
        return phoenix_modern

    monkeypatch.setattr(
        wrapper_mod, 'get_phoenix_modern_spectrum', fake_get_phoenix_modern_spectrum
    )

    handler = _make_handler_for_init_star(
        tmp_path,
        spectrum_source='phoenix',
        star_name=None,
        tracks='baraffe',
        offline=True,
    )
    init_star(handler)

    # Discrimination: an unguarded name lookup (``star_name.lower()`` /
    # ``.strip()``) would raise AttributeError on None BEFORE the PHOENIX
    # branch ran, leaving the call count at 0 and writing no backup file.
    assert calls['n'] == 1
    backup = tmp_path / 'out' / 'data' / '-1.sflux'
    arr = np.loadtxt(backup)
    assert np.allclose(arr[:, 1], np.array([7.0, 8.0]))


@pytest.mark.physics_invariant
def test_two_phoenix_stars_on_one_grid_point_keep_their_own_flux(
    tmp_path, toy_mors, phoenix_files
):
    """Two stars with the same Teff and log g and radii of 1.0 and 1.2 R_sun, on the same data
    folder, have spectra today that differ by the factor 1.44 of their surface."""
    from proteus.star.wrapper import init_star

    phoenix_files()
    flux = []
    for radius in (1.0, 1.2):
        handler = _make_handler_for_init_star(tmp_path, spectrum_source='phoenix')
        mors_cfg = handler.config.star.mors
        mors_cfg.phoenix_Teff, mors_cfg.phoenix_log_g = 5800.0, 4.5
        mors_cfg.phoenix_radius = radius
        init_star(handler)
        flux.append(np.loadtxt(tmp_path / 'out' / 'data' / '-1.sflux')[:, 1])
    np.testing.assert_allclose(flux[1] / flux[0], 1.44, rtol=1e-7)
    # The spectrum is the one of the file at that grid point, at 1 au
    surface = toy_surface(np.geomspace(300.012, 2499.776, 1500), 5800.0, 4.5)
    np.testing.assert_allclose(flux[0], surface * (6.957e8 / 1.495978707e11) ** 2, rtol=1e-6)
