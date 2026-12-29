"""Check the input list, mirror order and file checksums in tools/ci_agni_data.py."""

from __future__ import annotations

import hashlib
import runpy
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse
from zipfile import ZipFile

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]
ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'tools/ci_agni_data.py'
MANIFEST = SCRIPT.with_suffix('.txt')


def digest(path):
    """Return the SHA-256 of a file as the pins hold it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_basic_inputs_cover_the_spectral_pairs_and_both_aerosol_registries():
    """Check all records that the basic request in AGNI reads."""
    expected = {
        'stellar_spectra/sun.txt': '17981836',
        'thermodynamics/gases.zip': '23419000',
        'parfiles/h2o-co2_4000-5000.par': '15806626',
    }
    for name, bands, record in [
        ('Oak', 318, '15743843'),
        ('Proudspire', 64, '23838157'),
        ('Proudspire', 32, '23837929'),
    ]:
        for suffix in ('sf', 'sf_k'):
            expected[f'spectral_files/{name}/{bands}/{name}.{suffix}'] = record
    for folder, record in [('refractive', '23000222'), ('scattering', '19294180')]:
        (registry,) = (ROOT / 'src/proteus/data').glob(
            f'atmos_clim.{folder}.*aerosols.registry.txt'
        )
        for line in registry.read_text().splitlines():
            expected[f'{folder}/{line.split()[0]}'] = record
    rows = [line.split() for line in MANIFEST.read_text().splitlines()]
    assert len(rows) == len(expected)
    assert {path: record for path, record, _, _ in rows} == expected
    assert len({file_id for _, _, file_id, _ in rows}) == len(rows)
    for _, _, file_id, sha256 in rows:
        assert int(file_id) > 0 and len(bytes.fromhex(sha256)) == 32


def test_new_basic_request_requires_a_check_of_the_list(tmp_path, monkeypatch):
    """A changed AGNI script or list stops before any download and prints the new digest."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('HOME', str(tmp_path))
    script = tmp_path / 'AGNI/src/get_data.sh'
    script.parent.mkdir(parents=True)
    script.write_text('zenodo 1234 $stellar missing.txt\n')
    check = runpy.run_path(str(SCRIPT))['check_requests']

    def unexpected_download(*args, **kwargs):
        """Reject network access during the input check."""
        pytest.fail('A changed request must stop before the first download')

    monkeypatch.setattr(subprocess, 'run', unexpected_download)
    with pytest.raises(
        ValueError, match=f'^Compare get_data.* SCRIPT_SHA256 .*{digest(script)}$'
    ):
        runpy.run_path(str(SCRIPT), run_name='__main__')
    truncated = tmp_path / 'inputs.txt'
    truncated.write_text(''.join(MANIFEST.read_text().splitlines(keepends=True)[:-1]))
    with pytest.raises(
        ValueError, match=f'^Check ci_agni.* INPUTS_SHA256 .*{digest(truncated)}$'
    ):
        check(script, truncated)
    assert not (tmp_path / 'AGNI/res').exists()


def test_the_checked_request_installs_into_the_agni_checkout(tmp_path, monkeypatch):
    """A known request passes the check and hands the shipped list to the install."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('HOME', str(tmp_path))
    script = tmp_path / 'AGNI/src/get_data.sh'
    script.parent.mkdir(parents=True)
    script.write_text('basic request\n')
    main = runpy.run_path(str(SCRIPT))['main']
    installs = []
    monkeypatch.setitem(main.__globals__, 'SCRIPT_SHA256', digest(script))
    monkeypatch.setitem(main.__globals__, 'install', lambda *paths: installs.append(paths))
    main()
    assert installs == [(tmp_path / '.cache/proteus-agni', Path('AGNI/res'), MANIFEST)]
    script.write_text('another request\n')
    with pytest.raises(ValueError, match='^Compare get_data'):
        main()
    assert len(installs) == 1


@pytest.mark.parametrize('dataverse_first', [True, False])
@pytest.mark.parametrize(
    'first',
    ['ok', 'timeout', 'curl-timeout', 'http-error', 'connection-error', 'corrupt', 'both-fail'],
)
def test_restore_repairs_only_bad_files_and_checks_before_extraction(
    tmp_path, monkeypatch, first, dataverse_first
):
    """A bad archive must never reach the resource folder, even if it is a valid zip."""
    cache = tmp_path / 'cache'
    res = tmp_path / 'res'
    cache.mkdir()
    (cache / 'sun.txt').write_bytes(b'sun')
    (cache / 'stale.txt').write_bytes(b'stale')
    with ZipFile(cache / 'gases.zip', 'w') as archive:
        archive.writestr('old.nc', b'old')
    with ZipFile(tmp_path / 'good.zip', 'w') as archive:
        archive.writestr('H2O.nc', b'water')
        archive.writestr('_readme.txt', b'ignore')
        archive.writestr('MANIFEST.TXT', b'ignore')
    good = (tmp_path / 'good.zip').read_bytes()
    bad = (cache / 'gases.zip').read_bytes()
    manifest = tmp_path / 'list.txt'
    manifest.write_text(
        f'sun.txt 1 11 {hashlib.sha256(b"sun").hexdigest()}\n'
        f'gases.zip 2 22 {hashlib.sha256(good).hexdigest()}\n'
        f'new.txt 3 33 {hashlib.sha256(b"new").hexdigest()}\n'
    )
    calls = []

    def download(command, *, check, timeout):
        """Return a known payload for each URL and record the time limit in seconds."""
        url = command[-1]
        assert command[:-2] == ['curl', '-fsSL', '--connect-timeout', '10', '--output']
        assert check and timeout == (600 if Path(command[-2]).suffix == '.zip' else 30)
        calls.append(url)
        if len(calls) == 1 and first == 'timeout':
            raise subprocess.TimeoutExpired(command, timeout)
        errors = {'curl-timeout': 28, 'http-error': 22, 'connection-error': 7}
        if len(calls) == 1 and first in errors:
            raise subprocess.CalledProcessError(errors[first], command)
        payload = good if '22' in url or 'gases.zip' in url else b'new'
        if first == 'both-fail' or (len(calls) == 1 and first == 'corrupt'):
            payload = bad
        Path(command[command.index('--output') + 1]).write_bytes(payload)

    monkeypatch.setattr(subprocess, 'run', download)
    install = runpy.run_path(str(SCRIPT))['install']
    monkeypatch.setenv('DATAVERSE_FIRST', str(dataverse_first).lower())
    gas = [
        'https://dataverse.nl/api/access/datafile/22',
        'https://zenodo.org/records/2/files/gases.zip',
    ]
    new = [
        'https://dataverse.nl/api/access/datafile/33',
        'https://zenodo.org/records/3/files/new.txt',
    ]
    if not dataverse_first:
        gas.reverse()
        new.reverse()
    expected = gas[:1] if first == 'ok' else gas
    if first == 'both-fail':
        with pytest.raises(RuntimeError, match='gases.zip'):
            install(cache, res, manifest)
        assert not (res / 'H2O.nc').exists()
    else:
        install(cache, res, manifest)
        install(cache, res, manifest)
        expected.append(new[1] if first in ('timeout', 'curl-timeout') else new[0])
        assert (res / 'sun.txt').read_bytes() == b'sun'
        assert (res / 'new.txt').read_bytes() == b'new'
        assert (res / 'H2O.nc').read_bytes() == b'water'
        for name in ('_readme.txt', 'MANIFEST.TXT', 'stale.txt', 'gases.zip'):
            assert not (res / name).exists()
    assert not (res / 'old.nc').exists()
    assert calls == expected


@pytest.mark.parametrize('dataverse_first', [True, False])
@pytest.mark.parametrize(
    'results,servers,code',
    [
        # One letter per request: t and c time out (process, curl code 28), e ends with
        # the curl error code, w delivers a wrong file and . succeeds.
        ('te..', 'abbb', 18),
        ('ce..', 'abbb', 18),
        ('we..', 'abba', 18),
        ('et..', 'abaa', 18),
        ('eee..', 'ababa', 18),
        ('eet..', 'ababb', 18),
        ('eec..', 'ababb', 18),
        ('tee', 'abb', 18),
        ('cee', 'abb', 18),
        ('eeee', 'abab', 18),
        ('tt', 'ab', 18),
        ('cw', 'ab', 18),
        *(('ee..', 'abaa', code) for code in (7, 18, 22, 56)),
    ],
)
def test_transport_errors_get_one_retry_after_one_wait(
    tmp_path, monkeypatch, results, servers, code, dataverse_first
):
    """Wait once, then repeat each transport error once. Only a timeout changes the order."""
    monkeypatch.setenv('DATAVERSE_FIRST', str(dataverse_first).lower())
    manifest = tmp_path / 'inputs.txt'
    spectrum = hashlib.sha256(b'spectrum').hexdigest()
    manifest.write_text(f'a.sf_k 1 11 {spectrum}\nb.sf_k 2 22 {spectrum}\n')
    hosts = ['dataverse.nl', 'zenodo.org']
    names = dict(zip('ab', hosts if dataverse_first else reversed(hosts), strict=True))
    calls, waits = [], []

    def download(command, *, check, timeout):
        """Leave partial data unless the request succeeds."""
        assert check and timeout == 120
        result = results[len(calls)]
        calls.append(urlparse(command[-1]).hostname)
        Path(command[-2]).write_bytes(b'spectrum' if result == '.' else b'partial')
        if result == 't':
            raise subprocess.TimeoutExpired(command, timeout)
        if result in 'ec':
            raise subprocess.CalledProcessError(code if result == 'e' else 28, command)

    monkeypatch.setattr(subprocess, 'run', download)
    monkeypatch.setattr(time, 'sleep', lambda seconds: waits.append((len(calls), seconds)))
    install = runpy.run_path(str(SCRIPT))['install']
    cache, res = tmp_path / 'cache', tmp_path / 'res'
    if results.endswith('.'):
        install(cache, res, manifest)
        assert (res / 'b.sf_k').read_bytes() == b'spectrum'
    else:
        with pytest.raises(RuntimeError, match='a.sf_k'):
            install(cache, res, manifest)
        assert not (cache / 'a.sf_k').exists()
        assert not res.exists()
    assert calls == [names[server] for server in servers]
    assert waits == ([(2, 10)] if 'e' in results[:2] else [])


def test_gas_archive_requires_water_before_extraction(tmp_path):
    """Even a matching archive must supply the water data that AGNI reads."""
    archive = tmp_path / 'gases.zip'
    with ZipFile(archive, 'w') as stream:
        stream.writestr('CO2.nc', b'carbon dioxide')
    manifest = tmp_path / 'list.txt'
    manifest.write_text(f'gases.zip 2 22 {digest(archive)}\n')
    with pytest.raises(KeyError, match='H2O.nc'):
        runpy.run_path(str(SCRIPT))['install'](tmp_path, tmp_path / 'res', manifest)
    assert not (tmp_path / 'res/CO2.nc').exists()


def test_mirror_order_follows_timeouts_only_within_one_install(monkeypatch, tmp_path):
    """Keep the other mirror available and start each install in the configured order."""
    pytest.importorskip('hypothesis')
    from hypothesis import given, settings
    from hypothesis import strategies as st

    install = runpy.run_path(str(SCRIPT))['install']
    manifest = tmp_path / 'inputs.txt'
    sun = hashlib.sha256(b'sun').hexdigest()
    manifest.write_text(''.join(f'{i}.txt 1 {i} {sun}\n' for i in range(5)))

    @settings(max_examples=20, deadline=None)
    @given(st.booleans(), st.lists(st.booleans(), min_size=3, max_size=3))
    def check(dataverse_first, timeouts):
        """A cached file between downloads must preserve the order."""
        monkeypatch.setenv('DATAVERSE_FIRST', str(dataverse_first).lower())
        hosts = ['dataverse.nl', 'zenodo.org']
        first, second = hosts if dataverse_first else reversed(hosts)
        calls = []
        failures = set()

        def download(cmd, *, check, timeout):
            """Time out only the first attempt for each selected file."""
            target = Path(cmd[-2])
            calls.append(urlparse(cmd[-1]).hostname)
            if target.name in failures:
                failures.remove(target.name)
                raise subprocess.TimeoutExpired(cmd, timeout)
            target.write_bytes(b'sun')

        monkeypatch.setattr(subprocess, 'run', download)
        with TemporaryDirectory(dir=tmp_path) as folder:
            root = Path(folder)
            for run in range(2):
                cache = root / str(run)
                cache.mkdir()
                (cache / '3.txt').write_bytes(b'sun')
                calls.clear()
                failures.update(f'{i}.txt' for i, stop in enumerate(timeouts) if stop)
                install(cache, root / 'res', manifest)
                assert calls[0] == first
                assert len(calls) == 4 + sum(timeouts)
                assert calls[-1] == (first if sum(timeouts) % 2 == 0 else second)
                assert (root / 'res/4.txt').read_bytes() == b'sun'

    check()
