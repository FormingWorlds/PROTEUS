"""Tests for the form of the liquidus in the P-S tables (interior_struct/table_options.py).

``interior_struct.zalmoxis.liquidus_curve`` is ``'flat'`` by default. The key of the tables names
the curve only for ``'exact'``, so tables with a flat liquidus keep the key they have. A resumed
run keeps the curve it was started with, because its snapshots hold entropies.
"""

from __future__ import annotations

import inspect
import re
import shutil
import tomllib
from pathlib import Path
from unittest.mock import MagicMock, patch

import attrs
import pytest

from proteus.accretion.wrapper import IMPACT_CONFIG_FIELDS
from proteus.config import read_config_object
from proteus.config._struct import Struct, Zalmoxis
from proteus.interior_struct import table_options as opts
from proteus.interior_struct import zalmoxis as zmod
from proteus.interior_struct.table_options import LIQUIDUS_CURVE
from proteus.interior_struct.zalmoxis import PS_CACHE_POINTER_NAME, read_ps_cache_pointer
from tests import test_proteus as harness
from tests.interior_struct.test_zalmoxis import (
    _generate_tables_stubbed,
    _resume_stubbed,
    _seed_tables,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _config(curve, *, resume=True):
    """Mock config of a run that reads the PALEOS tables, with the liquidus ``curve``."""
    config = MagicMock()
    config.interior_struct.zalmoxis.liquidus_curve = curve
    config.params.resume = resume
    config.interior_struct.module = 'zalmoxis'
    config.interior_struct.zalmoxis.mantle_eos = 'PALEOS:MgSiO3'
    return config


def _run_curve(config, folder):
    """Liquidus that a start of the run in ``folder`` chooses."""
    return opts.select_value(LIQUIDUS_CURVE, config, str(folder))


def _tables(tmp_path, monkeypatch, curve, *, resume, **kwargs):
    """The stubbed table request of a run with ``curve`` in its config, after its start."""
    config = _config(curve, resume=resume)
    _run_curve(config, tmp_path / 'run')
    return _generate_tables_stubbed(
        tmp_path, monkeypatch, resume=resume, config=config, **kwargs
    )


def _key(flat_key, curve):
    """Key of the tables with ``curve`` in place of the flat liquidus of ``flat_key``."""
    if curve == 'flat':
        return flat_key
    return re.sub('(?=_brg=|_gen=)', '_liq=exact', flat_key, count=1)


@pytest.fixture(autouse=True)
def _own_folder(monkeypatch):
    """Keep the tables in the folder of the run, and the choice of a run in its test."""
    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    monkeypatch.setitem(opts._generator_values, LIQUIDUS_CURVE, 'flat')


@pytest.fixture
def exact_option(monkeypatch):
    """The stubbed generators stand for a Zalmoxis with the exact liquidus."""
    monkeypatch.setattr('zalmoxis.eos_export.LIQUIDUS_CURVES', ('flat', 'exact'), raising=False)


def test_config_option_defaults_to_the_flat_liquidus():
    """The default is ``flat``; ``exact`` is stored as given."""
    assert Zalmoxis().liquidus_curve == 'flat'
    exact = Struct(zalmoxis=Zalmoxis(liquidus_curve='exact'))
    assert exact.zalmoxis.liquidus_curve == 'exact'


def test_config_option_refuses_every_other_value():
    """Any other string, number, bool, list or missing value raises."""
    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')
    other = st.text().filter(lambda s: s not in ('flat', 'exact'))
    numbers = st.floats(allow_nan=True, allow_infinity=True) | st.integers() | st.booleans()

    @hypothesis.settings(max_examples=200, deadline=None)
    @hypothesis.given(other | numbers | st.none() | st.lists(st.just('exact')))
    def _check(value):
        with pytest.raises((ValueError, TypeError), match='liquidus_curve'):
            Zalmoxis(liquidus_curve=value)

    _check()
    for near in ('Exact', 'exact ', 'flattened', ''):
        with pytest.raises(ValueError, match='liquidus_curve'):
            Zalmoxis(liquidus_curve=near)


@pytest.mark.usefixtures('exact_option')
@pytest.mark.parametrize('has_phase_pair', [False, True])
def test_only_the_exact_curve_reaches_the_generators_and_the_key(
    tmp_path, monkeypatch, has_phase_pair
):
    """Both generators get ``liquidus_curve='exact'`` and the key names it before the entropy
    and the generator. With the flat curve the calls and the key have no such part."""
    marker = tmp_path / 'run' / 'data' / 'spider_eos' / '.cache_info.txt'
    phases = [str(tmp_path / name) if has_phase_pair else None for name in ('solid', 'liquid')]
    for path in filter(None, phases):
        Path(path).write_text('table')
    keys, passed = {}, {}
    for curve in ('flat', 'exact'):
        _, bounds, tables, _ = _tables(
            tmp_path, monkeypatch, curve, resume=False, phases=phases
        )
        keys[curve] = marker.read_text()
        passed[curve] = [mock.call_args.kwargs for mock in (bounds, tables)]
    assert all('liquidus_curve' not in kwargs for kwargs in passed['flat'])
    assert [kwargs['liquidus_curve'] for kwargs in passed['exact']] == ['exact', 'exact']
    assert keys['exact'] == _key(keys['flat'], 'exact')
    assert '_liq=' not in keys['flat'] and keys['exact'].count('_liq=exact_') == 1


@pytest.mark.usefixtures('exact_option')
def test_a_new_run_with_the_other_curve_builds_new_tables(tmp_path, monkeypatch):
    """Tables of one curve in the folder of a new run are not used for the other curve; tables
    of the same curve are."""
    built = []
    for curve in ('flat', 'exact', 'exact', 'flat'):
        found, bounds, *_ = _tables(tmp_path, monkeypatch, curve, resume=False)
        built.append(bounds.call_count)
        assert opts.table_value(LIQUIDUS_CURVE, found['eos_dir']) == curve
    assert built == [1, 1, 0, 1]


@pytest.mark.parametrize('held, other', [('flat', 'exact'), ('exact', 'flat')])
def test_a_resume_keeps_the_curve_of_its_tables(tmp_path, monkeypatch, caplog, held, other):
    """A resume with the other curve in the config and in the run record keeps the tables and
    says so once. It writes no table, so a Zalmoxis without the option is enough."""
    monkeypatch.delattr('zalmoxis.eos_export.LIQUIDUS_CURVES', raising=False)
    folder = tmp_path / 'run' / 'data' / 'spider_eos'

    def seed(key):
        _seed_tables(folder, _key(key, held))
        with (tmp_path / 'run' / 'init_coupler.toml').open('a') as record:
            record.write(f'liquidus_curve = "{other}"\n')

    p, bounds, _ = _resume_stubbed(
        tmp_path,
        monkeypatch,
        seed,
        liquidus_curve=other,
    )
    bounds.assert_not_called()
    assert opts.table_value(LIQUIDUS_CURVE, p.directories['spider_eos_dir']) == held
    assert opts.selected_value(LIQUIDUS_CURVE) == held
    assert (folder / 'liquidus_P-S.dat').read_text() == 'OLD'
    # The kept tables are asked for again, as after a change of the dissolved volatiles.
    out, bounds, *_ = _generate_tables_stubbed(
        tmp_path, monkeypatch, resume=True, config=p.config
    )
    bounds.assert_not_called()
    assert out['eos_dir'] == str(folder)
    kept = f'keeps its liquidus: liquidus_curve = {held!r}, not {other!r} of the config'
    assert caplog.text.count(kept) == 1
    for warning in ('ignores the changed settings', 'current key is not checked'):
        assert warning not in caplog.text


@pytest.mark.physics_invariant
@pytest.mark.parametrize('configured', ['flat', 'exact'])
@pytest.mark.parametrize('local, shared', [('flat', 'exact'), ('exact', 'flat')])
def test_kept_tables_with_the_other_curve_stop_the_run(
    tmp_path, monkeypatch, caplog, local, shared, configured
):
    """The run keeps the curve of its own folder, whatever the config names. A shared set that
    fits the planet mass and holds the other curve stops the run; every file stays as it is, and
    no message says that these tables are kept."""
    data, cache = tmp_path / 'run' / 'data', tmp_path / 'cache'
    for path, mass, curve in ((data / 'spider_eos', 1.5, local), (cache, 1.0, shared)):
        key = _generate_tables_stubbed(
            tmp_path, monkeypatch, resume=True, run=False, mass_tot=mass
        )[-1]
        _seed_tables(path, _key(key, curve))
    (data / PS_CACHE_POINTER_NAME).write_text(str(cache))
    before = {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    match = f'cache hold liquidus_curve = {shared!r}, the run uses {local!r}'
    with pytest.raises(RuntimeError, match=match):
        _tables(tmp_path, monkeypatch, configured, resume=True)
    assert before == {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    assert 'keeps its original' not in caplog.text
    assert str(cache) not in zmod._PS_RESUME_REPORTED


@pytest.mark.parametrize('held, other', [('flat', 'exact'), ('exact', 'flat')])
def test_a_resume_records_the_curve_that_it_keeps(tmp_path, proteus_root, held, other):
    """``init_coupler.toml`` of a resume names the curve of the tables of the run, so the next
    resume keeps it when the tables are gone."""
    written = read_config_object(proteus_root / 'input' / 'dummy.toml')
    written.interior_struct.zalmoxis.liquidus_curve = other
    p, _ = harness._resumable_run_with_buoyancy(tmp_path, 'mixture')
    folder = tmp_path / 'data' / 'spider_eos'
    _seed_tables(folder, _key('P_max=3.500000e+11_brg=paleos_gen=0-0-0', held))
    p.config.interior_struct.module = 'zalmoxis'
    p.config.interior_struct.zalmoxis.mantle_eos = 'PALEOS:MgSiO3'
    p.config.interior_struct.zalmoxis.liquidus_curve = other
    p.config.write.side_effect = lambda path, overrides: written.write(
        path, {k: v for k, v in overrides.items() if k not in IMPACT_CONFIG_FIELDS}
    )
    with patch.object(type(p), '_resync_zalmoxis_mesh'):
        assert harness._resume_through_first_interior_step(p, lambda *a, **k: None) is None
    record = tomllib.loads((tmp_path / 'init_coupler.toml').read_text())
    assert record['interior_struct']['zalmoxis']['liquidus_curve'] == held
    (folder / '.cache_info.txt').unlink()
    assert _run_curve(p.config, tmp_path) == held
    assert p.config.interior_struct.zalmoxis.liquidus_curve == other


@pytest.mark.usefixtures('exact_option')
@pytest.mark.parametrize('held, other', [('flat', 'exact'), ('exact', 'flat')])
@pytest.mark.parametrize('shared', [False, True])
def test_new_tables_after_an_impact_keep_the_curve_of_the_run(
    tmp_path, monkeypatch, held, other, shared
):
    """The tables that a resumed run builds for a larger planet have the curve of its first
    tables, in the generators and in the key, so the melting curve does not change with the
    mass. This holds in the folder of the run, and for a run whose tables are only in a shared
    cache, where the earlier set is gone at the second impact."""
    run_eos = tmp_path / 'run' / 'data' / 'spider_eos'
    flat_key = _generate_tables_stubbed(tmp_path, monkeypatch, resume=False, run=False)[-1]
    first = tmp_path / 'cache' / 'first' if shared else run_eos
    _seed_tables(first, _key(flat_key, held))
    run_eos.parent.mkdir(parents=True, exist_ok=True)
    record = f'[interior_struct.zalmoxis]\nliquidus_curve = "{other}"\n'
    (tmp_path / 'run' / 'init_coupler.toml').write_text(record)  # the key of the tables wins
    if shared:
        monkeypatch.setenv('PROTEUS_PS_CACHE_DIR', str(tmp_path / 'cache'))
        (run_eos.parent / PS_CACHE_POINTER_NAME).write_text(str(first))
    for mass in (1.2, 1.5):
        out, bounds, tables, _ = _tables(
            tmp_path, monkeypatch, other, resume=True, mass_tot=mass
        )
        for build in (bounds, tables):
            build.assert_called_once()
            assert build.call_args.kwargs.get('liquidus_curve', 'flat') == held
        assert opts.table_value(LIQUIDUS_CURVE, out['eos_dir']) == held
        assert run_eos.exists() is not shared
        if shared:
            assert read_ps_cache_pointer(str(tmp_path / 'run')) == out['eos_dir']
            shutil.rmtree(first, ignore_errors=True)


@pytest.mark.parametrize(
    'line, expected',
    [('liquidus_curve = "exact"', 'exact'), ('brg_entropy = "paleos"', 'flat'), (None, 'flat')],
    ids=['exact', 'record_without_the_field', 'no_record'],
)
def test_a_resume_without_tables_reads_the_run_record(tmp_path, line, expected):
    """A run that lost its tables follows ``init_coupler.toml``; a record without the field is
    of a version that had only the flat curve."""
    if line:
        text = f'[interior_struct.zalmoxis]\n{line}\n'
        (tmp_path / 'init_coupler.toml').write_text(text)
    configured = 'flat' if expected == 'exact' else 'exact'
    config = _config(configured)
    assert _run_curve(config, tmp_path) == expected
    config.interior_struct.zalmoxis.mantle_eos = 'WolfBower2018:MgSiO3'
    config.planet.temperature_mode = 'adiabatic'
    assert _run_curve(config, tmp_path) == configured  # reads no PALEOS table


def test_a_broken_run_record_stops_the_resume(tmp_path):
    """An unknown curve in ``init_coupler.toml`` stops the resume with the file and the value,
    before the process takes a curve."""
    text = 'interior_struct.zalmoxis.liquidus_curve = "Exact"'
    (tmp_path / 'init_coupler.toml').write_text(text)
    match = "liquidus_curve is unknown: .*init_coupler.toml holds 'Exact'"
    with pytest.raises(RuntimeError, match=match):
        _run_curve(_config('exact'), tmp_path)
    assert opts.selected_value(LIQUIDUS_CURVE) == 'flat'


def test_an_exact_curve_needs_a_zalmoxis_that_writes_it(tmp_path, monkeypatch):
    """With a Zalmoxis without the option, ``exact`` stops before a table is built and names the
    update; ``flat`` builds as before."""
    export = pytest.importorskip('zalmoxis.eos_export')
    monkeypatch.delattr(export, 'LIQUIDUS_CURVES', raising=False)
    build = MagicMock()
    with pytest.raises(RuntimeError, match="liquidus_curve = 'exact'.*update fwl-zalmoxis"):
        _tables(tmp_path, monkeypatch, 'exact', resume=False, on_build=build)
    build.assert_not_called()
    assert not (tmp_path / 'run' / 'data' / 'spider_eos').exists()
    bounds = _tables(tmp_path, monkeypatch, 'flat', resume=False)[1]
    bounds.assert_called_once()


@pytest.mark.usefixtures('exact_option')
def test_a_finished_exact_table_set_needs_no_zalmoxis_that_writes_it(tmp_path, monkeypatch):
    """A second run with the same settings reads the exact tables of a shared folder also with a
    Zalmoxis that writes only the flat liquidus."""
    monkeypatch.setenv('PROTEUS_PS_CACHE_DIR', str(tmp_path / 'cache'))
    first, bounds, *_ = _tables(tmp_path, monkeypatch, 'exact', resume=False)
    bounds.assert_called_once()
    monkeypatch.delattr('zalmoxis.eos_export.LIQUIDUS_CURVES')
    second, bounds, *_ = _tables(tmp_path, monkeypatch, 'exact', resume=False)
    bounds.assert_not_called()
    assert second == first and '_liq-exact' in first['eos_dir']


@pytest.mark.parametrize('value', ['bogus', 'Exact', '', None, True])
def test_the_process_takes_no_unknown_liquidus(tmp_path, monkeypatch, value):
    """A liquidus outside the config choices, as in the key of tables that a later PROTEUS wrote,
    stops the run and leaves the choice of the process."""
    with pytest.raises(ValueError, match='liquidus_curve.*flat.*exact'):
        opts.use_value(LIQUIDUS_CURVE, value)
    assert opts.selected_value(LIQUIDUS_CURVE) == 'flat'
    if value == 'bogus':
        key = _tables(tmp_path, monkeypatch, 'flat', resume=False)[-1]
        _seed_tables(tmp_path / 'run' / 'data' / 'spider_eos', key + '_liq=bogus')
        with pytest.raises(ValueError, match='bogus'):
            _tables(tmp_path, monkeypatch, 'flat', resume=True)


def test_config_options_are_the_ones_of_zalmoxis():
    """The config accepts the names and the default of the installed Zalmoxis."""
    export = pytest.importorskip('zalmoxis.eos_export')
    options = getattr(export, 'LIQUIDUS_CURVES', None)
    if options is None:
        pytest.skip('the installed Zalmoxis writes only the flat liquidus')
    field = attrs.fields(Zalmoxis).liquidus_curve
    assert set(options) == set(field.validator.options)
    for build in (export.generate_spider_phase_boundaries, export.generate_spider_eos_tables):
        default = inspect.signature(build).parameters['liquidus_curve'].default
        assert default == Zalmoxis().liquidus_curve
