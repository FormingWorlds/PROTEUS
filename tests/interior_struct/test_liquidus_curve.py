"""Tests for the form of the liquidus in the P-S tables (interior_struct/zalmoxis.py).

``interior_struct.zalmoxis.liquidus_curve`` is ``'flat'`` by default. The key of the tables names
the curve only for ``'exact'``, so tables with a flat liquidus keep the key they have. A resumed
run keeps the curve it was started with, because its snapshots hold entropies.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import attrs
import pytest

from proteus.accretion.wrapper import IMPACT_CONFIG_FIELDS
from proteus.config import read_config_object
from proteus.config._struct import Struct, Zalmoxis
from proteus.interior_struct.liquidus_curve import run_liquidus_curve, table_liquidus_curve
from tests import test_proteus as harness
from tests.interior_struct.test_zalmoxis import (
    _generate_tables_stubbed,
    _resume_stubbed,
    _seed_tables,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _config(curve):
    """Mock config with the liquidus ``curve``; the stubbed table request sets the other fields."""
    config = MagicMock()
    config.interior_struct.zalmoxis.liquidus_curve = curve
    return config


def _key(flat_key, curve):
    """Key of the tables with ``curve`` in place of the flat liquidus of ``flat_key``."""
    if curve == 'flat':
        return flat_key
    return re.sub('(?=_brg=|_gen=)', '_liq=exact', flat_key, count=1)


@pytest.fixture(autouse=True)
def _own_folder(monkeypatch):
    """Keep the tables in the folder of the run."""
    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)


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


@pytest.mark.parametrize('two_phase', [False, True])
def test_only_the_exact_curve_reaches_the_generators_and_the_key(
    tmp_path, monkeypatch, two_phase
):
    """Both generators get ``liquidus_curve='exact'`` and the key names it before the entropy
    and the generator. With the flat curve the calls and the key have no such part."""
    marker = tmp_path / 'run' / 'data' / 'spider_eos' / '.cache_info.txt'
    phases = [str(tmp_path / name) if two_phase else None for name in ('solid', 'liquid')]
    for path in filter(None, phases):
        Path(path).write_text('table')
    keys, passed = {}, {}
    for curve in ('flat', 'exact'):
        _, bounds, tables, flat_key = _generate_tables_stubbed(
            tmp_path, monkeypatch, resume=False, config=_config(curve), phases=phases
        )
        keys[curve] = marker.read_text()
        passed[curve] = [mock.call_args.kwargs for mock in (bounds, tables)]
    assert all('liquidus_curve' not in kwargs for kwargs in passed['flat'])
    assert [kwargs['liquidus_curve'] for kwargs in passed['exact']] == ['exact', 'exact']
    assert keys == {'flat': flat_key, 'exact': _key(flat_key, 'exact')}


def test_a_new_run_with_the_other_curve_builds_new_tables(tmp_path, monkeypatch):
    """Tables of one curve in the folder of a new run are not used for the other curve; tables
    of the same curve are."""
    run_eos = tmp_path / 'run' / 'data' / 'spider_eos'
    run_eos.mkdir(parents=True)
    built = []
    for curve in ('flat', 'exact', 'exact', 'flat'):
        _, bounds, *_ = _generate_tables_stubbed(
            tmp_path, monkeypatch, resume=False, config=_config(curve)
        )
        built.append(bounds.call_count)
    assert built == [1, 1, 0, 1]


@pytest.mark.parametrize('held, other', [('flat', 'exact'), ('exact', 'flat')])
def test_a_resume_keeps_the_curve_of_its_tables(tmp_path, monkeypatch, caplog, held, other):
    """A resume with the other curve in the config keeps the tables and says so once."""
    folder = tmp_path / 'run' / 'data' / 'spider_eos'
    p, bounds, _ = _resume_stubbed(
        tmp_path,
        monkeypatch,
        lambda key: _seed_tables(folder, _key(key, held)),
        liquidus_curve=other,
    )
    bounds.assert_not_called()
    assert table_liquidus_curve(p.directories['spider_eos_dir']) == held
    kept = f'keeps its liquidus: liquidus_curve = {held!r}, not {other!r} of the config'
    assert caplog.text.count(kept) == 1
    assert run_liquidus_curve(p.config, str(tmp_path / 'run')) == held


@pytest.mark.parametrize('held, other', [('flat', 'exact'), ('exact', 'flat')])
def test_a_resume_records_the_curve_that_it_keeps(tmp_path, held, other):
    """``init_coupler.toml`` of a resume names the curve of the tables of the run, so the next
    resume keeps it when the tables are gone."""
    written = read_config_object(Path(harness.__file__).parents[1] / 'input' / 'dummy.toml')
    p, _ = harness._resumable_run_with_buoyancy(tmp_path, 'mixture')
    folder = tmp_path / 'data' / 'spider_eos'
    _seed_tables(folder, _key('P_max=3.500000e+11_brg=debye893_gen=0-0-0', held))
    p.config.interior_struct.module = 'zalmoxis'
    p.config.interior_struct.zalmoxis.mantle_eos = 'PALEOS:MgSiO3'
    p.config.interior_struct.zalmoxis.liquidus_curve = other
    p.config.write.side_effect = lambda path, overrides: written.write(
        path, {k: v for k, v in overrides.items() if k not in IMPACT_CONFIG_FIELDS}
    )
    with patch.object(type(p), '_resync_zalmoxis_mesh'):
        assert harness._resume_through_first_interior_step(p, lambda *a, **k: None) is None
    (folder / '.cache_info.txt').unlink()
    assert run_liquidus_curve(p.config, str(tmp_path)) == held
    assert p.config.interior_struct.zalmoxis.liquidus_curve == other


@pytest.mark.parametrize('held, other', [('flat', 'exact'), ('exact', 'flat')])
@pytest.mark.parametrize('shared', [False, True])
def test_new_tables_after_an_impact_keep_the_curve_of_the_run(
    tmp_path, monkeypatch, held, other, shared
):
    """The tables that a resumed run builds for a larger planet have the curve of its first
    tables, in the generators and in the key, so the melting curve does not change with the
    mass. This holds in the folder of the run and in a shared cache."""
    if shared:
        monkeypatch.setenv('PROTEUS_PS_CACHE_DIR', str(tmp_path / 'cache'))
    run_eos = tmp_path / 'run' / 'data' / 'spider_eos'
    flat_key = _generate_tables_stubbed(tmp_path, monkeypatch, resume=False, run=False)[-1]
    _seed_tables(run_eos, _key(flat_key, held))
    for mass in (1.2, 1.5):
        out, bounds, tables, _ = _generate_tables_stubbed(
            tmp_path, monkeypatch, resume=True, mass_tot=mass, config=_config(other)
        )
        for build in (bounds, tables):
            build.assert_called_once()
            assert build.call_args.kwargs.get('liquidus_curve', 'flat') == held
        assert table_liquidus_curve(out['eos_dir']) == held
        assert (out['eos_dir'] == str(run_eos)) is not shared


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
    config = _config('flat' if expected == 'exact' else 'exact')
    config.params.resume = True
    config.interior_struct.module = 'zalmoxis'
    config.interior_struct.zalmoxis.mantle_eos = 'PALEOS:MgSiO3'
    assert run_liquidus_curve(config, str(tmp_path)) == expected
    config.interior_struct.zalmoxis.mantle_eos = 'WolfBower2018:MgSiO3'
    config.planet.temperature_mode = 'adiabatic'
    assert run_liquidus_curve(config, str(tmp_path)) != expected  # reads no PALEOS table


def test_a_broken_run_record_stops_the_resume(tmp_path):
    """An unknown curve in ``init_coupler.toml`` stops the resume with the file and the value."""
    text = 'interior_struct.zalmoxis.liquidus_curve = "Exact"'
    (tmp_path / 'init_coupler.toml').write_text(text)
    config = _config('flat')
    config.params.resume = True
    config.interior_struct.module = 'zalmoxis'
    config.interior_struct.zalmoxis.mantle_eos = 'PALEOS:MgSiO3'
    with pytest.raises(RuntimeError, match="liquidus_curve is unknown: .*holds 'Exact'"):
        run_liquidus_curve(config, str(tmp_path))


def test_an_exact_curve_needs_a_zalmoxis_that_writes_it(tmp_path, monkeypatch):
    """With a Zalmoxis without the option, ``exact`` stops before a table is built and names the
    update; ``flat`` builds as before."""
    export = pytest.importorskip('zalmoxis.eos_export')
    monkeypatch.delattr(export, 'LIQUIDUS_CURVES', raising=False)
    with pytest.raises(RuntimeError, match="liquidus_curve = 'exact'.*update fwl-zalmoxis"):
        _generate_tables_stubbed(tmp_path, monkeypatch, resume=False, config=_config('exact'))
    assert not (tmp_path / 'run' / 'data' / 'spider_eos').exists()
    bounds = _generate_tables_stubbed(
        tmp_path, monkeypatch, resume=False, config=_config('flat')
    )[1]
    bounds.assert_called_once()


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
