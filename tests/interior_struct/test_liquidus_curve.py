"""Tests for the form of the liquidus in the P-S tables (interior_struct/zalmoxis.py).

``interior_struct.zalmoxis.liquidus_curve`` is ``'flat'`` by default. The key of the tables names
the curve only for ``'exact'``, so tables with a flat liquidus keep the key they have.
"""

from __future__ import annotations

import inspect
import logging
from unittest.mock import MagicMock

import attrs
import pytest

from proteus.config._struct import Struct, Zalmoxis
from tests.interior_struct.test_zalmoxis import _generate_tables_stubbed, _seed_tables

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

LOGGER = 'fwl.proteus.interior_struct'


def _config(curve):
    """Mock config with the liquidus ``curve``; the stubbed table request sets the other fields."""
    config = MagicMock()
    config.interior_struct.zalmoxis.liquidus_curve = curve
    return config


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


def test_only_the_exact_curve_reaches_the_generators_and_the_key(tmp_path, monkeypatch):
    """Both generators get ``liquidus_curve='exact'`` and the key names it before the entropy
    and the generator. With the flat curve the calls and the key have no such part."""
    marker = tmp_path / 'run' / 'data' / 'spider_eos' / '.cache_info.txt'
    marker.parent.mkdir(parents=True)
    keys, passed = {}, {}
    for curve in ('flat', 'exact'):
        _, bounds, tables, _ = _generate_tables_stubbed(
            tmp_path, monkeypatch, resume=False, config=_config(curve)
        )
        keys[curve] = marker.read_text()
        passed[curve] = [mock.call_args.kwargs for mock in (bounds, tables)]
    assert all('liquidus_curve' not in kwargs for kwargs in passed['flat'])
    assert [kwargs['liquidus_curve'] for kwargs in passed['exact']] == ['exact', 'exact']
    assert '_liq' not in keys['flat']
    settings, _, rest = keys['exact'].partition('_liq=exact')
    assert settings + rest == keys['flat']
    assert rest.startswith(('_brg=', '_gen='))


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


@pytest.mark.parametrize('now, then', [('exact', 'flat'), ('flat', 'exact')])
def test_a_resumed_run_keeps_the_curve_of_its_tables(tmp_path, monkeypatch, caplog, now, then):
    """A resume with the other curve in the config keeps the tables and warns of the change."""
    run_eos = tmp_path / 'run' / 'data' / 'spider_eos'
    run_eos.mkdir(parents=True)
    _generate_tables_stubbed(tmp_path, monkeypatch, resume=False, config=_config(then))
    key = (run_eos / '.cache_info.txt').read_text()
    _seed_tables(run_eos, key)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        _, bounds, *_ = _generate_tables_stubbed(
            tmp_path, monkeypatch, resume=True, config=_config(now)
        )
    bounds.assert_not_called()
    assert (run_eos / '.cache_info.txt').read_text() == key
    assert (run_eos / 'liquidus_P-S.dat').read_text() == 'OLD'
    assert 'ignores the changed settings' in caplog.text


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
