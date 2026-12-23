"""The init_coupler.toml of a run gives the configuration of that run when it is loaded again.

Covers the settings whose unset default follows other settings: the record holds the value in
use, and a file that says "none" for one of them gets one warning that names this value.
"""

from __future__ import annotations

import logging
import math
import tempfile
import tomllib
from functools import reduce
from operator import attrgetter
from pathlib import Path

import attrs
import pytest
import tomlkit
from helpers import PROTEUS_ROOT

from proteus import Proteus
from proteus.config import (
    Config,
    UnknownConfigKeyError,
    read_config,
    read_config_object,
    structure_config,
)
from tests.config.test_config import _run_start_and_read_written_config

hypothesis = pytest.importorskip('hypothesis')
st = pytest.importorskip('hypothesis.strategies')

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

# The value in use of each setting that is left unset, read from the config of a run.
IN_USE = {
    'accretion.remelt': lambda c: c.accretion.remelt_mode,
    'escape.hill_clamp': lambda c: c.escape.effective_hill_clamp,
    'escape.reservoir': lambda c: c.escape.effective_reservoir,
    'escape.zephyrus.tidal': lambda c: c.escape.zephyrus.effective_tidal,
    'interior_energetics.aragog.lid_delta_on': lambda c: (
        c.interior_energetics.solid_cond * c.atmos_clim.surface_d / c.atmos_clim.surface_k
    ),
    'interior_energetics.trans_mixing': lambda c: c.interior_energetics.module == 'spider',
    'outgas.lid_seal.delta_open': lambda c: c.outgas.lid_seal.delta_open_value,
    'outgas.lid_seal.phi_open': lambda c: c.outgas.lid_seal.phi_open_value,
}
STEP_CAPS = {
    f'interior_energetics.aragog.{name}_step_cap' for name in ('phi', 'temperature', 'entropy')
}


def _leaves(cls, prefix=''):
    """Yield the dotted key and the attrs field of every setting below an attrs class."""
    for f in attrs.fields(attrs.resolve_types(cls)):
        if attrs.has(f.type):
            yield from _leaves(f.type, f'{prefix}{f.name}.')
        else:
            yield f'{prefix}{f.name}', f


LEAVES = dict(_leaves(Config))
STRIDE = 12
# Settings that a start or the version check writes, whatever the file says.
SET_BY_THE_START = ('config_version', 'params.offline', 'params.resume')
GIVEN = 'given'


def _put(raw, key, value):
    """Set a dotted key of a raw config dict, or remove it when the value is None."""
    *parents, leaf = key.split('.')
    table = reduce(lambda t, name: t.setdefault(name, {}), parents, raw)
    if value is None:
        table.pop(leaf, None)
    else:
        table[leaf] = value


def _config(changes, base='minimal'):
    """The config of an input file with the settings of ``changes``."""
    raw = read_config(PROTEUS_ROOT / 'input' / f'{base}.toml')
    for key, value in changes.items():
        _put(raw, key, value)
    return structure_config(raw, 'case.toml')


def _load(changes, folder):
    """The config of a file with the settings of ``changes``, read by the checked loader."""
    raw = read_config(PROTEUS_ROOT / 'input' / 'minimal.toml')
    for key, value in changes.items():
        _put(raw, key, value)
    path = folder / 'case.toml'
    path.write_text(tomlkit.dumps(raw))
    return read_config_object(path)


def _none_warnings(caplog):
    """The messages of the loader about settings that a file gives as "none"."""
    return [r.getMessage() for r in caplog.records if 'does not switch' in r.getMessage()]


def _other_values(field, value):
    """Other values to try for a setting, not all of them accepted by the config."""
    options = getattr(field.validator, 'options', None)
    if options:
        return [option for option in options if option != value]
    if isinstance(value, bool):
        return [not value]
    if value is None:
        return [0.5, 2, True, 'other']
    if isinstance(value, str):
        return ['none', 0.5, f'{value}_other']
    if isinstance(value, int):
        return [value + 1, value - 1]
    if isinstance(value, float):
        return [value * 1.5, value / 2, 0.5, 2.0]
    return []


def _assert_same_config(run, record):
    """Every setting of a loaded record equals the setting of the run; a setting that the run
    left unset and that follows other settings holds the value in use."""
    for key in LEAVES:
        old, new = attrgetter(key)(run), attrgetter(key)(record)
        if key in STEP_CAPS:
            # a cap that is off is recorded as -1
            old, new = max(old, 0.0), max(new, 0.0)
        elif key == 'interior_energetics.aragog.allow_resume_law_change':
            old = False
        elif key in IN_USE and old is None:
            old = IN_USE[key](run)
        assert new == old, f'{key}: the run has {old!r}, its record gives {new!r}'


@pytest.mark.parametrize('start', range(STRIDE))
def test_every_setting_of_a_run_survives_its_record(start, tmp_path):
    """The record of a run in which every STRIDE-th setting has another value gives the same
    settings; the settings without an accepted other value are a small part."""
    keys = [key for key in sorted(LEAVES)[start::STRIDE] if key not in SET_BY_THE_START]
    changed = {}
    run = _config(changed)
    for key in keys:
        current = attrgetter(key)(run)
        for value in _other_values(LEAVES[key], current):
            if value == current:
                continue
            try:
                run = _config({**changed, key: value})
            except ValueError:
                continue
            changed[key] = value
            break
    assert len(changed) > 0.7 * len(keys), sorted(set(keys) - set(changed))
    record = _run_start_and_read_written_config(run, tmp_path)
    assert record.linked_defaults() == {}
    _assert_same_config(run, record)


# No shrinking: it runs into the time limit, which then hides the setting that differs.
@hypothesis.settings(
    max_examples=60,
    deadline=None,
    derandomize=True,
    phases=[hypothesis.Phase.explicit, hypothesis.Phase.generate],
)
@hypothesis.given(
    escape=st.sampled_from(['dispatcher', 'el', 'dummy', 'none']),
    base=st.sampled_from(['minimal', 'dummy', 'all_options']),
    skin=st.tuples(st.floats(1e-3, 1.0), st.floats(0.1, 10.0), st.floats(1.0, 10.0)),
    seal=st.tuples(st.floats(1.0, 1e5), st.floats(0.01, 0.94)),
    unset=st.fixed_dictionaries(
        {key: st.sampled_from([None, 'none', GIVEN]) for key in IN_USE}
    ),
    clamp=st.booleans(),
    tidal=st.booleans(),
    interior=st.sampled_from(['aragog', 'spider', 'dummy']),
    mixing=st.booleans(),
)
def test_linked_settings_of_a_run_survive_its_record(
    escape, base, skin, seal, unset, clamp, tidal, interior, mixing
):
    """The settings that follow the escape scheme, the skin or the lid seal have the same
    value in the run and in its record, given or left unset."""
    changes = {'escape.module': escape}
    if escape in ('dispatcher', 'el'):
        changes = {
            'escape.module': 'zephyrus',
            'escape.zephyrus.scheme': escape,
            'star.module': 'mors',
            'star.mors.tracks': 'spada',
        }
    changes |= {
        'atmos_clim.surface_d': skin[0],
        'atmos_clim.surface_k': skin[1],
        'interior_energetics.solid_cond': skin[2],
        'interior_energetics.module': interior,
        'outgas.lid_seal.delta_close': seal[0],
        'outgas.lid_seal.phi_close': seal[1],
    }
    given_values = {
        'accretion.remelt': 'full',
        'escape.hill_clamp': clamp,
        'escape.reservoir': 'pxuv' if escape == 'dispatcher' else 'bulk',
        'escape.zephyrus.tidal': tidal,
        'interior_energetics.aragog.lid_delta_on': 0.03,
        'interior_energetics.trans_mixing': mixing,
        'outgas.lid_seal.delta_open': 0.7 * seal[0],
        'outgas.lid_seal.phi_open': seal[1] + 0.01,
    }
    changes |= {k: given_values[k] if how == GIVEN else how for k, how in unset.items()}
    run = _config(changes, base)
    with tempfile.TemporaryDirectory() as folder:
        record = _run_start_and_read_written_config(run, Path(folder))
    _assert_same_config(run, record)
    for key, in_use in IN_USE.items():
        assert attrgetter(key)(record) is not None
        if key != 'interior_energetics.aragog.lid_delta_on':
            assert in_use(record) == in_use(run), key


@pytest.mark.parametrize(
    ('changes', 'expected'),
    [
        (
            {'escape.module': 'zephyrus', 'escape.zephyrus.scheme': 'dispatcher'},
            {
                'escape.reservoir': 'pxuv',
                'escape.hill_clamp': False,
                'escape.zephyrus.tidal': True,
            },
        ),
        (
            {
                'escape.module': 'zephyrus',
                'escape.zephyrus.scheme': 'el',
                'star.module': 'mors',
                'star.mors.tracks': 'spada',
            },
            {
                'escape.reservoir': 'outgas',
                'escape.hill_clamp': True,
                'escape.zephyrus.tidal': False,
            },
        ),
        (
            {'escape.module': 'dummy', 'escape.zephyrus.scheme': 'dispatcher'},
            {
                'escape.reservoir': 'outgas',
                'escape.hill_clamp': True,
                'escape.zephyrus.tidal': True,
            },
        ),
        ({'accretion.module': 'none'}, {'accretion.remelt': 'full'}),
        (
            {'outgas.lid_seal.delta_close': 400.0, 'outgas.lid_seal.phi_close': 0.25},
            {'outgas.lid_seal.delta_open': 200.0, 'outgas.lid_seal.phi_open': 0.3},
        ),
        (
            {
                'interior_energetics.solid_cond': 3.0,
                'atmos_clim.surface_d': 0.02,
                'atmos_clim.surface_k': 1.5,
            },
            {'interior_energetics.aragog.lid_delta_on': 0.04},
        ),
        (
            {'interior_energetics.module': 'aragog'},
            {'interior_energetics.trans_mixing': False},
        ),
        (
            {'interior_energetics.module': 'spider'},
            {'interior_energetics.trans_mixing': True},
        ),
    ],
    ids=[
        'dispatcher',
        'energy-limited',
        'dummy-escape',
        'no-accretion',
        'lid-seal',
        'lid-onset',
        'aragog-mixing',
        'spider-mixing',
    ],
)
def test_the_record_holds_the_value_in_use_of_an_unset_setting(changes, expected, tmp_path):
    """The record of a run names the value, not "none", for each setting left unset."""
    run = _config({**changes, **dict.fromkeys(IN_USE)})
    assert [attrgetter(key)(run) for key in expected] == [None] * len(expected)
    record = _run_start_and_read_written_config(run, tmp_path)
    for key, value in expected.items():
        got = attrgetter(key)(record)
        assert type(got) is type(value)
        assert got == (pytest.approx(value, rel=1e-12) if type(value) is float else value)


def test_a_setting_given_in_the_file_stays_in_the_record(tmp_path):
    """A given value that differs from the default in use goes into the record as given."""
    given_values = {
        'escape.hill_clamp': True,
        'escape.zephyrus.tidal': False,
        'outgas.lid_seal.delta_open': 1234.0,
        'interior_energetics.aragog.lid_delta_on': 0.021,
    }
    run = _config(
        {'escape.module': 'zephyrus', 'escape.zephyrus.scheme': 'dispatcher', **given_values}
    )
    record = _run_start_and_read_written_config(run, tmp_path)
    assert run.linked_defaults().keys().isdisjoint(given_values)
    assert {k: attrgetter(k)(record) for k in given_values} == given_values


def test_a_file_that_says_none_gets_one_warning_with_the_values_in_use(tmp_path, caplog):
    """One warning names each setting given as "none" and the value the run takes."""
    changes = {'escape.module': 'zephyrus', 'escape.zephyrus.scheme': 'dispatcher'}
    with caplog.at_level(logging.WARNING):
        _load(
            {
                **changes,
                **dict.fromkeys(IN_USE),
                'escape.zephyrus.tidal': 'none',
                'escape.reservoir': 'none',
                'outgas.lid_seal.phi_open': 'none',
            },
            tmp_path,
        )
    messages = _none_warnings(caplog)
    assert len(messages) == 1
    message = messages[0]
    assert 'case.toml' in message
    assert 'escape.zephyrus.tidal = true' in message
    assert 'escape.reservoir = "pxuv"' in message
    assert 'outgas.lid_seal.phi_open = 0.35' in message
    assert 'hill_clamp' not in message and 'remelt' not in message


@pytest.mark.parametrize('value', [None, True, False])
def test_an_absent_or_given_setting_gets_no_warning(value, tmp_path, caplog):
    """Only the text "none" is announced: an absent key and a boolean are clear."""
    with caplog.at_level(logging.WARNING):
        cfg = _load(
            {
                'escape.module': 'zephyrus',
                **dict.fromkeys(IN_USE),
                'escape.zephyrus.tidal': value,
                'orbit.axial_period': 'none',
            },
            tmp_path,
        )
    assert cfg.escape.zephyrus.tidal is value
    assert _none_warnings(caplog) == []


def test_a_file_that_proteus_writes_gets_no_warning(tmp_path, caplog):
    """The record of a run and the file of a grid case load without the warning; the case
    leaves the settings out, so that they follow a changed escape scheme."""
    run = _config(dict.fromkeys(IN_USE))
    case = tmp_path / 'case.toml'
    run.write(str(case))
    raw = tomllib.loads(case.read_text())
    for key in IN_USE:
        *parents, leaf = key.split('.')
        assert leaf not in reduce(lambda t, name: t[name], parents, raw)
    with caplog.at_level(logging.WARNING):
        assert read_config_object(case) == run
        _run_start_and_read_written_config(run, tmp_path)
    assert _none_warnings(caplog) == []


def test_a_saturation_skin_has_no_onset_thickness_to_record(tmp_path, caplog):
    """A saturation skin gives no fixed lid onset thickness, so the record leaves it out."""
    skin = {
        'atmos_clim.surf_state': 'skin',
        'atmos_clim.surface_d': 'saturation',
        'atmos_clim.surface_k': 'saturation',
        'interior_energetics.aragog.lid_delta_on': 'none',
    }
    with caplog.at_level(logging.WARNING):
        run = _load(skin, tmp_path)
        record = _run_start_and_read_written_config(run, tmp_path)
    assert record.interior_energetics.aragog.lid_delta_on is None
    assert record.atmos_clim.surface_d == 'saturation'
    raw = tomllib.loads((tmp_path / 'output' / 'init_coupler.toml').read_text())
    assert 'lid_delta_on' not in raw['interior_energetics']['aragog']
    assert _none_warnings(caplog) == []


@pytest.mark.parametrize(
    ('key', 'value', 'linked'),
    [
        ('atmos_clim.surface_k', math.inf, 'interior_energetics.aragog.lid_delta_on'),
        ('atmos_clim.surface_d', 1e308, 'interior_energetics.aragog.lid_delta_on'),
        ('outgas.lid_seal.delta_close', 5e-324, 'outgas.lid_seal.delta_open'),
    ],
)
def test_a_default_that_its_setting_refuses_is_left_out_of_the_record(
    key, value, linked, tmp_path
):
    """A thickness of 0 or infinity is refused as a given value, so the record that a run
    with such an input writes leaves it out and loads."""
    run = _config({key: value, linked: None})
    record = _run_start_and_read_written_config(run, tmp_path)
    assert attrgetter(linked)(record) is None
    assert attrgetter(key)(record) == value


@pytest.mark.parametrize('section', ['escape', 'accretion', 'outgas.lid_seal'])
def test_a_misdeclared_section_is_reported_by_its_name(section, tmp_path):
    """A section written as a list of tables ends in the error that names it, for the runner
    too, which structures the file before it checks the keys."""
    raw = read_config(PROTEUS_ROOT / 'input' / 'dummy.toml')
    _put(raw, section, [{}])
    raw['params']['out']['path'] = str(tmp_path / 'out')
    path = tmp_path / 'case.toml'
    path.write_text(tomlkit.dumps(raw))
    with pytest.raises(UnknownConfigKeyError, match=f'"{section}"'):
        Proteus(config_path=path)
    assert (tmp_path / 'out' / 'status').read_text().startswith('20')


def test_a_run_warns_in_its_own_log_after_the_log_is_open(tmp_path, monkeypatch, caplog):
    """The runner gives the warning at the start of the run, once its log file is open, and
    not while it reads the file, when the log of an earlier run can still be active. The start
    does not need the file, which can be in the output folder that it empties."""
    raw = read_config(PROTEUS_ROOT / 'input' / 'minimal.toml')
    _put(raw, 'escape.zephyrus.tidal', 'none')
    path = tmp_path / 'case.toml'
    path.write_text(tomlkit.dumps(raw))
    warnings_at_opening = []
    monkeypatch.setattr(
        'proteus.proteus.setup_logger',
        lambda **kw: warnings_at_opening.append(_none_warnings(caplog)),
    )
    with caplog.at_level(logging.WARNING):
        run = Proteus(config_path=path)
        path.unlink()
        _run_start_and_read_written_config(run.config, tmp_path, path, run.none_warning)
    assert warnings_at_opening == [[]]
    messages = _none_warnings(caplog)
    assert len(messages) == 1
    assert 'case.toml' in messages[0]
    assert 'escape.zephyrus.tidal = true' in messages[0]
