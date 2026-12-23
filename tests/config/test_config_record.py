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
from helpers import PROTEUS_ROOT
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from proteus.config import Config, read_config, read_config_object, structure_config
from tests.config.test_config import _run_start_and_read_written_config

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


def _none_warnings(caplog):
    """The messages of the loader about settings that a file gives as "none"."""
    return [r.getMessage() for r in caplog.records if 'does not switch' in r.getMessage()]


def _other_value(field, value, draw):
    """Another value of the type of a setting, not always one that the config accepts."""
    options = getattr(field.validator, 'options', None)
    if options:
        return draw(st.sampled_from(sorted(options, key=str)))
    if isinstance(value, bool) or field.type in (bool, bool | None):
        return draw(st.booleans())
    if isinstance(value, int):
        return value + draw(st.integers(1, 3))
    if isinstance(value, float) and math.isfinite(value):
        return value * draw(st.floats(0.5, 2.0)) if value else draw(st.floats(0.0, 1.0))
    return value


@settings(
    max_examples=60,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
@given(data=st.data())
def test_a_run_from_its_record_has_the_config_of_the_run(data):
    """Every setting of a loaded record equals the setting of the run, for any accepted change
    of the settings; a setting the run left unset holds the value the run used."""
    changed = {
        'escape.module': data.draw(st.sampled_from(['zephyrus', 'dummy', 'none'])),
        'escape.zephyrus.scheme': data.draw(st.sampled_from(['dispatcher', 'el'])),
        'atmos_clim.surface_d': data.draw(st.floats(1e-3, 1.0)),
        'interior_energetics.solid_cond': data.draw(st.floats(1.0, 10.0)),
        'outgas.lid_seal.delta_close': data.draw(st.floats(1.0, 1e5)),
        'outgas.lid_seal.phi_close': data.draw(st.floats(0.01, 0.94)),
    }
    base = data.draw(st.sampled_from(['minimal', 'dummy', 'all_options']))
    run = _config(changed, base)
    for key in data.draw(st.lists(st.sampled_from(sorted(LEAVES)), max_size=25, unique=True)):
        if key in changed or key in ('config_version', 'params.out.path'):
            continue
        value = _other_value(LEAVES[key], attrgetter(key)(run), data.draw)
        try:
            run = _config({**changed, key: value}, base)
        except ValueError:
            continue
        changed[key] = value

    with tempfile.TemporaryDirectory() as folder:
        record = _run_start_and_read_written_config(run, Path(folder))

    for key in LEAVES:
        old, new = attrgetter(key)(run), attrgetter(key)(record)
        if key in STEP_CAPS:
            old, new = max(old, 0.0), max(new, 0.0)
        elif key == 'interior_energetics.aragog.allow_resume_law_change':
            old = False
        elif key in IN_USE and old is None:
            old = IN_USE[key](run)
        assert new == old, f'{key}: the run has {old!r}, its record gives {new!r}'
    for key, in_use in IN_USE.items():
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
    ],
    ids=['dispatcher', 'energy-limited', 'no-accretion', 'lid-seal', 'lid-onset'],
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
    assert {k: attrgetter(k)(record) for k in given_values} == given_values


def test_a_file_that_says_none_gets_one_warning_with_the_values_in_use(caplog):
    """One warning names each setting given as "none" and the value the run takes."""
    changes = {'escape.module': 'zephyrus', 'escape.zephyrus.scheme': 'dispatcher'}
    with caplog.at_level(logging.WARNING):
        _config(
            {
                **changes,
                **dict.fromkeys(IN_USE),
                'escape.zephyrus.tidal': 'none',
                'escape.reservoir': 'none',
                'outgas.lid_seal.phi_open': 'none',
            }
        )
    (message,) = _none_warnings(caplog)
    assert 'case.toml' in message
    assert 'escape.zephyrus.tidal = true' in message
    assert 'escape.reservoir = "pxuv"' in message
    assert 'outgas.lid_seal.phi_open = 0.35' in message
    assert 'hill_clamp' not in message and 'remelt' not in message


@pytest.mark.parametrize('value', [None, True, False])
def test_an_absent_or_given_setting_gets_no_warning(value, caplog):
    """Only the text "none" is announced: an absent key and a boolean are clear."""
    with caplog.at_level(logging.WARNING):
        cfg = _config(
            {
                'escape.module': 'zephyrus',
                **dict.fromkeys(IN_USE),
                'escape.zephyrus.tidal': value,
                'orbit.axial_period': 'none',
            }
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
        _run_start_and_read_written_config(run, tmp_path)
        assert read_config_object(case) == run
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
        run = _config(skin)
        record = _run_start_and_read_written_config(run, tmp_path)
    assert record.interior_energetics.aragog.lid_delta_on is None
    assert record.atmos_clim.surface_d == 'saturation'
    raw = tomllib.loads((tmp_path / 'output' / 'init_coupler.toml').read_text())
    assert 'lid_delta_on' not in raw['interior_energetics']['aragog']
    assert _none_warnings(caplog) == []
