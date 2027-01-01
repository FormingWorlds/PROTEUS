"""Tests for the options that change the PALEOS tables of a run (interior_struct/table_options.py),
by the example of ``interior_struct.zalmoxis.brg_entropy``.

A new run takes the value of its config. A resumed run keeps the value it was started with, because
the entropies in its snapshots match only the tables of that option.
"""

from __future__ import annotations

import errno
import importlib.util
import logging
import os
import re
import signal
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import attrs
import numpy as np
import pytest

from proteus.accretion.wrapper import IMPACT_CONFIG_FIELDS
from proteus.config import read_config, read_config_object
from proteus.config._struct import Struct, Zalmoxis
from proteus.interior_energetics.common import _SPIDER_EOS_PHASE_FILES, EOS_MASK_FILES
from proteus.interior_struct import table_options as opts
from proteus.interior_struct import zalmoxis as zmod
from proteus.interior_struct.table_options import BRG_ENTROPY as BRG
from proteus.utils import julia_env
from tests import test_proteus as harness
from tests.interior_struct.test_zalmoxis import (
    _PS_FILES,
    _generate_tables_stubbed,
    _resume_stubbed,
    _run_gate_solver,
    _seed_tables,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

LOGGER = 'fwl.proteus.interior_struct'
MAIN_KEY = 'P_max=3.500000e+11_nP=8_nS=8_mzf=0.8_layout=unified_eos=PALEOS-MgSiO3-0123456789ab'
MAIN_GEN = '_gen=26-12-10-aaaaaaaaaaaa'


def _key(option, p_max=3.5e11):
    """Key of P-S tables of ``option`` up to ``p_max`` [Pa], made by an earlier generator."""
    base = MAIN_KEY.replace('3.500000e+11', f'{p_max:.6e}')
    return f'{base}_brg={option}{MAIN_GEN}'


@pytest.fixture
def overlay(monkeypatch):
    """The process option of a fake Zalmoxis, left at its default; ``calls`` lists each choice."""
    calls = []
    fake = SimpleNamespace(
        calls=calls,
        set_brg_entropy=calls.append,
        get_brg_entropy=lambda: calls[-1] if calls else 'debye893',
    )
    monkeypatch.setattr(opts, 'zalmoxis_module', lambda option: fake if option is BRG else None)
    return fake


def _config(
    option='debye893',
    *,
    resume=False,
    module='zalmoxis',
    eos='PALEOS:MgSiO3',
    energetics='aragog',
    start='isentropic',
    melt_model='linear',
):
    return SimpleNamespace(
        planet=SimpleNamespace(temperature_mode=start),
        interior_struct=SimpleNamespace(
            module=module,
            zalmoxis=SimpleNamespace(
                brg_entropy=option,
                melt_heat='paleos',
                liquidus_curve='flat',
                mantle_melting_curve='paleos',
                mantle_eos=eos,
            ),
        ),
        interior_energetics=SimpleNamespace(
            module=energetics, boundary=SimpleNamespace(melt_model=melt_model)
        ),
        params=SimpleNamespace(resume=resume),
    )


def _write_record(tmp_path, line):
    """Write an ``init_coupler.toml`` with ``line`` in its Zalmoxis table."""
    text = f'config_version = "3.4"\n[interior_struct.zalmoxis]\nmantle_eos = "PALEOS:MgSiO3"\n{line}\n'
    (tmp_path / 'init_coupler.toml').write_text(text)


def test_config_option_defaults_to_the_debye_shift_and_takes_the_file_entropy():
    """The default is ``debye893``; ``paleos`` is stored as given."""
    assert Zalmoxis().brg_entropy == 'debye893'
    assert Struct(zalmoxis=Zalmoxis(brg_entropy='paleos')).zalmoxis.brg_entropy == 'paleos'


def test_config_option_refuses_every_other_value():
    """Any other string, number, bool, list or missing value raises."""
    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')
    other = st.text().filter(lambda s: s not in ('debye893', 'paleos'))
    numbers = st.floats(allow_nan=True, allow_infinity=True) | st.integers() | st.booleans()

    @hypothesis.settings(max_examples=200, deadline=None)
    @hypothesis.given(other | numbers | st.none() | st.lists(st.just('paleos')))
    def _check(value):
        with pytest.raises((ValueError, TypeError), match='brg_entropy'):
            Zalmoxis(brg_entropy=value)

    _check()
    for near in ('Debye893', 'paleos ', 'debye', ''):
        with pytest.raises(ValueError, match='brg_entropy'):
            Zalmoxis(brg_entropy=near)


def test_config_options_are_the_ones_of_zalmoxis():
    """The config accepts the same names and default as the installed Zalmoxis."""
    # A new instance of the module holds the default, also after a run in this process.
    pytest.importorskip('zalmoxis')
    from zalmoxis.eos import paleos_overlay

    spec = paleos_overlay.__spec__
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    field = attrs.fields(Zalmoxis).brg_entropy
    assert set(module.BRG_ENTROPY_OPTIONS) == set(field.validator.options)
    assert module.get_brg_entropy() == field.default
    assert opts.AS_IN_FILE in module.BRG_ENTROPY_OPTIONS


@pytest.mark.parametrize('option', ['debye893', 'paleos'])
def test_a_new_run_takes_the_config_option(tmp_path, overlay, option, caplog):
    """A new run sets the config option, also in a folder with tables of an earlier run, and its
    log names the option once, without a warning."""
    _seed_tables(tmp_path / 'data' / 'spider_eos', _key('debye893'))
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert opts.select_value(BRG, _config(option), str(tmp_path)) == option
    assert overlay.calls == [option] and opts.selected_value(BRG) == option
    lines = [(record.levelno, record.getMessage()) for record in caplog.records]
    assert lines == [(logging.INFO, f'PALEOS tables with brg_entropy = {option}')]


@pytest.mark.parametrize('resume', [False, True])
@pytest.mark.parametrize(
    'option, before', [('paleos', 'debye893'), ('debye893', 'paleos')], ids=['file', 'shift']
)
@pytest.mark.parametrize(
    'module, eos, energetics',
    [
        ('spider', 'PALEOS:MgSiO3', 'spider'),
        ('zalmoxis', 'WolfBower2018:MgSiO3', 'aragog'),
        ('dummy', 'PALEOS:MgSiO3', 'dummy'),
    ],
    ids=['spider_structure', 'other_mantle_eos', 'dummy_modules'],
)
def test_a_run_without_paleos_tables_takes_the_config_option(
    tmp_path, overlay, monkeypatch, module, eos, energetics, option, before, resume
):
    """A run that makes no PALEOS P-S tables still sets the config option, so that nothing is
    left of an earlier run of the process, and it runs with a Zalmoxis without the option."""
    overlay.set_brg_entropy(before)
    config = _config(option, module=module, eos=eos, energetics=energetics, resume=resume)
    assert opts.select_value(BRG, config, str(tmp_path)) == option
    assert opts.selected_value(BRG) == option
    monkeypatch.setattr(opts, 'zalmoxis_module', lambda option: None)
    assert opts.select_value(BRG, config, str(tmp_path)) == option


@pytest.mark.parametrize(
    'run, reader',
    [
        ({'eos': 'WolfBower2018:MgSiO3'}, {'start': 'liquidus_super'}),
        ({'eos': 'RTPress100TPa:MgSiO3'}, {'start': 'liquidus_super'}),
        ({'module': 'dummy', 'energetics': 'boundary'}, {'melt_model': 'adiabat'}),
    ],
    ids=['wolf_bower_start', 'rtpress_start', 'boundary_adiabat'],
)
def test_a_reader_without_paleos_ps_tables_keeps_the_entropy(
    tmp_path, overlay, monkeypatch, run, reader
):
    """The first adiabat of ``liquidus_super`` comes from the PALEOS pair for any mantle EOS, and
    the boundary energetics takes its adiabat from the PALEOS table. A resume then keeps the
    recorded entropy, and a Zalmoxis without the option stops the run."""
    _write_record(tmp_path, 'brg_entropy = "paleos"')
    folder = str(tmp_path)
    assert opts.select_value(BRG, _config(resume=True, **run, **reader), folder) == 'paleos'
    assert opts.select_value(BRG, _config(resume=True, **run), folder) == 'debye893'
    monkeypatch.setattr(opts, 'zalmoxis_module', lambda option: None)
    assert opts.select_value(BRG, _config(**run), folder) == 'debye893'
    with pytest.raises(RuntimeError, match='needs a Zalmoxis'):
        opts.select_value(BRG, _config(**run, **reader), folder)


@pytest.mark.physics_invariant
def test_resume_of_tables_without_an_option_keeps_the_file_entropy(tmp_path, overlay, caplog):
    """Tables whose key names no option hold the PALEOS entropy: the resumed run stays on it
    and says so, although the config asks for the shift."""
    _seed_tables(tmp_path / 'data' / 'spider_eos', MAIN_KEY + MAIN_GEN)
    _write_record(tmp_path, 'lowt_extension = false')
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        kept = opts.select_value(BRG, _config('debye893', resume=True), str(tmp_path))
    assert kept == 'paleos' and overlay.get_brg_entropy() == 'paleos'
    assert "brg_entropy = 'paleos', not 'debye893'" in caplog.text


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'generator, held',
    [
        ('_gen=26-12-10-aaaaaaaaaaaa', 'paleos'),
        ('_gen=26-9-28-aaaaaaaaaaaa', 'paleos'),
        ('_gen=26-12-11-aaaaaaaaaaaa', 'debye893'),
        ('_gen=27-1-2-aaaaaaaaaaaa', 'debye893'),
        ('_gen=26-12-10-post1-dev9-g0123456-aaaaaaaaaaaa', 'paleos'),
        ('_gen=unknown-aaaaaaaaaaaa', 'paleos'),
        ('', 'paleos'),
        ('_brg=paleos_gen=27-1-2-aaaaaaaaaaaa', 'paleos'),
        ('_brg=debye893_gen=26-12-10-aaaaaaaaaaaa', 'debye893'),
    ],
)
def test_resume_follows_the_name_in_the_key_or_else_the_zalmoxis_release_of_the_tables(
    tmp_path, overlay, generator, held
):
    """A PROTEUS that does not choose an entropy leaves Zalmoxis on its default: the file entropy
    up to release 26.12.10, the shift in every later one. A name in the key goes first. A resume
    stays on the entropy of the tables, whatever the config names."""
    run_eos = tmp_path / 'data' / 'spider_eos'
    _seed_tables(run_eos, MAIN_KEY + generator)
    for option in ('debye893', 'paleos'):
        assert opts.select_value(BRG, _config(option, resume=True), str(tmp_path)) == held
    assert overlay.calls == [held, held]
    opts.check_tables(str(run_eos))


@pytest.mark.physics_invariant
@pytest.mark.parametrize('config_option, warns', [('paleos', True), ('debye893', False)])
def test_resume_keeps_the_shift_of_its_tables(tmp_path, overlay, config_option, warns, caplog):
    """Tables of the shift in the shared cache keep a resumed run on the shift; a warning comes
    only when the config names the other entropy."""
    shared = tmp_path / 'cache' / 'set'
    _seed_tables(shared, _key('debye893'))
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data' / zmod.PS_CACHE_POINTER_NAME).write_text(str(shared))
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        kept = opts.select_value(BRG, _config(config_option, resume=True), str(tmp_path))
    assert kept == 'debye893' and overlay.calls == ['debye893']
    assert ('Resumed run keeps' in caplog.text) is warns


@pytest.mark.physics_invariant
@pytest.mark.parametrize('masks', [True, False])
@pytest.mark.parametrize('kept, other', [('debye893', 'paleos'), ('paleos', 'debye893')])
def test_kept_tables_set_the_entropy_also_for_another_mantle_eos(
    tmp_path, overlay, kept, other, masks
):
    """A resumed run reads its PALEOS tables, with or without phase masks, also when the config
    now names another mantle EOS: it keeps their entropy, and tables of the other entropy stop
    it."""
    run_eos, shared = tmp_path / 'data' / 'spider_eos', tmp_path / 'shared'
    _seed_tables(run_eos, _key(kept))
    _seed_tables(shared, _key(other, p_max=3.8e11))
    for name in () if masks else EOS_MASK_FILES:
        (run_eos / name).unlink()
    config = _config(other, resume=True, eos='WolfBower2018:MgSiO3')
    assert opts.select_value(BRG, config, str(tmp_path)) == kept == overlay.get_brg_entropy()
    opts.check_tables(str(run_eos))
    with pytest.raises(RuntimeError, match=f'{shared} hold brg_entropy = {other!r}'):
        opts.check_tables(str(shared))


@pytest.mark.parametrize(
    'module, energetics',
    [('zalmoxis', 'dummy'), ('zalmoxis', 'boundary'), ('dummy', 'aragog'), ('dummy', 'spider')],
)
@pytest.mark.parametrize(
    'line, expected',
    [
        ('brg_entropy = "debye893"', 'debye893'),
        ('brg_entropy = "paleos"', 'paleos'),
        ('lowt_extension = false', 'paleos'),
        (None, 'paleos'),
    ],
    ids=['shift', 'file', 'record_without_the_field', 'no_record'],
)
def test_resume_without_tables_reads_the_run_record(
    tmp_path, overlay, line, expected, module, energetics
):
    """A resumed run without P-S tables, because its energetics needs none or because they are
    gone, follows ``init_coupler.toml``; no record or one without the field means ``paleos``."""
    if line is not None:
        _write_record(tmp_path, line)
    assert opts.recorded_value(BRG, str(tmp_path)) == expected
    config = _config('debye893', resume=True, module=module, energetics=energetics)
    assert (
        opts.select_value(BRG, config, str(tmp_path)) == expected == overlay.get_brg_entropy()
    )


@pytest.mark.parametrize(
    'text, reason',
    [
        ('brg_entropy = [', 'does not parse'),
        ('interior_struct = 3', 'holds 3'),
        ('interior_struct.zalmoxis = []', 'holds []'),
        ('interior_struct = "debye893"', "holds 'debye893'"),
        ('interior_struct.zalmoxis = "paleos"', "holds 'paleos'"),
        ('interior_struct.zalmoxis.brg_entropy = "debye"', "holds 'debye'"),
        ('interior_struct.zalmoxis.brg_entropy = ["paleos"]', "holds ['paleos']"),
        ('interior_struct.zalmoxis.brg_entropy = nan', 'holds nan'),
    ],
    ids=[
        'syntax',
        'section',
        'subsection',
        'name_as_section',
        'name_as_subsection',
        'unknown_name',
        'list',
        'nan',
    ],  # fmt: skip
)
def test_a_broken_run_record_stops_the_resume(tmp_path, overlay, caplog, text, reason):
    """A broken record stops the resume with its path and the parse error or the wrong value."""
    (tmp_path / 'init_coupler.toml').write_text(text)
    config = _config('debye893', resume=True, energetics='dummy')
    with caplog.at_level(logging.WARNING, logger=LOGGER), pytest.raises(RuntimeError) as found:
        opts.select_value(BRG, config, str(tmp_path))
    assert str(tmp_path / 'init_coupler.toml') in str(found.value)
    assert reason in str(found.value)
    assert overlay.calls == [] and caplog.text == ''


@pytest.mark.parametrize('option', opts.OPTIONS, ids=lambda option: option.name)
def test_an_unknown_value_in_the_key_of_the_tables_stops_the_resume(tmp_path, caplog, option):
    """A key that a later PROTEUS wrote can name a value that this one does not know. The error
    names the folder and the value; no message says that the run keeps it."""
    before = opts.selected_value(option)
    folder = tmp_path / 'data' / 'spider_eos'
    _seed_tables(folder, f'{MAIN_KEY}_{option.key}=bogus{MAIN_GEN}')
    match = f"{option.name} = 'bogus'.*{re.escape(str(tmp_path))}"
    with pytest.raises(RuntimeError, match=match):
        opts.select_value(option, _config(resume=True), str(tmp_path))
    assert opts.selected_value(option) == before
    assert 'keeps its' not in caplog.text


@pytest.mark.parametrize('option', opts.OPTIONS, ids=lambda option: option.name)
@pytest.mark.parametrize('fault', ['empty', 'unknown', 'suffix', 'repeated', 'conflicting'])
def test_a_malformed_field_in_a_shared_key_names_its_folder(tmp_path, option, fault):
    """Only an absent field has a default. An ambiguous key must identify the table folder."""
    folder = tmp_path / 'cache' / 'set'
    other = next(v for v in opts.allowed_values(option) if v != option.first)
    field = f'_{option.key}='
    value = {
        'empty': '',
        'unknown': 'bogus',
        'suffix': option.first + '_v2',
        'repeated': option.first + field + option.first,
        'conflicting': option.first + field + other,
    }[fault]
    _seed_tables(folder, MAIN_KEY + field + value + MAIN_GEN)
    zmod._write_ps_cache_pointer(str(tmp_path), str(folder))
    with pytest.raises(RuntimeError, match=option.name) as found:
        opts.recorded_value(option, str(tmp_path))
    assert str(folder) in str(found.value)
    with pytest.raises(RuntimeError, match=option.name) as direct:
        opts.table_value(option, str(folder))
    assert str(folder) in str(direct.value)


@pytest.mark.parametrize('option', opts.OPTIONS, ids=lambda option: option.name)
def test_use_value_rejects_an_invalid_option_before_the_setter(monkeypatch, option):
    """Direct choices have the same domain as the config, even without the Zalmoxis module."""
    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')
    monkeypatch.setitem(opts._generator_values, opts.LIQUIDUS_CURVE, 'flat')
    monkeypatch.setattr(opts, 'zalmoxis_module', lambda o: None)
    before = opts.selected_value(option)
    unknown = st.text().filter(lambda value: value not in opts.allowed_values(option))

    @hypothesis.settings(max_examples=60, deadline=None)
    @hypothesis.given(
        unknown | st.none() | st.booleans() | st.integers() | st.floats() | st.lists(st.text())
    )
    def check(value):
        """A wrong type or value cannot change the active option."""
        with pytest.raises(ValueError, match=option.name):
            opts.use_value(option, value)
        assert opts.selected_value(option) == before

    check()


@pytest.mark.parametrize('held, other', [('paleos', 'debye893'), ('debye893', 'paleos')])
def test_resume_of_tables_without_masks_builds_them_with_the_entropy_of_the_run(
    tmp_path, monkeypatch, overlay, caplog, held, other
):
    """Tables without the 2 phase masks still tell a resume the entropy of the run, also when
    the config and the run record name the other one. When the run asks for its tables, it
    warns and builds the set again with this entropy."""
    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    run_eos = tmp_path / 'run' / 'data' / 'spider_eos'
    _seed_tables(run_eos, _key(held))
    _write_record(tmp_path / 'run', f'brg_entropy = "{other}"')
    for name in EOS_MASK_FILES:
        (run_eos / name).unlink()
    assert zmod.restored_ps_tables(str(tmp_path / 'run')) == str(run_eos)
    used = []
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        chosen = opts.select_value(BRG, _config(other, resume=True), str(tmp_path / 'run'))
        opts.check_tables(str(run_eos))
        _, bounds, _, key = _generate_tables_stubbed(
            tmp_path,
            monkeypatch,
            resume=True,
            on_build=lambda: used.append(overlay.get_brg_entropy()),
        )
    bounds.assert_called_once()
    assert (chosen, used) == (held, [held])
    assert f'_brg={held}_' in key and (run_eos / '.cache_info.txt').read_text() == key
    assert all((run_eos / name).read_text() == 'NEW' for name in EOS_MASK_FILES)
    assert caplog.text.count(f'{run_eos} has no valid_mask_solid.dat, valid_mask_melt') == 1


def test_tables_without_a_key_leave_the_entropy_to_the_next_source(tmp_path):
    """Static tables have no key and hold no option: the shared tables with a key decide, and
    without these the run record."""
    run_eos, shared = tmp_path / 'data' / 'spider_eos', tmp_path / 'shared'
    _seed_tables(run_eos, _key('paleos'))
    (run_eos / '.cache_info.txt').unlink()
    _write_record(tmp_path, 'brg_entropy = "debye893"')
    assert opts.recorded_value(BRG, str(tmp_path)) == 'debye893'
    _write_record(tmp_path, 'brg_entropy = "paleos"')
    assert opts.recorded_value(BRG, str(tmp_path)) == 'paleos'
    _seed_tables(shared, _key('debye893'))
    (tmp_path / 'data' / zmod.PS_CACHE_POINTER_NAME).write_text(str(shared))
    assert opts.recorded_value(BRG, str(tmp_path)) == 'debye893'


def test_the_tables_win_over_the_run_record(tmp_path):
    """A record that a stopped restart rewrote does not change the entropy of the tables."""
    _seed_tables(tmp_path / 'data' / 'spider_eos', _key('paleos'))
    _write_record(tmp_path, 'brg_entropy = "debye893"')
    assert opts.recorded_value(BRG, str(tmp_path)) == 'paleos'
    _seed_tables(tmp_path / 'data' / 'spider_eos', _key('debye893'))
    assert opts.recorded_value(BRG, str(tmp_path)) == 'debye893'


@pytest.mark.parametrize('error', ['ENOENT', 'ESTALE'])
def test_a_key_that_a_writer_replaces_leaves_the_entropy_to_the_run_record(
    tmp_path, monkeypatch, overlay, error
):
    """A key that another run replaces while it is read names no entropy: the run record
    decides, and the check of the tables does not stop the run."""
    run_eos, read_text = tmp_path / 'data' / 'spider_eos', Path.read_text
    _seed_tables(run_eos, _key('paleos'))
    _write_record(tmp_path, 'brg_entropy = "debye893"')
    assert opts.recorded_value(BRG, str(tmp_path)) == 'paleos'

    def replaced(path, *args, **kwargs):
        """Fail for the key as a read of a replaced file does."""
        if path.name == '.cache_info.txt':
            code = getattr(errno, error)
            raise OSError(code, os.strerror(code))
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_text', replaced)
    assert opts.recorded_value(BRG, str(tmp_path)) == 'debye893'
    opts.check_tables(str(run_eos))


def test_the_choice_of_a_resume_uses_one_read_of_the_key(tmp_path, monkeypatch, overlay):
    """A key that disappears after the first read still gives the entropy of the kept tables,
    also when the config names another mantle EOS."""
    _seed_tables(tmp_path / 'data' / 'spider_eos', _key('paleos'))
    _write_record(tmp_path, 'brg_entropy = "debye893"')
    keys, stored = [], zmod._stored_ps_key
    monkeypatch.setattr(
        zmod,
        '_stored_ps_key',
        lambda f: keys.append(f) or (stored(f) if len(keys) == 1 else None),
    )
    config = _config('debye893', resume=True, eos='WolfBower2018:MgSiO3')
    assert opts.select_value(BRG, config, str(tmp_path)) == 'paleos'
    assert overlay.get_brg_entropy() == 'paleos'


def test_a_zalmoxis_without_the_option_reads_only_the_file_entropy(tmp_path, monkeypatch):
    """Without the Zalmoxis module, ``paleos`` runs and ``debye893`` stops with the remedy."""
    monkeypatch.setattr(opts, 'zalmoxis_module', lambda option: None)
    assert opts.selected_value(BRG) == 'paleos'
    assert opts.select_value(BRG, _config('paleos'), str(tmp_path)) == 'paleos'
    with pytest.raises(RuntimeError, match="update fwl-zalmoxis or set brg_entropy = 'paleos'"):
        opts.select_value(BRG, _config('debye893'), str(tmp_path))


@pytest.mark.parametrize(
    'option, value', [(BRG, 'debye893'), (opts.MELT_HEAT, 'twostate')], ids=['entropy', 'melt']
)
def test_a_resume_that_needs_the_option_names_only_the_update(
    tmp_path, monkeypatch, option, value
):
    """Only the message for a new run offers ``paleos``: a resumed run keeps the value of its
    tables."""
    monkeypatch.setattr(opts, 'zalmoxis_module', lambda option: None)
    _seed_tables(tmp_path / 'data' / 'spider_eos', f'{MAIN_KEY}_{option.key}={value}{MAIN_GEN}')
    fresh_config = _config('paleos')
    setattr(fresh_config.interior_struct.zalmoxis, option.name, value)
    with pytest.raises(RuntimeError, match='needs a Zalmoxis') as resumed:
        opts.select_value(option, _config('paleos', resume=True), str(tmp_path))
    with pytest.raises(RuntimeError, match='needs a Zalmoxis') as fresh:
        opts.select_value(option, fresh_config, str(tmp_path))
    assert str(resumed.value).endswith('update fwl-zalmoxis')
    assert str(fresh.value).endswith(f"or set {option.name} = 'paleos'")


def test_the_missing_module_is_reported_as_none(monkeypatch):
    """The import of a Zalmoxis release without the module gives None, not an error."""
    monkeypatch.setitem(__import__('sys').modules, 'zalmoxis.eos.paleos_overlay', None)
    monkeypatch.delattr('zalmoxis.eos.paleos_overlay', raising=False)
    assert opts.zalmoxis_module(BRG) is None
    assert opts.selected_value(BRG) == opts.AS_IN_FILE


def test_the_cache_key_names_the_entropy_of_the_tables():
    """Each option adds its name before the generator, so the 2 table sets have different keys;
    without an option, as with a Zalmoxis that has none, the key has no such part."""
    settings = dict(
        P_max=350e9, nP=8, nS=8, mzf=0.8, layout='unified', mantle_eos='PALEOS:MgSiO3',
        eos_file='eos.dat', solid_eos=None, liquid_eos=None, generator='26.12.10-aaaaaaaaaaaa',
    )  # fmt: skip
    plain = zmod._ps_cache_key(**settings)
    assert '_brg' not in plain
    for option in ('paleos', 'debye893'):
        named = zmod._ps_cache_key(**settings, options=f'_brg={option}')
        assert named == plain.replace('_gen=', f'_brg={option}_gen=')


def test_the_table_request_reads_the_option_of_the_process(tmp_path, monkeypatch, overlay):
    """The key of a table request names the option that the process uses, not the config. With a
    Zalmoxis without the option it names none."""
    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    marker = tmp_path / 'run' / 'data' / 'spider_eos' / '.cache_info.txt'
    marker.parent.mkdir(parents=True)
    written = {}
    for option in ('debye893', 'paleos', None):
        if option is None:
            monkeypatch.setattr(opts, 'zalmoxis_module', lambda option: None)
        else:
            overlay.set_brg_entropy(option)
        _generate_tables_stubbed(tmp_path, monkeypatch, resume=False)
        written[option] = marker.read_text().partition('_gen=')[0]
    assert '_brg' not in written[None]
    assert written['paleos'] == written[None] + '_brg=paleos'
    assert written['debye893'] == written[None] + '_brg=debye893'


@pytest.mark.parametrize('settings_changed', [False, True])
def test_the_resume_warning_of_a_key_without_the_entropy_names_the_real_change(
    tmp_path, caplog, settings_changed
):
    """Kept tables whose key does not name the entropy differ from the present key only in the
    generator: the warning says so, and names the settings only when one of them changed."""
    now = MAIN_KEY.replace('_nS=8', '_nS=9') if settings_changed else MAIN_KEY
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        zmod._report_kept_ps_tables(
            'folder', MAIN_KEY + MAIN_GEN, lambda: f'{now}_brg=paleos_gen=27-1-2-bbbbbbbbbbbb'
        )
    assert len(caplog.records) == 1
    assert ('ignores the changed settings' in caplog.text) is settings_changed
    assert ('ignores the new table generator' in caplog.text) is not settings_changed


@pytest.mark.parametrize('name', ['', '_brg=debye893'], ids=['no_name', 'other_name'])
def test_tables_that_differ_only_in_the_name_of_the_entropy_give_no_warning(caplog, name):
    """Neither the settings nor the generator changed, so there is nothing to report."""
    now = f'{MAIN_KEY}_brg=paleos{MAIN_GEN}'
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        zmod._report_kept_ps_tables('folder', MAIN_KEY + name + MAIN_GEN, lambda: now)
        assert caplog.text == ''
        zmod._report_kept_ps_tables('folder', MAIN_KEY + name + '_gen=27-1-2-b', lambda: now)
    assert 'ignores the new table generator' in caplog.text


@pytest.mark.parametrize('changed', [BRG, opts.MELT_HEAT], ids=['entropy', 'melt'])
def test_the_generator_identity_covers_the_module_of_each_option(
    tmp_path, monkeypatch, changed
):
    """A change in the module of an option changes the generator identity; a Zalmoxis without
    the module has an identity too."""
    source = tmp_path / 'module.py'
    module = SimpleNamespace(__file__=str(source))
    monkeypatch.setattr(
        zmod, 'zalmoxis_module', lambda option: module if option is changed else None
    )
    identity = zmod._ps_generator_identity.__wrapped__
    names = []
    for text in ('T_NEW = 893.0', 'T_NEW = 912.0'):
        source.write_text(text)
        names.append(identity())
    source.write_text('T_NEW = 893.0')
    assert identity() == names[0]
    monkeypatch.setattr(zmod, 'zalmoxis_module', lambda option: None)
    names.append(identity())
    assert len(set(names)) == 3 and all('-' in name for name in names)


@pytest.mark.parametrize('same_generator', [True, False])
@pytest.mark.parametrize('option', ['debye893', 'paleos'])
def test_new_tables_after_an_impact_keep_the_option_and_name_a_new_generator(
    tmp_path, monkeypatch, caplog, overlay, same_generator, option
):
    """Tables rebuilt for a new planet mass are made with the option of the run and carry it in
    their key; when their generator is another one, a warning says that the solidus can change."""
    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    overlay.set_brg_entropy(option)
    _, _, _, key = _generate_tables_stubbed(tmp_path, monkeypatch, resume=True, run=False)
    old = key if same_generator else key.partition('_gen=')[0] + MAIN_GEN
    run_eos = tmp_path / 'run' / 'data' / 'spider_eos'
    _seed_tables(run_eos, old)
    used = []
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        _, bounds, _, new_key = _generate_tables_stubbed(
            tmp_path,
            monkeypatch,
            resume=True,
            mass_tot=1.2,
            on_build=lambda: used.append(overlay.get_brg_entropy()),
        )
    assert used == [option]
    assert bounds.call_args.kwargs['P_range'] == (1e5, pytest.approx(3.8e11))
    assert (run_eos / '.cache_info.txt').read_text() == new_key
    assert f'_brg={option}_' in new_key
    new, before = (text.partition('_gen=')[2] for text in (new_key, MAIN_GEN))
    warned = [r.getMessage() for r in caplog.records if 'table generator' in r.getMessage()]
    assert len(warned) == (0 if same_generator else 1)
    assert same_generator or f'another table generator ({new}, before {before})' in warned[0]


@pytest.mark.parametrize('before', [MAIN_GEN, '', None], ids=['other', 'no_name', 'same'])
def test_the_generator_before_an_impact_is_the_one_of_the_last_tables(
    tmp_path, monkeypatch, caplog, overlay, before
):
    """After an impact that moved the run to shared tables, its folder still holds the tables of
    the first mass. The next impact compares its generator with the one of the shared tables,
    and names one without a record as unknown."""
    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    _, _, _, key = _generate_tables_stubbed(tmp_path, monkeypatch, resume=True, run=False)
    base, _, current = key.partition('_gen=')
    first, last = base + MAIN_GEN, base + '_gen=' + current
    if before is not None:
        first, last = last, base + before
    shared, data = tmp_path / 'cache' / 'set', tmp_path / 'run' / 'data'
    _seed_tables(data / 'spider_eos', first)
    _seed_tables(shared, last.replace('3.500000e+11', '3.800000e+11'))
    (data / zmod.PS_CACHE_POINTER_NAME).write_text(str(shared))
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        _, bounds, *_ = _generate_tables_stubbed(
            tmp_path, monkeypatch, resume=True, mass_tot=1.4
        )
    bounds.assert_called_once()
    named = {MAIN_GEN: MAIN_GEN.partition('=')[2], '': 'unknown'}.get(before)
    warned = 'another table generator' in caplog.text
    assert warned is (before is not None) is (f'({current}, before {named})' in caplog.text)


def test_kept_tables_of_the_new_mass_are_no_new_generator(
    tmp_path, monkeypatch, caplog, overlay
):
    """The run and the shared folder hold tables of 2 planet masses from 1 earlier generator:
    the resume takes the shared ones for the new mass, and no warning names a new generator."""
    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    shared = tmp_path / 'cache' / 'set'
    _seed_tables(tmp_path / 'run' / 'data' / 'spider_eos', _key('debye893'))
    _seed_tables(shared, _key('debye893', p_max=3.8e11))
    (tmp_path / 'run' / 'data' / zmod.PS_CACHE_POINTER_NAME).write_text(str(shared))
    overlay.set_brg_entropy('debye893')
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        out, bounds, *_ = _generate_tables_stubbed(
            tmp_path, monkeypatch, resume=True, mass_tot=1.2
        )
    bounds.assert_not_called()
    assert out['eos_dir'] == str(shared)
    assert 'table generator' not in caplog.text


@pytest.mark.physics_invariant
def test_kept_tables_of_the_other_entropy_stop_the_run(tmp_path, monkeypatch, overlay):
    """A resumed run stops when its kept tables hold another entropy than the process uses."""
    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    _, _, _, key = _generate_tables_stubbed(tmp_path, monkeypatch, resume=True, run=False)
    run_eos = tmp_path / 'run' / 'data' / 'spider_eos'
    _seed_tables(run_eos, key)
    out, *_ = _generate_tables_stubbed(tmp_path, monkeypatch, resume=True)
    assert out['eos_dir'] == str(run_eos)
    overlay.set_brg_entropy('paleos')
    with pytest.raises(
        RuntimeError, match="hold brg_entropy = 'debye893', the run uses 'paleos'"
    ):
        _generate_tables_stubbed(tmp_path, monkeypatch, resume=True)


def test_a_stopped_build_leaves_the_pointer_on_the_tables_of_the_run(
    tmp_path, monkeypatch, overlay
):
    """A build in the shared cache that stops after an impact leaves the run on its earlier
    tables; the next attempt builds the new ones and moves the pointer."""
    monkeypatch.setenv('PROTEUS_PS_CACHE_DIR', str(tmp_path / 'cache'))
    first, *_ = _generate_tables_stubbed(tmp_path, monkeypatch, resume=False)
    run, stop = str(tmp_path / 'run'), MagicMock(side_effect=KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        _generate_tables_stubbed(
            tmp_path, monkeypatch, resume=True, mass_tot=1.2, on_build=stop
        )
    assert zmod.read_ps_cache_pointer(run) == first['eos_dir']
    second, bounds, *_ = _generate_tables_stubbed(
        tmp_path, monkeypatch, resume=True, mass_tot=1.2
    )
    bounds.assert_called_once()
    assert zmod.read_ps_cache_pointer(run) == second['eos_dir'] != first['eos_dir']


def _table_sets(folder):
    """Every table set under ``folder``: the text of its files, by folder."""
    markers = sorted(folder.rglob('.cache_info.txt'))
    return {
        str(m.parent): [(m.parent / n).read_text() for n in (m.name, *_PS_FILES)]
        for m in markers
    }


def _full_disk(monkeypatch, name):
    """Let each write of a file whose name starts with ``name`` in the Zalmoxis wrapper fail
    after the file is open, that is, after an existing file is empty."""

    def _open(path, mode='r', **kwargs):
        file = open(path, mode, **kwargs)
        if Path(path).name.startswith(name) and mode == 'w':
            file.close()
            raise OSError(28, 'No space left on device')
        return file

    monkeypatch.setattr(zmod, 'open', _open, raising=False)


@pytest.mark.parametrize('shared', [True, False])
@pytest.mark.parametrize(
    'missing',
    [
        ('solidus_P-S.dat', 'liquidus_P-S.dat'),
        ('solidus_P-S.dat',),
        ('liquidus_P-S.dat',),
        ('temperature_solid.dat',),
        _SPIDER_EOS_PHASE_FILES,
        'the_key',
    ],
    ids=['curves', 'solidus', 'liquidus', 'one_property', 'properties', 'key'],
)
def test_an_incomplete_build_leaves_the_tables_of_the_run(
    tmp_path, monkeypatch, overlay, shared, missing
):
    """Zalmoxis writes no curve or no property where the PALEOS tables give too few entropies,
    and a disk can be full. A build after an impact then stops, the run keeps its earlier tables
    with their key, no other run finds the new ones, and the next attempt builds them."""
    if shared:
        monkeypatch.setenv('PROTEUS_PS_CACHE_DIR', str(tmp_path / 'cache'))
    else:
        monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    first, *_ = _generate_tables_stubbed(tmp_path, monkeypatch, resume=False)
    before, data = _table_sets(tmp_path), tmp_path / 'run' / 'data'
    assert list(before) == [first['eos_dir']]
    with monkeypatch.context() as broken:
        unwritten, error = (), OSError
        if missing == 'the_key':
            _full_disk(broken, '.cache_info.txt')
        else:
            unwritten, error = missing, RuntimeError
        with pytest.raises(error, match=missing[0] if error is RuntimeError else 'No space'):
            _generate_tables_stubbed(
                tmp_path, broken, resume=True, mass_tot=1.2, unwritten=unwritten
            )
    assert _table_sets(tmp_path) == before
    assert zmod._resumed_ps_tables(str(tmp_path / 'run'), None, 3.5e11) == first
    out, bounds, _, key = _generate_tables_stubbed(
        tmp_path, monkeypatch, resume=True, mass_tot=1.2
    )
    bounds.assert_called_once()
    after = _table_sets(tmp_path)
    assert after[out['eos_dir']][0] == key and len(after) == 1 + shared
    assert zmod._resumed_ps_tables(str(tmp_path / 'run'), None, 3.8e11) == out
    assert not [p for p in tmp_path.rglob('.gen-*')]
    assert [p.name for p in data.iterdir()] == [
        zmod.PS_CACHE_POINTER_NAME if shared else 'spider_eos'
    ]


def test_old_tables_that_cannot_be_deleted_do_not_stop_the_run(tmp_path, monkeypatch, overlay):
    """The new tables are in place before the old ones are deleted. A network file system refuses
    to delete a folder with an open file; the run then goes on with the new tables."""
    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    _generate_tables_stubbed(tmp_path, monkeypatch, resume=False)
    rmdir, refused = os.rmdir, []

    def _refuse(path, **kwargs):
        if Path(path).name == 'old':
            refused.append(path)
            raise OSError(66, 'Directory not empty')
        rmdir(path, **kwargs)

    with monkeypatch.context() as busy:
        busy.setattr(os, 'rmdir', _refuse)
        out, *_, key = _generate_tables_stubbed(tmp_path, busy, resume=True, mass_tot=1.2)
    assert len(refused) == 1 and _table_sets(tmp_path)[out['eos_dir']][0] == key
    assert zmod._resumed_ps_tables(str(tmp_path / 'run'), None, 3.8e11) == out


def test_new_tables_that_cannot_move_leave_the_tables_of_the_run(
    tmp_path, monkeypatch, overlay
):
    """When the new folder cannot take the place of the old one, a resume takes the old one."""
    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    first, *_ = _generate_tables_stubbed(tmp_path, monkeypatch, resume=False)
    before, rename = _table_sets(tmp_path), os.rename

    def _refuse(source, target):
        if Path(source).name == 'new':
            raise PermissionError(13, 'Permission denied')
        rename(source, target)

    monkeypatch.setattr(zmod.os, 'rename', _refuse)
    with pytest.raises(PermissionError):
        _generate_tables_stubbed(tmp_path, monkeypatch, resume=True, mass_tot=1.2)
    assert zmod.restored_ps_tables(str(tmp_path / 'run')) == first['eos_dir']
    assert _table_sets(tmp_path) == before and first['eos_dir'] in before


def _in_a_job_that_gets(signum, action):
    """Run ``action`` in a child process with the stop handlers of ``proteus start``; return the
    exit code, negative for a process that the signal itself ended."""
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signum})
            if signum in julia_env._HANDLERS:
                signal.signal(signum, julia_env._HANDLERS[signum])
            action()
        except SystemExit as stop:
            code = stop.code
        finally:
            os._exit(code)
    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])


@pytest.mark.filterwarnings('ignore:This process.*fork:DeprecationWarning')
@pytest.mark.parametrize('moved', [False, True], ids=['before', 'after'])
@pytest.mark.parametrize(
    'signum, code', [(signal.SIGTERM, 143), (signal.SIGKILL, -9)], ids=['sigterm', 'sigkill']
)
def test_a_job_that_a_signal_ends_between_the_moves_keeps_its_tables(
    tmp_path, monkeypatch, overlay, signum, code, moved
):
    """A cluster ends a job by SIGTERM, then SIGKILL. When the signal comes just before or after
    the new tables take the place of the old ones, the resume finds a complete set with its key:
    the old one, or the new one. The next build replaces it and leaves no other folder."""
    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    first, *_ = _generate_tables_stubbed(tmp_path, monkeypatch, resume=False)
    run, data, rename = str(tmp_path / 'run'), tmp_path / 'run' / 'data', os.rename
    before = _table_sets(data / 'spider_eos')

    def _stop(source, target):
        if Path(source).name != 'new':
            return rename(source, target)
        if moved:
            rename(source, target)
        signal.raise_signal(signum)

    def _build():
        monkeypatch.setattr(zmod.os, 'rename', _stop)
        _generate_tables_stubbed(tmp_path, monkeypatch, resume=True, mass_tot=1.2)

    assert _in_a_job_that_gets(signum, _build) == code
    assert (data / 'spider_eos').is_dir() is moved
    assert zmod._resumed_ps_tables(run, None, 3.8e11 if moved else 3.5e11) == first
    assert zmod.restored_ps_tables(run) == first['eos_dir']
    assert (_table_sets(data / 'spider_eos') == before) is not moved
    out, *_, key = _generate_tables_stubbed(tmp_path, monkeypatch, resume=True, mass_tot=1.4)
    assert _table_sets(data / 'spider_eos')[out['eos_dir']][0] == key
    assert [p.name for p in data.iterdir() if p.name[:5] != '.gen-'] == ['spider_eos']


def test_shared_tables_get_their_key_last(tmp_path, monkeypatch, overlay):
    """Another run trusts a shared folder as soon as it has a key, so the key moves last."""
    monkeypatch.setenv('PROTEUS_PS_CACHE_DIR', str(tmp_path / 'cache'))
    moved, replace = [], os.replace

    def _record(source, target):
        moved.append(Path(target).name)
        replace(source, target)

    monkeypatch.setattr(zmod.os, 'replace', _record)
    _generate_tables_stubbed(tmp_path, monkeypatch, resume=False)
    assert sorted(moved[: len(_PS_FILES)]) == sorted(_PS_FILES)
    assert moved[len(_PS_FILES) :] == ['.cache_info.txt', zmod.PS_CACHE_POINTER_NAME]


def test_a_run_that_reuses_shared_tables_records_them(tmp_path, monkeypatch, overlay):
    """A new run that finds its tables in the shared cache builds none and gets a pointer."""
    monkeypatch.setenv('PROTEUS_PS_CACHE_DIR', str(tmp_path / 'cache'))
    first, *_ = _generate_tables_stubbed(tmp_path, monkeypatch, resume=False)
    pointer = tmp_path / 'run' / 'data' / zmod.PS_CACHE_POINTER_NAME
    pointer.unlink()
    second, bounds, tables, _ = _generate_tables_stubbed(tmp_path, monkeypatch, resume=False)
    bounds.assert_not_called()
    tables.assert_not_called()
    assert second == first and pointer.is_file() and pointer.read_text() == first['eos_dir']
    # A shared folder that lost a file is no reuse.
    Path(first['eos_dir'], 'density_melt.dat').unlink()
    _, bounds, *_ = _generate_tables_stubbed(tmp_path, monkeypatch, resume=False)
    bounds.assert_called_once()


def test_a_pointer_that_cannot_be_written_is_reported(tmp_path, monkeypatch, overlay, caplog):
    """The run goes on with its new shared tables, keeps the earlier pointer whole and says
    that a resume does not find the new ones."""
    monkeypatch.setenv('PROTEUS_PS_CACHE_DIR', str(tmp_path / 'cache'))
    first, *_ = _generate_tables_stubbed(tmp_path, monkeypatch, resume=False)
    _full_disk(monkeypatch, zmod.PS_CACHE_POINTER_NAME)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        second, *_ = _generate_tables_stubbed(tmp_path, monkeypatch, resume=False, mass_tot=1.2)
    found = zmod.read_ps_cache_pointer(str(tmp_path / 'run'))
    assert found == first['eos_dir'] != second['eos_dir']
    assert second['eos_dir'] in caplog.text and 'No space left on device' in caplog.text


def _write_table(path, phases, cp_0=1100.0, gradient=None, heat=None):
    """Write a synthetic PALEOS table on 12 nodes, with the entropies of PALEOS v2 at 4 of them.

    On node (i, j) in pressure and temperature, cp is ``cp_0`` + 40 i + 25 j [J/kg/K] and nabla_ad
    is 0.2 + 0.01 i + 0.004 j + 0.003 i j, or the value of ``heat`` or ``gradient`` for that node.
    """
    entropy = np.array(
        [[1930.3, 2700.0, 2900.0], [1527.3, 2280.0, 2480.0], [1380.0, 2136.6, 2360.0], [1300.0, 2040.0, 2205.9]]
    )  # fmt: skip
    lines = [
        '# P [Pa], T [K], rho [kg/m3], u [J/kg], s, cp, cv [J/kg/K], alpha [1/K], nabla_ad, phase'
    ]
    for i, (log_p, phase) in enumerate(zip((9.5, 10.5, 11.0, 11.3), phases)):
        for j, log_t in enumerate((3.0, 3.3, 3.4)):
            cp, nabla = cp_0 + 40 * i + 25 * j, 0.2 + 0.01 * i + 0.004 * j + 0.003 * i * j
            nabla, cp = (gradient or {}).get((i, j), nabla), (heat or {}).get((i, j), cp)
            state = (10**log_p, 10**log_t, 4500.0, 1.0e6, entropy[i, j], cp, 1050.0, 2.0e-5)
            lines.append(' '.join(map(str, (*state, nabla, phase))))
    path.write_text('\n'.join(lines) + '\n')


def _debye_cv(theta, T):
    """Heat capacity of a Debye solid of MgSiO3 [J/kg/K]; 5 atoms and 0.100387 kg per mole."""
    x = np.linspace(1e-6, theta / T, 20001)
    integral = np.trapezoid(x**4 * np.exp(x) / np.expm1(x) ** 2, x)
    return 9 * 5 * 8.314462618 / 0.100387 * (T / theta) ** 3 * integral


def _accretion_functions(tmp_path, monkeypatch, gradient=None, heat=None):
    """The gradient and the 2 heat capacities, functions of P [Pa] and T [K], that the solver
    passes to the accretion start. ``gradient`` replaces nabla_ad at nodes of the mantle table, and
    ``heat`` cp at nodes of the iron table."""
    keys = ('T_cmb', 'T_surf_accr', 'U_differentiated', 'U_undifferentiated', 'Delta_T_accretion',
            'Delta_T_differentiation', 'Delta_T_adiabat')  # fmt: skip
    thermal = dict.fromkeys(keys, 3000.0) | {'core_state': 'liquid'}
    thermal |= {key: np.linspace(1.0, 2.0, 5) for key in ('T_profile', 'radii', 'pressure')}

    def _accretion(config):
        config.planet.temperature_mode = 'accretion'
        config.outgas.module, config.planet.fO2_source = 'calliope', 'user_constant'
        config.interior_struct.zalmoxis.core_eos = 'PALEOS:iron'
        _write_table(
            tmp_path / 'mgsio3_unified.dat',
            ['solid-en'] + 2 * ['solid-brg'] + ['solid-ppv'],
            gradient=gradient,
        )
        iron = tmp_path / 'paleos_iron.dat'
        _write_table(iron, 4 * ['solid-epsilon'], cp_0=800.0, heat=heat)

    with patch('zalmoxis.energetics.initial_thermal_state', return_value=thermal) as state:
        _run_gate_solver(
            tmp_path, monkeypatch, 'PALEOS:MgSiO3', None, None, config_edit=_accretion
        )
    names = ('nabla_ad_func', 'cp_silicate_func', 'cp_iron_func')
    functions = [state.call_args.kwargs[name] for name in names]
    assert all(map(callable, functions)), dict(zip(names, functions))
    return functions


def test_the_accretion_gradient_falls_back_where_the_table_has_no_positive_value(
    tmp_path, monkeypatch
):
    """A missing, zero or negative gradient in the table gives 0.3, and so does a state without a
    logarithm. Outside the table the gradient is that of the nearest edge."""
    pytest.importorskip('zalmoxis')
    from zalmoxis.eos import paleos_overlay as overlay

    monkeypatch.setattr(overlay, '_selected', 'paleos')
    gradient = {(0, 0): np.nan, (3, 0): 0.0, (3, 2): -0.1}
    nabla_ad, *_ = _accretion_functions(tmp_path, monkeypatch, gradient)
    states = [(10**9.5, 1e3), (10**11.3, 1e3), (10**11.3, 10**3.4), (0.0, 1e3), (1e10, 0.0)]
    assert [nabla_ad(P, T) for P, T in states] == [0.3] * 5
    edge = 0.2 + 0.01 + 0.004 * 2 + 0.003 * 2  # node (1, 2)
    assert nabla_ad(10**10.5, 1e4) == pytest.approx(edge, rel=1e-9)
    assert nabla_ad(10**8.0, 10**3.4) == pytest.approx(0.2 + 0.004 * 2, rel=1e-9)


def test_the_accretion_heat_capacity_leaves_out_0_and_5000(tmp_path, monkeypatch):
    """A node with cp = 0 or 5000 J/kg/K is not in the table, and a state next to it gets the
    450 J/kg/K of iron. A small positive value stays, and the 10 nodes that remain are enough."""
    heat = {(0, 0): 0.0, (3, 2): 5000.0, (0, 2): 0.5}
    *_, cp_iron = _accretion_functions(tmp_path, monkeypatch, heat=heat)
    assert cp_iron(10**9.5, 10**3.4) == pytest.approx(0.5, rel=1e-6)
    assert cp_iron(10**10.5, 10**3.3) == pytest.approx(865.0, rel=1e-6)
    # The next 2 states give 420 and 2965 J/kg/K when the nodes at 0 and 5000 stay in the table.
    assert cp_iron(10**10.0, 10**3.0) == pytest.approx(450.0, rel=1e-12)
    assert cp_iron(10**11.15, 10**3.4) == pytest.approx(450.0, rel=1e-12)


@pytest.mark.physics_invariant
def test_the_accretion_state_follows_the_option(tmp_path, monkeypatch):
    """With the shift the heat capacity of bridgmanite and post-perovskite rises by the difference
    of 2 Debye solids at each temperature, and the adiabatic gradient falls by the same factor
    (nabla_ad = alpha P / (rho cp)). Pyroxene, iron and ``paleos`` keep the values of the files.
    Between the nodes the gradient is bilinear in log P and log T."""
    pytest.importorskip('zalmoxis')
    from zalmoxis.eos import paleos_overlay as overlay

    # Pyroxene, the 4 corners of a bridgmanite cell, post-perovskite; last a point in the cell.
    nodes = [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (3, 2)]
    log_p, log_t = (9.5, 10.5, 11.0, 11.3), (3.0, 3.3, 3.4)
    points = [(log_p[i], log_t[j]) for i, j in nodes] + [(10.65, 3.18)]
    weights = np.array([0.7 * 0.4, 0.7 * 0.6, 0.3 * 0.4, 0.3 * 0.6])
    found = {}
    for option in ('paleos', 'debye893'):
        monkeypatch.setattr(overlay, '_selected', option)
        functions = _accretion_functions(tmp_path, monkeypatch)
        found[option] = np.array([[f(10**p, 10**t) for p, t in points] for f in functions])
        inside, corners = found[option][:, -1], found[option][:, 1:5]
        assert inside[0] == pytest.approx(corners[0] @ weights, rel=1e-9)
        assert (corners[1:].min(axis=1) < inside[1:]).all()
        assert (inside[1:] < corners[1:].max(axis=1)).all()
    i, j = np.array(nodes).T
    index = 40 * i + 25 * j
    expected = [0.2 + 0.01 * i + 0.004 * j + 0.003 * i * j, 1100 + index, 800 + index]
    np.testing.assert_allclose(found['paleos'][:, :-1], expected, rtol=1e-9)
    gradient, heat, iron = (found['debye893'] / found['paleos'])[:, :-1]
    np.testing.assert_allclose(gradient * heat, 1.0, rtol=1e-12)
    np.testing.assert_allclose(iron, 1.0, rtol=1e-12)
    assert heat[0] == pytest.approx(1.0, rel=1e-12)
    rise = [_debye_cv(893.0, 10 ** log_t[k]) - _debye_cv(1000.0, 10 ** log_t[k]) for k in j[1:]]
    np.testing.assert_allclose(heat[1:] - 1.0, np.array(rise) / expected[1][1:], rtol=1e-6)
    assert 10.0 < rise[0] < 15.0 and 1.0 < rise[4] < rise[1] < rise[0]


def _record_order(p, order):
    """Patch the choice of the entropy and the table check of ``p`` to add their names to ``order``."""

    def _select(config, output_dir):
        order.append(('select', output_dir))
        return {}

    p._require_paleos_tables = MagicMock(side_effect=lambda: order.append('require'))
    return patch.object(opts, 'select_table_options', _select)


def test_a_new_run_chooses_before_the_tables_and_the_first_solve(tmp_path):
    """A new run chooses the entropy once, before the table check and the structure solve."""
    p = harness._make_proteus_instance(tmp_path)
    p.directories.update(
        {k: str(tmp_path / k) for k in ('output/observe', 'output/offchem', 'output/plots')}
    )
    p.config.interior_energetics.flux_guess, p.config.star.age_ini = 100.0, 0.1
    order = []

    def _solve(*args, **kwargs):
        order.append('solve')
        raise harness._StopAfterMeshRestore

    with ExitStack() as stack:
        for target in harness._START_PATCHES:
            stack.enter_context(patch(target))
        stack.enter_context(patch('proteus.proteus.CleanDir'))
        stack.enter_context(
            patch('proteus.interior_energetics.wrapper.solve_structure', _solve)
        )
        stack.enter_context(_record_order(p, order))
        with pytest.raises(harness._StopAfterMeshRestore):
            p.start(resume=False, offline=True)
    assert order == [('select', str(tmp_path)), 'require', 'solve']


def test_a_resume_chooses_after_the_unpacking_and_before_the_tables(tmp_path):
    """A resume chooses the entropy after the archive is unpacked, because the choice reads the
    tables of the run, and before the table check."""
    p = harness._make_proteus_instance(tmp_path)
    (tmp_path / 'data').mkdir(exist_ok=True)
    order = []
    unpack = patch('proteus.proteus.archive.extract_latest', side_effect=order.append)
    harness._resume_with_patches(p, harness._make_hf_df(), _record_order(p, order), unpack)
    unpacked, *later = order
    assert (tmp_path / 'data').samefile(unpacked)
    assert later == [('select', str(tmp_path)), 'require']


def _resume_with(tmp_path, overlay, entropy, eos='PALEOS:MgSiO3'):
    """``_resume_after`` with the choice of ``entropy``."""
    return _resume_after(tmp_path, lambda: overlay.set_brg_entropy(entropy), eos)


def _resume_after(tmp_path, choose, eos):
    """Resume a Zalmoxis and Aragog run in ``tmp_path`` that sets its options by ``choose``,
    without its mesh file; return what start() raised and the table folder of the first interior
    step."""
    p, _ = harness._resumable_run_with_buoyancy(tmp_path, 'mixture')
    struct, folders = p.config.interior_struct, []
    struct.module, struct.zalmoxis.mantle_eos = 'zalmoxis', eos

    def _select(config, output_dir):
        choose()
        return {}

    raised = harness._resume_through_first_interior_step(
        p,
        lambda dirs, *a, **k: folders.append(dirs.get('spider_eos_dir')),
        patch.object(opts, 'select_table_options', _select),
        patch.object(type(p), '_resync_zalmoxis_mesh'),
    )
    return raised, folders


@pytest.mark.physics_invariant
@pytest.mark.parametrize('keyed', [False, True])
def test_a_resume_on_tables_of_the_other_entropy_stops(tmp_path, overlay, keyed):
    """A resume stops before the first interior step when the tables of the run hold another
    entropy than the run uses, whatever mantle EOS the config names now. Static tables have no
    key and no entropy to check."""
    folder = tmp_path / 'data' / 'spider_eos'
    _seed_tables(folder, _key('paleos'))
    if not keyed:
        (folder / '.cache_info.txt').unlink()
    mantles = ['WolfBower2018:MgSiO3'] + ['PALEOS:MgSiO3'] * keyed
    assert _resume_with(tmp_path, overlay, 'paleos', eos=mantles[-1]) == (None, [str(folder)])
    for eos in mantles:
        raised, folders = _resume_with(tmp_path, overlay, 'debye893', eos=eos)
        if keyed:
            assert 'must keep one bridgmanite entropy' in str(raised) and folders == []
        else:
            assert (raised, folders) == (None, [str(folder)])


def test_a_resume_reads_the_first_complete_folder_of_the_run(tmp_path):
    """The folder of the run comes before the shared one, for the tables and for the entropy that
    their key names; one that lacks a file is passed over. A run without a folder has none."""
    run, shared = tmp_path / 'data' / 'spider_eos', tmp_path / 'cache'
    assert zmod.restored_ps_tables(str(tmp_path)) is None
    run.parent.mkdir()
    (run.parent / zmod.PS_CACHE_POINTER_NAME).write_text(str(shared))
    _seed_tables(run, _key('paleos'))
    _seed_tables(shared, _key('debye893'))
    assert zmod.restored_ps_tables(str(tmp_path)) == str(run)
    assert opts.recorded_value(BRG, str(tmp_path)) == 'paleos'
    (run / 'heat_capacity_melt.dat').unlink()
    assert zmod.restored_ps_tables(str(tmp_path)) == str(shared)
    assert opts.recorded_value(BRG, str(tmp_path)) == 'debye893'
    (shared / 'solidus_P-S.dat').unlink()  # the key still tells how to build the set again
    assert zmod.restored_ps_tables(str(tmp_path)) is None
    assert opts.recorded_value(BRG, str(tmp_path)) == 'paleos'


@pytest.mark.parametrize('shared', [False, True])
@pytest.mark.parametrize('missing', [_PS_FILES, ('solidus_P-S.dat',), ('density_melt.dat',)])
def test_the_folder_of_a_stopped_build_is_no_table_set(tmp_path, overlay, shared, missing):
    """The resume passes over a folder without all its files, also when it has a key: it takes the
    shared tables of the run, which must hold its entropy. Without them it stops with the missing
    files when the config names a mantle whose tables PROTEUS cannot build."""
    folder, cache = tmp_path / 'data' / 'spider_eos', tmp_path / 'cache'
    _seed_tables(folder, _key('paleos'))
    for name in missing:
        (folder / name).unlink()
    if shared:
        _seed_tables(cache, _key('debye893'))
        (tmp_path / 'data' / zmod.PS_CACHE_POINTER_NAME).write_text(str(cache))
    eos = 'PALEOS:MgSiO3' if shared else 'WolfBower2018:MgSiO3'
    raised, folders = _resume_with(tmp_path, overlay, 'debye893', eos=eos)
    if shared:
        assert (raised, folders) == (None, [str(cache)])
        raised, _ = _resume_with(tmp_path, overlay, 'paleos')
        assert 'must keep one bridgmanite entropy' in str(raised)
    else:
        assert isinstance(raised, RuntimeError) and folders == []
        assert str(folder) in str(raised) and missing[0] in str(raised)


@pytest.mark.parametrize('held, other', [('paleos', 'debye893'), ('debye893', 'paleos')])
@pytest.mark.parametrize('lost', ['folder', 'solidus_P-S.dat'])
def test_a_resume_builds_lost_tables_with_the_entropy_of_the_run(
    tmp_path, monkeypatch, overlay, caplog, held, other, lost
):
    """A run in a shared cache lost its tables: the cache was emptied, or a file is gone. The
    resume names the folder in a warning and builds the set again with the entropy of the run,
    from the run record or from the key, also when the config names the other one."""
    monkeypatch.setenv('PROTEUS_PS_CACHE_DIR', str(tmp_path / 'cache'))
    run, cache = tmp_path / 'run', tmp_path / 'emptied' / 'set'
    (run / 'data').mkdir(parents=True)
    (run / 'data' / zmod.PS_CACHE_POINTER_NAME).write_text(str(cache))
    if lost != 'folder':
        _seed_tables(cache, _key(held))
        (cache / lost).unlink()
    recorded = held if lost == 'folder' else other
    p, bounds, _ = _resume_stubbed(tmp_path, monkeypatch, brg_entropy=(recorded, other))
    bounds.assert_called_once()
    folder = Path(p.directories['spider_eos_dir'])
    assert overlay.get_brg_entropy() == opts.table_value(BRG, str(folder)) == held
    assert folder.parent == tmp_path / 'cache' and not zmod.missing_ps_tables(str(folder))
    assert zmod.read_ps_cache_pointer(str(run)) == str(folder)
    assert f'{cache} has no ' in caplog.text


def _recorded_by_a_resume(tmp_path, key, eos):
    """Resume a run on tables with ``key`` by Proteus.start, with the earlier record of an entropy
    of 'debye893', and delete the key. Return the run and the Zalmoxis table of the new
    ``init_coupler.toml``."""
    written = read_config_object(Path(harness.__file__).parents[1] / 'input' / 'dummy.toml')
    p, record = harness._resumable_run_with_buoyancy(tmp_path, 'mixture')
    _write_record(tmp_path, 'brg_entropy = "debye893"\n' + record)
    folder = tmp_path / 'data' / 'spider_eos'
    _seed_tables(folder, key)
    p.config.interior_struct.module = 'zalmoxis'
    p.config.interior_struct.zalmoxis.mantle_eos = eos

    def _write(path, overrides):
        real = {k: v for k, v in overrides.items() if k not in IMPACT_CONFIG_FIELDS}
        written.write(path, real)

    p.config.write.side_effect = _write
    with patch.object(type(p), '_resync_zalmoxis_mesh'):
        assert harness._resume_through_first_interior_step(p, lambda *a, **k: None) is None
    (folder / '.cache_info.txt').unlink()
    return p, read_config(tmp_path / 'init_coupler.toml')['interior_struct']['zalmoxis']


def test_a_resume_records_the_entropy_that_it_keeps(tmp_path, overlay):
    """``init_coupler.toml`` of a resume names the entropy of the tables of the run, not the one of
    the config or of the earlier record, so the next resume keeps it when the tables are gone."""
    p, record = _recorded_by_a_resume(tmp_path, _key('paleos'), 'PALEOS:MgSiO3')
    assert record['brg_entropy'] == 'paleos'
    assert opts.recorded_value(BRG, str(tmp_path)) == 'paleos' == overlay.get_brg_entropy()
    assert p.config.interior_struct.zalmoxis.brg_entropy == 'debye893'
