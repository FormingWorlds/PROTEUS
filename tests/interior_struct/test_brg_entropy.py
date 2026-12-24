"""Tests for the choice of the bridgmanite entropy of a run (interior_struct/brg_entropy.py).

A new run takes ``interior_struct.zalmoxis.brg_entropy``. A resumed run keeps the entropy it was
started with, because the entropies in its snapshots match only the tables of that option.
"""

from __future__ import annotations

import importlib.util
import logging
import os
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
from proteus.interior_struct import brg_entropy as brg
from proteus.interior_struct import zalmoxis as zmod
from tests import test_proteus as harness
from tests.interior_struct.test_zalmoxis import (
    _generate_tables_stubbed,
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
    return base + ('' if option == 'paleos' else f'_brg={option}') + MAIN_GEN


@pytest.fixture
def overlay(monkeypatch):
    """The process option of a fake Zalmoxis, left at its default; ``calls`` lists each choice."""
    calls = []
    fake = SimpleNamespace(
        calls=calls,
        set_brg_entropy=calls.append,
        get_brg_entropy=lambda: calls[-1] if calls else 'debye893',
    )
    monkeypatch.setattr(brg, 'paleos_overlay', lambda: fake)
    return fake


def _config(
    option='debye893',
    *,
    resume=False,
    module='zalmoxis',
    eos='PALEOS:MgSiO3',
    energetics='aragog',
):
    return SimpleNamespace(
        interior_struct=SimpleNamespace(
            module=module, zalmoxis=SimpleNamespace(brg_entropy=option, mantle_eos=eos)
        ),
        interior_energetics=SimpleNamespace(module=energetics),
        params=SimpleNamespace(resume=resume),
    )


def _write_record(tmp_path, line):
    """Write an ``init_coupler.toml`` with ``line`` in its Zalmoxis table."""
    text = f'config_version = "3.3"\n[interior_struct.zalmoxis]\nmantle_eos = "PALEOS:MgSiO3"\n{line}\n'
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
    spec = pytest.importorskip('zalmoxis.eos.paleos_overlay').__spec__
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    field = attrs.fields(Zalmoxis).brg_entropy
    assert set(module.BRG_ENTROPY_OPTIONS) == set(field.validator.options)
    assert module.get_brg_entropy() == field.default
    assert brg.AS_IN_FILE in module.BRG_ENTROPY_OPTIONS


@pytest.mark.parametrize('option', ['debye893', 'paleos'])
def test_a_new_run_takes_the_config_option(tmp_path, overlay, option, caplog):
    """A new run sets the config option, also in a folder with tables of an earlier run."""
    _seed_tables(tmp_path / 'data' / 'spider_eos', MAIN_KEY + '_brg=debye893' + MAIN_GEN)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert brg.select_brg_entropy(_config(option), str(tmp_path)) == option
    assert overlay.calls == [option] and brg.selected_brg_entropy() == option
    assert caplog.text == ''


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
    assert brg.select_brg_entropy(config, str(tmp_path)) == option
    assert brg.selected_brg_entropy() == option
    monkeypatch.setattr(brg, 'paleos_overlay', lambda: None)
    assert brg.select_brg_entropy(config, str(tmp_path)) == option


@pytest.mark.physics_invariant
def test_resume_of_tables_without_an_option_keeps_the_file_entropy(tmp_path, overlay, caplog):
    """Tables whose key names no option hold the PALEOS entropy: the resumed run stays on it
    and says so, although the config asks for the shift."""
    _seed_tables(tmp_path / 'data' / 'spider_eos', MAIN_KEY + MAIN_GEN)
    _write_record(tmp_path, 'lowt_extension = false')
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        kept = brg.select_brg_entropy(_config('debye893', resume=True), str(tmp_path))
    assert kept == 'paleos' and overlay.get_brg_entropy() == 'paleos'
    assert "brg_entropy = 'paleos', not 'debye893'" in caplog.text


@pytest.mark.physics_invariant
@pytest.mark.parametrize('config_option, warns', [('paleos', True), ('debye893', False)])
def test_resume_keeps_the_shift_of_its_tables(tmp_path, overlay, config_option, warns, caplog):
    """Tables of the shift in the shared cache keep a resumed run on the shift; a warning comes
    only when the config names the other entropy."""
    shared = tmp_path / 'cache' / 'set'
    _seed_tables(shared, MAIN_KEY + '_brg=debye893' + MAIN_GEN)
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data' / zmod.PS_CACHE_POINTER_NAME).write_text(str(shared))
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        kept = brg.select_brg_entropy(_config(config_option, resume=True), str(tmp_path))
    assert kept == 'debye893' and overlay.calls == ['debye893']
    assert ('Resumed run keeps' in caplog.text) is warns


@pytest.mark.physics_invariant
@pytest.mark.parametrize('kept, other', [('debye893', 'paleos'), ('paleos', 'debye893')])
def test_kept_tables_set_the_entropy_also_for_another_mantle_eos(
    tmp_path, overlay, kept, other
):
    """A resumed run reads its PALEOS tables also when the config now names another mantle EOS:
    it keeps their entropy, and tables of the other entropy stop it."""
    run_eos, shared = tmp_path / 'data' / 'spider_eos', tmp_path / 'shared'
    _seed_tables(run_eos, _key(kept))
    _seed_tables(shared, _key(other, p_max=3.8e11))
    config = _config(other, resume=True, eos='WolfBower2018:MgSiO3')
    assert brg.select_brg_entropy(config, str(tmp_path)) == kept == overlay.get_brg_entropy()
    brg.check_table_brg_entropy(config, str(run_eos))
    with pytest.raises(RuntimeError, match=f'{shared} hold brg_entropy = {other!r}'):
        brg.check_table_brg_entropy(config, str(shared))


@pytest.mark.parametrize(
    'module, energetics',
    [('zalmoxis', 'dummy'), ('zalmoxis', 'boundary'), ('dummy', 'aragog')],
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
    assert brg.recorded_brg_entropy(str(tmp_path)) == expected
    config = _config('debye893', resume=True, module=module, energetics=energetics)
    assert (
        brg.select_brg_entropy(config, str(tmp_path)) == expected == overlay.get_brg_entropy()
    )


@pytest.mark.parametrize(
    'text, reason',
    [
        ('brg_entropy = [', 'does not parse'),
        ('interior_struct = 3', 'holds 3'),
        ('interior_struct.zalmoxis = []', 'holds []'),
        ('interior_struct.zalmoxis.brg_entropy = "debye"', "holds 'debye'"),
        ('interior_struct.zalmoxis.brg_entropy = ["paleos"]', "holds ['paleos']"),
        ('interior_struct.zalmoxis.brg_entropy = nan', 'holds nan'),
    ],
    ids=['syntax', 'section', 'subsection', 'unknown_name', 'list', 'nan'],
)
def test_a_broken_run_record_stops_the_resume(tmp_path, overlay, caplog, text, reason):
    """A record without a readable entropy stops the resume with the file and the field."""
    (tmp_path / 'init_coupler.toml').write_text(text)
    config = _config('debye893', resume=True, energetics='dummy')
    with caplog.at_level(logging.WARNING, logger=LOGGER), pytest.raises(RuntimeError) as found:
        brg.select_brg_entropy(config, str(tmp_path))
    assert str(tmp_path / 'init_coupler.toml') in str(found.value)
    assert reason in str(found.value)
    assert overlay.calls == [] and caplog.text == ''


def test_the_tables_win_over_the_run_record(tmp_path):
    """A record that a stopped restart rewrote does not change the entropy of the tables."""
    _seed_tables(tmp_path / 'data' / 'spider_eos', MAIN_KEY + MAIN_GEN)
    _write_record(tmp_path, 'brg_entropy = "debye893"')
    assert brg.recorded_brg_entropy(str(tmp_path)) == 'paleos'
    _seed_tables(tmp_path / 'data' / 'spider_eos', MAIN_KEY + '_brg=debye893' + MAIN_GEN)
    assert brg.recorded_brg_entropy(str(tmp_path)) == 'debye893'


def test_a_zalmoxis_without_the_option_reads_only_the_file_entropy(tmp_path, monkeypatch):
    """Without the Zalmoxis module, ``paleos`` runs and ``debye893`` stops with the remedy."""
    monkeypatch.setattr(brg, 'paleos_overlay', lambda: None)
    assert brg.selected_brg_entropy() == 'paleos'
    assert brg.select_brg_entropy(_config('paleos'), str(tmp_path)) == 'paleos'
    with pytest.raises(RuntimeError, match="update fwl-zalmoxis or set brg_entropy = 'paleos'"):
        brg.select_brg_entropy(_config('debye893'), str(tmp_path))


def test_a_resume_that_needs_the_option_names_only_the_update(tmp_path, monkeypatch):
    """Only the message for a new run offers ``paleos``: a resumed run keeps the entropy of its
    tables."""
    monkeypatch.setattr(brg, 'paleos_overlay', lambda: None)
    _seed_tables(tmp_path / 'data' / 'spider_eos', MAIN_KEY + '_brg=debye893' + MAIN_GEN)
    with pytest.raises(RuntimeError, match='needs a Zalmoxis') as resumed:
        brg.select_brg_entropy(_config('paleos', resume=True), str(tmp_path))
    with pytest.raises(RuntimeError, match='needs a Zalmoxis') as fresh:
        brg.select_brg_entropy(_config('debye893'), str(tmp_path))
    assert str(resumed.value).endswith('update fwl-zalmoxis')
    assert str(fresh.value).endswith("or set brg_entropy = 'paleos'")


def test_the_missing_module_is_reported_as_none(monkeypatch):
    """The import of a Zalmoxis release without the module gives None, not an error."""
    monkeypatch.setitem(__import__('sys').modules, 'zalmoxis.eos.paleos_overlay', None)
    monkeypatch.delattr('zalmoxis.eos.paleos_overlay', raising=False)
    assert brg.paleos_overlay() is None
    assert brg.selected_brg_entropy() == brg.AS_IN_FILE


def test_the_cache_key_names_the_shift_and_leaves_the_file_entropy_unnamed():
    """``debye893`` adds one part before the generator; ``paleos`` gives the key without it, so
    tables of the PALEOS entropy keep their key."""
    settings = dict(
        P_max=350e9, nP=8, nS=8, mzf=0.8, layout='unified', mantle_eos='PALEOS:MgSiO3',
        eos_file='eos.dat', solid_eos=None, liquid_eos=None, generator='26.12.10-aaaaaaaaaaaa',
    )  # fmt: skip
    plain = zmod._ps_cache_key(**settings)
    assert zmod._ps_cache_key(**settings, brg_entropy='paleos') == plain and '_brg' not in plain
    shifted = zmod._ps_cache_key(**settings, brg_entropy='debye893')
    assert shifted == plain.replace('_gen=', '_brg=debye893_gen=')


def test_the_table_request_reads_the_option_of_the_process(tmp_path, monkeypatch, overlay):
    """The key of a table request follows the option that the process uses, not the config."""
    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    marker = tmp_path / 'run' / 'data' / 'spider_eos' / '.cache_info.txt'
    marker.parent.mkdir(parents=True)
    written = {}
    for option in ('debye893', 'paleos'):
        overlay.set_brg_entropy(option)
        _generate_tables_stubbed(tmp_path, monkeypatch, resume=False)
        written[option] = marker.read_text()
    assert '_brg' not in written['paleos']
    assert written['debye893'] == written['paleos'].replace('_gen=', '_brg=debye893_gen=')


def test_the_generator_identity_covers_the_overlay_module(tmp_path, monkeypatch):
    """A change in the entropy shift changes the generator identity; a Zalmoxis without the
    module has an identity too."""
    source = tmp_path / 'paleos_overlay.py'
    monkeypatch.setattr(zmod, 'paleos_overlay', lambda: SimpleNamespace(__file__=str(source)))
    identity = zmod._ps_generator_identity.__wrapped__
    names = []
    for text in ('T_NEW = 893.0', 'T_NEW = 912.0'):
        source.write_text(text)
        names.append(identity())
    source.write_text('T_NEW = 893.0')
    assert identity() == names[0]
    monkeypatch.setattr(zmod, 'paleos_overlay', lambda: None)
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
    assert ('_brg=debye893' in new_key) is (option == 'debye893')
    assert ('another table generator' in caplog.text) is not same_generator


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
    assert 'tables of the new planet mass' not in caplog.text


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
    run = str(tmp_path / 'run')

    def _stop():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _generate_tables_stubbed(
            tmp_path, monkeypatch, resume=True, mass_tot=1.2, on_build=_stop
        )
    assert zmod.read_ps_cache_pointer(run) == first['eos_dir']
    second, bounds, *_ = _generate_tables_stubbed(
        tmp_path, monkeypatch, resume=True, mass_tot=1.2
    )
    bounds.assert_called_once()
    assert zmod.read_ps_cache_pointer(run) == second['eos_dir'] != first['eos_dir']


@pytest.mark.parametrize('shared', [True, False])
@pytest.mark.parametrize('curves', [(), ('solidus_P-S.dat',), ('liquidus_P-S.dat',)])
def test_a_build_without_both_phase_boundaries_is_not_kept(
    tmp_path, monkeypatch, overlay, shared, curves
):
    """Zalmoxis writes no curve where the PALEOS tables give too few entropies. The run stops
    then, and no folder has a key or a pointer that offers these tables to another run."""
    if shared:
        monkeypatch.setenv('PROTEUS_PS_CACHE_DIR', str(tmp_path / 'cache'))
    else:
        monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
        (tmp_path / 'run' / 'data' / 'spider_eos').mkdir(parents=True)
    with pytest.raises(RuntimeError, match='no solidus or no liquidus'):
        _generate_tables_stubbed(tmp_path, monkeypatch, resume=False, curves=curves)
    assert not list(tmp_path.rglob('.cache_info.txt'))
    assert zmod.read_ps_cache_pointer(str(tmp_path / 'run')) is None
    assert not list((tmp_path / 'cache').rglob('*_P-S.dat'))
    out, bounds, *_ = _generate_tables_stubbed(tmp_path, monkeypatch, resume=False)
    bounds.assert_called_once()
    assert zmod.holds_ps_tables(out['eos_dir'])


def test_tables_whose_key_cannot_be_written_are_an_error(tmp_path, monkeypatch, overlay):
    """The key names the entropy of the tables; when it cannot be written, the build stops and
    names the folder."""
    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    full = MagicMock(side_effect=OSError(28, 'No space left on device'))
    monkeypatch.setattr(zmod, '_atomic_write_text', full)
    folder = tmp_path / 'run' / 'data' / 'spider_eos'
    folder.mkdir(parents=True)
    with pytest.raises(RuntimeError, match=f'{folder}.*No space left on device'):
        _generate_tables_stubbed(tmp_path, monkeypatch, resume=False)
    full.assert_called_once()


def _write_table(path, phases, cp_0=1100.0):
    """Write a synthetic PALEOS table on 12 nodes, with the entropies of PALEOS v2 at 4 of them.

    On node (i, j) in pressure and temperature, cp is ``cp_0`` + 40 i + 25 j [J/kg/K] and nabla_ad
    is 0.2 + 0.01 i + 0.004 j.
    """
    entropy = np.array(
        [[1930.3, 2700.0, 2900.0], [1527.3, 2280.0, 2480.0], [1380.0, 2136.6, 2360.0], [1300.0, 2040.0, 2205.9]]
    )  # fmt: skip
    lines = [
        '# P [Pa], T [K], rho [kg/m3], u [J/kg], s, cp, cv [J/kg/K], alpha [1/K], nabla_ad, phase'
    ]
    for i, (log_p, phase) in enumerate(zip((9.5, 10.5, 11.0, 11.3), phases)):
        for j, log_t in enumerate((3.0, 3.3, 3.4)):
            cp, nabla = cp_0 + 40 * i + 25 * j, 0.2 + 0.01 * i + 0.004 * j
            state = (10**log_p, 10**log_t, 4500.0, 1.0e6, entropy[i, j], cp, 1050.0, 2.0e-5)
            lines.append(' '.join(map(str, (*state, nabla, phase))))
    path.write_text('\n'.join(lines) + '\n')


@pytest.mark.physics_invariant
def test_the_accretion_state_follows_the_option(tmp_path, monkeypatch):
    """The initial adiabat gets a higher heat capacity and a smaller adiabatic gradient with the
    shift, by one factor (nabla_ad = alpha P / (rho cp)); pyroxene, iron and ``paleos`` keep the
    values of the files, and both are linear in log P and log T between the nodes."""
    overlay = pytest.importorskip('zalmoxis.eos.paleos_overlay')
    keys = ('T_cmb', 'T_surf_accr', 'U_differentiated', 'U_undifferentiated', 'Delta_T_accretion',
            'Delta_T_differentiation', 'Delta_T_adiabat')  # fmt: skip
    thermal = dict.fromkeys(keys, 3000.0) | {'core_state': 'liquid'}
    thermal |= {key: np.linspace(1.0, 2.0, 5) for key in ('T_profile', 'radii', 'pressure')}

    def _accretion(config):
        config.planet.temperature_mode = 'accretion'
        config.outgas.module, config.planet.fO2_source = 'calliope', 'user_constant'
        config.interior_struct.zalmoxis.core_eos = 'PALEOS:iron'
        _write_table(
            tmp_path / 'mgsio3_unified.dat', ['solid-en'] + 2 * ['solid-brg'] + ['solid-ppv']
        )
        _write_table(tmp_path / 'paleos_iron.dat', 4 * ['solid-epsilon'], cp_0=800.0)

    # Pyroxene, the 4 corners of a bridgmanite cell, post-perovskite; last a point in the cell.
    nodes = [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (3, 2)]
    log_p, log_t = (9.5, 10.5, 11.0, 11.3), (3.0, 3.3, 3.4)
    points = [(log_p[i], log_t[j]) for i, j in nodes] + [(10.65, 3.18)]
    weights = np.array([0.7 * 0.4, 0.7 * 0.6, 0.3 * 0.4, 0.3 * 0.6])
    found = {}
    for option in ('paleos', 'debye893'):
        monkeypatch.setattr(overlay, '_selected', option)
        with patch('zalmoxis.energetics.initial_thermal_state', return_value=thermal) as state:
            _run_gate_solver(
                tmp_path, monkeypatch, 'PALEOS:MgSiO3', None, None, config_edit=_accretion
            )
        call = state.call_args.kwargs
        names = ('nabla_ad_func', 'cp_silicate_func', 'cp_iron_func')
        found[option] = np.array(
            [[call[name](10**p, 10**t) for p, t in points] for name in names]
        )
        inside, corners = found[option][:, -1], found[option][:, 1:5]
        np.testing.assert_allclose(inside, corners @ weights, rtol=1e-9)
    i, j = np.array([*nodes, (1.3, 0.6)]).T
    index = 40 * i + 25 * j
    expected = [0.2 + 0.01 * i + 0.004 * j, 1100 + index, 800 + index]
    np.testing.assert_allclose(found['paleos'], expected, rtol=1e-9)
    gradient, heat, iron = (found['debye893'] / found['paleos'])[:, :-1]
    np.testing.assert_allclose(gradient * heat, 1.0, rtol=1e-12)
    np.testing.assert_allclose(iron, 1.0, rtol=1e-12)
    assert heat[0] == pytest.approx(1.0, rel=1e-12)
    assert 1.005 < heat[1] < 1.02 and 1.0005 < heat[5] < heat[1]


def _record_order(p, order):
    """Patch the choice of the entropy and the table check of ``p`` to add their names to ``order``."""

    def _select(config, output_dir):
        order.append(('select', output_dir))
        return 'paleos'

    p._require_paleos_tables = MagicMock(side_effect=lambda: order.append('require'))
    return patch.object(brg, 'select_brg_entropy', _select)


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
    unpack = patch(
        'proteus.proteus.archive.extract_latest', side_effect=lambda d: order.append(d)
    )
    harness._resume_with_patches(p, harness._make_hf_df(), _record_order(p, order), unpack)
    unpacked, *later = order
    assert os.path.samefile(unpacked, tmp_path / 'data')
    assert later == [('select', str(tmp_path)), 'require']


def _resume_with(tmp_path, overlay, entropy, eos='PALEOS:MgSiO3'):
    """Resume a Zalmoxis and Aragog run in ``tmp_path`` that chose ``entropy``, without its mesh
    file; return what start() raised and the table folder of the first interior step."""
    p, _ = harness._resumable_run_with_buoyancy(tmp_path, 'mixture')
    struct, folders = p.config.interior_struct, []
    struct.module, struct.zalmoxis.mantle_eos = 'zalmoxis', eos

    def _select(config, output_dir):
        overlay.set_brg_entropy(entropy)
        return entropy

    with (
        patch.object(brg, 'select_brg_entropy', _select),
        patch.object(type(p), '_resync_zalmoxis_mesh'),
    ):
        raised = harness._resume_through_first_interior_step(
            p, lambda dirs, *a, **k: folders.append(dirs.get('spider_eos_dir'))
        )
    return raised, folders


@pytest.mark.physics_invariant
@pytest.mark.parametrize('keyed', [False, True])
def test_a_resume_on_tables_of_the_other_entropy_stops(tmp_path, overlay, keyed):
    """A resume stops before the first interior step when the tables of the run hold another
    entropy than the run uses. PALEOS tables without a key hold the entropy of the files; static
    tables of another mantle EOS have no key and no entropy to check."""
    folder = tmp_path / 'data' / 'spider_eos'
    _seed_tables(folder, _key('paleos'))
    if not keyed:
        (folder / '.cache_info.txt').unlink()
    assert _resume_with(tmp_path, overlay, 'paleos') == (None, [str(folder)])
    raised, folders = _resume_with(tmp_path, overlay, 'debye893')
    assert 'must read one entropy' in str(raised) and folders == []
    other = _resume_with(tmp_path, overlay, 'debye893', eos='WolfBower2018:MgSiO3')
    if keyed:
        assert 'must read one entropy' in str(other[0]) and other[1] == []
    else:
        assert other == (None, [str(folder)])


@pytest.mark.parametrize('shared', [False, True])
def test_the_folder_of_a_stopped_build_is_no_table_set(tmp_path, overlay, shared):
    """A folder without phase boundaries names no entropy: the resume goes on, with the shared
    tables of the run when there are some, and these must hold its entropy."""
    folder, cache = tmp_path / 'data' / 'spider_eos', tmp_path / 'cache'
    folder.mkdir(parents=True)
    if shared:
        _seed_tables(cache, _key('debye893'))
        (tmp_path / 'data' / zmod.PS_CACHE_POINTER_NAME).write_text(str(cache))
    expected = str(cache if shared else folder)
    assert _resume_with(tmp_path, overlay, 'debye893') == (None, [expected])
    raised, _ = _resume_with(tmp_path, overlay, 'paleos')
    assert isinstance(raised, RuntimeError) is shared


def test_a_resume_records_the_entropy_that_it_keeps(tmp_path, overlay):
    """``init_coupler.toml`` of a resume names the entropy of the run, not the one of the
    config, so the next resume without P-S tables keeps it too."""
    written = read_config_object(Path(harness.__file__).parents[1] / 'input' / 'dummy.toml')
    p, record = harness._resumable_run_with_buoyancy(tmp_path, 'mixture')
    _write_record(tmp_path, 'brg_entropy = "paleos"\n' + record)
    p.config.interior_struct.module = 'zalmoxis'
    p.config.interior_struct.zalmoxis.mantle_eos = 'PALEOS:MgSiO3'

    def _write(path, overrides):
        real = {k: v for k, v in overrides.items() if k not in IMPACT_CONFIG_FIELDS}
        written.write(path, real)

    p.config.write.side_effect = _write
    with patch.object(type(p), '_resync_zalmoxis_mesh'):
        assert harness._resume_through_first_interior_step(p, lambda *a, **k: None) is None
    path = tmp_path / 'init_coupler.toml'
    assert read_config(path)['interior_struct']['zalmoxis']['brg_entropy'] == 'paleos'
    assert brg.recorded_brg_entropy(str(tmp_path)) == 'paleos' == overlay.get_brg_entropy()
    assert p.config.interior_struct.zalmoxis.brg_entropy == 'debye893'
