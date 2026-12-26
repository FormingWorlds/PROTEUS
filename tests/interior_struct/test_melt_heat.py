"""Tests for the choice of the MgSiO3 melt of a run (``interior_struct.zalmoxis.melt_heat``).

``'paleos'`` reads the PALEOS liquid table as it is; ``'twostate'`` gives the melt a bounded heat
capacity. A run must never mix the 2 melts: the key of the P-S tables names the melt, a resume
keeps the one it was started with, and a superheat that this melt cannot reach stops the run.
The rules that hold for each table option are in ``test_table_options.py``.
"""

from __future__ import annotations

import importlib.util
import inspect
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import attrs
import numpy as np
import pytest

from proteus.config._struct import Zalmoxis
from proteus.interior_energetics import common, wrapper
from proteus.interior_energetics.common import (
    InitialConditionError,
    solve_superliquidus_entropy_from_tables,
)
from proteus.interior_struct import table_options as opts
from proteus.interior_struct import zalmoxis as zmod
from proteus.interior_struct.table_options import BRG_ENTROPY as BRG
from proteus.interior_struct.table_options import LIQUIDUS_CURVE
from proteus.interior_struct.table_options import MELT_HEAT as MELT
from proteus.utils import structure_estimate
from tests import test_proteus as harness
from tests.interior_energetics import test_liquidus_super_tables as tables
from tests.interior_struct.test_liquidus_super_ic import (
    TestSolveSuperliquidusAdiabat as _AnchorCase,
)
from tests.interior_struct.test_liquidus_super_ic import _install_fake_solver_deps
from tests.interior_struct.test_table_options import (
    LOGGER,
    MAIN_GEN,
    MAIN_KEY,
    _config,
    _recorded_by_a_resume,
    _resume_after,
)
from tests.interior_struct.test_zalmoxis import _generate_tables_stubbed, _seed_tables

StructureInvariantError = pytest.importorskip('zalmoxis.invariants').StructureInvariantError

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

MELTS = ('paleos', 'twostate')
TWO_PHASE = 'PALEOS-2phase:MgSiO3'


@pytest.fixture
def process(monkeypatch):
    """The values of both options in a fake Zalmoxis, by option."""
    values = {BRG: 'debye893', MELT: 'paleos'}

    def _module(option):
        if option not in values:
            return None

        def _set(value):
            values[option] = value

        names = {f'set_{option.name}': _set, f'get_{option.name}': lambda: values[option]}
        return SimpleNamespace(**names)

    monkeypatch.setitem(opts._generator_values, LIQUIDUS_CURVE, 'flat')
    monkeypatch.setattr(opts, 'zalmoxis_module', _module)
    monkeypatch.setattr(
        zmod, 'zalmoxis_module', lambda option: SimpleNamespace(__file__=__file__)
    )
    return values


def _melt_config(melt='twostate', brg='debye893', **run):
    """Config of a run with the melt ``melt`` on the 2-phase tables."""
    config = _config(brg, **{'eos': TWO_PHASE, **run})
    config.interior_struct.zalmoxis.melt_heat = melt
    return config


def _key(brg, melt, liquidus=None):
    """Key of P-S tables; without the part of an option that is None."""
    options = (('liq', liquidus), ('brg', brg), ('melt', melt))
    parts = ''.join(f'_{k}={v}' for k, v in options if v)
    return MAIN_KEY + parts + MAIN_GEN


def _write_record(folder, **options):
    """Write an ``init_coupler.toml`` with ``options`` in its Zalmoxis table, None left out."""
    lines = [f'{k} = "{v}"' for k, v in options.items() if v]
    text = ['config_version = "3.4"', '[interior_struct.zalmoxis]', *lines, '']
    (folder / 'init_coupler.toml').write_text('\n'.join(text))


def test_the_config_field_takes_the_2_melts_only():
    """The default is ``'paleos'``. Any other string, number, bool, list or None raises."""
    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')
    assert Zalmoxis().melt_heat == 'paleos'
    assert [Zalmoxis(melt_heat=melt).melt_heat for melt in MELTS] == list(MELTS)
    other = st.text().filter(lambda s: s not in MELTS)
    numbers = st.floats(allow_nan=True, allow_infinity=True) | st.integers() | st.booleans()

    @hypothesis.settings(max_examples=200, deadline=None)
    @hypothesis.given(other | numbers | st.none() | st.lists(st.sampled_from(MELTS)))
    def _check(value):
        with pytest.raises((ValueError, TypeError), match='melt_heat'):
            Zalmoxis(melt_heat=value)

    _check()
    for near in ('Paleos', 'twostate ', 'two-state', ''):
        with pytest.raises(ValueError, match='melt_heat'):
            Zalmoxis(melt_heat=near)


def test_the_melts_are_the_ones_of_zalmoxis():
    """The config accepts the same names and default as the installed Zalmoxis."""
    overlay = pytest.importorskip('zalmoxis.eos.melt_overlay')
    spec = overlay.__spec__
    module = importlib.util.module_from_spec(spec)  # a new instance holds the default
    spec.loader.exec_module(module)
    field = attrs.fields(Zalmoxis).melt_heat
    assert set(module.MELT_HEAT_OPTIONS) == set(field.validator.options)
    assert module.get_melt_heat() == field.default == opts.AS_IN_FILE


@pytest.mark.parametrize('brg', ['debye893', 'paleos'])
def test_the_key_names_only_the_calculated_melt(process, brg):
    """With ``'paleos'`` the key is that of a PROTEUS without the option, so stored tables keep
    their key. With ``'twostate'`` the melt comes after the bridgmanite entropy."""
    process[BRG] = brg
    assert opts.key_parts() == f'_brg={brg}'
    process[MELT] = 'twostate'
    assert opts.key_parts() == f'_brg={brg}_melt=twostate'


@pytest.mark.parametrize('melts', [MELTS, MELTS[::-1]])
def test_two_fresh_starts_name_their_own_tables(tmp_path, monkeypatch, melts):
    """Each start selects its own entropy and melt before it reads the P-S tables."""
    pytest.importorskip('zalmoxis.eos.paleos_overlay')
    pytest.importorskip('zalmoxis.eos.melt_overlay')
    for target in (*harness._START_PATCHES, 'proteus.proteus.CleanDir'):
        monkeypatch.setattr(target, MagicMock())
    entry = {}
    for phase in ('solid_mantle', 'melted_mantle'):
        path = tmp_path / phase
        path.touch()
        entry[phase] = {'eos_file': str(path)}

    for brg, melt in zip(('paleos', 'debye893'), melts, strict=True):
        run = harness._make_proteus_instance(tmp_path)
        for folder in ('output/observe', 'output/offchem', 'output/plots'):
            run.directories[folder] = str(tmp_path / folder)
        run.config.interior_struct.zalmoxis = Zalmoxis(
            mantle_eos=TWO_PHASE, brg_entropy=brg, melt_heat=melt
        )
        run.config.planet.mass_tot = 1.0
        run._require_paleos_tables = MagicMock(side_effect=harness._StopAfterMeshRestore)
        with pytest.raises(harness._StopAfterMeshRestore):
            run.start(resume=False, offline=True)

        key = zmod._ps_table_inputs(run.config, TWO_PHASE, entry, {})[-1]
        suffix = '_melt=twostate' if melt == 'twostate' else ''
        assert key.partition('_gen=')[0].endswith(f'_brg={brg}{suffix}')


@pytest.mark.parametrize('shared', [False, True])
def test_a_run_builds_its_own_tables_for_each_melt(tmp_path, monkeypatch, process, shared):
    """Stored tables of the other melt are never used. A new run builds its tables again
    after a change of the melt; in a shared cache each melt has its own folder."""
    if shared:
        monkeypatch.setenv('PROTEUS_PS_CACHE_DIR', str(tmp_path / 'cache'))
    else:
        monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    folders, built = {}, []
    for melt in ('paleos', 'twostate', 'twostate', 'paleos'):
        process[MELT] = melt
        out, bounds, *_ = _generate_tables_stubbed(tmp_path, monkeypatch, resume=False)
        folders[melt] = out['eos_dir']
        built.append(bounds.call_count)
        assert opts.table_value(MELT, out['eos_dir']) == melt
    assert built == [1, 1, 0, 0 if shared else 1]
    assert (folders['paleos'] != folders['twostate']) is shared


def test_a_resume_keeps_each_option_of_its_start(tmp_path_factory, process):
    """A resume takes each option from the key of its tables, else from the run record, else it is
    the first value of the option, for each combination of the 3 options and of the config. The
    key that these values give names the same options as the tables."""
    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')
    brgs, curves = ('debye893', 'paleos'), ('flat', 'exact')
    named = st.tuples(st.sampled_from(brgs), st.sampled_from((None, 'twostate')))
    held = st.tuples(st.sampled_from((None, *brgs)), st.sampled_from((None, *MELTS)))

    @hypothesis.settings(max_examples=150, deadline=None)
    @hypothesis.given(
        tables=st.none() | st.tuples(st.sampled_from((None, 'exact')), named),
        record=st.none() | st.tuples(st.sampled_from((None, *curves)), held),
        config=st.tuples(*map(st.sampled_from, (curves, brgs, MELTS))),
    )
    def _check(tables, record, config):
        folder = tmp_path_factory.mktemp('run')
        if tables:
            marker = _key(*tables[1], tables[0])
            _seed_tables(folder / 'data' / 'spider_eos', marker)
        if record:
            curve, (brg, melt) = record
            _write_record(folder, liquidus_curve=curve, brg_entropy=brg, melt_heat=melt)
        curve, (brg, melt) = tables or record or (None, (None, None))
        started = _melt_config(config[2], config[1], resume=True)
        started.interior_struct.zalmoxis.liquidus_curve = config[0]
        assert opts.select_table_options(started, str(folder)) == {
            'interior_struct.zalmoxis.liquidus_curve': curve or 'flat',
            'interior_struct.zalmoxis.brg_entropy': brg or 'paleos',
            'interior_struct.zalmoxis.melt_heat': melt or 'paleos',
            'interior_struct.zalmoxis.mantle_melting_curve': 'paleos',
        }
        assert process == {BRG: brg or 'paleos', MELT: melt or 'paleos'}
        if tables:
            opts.check_tables(str(folder / 'data' / 'spider_eos'))
            assert opts.key_parts() == marker[len(MAIN_KEY) : -len(MAIN_GEN)]

    _check()


@pytest.mark.parametrize('held, other', [('paleos', 'twostate'), ('twostate', 'paleos')])
def test_a_resume_says_which_melt_it_keeps(tmp_path, process, caplog, held, other):
    """The warning names the melt of the run and the one of the config; the bridgmanite entropy,
    which agrees, gives no warning."""
    marker = _key('debye893', None if held == 'paleos' else held)
    _seed_tables(tmp_path / 'data' / 'spider_eos', marker)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        opts.select_table_options(_melt_config(other, resume=True), str(tmp_path))
    warned = [r.getMessage() for r in caplog.records]
    assert len(warned) == 1 and f'melt_heat = {held!r}, not {other!r}' in warned[0]
    assert process == {MELT: held, BRG: 'debye893'}


@pytest.mark.parametrize('fault', ['key', 'record', 'module', 'unified'])
def test_a_refused_melt_leaves_all_table_options_unchanged(
    tmp_path, monkeypatch, process, caplog, fault
):
    """A failed resume must neither select nor report an earlier option of the same run."""
    config = _melt_config('paleos', resume=True)
    if fault == 'record':
        _write_record(tmp_path, liquidus_curve='exact', brg_entropy='paleos', melt_heat='bad')
    else:
        melt = 'bad' if fault == 'key' else 'twostate'
        _seed_tables(tmp_path / 'data' / 'spider_eos', _key('paleos', melt, 'exact'))
    if fault == 'unified':
        config.interior_struct.zalmoxis.mantle_eos = 'PALEOS:MgSiO3'
    if fault == 'module':
        both = opts.zalmoxis_module
        monkeypatch.setattr(opts, 'zalmoxis_module', lambda o: None if o is MELT else both(o))
    with (
        caplog.at_level(logging.INFO, logger=LOGGER),
        pytest.raises(RuntimeError, match='melt_heat'),
    ):
        opts.select_table_options(config, str(tmp_path))
    assert opts.selected_value(LIQUIDUS_CURVE) == 'flat'
    assert process == {MELT: 'paleos', BRG: 'debye893'}
    assert 'keeps its' not in caplog.text and 'PALEOS tables with' not in caplog.text


def test_a_resume_reads_all_three_options_from_one_key(tmp_path, process, monkeypatch):
    """A marker that disappears after the first read must not mix two sets of tables."""
    _seed_tables(tmp_path / 'data' / 'spider_eos', _key('paleos', 'twostate', 'exact'))
    stored = zmod._stored_ps_key
    read = MagicMock(
        side_effect=lambda folder: stored(folder) if read.call_count == 1 else None
    )
    monkeypatch.setattr(zmod, '_stored_ps_key', read)
    opts.select_table_options(_melt_config('paleos', resume=True), str(tmp_path))
    assert opts.key_parts() == '_liq=exact_brg=paleos_melt=twostate'
    assert process == {MELT: 'twostate', BRG: 'paleos'}
    read.assert_called_once()


@pytest.mark.parametrize('later', [False, True], ids=['26.12.10', 'later'])
def test_tables_without_the_name_of_a_melt_hold_the_melt_of_the_files(tmp_path, later):
    """No release calculates the melt unless a run asks for it, and such a run names it."""
    generator = '_gen=27-6-1-aaaaaaaaaaaa' if later else MAIN_GEN
    _seed_tables(tmp_path, MAIN_KEY + '_brg=debye893' + generator)
    assert opts.table_value(MELT, str(tmp_path)) == 'paleos'
    assert opts.table_value(BRG, str(tmp_path)) == 'debye893'


@pytest.mark.parametrize('held, used', [('paleos', 'twostate'), ('twostate', 'paleos')])
def test_kept_tables_of_the_other_melt_stop_the_run(tmp_path, monkeypatch, process, held, used):
    """A resumed run that asks for its tables again stops when they hold the other melt, although
    their bridgmanite entropy agrees."""
    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    process[MELT] = held
    key = _generate_tables_stubbed(tmp_path, monkeypatch, resume=True, run=False)[3]
    folder = tmp_path / 'run' / 'data' / 'spider_eos'
    _seed_tables(folder, key)
    out = _generate_tables_stubbed(tmp_path, monkeypatch, resume=True)[0]
    assert out['eos_dir'] == str(folder) and opts.table_value(MELT, str(folder)) == held
    process[MELT] = used
    with pytest.raises(RuntimeError, match=f'melt_heat = {held!r}, the run uses {used!r}'):
        _generate_tables_stubbed(tmp_path, monkeypatch, resume=True)


@pytest.mark.parametrize('held, now', [(None, 'twostate'), ('twostate', None)])
def test_the_report_of_kept_tables_names_another_melt_as_a_changed_setting(caplog, held, now):
    """Kept tables that differ from the present key only in the melt are reported."""
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        zmod._report_kept_ps_tables('folder', _key('paleos', now), lambda: _key('paleos', now))
        assert caplog.text == ''
        zmod._report_kept_ps_tables('folder', _key('paleos', held), lambda: _key('paleos', now))
    assert caplog.text.count('ignores the changed settings') == 1


def test_a_zalmoxis_without_the_option_reads_only_the_melt_of_the_files(
    tmp_path, monkeypatch, process
):
    """Without the Zalmoxis module ``'paleos'`` runs and ``'twostate'`` stops with the remedy."""
    both = opts.zalmoxis_module
    monkeypatch.setattr(opts, 'zalmoxis_module', lambda o: None if o is MELT else both(o))
    chosen = opts.select_table_options(_melt_config('paleos'), str(tmp_path))
    assert chosen['interior_struct.zalmoxis.melt_heat'] == 'paleos'
    assert opts.key_parts() == '_brg=debye893'
    with pytest.raises(
        RuntimeError, match='melt_overlay; update fwl-zalmoxis or set melt_heat'
    ):
        opts.select_table_options(_melt_config('twostate'), str(tmp_path))


@pytest.mark.parametrize(
    'eos',
    [
        'PALEOS:MgSiO3',
        'PALEOS-API:MgSiO3',
        'PALEOS:MgSiO3:0.9+PALEOS:H2O:0.1',
    ],
)
@pytest.mark.parametrize('module', ['zalmoxis', 'dummy'])
def test_a_unified_mantle_table_stops_a_run_with_the_calculated_melt(
    tmp_path, process, eos, module
):
    """The melting curve of the unified MgSiO3 table belongs to the PALEOS melt. The error names
    the field, its value and the table to use; with ``'paleos'`` the run goes on."""
    opts.select_table_options(_melt_config('paleos', eos=eos, module=module), str(tmp_path))
    with pytest.raises(RuntimeError) as found:
        opts.select_table_options(_melt_config(eos=eos, module=module), str(tmp_path))
    for part in (f'mantle_eos = {eos!r}', "melt_heat = 'twostate'", TWO_PHASE):
        assert part in str(found.value)
    # A resume keeps its melt, so only the mantle table can change.
    _seed_tables(tmp_path / 'data' / 'spider_eos', _key('debye893', 'twostate'))
    resumed = _melt_config('paleos', eos=eos, module=module, resume=True)
    with pytest.raises(RuntimeError) as kept:
        opts.select_table_options(resumed, str(tmp_path))
    assert str(found.value) == str(kept.value) + " or melt_heat = 'paleos'"


@pytest.mark.parametrize(
    'run',
    [
        {'eos': 'PALEOS-2phase:MgSiO3-highres'},
        {'eos': 'PALEOS-API-2phase:MgSiO3'},
        {'eos': 'PALEOS:H2O'},
        {'eos': 'WolfBower2018:MgSiO3', 'start': 'liquidus_super'},
        {'eos': 'PALEOS:MgSiO3', 'module': 'spider', 'energetics': 'spider'},
    ],
    ids=['highres', 'api', 'water', 'wolf_bower_start', 'spider_structure'],
)
def test_a_run_without_the_unified_mantle_table_takes_the_calculated_melt(
    tmp_path, process, run
):
    """The 2-phase pair, a mantle that uses this pair and a run that reads no PALEOS table go on."""
    chosen = opts.select_table_options(_melt_config(**run), str(tmp_path))
    assert process[MELT] == 'twostate'
    assert chosen['interior_struct.zalmoxis.melt_heat'] == 'twostate'


def test_a_resume_with_the_melt_of_the_files_keeps_its_unified_table(tmp_path, process):
    """A run on the unified table that was started without the calculated melt can resume, also
    when the config now asks for it."""
    _seed_tables(tmp_path / 'data' / 'spider_eos', _key('debye893', None))
    config = _melt_config('twostate', eos='PALEOS:MgSiO3', resume=True)
    chosen = opts.select_table_options(config, str(tmp_path))
    assert process[MELT] == 'paleos'
    assert chosen['interior_struct.zalmoxis.melt_heat'] == 'paleos'


def _anchor_error(monkeypatch, wanted, **solver):
    """The error of a P-T start at 150 GPa with a stand-in adiabat and ``wanted`` K of superheat."""
    _install_fake_solver_deps(monkeypatch, **solver)
    monkeypatch.setattr(
        zmod, 'resolve_2phase_mgsio3_paths', lambda *a, **k: ('solid.dat', 'liquid.dat')
    )
    zmod._clear_superliquidus_cache()
    with pytest.raises(InitialConditionError) as found:
        zmod.solve_superliquidus_adiabat(
            _AnchorCase()._cfg(delta_T_super=wanted), {'P_cmb': 1.5e11}
        )
    return str(found.value)


@pytest.mark.physics_invariant
def test_a_superheat_above_the_melt_table_stops_the_start(monkeypatch, process):
    """With the calculated melt a superheat of 3000 K is no lower superheat but an error
    with the file, the wanted and the possible superheat and the end of the table. The stand-in
    adiabat is valid up to 4800 K at the surface, 1100 K above the liquidus."""
    process[MELT] = 'twostate'
    message = _anchor_error(monkeypatch, 3000.0, ceiling_T=4800.0)
    for part in ('3000 K', '1100 K', '4800 K', '150 GPa', 'liquid.dat', 'melt_heat'):
        assert part in message
    # The end of the search window is another limit than the end of the table.
    window = _anchor_error(monkeypatch, 9000.0, ceiling_T=1e5)
    assert 'search window' in window and 'liquid.dat' not in window


@pytest.mark.physics_invariant
@pytest.mark.parametrize('melt, wanted', [('paleos', 3000.0), ('twostate', 1000.0)])
def test_the_start_is_the_same_for_a_superheat_within_the_table_or_the_melt_of_the_files(
    monkeypatch, process, melt, wanted
):
    """With ``'paleos'`` the start takes the largest superheat of the table and warns. With both
    melts a superheat within the table is reached."""
    process[MELT] = melt
    _install_fake_solver_deps(monkeypatch, ceiling_T=4800.0)
    zmod._clear_superliquidus_cache()
    config = _AnchorCase()._cfg(delta_T_super=wanted)
    found = zmod.solve_superliquidus_adiabat(config, {'P_cmb': 1.5e11})
    assert found['clamped'] is (melt == 'paleos')
    assert found['achieved_superheat'] == pytest.approx(min(wanted, 1100.0), abs=1.0)


@pytest.mark.physics_invariant
def test_each_melt_has_its_own_start_adiabat(monkeypatch, process):
    """A stored adiabat, or a stored failure, of the other melt is not used again."""
    _install_fake_solver_deps(monkeypatch, ceiling_T=4800.0)
    zmod._clear_superliquidus_cache()
    config = _AnchorCase()._cfg(delta_T_super=3000.0)
    for _ in range(2):
        process[MELT] = 'paleos'
        assert zmod.solve_superliquidus_adiabat(config, {'P_cmb': 1.5e11})['clamped'] is True
        process[MELT] = 'twostate'
        with pytest.raises(InitialConditionError, match='3000 K is not possible'):
            zmod.solve_superliquidus_adiabat(config, {'P_cmb': 1.5e11})
    keys = set()
    for process[BRG] in ('debye893', 'paleos'):
        for process[MELT] in MELTS:
            keys.add(zmod._superliq_cache_key(config, 1.5e11))
    assert len(keys) == 4


def _below(surface, deepest=2410.0, notch=np.inf):
    """Last valid melt entropy [J/kg/K] at a pressure [Pa] of a mantle down to 1 GPa: a line from
    ``surface`` to ``deepest``, and at most ``notch`` between 0.2 and 0.4 GPa."""

    def _last(P):
        P = np.asarray(P)
        line = surface + (deepest - surface) * (P - 1e5) / (1e9 - 1e5)
        return np.where((P > 2e8) & (P < 4e8), np.minimum(line, notch), line)

    return _last


@pytest.fixture
def start_on(tmp_path, monkeypatch):
    """Start with ``wanted`` K of superheat on the analytic P-S tables, whose key names the melt
    ``melt`` (None: no key), whose entropy axis ends at ``S_max`` and whose valid melt ends at
    ``last(P)``. ``ini_dsdr`` puts the deepest node ``deep`` J/kg/K above the surface."""

    def _start(wanted, last, *, melt='twostate', S_max=tables.S_MAX, deep=0.0):
        eos = tables._FakeEOS()
        eos.S_max = S_max
        eos.domain = SimpleNamespace(melt=SimpleNamespace(ends=lambda P: (0.0 * P, last(P))))
        monkeypatch.setattr(common, '_load_entropy_eos', lambda folder: eos)
        _seed_tables(tmp_path, _key('debye893', None if melt == 'paleos' else melt))
        if melt is None:
            (tmp_path / '.cache_info.txt').unlink()
        config = tables._config(wanted)
        row = {'P_cmb': 1.0e9, 'R_int': 6.0e6, 'R_core': 3.0e6}
        config.planet.ini_dsdr = -deep / (row['R_int'] - row['R_core'])
        return solve_superliquidus_entropy_from_tables(config, row, str(tmp_path))

    return _start


def _superheat(S, P_cmb=1.0):
    """Superheat [K] of the entropy ``S`` at ``P_cmb`` [GPa], where the analytic liquidus is
    closest."""
    return tables.A * S + tables.T0 - tables.L0 - (tables.L1 - tables.B) * P_cmb


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'last, extra, end',
    [
        (_below(2400.0), {}, 2400.0),
        (_below(2400.0), {'S_max': 1700.0}, 1700.0),
        (_below(2400.0), {'deep': 300.0}, 2110.0),
        (_below(2400.0), {'deep': 5.0}, 2400.0),
        (_below(2400.0, notch=2000.0), {}, 2000.0),
        (_below(2400.0, notch=2000.0), {'deep': 300.0}, 2000.0),
    ],
    ids=['surface', 'table', 'deepest_node', 'surface_with_ini_dsdr', 'notch', 'both'],
)
def test_a_superheat_above_the_entropy_table_stops_the_start(
    tmp_path, start_on, last, extra, end
):
    """The start must be a state of the melt at each depth: above the last valid entropy the
    tables hold filled cells of one temperature. The error names the superheat of the last valid
    start. Tables of the PALEOS melt, and static tables, which have no key, take the largest
    entropy of the table as before."""
    possible = _superheat(end)
    found = start_on(possible - 1.0, last, **extra)
    assert found['S_target'] == pytest.approx(end - 1.0 / tables.A, abs=1e-3)
    with pytest.raises(InitialConditionError) as error:
        start_on(possible + 200.0, last, **extra)
    T_surf = tables.A * end + tables.T0 + tables.B * 1e-4
    for part in (
        f'superheat of {possible + 200:.0f} K is not possible at P_cmb=1 GPa',
        f'the largest one is {possible:.0f} K',
        f'{tmp_path} holds no start above a surface temperature of {T_surf:.0f} K',
        'melt_heat',
    ):
        assert part in str(error.value)
    above = 0.0 if 'S_max' in extra else 200.0
    for melt in ('paleos', None):
        found = start_on(possible + 200.0, last, melt=melt, **extra)
        assert found['achieved_superheat'] == pytest.approx(possible + above, abs=1e-2)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('deep, by_ini_dsdr', [(0.0, False), (1000.0, True)])
def test_a_melt_that_ends_below_the_liquidus_gives_no_molten_start(start_on, deep, by_ini_dsdr):
    """When the last valid melt is colder than the liquidus at depth, no superheat is possible:
    the error says so and gives the distance to the liquidus, no negative superheat."""
    end = 2410.0 - deep if by_ini_dsdr else 1500.0
    with pytest.raises(InitialConditionError, match='no fully-molten|molten check fails') as e:
        start_on(100.0, _below(2400.0 if by_ini_dsdr else end), deep=deep)
    assert f'{-_superheat(end):.0f} K below the liquidus' in str(e.value)
    assert ('at the last valid melt entropy (2400.0 J/kg/K)' in str(e.value)) is by_ini_dsdr
    assert 'deepest-node' not in str(e.value)
    assert 'lower planet.delta_T_super' not in str(e.value)
    assert e.value.from_ini_dsdr is by_ini_dsdr
    assert e.value.margin == pytest.approx(_superheat(end), abs=1e-6)


OUTSIDE = 'Accepted structure has 2 mantle nodes outside the melt table liquid.dat'


@pytest.mark.physics_invariant
@pytest.mark.parametrize('solve', ['first', 'adiabat'])
@pytest.mark.parametrize(
    'wanted, refusal, energetics, error, compared',
    [
        (5000.0, OUTSIDE, 'aragog', InitialConditionError, True),
        (100.0, OUTSIDE, 'aragog', StructureInvariantError, True),
        (5000.0, 'Accepted structure breaks gravity', 'aragog', StructureInvariantError, False),
        (5000.0, OUTSIDE, 'boundary', StructureInvariantError, False),
    ],
    ids=['too_hot', 'possible', 'other_refusal', 'no_entropy_tables'],
)
def test_a_structure_outside_the_melt_names_an_unreachable_superheat(
    tmp_path, monkeypatch, start_on, solve, wanted, refusal, energetics, error, compared
):
    """The first structure takes an estimated P_cmb, so it can leave the melt table before the
    entropy of the start is solved. The run then stops with the wanted and the possible superheat
    when the P-S tables do not reach it. Any other refusal of a structure stays as it is.

    The row of the first solve can hold the P_cmb of the planet before an impact, here 0.5 GPa;
    the superheat is compared at the estimate for the planet of the config, 1 GPa. The second
    solve compares at the P_cmb that the first one gave the row, here also 0.5 GPa."""
    refused = StructureInvariantError(refusal)
    start_on(1.0, _below(2400.0))  # sets up the analytic tables
    results = [refused] if solve == 'first' else [(3.0e6, None), refused]
    monkeypatch.setattr(zmod, 'zalmoxis_solver', MagicMock(side_effect=results))
    folder = MagicMock(return_value={'eos_dir': str(tmp_path)})
    monkeypatch.setattr(zmod, 'generate_spider_tables', folder)
    adiabat = (lambda r, P: 4000.0, np.array([1e5, 1e9]), np.array([4000.0, 4000.0]))
    monkeypatch.setattr(wrapper, '_build_superliquidus_adiabat_tp', lambda *a: adiabat)
    monkeypatch.setattr(wrapper, 'get_nlevb', lambda config: 80)
    monkeypatch.setattr(
        structure_estimate,
        'resolve_P_cmb',
        lambda row, config: (row['P_cmb'], False) if row else (1.0e9, True),
    )
    config = tables._config(wanted, module='zalmoxis')
    config.interior_energetics.module = energetics
    config.interior_struct.eos_dir = None
    row = {'P_cmb': 0.5e9, 'R_int': 6.0e6, 'M_int': 6.0e24}
    with pytest.raises(error) as found:
        wrapper.determine_interior_radius_with_zalmoxis({}, config, None, row, str(tmp_path))
    assert folder.called is compared
    if error is InitialConditionError:
        assert found.value.__context__ is refused
        P_cmb = 1.0 if solve == 'first' else 0.5
        possible, at = f'{_superheat(2400.0, P_cmb):.0f} K', f'P_cmb={P_cmb:.0f} GPa'
        for part in ('5000 K', possible, at, str(tmp_path), 'delta_T_super'):
            assert part in str(found.value)
    else:
        assert found.value is refused


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'energetics, mantle, error',
    [
        ('spider', TWO_PHASE, InitialConditionError),
        ('aragog', 'WolfBower2018:MgSiO3', StructureInvariantError),
    ],
)
def test_a_refused_first_structure_needs_generated_tables_for_the_superheat_check(
    tmp_path, monkeypatch, start_on, energetics, mantle, error
):
    """SPIDER uses the generated P-S tables. A mantle outside PALEOS has no such tables."""
    start_on(1.0, _below(2400.0))
    refused = StructureInvariantError(OUTSIDE)
    monkeypatch.setattr(zmod, 'zalmoxis_solver', MagicMock(side_effect=refused))
    generate = MagicMock(return_value={'eos_dir': str(tmp_path)})
    monkeypatch.setattr(zmod, 'generate_spider_tables', generate)
    monkeypatch.setattr(wrapper, 'get_nlevb', lambda config: 80)
    monkeypatch.setattr(structure_estimate, 'resolve_P_cmb', lambda row, config: (1.0e9, True))
    config = tables._config(5000.0, module='zalmoxis')
    config.interior_energetics.module = energetics
    config.interior_struct.zalmoxis.mantle_eos = mantle
    config.interior_struct.eos_dir = None
    with pytest.raises(error) as found:
        wrapper.determine_interior_radius_with_zalmoxis({}, config, None, {}, str(tmp_path))
    if energetics == 'spider':
        generate.assert_called_once_with(config, str(tmp_path))
        assert found.value.__context__ is refused
        assert '5000 K' in str(found.value)
    else:
        generate.assert_not_called()
        assert found.value is refused


def test_a_refused_structure_of_another_start_stays_as_it_is(tmp_path, monkeypatch):
    """Only a ``liquidus_super`` start has a superheat to name."""
    refused = StructureInvariantError(OUTSIDE)
    monkeypatch.setattr(zmod, 'zalmoxis_solver', MagicMock(side_effect=refused))
    monkeypatch.setattr(zmod, 'generate_spider_tables', folder := MagicMock())
    monkeypatch.setattr(wrapper, 'get_nlevb', lambda config: 80)
    config = tables._config(5000.0, module='zalmoxis')
    config.planet.temperature_mode, config.interior_struct.eos_dir = 'adiabatic', None
    with pytest.raises(StructureInvariantError) as found:
        wrapper.determine_interior_radius_with_zalmoxis({}, config, None, {}, str(tmp_path))
    assert found.value is refused
    folder.assert_not_called()


def test_zalmoxis_names_the_melt_table_when_it_refuses_a_structure():
    """PROTEUS tells this refusal from the others by these words of the Zalmoxis error, which
    the tests above use."""
    if importlib.util.find_spec('zalmoxis.eos.melt_overlay') is None:
        pytest.skip('the installed Zalmoxis has no melt option')
    words = 'outside the melt table'
    assert words in inspect.getsource(importlib.import_module('zalmoxis.solver'))
    assert words in OUTSIDE


def test_a_resume_records_the_melt_that_it_keeps(tmp_path, process):
    """``init_coupler.toml`` of a resume names the melt of the tables of the run, so the next
    resume keeps it when the tables are gone."""
    p, record = _recorded_by_a_resume(tmp_path, _key('paleos', 'twostate'), TWO_PHASE)
    assert (record['brg_entropy'], record['melt_heat']) == ('paleos', 'twostate')
    assert opts.recorded_value(MELT, str(tmp_path)) == 'twostate' == process[MELT]
    assert p.config.interior_struct.zalmoxis.melt_heat == 'paleos'


@pytest.mark.parametrize('held, used', [('paleos', 'twostate'), ('twostate', 'paleos')])
def test_a_resume_on_tables_of_the_other_melt_stops(tmp_path, process, held, used):
    """Proteus.start stops a resume before the first interior step when the tables of the run
    hold another melt than the process uses."""
    folder = tmp_path / 'data' / 'spider_eos'
    _seed_tables(folder, _key('debye893', None if held == 'paleos' else held))
    same = _resume_after(tmp_path, lambda: process.update({MELT: held}), TWO_PHASE)
    assert same == (None, [str(folder)])
    raised, folders = _resume_after(tmp_path, lambda: process.update({MELT: used}), TWO_PHASE)
    assert 'must keep one MgSiO3 melt' in str(raised) and folders == []


@pytest.mark.parametrize('value', ['"two"', '"PALEOS"', '["twostate"]', 'true', 'nan', '1'])
def test_an_unknown_melt_in_the_run_record_stops_the_resume(tmp_path, process, value):
    """A resume without tables needs the melt of its record: any other value than the 2 melts
    stops it with the path of the record."""
    path = tmp_path / 'init_coupler.toml'
    path.write_text(f'interior_struct.zalmoxis.melt_heat = {value}')
    with pytest.raises(RuntimeError, match='zalmoxis.melt_heat is unknown') as found:
        opts.select_table_options(_melt_config(resume=True), str(tmp_path))
    assert str(path) in str(found.value) and process[MELT] == 'paleos'
