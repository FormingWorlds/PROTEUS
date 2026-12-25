"""Tests for the choice of the MgSiO3 melt of a run (``interior_struct.zalmoxis.melt_heat``).

``'paleos'`` reads the PALEOS liquid table as it is; ``'twostate'`` gives the melt a bounded heat
capacity. A run must never mix the 2 melts: the key of the P-S tables names the melt, a resume
keeps the one it was started with, and a superheat that this melt cannot reach stops the run.
The rules that hold for each table option are in ``test_table_options.py``.
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from types import SimpleNamespace

import attrs
import numpy as np
import pytest

from proteus.config import read_config
from proteus.config._struct import Zalmoxis
from proteus.interior_energetics import common
from proteus.interior_energetics.common import (
    InitialConditionError,
    solve_superliquidus_entropy_from_tables,
)
from proteus.interior_struct import table_options as opts
from proteus.interior_struct import zalmoxis as zmod
from proteus.interior_struct.table_options import BRG_ENTROPY as BRG
from proteus.interior_struct.table_options import MELT_HEAT as MELT
from tests.interior_energetics import test_liquidus_super_tables as tables
from tests.interior_struct.test_liquidus_super_ic import (
    TestSolveSuperliquidusAdiabat as _AnchorCase,
)
from tests.interior_struct.test_liquidus_super_ic import _install_fake_solver_deps
from tests.interior_struct.test_table_options import LOGGER, MAIN_GEN, MAIN_KEY, _config
from tests.interior_struct.test_zalmoxis import _generate_tables_stubbed, _seed_tables

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

MELTS = ('paleos', 'twostate')
TWO_PHASE = 'PALEOS-2phase:MgSiO3'


@pytest.fixture
def process(monkeypatch):
    """The values of both options in a fake Zalmoxis, by option."""
    values = {BRG: 'debye893', MELT: 'paleos'}

    def _module(option):
        def _set(value):
            values[option] = value

        names = {f'set_{option.name}': _set, f'get_{option.name}': lambda: values[option]}
        return SimpleNamespace(**names)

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


def _key(brg, melt):
    """Key of P-S tables; without the part of an option that is None."""
    parts = ''.join(f'_{k}={v}' for k, v in (('brg', brg), ('melt', melt)) if v)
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


@pytest.mark.parametrize('shared', [False, True])
def test_a_run_builds_its_own_tables_for_each_melt(tmp_path, monkeypatch, process, shared):
    """Case 14: stored tables of the other melt are never used. A new run builds its tables again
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
    ``'paleos'``, for each combination of the 2 options and for each value in the config."""
    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')
    brgs = ('debye893', 'paleos')

    @hypothesis.settings(max_examples=150, deadline=None)
    @hypothesis.given(
        tables=st.none()
        | st.tuples(st.sampled_from(brgs), st.sampled_from((None, 'twostate'))),
        record=st.none()
        | st.tuples(st.sampled_from((None, *brgs)), st.sampled_from((None, *MELTS))),
        config=st.tuples(st.sampled_from(brgs), st.sampled_from(MELTS)),
    )
    def _check(tables, record, config):
        folder = tmp_path_factory.mktemp('run')
        if tables:
            _seed_tables(folder / 'data' / 'spider_eos', _key(*tables))
        if record:
            _write_record(folder, brg_entropy=record[0], melt_heat=record[1])
        source = tables or record or (None, None)
        expected = [value or 'paleos' for value in source]
        chosen = opts.select_table_options(
            _melt_config(config[1], config[0], resume=True), str(folder)
        )
        assert list(chosen) == [f'interior_struct.zalmoxis.{o.name}' for o in (BRG, MELT)]
        assert list(chosen.values()) == expected == [process[BRG], process[MELT]]
        if tables:
            opts.check_tables(str(folder / 'data' / 'spider_eos'))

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


@pytest.mark.parametrize('later', [False, True], ids=['26.12.10', 'later'])
def test_tables_without_the_name_of_a_melt_hold_the_melt_of_the_files(tmp_path, later):
    """No release calculates the melt unless a run asks for it, and such a run names it."""
    generator = '_gen=27-6-1-aaaaaaaaaaaa' if later else MAIN_GEN
    _seed_tables(tmp_path, MAIN_KEY + '_brg=debye893' + generator)
    assert opts.table_value(MELT, str(tmp_path)) == 'paleos'
    assert opts.table_value(BRG, str(tmp_path)) == 'debye893'


@pytest.mark.parametrize('held, used', [('paleos', 'twostate'), ('twostate', 'paleos')])
def test_kept_tables_of_the_other_melt_stop_the_run(tmp_path, process, held, used):
    """Tables of the other melt stop the run, although their bridgmanite entropy agrees."""
    _seed_tables(tmp_path, _key('debye893', None if held == 'paleos' else held))
    process[MELT] = held
    opts.check_tables(str(tmp_path))
    process[MELT] = used
    with pytest.raises(RuntimeError, match=f'melt_heat = {held!r}, the run uses {used!r}'):
        opts.check_tables(str(tmp_path))
    assert opts.table_value(MELT, str(tmp_path)) == held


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
    """Case 15: with the calculated melt a superheat of 3000 K is no lower superheat but an error
    with the file, the wanted and the possible superheat and the end of the table. The stand-in
    adiabat is valid up to 4800 K at the surface, 1100 K above the liquidus."""
    process[MELT] = 'twostate'
    message = _anchor_error(monkeypatch, 3000.0, ceiling_T=4800.0)
    for part in ('3000 K', '1100 K', '4800 K', '150 GPa', 'liquid.dat', "'twostate'"):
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


class _MaskedEOS(tables._FakeEOS):
    """The analytic P-S tables with a melt that ends at 2400 J/kg/K at the surface and 0.01 J/kg/K
    higher for each 1 MPa below it."""

    domain = SimpleNamespace(
        melt=SimpleNamespace(ends=lambda P: (0.0 * P, 2400.0 + 1e-8 * np.asarray(P)))
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('limited_by', ['mask', 'table', 'table_without_masks'])
def test_a_superheat_above_the_entropy_table_stops_the_start(
    tmp_path, monkeypatch, process, limited_by
):
    """The start entropy must be a state of the melt at the surface: above the last valid entropy
    of the table at 1 bar the tables hold filled cells of one temperature. The same holds above
    the end of the table, also for a table set without validity masks. The error names the
    superheat at the last valid entropy."""
    monkeypatch.setattr(common, '_load_entropy_eos', lambda folder: _MaskedEOS())
    end = 2400.0 if limited_by == 'mask' else 1700.0
    monkeypatch.setattr(_MaskedEOS, 'S_max', tables.S_MAX if limited_by == 'mask' else end)
    if limited_by == 'table_without_masks':
        monkeypatch.setattr(_MaskedEOS, 'domain', None)
    possible = tables.A * end + tables.T0 - tables.L0 - (tables.L1 - tables.B) * 1.0
    row = {'P_cmb': 1.0e9}

    def _start(wanted):
        return solve_superliquidus_entropy_from_tables(
            tables._config(wanted), row, str(tmp_path)
        )

    process[MELT] = 'twostate'
    assert _start(possible - 1.0)['S_target'] == pytest.approx(end - 1.0 / tables.A, abs=1e-3)
    with pytest.raises(InitialConditionError) as found:
        _start(possible + 200.0)
    for part in (f'{possible + 200:.0f} K', f'{possible:.0f} K', str(tmp_path), "'twostate'"):
        assert part in str(found.value)
    process[MELT] = 'paleos'
    above = 200.0 if limited_by == 'mask' else 0.0
    found = _start(possible + 200.0)
    assert found['achieved_superheat'] == pytest.approx(possible + above, abs=1e-2)


def test_a_resume_records_the_melt_that_it_keeps(tmp_path, process):
    """``select_table_options`` gives the record of a resume the melt of the run, by the path of
    the config field, so the next resume keeps it when the tables are gone."""
    folder = tmp_path / 'data' / 'spider_eos'
    _seed_tables(folder, _key('paleos', 'twostate'))
    kept = opts.select_table_options(_melt_config('paleos', resume=True), str(tmp_path))
    (folder / '.cache_info.txt').unlink()
    _write_record(tmp_path, **{path.rpartition('.')[2]: v for path, v in kept.items()})
    written = read_config(Path(tmp_path) / 'init_coupler.toml')['interior_struct']['zalmoxis']
    assert written == {'brg_entropy': 'paleos', 'melt_heat': 'twostate'}
    assert opts.recorded_value(MELT, str(tmp_path)) == 'twostate'
