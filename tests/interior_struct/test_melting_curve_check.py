"""Tests for the check that a run reads one melting curve of the mantle
(interior_struct/melting_curve_check.py).

The structure, the melt model, the rheology and the P-S tables get the curve on separate ways. With
the ``'equilibrium'`` curve each of them must give it, and a run in which one of them gives the
published liquidus must stop.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import proteus
from proteus.config import read_config_object
from proteus.interior_energetics import adiabat, aragog, common, rheology_prf
from proteus.interior_struct import melting_curve_check, table_options
from proteus.interior_struct import zalmoxis as zmod
from proteus.interior_struct.melting_curve_check import check_melting_curve
from proteus.interior_struct.table_options import MANTLE_MELTING_CURVE as CURVE
from tests import test_proteus as harness
from tests.interior_struct.test_zalmoxis import _generate_tables_stubbed, _seed_tables

curves = pytest.importorskip('zalmoxis.melting_curves')

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

TWO_PHASE = 'PALEOS-2phase:MgSiO3'
FOLDER = 'tables'


def _config():
    """The example config on the 2-phase PALEOS tables with the curve of this process and a
    solidus at 0.8 of it."""
    config = read_config_object(Path(__file__).parents[2] / 'input' / 'all_options.toml')
    config.interior_struct.zalmoxis.mantle_eos = TWO_PHASE
    config.interior_struct.zalmoxis.mushy_zone_factor = 0.8
    config.interior_struct.zalmoxis.mantle_melting_curve = table_options.selected_value(CURVE)
    return config


def _tables(liquidus, P=np.linspace(1e5, 3.5e11, 1350)):
    """P-S tables at the pressures ``P`` [Pa] in which the entropy is the temperature, with this
    liquidus and a solidus at 0.8 of it [K]."""
    return SimpleNamespace(
        domain=SimpleNamespace(melt=SimpleNamespace(P=P)),
        liquidus_entropy=liquidus,
        solidus_entropy=lambda P: 0.8 * liquidus(P),
        temperature=lambda P, S: S,
    )


@pytest.fixture
def equilibrium(monkeypatch):
    """The equilibrium curve in this process and in the tables of the run; ``held`` changes
    these tables. Skip with a Zalmoxis that has no such curve."""
    pytest.importorskip('zalmoxis.eos.mantle_melting_curve')
    values = {**table_options.EQUILIBRIUM_NEEDS, CURVE.name: 'equilibrium'}
    for option in table_options.OPTIONS:
        table_options.use_value(option, values[option.name])
    held = {'tables': _tables(curves.equilibrium_liquidus)}
    monkeypatch.setattr(common, '_load_entropy_eos', lambda folder: held['tables'])
    return held


@pytest.mark.physics_invariant
def test_every_module_reads_the_equilibrium_curve(equilibrium, caplog):
    """The check passes on the real modules with a config from a file, and the log names what it
    compared. A resumed run keeps its tables when ``mushy_zone_factor`` changes, so tables with
    the solidus of another factor pass too."""
    config = _config()
    with caplog.at_level('INFO', logger='fwl.proteus.interior_struct.melting_curve_check'):
        check_melting_curve(config, FOLDER)
        check_melting_curve(config)
        config.interior_struct.zalmoxis.mushy_zone_factor = 0.75
        check_melting_curve(config, FOLDER)
    assert caplog.text.count('follow the equilibrium melting curve') == 3
    assert caplog.text.count('and the P-S tables follow') == 2


@pytest.mark.physics_invariant
def test_the_check_tells_the_curves_apart(equilibrium):
    """At 4 of its pressures the 2 curves differ by more than 2 times the tolerance for tables."""
    P = melting_curve_check.PRESSURES
    apart = np.abs(curves.equilibrium_liquidus(P) - curves.paleos_liquidus(P))
    assert P.min() < 21.6e9 and P.max() > 100e9 and P.size == 4
    assert apart.min() > 2 * melting_curve_check.TABLE_TOLERANCE


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'liquidus',
    ['paleos_liquidus', 'equilibrium_liquidus'],
    ids=['both published', 'published solidus'],
)
@pytest.mark.parametrize(
    'module, reader, named',
    [
        (zmod, 'load_zalmoxis_solidus_liquidus_functions', 'structure'),
        (adiabat, 'load_melting_curves', 'melt model'),
    ],
)
def test_a_module_with_the_published_liquidus_stops_the_run(
    equilibrium, monkeypatch, module, reader, named, liquidus
):
    """One reader with the published liquidus, or with a solidus from it, ends the run with its
    name, a pressure and the 2 temperatures."""
    pair = (lambda P: 0.8 * curves.paleos_liquidus(P)), getattr(curves, liquidus)
    monkeypatch.setattr(module, reader, lambda *args: pair)
    with pytest.raises(RuntimeError, match=rf'{named}.* GPa: \S+ K, not \S+ K') as found:
        check_melting_curve(_config(), FOLDER)
    assert "mantle_melting_curve = 'equilibrium'" in str(found.value)


@pytest.mark.physics_invariant
def test_a_table_or_the_rheology_with_the_published_liquidus_stops_the_run(
    equilibrium, monkeypatch
):
    """The tables can hold the other curve under the name of this one, and the crystals of the
    rheology must melt on the curve of the interior."""
    good, equilibrium['tables'] = equilibrium['tables'], _tables(curves.paleos_liquidus)
    with pytest.raises(RuntimeError, match=FOLDER):
        check_melting_curve(_config(), FOLDER)
    equilibrium['tables'] = good
    monkeypatch.setattr(rheology_prf, 'liquidus_temperature', curves.paleos_liquidus)
    with pytest.raises(RuntimeError, match='rheology.* GPa'):
        check_melting_curve(_config(), FOLDER)


@pytest.mark.parametrize('answer', [None, 'nan'])
def test_a_reader_without_a_curve_stops_the_run(equilibrium, monkeypatch, answer):
    """The structure loader gives None when it cannot load a curve, and its callers then take
    another one. None and NaN both fail."""
    nan = lambda P: np.full_like(np.asarray(P, float), np.nan)  # noqa: E731
    value = None if answer is None else (nan, nan)
    monkeypatch.setattr(zmod, 'load_zalmoxis_solidus_liquidus_functions', lambda *a: value)
    with pytest.raises(RuntimeError, match='structure') as message:
        check_melting_curve(_config(), FOLDER)
    assert ('nan K' in str(message.value)) is (answer == 'nan')


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'error, stops',
    [
        (lambda P: 0.005, False),
        (lambda P: 0.02, True),
        (lambda P: np.where(np.abs(P - 21.64e9) < 0.5e9, 1.0, 0.0), True),
        (lambda P: np.where(np.abs(P - 150e9) < 1.5e9, 1.0, 0.0), True),
        (lambda P: np.where(np.isclose(P, 60e9), np.nan, 0.0), True),
    ],
    ids=['0.005 K', '0.02 K', 'at 21.64 GPa', 'at 150 GPa', 'NaN at 60 GPa'],
)
def test_a_small_or_local_error_of_a_module_stops_the_run(
    equilibrium, monkeypatch, error, stops
):
    """0.02 K everywhere, 1 K at a joint of the curve or 1 pressure without a value is enough, and
    the message has the digits that show the difference."""
    liquidus = lambda P: curves.equilibrium_liquidus(P) + error(P)  # noqa: E731
    pair = (lambda P: 0.8 * curves.equilibrium_liquidus(P)), liquidus
    monkeypatch.setattr(adiabat, 'load_melting_curves', lambda config: pair)
    if not stops:
        return check_melting_curve(_config(), FOLDER)
    with pytest.raises(RuntimeError, match='melt model') as message:
        check_melting_curve(_config(), FOLDER)
    found, wanted = re.search(r': (\S+) K, not (\S+) K', str(message.value)).groups()
    assert found != wanted


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'offset, stops', [(4.9, False), (5.0, False), (-5.0, False), (5.1, True), (-5.1, True)]
)
def test_tables_more_than_5_K_off_stop_the_run(equilibrium, offset, stops):
    """The liquidus of the P-S tables must repeat the curve within 5 K."""
    equilibrium['tables'] = _tables(lambda P: curves.equilibrium_liquidus(P) + offset)
    if not stops:
        return check_melting_curve(_config(), FOLDER)
    with pytest.raises(RuntimeError, match=f'liquidus.*{FOLDER}') as message:
        check_melting_curve(_config(), FOLDER)
    found, wanted = re.search(r': (\S+) K, not (\S+) K', str(message.value)).groups()
    assert float(found) - float(wanted) == pytest.approx(offset, abs=0.002)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('row', [0, 95, 1349], ids=['1 bar', '24.6 GPa', '350 GPa'])
def test_one_wrong_row_of_the_tables_stops_the_run(equilibrium, row):
    """The check reads the liquidus at each pressure of the tables, also at the first and last."""
    P = np.linspace(1e5, 3.5e11, 1350)
    T = curves.equilibrium_liquidus(P)
    T[row] += 6.0
    equilibrium['tables'] = _tables(lambda at: np.interp(at, P, T), P)
    with pytest.raises(RuntimeError, match='liquidus of the tables') as message:
        check_melting_curve(_config(), FOLDER)
    assert f'at {P[row] / 1e9:.1f} GPa' in str(message.value)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('n_P, P_max', [(100, 3.5e11), (1350, 7.7e12)])
def test_coarse_tables_on_the_curve_pass(equilibrium, n_P, P_max):
    """100 pressures at 1 Earth mass and 1350 at 50 Earth masses: between its pressures a table is
    more than 5 K off by the interpolation alone, but at its pressures it has the curve. Tables
    that are 5.1 K off at their pressures stop the run."""
    P = np.linspace(1e5, P_max, n_P)
    linear = lambda at: np.interp(at, P, curves.equilibrium_liquidus(P))  # noqa: E731
    assert (
        abs(linear(5e9) - curves.equilibrium_liquidus(5e9))
        > melting_curve_check.TABLE_TOLERANCE
    )
    equilibrium['tables'] = _tables(linear, P)
    check_melting_curve(_config(), FOLDER)
    equilibrium['tables'] = _tables(lambda at: linear(at) + 5.1, P)
    with pytest.raises(RuntimeError, match='liquidus of the tables'):
        check_melting_curve(_config(), FOLDER)


def test_a_run_with_the_default_curve_is_not_checked(monkeypatch):
    """With ``'paleos'`` the check reads no module and no table, so such a run is unchanged."""
    untouched = MagicMock(side_effect=AssertionError)
    monkeypatch.setattr(zmod, 'load_zalmoxis_solidus_liquidus_functions', untouched)
    monkeypatch.setattr(common, '_load_entropy_eos', untouched)
    assert table_options.selected_value(CURVE) == 'paleos'
    check_melting_curve(_config(), FOLDER)
    untouched.assert_not_called()


@pytest.mark.parametrize('asked, held', [('equilibrium', 'paleos'), ('paleos', 'equilibrium')])
def test_a_process_with_another_curve_than_the_config_stops(monkeypatch, asked, held):
    """The error names the curve of the config and the one that the process reads."""
    monkeypatch.setattr(melting_curve_check, 'selected_value', lambda option: held)
    config = _config()
    config.interior_struct.zalmoxis.mantle_melting_curve = asked
    with pytest.raises(RuntimeError, match=f'mantle_melting_curve = {asked!r}') as message:
        check_melting_curve(config)
    assert f'Zalmoxis has {held!r}' in str(message.value)


@pytest.mark.parametrize('shared', [False, True])
def test_a_refused_build_changes_no_stored_table(tmp_path, monkeypatch, shared):
    """A new set is checked before it replaces the tables of the run or enters the shared folder."""
    root = tmp_path / ('store' if shared else 'run')
    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    if shared:
        monkeypatch.setenv('PROTEUS_PS_CACHE_DIR', str(root))
    _generate_tables_stubbed(tmp_path, monkeypatch, resume=False)
    before = {path: path.read_bytes() for path in root.rglob('*') if path.is_file()}
    checked = MagicMock(side_effect=RuntimeError('another curve'))
    monkeypatch.setattr(zmod, 'check_melting_curve', checked)
    with pytest.raises(RuntimeError, match='another curve'):
        _generate_tables_stubbed(tmp_path, monkeypatch, resume=False, mass_tot=2.0)
    assert len(before) > 10 and checked.call_count == 1
    assert before == {path: path.read_bytes() for path in root.rglob('*') if path.is_file()}


@pytest.mark.parametrize('resume', [False, True])
def test_the_tables_of_a_run_are_checked_when_it_takes_them(tmp_path, monkeypatch, resume):
    """New, stored and kept tables all pass through the check, new ones in the folder of the build,
    so an impact and a changed composition are covered too."""
    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    checked = MagicMock()
    monkeypatch.setattr(zmod, 'check_melting_curve', checked)
    folder = tmp_path / 'run' / 'data' / 'spider_eos'
    for _ in range(2):  # built at the first call, stored at the second
        _generate_tables_stubbed(tmp_path, monkeypatch, resume=resume)
    build, *stored = (Path(call.args[1]) for call in checked.call_args_list)
    assert stored == [folder] * 2 and build.parent.parent == folder.parent != build.parent
    checked.side_effect = RuntimeError('another curve')
    with pytest.raises(RuntimeError, match='another curve'):
        _generate_tables_stubbed(tmp_path, monkeypatch, resume=resume)


def test_a_new_run_is_checked_before_its_first_step(tmp_path):
    """A new run checks its modules after the choice of its options and before the start
    structure, which reads the curve; a refusal stops it there."""
    p = harness._make_main_loop_proteus(tmp_path, plot_mod=None, write_mod=1, dt_write_rel=0.0)
    options, structure = MagicMock(), MagicMock()

    def _check(config):
        assert config is p.config and options.called and not structure.called
        raise RuntimeError('another curve')

    with pytest.raises(RuntimeError, match='another curve'):
        harness._run_main_loop_capturing_plots(
            p,
            patch.object(table_options, 'select_table_options', options),
            patch('proteus.interior_energetics.wrapper.solve_structure', structure),
            patch.object(melting_curve_check, 'check_melting_curve', _check),
            stop_at_loop=4,
        )
    structure.assert_not_called()


@pytest.mark.parametrize('tables', ['complete', 'without a mask', None])
def test_a_resume_is_checked_before_its_first_step(tmp_path, monkeypatch, tables):
    """A resumed run checks its modules and its restored tables, also when it has no tables, and
    a refusal stops it before the interior step. The check at the restore leaves an incomplete set
    out, because a run that needs its tables builds such a set again."""
    folder = tmp_path / 'data' / 'spider_eos'
    if tables:
        _seed_tables(folder, 'P_max=3.500000e+11_brg=paleos_gen=27-1-2-aaaaaaaaaaaa')
    if tables == 'without a mask':
        (folder / 'valid_mask_melt.dat').unlink()
    p, _ = harness._resumable_run_with_buoyancy(tmp_path, 'mixture')
    p.config.interior_struct.module = 'zalmoxis'
    p.config.interior_struct.zalmoxis.mantle_eos = TWO_PHASE
    steps = []
    with patch.object(
        melting_curve_check, 'check_melting_curve', side_effect=RuntimeError('another curve')
    ) as check:
        raised = harness._resume_through_first_interior_step(
            p,
            lambda *a, **k: steps.append(1),
            patch.object(type(p), '_resync_zalmoxis_mesh'),
        )
    assert isinstance(raised, RuntimeError) and 'another curve' in str(raised) and steps == []
    assert check.call_args.args == (p.config, str(folder) if tables == 'complete' else None)


@pytest.mark.physics_invariant
def test_the_files_of_aragog_follow_the_curve(equilibrium, tmp_path):
    """The P-T files of Aragog hold the curve and 0.8 of it."""
    P = np.array([5e9, 25e9, 60e9, 135e9])
    files = aragog._write_paleos_melting_curves(tmp_path, _config())
    for path, factor in zip(files, (0.8, 1.0)):
        table = np.loadtxt(path)
        read = np.interp(P, table[:, 0], table[:, 1])
        np.testing.assert_allclose(read, factor * curves.equilibrium_liquidus(P), atol=0.5)
        assert np.abs(read - factor * curves.paleos_liquidus(P)).max() > 100.0


def test_no_module_imports_one_curve_by_its_function():
    """A module that imports ``paleos_liquidus`` keeps it when the run selects the other curve.
    Only the check itself and the dummy structure, which a run with the other curve cannot have,
    may name a curve; every other module asks for the one of the run."""
    fixed = {'paleos_liquidus', 'equilibrium_liquidus'}
    root, found = Path(proteus.__file__).parent, {}
    sources = list(root.rglob('*.py'))
    assert len(sources) > 100
    for path in sources:
        tree = ast.parse(path.read_text())
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                names |= {alias.name for alias in node.names}
        if used := names & fixed:
            found[path.relative_to(root).as_posix()] = used
    assert found == {
        'interior_struct/melting_curve_check.py': {'equilibrium_liquidus'},
        'interior_struct/dummy.py': {'paleos_liquidus'},
    }
