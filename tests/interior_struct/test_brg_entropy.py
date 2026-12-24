"""Tests for the choice of the bridgmanite entropy of a run (interior_struct/brg_entropy.py).

A new run takes ``interior_struct.zalmoxis.brg_entropy``. A resumed run keeps the entropy it was
started with, because the entropies in its snapshots match only the tables of that option.
"""

from __future__ import annotations

import importlib.util
import logging
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import attrs
import numpy as np
import pytest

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
    pytest.importorskip('zalmoxis.eos.paleos_overlay')
    # A new instance of the module holds the default, also after a run in this process.
    spec = importlib.util.find_spec('zalmoxis.eos.paleos_overlay')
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
    'module, eos, energetics',
    [
        ('spider', 'PALEOS:MgSiO3', 'spider'),
        ('zalmoxis', 'WolfBower2018:MgSiO3', 'aragog'),
        ('dummy', 'PALEOS:MgSiO3', 'dummy'),
    ],
    ids=['spider_structure', 'other_mantle_eos', 'dummy_modules'],
)
def test_a_run_without_paleos_tables_takes_the_config_option(
    tmp_path, overlay, monkeypatch, module, eos, energetics, resume
):
    """A run that makes no PALEOS P-S tables still sets the config option, so that nothing is
    left of an earlier run of the process, and it runs with a Zalmoxis without the option."""
    overlay.set_brg_entropy('debye893')
    config = _config('paleos', module=module, eos=eos, energetics=energetics, resume=resume)
    assert brg.select_brg_entropy(config, str(tmp_path)) == 'paleos'
    assert brg.selected_brg_entropy() == 'paleos'
    monkeypatch.setattr(brg, 'paleos_overlay', lambda: None)
    config = _config(module=module, eos=eos, energetics=energetics, resume=resume)
    assert brg.select_brg_entropy(config, str(tmp_path)) == 'debye893'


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
def test_resume_without_tables_reads_the_run_record(tmp_path, overlay, line, expected):
    """A resumed run without P-S tables (dummy energetics) follows ``init_coupler.toml``; no
    record or one without the field means the PALEOS entropy."""
    if line is not None:
        _write_record(tmp_path, line)
    assert brg.recorded_brg_entropy(str(tmp_path)) == expected
    config = _config('debye893', resume=True, module='dummy')
    assert (
        brg.select_brg_entropy(config, str(tmp_path)) == expected == overlay.get_brg_entropy()
    )


def test_a_broken_run_record_stops_the_resume(tmp_path, overlay):
    """A record that does not parse gives no entropy: the resume stops and names the file."""
    _write_record(tmp_path, 'brg_entropy = [')
    config = _config('debye893', resume=True, module='dummy')
    with pytest.raises(RuntimeError, match='init_coupler.toml does not parse'):
        brg.select_brg_entropy(config, str(tmp_path))
    assert overlay.calls == []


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
    """A resumed run with tables of the shift needs a Zalmoxis with the option; the message
    does not offer ``paleos``, because the run keeps the entropy of its tables. For a new run
    it does."""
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
    monkeypatch.setattr(zmod, 'paleos_overlay', lambda: None)
    names.append(identity())
    assert len(set(names)) == 3 and all('-' in name for name in names)


@pytest.mark.parametrize('same_generator', [True, False])
@pytest.mark.parametrize('option', ['debye893', 'paleos'])
def test_new_tables_after_an_impact_keep_the_option_and_name_a_new_generator(
    tmp_path, monkeypatch, caplog, same_generator, option
):
    """Tables rebuilt for a new planet mass carry the option of the process; when their
    generator is another one, a warning says that the solidus can change."""
    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    monkeypatch.setattr(zmod, 'selected_brg_entropy', lambda: option)
    _, _, _, key = _generate_tables_stubbed(tmp_path, monkeypatch, resume=True, run=False)
    old = key if same_generator else key.partition('_gen=')[0] + MAIN_GEN
    run_eos = tmp_path / 'run' / 'data' / 'spider_eos'
    _seed_tables(run_eos, old)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        _, bounds, _, new_key = _generate_tables_stubbed(
            tmp_path, monkeypatch, resume=True, mass_tot=1.2
        )
    bounds.assert_called_once()
    assert (run_eos / '.cache_info.txt').read_text() == new_key
    assert ('_brg=debye893' in new_key) is (option == 'debye893')
    assert ('another table generator' in caplog.text) is not same_generator


@pytest.mark.physics_invariant
def test_kept_tables_of_the_other_entropy_stop_the_run(tmp_path, monkeypatch, overlay):
    """A resumed run whose kept tables hold another entropy than the process uses stops: the
    structure and the energetics would read 2 entropies in 1 run."""
    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    _, _, _, key = _generate_tables_stubbed(tmp_path, monkeypatch, resume=True, run=False)
    _seed_tables(tmp_path / 'run' / 'data' / 'spider_eos', key)
    out, *_ = _generate_tables_stubbed(tmp_path, monkeypatch, resume=True)
    assert out['eos_dir'] == str(tmp_path / 'run' / 'data' / 'spider_eos')
    overlay.set_brg_entropy('paleos')
    with pytest.raises(
        RuntimeError, match="hold brg_entropy = 'debye893', the run uses 'paleos'"
    ):
        _generate_tables_stubbed(tmp_path, monkeypatch, resume=True)


def _write_table(path, phases):
    """Write a synthetic PALEOS table on 12 nodes, with the entropies of PALEOS v2 at 4 of them."""
    entropy = np.array(
        [[1930.3, 2700.0, 2900.0], [1527.3, 2280.0, 2480.0], [1380.0, 2136.6, 2360.0], [1300.0, 2040.0, 2205.9]]
    )  # fmt: skip
    lines = [
        '# P [Pa], T [K], rho [kg/m3], u [J/kg], s, cp, cv [J/kg/K], alpha [1/K], nabla_ad, phase'
    ]
    for log_p, row, phase in zip((9.5, 10.5, 11.0, 11.3), entropy, phases):
        for log_t, s in zip((3.0, 3.3, 3.4), row):
            state = (10**log_p, 10**log_t, 4500.0, 1.0e6, s, 1100.0, 1050.0, 2.0e-5, 0.2, phase)
            lines.append(' '.join(map(str, state)))
    path.write_text('\n'.join(lines) + '\n')


@pytest.mark.physics_invariant
def test_the_accretion_state_follows_the_option(tmp_path, monkeypatch):
    """The initial adiabat gets a higher heat capacity and a smaller adiabatic gradient with the
    shift, by one factor (nabla_ad = alpha P / (rho cp)); pyroxene, iron and ``paleos`` keep the
    values of the files."""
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
        _write_table(tmp_path / 'paleos_iron.dat', 4 * ['solid-epsilon'])

    found = {}
    for option in ('paleos', 'debye893'):
        monkeypatch.setattr(overlay, '_selected', option)
        with patch('zalmoxis.energetics.initial_thermal_state', return_value=thermal) as state:
            _run_gate_solver(
                tmp_path, monkeypatch, 'PALEOS:MgSiO3', None, None, config_edit=_accretion
            )
        call = state.call_args.kwargs
        points = [(10**9.5, 1000.0), (10**10.5, 1000.0), (10**11.3, 10**3.4)]
        points += [(10**10.5, 10**3.3), (10**10.75, 10**3.15)]
        names = ('nabla_ad_func', 'cp_silicate_func', 'cp_iron_func')
        found[option] = np.array([[call[name](p, t) for p, t in points] for name in names])
    np.testing.assert_allclose(found['paleos'], [5 * [0.2], 5 * [1100.0], 5 * [1100.0]])
    gradient, heat, iron = found['debye893'] / found['paleos']
    np.testing.assert_allclose((gradient * heat)[:4], 1.0, rtol=1e-12)
    # The shift depends on temperature only: linear in log T between 2 nodes.
    for value in (gradient, heat):
        assert value[4] == pytest.approx((value[1] + value[3]) / 2, rel=1e-9)
        assert abs(value[1] / value[3] - 1) > 1e-3
    np.testing.assert_allclose(iron, 1.0, rtol=1e-12)
    assert heat[0] == pytest.approx(1.0, rel=1e-12)
    assert 1.005 < heat[1] < 1.02 and 1.0005 < heat[2] < heat[1]


def _record_order(p, order):
    """Patch the choice of the entropy and the table check of ``p`` to add their names to ``order``."""

    def _select(config, output_dir):
        order.append(('select', output_dir))
        return 'paleos'

    p._require_paleos_tables = MagicMock(side_effect=lambda: order.append('require'))
    return patch('proteus.interior_struct.brg_entropy.select_brg_entropy', _select)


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
        'proteus.proteus.archive.extract_latest', side_effect=lambda d: order.append('unpack')
    )
    harness._resume_with_patches(p, harness._make_hf_df(), _record_order(p, order), unpack)
    assert order == ['unpack', ('select', str(tmp_path)), 'require']


@pytest.mark.physics_invariant
@pytest.mark.parametrize('local', [None, MAIN_KEY + MAIN_GEN], ids=['no_marker', 'file_key'])
def test_a_resume_on_tables_of_the_other_entropy_stops(tmp_path, overlay, local):
    """The resume reads the table folder of the run. When this folder names another entropy
    than the one that the run chose (here from a shared folder), it stops before a solve."""
    p, _ = harness._resumable_run_with_buoyancy(tmp_path, 'mixture')
    folder = tmp_path / 'data' / 'spider_eos'
    folder.mkdir(parents=True, exist_ok=True)
    if local is not None:
        (folder / '.cache_info.txt').write_text(local)
    struct = p.config.interior_struct
    struct.module, struct.zalmoxis.mantle_eos = 'zalmoxis', 'PALEOS:MgSiO3'

    def _choose(entropy):
        def _select(config, output_dir):
            overlay.set_brg_entropy(entropy)
            return entropy

        return patch('proteus.interior_struct.brg_entropy.select_brg_entropy', _select)

    def _refused(entropy):
        with _choose(entropy):
            found = harness._resume_through_first_interior_step(p, lambda *a, **k: None)
        return isinstance(found, RuntimeError) and 'must read one entropy' in str(found)

    assert _refused('debye893')
    assert not _refused('paleos')
    # The static tables of another mantle EOS lie in the same folder, without a key.
    struct.zalmoxis.mantle_eos = 'WolfBower2018:MgSiO3'
    assert not _refused('debye893')


def test_a_resume_records_the_entropy_that_it_keeps(tmp_path):
    """``init_coupler.toml`` of a resume names the entropy of the run, not the one of the
    config, so the next resume without P-S tables keeps it too."""
    p, _ = harness._resumable_run_with_buoyancy(tmp_path, 'mixture')
    p.config.write.side_effect = lambda path, overrides=None: Path(path).write_text(
        str(overrides['interior_struct.zalmoxis.brg_entropy'])
    )
    with _record_order(p, []):
        assert harness._resume_through_first_interior_step(p, lambda *a, **k: None) is None
    assert (tmp_path / 'init_coupler.toml').read_text() == 'paleos'
