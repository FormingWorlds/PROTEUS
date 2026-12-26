"""Tests for the melting curve of the mantle (``interior_struct.zalmoxis.mantle_melting_curve``).

``'paleos'`` is the published liquidus of Belonoshko et al. (2005) and Fei et al. (2021);
``'equilibrium'`` is the curve on which the solid and the melt of the tables have equal Gibbs
energies. The second belongs to one solid and one melt, so a run must have both, and a run must
never change its curve. The rules that hold for each table option are in ``test_table_options.py``,
the check of the modules that read the curve is in ``test_melting_curve_check.py``.
"""

from __future__ import annotations

import importlib.util
import itertools
import logging
from types import SimpleNamespace
from unittest.mock import patch

import attrs
import pytest

from proteus.config import read_config_object
from proteus.config._struct import Zalmoxis
from proteus.interior_struct import table_options as opts
from proteus.interior_struct.table_options import BRG_ENTROPY as BRG
from proteus.interior_struct.table_options import LIQUIDUS_CURVE as LIQ
from proteus.interior_struct.table_options import MELT_HEAT as MELT
from tests import test_proteus as harness
from tests.interior_struct.test_table_options import LOGGER, MAIN_GEN, MAIN_KEY, _config
from tests.interior_struct.test_zalmoxis import _seed_tables

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

CURVES = ('paleos', 'equilibrium')
TWO_PHASE = 'PALEOS-2phase:MgSiO3'
NEEDS = {'melt_heat': 'twostate', 'brg_entropy': 'debye893', 'liquidus_curve': 'exact'}


@pytest.fixture
def process(monkeypatch):
    """The value of each option in a fake Zalmoxis, by option; the liquidus form is separate."""
    values = {BRG: 'debye893', MELT: 'paleos', opts.MANTLE_MELTING_CURVE: 'paleos'}

    def _module(option):
        names = {
            f'set_{option.name}': lambda value: values.update({option: value}),
            f'get_{option.name}': lambda: values[option],
        }
        return SimpleNamespace(**names)

    monkeypatch.setitem(opts._generator_values, LIQ, 'flat')
    monkeypatch.setattr(opts, 'zalmoxis_module', _module)
    return values


def _curve_config(curve='equilibrium', *, resume=False, eos=TWO_PHASE, **fields):
    """Config of a run with ``curve`` and all that it needs, except for the given ``fields``."""
    config = _config(resume=resume, eos=eos, module=fields.pop('module', 'zalmoxis'))
    for name, value in {'mantle_melting_curve': curve, **NEEDS, **fields}.items():
        setattr(config.interior_struct.zalmoxis, name, value)
    return config


def _key(curve):
    """Key of the tables of a run with ``curve``; None leaves the part of the curve out."""
    part = f'_curve={curve}' if curve else ''
    return f'{MAIN_KEY}_liq=exact_brg=debye893_melt=twostate{part}{MAIN_GEN}'


def test_the_config_field_takes_the_2_curves_only():
    """The default is ``'paleos'``. Any other string, number, bool, list or None raises."""
    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')
    assert Zalmoxis().mantle_melting_curve == 'paleos'
    assert [Zalmoxis(mantle_melting_curve=c).mantle_melting_curve for c in CURVES] == [*CURVES]
    other = st.text().filter(lambda s: s not in CURVES)
    numbers = st.floats(allow_nan=True, allow_infinity=True) | st.integers() | st.booleans()

    @hypothesis.settings(max_examples=200, deadline=None)
    @hypothesis.given(other | numbers | st.none() | st.lists(st.sampled_from(CURVES)))
    def _check(value):
        with pytest.raises((ValueError, TypeError), match='mantle_melting_curve'):
            Zalmoxis(mantle_melting_curve=value)

    _check()
    for near in ('Equilibrium', 'equilibrium ', 'PALEOS-liquidus', ''):
        with pytest.raises(ValueError, match='mantle_melting_curve'):
            Zalmoxis(mantle_melting_curve=near)


def test_the_curves_are_the_ones_of_zalmoxis():
    """The config accepts the same names and default as the installed Zalmoxis."""
    option = pytest.importorskip('zalmoxis.eos.mantle_melting_curve')
    module = importlib.util.module_from_spec(option.__spec__)  # a new instance has the default
    option.__spec__.loader.exec_module(module)
    field = attrs.fields(Zalmoxis).mantle_melting_curve
    assert set(module.MANTLE_MELTING_CURVE_OPTIONS) == set(field.validator.options)
    assert module.get_mantle_melting_curve() == field.default == opts.AS_IN_FILE


def test_the_key_names_only_the_equilibrium_curve(process, tmp_path):
    """With ``'paleos'`` the key is that of a PROTEUS without the option, so stored tables keep
    their key, and tables without the name hold the ``'paleos'`` curve in each release."""
    process[MELT] = 'twostate'
    before = opts.key_parts()
    assert before == '_brg=debye893_melt=twostate'
    process[opts.MANTLE_MELTING_CURVE] = 'equilibrium'
    assert opts.key_parts() == before + '_curve=equilibrium'
    for generator in (MAIN_GEN, '_gen=27-6-1-aaaaaaaaaaaa'):
        _seed_tables(tmp_path, MAIN_KEY + before + generator)
        assert opts.table_value(opts.MANTLE_MELTING_CURVE, str(tmp_path)) == 'paleos'
        _seed_tables(tmp_path, MAIN_KEY + opts.key_parts() + generator)
        assert opts.table_value(opts.MANTLE_MELTING_CURVE, str(tmp_path)) == 'equilibrium'


@pytest.mark.parametrize(
    'eos',
    [TWO_PHASE, 'PALEOS-2phase:MgSiO3-highres', f'{TWO_PHASE}:0.9 + PALEOS:H2O:0.1'],
)
def test_a_run_with_all_that_the_curve_needs_takes_it(process, tmp_path, eos):
    """A new run sets the curve with the melt, the entropy and the liquidus that belong to it. A
    mantle with water has the MgSiO3 of the 2 PALEOS files too."""
    chosen = opts.select_table_options(_curve_config(eos=eos), str(tmp_path))
    assert chosen['interior_struct.zalmoxis.mantle_melting_curve'] == 'equilibrium'
    assert opts.key_parts() == '_liq=exact_brg=debye893_melt=twostate_curve=equilibrium'


@pytest.mark.parametrize(
    'wrong', [w for n in (1, 2, 3) for w in itertools.combinations(NEEDS, n)], ids='-'.join
)
def test_the_curve_is_refused_without_its_melt_entropy_and_liquidus(process, tmp_path, wrong):
    """One error names each wrong field with its value and the values that the curve needs. No
    option of the process changes. With the ``'paleos'`` curve the same config runs."""
    other = {'melt_heat': 'paleos', 'brg_entropy': 'paleos', 'liquidus_curve': 'flat'}
    fields, before = {name: other[name] for name in wrong}, dict(process)
    with pytest.raises(RuntimeError, match="mantle_melting_curve = 'equilibrium'") as found:
        opts.select_table_options(_curve_config(**fields), str(tmp_path))
    needed, _, has = str(found.value).partition('the run has')
    for name, value in NEEDS.items():
        assert f'{name} = {value!r}' in needed
        assert (f'{name} = {other[name]!r}' in has) is (name in wrong)
    assert process == before and opts.selected_value(LIQ) == 'flat'
    opts.select_table_options(_curve_config('paleos', **fields), str(tmp_path))


@pytest.mark.parametrize(
    'eos, module',
    [
        ('PALEOS:MgSiO3', 'zalmoxis'),
        ('PALEOS-API:MgSiO3', 'zalmoxis'),
        ('PALEOS-API-2phase:MgSiO3', 'zalmoxis'),
        ('WolfBower2018:MgSiO3', 'zalmoxis'),
        ('PALEOS:H2O', 'zalmoxis'),
        ('PALEOS:iron:0.5 + PALEOS:H2O:0.5', 'zalmoxis'),
        (TWO_PHASE, 'spider'),
        (TWO_PHASE, 'dummy'),
    ],
)
def test_the_curve_is_refused_without_the_2_phase_paleos_tables(process, tmp_path, eos, module):
    """The curve is that of the 2 PALEOS files. A mantle of one table, of a table that is
    calculated for the run or of another EOS has another curve, and a mantle of water or iron has
    none, although PROTEUS reads the 2 files for it. Without the Zalmoxis structure
    the interior takes its melting curves from the files of ``melting_dir``."""
    before = dict(process)
    with pytest.raises(RuntimeError, match='mantle_melting_curve') as found:
        opts.select_table_options(_curve_config(eos=eos, module=module), str(tmp_path))
    has = str(found.value).partition('the run has')[2]
    named = (
        f'mantle_eos = {eos!r}' if eos != TWO_PHASE else f'interior_struct.module = {module!r}'
    )
    assert named in has and process == before


def test_one_option_alone_meets_the_needs_of_the_curve_too(process, tmp_path):
    """A choice of the curve alone needs the melt, the entropy and the liquidus that the process
    has, and with the curve in the process its melt cannot change alone."""
    with pytest.raises(RuntimeError, match="the run has melt_heat = 'paleos', liquidus_curve"):
        opts.select_value(opts.MANTLE_MELTING_CURVE, _curve_config(), str(tmp_path))
    assert process[opts.MANTLE_MELTING_CURVE] == 'paleos'
    opts.select_table_options(_curve_config(), str(tmp_path))
    with pytest.raises(RuntimeError, match="the run has melt_heat = 'paleos'"):
        opts.select_value(MELT, _curve_config(melt_heat='paleos'), str(tmp_path))
    assert process[MELT] == 'twostate'


@pytest.mark.parametrize('held, other', [CURVES, CURVES[::-1]])
@pytest.mark.parametrize('source', ['tables', 'record'])
def test_a_resume_with_the_other_curve_is_refused(
    process, tmp_path, caplog, held, other, source
):
    """A run keeps its melting curve. When the config of a resume names the other one, the error
    names both values and nothing is set; with the curve of the run the resume goes on."""
    if source == 'tables':
        _seed_tables(tmp_path / 'data' / 'spider_eos', _key(held if held != 'paleos' else None))
    else:
        lines = [f'{k} = "{v}"' for k, v in {**NEEDS, 'mantle_melting_curve': held}.items()]
        text = '\n'.join(['config_version = "3.4"', '[interior_struct.zalmoxis]', *lines, ''])
        (tmp_path / 'init_coupler.toml').write_text(text)
    before = dict(process)
    with (
        caplog.at_level(logging.INFO, logger=LOGGER),
        pytest.raises(RuntimeError, match='mantle_melting_curve') as found,
    ):
        opts.select_table_options(_curve_config(other, resume=True), str(tmp_path))
    assert repr(held) in str(found.value) and repr(other) in str(found.value)
    assert process == before and opts.selected_value(LIQ) == 'flat' and caplog.text == ''
    opts.select_table_options(_curve_config(held, resume=True), str(tmp_path))
    assert opts.selected_value(opts.MANTLE_MELTING_CURVE) == held


def test_a_resume_ends_with_the_options_of_its_start_or_with_an_error(
    process, tmp_path_factory
):
    """For each combination of the 4 options in the run record and in the config: a resume with
    another curve stops, a record of the equilibrium curve without its phases stops, and each
    other resume has all 4 options of the record. A stop changes no option."""
    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')
    names = [option.name for option in opts.OPTIONS]
    four = st.tuples(*(st.sampled_from(opts.allowed_values(option)) for option in opts.OPTIONS))

    @hypothesis.settings(max_examples=150, deadline=None)
    @hypothesis.given(record=four, config=four)
    def _check(record, config):
        folder = tmp_path_factory.mktemp('run')
        held, asked = dict(zip(names, record)), dict(zip(names, config))
        lines = [f'{k} = "{v}"' for k, v in held.items()]
        text = '\n'.join(['config_version = "3.4"', '[interior_struct.zalmoxis]', *lines, ''])
        (folder / 'init_coupler.toml').write_text(text)
        before = [opts.selected_value(option) for option in opts.OPTIONS]
        curve = held['mantle_melting_curve']
        lacks = curve == 'equilibrium' and {**held, **NEEDS} != held
        run = _curve_config(
            asked['mantle_melting_curve'], resume=True, **{k: asked[k] for k in NEEDS}
        )
        if curve != asked['mantle_melting_curve'] or lacks:
            with pytest.raises(RuntimeError, match='mantle_melting_curve'):
                opts.select_table_options(run, str(folder))
            assert [opts.selected_value(option) for option in opts.OPTIONS] == before
        else:
            chosen = opts.select_table_options(run, str(folder))
            assert chosen == {f'interior_struct.zalmoxis.{k}': v for k, v in held.items()}
            assert [opts.selected_value(option) for option in opts.OPTIONS] == list(record)

    _check()


def test_a_run_from_before_the_option_resumes_with_the_default_config(process, tmp_path):
    """Tables and records without the name of a curve belong to the ``'paleos'`` curve, so a
    config without the field resumes such a run and one with ``'equilibrium'`` does not."""
    default = attrs.fields(Zalmoxis).mantle_melting_curve.default
    opts.select_table_options(_curve_config(default, resume=True), str(tmp_path))
    assert opts.selected_value(opts.MANTLE_MELTING_CURVE) == 'paleos'
    with pytest.raises(RuntimeError, match='mantle_melting_curve'):
        opts.select_table_options(_curve_config(resume=True), str(tmp_path))


@pytest.mark.parametrize('held, other', [CURVES, CURVES[::-1]])
def test_the_start_of_a_resumed_run_stops_on_the_other_curve(tmp_path, process, held, other):
    """``Proteus.start`` refuses the resume before the first interior step and leaves the tables
    of the run as they are; with the curve of the run it goes on."""
    folder = tmp_path / 'data' / 'spider_eos'
    _seed_tables(folder, _key(held if held != 'paleos' else None))
    steps = []

    def _resume(curve):
        p, _ = harness._resumable_run_with_buoyancy(tmp_path, 'mixture')
        p.config.interior_struct.module = 'zalmoxis'
        p.config.interior_struct.zalmoxis.mantle_eos = TWO_PHASE
        for name, value in {**NEEDS, 'mantle_melting_curve': curve}.items():
            setattr(p.config.interior_struct.zalmoxis, name, value)
        return harness._resume_through_first_interior_step(
            p,
            lambda *a, **k: steps.append(curve),
            patch.object(type(p), '_resync_zalmoxis_mesh'),
            patch('proteus.interior_struct.melting_curve_check.check_melting_curve'),
        )

    refused = _resume(other)
    assert isinstance(refused, RuntimeError) and 'mantle_melting_curve' in str(refused)
    assert steps == [] and process[opts.MANTLE_MELTING_CURVE] == 'paleos'
    assert {path.read_text() for path in folder.glob('*.dat')} == {'OLD'}
    assert _resume(held) is None and steps == [held]


def test_the_example_config_names_the_default(proteus_root):
    """``all_options.toml`` lists the field with the curve that is in use."""
    config = read_config_object(proteus_root / 'input' / 'all_options.toml')
    assert config.interior_struct.zalmoxis.mantle_melting_curve == 'paleos'
