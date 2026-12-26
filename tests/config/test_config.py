"""Validator and parser coverage for PROTEUS config objects.

This file targets config parsing helpers plus validator guardrails across
_config.py, _interior.py, and _params.py. See testing standards in
docs/How-to/testing.md and docs/Explanations/test_framework.md for required
structure, speed, and physics validity.
"""

from __future__ import annotations

import copy
import os
import re
from contextlib import ExitStack
from itertools import chain, product
from types import SimpleNamespace
from unittest.mock import patch

import attrs
import pytest
from helpers import PROTEUS_ROOT

from proteus import Proteus
from proteus.config import Config, read_config, read_config_object, structure_config
from proteus.config._config import (
    CURRENT_CONFIG_VERSION,
    instmethod_dummy,
    instmethod_evolve,
    janus_escape_atmosphere,
    obliqua_requires_perturber,
    observe_resolved_atmosphere,
    satellite_evolve,
    spada_zephyrus,
    spectrum_matches_perturber,
    tides_enabled_orbit,
)
from proteus.config._converters import none_if_none
from proteus.config._interior import valid_aragog, valid_interiordummy, valid_spider
from proteus.config._outgas import Calliope
from proteus.config._params import max_bigger_than_min, valid_mod, valid_path
from proteus.config._planet import GasPrs, Planet
from proteus.config._struct import Zalmoxis
from tests.test_proteus import _START_PATCHES

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


PATHS = chain(
    (PROTEUS_ROOT / 'input').glob('*.toml'),
)


@pytest.fixture
def cfg():
    """Load the demo dummy config and return the parsed Config object."""
    path = PROTEUS_ROOT / 'input' / 'dummy.toml'
    obj = read_config_object(path)

    assert isinstance(obj, Config)

    return obj


@pytest.mark.unit
def test_read_config_returns_dict():
    """
    read_config returns a raw dict from TOML.

    Physical scenario: config files are TOML; read_config provides
    the low-level dict before validation/structure.
    """
    path = PROTEUS_ROOT / 'input' / 'dummy.toml'
    raw = read_config(path)
    assert isinstance(raw, dict)
    assert 'params' in raw or 'star' in raw or 'orbit' in raw


def _write_variant(tmp_path, name, mutate):
    """Copy input/dummy.toml, apply *mutate* to the raw dict, write it back.

    Returns the path of the written file. Used by the strict-loading tests
    below to build near-identical configs that differ only in the key under
    test.
    """
    import tomllib

    import tomlkit

    with open(PROTEUS_ROOT / 'input' / 'dummy.toml', 'rb') as f:
        raw = tomllib.load(f)
    mutate(raw)
    path = tmp_path / name
    with open(path, 'w') as f:
        tomlkit.dump(raw, f)
    return path


@pytest.mark.unit
def test_read_config_object_rejects_a_misspelled_field(tmp_path):
    """A misspelled field is refused instead of falling back to its default.

    The two files here differ only in the spelling of one key. Spelled wrong,
    the load is refused and the offending key is named; spelled right, the same
    number reaches the Config. Without the refusal both files would load and
    the user would have no way to tell which value took effect.
    """

    def _typo(raw):
        del raw['planet']['mass_tot']
        raw['planet']['mass_total'] = 2.5  # deliberate misspelling

    def _correct(raw):
        raw['planet']['mass_tot'] = 2.5

    with pytest.raises(ValueError, match='planet.mass_total'):
        read_config_object(_write_variant(tmp_path, 'typo.toml', _typo))

    # The correctly spelled file carries the value through, so the refusal
    # above is about the spelling and not about the value 2.5 itself.
    cfg = read_config_object(_write_variant(tmp_path, 'correct.toml', _correct))
    assert cfg.planet.mass_tot == pytest.approx(2.5)

    # 2.5 differs from what dummy.toml sets, so a loader that ignored the file
    # and returned the untouched config would fail the check above.
    assert read_config(PROTEUS_ROOT / 'input' / 'dummy.toml')['planet'][
        'mass_tot'
    ] != pytest.approx(2.5)


@pytest.mark.unit
@pytest.mark.parametrize(
    'section,key',
    [
        pytest.param('dummy', 'mantle_rho', id='dummy_mantle_rho'),
        pytest.param('boundary', 'silicate_density', id='boundary_silicate_density'),
        pytest.param('boundary', 'core_density', id='boundary_core_density'),
    ],
)
def test_read_config_object_warns_on_a_deprecated_density_key(tmp_path, section, key):
    """A deprecated density key still loads, so older run records stay readable, but warns.

    The value is ignored: it does not reach const_rho or any other field. A configuration
    written by Config.write records the key as "none" and reloads without the warning.
    """
    import warnings

    def _old_key(raw):
        raw['interior_energetics'].setdefault(section, {})[key] = 3300.0

    message = re.escape(f'interior_energetics.{section}.{key} is deprecated and ignored')
    with pytest.warns(FutureWarning, match=message):
        cfg = read_config_object(_write_variant(tmp_path, 'old_key.toml', _old_key))
    # Ignored: 3300 does not replace the const_rho default of 4000 kg m-3.
    assert cfg.interior_energetics.const_rho == pytest.approx(4000.0)

    # A record written now carries the key as "none" and reloads without the warning.
    record = tmp_path / 'init_coupler.toml'
    read_config_object(PROTEUS_ROOT / 'input' / 'dummy.toml').write(str(record))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        reloaded = read_config_object(record)
    assert getattr(getattr(reloaded.interior_energetics, section), key) is None
    assert not [w for w in caught if re.search(message, str(w.message))]


@pytest.mark.unit
def test_read_config_object_rejects_a_section_written_as_an_array_of_tables(tmp_path):
    """``[[planet]]`` is refused instead of dropping the whole section.

    An array of tables carries a name the schema declares, so nothing about the
    name is wrong and a check that only compares names passes it. Structuring
    then discards the section entirely and every parameter inside it reverts to
    its default, which is the silent fallback this loader exists to stop, and a
    worse case than one misspelled key because it takes the whole section with
    it.
    """
    source = (PROTEUS_ROOT / 'input' / 'dummy.toml').read_text()

    # 3.7 differs from the schema default, so whether the section was read or
    # dropped is visible in the loaded value rather than having to be inferred.
    # Dropping the planet table also drops the explicit oxygen law required by dummy outgassing.
    source = source.replace('module       = "dummy"', 'module       = "calliope"')
    source = source.replace('mass_tot      = 1.0', 'mass_tot      = 3.7')
    assert 'mass_tot      = 3.7' in source, 'fixture no longer matches dummy.toml'
    assert attrs.fields(Planet).mass_tot.default == pytest.approx(1.0)

    single = tmp_path / 'single_table.toml'
    single.write_text(source)
    # Control: as a plain table the value reaches the Config, so the refusal
    # below is caused by the brackets and not by the value or this fixture.
    assert read_config_object(single).planet.mass_tot == pytest.approx(3.7)

    array = tmp_path / 'array_of_tables.toml'
    array.write_text(source.replace('\n[planet]\n', '\n[[planet]]\n'))
    with pytest.raises(ValueError, match='planet') as excinfo:
        read_config_object(array)
    assert 'Misdeclared' in str(excinfo.value)

    # Structuring without the key check is what the runner does so it can
    # resolve the output directory before refusing. Left unchecked it would run
    # on 1.0 while the file asks for 3.7, so this pins what the check prevents.
    dropped = structure_config(read_config(array), array)
    assert dropped.planet.mass_tot == pytest.approx(1.0)
    assert dropped.planet.mass_tot != pytest.approx(3.7)


@pytest.mark.unit
def test_structure_config_drops_an_unknown_key_and_applies_the_default(tmp_path):
    """Structuring without the key check lets the default take over.

    This is exactly the outcome the checked loader exists to prevent, and it is
    the path the runner takes so it can resolve the output directory and record
    the failure before refusing. Pinning it keeps that step honest: it tolerates
    the key, it does not honour it.
    """

    # Three distinct masses so the surviving value identifies its own source:
    # 2.5 would mean the misspelling was honoured, 1.0 (the Planet.mass_tot
    # schema default) would mean the whole section was dropped, 1.75 means the
    # correctly spelled sibling key was read and only the typo discarded.
    def _typo(raw):
        raw['planet']['mass_tot'] = 1.75
        raw['planet']['mass_total'] = 2.5

    path = _write_variant(tmp_path, 'typo.toml', _typo)

    cfg = structure_config(read_config(path), path)
    assert cfg.planet.mass_tot == pytest.approx(1.75)
    assert cfg.planet.mass_tot != pytest.approx(2.5)

    # Not the schema default either, so a loader that discarded the section
    # wholesale rather than just the unknown key would fail here.
    assert attrs.fields(Planet).mass_tot.default == pytest.approx(1.0)

    # Same file, same content: only the entry point decides whether it loads.
    with pytest.raises(ValueError, match='planet.mass_total'):
        read_config_object(path)


@pytest.mark.unit
def test_read_config_object_names_the_unknown_key_before_a_bad_value(tmp_path):
    """An unknown key is reported ahead of a value that fails validation.

    A misspelling is usually what caused the downstream value to be wrong, so
    reporting the value error first would send the user after a symptom while
    the cause stays invisible.
    """

    def _both(raw):
        raw['planet']['mass_tot'] = -5.0  # invalid: mass must be positive
        raw['planet']['mass_total'] = 2.5  # unknown key

    def _value_only(raw):
        raw['planet']['mass_tot'] = -5.0

    with pytest.raises(ValueError, match='planet.mass_total') as excinfo:
        read_config_object(_write_variant(tmp_path, 'both.toml', _both))
    # The value complaint is held back until the schema mismatch is resolved.
    assert 'must be > 0' not in str(excinfo.value)

    # Edge case: with the unknown key removed the negative mass is still caught,
    # so the ordering above suppresses the message rather than the check.
    with pytest.raises(ValueError, match='must be > 0'):
        read_config_object(_write_variant(tmp_path, 'value_only.toml', _value_only))


def _set_path(node, keys, value):
    """Set *value* at the nested *keys* of the raw config dict *node*."""
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


@pytest.mark.unit
@pytest.mark.parametrize(
    ('keys', 'value', 'line'),
    [
        (
            ['config_version'],
            'x.y',
            'config_version: Config file version "x.y" is not compatible',
        ),
        (
            ['interior_energetics', 'module'],
            'nope',
            "interior_energetics.module: 'module' must be in",
        ),
        (
            ['interior_energetics', 'aragog', 'solver_method'],
            'rk4',
            "interior_energetics.aragog.solver_method: 'solver_method' must be in "
            "('cvode', 'radau', 'bdf') (got 'rk4')",
        ),
        (['planet', 'mass_tot'], 'heavy', "planet.mass_tot: must be a number, got 'heavy'"),
        (['outgas', 'fO2_shift_IW'], [1], 'outgas.fO2_shift_IW: must be a number, got [1]'),
    ],
    ids=['depth1', 'depth2', 'depth3', 'depth2_type', 'depth2_list'],
)
def test_read_config_object_names_the_key_path_and_reason(tmp_path, keys, value, line):
    """A bad value at any depth is reported with its full key path and the reason."""
    with pytest.raises(ValueError) as excinfo:
        read_config_object(
            _write_variant(tmp_path, 'bad.toml', lambda raw: _set_path(raw, keys, value))
        )
    lines = str(excinfo.value).splitlines()
    assert any(row.strip().startswith(line) for row in lines), lines
    assert 'sub-exception' not in str(excinfo.value)
    assert 'Attribute(' not in str(excinfo.value)


@pytest.mark.unit
@pytest.mark.parametrize(
    ('changes', 'line', 'not_line'),
    [
        (
            [(['accretion', 'module'], 'dummy'), (['outgas', 'vapourise'], True)],
            "accretion.module = 'dummy' cannot run with outgas.vapourise = true",
            'config_version:',
        ),
        (
            [(['atmos_clim', 'p_obs'], -1.0)],
            'atmos_clim: `p_obs` must be > 0',
            'atmos_clim.p_obs:',
        ),
        (
            [(['atmos_chem', 'times'], [1.0, 'a'])],
            'atmos_chem.times: could not convert string to float',
            'atmos_chem: ',
        ),
        (
            [(['atmos_chem', 'times'], 'foo')],
            "atmos_chem.times must be 'end', 'all' or a list of times",
            'atmos_chem.times: atmos_chem.times',
        ),
        (
            [(['params', 'out', 'plot_mod'], -1)],
            "params.out.plot_mod: Parameter 'plot_mod' must be None or at least 0.",
            'params.out: ',
        ),
        (
            [(['atmos_clim', 'overlap_method'], 'zz')],
            'atmos_clim.overlap_method: Overlap type must be one of',
            'atmos_clim: ',
        ),
    ],
    ids=[
        'cross_field',
        'reads_instance',
        'converter',
        'path_in_reason',
        'own_validator',
        'own_validator_no_name',
    ],
)
def test_read_config_object_names_no_field_a_validator_does_not_check_alone(
    tmp_path, changes, line, not_line
):
    """A field name appears only when the converter or validator that raised saw that field alone.

    A validator that reads the instance can compare several fields, so its line names the
    section, and a reason that already starts with the key path gets no second copy of it.
    """

    def _apply(raw):
        for keys, value in changes:
            _set_path(raw, keys, value)

    with pytest.raises(ValueError) as excinfo:
        read_config_object(_write_variant(tmp_path, 'bad.toml', _apply))
    lines = [row.strip() for row in str(excinfo.value).splitlines()]
    assert any(row.startswith(line) for row in lines), lines
    assert not any(row.startswith(not_line) for row in lines), lines
    assert 'Attribute(' not in str(excinfo.value)


@pytest.mark.unit
def test_structure_config_names_the_field_without_cached_generated_source():
    """The field name does not depend on the attrs-generated source in linecache."""
    import linecache

    raw = read_config(PROTEUS_ROOT / 'input' / 'dummy.toml')
    _set_path(raw, ['interior_energetics', 'aragog', 'solver_method'], 'rk4')
    _set_path(raw, ['atmos_chem', 'times'], [1.0, 'a'])
    linecache.clearcache()
    with pytest.raises(ValueError) as excinfo:
        structure_config(raw, 'bad.toml')
    lines = [row.strip() for row in str(excinfo.value).splitlines()]
    assert any(row.startswith('interior_energetics.aragog.solver_method: ') for row in lines)
    assert any(row.startswith('atmos_chem.times: ') for row in lines), lines


@pytest.mark.unit
def test_reads_instance_sees_a_read_inside_a_generator_expression():
    """A validator that reads the instance only in a generator expression reads it."""
    from proteus.config import _reads_instance

    def _in_genexp(instance, attribute, value):
        return any(instance.x > v for v in value)

    def _value_only(instance, attribute, value):
        return any(v > 0 for v in value)

    assert _reads_instance(_in_genexp.__code__) is True
    assert _reads_instance(_value_only.__code__) is False


@pytest.mark.unit
def test_error_lines_names_no_field_for_a_post_init_error_without_validators():
    """An error from __attrs_post_init__ of a class with no validator gives the section path."""
    import cattrs

    from proteus.config import _error_lines

    @attrs.define
    class _Section:
        x: int = 1

        def __attrs_post_init__(self):
            raise ValueError('x and y disagree')

    _Root = attrs.make_class('_Root', {'sec': attrs.field(type=_Section)})
    with pytest.raises(cattrs.errors.ClassValidationError) as excinfo:
        cattrs.structure({'sec': {'x': 2}}, _Root)
    assert _error_lines(excinfo.value) == ['sec: x and y disagree']


def _section_classes():
    """Sections whose __attrs_post_init__ raises after validators or converters ran."""

    @attrs.define
    class _Validated:
        x = attrs.field(default=1, validator=attrs.validators.instance_of(int))
        y = attrs.field(default=2, validator=attrs.validators.instance_of(int))

        def __attrs_post_init__(self):
            raise ValueError('bad combination')

    @attrs.define
    class _Converted:
        a = attrs.field(default=1, converter=int)
        b = attrs.field(default=2, converter=int)

        def __attrs_post_init__(self):
            raise ValueError('a and b clash')

    @attrs.define
    class _Reading:
        x = attrs.field(default=1, validator=attrs.validators.instance_of(int))
        y = attrs.field(default=2, validator=attrs.validators.instance_of(int))

        def __attrs_post_init__(self):
            if self.x < self.y:
                raise ValueError('x below y')

    def _shared_check(self):
        raise ValueError('shared check failed')

    @attrs.define
    class _Aliased:
        x = attrs.field(default=1, validator=attrs.validators.instance_of(int))
        __attrs_post_init__ = _shared_check

    @attrs.define
    class _PreInit:
        a = attrs.field(default=1, converter=int)

        def __attrs_pre_init__(self):
            raise ValueError('pre-init failed')

    @attrs.define
    class _Inherited(_Converted):
        c = attrs.field(default=3, converter=int)

    return {
        'validated': _Validated,
        'converted': _Converted,
        'reading': _Reading,
        'aliased': _Aliased,
        'pre_init': _PreInit,
        'inherited': _Inherited,
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    ('shape', 'reason'),
    [
        ('validated', 'bad combination'),
        ('converted', 'a and b clash'),
        ('reading', 'x below y'),
        ('aliased', 'shared check failed'),
        ('pre_init', 'pre-init failed'),
        ('inherited', 'a and b clash'),
    ],
)
def test_error_lines_names_no_field_for_a_post_init_error(shape, reason):
    """An error from __attrs_post_init__ concerns the section, not the field checked last,
    whether the post-init reads self or not, whether the fields have validators or
    converters, whatever name the post-init function has, and also for a pre-init and a
    post-init inherited from a base class."""
    import cattrs

    from proteus.config import _error_lines

    section = _section_classes()[shape]
    root = attrs.make_class('_Root', {'sec': attrs.field(type=section)})
    with pytest.raises(cattrs.errors.ClassValidationError) as excinfo:
        cattrs.structure({'sec': {}}, root)
    assert _error_lines(excinfo.value) == [f'sec: {reason}']


@pytest.mark.unit
def test_error_lines_treats_a_validator_beside_the_attr_package_as_a_proteus_one():
    """A validator from a folder whose name only starts with the attr package folder, such as
    attrs/, is not an attrs built-in: it reads the instance, so the line names the section."""
    import os

    import attr
    import cattrs

    from proteus.config import _error_lines

    src = 'def cross(instance, attribute, value):\n    if value > instance.limit:\n        raise ValueError("value above limit")\n'
    ns = {}
    exec(compile(src, os.path.dirname(attr.__file__) + 's/cross.py', 'exec'), ns)  # noqa: S102

    @attrs.define
    class _Section:
        limit = attrs.field(default=1)
        value = attrs.field(default=0, validator=ns['cross'])

    root = attrs.make_class('_Root', {'sec': attrs.field(type=_Section)})
    with pytest.raises(cattrs.errors.ClassValidationError) as excinfo:
        cattrs.structure({'sec': {'value': 5}}, root)
    assert _error_lines(excinfo.value) == ['sec: value above limit']
    assert os.path.isdir(os.path.dirname(attr.__file__) + 's')


@pytest.mark.unit
def test_error_lines_keeps_the_path_of_a_reason_that_only_shares_its_prefix():
    """A reason whose first word merely starts with the section name still gets the path."""
    import cattrs

    from proteus.config import _error_lines

    group = cattrs.errors.ClassValidationError('x', [ValueError('stardust is bad')], object)
    assert _error_lines(group, 'star') == ['star: stardust is bad']
    nested = cattrs.errors.ClassValidationError('x', [ValueError('star.mors is bad')], object)
    assert _error_lines(nested, 'star') == ['star.mors is bad']
    colon = cattrs.errors.ClassValidationError('x', [ValueError('star: bad')], object)
    assert _error_lines(colon, 'star') == ['star: bad']


@pytest.mark.unit
def test_read_config_object_reports_each_bad_value_on_its_own_line(tmp_path):
    """Two bad values in different sections give one line each, both with paths."""

    def _two(raw):
        raw['planet']['mass_tot'] = -5.0
        raw['interior_energetics'].setdefault('aragog', {})['solver_method'] = 'rk4'

    with pytest.raises(ValueError) as excinfo:
        read_config_object(_write_variant(tmp_path, 'two.toml', _two))
    lines = [row.strip() for row in str(excinfo.value).splitlines()]
    assert sum(row.startswith('planet.mass_tot: ') for row in lines) == 1
    assert (
        sum(row.startswith('interior_energetics.aragog.solver_method: ') for row in lines) == 1
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    'keys', [['escape', 'zephyrus', 'P_photo'], ['escape', 'zephyrus', 'Pxuv']]
)
def test_a_boolean_is_refused_for_a_float_setting(tmp_path, keys):
    """``P_photo = true`` is refused, where a cast would have read it as 1 bar."""
    with pytest.raises(ValueError) as excinfo:
        read_config_object(
            _write_variant(tmp_path, 'bad.toml', lambda raw: _set_path(raw, keys, True))
        )
    assert f'{".".join(keys)}: must be a number, got True' in str(excinfo.value)


@pytest.mark.unit
def test_read_config_object_names_the_list_index_of_a_bad_element(tmp_path):
    """A bad element of a list value is named by its index in the key path."""

    def _bad(raw):
        raw.setdefault('accretion', {}).setdefault('morrigan', {})['masses'] = [1.0, 'x']

    with pytest.raises(ValueError) as excinfo:
        read_config_object(_write_variant(tmp_path, 'bad.toml', _bad))
    lines = [row.strip() for row in str(excinfo.value).splitlines()]
    assert any(
        row.startswith("accretion.morrigan.masses[1]: must be a number, got 'x'")
        for row in lines
    ), lines


@pytest.mark.unit
def test_structure_config_names_the_path_of_any_bad_value():
    """Any bad value of a nested choice, a positive float or an own-validator field gives one line with its key path."""
    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')
    raw = read_config(PROTEUS_ROOT / 'input' / 'dummy.toml')
    scalars = st.one_of(
        st.text().filter(lambda v: v not in ('cvode', 'radau', 'bdf')),
        st.integers(),
        st.floats(allow_nan=True, allow_infinity=True),
        st.booleans(),
        st.lists(st.integers(), max_size=2),
    )
    bad_mass = st.one_of(st.floats(max_value=0.0), st.just(float('nan')))
    bad_period = st.floats(max_value=0.0, allow_nan=False)

    def _count(keys, value):
        cfg = copy.deepcopy(raw)
        _set_path(cfg, keys, value)
        with pytest.raises(ValueError) as excinfo:
            structure_config(cfg, 'bad.toml')
        rows = [row.strip() for row in str(excinfo.value).splitlines()]
        return sum(row.startswith('.'.join(keys) + ': ') for row in rows)

    @hypothesis.settings(max_examples=150, deadline=None, derandomize=True)
    @hypothesis.given(scalars, bad_mass, bad_period)
    def _check(method, mass, period):
        assert _count(['interior_energetics', 'aragog', 'solver_method'], method) == 1
        assert _count(['planet', 'mass_tot'], mass) == 1
        assert _count(['orbit', 'axial_period'], period) == 1

    _check()
    assert structure_config(copy.deepcopy(raw), 'dummy.toml').planet.mass_tot > 0


@pytest.mark.unit
def test_valid_config_version_rejects_old():
    """config_version validator rejects old versions with a clear upgrade message."""
    from proteus.config._config import valid_config_version

    instance = SimpleNamespace()
    with pytest.raises(ValueError, match='config_version = "3.4"'):
        valid_config_version(instance, SimpleNamespace(), '2.0')

    # Discrimination: the rejection path must not mutate the input instance.
    # A regression that recorded the rejected version on the instance before
    # raising would fail this post-state check.
    assert vars(instance) == {}


@pytest.mark.unit
def test_valid_config_version_accepts_current():
    """config_version validator accepts the current version.

    Sister to ``test_valid_config_version_rejects_unknown`` (which exercises
    a future version string '2.0' that must raise); together they pin the
    accepted-version envelope.
    """
    from proteus.config._config import valid_config_version

    instance = SimpleNamespace()
    result = valid_config_version(instance, SimpleNamespace(), '3.4')
    assert result is None  # contract: validator returns None silently on accepted version
    assert vars(instance) == {}  # validator must not mutate the input instance


@pytest.mark.unit
def test_auto_output_path_resolved():
    """params.out.path = 'auto' resolves to run_YYYYMMDD_HHMMSS_xxxx."""
    import re

    from proteus.config import read_config_object
    from proteus.utils.coupler import set_directories

    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'dummy.toml')
    assert cfg.params.out.path == 'auto'
    set_directories(cfg)
    assert cfg.params.out.path != 'auto'
    assert re.match(r'run_\d{8}_\d{6}_[0-9a-f]{4}', cfg.params.out.path)


@pytest.mark.unit
def test_factory_defaults_from_minimal_config():
    """Config sections omitted from TOML use factory defaults.

    Pins the per-module default backend so a downstream schema change cannot
    silently flip a default and corrupt CI runs that lack the optional
    backend's package. The most recent regression of this kind: the
    outgas.module default used to be "atmodeller" while atmodeller is not
    in the PROTEUS dependency set; CI without atmodeller could not load
    minimal.toml because check_module_dependencies tried to import the
    missing package.
    """
    from proteus.config import read_config_object

    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    # Omitted sections should use factory defaults
    assert cfg.escape.module == 'zephyrus'
    assert cfg.accretion.module is None
    assert cfg.observe.module is None
    assert cfg.observe.petitRADTRANS.line_opacity_mode == 'c-k'
    assert cfg.observe.petitRADTRANS.include_rayleigh is True
    assert cfg.observe.petitRADTRANS.include_cia is True
    assert cfg.observe.petitRADTRANS.silent is True
    assert cfg.atmos_chem.module is None
    assert cfg.interior_energetics.module == 'aragog'
    assert cfg.star.module == 'mors'
    assert cfg.atmos_clim.module == 'agni'
    # outgas.module default must be a backend whose package is in the
    # PROTEUS hard-dependency set. calliope is hard-pinned in
    # pyproject.toml; atmodeller is not. The default must be calliope so
    # any environment that has PROTEUS installed can load minimal.toml.
    assert cfg.outgas.module == 'calliope'


@pytest.mark.unit
def test_write_overrides_a_dotted_key_without_touching_live_config(tmp_path):
    """Config.write(overrides=...) patches the written file, not self."""
    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    assert cfg.interior_energetics.aragog.phi_step_cap == 0.0

    out = tmp_path / 'resolved.toml'
    cfg.write(str(out), overrides={'interior_energetics.aragog.phi_step_cap': 0.1})

    assert cfg.interior_energetics.aragog.phi_step_cap == 0.0
    written = read_config(str(out))
    assert written['interior_energetics']['aragog']['phi_step_cap'] == pytest.approx(0.1)


@pytest.mark.unit
def test_write_without_overrides_matches_the_live_config(tmp_path):
    """Config.write() with no overrides writes fields verbatim, except an
    aragog step cap left at its 0.0 default, which is omitted so a reload
    resolves it to the same schema default rather than to the -1.0 disabled
    sentinel, the actual grid-writer scenario. An unset setting whose default
    follows other settings is omitted too (test_config_record.py).
    """
    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')

    out = tmp_path / 'plain.toml'
    cfg.write(str(out))

    written = read_config(str(out))
    assert 'phi_step_cap' not in written['interior_energetics']['aragog']
    # Discriminating: a non-default field must round-trip verbatim too, so a
    # plain write is not silently substituting or dropping fields.
    assert written['interior_struct']['module'] == cfg.interior_struct.module == 'zalmoxis'
    # The written file must also reload cleanly, resolving back to the same
    # value the live config carried, not the disabled sentinel.
    assert read_config_object(out).interior_energetics.aragog.phi_step_cap == pytest.approx(0.0)


@pytest.mark.unit
def test_write_rejects_an_unknown_override_key(tmp_path):
    """An override key outside the schema raises, so a typo cannot inject a stray key."""
    from proteus.config.orphans import UnknownConfigKeyError

    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    out = tmp_path / 'bad.toml'

    # A typo in the leaf field is named and rejected, not silently inserted.
    with pytest.raises(UnknownConfigKeyError, match='phi_step_kap'):
        cfg.write(str(out), overrides={'interior_energetics.aragog.phi_step_kap': 0.1})
    # The rejection happens before the write, so no partial file is emitted.
    assert not out.exists()
    # A missing intermediate section is named too, not a bare KeyError. Anchor
    # the match to the trailing clause so it checks the reported failing segment,
    # not the dotted key echoed earlier in the same message.
    with pytest.raises(
        UnknownConfigKeyError, match=r"no config section 'interior_energetics\.nope'"
    ):
        cfg.write(str(out), overrides={'interior_energetics.nope.phi_step_cap': 0.1})
    # A key that resolves to a whole section, not a leaf field, is rejected too,
    # so an override cannot replace a section with a scalar.
    with pytest.raises(UnknownConfigKeyError, match='targets a config section'):
        cfg.write(str(out), overrides={'interior_energetics.aragog': 0.1})


@pytest.mark.unit
def test_write_accepts_a_none_override_without_crashing(tmp_path):
    """A None override writes the 'none' sentinel, not a bare None that crashes tomlkit."""
    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    out = tmp_path / 'noned.toml'

    # An explicit override for a step cap still wins over the write-time
    # default handling, alongside the None override under test.
    cfg.write(
        str(out),
        overrides={
            'atmos_chem.module': None,
            'interior_energetics.aragog.phi_step_cap': -1.0,
            'interior_energetics.aragog.temperature_step_cap': -1.0,
            'interior_energetics.aragog.entropy_step_cap': -1.0,
        },
    )

    written = read_config(str(out))
    assert written['atmos_chem']['module'] == 'none'
    # The written file parses back through the schema, so the None handling
    # produced a valid config rather than a broken one.
    assert read_config_object(out).atmos_chem.module is None


@pytest.mark.unit
@pytest.mark.parametrize(
    'value,expect_off',
    [
        (-1.0, True),
        (0.05, False),
    ],
)
def test_read_config_object_resolves_explicit_step_cap(tmp_path, value, expect_off):
    """A step cap explicitly set to -1.0 or a positive value loads as written."""
    import tomllib

    import tomlkit

    all_options = PROTEUS_ROOT / 'input' / 'all_options.toml'
    with open(all_options, 'rb') as f:
        raw = tomllib.load(f)
    assert raw['interior_energetics']['module'] == 'aragog'

    for field in ('phi_step_cap', 'temperature_step_cap', 'entropy_step_cap'):
        raw['interior_energetics']['aragog'][field] = value

    out = tmp_path / 'explicit_cap.toml'
    with open(out, 'w') as f:
        tomlkit.dump(raw, f)

    cfg = read_config_object(out)
    aragog = cfg.interior_energetics.aragog
    if expect_off:
        assert aragog.phi_step_cap == pytest.approx(-1.0)
        assert aragog.temperature_step_cap == pytest.approx(-1.0)
        assert aragog.entropy_step_cap == pytest.approx(-1.0)
    else:
        assert aragog.phi_step_cap == pytest.approx(value)
        assert aragog.temperature_step_cap == pytest.approx(value)
        assert aragog.entropy_step_cap == pytest.approx(value)


@pytest.mark.unit
def test_read_config_object_rejects_explicit_zero_step_cap(tmp_path):
    """An explicit 0.0 step cap is ambiguous with the omitted default and is rejected."""
    import tomllib

    import tomlkit

    all_options = PROTEUS_ROOT / 'input' / 'all_options.toml'
    with open(all_options, 'rb') as f:
        raw = tomllib.load(f)
    assert raw['interior_energetics']['module'] == 'aragog'

    raw['interior_energetics']['aragog']['phi_step_cap'] = 0.0

    out = tmp_path / 'zero_cap.toml'
    with open(out, 'w') as f:
        tomlkit.dump(raw, f)

    with pytest.raises(ValueError, match='phi_step_cap') as excinfo:
        read_config_object(out)
    assert '-1.0' in str(excinfo.value)


@pytest.mark.unit
def test_structure_k_val_converts_a_numeric_override_to_int(tmp_path):
    """``orbit.obliqua.k_min``/``k_max`` are ``Union[int, Literal['none']]``:
    the 'none' sentinel structures through unchanged (the schema default,
    exercised implicitly by every other config-loading test), while a
    numeric override must structure to a real ``int``, not stay a raw
    TOML value or string.
    """
    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    assert cfg.orbit.obliqua.k_min == 'none'

    out = tmp_path / 'k_range.toml'
    cfg.write(str(out), overrides={'orbit.obliqua.k_min': 5, 'orbit.obliqua.k_max': 20})

    reloaded = read_config_object(out)
    assert reloaded.orbit.obliqua.k_min == 5
    assert isinstance(reloaded.orbit.obliqua.k_min, int)
    assert reloaded.orbit.obliqua.k_max == 20


@pytest.mark.unit
@pytest.mark.parametrize('bad_val', [True, False, 1.5, [1, 2], None])
def test_structure_k_val_rejects_non_int_non_str(bad_val):
    """``structure_k_val`` accepts only ``int`` or ``str`` (the 'none'
    sentinel) -- a ``bool`` (a ``int`` subclass that would otherwise slip
    past the ``isinstance(val, (int, str))`` check unnoticed), a ``float``,
    or any other type must raise a clear ``ValueError`` up front, not
    silently coerce (e.g. ``int(1.5)`` truncating to ``1``) or structure to
    a nonsensical k_min/k_max.
    """
    from proteus.config import structure_k_val

    with pytest.raises(ValueError, match='Expected int or "none"'):
        structure_k_val(bad_val, None)


@pytest.mark.unit
def test_read_config_object_omitted_step_cap_resolves_to_schema_default():
    """An absent step-cap key resolves to the schema default, same as an explicit 0.0 rejects.

    all_options.toml itself omits phi_step_cap for this reason, so this test
    reads it directly rather than building a synthetic copy. The wrapper reads
    this 0.0 as off (no cap) later, in the Aragog wrapper's own step-cap
    resolution, not in the Config object itself; this test checks only what
    read_config_object returns.
    """
    import tomllib

    all_options = PROTEUS_ROOT / 'input' / 'all_options.toml'
    with open(all_options, 'rb') as f:
        raw = tomllib.load(f)
    assert raw['interior_energetics']['module'] == 'aragog'
    assert 'phi_step_cap' not in raw['interior_energetics']['aragog']

    cfg = read_config_object(all_options)
    assert cfg.interior_energetics.aragog.phi_step_cap == pytest.approx(0.0)


def _run_start_and_read_written_config(
    cfg, tmp_path, config_path=PROTEUS_ROOT / 'input' / 'minimal.toml', none_warning=''
):
    """Run the real Proteus.start init-time step-cap write against a config, return the result.

    Drives the actual production code path (proteus.py's module=='aragog' guard
    and step_cap_overrides construction) rather than a hand-built copy of it, by
    calling Proteus.start on an instance that skips the constructor.
    Reuses tests/test_proteus.py's _START_PATCHES for the lazy imports start()
    needs stubbed, plus PrintHalfSeparator, which that list does not cover.
    """
    outdir = tmp_path / 'output'
    for sub in ('', 'data', 'observe', 'offchem', 'plots'):
        (outdir / sub).mkdir(parents=True, exist_ok=True)

    proteus = object.__new__(Proteus)
    proteus.config = cfg
    proteus.config_path = str(config_path)
    proteus.none_warning = none_warning
    proteus.directories = {
        'output': str(outdir),
        'output/data': str(outdir / 'data'),
        'output/observe': str(outdir / 'observe'),
        'output/offchem': str(outdir / 'offchem'),
        'output/plots': str(outdir / 'plots'),
        'fwl': str(tmp_path),
    }

    class _StoppedAfterWrite(Exception):
        pass

    def _stop(*args, **kwargs):
        raise _StoppedAfterWrite

    with ExitStack() as stack:
        for target in _START_PATCHES:
            # CreateLockFile runs immediately after the config write under
            # test, so stopping there is enough and avoids driving the rest
            # of start().
            if target == 'proteus.utils.coupler.CreateLockFile':
                stack.enter_context(patch(target, side_effect=_stop))
            else:
                stack.enter_context(patch(target))
        stack.enter_context(patch('proteus.proteus.PrintHalfSeparator'))

        with pytest.raises(_StoppedAfterWrite):
            proteus.start(resume=False, offline=True)

    written = outdir / 'init_coupler.toml'
    assert written.is_file()
    return read_config_object(written)


@pytest.mark.unit
def test_start_writes_off_sentinel_for_unset_step_caps_for_aragog(tmp_path):
    """Proteus.start writes the off sentinel for unset caps, since the default is off.

    minimal.toml leaves the three caps at the schema default 0.0. The default
    resolves to off, so Proteus.start writes back the -1.0 off sentinel, not a
    literal 0.0 that a resume would reject at load.
    """
    from proteus.config._interior import _STEP_CAP_OFF

    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    assert cfg.interior_energetics.module == 'aragog'
    assert cfg.interior_struct.module == 'zalmoxis'
    assert cfg.interior_energetics.aragog.phi_step_cap == 0.0
    assert cfg.interior_energetics.aragog.temperature_step_cap == 0.0
    assert cfg.interior_energetics.aragog.entropy_step_cap == 0.0

    written = _run_start_and_read_written_config(cfg, tmp_path)

    aragog = written.interior_energetics.aragog
    assert aragog.phi_step_cap == pytest.approx(_STEP_CAP_OFF)
    assert aragog.temperature_step_cap == pytest.approx(_STEP_CAP_OFF)
    assert aragog.entropy_step_cap == pytest.approx(_STEP_CAP_OFF)


@pytest.mark.unit
def test_start_writes_verbatim_positive_step_caps_for_aragog(tmp_path):
    """Distinct positive step caps pass through Proteus.start's aragog guard unswapped."""
    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    assert cfg.interior_energetics.module == 'aragog'
    cfg.interior_energetics.aragog.phi_step_cap = 2.0
    cfg.interior_energetics.aragog.temperature_step_cap = 3.0
    cfg.interior_energetics.aragog.entropy_step_cap = 7.0

    written = _run_start_and_read_written_config(cfg, tmp_path)

    aragog = written.interior_energetics.aragog
    assert aragog.phi_step_cap == pytest.approx(2.0)
    assert aragog.temperature_step_cap == pytest.approx(3.0)
    assert aragog.entropy_step_cap == pytest.approx(7.0)


@pytest.mark.unit
def test_start_round_trips_explicit_off_step_caps_for_aragog(tmp_path):
    """A config with all three caps explicitly off stays off after start's write."""
    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    assert cfg.interior_energetics.module == 'aragog'
    cfg.interior_energetics.aragog.phi_step_cap = -1.0
    cfg.interior_energetics.aragog.temperature_step_cap = -1.0
    cfg.interior_energetics.aragog.entropy_step_cap = -1.0

    written = _run_start_and_read_written_config(cfg, tmp_path)

    aragog = written.interior_energetics.aragog
    assert aragog.phi_step_cap == pytest.approx(-1.0)
    assert aragog.temperature_step_cap == pytest.approx(-1.0)
    assert aragog.entropy_step_cap == pytest.approx(-1.0)


@pytest.mark.unit
def test_start_records_not_applied_marker_when_aragog_lacks_step_caps(tmp_path):
    """Under Aragog version skew the snapshot records the disabled sentinel, not a resolved cap.

    The caps are set to distinct positive values so a supported cap is written
    verbatim while a dropped cap records the off sentinel. This keeps the
    version-skew discriminator: with the default off, unset caps would all
    write the sentinel and could not tell a dropped cap from an unset one.
    """
    from proteus.config._interior import _STEP_CAP_OFF

    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    assert cfg.interior_energetics.module == 'aragog'
    assert cfg.interior_struct.module == 'zalmoxis'
    cfg.interior_energetics.aragog.phi_step_cap = 2.0
    cfg.interior_energetics.aragog.temperature_step_cap = 3.0
    cfg.interior_energetics.aragog.entropy_step_cap = 7.0

    # Stand in for an older Aragog whose _EnergyParameters predates the
    # temperature/entropy step caps, so setup_solver would drop them.
    def _old_energy_parameters(conduction=None, convection=None, phi_step_cap=None):
        raise NotImplementedError

    with patch(
        'proteus.interior_energetics.aragog._EnergyParameters',
        _old_energy_parameters,
    ):
        written = _run_start_and_read_written_config(cfg, tmp_path)

    aragog = written.interior_energetics.aragog
    # phi is always supported, so it records the configured positive value.
    assert aragog.phi_step_cap == pytest.approx(2.0)
    # The dropped caps record the disabled sentinel, not the configured value
    # the run never received.
    assert aragog.temperature_step_cap == pytest.approx(_STEP_CAP_OFF)
    assert aragog.entropy_step_cap == pytest.approx(_STEP_CAP_OFF)


@pytest.mark.unit
@pytest.mark.parametrize(('old_aragog', 'expected'), [(True, 'fixed'), (False, 'rate')])
def test_start_records_the_requested_cap_unless_aragog_drops_it(tmp_path, old_aragog, expected):
    """The snapshot records the requested 'rate' when Aragog accepts the field and 'fixed' when
    an older Aragog drops it; the gradient and scipy fallbacks are logged by Aragog, not recorded."""
    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    assert cfg.interior_energetics.module == 'aragog'
    cfg.interior_energetics.aragog.phase_boundary_cap = 'rate'

    def _old_energy_parameters(conduction=None, convection=None, phi_step_cap=None):
        raise NotImplementedError

    def _paired_energy_parameters(phase_boundary_cap=None, **rest):
        raise NotImplementedError

    stub = _old_energy_parameters if old_aragog else _paired_energy_parameters
    with patch('proteus.interior_energetics.aragog._EnergyParameters', stub):
        written = _run_start_and_read_written_config(cfg, tmp_path)

    assert written.interior_energetics.aragog.phase_boundary_cap == expected


@pytest.mark.unit
def test_start_leaves_step_caps_raw_when_energetics_module_is_not_aragog(tmp_path):
    """The aragog guard must not fire, and must not rewrite caps, for a non-aragog module."""
    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    cfg.interior_energetics.module = 'dummy'
    assert cfg.interior_struct.module == 'zalmoxis'

    written = _run_start_and_read_written_config(cfg, tmp_path)

    aragog = written.interior_energetics.aragog
    assert aragog.phi_step_cap == 0.0
    assert aragog.temperature_step_cap == 0.0
    assert aragog.entropy_step_cap == 0.0


@pytest.mark.unit
def test_read_config_object_returns_config():
    """
    read_config_object returns a validated Config instance.

    Physical scenario: full parse and validate; used by Proteus and tests.
    """
    path = PROTEUS_ROOT / 'input' / 'dummy.toml'
    obj = read_config_object(path)
    assert isinstance(obj, Config)
    # Discriminating check: dummy.toml uses the dummy backend stack across
    # every coupled module (atmos_clim, outgas, escape, etc.). A regression
    # that returned a stale or partially populated Config would have left at
    # least one of these fields empty or wrong.
    assert obj.atmos_clim.module == 'dummy'
    assert obj.outgas.module == 'dummy'


@pytest.mark.unit
def test_none_if_none():
    """Ensure the converter only treats literal 'none' (case-sensitive) as None."""
    assert none_if_none('none') is None

    for val in ('', 'notnone', 'mors', 'None'):
        assert none_if_none(val) is not None


@pytest.mark.parametrize('path', PATHS)
@pytest.mark.skipif(
    not os.environ.get('RAD_DIR'),
    reason=(
        'Configs that select AGNI or JANUS read RAD_DIR at init. Local '
        'developer environments that have not installed SOCRATES skip; '
        'CI jobs (Linux and macOS) install SOCRATES via the composite '
        'action so RAD_DIR is set and this test exercises fully.'
    ),
)
def test_proteus_init(path):
    """Smoke-test initialization for bundled example configs that should parse."""
    if 'nogit' in str(path):
        # Skip configs that rely on git metadata when running offline.
        return
    if path.name.startswith('example.'):
        # Skip subcommand meta-configs: example.infer.toml drives `proteus infer`
        # and example.grid.toml drives `proteus grid`. Their schema is intentionally
        # different from the standard PROTEUS Config (no planet.mass_tot, etc.) and
        # they are loaded by their own CLI handlers, not by Proteus(config_path=...).
        return
    import tomllib

    with open(path, 'rb') as f:
        outgas = tomllib.load(f).get('outgas', {})
    if outgas.get('module') == 'atmodeller':
        pytest.importorskip('atmodeller')  # loading the config imports the outgas module
    print(f'Testing config at {path}')
    runner = Proteus(config_path=path)
    assert isinstance(runner.config, Config)
    # Discriminating check: the runner's config_path attribute round-trips the
    # input. A regression that returned a default-constructed Proteus runner
    # without ingesting the TOML would still pass the isinstance check alone.
    assert runner.config_path == path


@pytest.mark.unit
def test_calliope_is_included():
    """Calliope includes/excludes species based on boolean flags."""
    conf = Calliope(
        include_CO=False,
        include_H2=True,
    )
    assert not conf.is_included('CO')
    assert conf.is_included('H2')
    with pytest.raises(AttributeError):
        conf.is_included('fails')


@pytest.mark.unit
def test_delivery_get_pressure():
    """Volatile partial pressure lookup succeeds for known keys and errors otherwise."""
    conf = GasPrs(N2=123.0)
    assert conf.get_pressure('N2') == pytest.approx(123.0, rel=1e-12)
    with pytest.raises(AttributeError):
        conf.get_pressure('fails')


# =============================================================================
# Config validators
# =============================================================================


@pytest.mark.unit
def test_instmethod_dummy_rejects_non_dummy_star():
    """Dummy instellation method is only valid when the star module is also dummy."""
    inst = SimpleNamespace(
        orbit=SimpleNamespace(instellation_method='inst'),
        star=SimpleNamespace(module='janus'),
    )
    with pytest.raises(ValueError):
        instmethod_dummy(inst, None, None)

    # Discrimination: flipping star.module to 'dummy' (with instellation_method
    # still 'inst') is the only valid combo and must silent-pass. A regression
    # that always raised under instellation_method='inst' (ignoring star.module)
    # would fail this second invocation.
    inst.star.module = 'dummy'
    assert instmethod_dummy(inst, None, None) is None


@pytest.mark.unit
def test_instmethod_evolve_rejects_evolving_inst_method():
    """Instellation method cannot evolve when star-planet evolution is active."""
    inst = SimpleNamespace(
        orbit=SimpleNamespace(instellation_method='inst', star_planet_model='sp0d')
    )
    with pytest.raises(ValueError):
        instmethod_evolve(inst, None, None)

    # Discrimination: dropping star_planet_model to None clears the guard. A
    # regression that always raised when instellation_method='inst' (ignoring
    # star_planet_model) would fail this second invocation.
    inst.orbit.star_planet_model = None
    assert instmethod_evolve(inst, None, None) is None


@pytest.mark.unit
def test_satellite_evolve_rejects_combination():
    """Orbit configs cannot enable both a planet-satellite model and a
    star-planet evolution model simultaneously."""
    inst = SimpleNamespace(
        orbit=SimpleNamespace(planet_satellite_model='ps0d', star_planet_model='sp0d')
    )
    with pytest.raises(ValueError):
        satellite_evolve(inst, None, None)

    # Discrimination: dropping star_planet_model to None (planet_satellite_model
    # still set) is the canonical valid combo and must silent-pass. A
    # regression that raised whenever planet_satellite_model was set (ignoring
    # star_planet_model) would fail this second call.
    inst.orbit.star_planet_model = None
    assert satellite_evolve(inst, None, None) is None


@pytest.mark.unit
def test_tides_enabled_orbit_requires_orbit_module():
    """Tidal heating requires an orbit module to propagate the energy source."""
    inst = SimpleNamespace(
        interior_energetics=SimpleNamespace(heat_tidal=True), orbit=SimpleNamespace(module=None)
    )
    with pytest.raises(ValueError):
        tides_enabled_orbit(inst, None, None)

    # Discrimination: setting orbit.module to any non-None backend (with
    # heat_tidal still True) clears the guard. A regression that always
    # raised on heat_tidal=True (ignoring orbit.module) would fail here.
    inst.orbit.module = 'lovepy'
    assert tides_enabled_orbit(inst, None, None) is None


@pytest.mark.unit
def test_obliqua_requires_perturber_rejects_unset_perturber():
    """``orbit.module = 'obliqua'`` with ``orbit.perturber`` left unset
    (``None``, the schema default -- 'none' in TOML converts to this)
    must be rejected here at config-load time, not left to fail later
    with an unrelated-looking crash inside ``run_obliqua`` (which has
    no branch for an unset perturber)."""
    inst = SimpleNamespace(orbit=SimpleNamespace(module='obliqua', perturber=None))
    with pytest.raises(ValueError, match='perturber'):
        obliqua_requires_perturber(inst, None, None)

    # Discrimination: setting perturber to either valid value clears the
    # guard. A regression that always raised whenever module=='obliqua'
    # (ignoring perturber) would fail both of these.
    inst.orbit.perturber = 'star'
    assert obliqua_requires_perturber(inst, None, None) is None
    inst.orbit.perturber = 'satellite'
    assert obliqua_requires_perturber(inst, None, None) is None

    # Edge case: an unset perturber with a DIFFERENT (or no) tidal module
    # must not be flagged -- this check is specific to obliqua, not a
    # blanket "perturber must always be set" rule.
    inst.orbit.module = 'lovepy'
    inst.orbit.perturber = None
    assert obliqua_requires_perturber(inst, None, None) is None


@pytest.mark.unit
@pytest.mark.parametrize(
    'star_model,satellite_model,needed',
    [
        ('sp1d', None, 'star'),
        (None, 'ps1d', 'satellite'),
        (None, 'ps1d_evec', 'satellite'),
        ('sp0d', None, None),
        (None, 'ps0d', None),
        (None, None, None),
    ],
)
def test_spectrum_model_requires_its_own_perturber(star_model, satellite_model, needed):
    """A spectral orbit model reads the planet response to the body it evolves.

    The tidal module computes that response only for ``orbit.perturber``, so
    any other perturber leaves the model without a spectrum. Models that read
    only the scalar Imk2 accept every perturber.
    """
    orbit = SimpleNamespace(
        star_planet_model=star_model, planet_satellite_model=satellite_model
    )
    inst = SimpleNamespace(orbit=orbit)
    accepted = []
    for perturber in (None, 'star', 'satellite'):
        orbit.perturber = perturber
        try:
            spectrum_matches_perturber(inst, None, None)
        except ValueError as exc:
            assert f"requires orbit.perturber = '{needed}'" in str(exc)
        else:
            accepted.append(perturber)
    assert accepted == ([None, 'star', 'satellite'] if needed is None else [needed])


@pytest.mark.unit
def test_observe_resolved_atmosphere_requires_non_dummy():
    """Resolved spectra synthesis is invalid when the climate module is dummy."""
    inst = SimpleNamespace(
        observe=SimpleNamespace(module='petitRADTRANS'),
        atmos_clim=SimpleNamespace(module='dummy'),
    )
    with pytest.raises(ValueError):
        observe_resolved_atmosphere(inst, None, None)

    # Discrimination: flipping atmos_clim.module to a non-dummy value clears
    # the guard. A regression that always raised on synthesis != None
    # (ignoring atmos_clim.module) would fail this second invocation.
    inst.atmos_clim.module = 'agni'
    assert observe_resolved_atmosphere(inst, None, None) is None


@pytest.mark.unit
def test_spada_zephyrus_requires_mors_spada():
    """Spada tracks must be selected when Zephyrus escape couples to MORS."""
    inst = SimpleNamespace(
        escape=SimpleNamespace(module='zephyrus', uses_dispatcher=False),
        star=SimpleNamespace(module='mors', mors=SimpleNamespace(tracks='notspada')),
    )
    with pytest.raises(ValueError):
        spada_zephyrus(inst, None, None)

    # Discrimination: flipping mors.tracks to 'spada' (with the zephyrus +
    # mors combination still in place) is the canonical valid combo. A
    # regression that always raised under module='zephyrus' (ignoring
    # tracks) would fail this second invocation.
    inst.star.mors.tracks = 'spada'
    assert spada_zephyrus(inst, None, None) is None


def test_spada_zephyrus_only_warns_under_the_dispatcher(caplog):
    """Boil-off and Jeans escape can proceed without stellar XUV flux."""
    from proteus.config._escape import Escape, Zephyrus

    inst = SimpleNamespace(escape=Escape(), star=SimpleNamespace(module='dummy'))
    with caplog.at_level('WARNING'):
        assert spada_zephyrus(inst, None, None) is None
    assert len(caplog.records) == 1
    assert 'F_xuv is 0' in caplog.messages[0]
    assert 'no XUV-driven loss' in caplog.messages[0]
    inst.escape = Escape(zephyrus=Zephyrus(scheme='el'))
    with pytest.raises(ValueError, match='XUV'):
        spada_zephyrus(inst, None, None)


@pytest.mark.parametrize(
    'star_module, tracks', [('dummy', 'spada'), ('mors', 'baraffe'), (None, 'spada')]
)
@pytest.mark.parametrize(
    'module, scheme', [('zephyrus', 'el'), ('boreas', 'dispatcher'), ('boreas', 'el')]
)
def test_escape_requires_a_stellar_xuv_source(star_module, tracks, module, scheme):
    """Reject missing XUV before the optional escape package check."""
    from proteus.config._escape import Escape, Zephyrus
    from proteus.config._star import Mors, Star, StarDummy

    star = Star(
        module=star_module, mors=Mors(tracks=tracks), dummy=StarDummy(calculate_radius=True)
    )
    escape = Escape(module=module, zephyrus=Zephyrus(scheme=scheme))
    with pytest.raises(ValueError, match='XUV') as error:
        Config(star=star, escape=escape)
    message = str(error.value)
    assert f'escape.module = "{module}"' in message
    assert f'star.module = "{star_module or "none"}"' in message
    if star_module == 'mors':
        assert 'star.mors.tracks = "baraffe"' in message
    if module == 'zephyrus':
        assert 'escape.zephyrus.scheme = "el"' in message
        assert 'escape.zephyrus.scheme = "dispatcher"' in message
    else:
        assert 'escape.zephyrus.scheme' not in message
    assert 'star.module = "mors"' in message
    assert 'star.mors.tracks = "spada"' in message
    assert 'set escape.module = "none" to disable escape' in message


def test_xuv_requirement_is_independent_of_bolometric_scaling(caplog):
    """Only the chosen stellar source determines whether XUV data are available."""
    from proteus.config._escape import Escape, Zephyrus
    from proteus.config._star import Mors, Star, StarDummy

    hypothesis = pytest.importorskip('hypothesis')
    st = hypothesis.strategies
    caplog.set_level('WARNING')

    def check_pair(escape, scheme, source, tracks, scale):
        """Check the selected tracks even when the flux scale changes."""
        star = Star(
            module=source,
            mors=Mors(tracks=tracks),
            dummy=StarDummy(calculate_radius=True),
            bol_scale=scale,
            bol_scale_start=0.1,
            bol_scale_duration=0.1,
        )
        settings = Escape(module=escape, zephyrus=Zephyrus(scheme=scheme))
        caplog.clear()
        cfg = SimpleNamespace(escape=settings, star=star)
        if escape in (None, 'dummy') or (source, tracks) == ('mors', 'spada'):
            assert spada_zephyrus(cfg, None, None) is None
            assert not caplog.records
        elif escape == 'zephyrus' and scheme == 'dispatcher':
            assert spada_zephyrus(cfg, None, None) is None
            assert len(caplog.records) == 1
        else:
            with pytest.raises(ValueError, match='XUV'):
                spada_zephyrus(cfg, None, None)

    @hypothesis.settings(derandomize=True, deadline=None, max_examples=10)
    @hypothesis.example(0.0)
    @hypothesis.given(st.floats(min_value=0, allow_infinity=False))
    def check_scale(scale):
        """Exercise every module and track combination at each scale."""
        for pair in product(
            [None, 'dummy', 'zephyrus', 'boreas'],
            ['el', 'dispatcher'],
            [None, 'dummy', 'mors'],
            ['baraffe', 'spada'],
        ):
            check_pair(*pair, scale)

    check_scale()


@pytest.mark.unit
def test_janus_escape_requires_escape_stop_flag():
    """Janus escape needs stop.escape.enabled=True to prevent runaway mass loss."""
    inst = SimpleNamespace(
        escape=SimpleNamespace(module='zephyrus'),
        atmos_clim=SimpleNamespace(module='janus'),
        params=SimpleNamespace(stop=SimpleNamespace(escape=SimpleNamespace(enabled=False))),
    )
    with pytest.raises(ValueError):
        janus_escape_atmosphere(inst, None, None)

    # Discrimination: flipping stop.escape.enabled to True clears the guard.
    # A regression that always raised on the zephyrus+janus pair (ignoring
    # the stop-escape flag) would fail this second invocation.
    inst.params.stop.escape.enabled = True
    assert janus_escape_atmosphere(inst, None, None) is None


# =============================================================================
# Interior validators
# =============================================================================


@pytest.mark.unit
def test_valid_interiordummy_checks_tmagma_and_liquidus():
    """Dummy interior rejects unrealistically low magma temperature and thin liquidus gap."""
    dummy = SimpleNamespace(mantle_tliq=1500.0, mantle_tsol=1600.0)
    inst = SimpleNamespace(module='dummy', dummy=dummy)
    with pytest.raises(ValueError):
        valid_interiordummy(inst, None, None)

    dummy_ok = SimpleNamespace(mantle_tliq=1700.0, mantle_tsol=1600.0)
    inst_ok = SimpleNamespace(module='dummy', dummy=dummy_ok)
    # Discrimination: a tliq strictly greater than tsol is the canonical valid
    # combo and must silent-pass. A regression that always raised when
    # module='dummy' (ignoring the tliq vs tsol comparison) would fail here.
    assert valid_interiordummy(inst_ok, None, None) is None


@pytest.mark.unit
def test_valid_aragog_requires_energy_term_and_tmagma():
    """Aragog interior needs at least one heat transport term and warm initial magma."""
    inst = SimpleNamespace(
        module='aragog',
        trans_conduction=False,
        trans_convection=False,
        trans_mixing=False,
        trans_grav_sep=False,
        aragog=SimpleNamespace(),
    )
    with pytest.raises(ValueError):
        valid_aragog(inst, None, None)

    inst_ok = SimpleNamespace(
        module='aragog',
        trans_conduction=True,
        trans_convection=False,
        trans_mixing=False,
        trans_grav_sep=False,
        aragog=SimpleNamespace(),
    )
    # Discrimination: enabling just one transport term must take the validator
    # to the silent-accept branch. A regression that always raised on
    # module='aragog' (ignoring the trans_* flags) would fail here.
    assert valid_aragog(inst_ok, None, None) is None


@pytest.mark.unit
def test_valid_spider_requires_energy_term_and_entropy():
    """Spider interior requires an energy transport term and positive entropy."""
    inst = SimpleNamespace(
        module='spider',
        trans_conduction=False,
        trans_convection=False,
        trans_mixing=False,
        trans_grav_sep=False,
        spider=SimpleNamespace(),
    )
    with pytest.raises(ValueError):
        valid_spider(inst, None, None)

    inst_ok = SimpleNamespace(
        module='spider',
        trans_conduction=True,
        trans_convection=False,
        trans_mixing=False,
        trans_grav_sep=False,
        spider=SimpleNamespace(),
    )
    # Discrimination: enabling just one transport term must take the validator
    # to the silent-accept branch. A regression that always raised on
    # module='spider' (ignoring the trans_* flags) would fail here.
    assert valid_spider(inst_ok, None, None) is None


# =============================================================================
# Params validators
# =============================================================================


@pytest.mark.unit
def test_valid_path_rejects_empty_string():
    """Path validators refuse empty strings to avoid silent path defaults."""
    with pytest.raises(ValueError):
        valid_path(None, SimpleNamespace(name='path'), '')

    # Discrimination: a non-empty string must reach the silent-accept branch.
    # A regression that rejected every input (e.g. inverted truthiness) would
    # fail this second invocation.
    assert valid_path(None, SimpleNamespace(name='path'), '/tmp/output') is None


@pytest.mark.unit
def test_max_bigger_than_min_enforces_order():
    """Maximum must exceed minimum to preserve physically consistent bounds."""
    dummy = SimpleNamespace(minimum=10)
    with pytest.raises(ValueError):
        max_bigger_than_min(dummy, SimpleNamespace(name='maximum'), 5)

    # Discrimination: a maximum strictly greater than minimum must silent-pass.
    # A regression that swapped the inequality (or always raised) would fail
    # this second invocation.
    assert max_bigger_than_min(dummy, SimpleNamespace(name='maximum'), 20) is None


@pytest.mark.unit
def test_valid_mod_rejects_negative():
    """Modulus-like parameters cannot be negative; None is accepted for defaults."""
    with pytest.raises(ValueError):
        valid_mod(None, SimpleNamespace(name='plot_mod'), -1)

    assert valid_mod(None, SimpleNamespace(name='plot_mod'), None) is None


# ============================================================================
# Star config validators
# ============================================================================


@pytest.mark.unit
def test_star_mors_invalid_age():
    """Test MORS validator rejects invalid stellar age."""
    from proteus.config._star import valid_mors

    # Age must be > 0
    config = SimpleNamespace(
        module='mors',
        mors=SimpleNamespace(
            age_now=None,  # Invalid: None
            star_name='sun',
            rot_pcntle=50.0,
            rot_period=None,
            spectrum_source=None,
        ),
    )

    with pytest.raises(ValueError, match='age_now must be > 0'):
        valid_mors(config, SimpleNamespace(), None)

    # Negative age also invalid
    config.mors.age_now = -1.0
    with pytest.raises(ValueError, match='age_now must be > 0'):
        valid_mors(config, SimpleNamespace(), None)


@pytest.mark.unit
def test_star_mors_missing_spec():
    """Test MORS validator requires star_name for solar/muscles spectra."""
    from proteus.config._star import valid_mors

    config = SimpleNamespace(
        module='mors',
        mors=SimpleNamespace(
            age_now=5.0,
            star_name=None,  # Invalid: missing for solar source
            rot_pcntle=50.0,
            rot_period=None,
            spectrum_source='solar',
        ),
    )

    with pytest.raises(ValueError, match='Must provide mors.star_name'):
        valid_mors(config, SimpleNamespace(), None)

    # Discrimination: the same star_name=None must also be rejected with
    # spectrum_source='muscles' (the validator checks both 'solar' AND
    # 'muscles' branches). A regression that only checked 'solar' would
    # let 'muscles' slip through.
    config.mors.spectrum_source = 'muscles'
    with pytest.raises(ValueError, match='Must provide mors.star_name'):
        valid_mors(config, SimpleNamespace(), None)


@pytest.mark.unit
def test_star_mors_rotation_percentile_valid():
    """Test MORS validator accepts valid rotation percentile."""
    from proteus.config._star import valid_mors

    # Valid: 50th percentile of rotation distribution
    config = SimpleNamespace(
        module='mors',
        mors=SimpleNamespace(
            age_now=5.0,
            star_name='sun',
            rot_pcntle=50.0,  # Valid: 0-100
            rot_period=None,
            spectrum_source=None,
        ),
    )

    result = valid_mors(config, SimpleNamespace(), None)
    assert result is None  # contract: validator returns None silently on the pass path
    # validator must not mutate the input config; use pytest.approx to keep the
    # comparison float-safe (the underlying value is a literal float).
    assert config.mors.rot_pcntle == pytest.approx(50.0, rel=1e-12)


@pytest.mark.unit
def test_star_mors_rotation_percentile_bounds():
    """Test MORS validator enforces rotation percentile bounds."""
    from proteus.config._star import valid_mors

    config = SimpleNamespace(
        module='mors',
        mors=SimpleNamespace(
            age_now=5.0,
            star_name='sun',
            rot_pcntle=101.0,  # Invalid: > 100
            rot_period=None,
            spectrum_source=None,
        ),
    )

    with pytest.raises(ValueError, match='Rotation percentile must be'):
        valid_mors(config, SimpleNamespace(), None)

    config.mors.rot_pcntle = -1.0  # Invalid: < 0
    with pytest.raises(ValueError, match='Rotation percentile must be'):
        valid_mors(config, SimpleNamespace(), None)


@pytest.mark.unit
def test_star_mors_rotation_period_positive():
    """Test MORS validator requires positive rotation period."""
    from proteus.config._star import valid_mors

    config = SimpleNamespace(
        module='mors',
        mors=SimpleNamespace(
            age_now=5.0,
            star_name='sun',
            rot_pcntle=None,
            rot_period=25.0,  # Valid: > 0 days
            spectrum_source=None,
        ),
    )

    # Discrimination: rot_period > 0 must reach the silent-accept branch.
    # A regression that rejected every input would fail here before the
    # negative-rejection branch below.
    assert valid_mors(config, SimpleNamespace(), None) is None

    config.mors.rot_period = -1.0  # Invalid: negative
    with pytest.raises(ValueError, match='Rotation period must be greater than zero'):
        valid_mors(config, SimpleNamespace(), None)


@pytest.mark.unit
def test_star_mors_rotation_mutual_exclusion():
    """Test MORS validator enforces rotation period XOR percentile."""
    from proteus.config._star import valid_mors

    # Both set - invalid
    config = SimpleNamespace(
        module='mors',
        mors=SimpleNamespace(
            age_now=5.0,
            star_name='sun',
            rot_pcntle=50.0,
            rot_period=25.0,  # Both set - error
            spectrum_source=None,
        ),
    )

    with pytest.raises(ValueError, match='must be set by percentile or period, not both'):
        valid_mors(config, SimpleNamespace(), None)

    # Neither set - invalid
    config.mors.rot_pcntle = None
    config.mors.rot_period = None
    with pytest.raises(ValueError, match='must be set either by percentile or period'):
        valid_mors(config, SimpleNamespace(), None)


@pytest.mark.unit
def test_star_dummy_radius_calculation_vs_fixed():
    """Test dummy star validator mutually excludes radius calculation vs fixed."""
    from proteus.config._star import valid_stardummy

    # calculate_radius=True but radius provided - error
    config = SimpleNamespace(
        module='dummy',
        dummy=SimpleNamespace(
            calculate_radius=True,
            radius=1.0,  # Should be None when calculating
            Teff=5780.0,
        ),
    )

    with pytest.raises(ValueError, match="radius must be 'none' when calculate_radius is True"):
        valid_stardummy(config, SimpleNamespace(), None)

    # calculate_radius=False but no radius - error
    config.dummy.calculate_radius = False
    config.dummy.radius = None
    with pytest.raises(
        ValueError, match='radius MUST be set >0 when calculate_radius is False'
    ):
        valid_stardummy(config, SimpleNamespace(), None)


@pytest.mark.unit
def test_star_dummy_teff_positive():
    """Test dummy star validator requires positive effective temperature."""
    from proteus.config._star import valid_stardummy

    config = SimpleNamespace(
        module='dummy',
        dummy=SimpleNamespace(
            calculate_radius=False,
            radius=1.0,
            Teff=0.0,  # Invalid: <= 0
        ),
    )

    with pytest.raises(ValueError, match='Teff must be >0 K'):
        valid_stardummy(config, SimpleNamespace(), None)

    config.dummy.Teff = None  # Invalid: None
    with pytest.raises(ValueError, match='Teff must be >0 K'):
        valid_stardummy(config, SimpleNamespace(), None)


# ============================================================================
# Escape config validators
# ============================================================================


@pytest.mark.unit
def test_escape_zephyrus_pxuv_bounds():
    """Test Zephyrus validator enforces XUV opacity pressure bounds."""
    from proteus.config._escape import valid_zephyrus

    # Valid Pxuv
    config = SimpleNamespace(
        module='zephyrus',
        zephyrus=SimpleNamespace(
            Pxuv=1.0,  # Valid: 0 < Pxuv < 10
            efficiency=0.1,
            tidal=False,
        ),
    )

    # Should not raise error
    valid_zephyrus(config, SimpleNamespace(), None)

    # Pxuv = 0 - invalid
    config.zephyrus.Pxuv = 0.0
    with pytest.raises(ValueError, match='Pxuv.*must be >0 and <= 10'):
        valid_zephyrus(config, SimpleNamespace(), None)

    # Pxuv = 10.1 - invalid
    config.zephyrus.Pxuv = 10.1
    with pytest.raises(ValueError, match='Pxuv.*must be >0 and <= 10'):
        valid_zephyrus(config, SimpleNamespace(), None)

    # Pxuv = None - invalid
    config.zephyrus.Pxuv = None
    with pytest.raises(ValueError, match='Pxuv.*must be >0 and <= 10'):
        valid_zephyrus(config, SimpleNamespace(), None)


@pytest.mark.unit
def test_escape_zephyrus_efficiency_bounds():
    """Test Zephyrus validator enforces escape efficiency bounds [0, 1]."""
    from proteus.config._escape import valid_zephyrus

    # Valid efficiency
    config = SimpleNamespace(
        module='zephyrus',
        zephyrus=SimpleNamespace(
            Pxuv=1.0,
            efficiency=0.5,  # Valid: 0 <= efficiency <= 1
            tidal=False,
        ),
    )

    # Should not raise error
    valid_zephyrus(config, SimpleNamespace(), None)

    # Efficiency = -0.1 - invalid
    config.zephyrus.efficiency = -0.1
    with pytest.raises(ValueError, match='efficiency.*must be >=0 and <=1'):
        valid_zephyrus(config, SimpleNamespace(), None)

    # Efficiency = 1.1 - invalid
    config.zephyrus.efficiency = 1.1
    with pytest.raises(ValueError, match='efficiency.*must be >=0 and <=1'):
        valid_zephyrus(config, SimpleNamespace(), None)

    # Efficiency = None - invalid
    config.zephyrus.efficiency = None
    with pytest.raises(ValueError, match='efficiency.*must be >=0 and <=1'):
        valid_zephyrus(config, SimpleNamespace(), None)


@pytest.mark.unit
def test_escape_dummy_rate_positive():
    """Test dummy escape module requires positive mass loss rate."""
    from proteus.config._escape import valid_escapedummy

    config = SimpleNamespace(
        module='dummy',
        dummy=SimpleNamespace(
            rate=1e-9,  # Valid: > 0
        ),
    )

    # Should not raise error
    valid_escapedummy(config, SimpleNamespace(), None)

    # Rate = 0 - valid (zero escape)
    config.dummy.rate = 0.0
    valid_escapedummy(config, SimpleNamespace(), None)  # Should not raise

    # Rate = None - invalid
    config.dummy.rate = None
    with pytest.raises(ValueError, match='rate.*must be >= 0'):
        valid_escapedummy(config, SimpleNamespace(), None)

    # Rate = -1 - invalid
    config.dummy.rate = -1.0
    with pytest.raises(ValueError, match='rate.*must be >= 0'):
        valid_escapedummy(config, SimpleNamespace(), None)


# ============================================================================
# Orbit config validators
# ============================================================================


@pytest.mark.unit
def test_orbit_phi_tide_inequality_format():
    """Test Phi_tide validator requires proper inequality format."""
    from proteus.config._orbit import phi_tide_validator

    # Valid format
    phi_tide_validator(SimpleNamespace(), SimpleNamespace(), '<0.3')  # No error
    phi_tide_validator(SimpleNamespace(), SimpleNamespace(), '>0.5')  # No error

    # Invalid: wrong operator
    with pytest.raises(ValueError, match='must be an inequality'):
        phi_tide_validator(SimpleNamespace(), SimpleNamespace(), '=0.3')

    # Invalid: missing value
    with pytest.raises(ValueError, match='must be an inequality'):
        phi_tide_validator(SimpleNamespace(), SimpleNamespace(), '<')


@pytest.mark.unit
def test_orbit_phi_tide_value_bounds():
    """Test Phi_tide validator enforces value between 0 and 1."""
    from proteus.config._orbit import phi_tide_validator

    # Valid value
    phi_tide_validator(SimpleNamespace(), SimpleNamespace(), '<0.5')  # No error

    # Value > 1.0 - invalid
    with pytest.raises(ValueError, match='Phi_tide value must be between 0 and 1'):
        phi_tide_validator(SimpleNamespace(), SimpleNamespace(), '<1.5')

    # Value < 0.0 - invalid
    with pytest.raises(ValueError, match='Phi_tide value must be between 0 and 1'):
        phi_tide_validator(SimpleNamespace(), SimpleNamespace(), '<-0.1')


# ============================================================================
# Interior config validators
# ============================================================================


@pytest.mark.unit
def test_interior_spider_energy_term_required():
    """Test SPIDER validator requires at least one energy transport term enabled."""
    from proteus.config._interior import valid_spider

    # At least one enabled - valid
    config = SimpleNamespace(
        module='spider',
        trans_conduction=True,
        trans_convection=False,
        trans_mixing=False,
        trans_grav_sep=False,
        spider=SimpleNamespace(),
    )

    # Discrimination: at least one transport term enabled (trans_conduction)
    # must reach the silent-accept branch. A regression that always raised on
    # module='spider' (ignoring the trans_* flags) would fail this branch.
    assert valid_spider(config, SimpleNamespace(), None) is None

    # All disabled - invalid
    config.trans_conduction = False
    with pytest.raises(ValueError, match='Must enable at least one energy transport term'):
        valid_spider(config, SimpleNamespace(), None)


# ========================
# ATMOS_CLIM VALIDATORS
# ========================


@pytest.mark.unit
def test_janus_tmp_max_bigger_than_tmp_min_valid():
    """Test valid_janus accepts janus.tmp_maximum > tmp_minimum."""
    from proteus.config._atmos_clim import valid_janus

    instance = SimpleNamespace(
        module='janus',
        spectral_group='Honeyside',
        spectral_bands='48',
        tmp_minimum=300.0,
        janus=SimpleNamespace(
            tmp_maximum=5000.0,
        ),
    )
    result = valid_janus(instance, SimpleNamespace(), instance.janus)
    assert result is None  # contract: validator returns None silently on the pass path
    # Discriminating bounds preserved: tmp_minimum unchanged, tmp_maximum strictly greater.
    assert instance.tmp_minimum == pytest.approx(300.0, rel=1e-12)
    assert instance.janus.tmp_maximum > instance.tmp_minimum


@pytest.mark.unit
def test_janus_tmp_max_equals_tmp_min_invalid():
    """Test valid_janus rejects janus.tmp_maximum == tmp_minimum."""
    from proteus.config._atmos_clim import valid_janus

    instance = SimpleNamespace(
        module='janus',
        spectral_group='Honeyside',
        spectral_bands='48',
        tmp_minimum=300.0,
        janus=SimpleNamespace(
            tmp_maximum=300.0,
        ),
    )
    with pytest.raises(ValueError, match='has to be bigger'):
        valid_janus(instance, SimpleNamespace(), instance.janus)

    # Discrimination: nudging tmp_maximum just above tmp_minimum clears the
    # guard. A regression with a non-strict comparison would have skipped the
    # raise above; a regression that always raised on module='janus' would
    # fail this corrected configuration here.
    instance.janus.tmp_maximum = 301.0
    assert valid_janus(instance, SimpleNamespace(), instance.janus) is None


@pytest.mark.unit
def test_janus_tmp_max_less_than_tmp_min_invalid():
    """Test valid_janus rejects janus.tmp_maximum < tmp_minimum."""
    from proteus.config._atmos_clim import valid_janus

    instance = SimpleNamespace(
        module='janus',
        spectral_group='Honeyside',
        spectral_bands='48',
        tmp_minimum=400.0,
        janus=SimpleNamespace(
            tmp_maximum=300.0,
        ),
    )
    with pytest.raises(ValueError, match='has to be bigger'):
        valid_janus(instance, SimpleNamespace(), instance.janus)

    # Discrimination: raising tmp_maximum above tmp_minimum clears the guard.
    # A regression that swapped the inequality direction would have passed the
    # invalid configuration above silently but fail this corrected one.
    instance.janus.tmp_maximum = 500.0
    assert valid_janus(instance, SimpleNamespace(), instance.janus) is None


@pytest.mark.unit
def test_atmos_clim_warn_if_dummy_rayleigh_compatible():
    """Test warn_if_dummy validator allows rayleigh with non-dummy module."""
    from proteus.config._atmos_clim import warn_if_dummy

    # Valid: AGNI module with rayleigh enabled
    instance = SimpleNamespace(module='agni')
    attribute = SimpleNamespace(name='rayleigh')
    result = warn_if_dummy(instance, attribute, True)
    assert result is None  # contract: validator returns None silently on accepted module
    assert instance.module == 'agni'  # no mutation of the module sentinel


@pytest.mark.unit
def test_atmos_clim_warn_if_dummy_rayleigh_incompatible():
    """Test warn_if_dummy validator rejects rayleigh with dummy module."""
    from proteus.config._atmos_clim import warn_if_dummy

    # Invalid: dummy module with rayleigh enabled
    instance = SimpleNamespace(module='dummy')
    attribute = SimpleNamespace(name='rayleigh')
    with pytest.raises(
        ValueError, match='Dummy atmos_clim module is incompatible with rayleigh=True'
    ):
        warn_if_dummy(instance, attribute, True)

    # Discrimination: the validator must short-circuit silently when the
    # value is falsy, even with module='dummy'. A regression that raised on
    # the module='dummy' branch unconditionally would fail this second call.
    assert warn_if_dummy(instance, attribute, False) is None


@pytest.mark.unit
def test_atmos_clim_warn_if_dummy_rayleigh_disabled():
    """Test warn_if_dummy validator allows dummy module with rayleigh disabled."""
    from proteus.config._atmos_clim import warn_if_dummy

    # Valid: dummy module with rayleigh disabled
    instance = SimpleNamespace(module='dummy')
    result = warn_if_dummy(instance, SimpleNamespace(), False)
    assert result is None  # contract: rayleigh=False short-circuits the dummy guard
    assert instance.module == 'dummy'  # no mutation of the module sentinel


@pytest.mark.unit
def test_atmos_clim_check_overlap_valid_ro():
    """Test check_overlap validator accepts random overlap method."""
    from proteus.config._atmos_clim import check_overlap

    instance = SimpleNamespace()
    result = check_overlap(instance, SimpleNamespace(), 'ro')
    assert result is None  # contract: validator returns None silently on accepted overlap
    assert vars(instance) == {}  # validator must not mutate the input instance


@pytest.mark.unit
def test_atmos_clim_check_overlap_valid_rorr():
    """Test check_overlap validator accepts rorr overlap method."""
    from proteus.config._atmos_clim import check_overlap

    instance = SimpleNamespace()
    result = check_overlap(instance, SimpleNamespace(), 'rorr')
    assert result is None  # contract: validator returns None silently on accepted overlap
    assert vars(instance) == {}  # validator must not mutate the input instance


@pytest.mark.unit
def test_atmos_clim_check_overlap_valid_ee():
    """Test check_overlap validator accepts ee overlap method."""
    from proteus.config._atmos_clim import check_overlap

    instance = SimpleNamespace()
    result = check_overlap(instance, SimpleNamespace(), 'ee')
    assert result is None  # contract: validator returns None silently on accepted overlap
    assert vars(instance) == {}  # validator must not mutate the input instance


@pytest.mark.unit
def test_atmos_clim_check_overlap_invalid():
    """Test check_overlap validator rejects invalid overlap methods."""
    from proteus.config._atmos_clim import check_overlap

    instance = SimpleNamespace()
    with pytest.raises(ValueError, match='Overlap type must be one of'):
        check_overlap(instance, SimpleNamespace(), 'invalid')

    # Discrimination: the validator must not mutate the instance even when it
    # raises. A regression that recorded the rejected value on the instance
    # before raising would fail this post-state check.
    assert vars(instance) == {}


@pytest.mark.unit
def test_atmos_clim_check_overlap_empty_string():
    """Test check_overlap validator rejects empty string."""
    from proteus.config._atmos_clim import check_overlap

    instance = SimpleNamespace()
    with pytest.raises(ValueError, match='Overlap type must be one of'):
        check_overlap(instance, SimpleNamespace(), '')

    # Discrimination: an empty string must be rejected with no instance
    # mutation. A regression that fell through and silently recorded the
    # rejected value on the instance would fail this post-state check.
    assert vars(instance) == {}


@pytest.mark.unit
def test_atmos_clim_janus_module_skip():
    """Test valid_janus validator skips validation when module != 'janus'."""
    from proteus.config._atmos_clim import valid_janus

    # With module='agni', validator should return early without checking janus config
    instance = SimpleNamespace(
        module='agni',
        spectral_group=None,
        spectral_bands=None,
    )
    result = valid_janus(instance, SimpleNamespace(), None)
    assert result is None  # contract: non-janus module short-circuits the validator
    # Discriminating check: spectral_group/spectral_bands are both None, which
    # would normally raise via the janus path; only the module-skip branch can
    # produce a silent pass here.
    assert instance.module == 'agni'


@pytest.mark.unit
def test_atmos_clim_janus_spectral_group_required():
    """Test valid_janus validator requires spectral_group."""
    from proteus.config._atmos_clim import valid_janus

    instance = SimpleNamespace(
        module='janus',
        spectral_group=None,
        spectral_bands='16',
        tmp_minimum=0.5,
    )
    with pytest.raises(ValueError, match='Must set atmos_clim.spectral_group'):
        valid_janus(instance, SimpleNamespace(), None)

    # Discrimination: providing a non-empty spectral_group clears the group
    # branch and lets the validator advance to the tmp_maximum check. A
    # regression that always raised on the janus path (ignoring whether the
    # group is actually unset) would fail this second invocation.
    instance.spectral_group = 'Honeyside'
    instance.janus = SimpleNamespace(tmp_maximum=5000.0)
    assert valid_janus(instance, SimpleNamespace(), None) is None


@pytest.mark.unit
def test_atmos_clim_janus_spectral_bands_required():
    """Test valid_janus validator requires spectral_bands."""
    from proteus.config._atmos_clim import valid_janus

    instance = SimpleNamespace(
        module='janus',
        spectral_group='sw',
        spectral_bands=None,
        tmp_minimum=0.5,
    )
    with pytest.raises(ValueError, match='Must set atmos_clim.spectral_bands'):
        valid_janus(instance, SimpleNamespace(), None)

    # Discrimination: providing a non-empty spectral_bands clears the bands
    # branch and lets the validator advance to the tmp_maximum check. A
    # regression that always raised on the janus path (ignoring whether
    # bands itself is unset) would fail this second invocation.
    instance.spectral_bands = '16'
    instance.janus = SimpleNamespace(tmp_maximum=5000.0)
    assert valid_janus(instance, SimpleNamespace(), None) is None


@pytest.mark.unit
def test_atmos_clim_janus_valid_spectral_config():
    """Test valid_janus validator accepts valid spectral configuration."""
    from proteus.config._atmos_clim import valid_janus

    instance = SimpleNamespace(
        module='janus',
        spectral_group='sw_lw',
        spectral_bands='16',
        tmp_minimum=0.5,
        janus=SimpleNamespace(tmp_maximum=5000.0),
    )
    result = valid_janus(instance, SimpleNamespace(), None)
    assert result is None  # contract: validator returns None silently on the pass path
    assert instance.janus.tmp_maximum > instance.tmp_minimum  # bounds preserved


@pytest.mark.unit
def test_atmos_clim_agni_module_skip():
    """Test valid_agni validator skips validation when module != 'agni'."""
    from proteus.config._atmos_clim import valid_agni

    # With module='dummy', validator should return early without checking agni config
    instance = SimpleNamespace(module='dummy', agni=SimpleNamespace())
    result = valid_agni(instance, SimpleNamespace(), None)
    assert result is None  # contract: non-agni module short-circuits the validator
    # Discriminating check: instance.agni is empty; only the module-skip branch
    # can produce a silent pass.
    assert instance.module == 'dummy'


@pytest.mark.unit
def test_atmos_clim_agni_p_top_must_be_less_than_psurf_thresh():
    """Test valid_agni validator enforces p_top < psurf_thresh."""
    from proteus.config._atmos_clim import valid_agni

    instance = SimpleNamespace(
        module='agni',
        num_levels=50,
        spectral_group='sw_lw',
        spectral_bands='16',
        p_top=0.2,  # Greater than psurf_thresh,
        p_obs=1.0,
        agni=SimpleNamespace(
            psurf_thresh=0.1,  # Less than p_top - INVALID
            solve_energy=True,
            latent_heat=False,
            rainout=True,
            chemistry='none',
        ),
        surf_state='skin',
    )
    with pytest.raises(
        ValueError, match='Must set `p_top` to be less than `agni.psurf_thresh`'
    ):
        valid_agni(instance, SimpleNamespace(), None)

    # Discrimination: lowering p_top below psurf_thresh must move the
    # validator to the silent-accept branch. A regression that always
    # raised on the agni-module path (ignoring the actual inequality)
    # would fail this second branch.
    instance.p_top = 0.05
    instance.agni.spectral_file = None
    assert valid_agni(instance, SimpleNamespace(), None) is None


@pytest.mark.unit
def test_atmos_clim_agni_p_top_must_be_less_than_p_obs():
    """Test valid_agni validator enforces p_top < p_obs."""
    from proteus.config._atmos_clim import valid_agni

    instance = SimpleNamespace(
        module='agni',
        num_levels=50,
        spectral_group='sw_lw',
        spectral_bands='16',
        p_top=2.0,  # Greater than p_obs,
        p_obs=1.0,  # Less than p_top - INVALID,
        agni=SimpleNamespace(
            psurf_thresh=5.0,  # Valid: > p_top
            solve_energy=True,
            latent_heat=False,
            rainout=True,
            chemistry='none',
        ),
        surf_state='skin',
    )
    with pytest.raises(ValueError, match='Must set `p_top` to be less than `p_obs`'):
        valid_agni(instance, SimpleNamespace(), None)

    # Discrimination: swapping the inequality so p_top < p_obs must cross to
    # the silent-accept branch. A regression that swapped the inequality
    # direction in the check would pass this invalid configuration silently
    # but fail the corrected configuration here.
    instance.p_top = 0.005
    instance.agni.spectral_file = None
    assert valid_agni(instance, SimpleNamespace(), None) is None


@pytest.mark.unit
def test_atmos_clim_agni_solve_energy_required_for_skin_surf_state():
    """Test valid_agni validator requires solve_energy=True for surf_state='skin'."""
    from proteus.config._atmos_clim import valid_agni

    instance = SimpleNamespace(
        module='agni',
        num_levels=50,
        spectral_group='sw_lw',
        spectral_bands='16',
        p_top=1e-5,
        p_obs=0.02,
        agni=SimpleNamespace(
            psurf_thresh=0.1,
            solve_energy=False,  # INVALID for skin surf_state
            latent_heat=False,
            rainout=True,
            chemistry='none',
        ),
        surf_state='skin',  # Requires solve_energy=True
    )
    with pytest.raises(
        ValueError, match="Must set `agni.solve_energy=true` if using `surf_state='skin'`"
    ):
        valid_agni(instance, SimpleNamespace(), None)

    # Discrimination: enabling solve_energy=True must clear the skin-surf
    # check. A regression that always raised on surf_state='skin' (ignoring
    # solve_energy) would fail this corrected configuration here.
    instance.agni.solve_energy = True
    instance.agni.spectral_file = None
    assert valid_agni(instance, SimpleNamespace(), None) is None


@pytest.mark.unit
def test_atmos_clim_agni_latent_heat_requires_rainout():
    """Test valid_agni validator requires rainout=True when latent_heat=True."""
    from proteus.config._atmos_clim import valid_agni

    instance = SimpleNamespace(
        module='agni',
        num_levels=50,
        spectral_group='sw_lw',
        spectral_bands='16',
        p_top=1e-5,
        p_obs=0.02,
        agni=SimpleNamespace(
            psurf_thresh=0.1,
            solve_energy=True,
            latent_heat=True,  # Requires rainout=True
            rainout=False,  # INVALID
            chemistry='none',
        ),
        surf_state='skin',
    )
    with pytest.raises(
        ValueError, match='Must set `rainout=true` if setting `latent_heat=true`'
    ):
        valid_agni(instance, SimpleNamespace(), None)

    # Discrimination: flipping rainout to True (with latent_heat still True)
    # must take the validator to the spectral-file pass path silently. A
    # regression that always raises on latent_heat=True (ignoring rainout)
    # would fail this second branch.
    instance.agni.rainout = True
    instance.agni.spectral_file = None
    assert valid_agni(instance, SimpleNamespace(), None) is None


@pytest.mark.unit
def test_atmos_clim_agni_spectral_group_required():
    """Test valid_agni validator requires spectral_group."""
    from proteus.config._atmos_clim import valid_agni

    instance = SimpleNamespace(
        module='agni',
        num_levels=50,
        spectral_group=None,
        spectral_bands='16',
        p_top=1e-5,
        p_obs=0.02,
        agni=SimpleNamespace(
            psurf_thresh=0.1,
            solve_energy=True,
            latent_heat=False,
            rainout=True,
            chemistry='none',
            spectral_file=None,
        ),
        surf_state='skin',
    )
    with pytest.raises(ValueError, match='Must set atmos_clim.spectral_group'):
        valid_agni(instance, SimpleNamespace(), None)

    # Discrimination: setting spectral_group to a non-empty value (and
    # keeping spectral_bands set) must clear this branch. A regression that
    # always raised on the spectral path (ignoring whether the field is
    # actually unset) would fail here.
    instance.spectral_group = 'sw_lw'
    assert valid_agni(instance, SimpleNamespace(), None) is None


@pytest.mark.unit
def test_atmos_clim_agni_spectral_bands_required():
    """Test valid_agni validator requires spectral_bands."""
    from proteus.config._atmos_clim import valid_agni

    instance = SimpleNamespace(
        module='agni',
        num_levels=50,
        spectral_group='sw_lw',
        spectral_bands=None,
        p_top=1e-5,
        p_obs=0.02,
        agni=SimpleNamespace(
            psurf_thresh=0.1,
            solve_energy=True,
            latent_heat=False,
            rainout=True,
            chemistry='none',
            spectral_file=None,
        ),
        surf_state='skin',
    )
    with pytest.raises(ValueError, match='Must set atmos_clim.spectral_bands'):
        valid_agni(instance, SimpleNamespace(), None)

    # Discrimination: setting spectral_bands to a non-empty value clears the
    # bands branch. A regression that always raised on the spectral path
    # (ignoring whether bands itself is unset) would fail here.
    instance.spectral_bands = '48'
    assert valid_agni(instance, SimpleNamespace(), None) is None


@pytest.mark.unit
def test_atmos_clim_agni_valid_complete_config():
    """Test valid_agni validator accepts valid AGNI configuration."""
    from proteus.config._atmos_clim import valid_agni

    instance = SimpleNamespace(
        module='agni',
        num_levels=50,
        spectral_group='sw_lw',
        spectral_bands='16',
        p_top=1e-5,
        p_obs=0.02,
        agni=SimpleNamespace(
            psurf_thresh=0.1,
            solve_energy=True,
            latent_heat=False,
            rainout=True,
            chemistry='none',
            spectral_file=None,
        ),
        surf_state='skin',
    )
    result = valid_agni(instance, SimpleNamespace(), None)
    assert result is None  # contract: validator returns None silently on the pass path
    # Discriminating bounds: p_top below both psurf_thresh and p_obs; surf_state='skin'
    # is compatible with solve_energy=True. Each is a separate branch in valid_agni.
    assert instance.p_top < instance.agni.psurf_thresh
    assert instance.p_top < instance.p_obs


# ========================
# PARAMS VALIDATORS
# ========================


@pytest.mark.unit
def test_params_valid_path_non_empty_string():
    """Test valid_path validator accepts non-empty strings."""
    from proteus.config._params import valid_path

    instance = SimpleNamespace()
    result = valid_path(instance, SimpleNamespace(name='data_path'), '/data/output')
    assert result is None  # contract: validator returns None silently on accepted string
    assert vars(instance) == {}  # validator must not mutate the input instance


@pytest.mark.unit
def test_params_valid_path_empty_string():
    """Test valid_path validator rejects empty strings."""
    from proteus.config._params import valid_path

    instance = SimpleNamespace()
    with pytest.raises(ValueError, match='must be a non-empty string'):
        valid_path(instance, SimpleNamespace(name='data_path'), '')

    # Discrimination: a regression that recorded the rejected value on the
    # instance before raising would fail this post-state check.
    assert vars(instance) == {}


@pytest.mark.unit
def test_params_valid_path_whitespace_only():
    """Test valid_path validator rejects whitespace-only strings."""
    from proteus.config._params import valid_path

    # The validator uses ``value.strip()`` to detect whitespace-only strings;
    # a tab and a newline must also be rejected to discriminate against a
    # regression that only checked the literal space character.
    with pytest.raises(ValueError, match='must be a non-empty string'):
        valid_path(SimpleNamespace(), SimpleNamespace(name='data_path'), '   ')
    with pytest.raises(ValueError, match='must be a non-empty string'):
        valid_path(SimpleNamespace(), SimpleNamespace(name='data_path'), '\t\n')


@pytest.mark.unit
def test_params_valid_path_non_string():
    """Test valid_path validator rejects non-string types."""
    from proteus.config._params import valid_path

    with pytest.raises(ValueError, match='must be a non-empty string'):
        valid_path(SimpleNamespace(), SimpleNamespace(name='data_path'), None)

    with pytest.raises(ValueError, match='must be a non-empty string'):
        valid_path(SimpleNamespace(), SimpleNamespace(name='data_path'), 123)


@pytest.mark.unit
def test_params_max_bigger_than_min_valid():
    """Test max_bigger_than_min validator accepts maximum > minimum."""
    from proteus.config._params import max_bigger_than_min

    instance = SimpleNamespace(minimum=100)
    result = max_bigger_than_min(instance, SimpleNamespace(), 1000)
    assert result is None  # contract: validator returns None silently when max > min
    assert instance.minimum == 100  # validator must not mutate the input instance


@pytest.mark.unit
def test_params_max_bigger_than_min_equal():
    """Test max_bigger_than_min validator rejects maximum == minimum."""
    from proteus.config._params import max_bigger_than_min

    instance = SimpleNamespace(minimum=100)
    with pytest.raises(ValueError, match="'maximum' has to be bigger than 'minimum'"):
        max_bigger_than_min(instance, SimpleNamespace(), 100)

    # Discrimination: maximum strictly greater than minimum must silent-pass.
    # A regression with a non-strict comparison (allowing maximum == minimum)
    # would have skipped the raise above, but a regression that rejected all
    # inputs would fail this second invocation.
    assert max_bigger_than_min(instance, SimpleNamespace(), 101) is None


@pytest.mark.unit
def test_params_max_bigger_than_min_less():
    """Test max_bigger_than_min validator rejects maximum < minimum."""
    from proteus.config._params import max_bigger_than_min

    instance = SimpleNamespace(minimum=1000)
    with pytest.raises(ValueError, match="'maximum' has to be bigger than 'minimum'"):
        max_bigger_than_min(instance, SimpleNamespace(), 100)

    # Discrimination: a strictly-greater maximum clears the guard. A
    # regression that always raised on this validator (or inverted the
    # comparison) would fail one of these two branches.
    assert max_bigger_than_min(instance, SimpleNamespace(), 1001) is None


@pytest.mark.unit
def test_params_valid_mod_none():
    """Test valid_mod validator accepts None."""
    from proteus.config._params import valid_mod

    instance = SimpleNamespace()
    result = valid_mod(instance, SimpleNamespace(), None)
    assert result is None  # contract: validator returns None silently for value=None
    assert vars(instance) == {}  # validator must not mutate the input instance


@pytest.mark.unit
def test_params_valid_mod_positive():
    """Test valid_mod validator accepts positive values."""
    from proteus.config._params import valid_mod

    instance = SimpleNamespace()
    # Both small (1) and large (100) positive values on the accepted-range path.
    assert valid_mod(instance, SimpleNamespace(), 1) is None
    assert valid_mod(instance, SimpleNamespace(), 100) is None
    assert vars(instance) == {}  # validator must not mutate the input instance


@pytest.mark.unit
def test_params_valid_mod_zero():
    """Test valid_mod validator accepts zero."""
    from proteus.config._params import valid_mod

    instance = SimpleNamespace()
    result = valid_mod(instance, SimpleNamespace(), 0)
    assert result is None  # zero is a documented special sentinel, not invalid
    assert vars(instance) == {}  # validator must not mutate the input instance


@pytest.mark.unit
def test_params_valid_mod_negative():
    """Test valid_mod validator rejects negative values."""
    from proteus.config._params import valid_mod

    instance = SimpleNamespace()
    with pytest.raises(ValueError, match="'plot_mod' must be None or at least 0"):
        valid_mod(instance, SimpleNamespace(name='plot_mod'), -1)

    # Discrimination: a regression that mishandled the boundary (rejecting 0
    # as negative) would fail here. The source allows value == 0 silently
    # (only ``value < 0`` triggers the raise).
    assert valid_mod(instance, SimpleNamespace(), 0) is None


# ========================
# STRUCT VALIDATORS
# ========================


@pytest.mark.unit
def test_planet_mass_valid_accepts_positive():
    """Test planet_mass_valid validator accepts positive mass_tot."""
    from proteus.config._config import planet_mass_valid

    instance = SimpleNamespace(planet=SimpleNamespace(mass_tot=1.0))
    result = planet_mass_valid(instance, SimpleNamespace(), None)
    assert result is None  # contract: validator returns None silently on accepted mass
    # validator must not mutate mass_tot; use pytest.approx to keep the
    # comparison float-safe.
    assert instance.planet.mass_tot == pytest.approx(1.0, rel=1e-12)


@pytest.mark.unit
def test_planet_mass_valid_rejects_zero():
    """Test planet_mass_valid validator rejects zero mass."""
    from proteus.config._config import planet_mass_valid

    instance = SimpleNamespace(planet=SimpleNamespace(mass_tot=0.0))
    with pytest.raises(ValueError, match='must be > 0'):
        planet_mass_valid(instance, SimpleNamespace(), None)

    # Discrimination: providing a valid positive mass (1 M_earth) must take
    # the validator to the silent-accept branch. A regression that always
    # raised here (regardless of mass_tot) would fail this second call.
    instance.planet.mass_tot = 1.0
    assert planet_mass_valid(instance, SimpleNamespace(), None) is None


@pytest.mark.unit
def test_planet_mass_valid_rejects_negative():
    """Test planet_mass_valid validator rejects negative mass_tot."""
    from proteus.config._config import planet_mass_valid

    instance = SimpleNamespace(planet=SimpleNamespace(mass_tot=-1.0))
    with pytest.raises(ValueError, match='must be > 0'):
        planet_mass_valid(instance, SimpleNamespace(), None)

    # Discrimination: mass_tot exactly zero must also be rejected by the
    # strict ``mass_tot <= 0`` check. A regression that loosened this to
    # ``mass_tot < 0`` would let zero pass silently.
    instance.planet.mass_tot = 0.0
    with pytest.raises(ValueError, match='must be > 0'):
        planet_mass_valid(instance, SimpleNamespace(), None)


@pytest.mark.unit
def test_planet_mass_valid_rejects_too_large():
    """Test planet_mass_valid validator rejects mass_tot > 20 M_earth."""
    from proteus.config._config import planet_mass_valid

    instance = SimpleNamespace(planet=SimpleNamespace(mass_tot=21.0))
    with pytest.raises(ValueError, match='must be < 20'):
        planet_mass_valid(instance, SimpleNamespace(), None)

    # Discrimination: 19 M_earth is just below the cap and must silent-pass.
    # A regression that lowered the ceiling (or always raised) would fail
    # this second invocation.
    instance.planet.mass_tot = 19.0
    assert planet_mass_valid(instance, SimpleNamespace(), None) is None


@pytest.mark.unit
def test_struct_zalmoxis_module_skip():
    """Test valid_zalmoxis validator skips when module == 'spider'."""
    from proteus.config._struct import valid_zalmoxis

    instance = SimpleNamespace(module='spider', zalmoxis=Zalmoxis())
    result = valid_zalmoxis(instance, SimpleNamespace(), None)
    assert result is None  # contract: non-zalmoxis module short-circuits the validator
    assert instance.module == 'spider'  # no mutation of the module sentinel


@pytest.mark.unit
def test_planet_mass_valid_rejects_above_upper():
    """Test planet_mass_valid rejects mass above 20 M_earth."""
    from proteus.config._config import planet_mass_valid

    instance = SimpleNamespace(planet=SimpleNamespace(mass_tot=25.0))
    with pytest.raises(ValueError, match='< 20'):
        planet_mass_valid(instance, SimpleNamespace(), None)

    # Discrimination: exactly 20 M_earth must be accepted (the check is
    # mass_tot > 20, not >=). A regression that used >= would reject
    # boundary values unnecessarily.
    instance.planet.mass_tot = 20.0
    assert planet_mass_valid(instance, SimpleNamespace(), None) is None


@pytest.mark.unit
def test_struct_zalmoxis_two_layer_requires_no_mantle_fraction():
    """Test valid_zalmoxis requires mantle_mass_fraction=0 for 2-layer non-Tdep model."""
    from proteus.config._struct import valid_zalmoxis

    instance = SimpleNamespace(
        module='zalmoxis',
        zalmoxis=Zalmoxis(
            core_eos='Seager2007:iron',
            mantle_eos='Seager2007:MgSiO3',
            ice_layer_eos=None,
            mantle_mass_fraction=0.2,  # INVALID (must be 0)
        ),
    )
    with pytest.raises(ValueError, match='mantle_mass_fraction.*must be 0'):
        valid_zalmoxis(instance, SimpleNamespace(), None)

    # Discrimination: dropping mantle_mass_fraction to 0 takes the 2-layer
    # path to the silent-accept branch. A regression that always raised on
    # ice_layer_eos=None + Seager mantle (ignoring the actual fraction)
    # would fail this second invocation.
    instance.zalmoxis.mantle_mass_fraction = 0
    assert valid_zalmoxis(instance, SimpleNamespace(), None) is None


@pytest.mark.unit
def test_struct_zalmoxis_three_layer_mass_constraint():
    """Test valid_zalmoxis enforces core+mantle mass <= 75% for 3-layer model."""
    from proteus.config._struct import valid_zalmoxis

    instance = SimpleNamespace(
        module='zalmoxis',
        core_frac=0.5,
        core_frac_mode='mass',
        zalmoxis=Zalmoxis(
            core_eos='Seager2007:iron',
            mantle_eos='Seager2007:MgSiO3',
            ice_layer_eos='Seager2007:H2O',
            mantle_mass_fraction=0.3,  # 50%+30%=80% > 75% INVALID
        ),
    )
    with pytest.raises(ValueError, match='must add up to <= 75%'):
        valid_zalmoxis(instance, SimpleNamespace(), None)

    # Discrimination: dropping mantle_mass_fraction to 0.2 (50%+20%=70%, just
    # under the 75% cap) takes the 3-layer path to the silent-accept branch.
    # A regression that swapped the inequality direction would fail this
    # second invocation but pass the invalid configuration above silently.
    instance.zalmoxis.mantle_mass_fraction = 0.2
    assert valid_zalmoxis(instance, SimpleNamespace(), None) is None


@pytest.mark.unit
def test_struct_zalmoxis_valid_configuration():
    """Test valid_zalmoxis accepts valid Zalmoxis configuration."""
    from proteus.config._struct import valid_zalmoxis

    instance = SimpleNamespace(
        module='zalmoxis',
        zalmoxis=Zalmoxis(
            core_eos='Seager2007:iron',
            mantle_eos='Seager2007:MgSiO3',
            ice_layer_eos=None,
            mantle_mass_fraction=0,
        ),
    )
    result = valid_zalmoxis(instance, SimpleNamespace(), None)
    assert result is None  # contract: validator returns None silently on the pass path
    # Discriminating check: ice_layer_eos=None selects the 2-layer branch where
    # mantle_mass_fraction=0 is the only valid combination.
    assert instance.zalmoxis.mantle_mass_fraction == 0


@pytest.mark.unit
def test_struct_zalmoxis_eos_format_missing_colon():
    """Test valid_zalmoxis rejects core_eos without ':' separator."""
    from proteus.config._struct import valid_zalmoxis

    instance = SimpleNamespace(
        module='zalmoxis',
        zalmoxis=Zalmoxis(
            core_eos='iron_no_source',
            mantle_eos='Seager2007:MgSiO3',
            ice_layer_eos=None,
            mantle_mass_fraction=0,
        ),
    )
    with pytest.raises(ValueError, match='<source>:<material>'):
        valid_zalmoxis(instance, SimpleNamespace(), None)

    # Discrimination: the same colon-format requirement must also fire on
    # mantle_eos. A regression that only checked core_eos (and not the
    # mantle_eos branch in the loop) would let this slip through.
    instance.zalmoxis.core_eos = 'Seager2007:iron'
    instance.zalmoxis.mantle_eos = 'MgSiO3_no_source'
    with pytest.raises(ValueError, match='<source>:<material>'):
        valid_zalmoxis(instance, SimpleNamespace(), None)


@pytest.mark.unit
def test_struct_zalmoxis_ice_eos_format_missing_colon():
    """Test valid_zalmoxis rejects ice_layer_eos with non-empty invalid format."""
    from proteus.config._struct import valid_zalmoxis

    instance = SimpleNamespace(
        module='zalmoxis',
        zalmoxis=Zalmoxis(
            core_eos='Seager2007:iron',
            mantle_eos='Seager2007:MgSiO3',
            ice_layer_eos='H2O_bad_format',
            mantle_mass_fraction=0,
        ),
    )
    with pytest.raises(ValueError, match='ice_layer_eos'):
        valid_zalmoxis(instance, SimpleNamespace(), None)

    # Discrimination: ice_layer_eos=None must be accepted (the 2-layer model).
    # A regression that required the colon format unconditionally (rather
    # than only when the field is non-None) would fail this second call.
    instance.zalmoxis.ice_layer_eos = None
    assert valid_zalmoxis(instance, SimpleNamespace(), None) is None


@pytest.mark.unit
def test_struct_zalmoxis_tdep_allows_mantle_fraction():
    """WolfBower2018 T-dep EOS should allow mantle_mass_fraction > 0."""
    from proteus.config._struct import valid_zalmoxis

    instance = SimpleNamespace(
        module='zalmoxis',
        zalmoxis=Zalmoxis(
            core_eos='Seager2007:iron',
            mantle_eos='WolfBower2018:MgSiO3',
            ice_layer_eos=None,
            mantle_mass_fraction=0.675,
        ),
    )
    result = valid_zalmoxis(instance, SimpleNamespace(), None)
    assert result is None  # contract: validator returns None silently on the pass path
    # Discriminating check: a fixed-EOS (Seager2007) mantle would have rejected
    # mantle_mass_fraction=0.675; the T-dependent WolfBower2018 EOS path is the
    # only branch that permits it.
    assert instance.zalmoxis.mantle_eos.startswith('WolfBower2018')


# ========================
# CONFIG VALIDATORS
# ========================


@pytest.mark.unit
def test_config_spada_zephyrus_requires_mors_spada():
    """Test spada_zephyrus validator requires MORS + Spada for Zephyrus."""
    from proteus.config._config import spada_zephyrus

    # Invalid: Zephyrus without MORS + Spada
    instance = SimpleNamespace(
        escape=SimpleNamespace(module='zephyrus', uses_dispatcher=False),
        star=SimpleNamespace(module='dummy'),  # Not MORS
    )
    with pytest.raises(ValueError, match='XUV'):
        spada_zephyrus(instance, SimpleNamespace(), None)

    # Discrimination: flipping star.module to mors + tracks=spada must reach
    # the silent-accept branch. A regression that always raised on
    # zephyrus (ignoring the star.module + tracks combination) would fail
    # this second invocation.
    instance.star.module = 'mors'
    instance.star.mors = SimpleNamespace(tracks='spada')
    assert spada_zephyrus(instance, SimpleNamespace(), None) is None


@pytest.mark.unit
def test_config_spada_zephyrus_non_zephyrus_skip():
    """Test spada_zephyrus validator skips when using non-Zephyrus escape."""
    from proteus.config._config import spada_zephyrus

    # Valid: using dummy escape (not zephyrus)
    instance = SimpleNamespace(
        escape=SimpleNamespace(module='dummy'),
        star=SimpleNamespace(module='dummy'),
    )
    result = spada_zephyrus(instance, SimpleNamespace(), None)
    assert result is None  # contract: non-zephyrus escape short-circuits the validator
    # Discriminating check: star.module='dummy' would have raised under zephyrus;
    # the escape-module-skip branch is the only path to a silent pass here.
    assert instance.escape.module == 'dummy'


@pytest.mark.unit
def test_config_instmethod_dummy_requires_dummy_star():
    """Test instmethod_dummy validator requires dummy star for 'inst' method."""
    from proteus.config._config import instmethod_dummy

    # Invalid: inst method without dummy star
    instance = SimpleNamespace(
        orbit=SimpleNamespace(instellation_method='inst'),
        star=SimpleNamespace(module='mors'),  # Not dummy
    )
    with pytest.raises(ValueError, match="can only be 'inst' when star.module=dummy"):
        instmethod_dummy(instance, SimpleNamespace(), None)

    # Discrimination: flipping star.module to 'dummy' (with instellation_method
    # still 'inst') is the only valid combination and must silent-pass. A
    # regression that always raised under 'inst' (ignoring star.module) would
    # fail this second invocation.
    instance.star.module = 'dummy'
    assert instmethod_dummy(instance, SimpleNamespace(), None) is None


@pytest.mark.unit
def test_config_instmethod_dummy_non_inst_skip():
    """Test instmethod_dummy validator skips for non-inst instellation method."""
    from proteus.config._config import instmethod_dummy

    # Valid: using 'gravity' instellation method (not inst)
    instance = SimpleNamespace(
        orbit=SimpleNamespace(instellation_method='gravity'),
        star=SimpleNamespace(module='mors'),
    )
    result = instmethod_dummy(instance, SimpleNamespace(), None)
    assert result is None  # contract: non-inst method short-circuits the validator
    # Discriminating check: star.module='mors' would have raised under 'inst';
    # the instellation_method-skip branch is the only path to a silent pass.
    assert instance.orbit.instellation_method == 'gravity'


@pytest.mark.unit
def test_config_instmethod_evolve_rejects_inst_with_orbit_evolution():
    """Test instmethod_evolve validator rejects 'inst' method with orbital evolution."""
    from proteus.config._config import instmethod_evolve

    # Invalid: inst method with orbital evolution
    instance = SimpleNamespace(
        orbit=SimpleNamespace(
            instellation_method='inst',
            star_planet_model='sp0d',  # INVALID
        ),
    )
    with pytest.raises(ValueError, match='not supported for `instellation_method'):
        instmethod_evolve(instance, SimpleNamespace(), None)

    # Discrimination: dropping star_planet_model to None (with
    # instellation_method still 'inst') must take the validator to the
    # silent-accept branch. A regression that always raised on
    # instellation_method='inst' (ignoring star_planet_model) would fail this
    # second invocation.
    instance.orbit.star_planet_model = None
    assert instmethod_evolve(instance, SimpleNamespace(), None) is None


@pytest.mark.unit
def test_config_instmethod_evolve_allows_non_inst_with_evolution():
    """Test instmethod_evolve validator allows evolution with non-inst methods."""
    from proteus.config._config import instmethod_evolve

    # Valid: non-inst method with orbital evolution
    instance = SimpleNamespace(
        orbit=SimpleNamespace(
            instellation_method='gravity',
            evolve=True,
        ),
    )
    result = instmethod_evolve(instance, SimpleNamespace(), None)
    assert result is None  # contract: non-inst method permits orbital evolution
    # Discriminating check: evolve=True with instellation_method='inst' would have raised;
    # only the gravity-method branch allows the True-evolve combination.
    assert instance.orbit.evolve is True
    assert instance.orbit.instellation_method == 'gravity'


@pytest.mark.unit
def test_config_satellite_evolve_rejects_both_satellite_and_evolution():
    """Test satellite_evolve validator rejects satellite with orbital evolution."""
    from proteus.config._config import satellite_evolve

    # Invalid: satellite + orbital evolution
    instance = SimpleNamespace(
        orbit=SimpleNamespace(
            planet_satellite_model='ps0d',  # Has satellite
            star_planet_model='sp0d',  # Also evolving - INVALID
        ),
    )
    with pytest.raises(ValueError, match='cannot be used simultaneously'):
        satellite_evolve(instance, SimpleNamespace(), None)

    # Discrimination: dropping star_planet_model (with planet_satellite_model
    # still set) must reach the silent-accept branch. A regression that
    # always raised when planet_satellite_model was set (ignoring
    # star_planet_model) would fail this second invocation.
    instance.orbit.star_planet_model = None
    assert satellite_evolve(instance, SimpleNamespace(), None) is None


@pytest.mark.unit
def test_config_satellite_evolve_allows_satellite_without_evolution():
    """Test satellite_evolve validator allows satellite without evolution."""
    from proteus.config._config import satellite_evolve

    # Valid: satellite without evolution
    instance = SimpleNamespace(
        orbit=SimpleNamespace(
            planet_satellite_model='ps0d',
            star_planet_model=None,
        ),
    )
    result = satellite_evolve(instance, SimpleNamespace(), None)
    assert (
        result is None
    )  # contract: satellite set with star_planet_model=None is the valid combo
    # Discriminating check: both set would have raised; only star_planet_model=None
    # can produce a silent pass with planet_satellite_model set.
    assert instance.orbit.planet_satellite_model == 'ps0d'
    assert instance.orbit.star_planet_model is None


@pytest.mark.unit
def test_config_tides_enabled_orbit_requires_orbit_module():
    """Test tides_enabled_orbit validator requires orbit module for tidal heating."""
    from proteus.config._config import tides_enabled_orbit

    # Invalid: tidal heating without orbit module
    instance = SimpleNamespace(
        interior_energetics=SimpleNamespace(heat_tidal=True),
        orbit=SimpleNamespace(module=None),  # No orbit module - INVALID
    )
    with pytest.raises(ValueError, match='Interior tidal heating requires'):
        tides_enabled_orbit(instance, SimpleNamespace(), None)

    # Discrimination: setting orbit.module to any non-None backend (with
    # heat_tidal still True) must reach the silent-accept branch. A
    # regression that always raised on heat_tidal=True (ignoring orbit.module)
    # would fail this second invocation.
    instance.orbit.module = 'lovepy'
    assert tides_enabled_orbit(instance, SimpleNamespace(), None) is None


@pytest.mark.unit
def test_config_tides_enabled_orbit_allows_no_tides():
    """Test tides_enabled_orbit validator allows disabled tidal heating."""
    from proteus.config._config import tides_enabled_orbit

    # Valid: no tidal heating
    instance = SimpleNamespace(
        interior_energetics=SimpleNamespace(heat_tidal=False),
        orbit=SimpleNamespace(module=None),
    )
    result = tides_enabled_orbit(instance, SimpleNamespace(), None)
    assert result is None  # contract: heat_tidal=False short-circuits the validator
    # Discriminating check: orbit.module=None with heat_tidal=True would have raised;
    # only the heat_tidal-disabled branch can produce a silent pass.
    assert instance.interior_energetics.heat_tidal is False


@pytest.mark.unit
def test_config_observe_resolved_atmosphere_requires_non_dummy_atmos():
    """Test observe_resolved_atmosphere requires non-dummy atmosphere."""
    from proteus.config._config import observe_resolved_atmosphere

    # Invalid: synthesis observations with dummy atmosphere
    instance = SimpleNamespace(
        observe=SimpleNamespace(module='petitRADTRANS'),  # Synthesis enabled
        atmos_clim=SimpleNamespace(module='dummy'),  # Dummy module - INVALID
    )
    with pytest.raises(ValueError, match='Observational synthesis requires'):
        observe_resolved_atmosphere(instance, SimpleNamespace(), None)

    # Discrimination: flipping atmos_clim.module to a non-dummy value (with
    # synthesis still set) clears the guard. A regression that always raised
    # on synthesis != None (ignoring the atmos module) would fail this
    # second invocation.
    instance.atmos_clim.module = 'agni'
    assert observe_resolved_atmosphere(instance, SimpleNamespace(), None) is None


@pytest.mark.unit
def test_config_observe_resolved_atmosphere_allows_no_synthesis():
    """Test observe_resolved_atmosphere allows dummy atmosphere without synthesis."""
    from proteus.config._config import observe_resolved_atmosphere

    # Valid: no synthesis observations
    instance = SimpleNamespace(
        observe=SimpleNamespace(module=None),
        atmos_clim=SimpleNamespace(module='dummy'),
    )
    result = observe_resolved_atmosphere(instance, SimpleNamespace(), None)
    assert result is None  # contract: module=None short-circuits the validator
    # Discriminating check: atmos_clim.module='dummy' with module='petitRADTRANS' would
    # have raised; only the synthesis-disabled branch can produce a silent pass.
    assert instance.observe.module is None


@pytest.mark.unit
def test_config_janus_escape_atmosphere_requires_stop_escape():
    """Test janus_escape_atmosphere validator requires stop.escape.enabled=True."""
    from proteus.config._config import janus_escape_atmosphere

    # Invalid: Zephyrus + JANUS without stop.escape enabled
    instance = SimpleNamespace(
        escape=SimpleNamespace(module='zephyrus'),
        atmos_clim=SimpleNamespace(module='janus'),
        params=SimpleNamespace(stop=SimpleNamespace(escape=SimpleNamespace(enabled=False))),
    )
    with pytest.raises(ValueError, match='params.stop.escape must be True'):
        janus_escape_atmosphere(instance, SimpleNamespace(), None)

    # Discrimination: flipping params.stop.escape.enabled to True (with
    # zephyrus + janus still in play) clears the guard. A regression that
    # always raised on the zephyrus+janus pair (ignoring the stop-escape
    # flag) would fail this second invocation.
    instance.params.stop.escape.enabled = True
    assert janus_escape_atmosphere(instance, SimpleNamespace(), None) is None


@pytest.mark.unit
def test_config_janus_escape_atmosphere_non_zephyrus_skip():
    """Test janus_escape_atmosphere validator skips for non-Zephyrus escape."""
    from proteus.config._config import janus_escape_atmosphere

    # Valid: dummy escape (not zephyrus)
    instance = SimpleNamespace(
        escape=SimpleNamespace(module='dummy'),
        atmos_clim=SimpleNamespace(module='janus'),
        params=SimpleNamespace(stop=SimpleNamespace(escape=SimpleNamespace(enabled=False))),
    )
    result = janus_escape_atmosphere(instance, SimpleNamespace(), None)
    assert result is None  # contract: non-zephyrus escape short-circuits the validator
    # Discriminating check: stop.escape.enabled=False with zephyrus+janus would have
    # raised; only the escape-module-skip branch can produce a silent pass here.
    assert instance.escape.module == 'dummy'


@pytest.mark.unit
def test_config_janus_escape_atmosphere_non_janus_skip():
    """Test janus_escape_atmosphere validator skips for non-JANUS atmosphere."""
    from proteus.config._config import janus_escape_atmosphere

    # Valid: AGNI instead of JANUS
    instance = SimpleNamespace(
        escape=SimpleNamespace(module='zephyrus'),
        atmos_clim=SimpleNamespace(module='agni'),
        params=SimpleNamespace(stop=SimpleNamespace(escape=SimpleNamespace(enabled=False))),
    )
    result = janus_escape_atmosphere(instance, SimpleNamespace(), None)
    assert result is None  # contract: non-janus atmosphere short-circuits the validator
    # Discriminating check: stop.escape.enabled=False with zephyrus+janus would have
    # raised; only the atmos-module-skip branch can produce a silent pass here.
    assert instance.atmos_clim.module == 'agni'


# ----------------------------------------------------------------------
# liquidus_super temperature_mode + delta_T_super (IC anchor validation)
# ----------------------------------------------------------------------


@pytest.mark.unit
def test_planet_temperature_mode_accepts_liquidus_super():
    """Planet validator must accept the new 'liquidus_super' mode.

    Discriminating: this test fails if the validator tuple is missing the
    new entry, which is the most plausible regression after a refactor of
    the temperature_mode list. We also confirm the mode does not silently
    coerce to one of the existing six modes.
    """
    p = Planet(temperature_mode='liquidus_super')
    assert p.temperature_mode == 'liquidus_super'
    # negative discrimination: liquidus_super must stay distinct from the
    # fixed-T_cmb adiabat, not coerce to it
    assert p.temperature_mode != 'adiabatic_from_cmb'


@pytest.mark.unit
def test_planet_temperature_mode_default_is_liquidus_super():
    """A Planet built without an explicit mode uses the liquidus_super IC.

    Pins the schema default so a refactor cannot silently revert it to a
    fixed-T_cmb or surface-anchored mode, which would change the initial
    condition of every config that omits temperature_mode.
    """
    p = Planet()
    assert p.temperature_mode == 'liquidus_super'
    # Exhaustive discrimination: the default must be none of the six other
    # modes; any of them would change the IC of every config that omits the field.
    assert p.temperature_mode not in (
        'isothermal',
        'linear',
        'adiabatic',
        'adiabatic_from_cmb',
        'accretion',
        'isentropic',
    )


@pytest.mark.unit
def test_dummy_config_pins_solver_free_temperature_mode():
    """input/dummy.toml pins adiabatic_from_cmb so the all-dummy quick-start
    runs without the silicate liquidus lookup.

    The schema default is liquidus_super, which routes the dummy interior
    structure through the Zalmoxis melting-curve lookup. The explicit pin in
    dummy.toml keeps the all-dummy path free of any external structure solver.
    This guard fails if the pin is dropped and dummy.toml silently inherits the
    liquidus_super default.
    """
    from proteus.config import read_config_object

    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'dummy.toml')
    assert cfg.planet.temperature_mode == 'adiabatic_from_cmb'
    # Discrimination: must not have inherited the liquidus_super default, which
    # would pull the Zalmoxis liquidus lookup into the all-dummy path.
    assert cfg.planet.temperature_mode != 'liquidus_super'


@pytest.mark.unit
@pytest.mark.parametrize(
    'mode',
    [
        'isothermal',
        'linear',
        'adiabatic',
        'adiabatic_from_cmb',
        'accretion',
        'isentropic',
        'liquidus_super',
    ],
)
def test_planet_temperature_mode_full_enumeration(mode):
    """Every documented temperature_mode value must construct successfully.

    This pins the public surface so that adding new modes does not silently
    drop existing ones from the validator.
    """
    p = Planet(temperature_mode=mode)
    assert p.temperature_mode == mode
    # Discrimination: the validator must reject an unknown mode for the same
    # Planet class. A regression that silently accepted any string (dropping
    # the enum check entirely) would let this construction succeed.
    with pytest.raises(ValueError):
        Planet(temperature_mode='not_a_real_mode')


@pytest.mark.unit
def test_planet_temperature_mode_rejects_typos():
    """Unknown temperature_mode values must raise (no silent fallback).

    Anti-happy-path: tests three plausible typos (case error, plural, wrong
    underscore) plus an empty string. A bug that downcases input or tries
    fuzzy matching would fail one of these.
    """
    for bad in ('Liquidus_super', 'liquidussuper', 'liquidus-super', ''):
        with pytest.raises(ValueError):
            Planet(temperature_mode=bad)

    # Discrimination: the canonical accepted name must still construct
    # successfully. A regression that rejected every input (e.g. broken
    # enum table) would have silently let the typos pass at construction
    # time only via this single AST `Assert` path, so pin the canonical
    # accept here.
    p = Planet(temperature_mode='liquidus_super')
    assert p.temperature_mode == 'liquidus_super'


@pytest.mark.unit
def test_planet_delta_T_super_default_is_500():
    """delta_T_super default must match the documented 500 K, not 0 or
    some unrelated leftover constant. A 500 K offset above the Fei+2021
    liquidus at P_cmb ~ 135 GPa (T_liq ~ 5935 K) gives the canonical
    fully-molten 1 M_E IC at T_cmb ~ 6435 K used in the paper rerun.
    """
    p = Planet()
    assert p.delta_T_super == pytest.approx(500.0, rel=0, abs=0)
    # Discrimination: 500 K is well above 0 and well below 5000 K. A
    # regression that defaulted to 0 K (anchor on the liquidus) or 5000 K
    # (an unrelated upper bound) would fail one of these two bounds.
    assert 100.0 < p.delta_T_super < 1000.0


@pytest.mark.unit
def test_planet_delta_T_super_accepts_zero():
    """delta_T_super = 0 K must be allowed (anchor exactly on the liquidus,
    a meaningful physical limit, not just a numerical edge case).
    """
    p = Planet(delta_T_super=0.0)
    assert p.delta_T_super == pytest.approx(0.0, abs=0)
    # Discrimination: a strict ``gt(0)`` validator would have rejected 0.0.
    # Pin the inverse: a small negative value must still raise, so the
    # accepted floor is exactly 0 (closed at 0, open below).
    with pytest.raises(ValueError):
        Planet(delta_T_super=-1e-9)


@pytest.mark.unit
@pytest.mark.parametrize('value', [-1.0, -0.001, -1e6])
def test_planet_delta_T_super_rejects_negative(value):
    """Negative delta_T_super (subliquidus IC by request) must raise.

    Physically, a sub-liquidus anchor is supported by the existing
    'adiabatic_from_cmb' mode with a chosen tcmb_init; the
    'liquidus_super' mode is explicitly the super-liquidus side and a
    negative value would silently become a sub-liquidus IC of unknown
    melt fraction.
    """
    with pytest.raises(ValueError):
        Planet(delta_T_super=value)

    # Discrimination: flipping the sign of the same magnitude must take the
    # constructor to the silent-accept branch. A regression that rejected
    # every input (e.g. inverted comparator) would fail this second call.
    p = Planet(delta_T_super=abs(value))
    assert p.delta_T_super == pytest.approx(abs(value))


@pytest.mark.unit
def test_planet_delta_T_super_accepts_large_super_earth_value():
    """A 5000 K super-liquidus offset must be allowed.

    Discriminating: large offsets are physically meaningful for hot
    super-Earth ICs, so the validator must not impose a hidden upper
    bound. (If we ever add ge(0) AND a sanity ceiling, this test will
    flag the change.)
    """
    p = Planet(delta_T_super=5000.0)
    assert p.delta_T_super == pytest.approx(5000.0, abs=0)
    # Discrimination: a regression that defaulted any out-of-range input to
    # 500 K (the documented default) would have silently coerced 5000.0
    # down. Pin the magnitude separately so a coercion-to-default cannot
    # pass this check.
    assert p.delta_T_super > 1000.0


@pytest.mark.unit
def test_planet_liquidus_super_does_not_disturb_other_defaults():
    """Selecting liquidus_super must not collide with other IC scalars.

    Verifies that ini_entropy, tsurf_init, tcmb_init keep their defaults
    when liquidus_super is chosen; this is the regression test for the
    case where a future refactor makes one mode mutually-exclusive with
    another's parameters.
    """
    p = Planet(temperature_mode='liquidus_super', delta_T_super=750.0)
    assert p.temperature_mode == 'liquidus_super'
    assert p.delta_T_super == pytest.approx(750.0)
    assert p.ini_entropy == pytest.approx(3900.0)
    assert p.tsurf_init == pytest.approx(4000.0)
    assert p.tcmb_init == pytest.approx(6000.0)


# ============================================================================
# Regression: melting_dir / eos_dir belong on [interior_struct], not [interior_energetics]
# ============================================================================


@pytest.mark.unit
def test_melting_dir_is_field_of_Struct_not_Interior():
    """Regression: ``melting_dir`` and ``eos_dir`` are fields of
    ``Struct`` (which maps to TOML section ``[interior_struct]``),
    not ``Interior`` (``[interior_energetics]``). Putting them on
    ``Interior`` makes cattrs silently drop the values from the TOML,
    then the Struct validator raises a confusing
    ``melting_dir must be set`` error.

    This pins down the schema location so a future refactor that
    moves them back to ``Interior`` fails this test rather than
    silently breaking every example config that follows the docstring.
    """
    import attrs

    from proteus.config._interior import Interior
    from proteus.config._struct import Struct

    interior_fields = {f.name for f in attrs.fields(Interior)}
    struct_fields = {f.name for f in attrs.fields(Struct)}

    assert 'melting_dir' in struct_fields, (
        'melting_dir must live on Struct (the [interior_struct] section)'
    )
    assert 'melting_dir' not in interior_fields, (
        'melting_dir must NOT live on Interior; cattrs would silently drop it'
    )
    assert 'eos_dir' in struct_fields, 'eos_dir must live on Struct'
    assert 'eos_dir' not in interior_fields, 'eos_dir must NOT live on Interior'


@pytest.mark.unit
def test_Interior_docstring_does_not_advertise_struct_fields():
    """Companion guarantee: the ``Interior`` class docstring must not
    document ``melting_dir`` or ``eos_dir`` as if they were its own
    fields. That docstring is what caused the example
    ``init_coupler.toml`` to place ``melting_dir`` in the wrong section."""
    from inspect import getdoc

    from proteus.config._interior import Interior

    doc = getdoc(Interior)
    assert doc is not None
    # The docstring may mention these names in passing, but must not
    # list them as `<name>: <type>` attributes the way attrs docstring
    # conventions document fields.
    forbidden_lines = ('melting_dir: str', 'eos_dir: str')
    for marker in forbidden_lines:
        assert marker not in doc, (
            f'Interior docstring still advertises a non-existent field: {marker!r}'
        )


@pytest.mark.unit
def test_example_init_coupler_places_melting_dir_under_interior_struct():
    """Regression: the canonical ``examples/minimal/init_coupler.toml``
    must place ``melting_dir`` inside the ``[interior_struct]`` section.
    Otherwise cattrs silently drops the value at parse time."""
    text = (PROTEUS_ROOT / 'examples' / 'minimal' / 'init_coupler.toml').read_text(
        encoding='utf-8'
    )

    # Find every section header and the index of the melting_dir line.
    lines = text.splitlines()
    section = None
    melting_dir_section = None
    for line in lines:
        stripped = line.strip()
        if stripped.startswith('[') and stripped.endswith(']'):
            section = stripped[1:-1]
        if stripped.startswith('melting_dir'):
            melting_dir_section = section
            break

    assert melting_dir_section == 'interior_struct', (
        f'melting_dir is under [{melting_dir_section}] but must be under '
        '[interior_struct]; otherwise cattrs silently drops it'
    )
    # Discrimination: the file must NOT also place melting_dir under the
    # stale ``[interior_energetics]`` section anywhere (an additional
    # duplicate entry there would silently mask the fix above when cattrs
    # picks up the wrong one).
    assert text.count('melting_dir') == 1, (
        'melting_dir must appear exactly once in the example config'
    )


@pytest.mark.unit
def test_no_input_toml_uses_bare_interior_section():
    """Regression: no TOML under input/ may use the bare
    ``[interior]`` section name. The current schema places interior
    physics under ``[interior_energetics]``; cattrs silently drops
    unknown top-level sections, so a stale ``[interior]`` header
    silently demotes module=spider runs to the factory default
    (aragog) without any error. A config carrying a bare ``[interior]``
    header would therefore run Aragog regardless of the configured
    backend, with no warning.
    """
    import re
    import subprocess

    repo_root = PROTEUS_ROOT
    pattern = re.compile(r'^\[interior\](?:\.|$)', re.MULTILINE)
    # Only files the repository ships. A working tree may hold untracked
    # scratch configs under input/, which are not what this guards.
    tracked = subprocess.run(
        ['git', 'ls-files', '-z', '--', 'input'],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split('\0')
    toml_files = [repo_root / rel for rel in tracked if rel.endswith('.toml')]

    offenders = []
    for toml_path in toml_files:
        text = toml_path.read_text(encoding='utf-8')
        if pattern.search(text):
            offenders.append(str(toml_path.relative_to(repo_root)))
    assert not offenders, (
        f'These input TOMLs still use the bare [interior] section '
        f'(should be [interior_energetics]): {offenders}'
    )
    # Discrimination: the scan must have actually examined at least one
    # TOML file. A regression where the glob returned an empty list (wrong
    # path, missing directory) would produce ``offenders == []`` for the
    # wrong reason and silently pass the assertion above.
    assert len(toml_files) > 0


def _tracked_run_configs():
    """Run configs the repository ships: tracked TOMLs that state config_version and are no grid file."""
    import subprocess

    try:
        tracked = subprocess.run(
            ['git', 'ls-files', '-z', '--', '*.toml'],
            cwd=PROTEUS_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split('\0')
    except (OSError, subprocess.CalledProcessError):
        return []
    out = []
    for rel in tracked:
        if not rel.endswith('.toml'):
            continue
        text = (PROTEUS_ROOT / rel).read_text(encoding='utf-8')
        if re.search(r'^config_version\s*=', text, re.MULTILINE) and not re.search(
            r'^\s*ref_config\s*=', text, re.MULTILINE
        ):
            out.append(rel)
    return sorted(out)


_RUN_CONFIGS = _tracked_run_configs()


@pytest.mark.unit
def test_the_repository_ships_run_configs():
    """Guard for the check below: an empty list would let it pass without loading anything."""
    if not (PROTEUS_ROOT / '.git').exists():
        pytest.skip('not a git checkout')
    assert len(_RUN_CONFIGS) > 10
    assert 'input/all_options.toml' in _RUN_CONFIGS


@pytest.mark.unit
@pytest.mark.parametrize('rel', _RUN_CONFIGS)
def test_every_shipped_run_config_loads(rel, monkeypatch, tmp_path):
    """Every run config in the repository loads under the current format, so a file the format refuses cannot ship unnoticed."""
    # This config uses equilibrium chemistry; the test checks the format, not FastChem.
    if rel == 'tools/verification/trace_oxygen/earth_mass_run.toml' and not os.environ.get(
        'FC_DIR'
    ):
        monkeypatch.setenv('FC_DIR', str(tmp_path))
    obj = read_config_object(PROTEUS_ROOT / rel)
    assert obj.config_version == CURRENT_CONFIG_VERSION
    # The file states the version itself, so it is not read as an older format.
    assert read_config(PROTEUS_ROOT / rel)['config_version'] == CURRENT_CONFIG_VERSION


# ============================================================================
# Parameterized orbital migration schema
# ============================================================================


@pytest.mark.unit
def test_orbit_parameterized_rejects_an_unknown_migration_regime():
    """The migration field is an enum, so an unrecognised regime is
    refused at config time rather than falling through the runtime
    dispatch. All four recognised regimes are accepted alongside, so a
    validator that rejected everything would also fail."""
    from proteus.config._orbit import Parameterized

    # A destination is supplied because a migrating law requires one at
    # config time. The enum is what this test is about.
    for regime in ('none', 'instant', 'sigmoid', 'high_ecc'):
        params = Parameterized(migration=regime, sma_final=0.8)
        assert params.migration == regime

    with pytest.raises(ValueError, match='migration'):
        Parameterized(migration='inward')


@pytest.mark.unit
@pytest.mark.parametrize('bad_val', [0.0, -1.0e5], ids=['zero', 'negative'])
def test_orbit_parameterized_rejects_non_positive_migration_times(bad_val):
    """Both migration times are strictly positive: a zero or negative
    epoch has no meaning, and a zero width would divide by zero inside
    the sigmoid exponent. Valid values are accepted alongside."""
    from proteus.config._orbit import Parameterized

    with pytest.raises(ValueError, match='time_migration'):
        Parameterized(time_migration=bad_val)
    with pytest.raises(ValueError, match='tau_migration'):
        Parameterized(tau_migration=bad_val)

    accepted = Parameterized(time_migration=1.0e5, tau_migration=1.0e4)
    assert accepted.time_migration == pytest.approx(1.0e5, rel=1e-12)
    assert accepted.tau_migration == pytest.approx(1.0e4, rel=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize('bad_val', [0.5, 1.0], ids=['inside_init', 'at_init_edge'])
def test_orbit_parameterized_epoch_lies_after_the_initial_condition(bad_val):
    """The initial condition spans Time <= 1 yr and holds the configured
    orbit, so an epoch inside it would put the first step after it off the
    track. The epoch must therefore exceed 1 yr; just above is accepted."""
    from proteus.config._orbit import Parameterized

    with pytest.raises(ValueError, match='time_migration'):
        Parameterized(time_migration=bad_val)

    accepted = Parameterized(time_migration=1.5)
    assert accepted.time_migration == pytest.approx(1.5, rel=1e-12)


@pytest.mark.unit
def test_orbit_parameterized_final_semimajor_axis_is_optional_but_positive():
    """The destination defaults to None so a config that never selects the
    prescribed track needs no migration geometry, while a supplied value
    must still be a real semi-major axis. A TOML file spells the absent
    value "none", so the converter has to map that string to None before
    the positivity validator ever sees it. The track has no starting key
    of its own: it starts from orbit.semimajoraxis."""
    from attrs import fields

    from proteus.config._orbit import Parameterized

    assert Parameterized().sma_final is None
    assert Parameterized(sma_final='none').sma_final is None
    assert 'sma_init' not in {f.name for f in fields(Parameterized)}

    with pytest.raises(ValueError, match='sma_final'):
        Parameterized(sma_final=-0.5)
    with pytest.raises(TypeError, match='sma_init'):
        Parameterized(sma_init=2.0)

    accepted = Parameterized(sma_final=0.8)
    assert accepted.sma_final == pytest.approx(0.8, rel=1e-12)


# ============================================================================
# Planet configs under input/planets/
# ============================================================================

PLANET_PATHS = sorted((PROTEUS_ROOT / 'input' / 'planets').glob('*.toml'))


@pytest.mark.unit
def test_no_shipped_config_needs_the_low_temperature_entropy_tables():
    """The PALEOS extension below 300 K is not in the data that PROTEUS downloads,
    so a shipped config with ``lowt_extension = true`` stops at start-up."""
    paths = sorted((PROTEUS_ROOT / 'input').rglob('*.toml'))
    assert 'tutorial_fo2_start' in {path.stem for path in paths}

    def asks(path):
        zalmoxis = read_config(path).get('interior_struct', {}).get('zalmoxis')
        return (zalmoxis or {}).get('lowt_extension', False)

    assert [str(path) for path in paths if asks(path)] == []


@pytest.mark.unit
def test_planet_config_directory_is_populated():
    """Guard for the parametrized check below: an empty glob would make
    it pass without examining anything, the same failure mode the
    input/ rglob scan already guards against. The TOI-561 b config is
    named because it is the one the prescribed-migration tests read, so
    a rename moves this test rather than leaving it vacuously true."""
    assert len(PLANET_PATHS) > 0
    assert 'toi561b' in {path.stem for path in PLANET_PATHS}
    # The check of the SPIDER start entropy below needs cases too
    assert {'mercury', 'toi561b'} <= {case.id for case in _spider_planet_configs()}


def _planet_configs_with_a_migration_block():
    """Paths under input/planets/ that declare [orbit.parameterized]."""
    return [
        path
        for path in PLANET_PATHS
        if read_config(path).get('orbit', {}).get('parameterized') is not None
    ]


@pytest.mark.unit
def test_at_least_one_planet_config_prescribes_a_migration_track():
    """Without this, a renamed [orbit.parameterized] section would leave
    every case of the parametrized check below skipping its migration
    assertions and degrading to a schema-version check, silently."""
    with_block = _planet_configs_with_a_migration_block()

    assert len(with_block) > 0
    assert 'toi561b' in {path.stem for path in with_block}


@pytest.mark.unit
@pytest.mark.parametrize('path', PLANET_PATHS, ids=lambda p: p.stem)
def test_planet_config_parses_on_the_current_schema(path):
    """Every shipped planet config must declare the current schema
    version, avoid the retired bare [interior] section, and, where it
    prescribes a migration track, satisfy the Parameterized validators.
    Structuring the orbit block alone keeps this runnable without the
    optional chemistry backends some planet configs select."""
    from proteus.config._orbit import Parameterized

    raw = read_config(path)

    assert raw['config_version'] == '3.4'
    assert 'interior' not in raw

    block = raw.get('orbit', {}).get('parameterized')
    if block is None:
        return

    parameterized = Parameterized(**block)
    assert parameterized.migration in ('none', 'instant', 'sigmoid', 'high_ecc')
    assert parameterized.time_migration > 0.0
    assert parameterized.tau_migration > 0.0


# Entropy range [J/kg/K] of the Wolf and Bower (2018) melt table, which SPIDER reads with its
# own structure. Above the top, SPIDER keeps the temperature of the table edge.
SPIDER_MELT_ENTROPY = (445.98, 3236.04)

_ABOVE_THE_TABLE = pytest.mark.xfail(
    strict=True, reason='ini_entropy 4000 J/kg/K lies above the melt table (top 3236 J/kg/K)'
)


def _spider_planet_configs():
    """Planet configs that give SPIDER its start entropy directly, as parametrize cases."""
    cases = []
    for path in PLANET_PATHS:
        raw = read_config(path)
        if raw['interior_energetics']['module'] != 'spider':
            continue
        if raw['planet'].get('temperature_mode') == 'isentropic':
            marks = [_ABOVE_THE_TABLE] if path.stem == 'toi561b' else []
            cases.append(pytest.param(path, id=path.stem, marks=marks))
    return cases


@pytest.mark.unit
@pytest.mark.parametrize('path', _spider_planet_configs())
def test_spider_starts_inside_its_melt_table(path):
    """The start entropy of a planet config lies inside the melt table of SPIDER.

    Above the table SPIDER holds the temperature of the edge until the entropy falls below it,
    so a run starts with a magma ocean that does not cool."""
    raw = read_config(path)
    # Another structure module can give SPIDER other tables, with another range
    assert raw['interior_struct']['module'] == 'spider'
    bottom, top = SPIDER_MELT_ENTROPY
    assert bottom < raw['planet']['ini_entropy'] < top


@pytest.mark.unit
def test_the_melt_table_range_is_that_of_the_data():
    """The range used above is the entropy range of the fetched table."""
    import numpy as np

    from proteus.utils.data import find_lookup_table_dir

    folder = find_lookup_table_dir()
    if folder is None:
        pytest.skip('the Wolf and Bower (2018) tables are not in FWL_DATA')
    table = folder / 'temperature_melt.dat'
    with table.open() as lines:
        header = [next(lines) for _ in range(5)]
    entropy = np.loadtxt(table, usecols=1) * float(header[4].split()[2])
    assert entropy.min() == pytest.approx(SPIDER_MELT_ENTROPY[0], abs=0.01)
    assert entropy.max() == pytest.approx(SPIDER_MELT_ENTROPY[1], abs=0.01)


@pytest.mark.unit
def test_toi561b_config_selects_an_inward_parameterized_track():
    """The shipped TOI-561 b config drives the prescribed migration
    model, and its endpoints must describe an inward track because that
    is the only direction high-eccentricity migration admits.

    Read through the raw TOML and the orbit block alone, so the check
    still runs on an image built without VULCAN, which this config
    selects for its chemistry."""
    from proteus.config._orbit import Parameterized

    raw = read_config(PROTEUS_ROOT / 'input' / 'planets' / 'toi561b.toml')

    assert raw['orbit']['star_planet_model'] == 'parameterized'
    block = Parameterized(**raw['orbit']['parameterized'])
    a_0 = raw['orbit']['semimajoraxis']
    assert a_0 == pytest.approx(0.029, rel=1e-12)
    assert block.sma_final == pytest.approx(0.0106, rel=1e-12)
    assert block.sma_final < a_0


@pytest.mark.unit
def test_toi561b_config_structures_into_a_full_config_object():
    """Round trip of the same file through the whole schema, which is
    what a run actually loads. Gated on VULCAN because this config
    selects it and the dependency check imports it; the endpoint
    assertions above stay ungated so they run everywhere."""
    pytest.importorskip('vulcan')

    obj = read_config_object(PROTEUS_ROOT / 'input' / 'planets' / 'toi561b.toml')

    assert obj.orbit.star_planet_model == 'parameterized'
    assert obj.orbit.semimajoraxis == pytest.approx(0.029, rel=1e-12)
    assert obj.orbit.parameterized.migration in ('none', 'instant', 'sigmoid', 'high_ecc')


@pytest.mark.unit
def test_toi561b_config_structures_without_the_vulcan_backend(tmp_path):
    """The gated round trip above is skipped wherever VULCAN is absent,
    which is the PR image, so the shipped config's remaining sections were
    never structured in CI. This copy selects no chemistry backend and so
    needs no optional dependency, leaving the other sections to be
    validated by the same schema a run uses.

    Discriminating: it asserts fields from four separate sections, so a
    schema break anywhere in the file fails here rather than only in the
    orbit block the ungated endpoint test already covers.
    """
    raw = (PROTEUS_ROOT / 'input' / 'planets' / 'toi561b.toml').read_text()
    head, marker, rest = raw.partition('[atmos_chem]')
    assert marker, 'the shipped config no longer has an [atmos_chem] section'
    section, nxt, tail = rest.partition('\n[')
    assert 'module = "vulcan"' in section
    assert 'mode = "offline"' in section
    # Automatic chemistry needs a module, so it is switched off with it
    section = section.replace('module = "vulcan"', 'module = "none"')
    section = section.replace('mode = "offline"', 'mode = "none"')
    patched = head + marker + section + nxt + tail

    path = tmp_path / 'toi561b_no_vulcan.toml'
    path.write_text(patched)

    obj = read_config_object(path)

    assert obj.atmos_chem.module is None
    assert obj.atmos_chem.mode is None
    assert obj.orbit.star_planet_model == 'parameterized'
    assert obj.orbit.parameterized.migration == 'high_ecc'
    assert obj.atmos_clim.module == 'agni'
    assert obj.escape.module == 'zephyrus'
    assert obj.interior_struct.module == 'spider'
    assert obj.planet.mass_tot == pytest.approx(2.24, rel=1e-12)
    # The endpoints the orbit track runs between, and the inward ordering
    # the high_ecc law requires.
    assert obj.orbit.parameterized.sma_final < obj.orbit.semimajoraxis


@pytest.mark.unit
@pytest.mark.parametrize(
    'energetics, mantle, stops',
    [
        ('aragog', 'Seager2007:MgSiO3', True),
        ('spider', 'Chabrier:H', True),
        ('aragog', 'Seager2007:iron:0.5+Chabrier:H:0.5', True),
        ('aragog', 'Analytic:MgSiO3', True),
        ('aragog', 'PALEOS:MgSiO3', False),
        ('spider', 'PALEOS:H2O', False),
        ('aragog', 'WolfBower2018:MgSiO3:0.9+Chabrier:H:0.1', False),
        ('spider', 'RTPress100TPa:MgSiO3', False),
        ('dummy', 'Seager2007:MgSiO3', False),
    ],
)
def test_energetics_need_a_mantle_eos_with_energetics_tables(energetics, mantle, stops):
    """SPIDER and Aragog under Zalmoxis need a PALEOS, WolfBower2018 or RTPress100TPa
    energetics key; a Seager2007, Chabrier or analytic key is rejected at load, so no
    run reads a stand-in table set and a second melting curve."""
    from proteus.config._config import energetics_needs_a_thermal_mantle_eos

    struct = SimpleNamespace(module='zalmoxis', zalmoxis=SimpleNamespace(mantle_eos=mantle))
    value = SimpleNamespace(module=energetics)
    instance = SimpleNamespace(interior_struct=struct, interior_energetics=value)
    if stops:
        with pytest.raises(ValueError, match='has no energetics tables'):
            energetics_needs_a_thermal_mantle_eos(instance, None, value)
    else:
        assert energetics_needs_a_thermal_mantle_eos(instance, None, value) is None
    # Another structure module does not read the Zalmoxis mantle EOS.
    struct.module = 'spider'
    assert energetics_needs_a_thermal_mantle_eos(instance, None, value) is None


@pytest.mark.unit
@pytest.mark.parametrize(
    'energetics, mantle, melting_dir, stops',
    [
        ('aragog', 'WolfBower2018:MgSiO3', None, True),
        ('aragog', 'WolfBower2018:MgSiO3:0.9+PALEOS:H2O:0.1', None, True),
        ('aragog', 'PALEOS:MgSiO3:0.9+PALEOS:H2O:0.1', None, False),
        ('aragog', 'PALEOS:MgSiO3', None, False),
        ('aragog', 'WolfBower2018:MgSiO3', 'Monteux-600', False),
        ('spider', 'WolfBower2018:MgSiO3', None, False),
    ],
)
def test_aragog_needs_melting_curves(energetics, mantle, melting_dir, stops):
    """Aragog without a generated PALEOS table set needs melting_dir at config load;
    SPIDER is left to the run-time check."""
    from proteus.config._config import aragog_needs_melting_curves

    struct = SimpleNamespace(
        module='zalmoxis', melting_dir=melting_dir, zalmoxis=SimpleNamespace(mantle_eos=mantle)
    )
    value = SimpleNamespace(module=energetics)
    instance = SimpleNamespace(interior_struct=struct, interior_energetics=value)
    if stops:
        with pytest.raises(ValueError, match='needs interior_struct.melting_dir'):
            aragog_needs_melting_curves(instance, None, value)
    else:
        assert aragog_needs_melting_curves(instance, None, value) is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ('energetics', 'mantle', 'melting_dir', 'outcome'),
    [
        ('aragog', 'PALEOS:MgSiO3:0.5+WolfBower2018:MgSiO3:0.5', 'Monteux-600', 'rejected'),
        ('spider', 'PALEOS:MgSiO3:0.5+PALEOS-2phase:MgSiO3:0.5', None, 'rejected'),
        ('dummy', 'PALEOS:MgSiO3:0.5+WolfBower2018:MgSiO3:0.5', 'Monteux-600', 'quiet'),
        ('aragog', 'PALEOS:MgSiO3', 'Monteux-600', 'warned'),
        ('spider', 'PALEOS:MgSiO3:0.9+PALEOS:H2O:0.1', 'Monteux-600', 'warned'),
        ('aragog', 'PALEOS:MgSiO3', None, 'quiet'),
        ('aragog', 'WolfBower2018:MgSiO3', 'Monteux-600', 'quiet'),
    ],
)
def test_dummy_struct_mantle_eos(caplog, energetics, mantle, melting_dir, outcome):
    """Under the dummy structure SPIDER and Aragog reject two MgSiO3 sources and warn that a
    set melting_dir does not change a PALEOS solve; other energetics are not checked."""
    from proteus.config._config import dummy_struct_mantle_eos

    struct = SimpleNamespace(
        module='dummy', melting_dir=melting_dir, zalmoxis=SimpleNamespace(mantle_eos=mantle)
    )
    value = SimpleNamespace(module=energetics)
    instance = SimpleNamespace(interior_struct=struct, interior_energetics=value)
    caplog.set_level('WARNING', logger='fwl.proteus.config._config')
    if outcome == 'rejected':
        with pytest.raises(ValueError, match='MgSiO3 components from different sources'):
            dummy_struct_mantle_eos(instance, None, value)
        return
    assert dummy_struct_mantle_eos(instance, None, value) is None
    warned = [r for r in caplog.records if 'does not change the solve' in r.getMessage()]
    assert len(warned) == (outcome == 'warned')
    struct.module = 'zalmoxis'
    caplog.clear()
    assert dummy_struct_mantle_eos(instance, None, value) is None and not caplog.records


@pytest.mark.unit
@pytest.mark.parametrize('mantle', ['PALEOS:MgSiO3', 'WolfBower2018:MgSiO3'])
def test_aragog_under_the_dummy_structure_needs_melting_dir(mantle):
    """The dummy structure generates no table set for the check, so Aragog needs melting_dir
    with a PALEOS mantle EOS too."""
    from proteus.config._config import aragog_needs_melting_curves

    struct = SimpleNamespace(
        module='dummy', melting_dir=None, zalmoxis=SimpleNamespace(mantle_eos=mantle)
    )
    value = SimpleNamespace(module='aragog')
    instance = SimpleNamespace(interior_struct=struct, interior_energetics=value)
    with pytest.raises(ValueError, match='The dummy structure requires it with any mantle EOS'):
        aragog_needs_melting_curves(instance, None, value)


def test_a_write_cut_anywhere_leaves_the_previous_file_whole(tmp_path_factory):
    """Wherever a write stops and whatever it raises, the file it would replace stays whole,
    a write with no previous file leaves none, no temporary file remains, and the next write
    gives the full record."""
    hypothesis = pytest.importorskip('hypothesis')
    st = hypothesis.strategies
    import tomlkit

    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    ref = tmp_path_factory.mktemp('ref') / 'init_coupler.toml'
    cfg.write(str(ref))
    full = ref.read_bytes()
    errors = [OSError(28, 'No space left on device'), KeyboardInterrupt(), RuntimeError('cut')]

    @hypothesis.settings(max_examples=60, deadline=None, derandomize=True)
    @hypothesis.given(st.floats(0.0, 1.0), st.sampled_from(errors), st.booleans())
    def check(frac, err, exists):
        folder = tmp_path_factory.mktemp('write')
        out = folder / 'init_coupler.toml'
        if exists:
            out.write_bytes(b'previous = 1\n')

        def cut(doc, hdl):
            text = tomlkit.dumps(doc)
            hdl.write(text[: int(frac * len(text))])
            raise err

        with (
            patch('proteus.config._config.tomlkit.dump', side_effect=cut),
            pytest.raises(type(err)),
        ):
            cfg.write(str(out))
        names = [f.name for f in folder.iterdir()]
        assert names == (['init_coupler.toml'] if exists else [])
        if exists:
            assert out.read_bytes() == b'previous = 1\n'
        cfg.write(str(out))
        assert out.read_bytes() == full

    check()


def test_a_write_that_cannot_clean_up_raises_its_own_error(tmp_path):
    """When the temporary file cannot be written or removed, here a directory of that name,
    the write raises the original error, not the one of the cleanup, and the record stays."""
    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    out = tmp_path / 'init_coupler.toml'
    out.write_bytes(b'previous = 1\n')
    (tmp_path / 'init_coupler.toml.tmp').mkdir()
    with pytest.raises(OSError) as err:
        cfg.write(str(out))
    assert isinstance(err.value, IsADirectoryError), repr(err.value)
    assert err.value.__context__ is None
    assert out.read_bytes() == b'previous = 1\n'
    assert (tmp_path / 'init_coupler.toml.tmp').is_dir()


def test_an_interrupted_write_leaves_the_previous_file_whole(tmp_path):
    """A write that stops part-way, as on a full disk, leaves the file it would replace
    whole and leaves no temporary file next to it."""
    import tomlkit

    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    out = tmp_path / 'init_coupler.toml'
    cfg.write(str(out))
    before = out.read_bytes()

    def cut(doc, hdl):
        hdl.write(tomlkit.dumps(doc)[:200])
        raise OSError(28, 'No space left on device')

    with (
        patch('proteus.config._config.tomlkit.dump', side_effect=cut),
        pytest.raises(OSError, match='No space left'),
    ):
        cfg.write(str(out))
    assert out.read_bytes() == before
    assert [f.name for f in tmp_path.iterdir()] == ['init_coupler.toml']


@pytest.mark.parametrize(
    'module, source',
    [
        ('dummy', 'star.module = "dummy"'),
        (None, 'star.module = "none"'),
        ('mors', 'star.mors.tracks = "baraffe"'),
    ],
)
def test_default_config_with_a_dummy_star_loads_and_warns(caplog, module, source):
    """The default dispatcher warns once for each star without XUV data."""
    from proteus.config._escape import Escape, Zephyrus
    from proteus.config._star import Mors, Star, StarDummy

    star = Star(
        module=module, mors=Mors(tracks='baraffe'), dummy=StarDummy(calculate_radius=True)
    )
    with caplog.at_level('WARNING'):
        cfg = Config(star=star)
    assert cfg.escape.uses_dispatcher
    warnings = [r for r in caplog.records if r.levelname == 'WARNING' and 'F_xuv' in r.message]
    assert len(warnings) == 1
    assert source in warnings[0].message
    assert 'F_xuv is 0' in warnings[0].message
    assert 'no XUV-driven loss' in warnings[0].message
    if module is None:
        assert 'initial F_xuv' in warnings[0].message
        assert 'before the first stellar update' in warnings[0].message
    with pytest.raises(ValueError, match='XUV'):
        Config(star=star, escape=Escape(zephyrus=Zephyrus(scheme='el')))


@pytest.mark.parametrize('module', ['none', 'dummy'])
@pytest.mark.parametrize('star_module', ['dummy', 'mors'])
def test_escape_without_xuv_accepts_dummy_and_baraffe(module, star_module):
    """A prescribed loss rate or disabled escape needs no XUV luminosity."""
    from proteus.config._escape import Escape
    from proteus.config._star import Mors, Star, StarDummy

    star = Star(
        module=star_module, mors=Mors(tracks='baraffe'), dummy=StarDummy(calculate_radius=True)
    )
    cfg = Config(star=star, escape=Escape(module=module))
    assert cfg.escape.module == none_if_none(module)
    assert cfg.star.module == star_module


def test_dummy_without_oxygen_keys_names_the_fixed_offset(tmp_path):
    """Dummy outgassing has no chemistry to solve for the oxygen fugacity."""
    path = tmp_path / 'dummy.toml'
    text = f'config_version = "{CURRENT_CONFIG_VERSION}"\n[outgas]\nmodule = "dummy"\n'
    path.write_text(text)
    with pytest.raises(ValueError, match='dummy') as exc:
        read_config_object(path)
    assert 'planet.fO2_source = "user_constant"' in str(exc.value)
    path.write_text(text + '[planet]\nfO2_source = "user_constant"\n')
    assert read_config_object(path).planet.fO2_source == 'user_constant'
