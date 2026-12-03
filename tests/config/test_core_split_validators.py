"""Unit tests for the core split config (config/_core_split.py) and its Config-level checks.

Checks: each field takes its valid domain and refuses wrong types (a TOML boolean for a
number included), NaN, inf, zero and negative values where they are invalid; the split
is refused with a gas-pressure budget, a structure other than Zalmoxis, a typed
CoreAlloy core and accretion, and each of these is allowed with the split off.
"""

from __future__ import annotations

import math

import attrs
import pytest

from proteus.config import read_config_object
from proteus.config._core_split import SPLIT_ELEMENTS, CoreSplit

pytest.importorskip('hypothesis')

from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_NOT_A_NUMBER = st.one_of(
    st.booleans(),
    st.text(max_size=5),
    st.none(),
    st.lists(st.floats(), max_size=2),
    st.sampled_from([math.nan, math.inf, -math.inf]),
)


def test_defaults_are_the_ruled_equilibrium_point():
    """The defaults are off, all 4 elements, 60 GPa, 4000 K, IW-1 and the packaged laws."""
    cs = CoreSplit()
    assert cs.enabled is False
    assert cs.elements == ['H', 'C', 'N', 'S']
    assert (cs.P_eq, cs.T_eq, cs.dIW) == (60.0, 4000.0, -1.0)
    assert cs.laws == {} and cs.law_file is None
    assert CoreSplit().elements is not cs.elements  # no list shared between instances


@settings(max_examples=60, derandomize=True, deadline=None)
@given(
    p=st.floats(min_value=1e-6, max_value=1e6, allow_nan=False),
    t=st.floats(min_value=1e-6, max_value=1e6, allow_nan=False),
    d=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False),
)
def test_finite_positive_point_is_taken(p, t, d):
    """Any finite P and T above 0 and any finite dIW give a split config with those values."""
    cs = CoreSplit(P_eq=p, T_eq=t, dIW=d)
    assert (cs.P_eq, cs.T_eq, cs.dIW) == (p, t, d)
    assert cs.P_eq > 0 and cs.T_eq > 0


@settings(max_examples=60, derandomize=True, deadline=None)
@given(name=st.sampled_from(['P_eq', 'T_eq', 'dIW']), value=_NOT_A_NUMBER)
def test_value_that_is_not_a_finite_number_is_refused(name, value):
    """A boolean, text, None, a list, NaN or inf in P_eq, T_eq or dIW is refused by name."""
    with pytest.raises(ValueError, match=f'core_split.{name} must be a finite number'):
        CoreSplit(**{name: value})


@pytest.mark.parametrize('name', ['P_eq', 'T_eq'])
@pytest.mark.parametrize('value', [0.0, -0.0, -1e-300, -60.0, 0])
def test_zero_or_negative_pressure_or_temperature_is_refused(name, value):
    """P_eq and T_eq at 0 or below are refused; dIW takes those values."""
    with pytest.raises(ValueError, match=f'core_split.{name} must be above 0'):
        CoreSplit(**{name: value})
    assert CoreSplit(dIW=value).dIW == value


@settings(max_examples=40, derandomize=True, deadline=None)
@given(value=st.one_of(st.integers(), st.floats(), st.text(max_size=4), st.none()))
def test_enabled_takes_only_a_boolean(value):
    """An integer 1 or 0, a float or a string is not taken for enabled."""
    with pytest.raises(ValueError, match='core_split.enabled must be true or false'):
        CoreSplit(enabled=value)
    assert CoreSplit(enabled=True).enabled is True


@settings(max_examples=40, derandomize=True, deadline=None)
@given(elements=st.lists(st.sampled_from(SPLIT_ELEMENTS), unique=True))
def test_every_subset_of_the_split_elements_is_taken(elements):
    """Each ordered subset of H, C, N, S, the empty list included, is a valid element list."""
    assert CoreSplit(elements=elements).elements == elements


@pytest.mark.parametrize(
    'elements',
    [['H', 'H'], ['O'], ['Si'], ['h'], ['H', 'C', 'N', 'S', 'S'], 'HCNS', ('H',), [1], None],
    ids=['repeat', 'oxygen', 'silicon', 'lower case', 'five', 'string', 'tuple', 'int', 'none'],
)
def test_element_list_outside_the_split_elements_is_refused(elements):
    """A repeat, an element CALLIOPE does not split, or a value that is not a list is refused."""
    with pytest.raises(ValueError, match='core_split.elements'):
        CoreSplit(elements=elements)


def test_law_for_an_element_not_split_or_with_no_name_is_refused():
    """laws takes a name per split element; another element or an empty name is refused."""
    assert CoreSplit(laws={'S': 'suer2023_line'}).laws == {'S': 'suer2023_line'}
    with pytest.raises(ValueError, match="names 'S', which is not in core_split.elements"):
        CoreSplit(elements=['H'], laws={'S': 'suer2023_line'})
    for name in ('', 3, None, True):
        with pytest.raises(ValueError, match=r"core_split.laws\['H'\] must be a law name"):
            CoreSplit(laws={'H': name})
    with pytest.raises(ValueError, match='core_split.laws must be a table'):
        CoreSplit(laws=['H'])


def test_law_file_none_string_is_no_file_and_other_types_are_refused():
    """'none' reads as no law file, a path is kept, and an empty or non-text value is refused."""
    assert CoreSplit(law_file='none').law_file is None
    assert CoreSplit(law_file='laws.toml').law_file == 'laws.toml'
    for value in ('', 1, True):
        with pytest.raises(ValueError, match='core_split.law_file must be a path'):
            CoreSplit(law_file=value)


@pytest.fixture
def zalmoxis_config(proteus_root):
    """The core-table tutorial config: Zalmoxis structure, element budgets, no accretion."""
    return read_config_object(proteus_root / 'input' / 'tutorials' / 'tutorial_core_table.toml')


def _with(config, *, split, **sections):
    """Return the config with the split set and the sections replaced, validated again."""
    planet = sections.pop('planet', config.planet)
    planet = attrs.evolve(planet, core_split=attrs.evolve(planet.core_split, enabled=split))
    return attrs.evolve(config, planet=planet, **sections)


def test_split_is_taken_with_zalmoxis_and_element_budgets(zalmoxis_config):
    """The tutorial config takes the split, so the refusals below come from one change each."""
    assert _with(zalmoxis_config, split=True).planet.core_split.enabled is True


@pytest.mark.parametrize(
    ('change', 'match'),
    [
        (
            lambda c: {'planet': attrs.evolve(c.planet, volatile_mode='gas_prs')},
            'volatile_mode',
        ),
        (
            lambda c: {
                'interior_struct': attrs.evolve(
                    c.interior_struct,
                    zalmoxis=attrs.evolve(
                        c.interior_struct.zalmoxis,
                        core_eos='PALEOS:iron:0.98+CoreAlloy:S:0.02',
                    ),
                )
            },
            'remove the CoreAlloy part',
        ),
        (lambda c: {'accretion': attrs.evolve(c.accretion, module='dummy')}, 'impacts'),
    ],
    ids=['gas pressures', 'typed CoreAlloy core', 'accretion'],
)
def test_split_is_refused_with_a_setup_that_cannot_hold_it(zalmoxis_config, change, match):
    """Each setup is refused with the split on and taken with the split off."""
    sections = change(zalmoxis_config)
    with pytest.raises(ValueError, match=match):
        _with(zalmoxis_config, split=True, **dict(sections))
    assert (
        _with(zalmoxis_config, split=False, **change(zalmoxis_config)).planet.core_split.enabled
        is False
    )


def test_split_is_refused_with_the_spider_structure(proteus_root):
    """The Mercury config (SPIDER structure) loads, and is refused once the split is on."""
    config = read_config_object(proteus_root / 'input' / 'planets' / 'mercury.toml')
    assert config.interior_struct.module == 'spider'
    with pytest.raises(ValueError, match="interior_struct.module = 'zalmoxis'"):
        _with(config, split=True)
    assert _with(config, split=False).interior_struct.module == 'spider'
