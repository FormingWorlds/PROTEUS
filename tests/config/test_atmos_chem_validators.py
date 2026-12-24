"""Tests for the [atmos_chem] and [atmos_chem.vulcan] config validators.

Covers `proteus.config._atmos_chem`: each VULCAN solver option, the
scheduling keys `mode` and `times` (including its table of helpfile keys), and the
initial composition `ini_mix` and the upper boundary `escape_bc`
accept a valid value and refuse an invalid one at construction.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from proteus.config import read_config, structure_config
from proteus.config._atmos_chem import AtmosChem, Vulcan

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

INPUT = Path(__file__).resolve().parents[2] / 'input'

# Options that must be strictly positive: tolerances, timesteps [s], step counts,
# particle radius [cm].
_POSITIVE = (
    'yconv_min',
    'conv_step',
    'runtime',
    'dttry',
    'dt_min',
    'atol',
    'mtol',
    'mtol_conv',
    'flux_atol',
    'post_conden_rtol',
    'r_p',
    'agni_T_rtol',
    'agni_max_calls',
)


@pytest.mark.unit
@pytest.mark.parametrize('name', _POSITIVE)
def test_vulcan_positive_options_refuse_zero_and_negative(name):
    """A tolerance, timestep, step count or particle radius of zero or below is
    refused, and a small positive value is kept unchanged."""
    small = 3 if name == 'conv_step' else 1e-30
    assert getattr(Vulcan(**{name: small}), name) == small
    for bad in (0, -small):
        with pytest.raises(ValueError, match=name):
            Vulcan(**{name: bad})


@pytest.mark.unit
@pytest.mark.parametrize('example', ['all_options.toml', 'planets/mercury.toml'])
def test_vulcan_step_tolerance_defaults_to_one_tenth(example):
    """VULCAN starts with a step tolerance of 0.1, which the 2 example files that list every
    option repeat."""
    assert Vulcan().rtol == pytest.approx(0.1)
    shipped = read_config(INPUT / example)
    assert shipped['atmos_chem']['vulcan']['rtol'] == pytest.approx(Vulcan().rtol, rel=1e-12)


@pytest.mark.unit
def test_vulcan_step_tolerance_stays_in_the_range_of_vulcan():
    """A config that sets the step tolerance keeps it from 0.02 to 2.5, the range in which
    VULCAN adapts it. Every other value, NaN and infinity included, is refused."""
    hypothesis = pytest.importorskip('hypothesis')
    floats = hypothesis.strategies.floats
    raw = read_config(INPUT / 'dummy.toml')

    def load(rtol):
        chem = {'module': 'vulcan', 'vulcan': {'rtol': rtol}}
        return structure_config(raw | {'atmos_chem': chem}, 'dummy.toml').atmos_chem.vulcan.rtol

    @hypothesis.settings(derandomize=True, deadline=None, max_examples=50)
    @hypothesis.example(rtol=0.9)
    @hypothesis.example(rtol=float('inf'))
    @hypothesis.example(rtol=float('nan'))
    @hypothesis.example(rtol=math.nextafter(0.02, 0.0))
    @hypothesis.example(rtol=0.02)
    @hypothesis.example(rtol=2.5)
    @hypothesis.example(rtol=math.nextafter(2.5, 3.0))
    @hypothesis.given(rtol=floats() | floats(0.0, 3.0))
    def check(rtol):
        if 0.02 <= rtol <= 2.5:
            assert load(rtol) == rtol
        else:
            with pytest.raises(ValueError, match='rtol'):
                load(rtol)

    check()


@pytest.mark.unit
def test_vulcan_st_factor_lies_strictly_between_zero_and_one():
    """The steady-state test period starts at st_factor times the elapsed
    model time, so st_factor is refused at 0, at 1 and beyond either end."""
    assert Vulcan(st_factor=0.25).st_factor == pytest.approx(0.25)
    assert Vulcan(st_factor=0.999).st_factor == pytest.approx(0.999)
    for bad in (0.0, 1.0, -0.5, 1.5):
        with pytest.raises(ValueError, match='st_factor'):
            Vulcan(st_factor=bad)


@pytest.mark.unit
def test_vulcan_use_vm_mol_refuses_the_upwind_scheme():
    """VULCAN raises at setup when its upwind molecular-diffusion scheme is on,
    so the config refuses use_vm_mol = true and keeps false."""
    assert Vulcan(use_vm_mol=False).use_vm_mol is False
    with pytest.raises(ValueError, match='use_vm_mol'):
        Vulcan(use_vm_mol=True)


@pytest.mark.unit
@pytest.mark.parametrize(
    ('module', 'mode', 'expected'),
    [('none', 'none', None), ('dummy', 'none', None), ('dummy', 'offline', 'offline')],
    ids=['no_module_no_chemistry', 'manual_only', 'automatic_after_run'],
)
def test_atmos_chem_mode_accepts_none_and_offline(module, mode, expected):
    """mode = 'none' (TOML string) becomes None, and 'offline' is kept when a
    chemistry module is selected."""
    chem = AtmosChem(module=module, mode=mode)
    assert chem.mode == expected
    assert chem.times == 'end'  # default snapshot set


@pytest.mark.unit
def test_atmos_chem_mode_refuses_online_as_not_implemented():
    """Coupled chemistry is not implemented, so mode = 'online' is refused with
    a message saying so, with or without a module."""
    for module in ('dummy', 'none'):
        with pytest.raises(ValueError, match='not yet implemented'):
            AtmosChem(module=module, mode='online')
    with pytest.raises(ValueError, match='mode'):
        AtmosChem(module='dummy', mode='manually')  # the retired `when` value


@pytest.mark.unit
def test_atmos_chem_offline_mode_requires_a_module():
    """Automatic chemistry with no module would do nothing, so it is refused;
    the same module with mode none is accepted."""
    with pytest.raises(ValueError, match="requires atmos_chem.module != 'none'"):
        AtmosChem(module='none', mode='offline')
    assert AtmosChem(module='none', mode='none').mode is None


@pytest.mark.parametrize('network', ['SNCHO', 'SNCHO_2024'])
def test_atmos_chem_photo_off_refused_for_each_vulcan_sulfur_network(network):
    """VULCAN has its sulfur networks only with photochemistry, so each of them is refused
    by name without it; with photochemistry it is accepted, and also without it when the
    module is not VULCAN, as the network then goes unused."""
    vulcan = Vulcan(network=network)
    with pytest.raises(
        ValueError, match=f"photo_on = false is not available with .*'{network}'"
    ):
        AtmosChem(module='vulcan', photo_on=False, vulcan=vulcan)
    assert AtmosChem(module='vulcan', photo_on=True, vulcan=vulcan).photo_on is True
    assert AtmosChem(module='dummy', photo_on=False, vulcan=vulcan).photo_on is False


@pytest.mark.parametrize('network', ['CHO', 'NCHO'])
def test_atmos_chem_photo_off_accepted_for_the_networks_without_sulfur(network):
    """CHO and NCHO have a file without photochemistry, so photo_on = false is accepted;
    a name that VULCAN has no network for is refused whatever photo_on is."""
    chem = AtmosChem(module='vulcan', photo_on=False, vulcan=Vulcan(network=network))
    assert (chem.photo_on, chem.vulcan.network) == (False, network)
    with pytest.raises(ValueError, match='network'):
        Vulcan(network=f'{network}_2024')


def test_atmos_chem_network_accepts_four_names_and_nothing_else():
    """Over text and values of a wrong type, only the four network names pass, and the sulfur
    networks need photochemistry; the default is SNCHO, the network of 2025."""
    hypothesis = pytest.importorskip('hypothesis')
    st = hypothesis.strategies
    names = ('CHO', 'NCHO', 'SNCHO', 'SNCHO_2024')
    near = ('sncho', 'SNCHO_2025', 'SNCHO ', '', 'none')
    wrong = st.one_of(st.none(), st.booleans(), st.integers(), st.floats(), st.text())

    @hypothesis.settings(derandomize=True, deadline=None)
    @hypothesis.given(value=st.sampled_from(names + near) | wrong, photo_on=st.booleans())
    def check(value, photo_on):
        if value not in names:
            with pytest.raises(ValueError, match='network'):
                Vulcan(network=value)
            return
        vulcan = Vulcan(network=value)
        if photo_on or 'S' not in value:
            chem = AtmosChem(module='vulcan', photo_on=photo_on, vulcan=vulcan)
            assert (chem.vulcan.network, chem.photo_on) == (value, photo_on)
        else:
            with pytest.raises(ValueError, match=f"photo_on = false.*'{value}'"):
                AtmosChem(module='vulcan', photo_on=photo_on, vulcan=vulcan)

    check()
    assert (Vulcan().network, Vulcan().use_condense) == ('SNCHO', False)


@pytest.mark.unit
def test_atmos_chem_times_accepts_end_all_and_a_list_of_years():
    """'end' and 'all' are kept as strings; a list of times [yr] is kept in
    order and converted to floats, including t = 0 and an integer entry."""
    assert AtmosChem(times='end').times == 'end'
    assert AtmosChem(times='all').times == 'all'
    times = AtmosChem(times=[0, 12.5, 3]).times
    assert times == pytest.approx([0.0, 12.5, 3.0])
    assert all(type(t) is float for t in times)


@pytest.mark.unit
@pytest.mark.parametrize(
    ('times', 'match'),
    [
        ('foo', "'end', 'all' or a list"),
        ([], 'empty list'),
        ([1.0, -1.0], 'finite and >= 0'),
        ([float('nan')], 'finite and >= 0'),
        ([float('inf')], 'finite and >= 0'),
    ],
    ids=['unknown_keyword', 'empty_list', 'negative_time', 'nan_time', 'infinite_time'],
)
def test_atmos_chem_times_refuses_invalid_values(times, match):
    """An unknown keyword, an empty list, or a time that is negative or not
    finite is refused, naming the problem."""
    with pytest.raises(ValueError, match=match):
        AtmosChem(times=times)
    # The default stays valid, so the refusal comes from the value given
    assert AtmosChem().times == 'end'


@pytest.mark.unit
def test_vulcan_agni_coupling_defaults_off_and_call_frequency_is_not_negative():
    """Coupling to AGNI is off by default; agni_call_frq accepts 0 (updates at steady states
    only) and a positive step count, and refuses a negative one."""
    vulcan = Vulcan()
    assert vulcan.couple_agni is False
    assert vulcan.agni_call_frq == 0
    assert Vulcan(agni_call_frq=50).agni_call_frq == 50
    with pytest.raises(ValueError, match='agni_call_frq'):
        Vulcan(agni_call_frq=-1)


@pytest.mark.unit
def test_atmos_chem_times_accepts_a_table_of_helpfile_columns():
    """A table of helpfile keys is kept as float lists, a single number becoming a list
    of one; `end` keeps its bool, and `end = true` alone is a valid table."""
    times = AtmosChem(times={'Time': [100, 1e3], 'Phi_global': 0.01, 'end': True}).times
    assert times == {'Time': [100.0, 1000.0], 'Phi_global': [0.01], 'end': True}
    assert all(type(v) is float for v in times['Time'])
    assert AtmosChem(times={'end': True}).times == {'end': True}


@pytest.mark.unit
@pytest.mark.parametrize(
    ('times', 'match'),
    [
        ({'Foo': [1.0]}, "'Foo' is not a helpfile column"),
        ({'T_surf': []}, 'T_surf has no values'),
        ({'T_surf': [float('inf')]}, 'values must be finite'),
        ({'T_surf': ['a']}, 'could not convert string to float'),
        ({'end': 1}, 'end must be true or false'),
        ({'end': False}, 'selects no targets'),
        ({}, 'selects no targets'),
        ({'Time': [100.0, -5.0]}, 'Time values must be >= 0'),
        ({'T_surf': [True]}, 'must be numbers'),
        ([1.0, True], 'must be numbers'),
    ],
    ids=[
        'unknown_column',
        'empty_values',
        'infinite_value',
        'text_value',
        'end_not_bool',
        'end_false_alone',
        'empty_table',
        'negative_time',
        'bool_in_table',
        'bool_in_list',
    ],
)
def test_atmos_chem_times_refuses_invalid_tables(times, match):
    """A table naming a column the helpfile lacks, a key with no or non-finite values,
    a negative time, a true or false among the values (of a table or a list), a non-bool
    `end`, or a table that selects nothing is refused, naming the problem. Other columns
    may take negative values (none of the default keys is checked here)."""
    with pytest.raises(ValueError, match=match):
        AtmosChem(times=times)
    assert AtmosChem(times={'T_surf': [1500.0]}).times == {'T_surf': [1500.0]}
    assert AtmosChem(times={'F_atm': [-10.0]}).times == {'F_atm': [-10.0]}


@pytest.mark.unit
def test_vulcan_ini_mix_previous_requires_a_fixed_surface():
    """ini_mix = 'previous' is accepted with fix_surf = true and refused with
    fix_surf = false; the other options are accepted with either."""
    assert Vulcan(ini_mix='previous', fix_surf=True).ini_mix == 'previous'
    with pytest.raises(ValueError, match='requires fix_surf = true'):
        Vulcan(ini_mix='previous', fix_surf=False)
    for option in ('profile', 'outgas'):
        assert Vulcan(ini_mix=option, fix_surf=False).ini_mix == option


@pytest.mark.unit
def test_vulcan_ini_mix_refuses_an_unknown_option():
    """An ini_mix outside profile, outgas and previous is refused."""
    with pytest.raises(ValueError, match='ini_mix'):
        Vulcan(ini_mix='bogus')
    assert Vulcan().ini_mix == 'profile'


@pytest.mark.unit
def test_vulcan_defaults_start_from_the_profile_with_a_free_surface():
    """By default VULCAN starts from the climate profile with free surface
    mixing ratios, so 'previous', which needs a fixed surface, has to be
    chosen together with fix_surf = true."""
    vul = Vulcan()
    assert vul.ini_mix == 'profile'
    assert vul.fix_surf is False
    with pytest.raises(ValueError, match='requires fix_surf = true'):
        Vulcan(ini_mix='previous')


@pytest.mark.unit
def test_vulcan_escape_bc_requires_a_fixed_surface():
    """escape_bc = true is accepted with fix_surf = true and refused with
    fix_surf = false, since a free surface does not close the mass budget;
    escape_bc = false is accepted with either and is the default."""
    assert Vulcan().escape_bc is False
    assert Vulcan(escape_bc=True, fix_surf=True).escape_bc is True
    with pytest.raises(
        ValueError,
        match='`Setting escape_bc = true` requires `fix_surf = true` in order to conserve mass',
    ):
        Vulcan(escape_bc=True, fix_surf=False)
    with pytest.raises(ValueError, match='escape_bc'):
        Vulcan(escape_bc=True)
    for fix_surf in (True, False):
        assert Vulcan(escape_bc=False, fix_surf=fix_surf).escape_bc is False
