"""Tests for the [atmos_chem] and [atmos_chem.vulcan] config validators.

Covers `proteus.config._atmos_chem`: each VULCAN solver option, the
scheduling keys `mode` and `times` (including its table of helpfile keys), and the
initial composition `ini_mix` and the upper boundary `escape_bc`
accept a valid value and refuse an invalid one at construction. Condensation, with or
without settling, needs molecular diffusion, at construction and through the reader of
config files.
"""

from __future__ import annotations

import itertools
import sys

import cattrs
import pytest
import tomlkit
from helpers import PROTEUS_ROOT

from proteus.config import converter, read_config, read_config_object
from proteus.config._atmos_chem import AtmosChem, Vulcan

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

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
    'rtol',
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


@pytest.mark.unit
def test_atmos_chem_photo_off_refused_only_for_the_vulcan_sncho_network():
    """VULCAN has no SNCHO network without photochemistry, so that combination is refused
    by name; without photochemistry CHO and NCHO are accepted, and so is SNCHO when the
    module is not VULCAN, as the network then goes unused."""
    with pytest.raises(ValueError, match="photo_on = false is not available with .*'SNCHO'"):
        AtmosChem(module='vulcan', photo_on=False, vulcan=Vulcan(network='SNCHO'))
    for network in ('CHO', 'NCHO'):
        chem = AtmosChem(module='vulcan', photo_on=False, vulcan=Vulcan(network=network))
        assert chem.photo_on is False
    assert (
        AtmosChem(module='dummy', photo_on=False, vulcan=Vulcan(network='SNCHO')).photo_on
        is False
    )
    assert AtmosChem(module='vulcan', photo_on=True, vulcan=Vulcan(network='SNCHO')).photo_on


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


@pytest.mark.parametrize('module', ['vulcan', 'dummy', 'none'])
def test_a_config_file_with_condensation_needs_molecular_diffusion(
    tmp_path, monkeypatch, module
):
    """VULCAN condenses gas, and applies the settling velocity, only with molecular diffusion. Of
    the 8 combinations of condensation, settling and diffusion in a config file, the reader
    refuses the two that condense without diffusion, each with one line that names both keys and
    what to change; without VULCAN, or without condensation, the file loads as written."""
    monkeypatch.setitem(sys.modules, 'vulcan', object())  # the package can be absent
    raw = read_config(PROTEUS_ROOT / 'input' / 'minimal.toml')
    explained = {
        True: (
            'use_settling',
            'VULCAN ignores the settling velocity without molecular diffusion; switch '
            'molecular diffusion on, which condensation needs too, or settling off',
        ),
        False: (
            'use_condense',
            'VULCAN condenses no gas without molecular diffusion; switch molecular diffusion '
            'on or condensation off',
        ),
    }
    refused = []
    for condense, settling, diffusion in itertools.product((True, False), repeat=3):
        raw['atmos_chem'] = {
            'module': module,
            'moldiff_on': diffusion,
            'vulcan': {'use_condense': condense, 'use_settling': settling},
        }
        path = tmp_path / 'case.toml'
        path.write_text(tomlkit.dumps(raw))
        try:
            chem = read_config_object(path).atmos_chem
        except ValueError as err:
            refused.append((condense, settling, diffusion))
            _, reason, _ = str(err).splitlines()  # between the file name and the reference
            key, why = explained[settling]
            pair = f'atmos_chem.vulcan.{key} = true needs atmos_chem.moldiff_on = true'
            assert reason == f'  {pair}, because {why}'
        else:
            read = (chem.vulcan.use_condense, chem.vulcan.use_settling, chem.moldiff_on)
            assert read == (condense, settling, diffusion)
    pairs = [(True, True, False), (True, False, False)]
    assert refused == (pairs if module == 'vulcan' else [])


@pytest.mark.parametrize(
    'settling, key',
    [(True, 'use_settling'), (False, 'use_condense')],
    ids=['settling', 'no-settling'],
)
def test_switching_molecular_diffusion_off_is_refused_while_gas_condenses(settling, key):
    """The rule holds when a section is built and when moldiff_on is set on an existing one: the
    assignment is refused and the value stays true; with condensation off it is accepted."""
    vulcan = Vulcan(use_condense=True, use_settling=settling)
    with pytest.raises(ValueError, match=f'{key} = true needs'):
        AtmosChem(module='vulcan', vulcan=vulcan, moldiff_on=False)
    chem = AtmosChem(module='vulcan', vulcan=vulcan)
    with pytest.raises(ValueError, match=f'{key} = true needs'):
        chem.moldiff_on = False
    assert chem.moldiff_on is True
    chem.vulcan.use_condense = False
    chem.moldiff_on = False
    assert chem.moldiff_on is False


def test_only_booleans_without_a_refused_combination_build_a_vulcan_section():
    """Over TOML values of any type for the 3 settings, the section builds exactly when all are
    booleans and condensation has molecular diffusion; it then holds them as written."""
    hypothesis = pytest.importorskip('hypothesis')
    st = hypothesis.strategies
    value = (
        st.booleans() | st.integers(-1, 2) | st.floats() | st.sampled_from(['true', 'none', ''])
    )

    @hypothesis.settings(max_examples=200, deadline=None)
    @hypothesis.given(condense=value, settling=value, diffusion=value)
    @hypothesis.example(condense=True, settling=True, diffusion=False)
    @hypothesis.example(condense=True, settling=False, diffusion=False)
    @hypothesis.example(condense=False, settling=True, diffusion=False)
    @hypothesis.example(condense=True, settling=True, diffusion=0)
    def check(condense, settling, diffusion):
        flags = (condense, settling, diffusion)
        section = {
            'module': 'vulcan',
            'moldiff_on': diffusion,
            'vulcan': {'use_condense': condense, 'use_settling': settling},
        }
        booleans = all(isinstance(f, bool) for f in flags)
        if booleans and (diffusion or not condense):
            chem = converter.structure(section, AtmosChem)
            read = (chem.vulcan.use_condense, chem.vulcan.use_settling, chem.moldiff_on)
            assert read == flags
        else:
            with pytest.raises(cattrs.ClassValidationError) as refusal:
                converter.structure(section, AtmosChem)
            by_rule = refusal.group_contains(
                ValueError, match='needs atmos_chem.moldiff_on = true'
            )
            assert by_rule == booleans

    check()
