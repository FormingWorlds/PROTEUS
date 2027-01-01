"""Tests for ``proteus.config._interior``: the mush rheology section ``MushRheology``.

Covers the ``[interior_energetics.rheology]`` block: the default and the valid and invalid
inputs of the Nur model's critical melt volume fraction, the 'nur' profile requirements,
and the block in ``input/all_options.toml``; and the input domain of the Aragog melt levels.

See docs/How-to/testing.md for the test standards.
"""

from __future__ import annotations

import math

import attrs
import cattrs
import pytest

from proteus.config import converter
from proteus.config._interior import Aragog, MushRheology

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def test_all_options_rheology_block_round_trips():
    """``all_options.toml`` writes out every field of the rheology block, and the block
    parses to the documented defaults."""
    import tomllib

    from helpers import PROTEUS_ROOT

    from proteus.config import read_config_object

    path = PROTEUS_ROOT / 'input' / 'all_options.toml'
    block = tomllib.loads(path.read_text())['interior_energetics']['rheology']
    assert set(block) == set(attrs.fields_dict(MushRheology))
    assert block['nur_critical_melt_volume_fraction'] == 'none'
    r = read_config_object(path).interior_energetics.rheology
    assert isinstance(r, MushRheology)
    assert attrs.asdict(r) == attrs.asdict(MushRheology())


def test_nur_critical_fraction_accepts_value_or_none_and_rejects_range():
    """nur_critical_melt_volume_fraction: unset ('none' or default), or inside (0, 1)."""
    assert MushRheology().nur_critical_melt_volume_fraction is None
    assert (
        MushRheology(nur_critical_melt_volume_fraction='none').nur_critical_melt_volume_fraction
        is None
    )
    assert MushRheology(
        nur_critical_melt_volume_fraction=0.45
    ).nur_critical_melt_volume_fraction == (pytest.approx(0.45))
    for bad in (0.0, 1.0, 1.4, -0.1):
        with pytest.raises(ValueError):
            MushRheology(nur_critical_melt_volume_fraction=bad)


def test_nur_profile_needs_critical_fraction_aragog_and_paleos(monkeypatch):
    """rheology_elastic_prf = 'nur' is disabled even with the PALEOS v2 tables.
    When enabled for this test, it fails without the critical fraction or without Aragog.

    A valid configuration (aragog, PALEOS mantle EOS, v_c = 0.45) loads; the TOML literal
    "none" for the optional fraction loads as None.
    """
    from helpers import PROTEUS_ROOT

    from proteus.config import read_config_object

    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'all_options.toml')
    assert cfg.interior_energetics.rheology.nur_critical_melt_volume_fraction is None
    ie = attrs.evolve(cfg.interior_energetics, rheology_elastic_prf='nur', module='aragog')
    with pytest.raises(ValueError, match='not available yet'):
        attrs.evolve(cfg, interior_energetics=ie)
    monkeypatch.setattr('proteus.config._config.NUR_PROFILE_ENABLED', True)
    with pytest.raises(ValueError, match='nur_critical_melt_volume_fraction'):
        attrs.evolve(cfg, interior_energetics=ie)
    rh = attrs.evolve(ie.rheology, nur_critical_melt_volume_fraction=0.45)
    ie_ok = attrs.evolve(ie, rheology=rh)
    assert (
        attrs.evolve(cfg, interior_energetics=ie_ok).interior_energetics.rheology_elastic_prf
        == 'nur'
    )
    with pytest.raises(ValueError, match='requires interior_energetics.module'):
        attrs.evolve(cfg, interior_energetics=attrs.evolve(ie_ok, module='dummy'))


@pytest.mark.parametrize('module', ['aragog', 'spider'])
@pytest.mark.parametrize('length', ['nearest', 'constant'])
@pytest.mark.parametrize(
    'bc', ['energy_balance', 'core_module', 'gradient', 'bower2018', 'quasi_steady']
)
def test_mixing_length_and_core_boundary(module, length, bc):
    """Both Aragog conditions that use the CMB face need a nonzero length."""
    from proteus.config._interior import Aragog, Interior

    args = dict(module=module, mixing_length=length, aragog=Aragog(core_bc=bc))
    if module == 'aragog' and length == 'nearest' and bc in ('gradient', 'energy_balance'):
        with pytest.raises(ValueError, match=f'mixing_length.*nearest.*{bc}'):
            Interior(**args)
    else:
        config = Interior(**args)
        assert config.mixing_length == length
        assert config.aragog.core_bc == bc


def test_mixing_length_and_core_boundary_reject_unknown_values():
    """Invalid options must fail before the solver uses a boundary condition."""
    from proteus.config._interior import Aragog, Interior

    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')
    scalars = st.none() | st.booleans() | st.integers() | st.floats() | st.text()

    @hypothesis.settings(derandomize=True, deadline=None)
    @hypothesis.given(value=scalars | st.lists(scalars))
    def check(value):
        """Check each option independently of the other field."""
        if value not in ('nearest', 'constant'):
            with pytest.raises(ValueError, match='mixing_length'):
                Interior(module='aragog', mixing_length=value)
        choices = ('energy_balance', 'core_module', 'gradient', 'bower2018', 'quasi_steady')
        if value not in choices:
            with pytest.raises(ValueError, match='core_bc'):
                Aragog(core_bc=value)

    check()


def test_melt_log10visc_accepts_exactly_the_finite_numbers_from_minus_6_to_30():
    """Property: a number is accepted if and only if it is finite and in [-6, 30], and it is
    stored as given; a bool, a string, None and NaN are refused."""
    from proteus.config._interior import Interior

    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')
    numbers = st.integers() | st.integers(-6, 30) | st.floats() | st.floats(-6.0, 30.0)

    @hypothesis.settings(max_examples=300, deadline=None)
    @hypothesis.given(value=numbers | st.none() | st.booleans() | st.text(max_size=5))
    @hypothesis.example(-6.0)
    @hypothesis.example(math.nextafter(-6.0, -7.0))
    @hypothesis.example(30)
    @hypothesis.example(math.nextafter(30.0, 31.0))
    @hypothesis.example(True)
    @hypothesis.example('2.0')
    def check(value):
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if number and -6 <= value <= 30:
            stored = Interior(melt_log10visc=value).melt_log10visc
            assert stored == value and type(stored) is type(value)
            assert 0.0 < 10.0**stored < float('inf')
        else:
            with pytest.raises((TypeError, ValueError), match='melt_log10visc'):
                Interior(melt_log10visc=value)

    check()


def test_melt_viscosity_accepts_exactly_its_two_names():
    """Property: 'constant' and 'mgsio3' are accepted and stored; any other text, a number, a
    bool or None is refused. The default is 'constant'."""
    from proteus.config._interior import Interior

    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')
    names = ('constant', 'mgsio3')
    near = st.sampled_from([*names, 'MgSiO3', 'mgsio3 ', '', 'none'])

    @hypothesis.settings(max_examples=200, deadline=None)
    @hypothesis.given(value=near | st.text() | st.none() | st.booleans() | st.floats())
    def check(value):
        if value in names:
            assert Interior(module='aragog', melt_viscosity=value).melt_viscosity == value
        else:
            with pytest.raises((TypeError, ValueError), match='melt_viscosity'):
                Interior(module='aragog', melt_viscosity=value)

    check()
    assert Interior().melt_viscosity == 'constant'


@pytest.mark.parametrize(
    ('fields', 'why'),
    [
        ({'module': 'spider'}, 'SPIDER'),
        ({'module': 'boundary'}, 'boundary'),
        ({'module': 'aragog', 'const_properties': True}, 'const_log10visc'),
        ({'module': 'aragog'}, None),
        ({'module': 'dummy'}, None),
        ({'module': 'dummy', 'const_properties': True}, None),
    ],
)
def test_the_melt_viscosity_law_needs_an_interior_that_reads_it(fields, why):
    """SPIDER and the boundary interior have a melt viscosity of their own, and
    const_properties replaces that of Aragog, so the law is refused with each of them. Aragog and
    the dummy interior take it, and the constant loads with all."""
    from proteus.config._interior import Interior

    assert Interior(**fields).melt_viscosity == 'constant'
    if why is None:
        assert Interior(**fields, melt_viscosity='mgsio3').melt_viscosity == 'mgsio3'
        return
    with pytest.raises(ValueError, match=f'melt_viscosity.*{why}'):
        Interior(**fields, melt_viscosity='mgsio3')


def test_melt_levels_take_only_0_and_whole_numbers_from_2_to_200():
    """A TOML value loads unchanged when it is a whole number in the range, else the load fails.

    ``true`` is no 1 and 32.7 is not cut to 32, which int() would do.
    """
    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')
    edges = st.sampled_from([0, 1, 2, 200, 201, 32.0, True, '32'])
    others = st.integers() | st.floats() | st.booleans() | st.text(max_size=5) | st.none()

    @hypothesis.settings(max_examples=300, deadline=None, derandomize=True)
    @hypothesis.given(value=edges | st.integers(-10, 210) | others)
    def check(value):
        """Load the value from a table and give it to the class."""
        raw = {'cmb_transition_levels': value}
        if type(value) is int and (value == 0 or 2 <= value <= 200):
            levels = converter.structure(raw, Aragog).cmb_transition_levels
            assert (levels, type(levels)) == (value, int)
        else:
            with pytest.raises(cattrs.errors.ClassValidationError) as error:
                converter.structure(raw, Aragog)
            assert isinstance(error.value.exceptions[0], (TypeError, ValueError))
            with pytest.raises((TypeError, ValueError), match='cmb_transition_levels'):
                Aragog(cmb_transition_levels=value)

    check()


@pytest.mark.parametrize(
    'key', ['activation_energy', 'activation_volume', 'activation_volume_decay_pressure']
)
def test_activation_domain(key):
    """The volume can be zero. Only the decay pressure can be infinite."""
    import math

    from proteus.config._interior import Rheology

    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')

    @hypothesis.given(
        value=st.floats() | st.integers(-10000, 10000) | st.booleans() | st.text()
    )
    @hypothesis.example(value=0)
    @hypothesis.example(value=math.inf)
    @hypothesis.example(value=-math.inf)
    @hypothesis.example(value=math.nan)
    @hypothesis.example(value=5e-324)
    @hypothesis.example(value='300000')
    @hypothesis.example(value=False)
    def check(value):
        """Check the input before any solver call."""
        kwargs = {'activation_energy': 300000, key: value}
        if key == 'activation_energy' and value == 'none':
            assert Rheology(enabled=True, **kwargs).activation_energy is None
            return
        number = type(value) in (float, int)
        valid = number and (value >= 0 if key == 'activation_volume' else value > 0)
        if valid and (math.isfinite(value) or key == 'activation_volume_decay_pressure'):
            assert getattr(Rheology(enabled=True, **kwargs), key) == value
        else:
            with pytest.raises((TypeError, ValueError), match=key):
                Rheology(enabled=True, **kwargs)

    check()


@pytest.mark.parametrize(
    'key,value', [('activation_volume', 5e-6), ('activation_volume_decay_pressure', 50e9)]
)
def test_activation_volume_requires_energy_at_load(tmp_path, key, value):
    """A pressure law without an energy has no effect on homologous viscosity."""
    from tests.interior_energetics.test_aragog_top_slope import _config

    settings = {'enabled': 'true', key: value}
    valid = _config(tmp_path, {**settings, 'activation_energy': 300000})
    assert getattr(valid.interior_energetics.aragog.rheology, key) == value
    with pytest.raises(ValueError, match=key + '.*activation_energy'):
        _config(tmp_path, settings)


@pytest.mark.parametrize(
    'key,value',
    [
        ('activation_energy', 300000),
        ('activation_volume', 1e-6),
        ('activation_volume_decay_pressure', 50e9),
    ],
)
def test_activation_requires_enabled_rheology(tmp_path, monkeypatch, key, value):
    """Reject each activation setting for constant viscosity before importing the solver."""
    import sys

    from tests.interior_energetics.test_aragog_top_slope import _config

    valid = _config(tmp_path, {'enabled': 'true', 'activation_energy': 300000, key: value})
    assert getattr(valid.interior_energetics.aragog.rheology, key) == value
    monkeypatch.setitem(sys.modules, 'aragog.rheology', None)
    with pytest.raises(ValueError, match=r'rheology\.enabled = true'):
        _config(tmp_path, {key: value})


@pytest.mark.parametrize(
    'key', ['activation_energy', 'activation_volume', 'activation_volume_decay_pressure']
)
@pytest.mark.parametrize('value', ['true', 'false', '"300000"', '[1]', 'nan', '-inf'])
def test_activation_wrong_toml_value(tmp_path, key, value):
    """Refuse a nonnumeric or invalid TOML value and name the field."""
    from tests.interior_energetics.test_aragog_top_slope import _config

    valid = {'enabled': 'true', 'activation_energy': 300000, key: 1}
    config = _config(tmp_path, valid)
    assert getattr(config.interior_energetics.aragog.rheology, key) == 1
    with pytest.raises(ValueError, match=rf'aragog\.rheology\.{key}: '):
        _config(tmp_path, {**valid, key: value})


def test_activation_decay_pressure_infinity_is_unquoted(tmp_path):
    """Distinguish TOML infinity from the string with the same spelling."""
    from proteus.config._interior import Rheology
    from tests.interior_energetics.test_aragog_top_slope import _config

    key = 'activation_volume_decay_pressure'
    settings = {'enabled': 'true', 'activation_energy': 300000}
    config = _config(tmp_path, {**settings, key: 'inf'})
    params = config.interior_energetics.aragog.rheology
    assert params.activation_volume_decay_pressure == float('inf')
    with pytest.raises(ValueError, match=key + '.*must be a number'):
        _config(tmp_path, {**settings, key: '"inf"'})
    with pytest.raises(ValueError, match=key + '.*unquoted inf'):
        _config(tmp_path, {**settings, key: 'nan'})
    with pytest.raises(ValueError, match=key + '.*unquoted inf'):
        Rheology(enabled=True, activation_energy=300000, activation_volume_decay_pressure='inf')


@pytest.mark.parametrize(
    'key,value',
    [
        ('activation_energy', 0),
        ('activation_energy', -1),
        ('activation_energy', float('nan')),
        ('activation_energy', float('inf')),
        ('activation_energy', 10**400),
        ('activation_volume', -1),
        ('activation_volume_decay_pressure', 0),
        ('activation_volume_decay_pressure', float('nan')),
        ('activation_volume_decay_pressure', 10**400),
    ],
)
def test_activation_assignment_rejects_invalid_values(key, value):
    """An invalid grid value must leave the rheology unchanged."""
    from proteus.config._interior import Rheology

    params = Rheology(enabled=True, activation_energy=300000)
    initial = getattr(params, key)
    with pytest.raises(ValueError, match=key):
        setattr(params, key, value)
    assert getattr(params, key) == initial


def test_activation_energy_from_grid_round_trips(tmp_path):
    """An integer energy from a NumPy grid must survive the TOML snapshot."""
    import numpy as np

    from proteus.config import read_config_object
    from tests.interior_energetics.test_aragog_top_slope import _config

    config = _config(tmp_path, {'enabled': 'true'})
    rheology = config.interior_energetics.aragog.rheology
    rheology.activation_energy = np.int64(300000)
    path = tmp_path / 'init_coupler.toml'
    config.write(path)
    restored = read_config_object(path).interior_energetics.aragog.rheology
    assert restored.activation_energy == 300000
    assert type(rheology.activation_energy) is float
