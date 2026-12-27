"""Tests for ``proteus.config._interior``: the mush rheology section ``MushRheology``.

Covers the ``[interior_energetics.rheology]`` block: the default and the valid and invalid
inputs of the Nur model's critical melt volume fraction, the 'nur' profile requirements,
and the block in ``input/all_options.toml``; and the input domain of the Aragog melt levels.

See docs/How-to/testing.md for the test standards.
"""

from __future__ import annotations

import attrs
import cattrs
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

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


@settings(max_examples=200, deadline=None, derandomize=True)
@given(
    value=st.one_of(
        st.integers(min_value=-10, max_value=210),
        st.integers(),
        st.floats(allow_nan=True, allow_infinity=True),
        st.booleans(),
        st.text(max_size=5),
        st.none(),
    )
)
@example(value=0)
@example(value=1)
@example(value=2)
@example(value=200)
@example(value=201)
@example(value=32.0)
@example(value=True)
@example(value='32')
def test_melt_levels_take_only_0_and_whole_numbers_from_2_to_200(value):
    """A TOML value loads unchanged when it is a whole number in the range, else the load fails.

    ``true`` is no 1 and 32.7 is not cut to 32, which int() would do.
    """
    allowed = type(value) is int and (value == 0 or 2 <= value <= 200)
    raw = {'cmb_transition_levels': value}
    if allowed:
        levels = converter.structure(raw, Aragog).cmb_transition_levels
        assert (levels, type(levels)) == (value, int)
    else:
        with pytest.raises(cattrs.errors.ClassValidationError) as error:
            converter.structure(raw, Aragog)
        assert isinstance(error.value.exceptions[0], (TypeError, ValueError))
        with pytest.raises((TypeError, ValueError), match='cmb_transition_levels'):
            Aragog(cmb_transition_levels=value)
