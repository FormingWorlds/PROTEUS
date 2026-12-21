"""Unit tests for planet config validators (config/_planet.py).

Covers the initial entropy gradient rules: ini_dsdr must be finite in every
temperature mode, and a liquidus_super initial condition takes no positive
gradient.

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import pytest

pytest.importorskip('hypothesis')

from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.config._planet import Elements, InteriorChem, Planet  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.mark.parametrize('dsdr', [4.698e-6, 1e-12])
def test_positive_ini_dsdr_is_rejected_with_liquidus_super(dsdr):
    """A positive ini_dsdr, however small, lowers the deep entropy below the
    certified molten adiabat, so liquidus_super rejects it and the message
    names both fields."""
    with pytest.raises(ValueError) as exc:
        Planet(temperature_mode='liquidus_super', ini_dsdr=dsdr)

    msg = str(exc.value)
    assert 'planet.ini_dsdr' in msg
    assert 'liquidus_super' in msg


@pytest.mark.parametrize(
    ('mode', 'dsdr'),
    [
        ('liquidus_super', -4.698e-6),
        ('liquidus_super', 0.0),
        ('isentropic', 4.698e-6),
        ('adiabatic_from_cmb', 4.698e-6),
    ],
)
def test_ini_dsdr_accepted_where_it_cannot_erode_the_margin(mode, dsdr):
    """Zero and negative gradients keep liquidus_super valid (the boundary
    case 0 included), and other temperature modes keep any sign."""
    planet = Planet(temperature_mode=mode, ini_dsdr=dsdr)

    assert planet.ini_dsdr == pytest.approx(dsdr, abs=0.0)
    assert planet.temperature_mode == mode


@pytest.mark.parametrize('mode', ['liquidus_super', 'isentropic', 'adiabatic_from_cmb'])
@pytest.mark.parametrize('dsdr', [float('nan'), float('inf'), float('-inf')])
def test_non_finite_ini_dsdr_is_rejected_in_every_mode(mode, dsdr):
    """A non-finite ini_dsdr passes every comparison as False and gives a
    non-finite initial entropy profile in every mode, so it is rejected."""
    with pytest.raises(ValueError, match='is not finite') as exc:
        Planet(temperature_mode=mode, ini_dsdr=dsdr)
    assert 'planet.ini_dsdr' in str(exc.value)


@pytest.mark.parametrize('choice', ['mgsio3', 'bulk_BSE', 'mgsio3_kd'])
def test_partition_coefficient_prescriptions_are_accepted(choice):
    """Every redox-tracker prescription is valid, and mgsio3 is the default."""
    assert InteriorChem(partition_coefficients=choice).partition_coefficients == choice
    assert InteriorChem().partition_coefficients == 'mgsio3'


@pytest.mark.parametrize('bad', ['bulk_bse', 'MgSiO3', 'schaefer', ''])
def test_unknown_partition_coefficient_prescription_is_rejected(bad):
    """A misspelt prescription fails at config load rather than at the first
    tracker call, deep into a run."""
    from proteus.interior_chem.redox import PARTITION_PRESCRIPTIONS

    with pytest.raises(ValueError) as exc:
        InteriorChem(partition_coefficients=bad)
    assert 'partition_coefficients' in str(exc.value)
    assert f"(got '{bad}')" in str(exc.value)
    # The config accepts exactly the sets the tracker implements.
    assert tuple(exc.value.args[2]) == PARTITION_PRESCRIPTIONS
    # Assignment after construction is validated too.
    chem = InteriorChem()
    with pytest.raises(ValueError):
        chem.partition_coefficients = bad
    assert chem.partition_coefficients == 'mgsio3'


@pytest.mark.parametrize(
    'choice',
    [
        'deng2020',
        'keane_table',
    ],
)
def test_redox_melt_eos_choices_are_accepted(choice):
    """Every melt EOS of the redox pressure term is valid, and keane_table, the
    one valid to super-Earth mantle pressures, is the default."""
    assert InteriorChem(redox_dV_eos=choice).redox_dV_eos == choice
    assert InteriorChem().redox_dV_eos == 'keane_table'


@pytest.mark.parametrize('bad', ['Deng2020', 'keane', 'keane_deng', ''])
def test_unknown_redox_melt_eos_is_rejected(bad):
    """A misspelt melt EOS fails at config load, and the config accepts exactly
    the models eos_deng implements."""
    from proteus.interior_chem.eos_deng import MODELS

    with pytest.raises(ValueError) as exc:
        InteriorChem(redox_dV_eos=bad)
    assert 'redox_dV_eos' in str(exc.value)
    assert tuple(exc.value.args[2]) == MODELS
    chem = InteriorChem()
    with pytest.raises(ValueError):
        chem.redox_dV_eos = bad
    assert chem.redox_dV_eos == 'keane_table'


def test_redox_options_sit_in_the_interior_chem_section():
    """The tracker options are read from [planet.interior_chem], which a Planet
    builds with its defaults when the TOML omits the section."""
    planet = Planet(interior_chem=InteriorChem(metal_saturation=True, redox_dV_eos='deng2020'))
    assert planet.interior_chem.metal_saturation is True
    assert planet.interior_chem.redox_dV_eos == 'deng2020'
    default = Planet().interior_chem
    assert default == InteriorChem()
    assert default.ferric_fraction_initial == pytest.approx(0.1, abs=0.0)
    assert default.metal_saturation is False
    # The radial fO2 profile carries the pressure term unless switched off.
    assert default.fO2_pressure_term is True
    assert InteriorChem(fO2_pressure_term=False).fO2_pressure_term is False
    for key in ('ferric_fraction_initial', 'metal_saturation', 'partition_coefficients'):
        assert not hasattr(Planet(), key)


def test_redox_keys_left_directly_under_planet_are_unknown():
    """A config written before the [planet.interior_chem] section keeps the
    tracker options under [planet]; they are reported as unknown keys rather
    than silently replaced by the defaults, and the new location is accepted."""
    from proteus.config.orphans import find_key_problems

    old = {'planet': {'metal_saturation': True, 'redox_dV_eos': 'keane_table'}}
    orphans, mistyped = find_key_problems(old)
    assert orphans == ['planet.metal_saturation', 'planet.redox_dV_eos']
    assert mistyped == []
    new = {
        'planet': {'interior_chem': {'metal_saturation': True, 'redox_dV_eos': 'keane_table'}}
    }
    assert find_key_problems(new) == ([], [])


@pytest.mark.parametrize('choice', ['base', 'max_afe'])
def test_metal_saturation_cell_choices_are_accepted(choice):
    """Both metal-saturation cells are valid, and the Schaefer et al. (2024)
    magma-ocean base is the default."""
    assert InteriorChem(metal_saturation_cell=choice).metal_saturation_cell == choice
    assert InteriorChem().metal_saturation_cell == 'base'


@pytest.mark.parametrize('bad', ['Base', 'max', 'top', ''])
def test_unknown_metal_saturation_cell_is_rejected(bad):
    """A misspelt cell choice fails at config load, before the tracker runs."""
    with pytest.raises(ValueError) as exc:
        InteriorChem(metal_saturation_cell=bad)
    assert 'metal_saturation_cell' in str(exc.value)
    chem = InteriorChem()
    with pytest.raises(ValueError):
        chem.metal_saturation_cell = bad
    assert chem.metal_saturation_cell == 'base'


@pytest.mark.parametrize('choice', ['komabayashi2014', 'lange_carmichael'])
def test_feo_volume_choices_are_accepted(choice):
    """Both FeO volumes are valid, and the paper's Komabayashi (2014) is the default."""
    assert InteriorChem(feo_volume=choice).feo_volume == choice
    assert InteriorChem().feo_volume == 'komabayashi2014'


@pytest.mark.parametrize('bad', ['komabayashi', 'LC', ''])
def test_unknown_feo_volume_is_rejected(bad):
    """A misspelt FeO volume fails at config load, and the config accepts exactly
    the volumes eos_deng implements."""
    from proteus.interior_chem.eos_deng import FEO_VOLUMES

    with pytest.raises(ValueError) as exc:
        InteriorChem(feo_volume=bad)
    assert 'feo_volume' in str(exc.value)
    assert tuple(exc.value.args[2]) == FEO_VOLUMES
    chem = InteriorChem()
    with pytest.raises(ValueError):
        chem.feo_volume = bad
    assert chem.feo_volume == 'komabayashi2014'


@pytest.mark.parametrize('choice', ['none', 'convective_transit'])
def test_metal_saturation_relaxation_choices_are_accepted(choice):
    """Both relaxation modes are valid, and Schaefer et al.'s (2024) reaction
    within the step is the default."""
    from proteus.interior_chem.metal_relaxation import RELAXATION_MODES

    assert (
        InteriorChem(metal_saturation_relaxation=choice).metal_saturation_relaxation == choice
    )
    assert InteriorChem().metal_saturation_relaxation == 'none'
    assert choice in RELAXATION_MODES


@pytest.mark.parametrize('bad', ['None', 'convective', 'tau', ''])
def test_unknown_metal_saturation_relaxation_is_rejected(bad):
    """A misspelt relaxation mode fails at config load, and the config accepts
    exactly the modes metal_relaxation implements."""
    from proteus.interior_chem.metal_relaxation import RELAXATION_MODES

    with pytest.raises(ValueError) as exc:
        InteriorChem(metal_saturation_relaxation=bad)
    assert 'metal_saturation_relaxation' in str(exc.value)
    assert tuple(exc.value.args[2]) == RELAXATION_MODES


@pytest.mark.parametrize('choice', ['disproportionation', 'iwstar'])
def test_metal_saturation_model_choices_are_accepted(choice):
    """Both metal models are valid, and the Kowalski & Spencer disproportionation
    of Schaefer et al. (2024) stays the default, so existing configs keep their
    behaviour."""
    from proteus.interior_chem.redox import METAL_MODELS

    assert InteriorChem(metal_saturation_model=choice).metal_saturation_model == choice
    assert InteriorChem().metal_saturation_model == 'disproportionation'
    assert choice in METAL_MODELS


@pytest.mark.parametrize('bad', ['IWstar', 'iw', 'kowalski_spencer', ''])
def test_unknown_metal_saturation_model_is_rejected(bad):
    """A misspelt metal model fails at config load, and the config accepts
    exactly the models the tracker implements."""
    from proteus.interior_chem.redox import METAL_MODELS

    with pytest.raises(ValueError) as exc:
        InteriorChem(metal_saturation_model=bad)
    assert 'metal_saturation_model' in str(exc.value)
    assert tuple(exc.value.args[2]) == METAL_MODELS
    chem = InteriorChem()
    with pytest.raises(ValueError):
        chem.metal_saturation_model = bad
    assert chem.metal_saturation_model == 'disproportionation'


@pytest.mark.parametrize('good', [1.0, 0.79, 0.05])
def test_metal_activity_in_the_open_closed_unit_interval_is_accepted(good):
    """An Fe activity in (0, 1] is valid: 1 is pure Fe (the default), 0.79 the
    McDonough (2003) core alloy of Hirschmann (2022) Table 1."""
    assert InteriorChem(metal_activity=good).metal_activity == pytest.approx(good, rel=0, abs=0)
    assert InteriorChem().metal_activity == pytest.approx(1.0, rel=0, abs=0)


@pytest.mark.parametrize('bad', [0.0, -0.1, 1.2])
def test_metal_activity_outside_the_unit_interval_is_rejected(bad):
    """An activity of 0 or below would put log10(a_Fe) at -inf or undefined, and
    one above 1 describes no metal; both fail at config load."""
    with pytest.raises(ValueError) as exc:
        InteriorChem(metal_activity=bad)
    assert 'metal_activity' in str(exc.value)
    chem = InteriorChem()
    with pytest.raises(ValueError):
        chem.metal_activity = bad
    assert chem.metal_activity == pytest.approx(1.0, rel=0, abs=0)


def test_metal_saturation_at_start_is_off_by_default():
    """The first tracker call skips the metal step unless asked, as Schaefer et
    al. (2024), who check only after the first solid forms."""
    assert InteriorChem().metal_saturation_at_start is False
    assert InteriorChem(metal_saturation_at_start=True).metal_saturation_at_start is True


@pytest.mark.parametrize('value', ['reference', 'start'])
def test_o_seed_at_choices_are_accepted_and_reference_is_the_default(value):
    """The fO2 start mode seeds at the reference temperature by default, or at the start state."""
    assert Elements(O_seed_at=value).O_seed_at == value
    assert Elements().O_seed_at == 'reference'


@pytest.mark.parametrize('bad', ['Reference', 'ref', 'T0', ''])
def test_unknown_o_seed_at_is_rejected(bad):
    """Only the two seed states exist; the message names the field."""
    with pytest.raises(ValueError, match='O_seed_at') as exc:
        Elements(O_seed_at=bad)
    assert repr(bad) in str(exc.value)


@settings(max_examples=200, deadline=None)
@given(st.floats(min_value=1000.0, max_value=3000.0))
def test_o_seed_t_inside_the_buffer_calibration_is_accepted(T):
    """Any finite T_ref [K] in the calibrated 1000-3000 K range of the IW fit is kept as given."""
    try:
        assert Elements(O_seed_T=T).O_seed_T == T
    except ValueError as err:
        pytest.fail(f'a calibrated temperature was refused: {err}')
    assert Elements().O_seed_T == pytest.approx(2173.0, rel=1e-15)


@settings(max_examples=200, deadline=None)
@given(
    st.one_of(
        st.floats(max_value=1000.0, exclude_max=True),
        st.floats(min_value=3000.0, exclude_min=True),
        st.just(float('nan')),
    )
)
def test_o_seed_t_outside_the_calibration_or_not_finite_is_rejected(T):
    """Zero, negative, NaN, infinite and out-of-range temperatures are refused with the range."""
    with pytest.raises(ValueError, match='O_seed_T') as exc:
        Elements(O_seed_T=T)
    assert '1000' in str(exc.value) and '3000' in str(exc.value)


@pytest.mark.parametrize('bad', [True, False, '2173', None])
def test_o_seed_t_of_the_wrong_type_is_rejected(bad):
    """A TOML boolean or a string is not a temperature, even where it would compare as one."""
    with pytest.raises((TypeError, ValueError), match='O_seed_T') as err:
        Elements(O_seed_T=bad)
    assert err.type is TypeError
    assert Elements(O_seed_T=2173).O_seed_T == 2173


def test_oxygen_start_defaults():
    """The offset sets the initial free oxygen at the reference temperature."""
    planet = Planet()
    assert planet.fO2_source == 'from_O_budget'
    assert planet.elements.O_mode == 'ic_chemistry'
    assert planet.elements.O_seed_at == 'reference'
    assert planet.elements.O_seed_T == 2173


@given(
    st.sampled_from(['user_constant', 'from_O_budget', 'from_mantle_redox']),
    st.one_of(st.none(), st.booleans(), st.floats(), st.integers(), st.text()),
)
def test_invalid_oxygen_source(valid, value):
    """Only the three named oxygen laws are valid."""
    planet = Planet(fO2_source=valid)
    if value not in ('user_constant', 'from_O_budget', 'from_mantle_redox'):
        with pytest.raises((TypeError, ValueError), match='fO2_source'):
            planet.fO2_source = value
        assert planet.fO2_source == valid
        with pytest.raises((TypeError, ValueError), match='fO2_source'):
            Planet(fO2_source=value)
