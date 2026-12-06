"""Tests for ``proteus.config._orbit``: the Obliqua fluid1d-relax options.

Covers the whole-column fluid model ``module_fluid = 'fluid1d-relax'`` and its options under
``orbit.obliqua.fluid``. The melt bulk modulus is no Obliqua option: it comes per layer from
the interior rheology.

See docs/How-to/testing.md for the test standards.
"""

from __future__ import annotations

import pytest

from proteus.config._orbit import Obliqua, ObliquaFluid, ObliquaSolid

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.mark.parametrize('removed', ['bulk_l', 'dbulk_power'])
def test_obliqua_solid_has_no_bulk_modulus_law_options(removed):
    """The interior rheology sets every bulk modulus profile, so the scalar melt bulk
    modulus bulk_l and the drained-law exponent dbulk_power are gone from the solid-tide
    options: passing either raises, while the remaining options keep their defaults."""
    import attrs

    assert removed not in attrs.fields_dict(ObliquaSolid)
    with pytest.raises(TypeError):
        ObliquaSolid(**{removed: 0.5})
    assert ObliquaSolid().porosity_thresh == pytest.approx(3e-2)
    assert ObliquaSolid().ncalc == 1000


def test_module_fluid_accepts_fluid1d_relax_and_rejects_unknown():
    """module_fluid accepts 'fluid1d-relax' beside the segment models; the former name
    'fluid1d_relax', which Obliqua no longer reads, raises."""
    assert Obliqua().module_fluid == 'fluid0d'
    assert Obliqua(module_fluid='fluid1d-relax').module_fluid == 'fluid1d-relax'
    with pytest.raises(ValueError):
        Obliqua(module_fluid='fluid1d_relax')


def test_fluid1d_relax_defaults():
    """Defaults: core switch 1e-5 rad/s, fluid layers below 1e8 Pa s, 10 sub-layers."""
    f = ObliquaFluid()
    assert f.omega_sw == pytest.approx(1e-5)
    assert f.visc_fluid == pytest.approx(1e8)
    assert f.n_sub == 10
    # the removed fluid overwrites are no longer configuration fields
    for name in (
        'mu_reg',
        'eta_eddy',
        'K_min',
        'K_max',
        'loss_fluid',
        'loss_tan',
        'loss_eta_max',
    ):
        assert not hasattr(f, name)


@pytest.mark.parametrize(
    'kwargs',
    [
        {'omega_sw': 0.0},
        {'visc_fluid': 0.0},
        {'visc_fluid': -1e8},
        {'n_sub': 0},
    ],
    ids=[
        'omega_sw_zero',
        'visc_fluid_zero',
        'visc_fluid_negative',
        'n_sub_zero',
    ],
)
def test_fluid1d_relax_options_reject_invalid(kwargs):
    """Non-positive frequency or viscosity cutoffs and zero sub-layers raise.

    The error message names the offending field.
    """
    with pytest.raises(ValueError) as exc:
        ObliquaFluid(**kwargs)
    assert next(iter(kwargs)) in str(exc.value)


def test_fluid1d_relax_options_accept_valid_values():
    """Positive values and one sub-layer are accepted as given."""
    f = ObliquaFluid(omega_sw=3e-5, visc_fluid=1e9, n_sub=1)
    assert (f.omega_sw, f.visc_fluid, f.n_sub) == (3e-5, 1e9, 1)
    assert f != ObliquaFluid()  # stored, not replaced by the defaults
