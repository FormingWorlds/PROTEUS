"""Tests for ``proteus.config._orbit``: the Obliqua tidal modes and fluid1d-relax options.

Covers the whole-column fluid model ``module_fluid = 'fluid1d-relax'`` and its options under
``orbit.obliqua.fluid``. The melt bulk modulus is no Obliqua option: it comes per layer from
the interior rheology.

See docs/How-to/testing.md for the test standards.
"""

from __future__ import annotations

import re
import tomllib

import pytest

from proteus.config import read_config, read_config_object, structure_config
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
    """module_fluid accepts 'fluid1d-relax' beside the segment models; 'fluid1d_relax',
    a name Obliqua does not read, raises."""
    assert Obliqua().module_fluid == 'fluid0d'
    assert Obliqua(module_fluid='fluid1d-relax').module_fluid == 'fluid1d-relax'
    with pytest.raises(ValueError):
        Obliqua(module_fluid='fluid1d_relax')


def test_fluid1d_relax_defaults():
    """Defaults: fluid layers below 1e8 Pa s, 10 sub-layers."""
    f = ObliquaFluid()
    assert f.visc_fluid == pytest.approx(1e8)
    assert f.n_sub == 10
    # options the pinned Obliqua does not read are no configuration fields
    for name in (
        'omega_sw',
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
        {'visc_fluid': 0.0},
        {'visc_fluid': -1e8},
        {'n_sub': 0},
    ],
    ids=[
        'visc_fluid_zero',
        'visc_fluid_negative',
        'n_sub_zero',
    ],
)
def test_fluid1d_relax_options_reject_invalid(kwargs):
    """Non-positive viscosity cutoffs and zero sub-layers raise.

    The error message names the offending field.
    """
    with pytest.raises(ValueError) as exc:
        ObliquaFluid(**kwargs)
    assert next(iter(kwargs)) in str(exc.value)


def test_fluid1d_relax_options_accept_valid_values():
    """Positive values and one sub-layer are accepted as given."""
    f = ObliquaFluid(visc_fluid=1e9, n_sub=1)
    assert f.visc_fluid == pytest.approx(1e9, rel=1e-12)
    assert f.n_sub == 1
    assert f != ObliquaFluid()  # stored, not replaced by the defaults


@pytest.mark.parametrize('field', ['n', 'm'])
@pytest.mark.parametrize(
    'literal',
    [
        '"none"',
        '"2"',
        '2',
        '[]',
        '["none"]',
        '[2, true]',
        '[2.0]',
        '[-1]',
        '[nan]',
        '[inf]',
        '[[2]]',
    ],
)
def test_obliqua_indices_reject_invalid_values(config_minimal, tmp_path, field, literal):
    """Report the original value before a string can become a list of characters."""
    path = tmp_path / 'orbit.toml'
    path.write_text(config_minimal.read_text() + f'\n[orbit.obliqua]\n{field} = {literal}\n')
    value = tomllib.loads(f'x = {literal}')['x']
    with pytest.raises(ValueError) as error:
        read_config_object(path)
    assert f'orbit.obliqua.{field} = {value!r} must be' in str(error.value)
    assert 'list' in str(error.value) and 'integer' in str(error.value)
    with pytest.raises(ValueError, match=rf'orbit\.obliqua\.{field}'):
        Obliqua(**{field: value})


@pytest.mark.parametrize(
    'field, values, reason',
    [
        ('n', [2, 1], '>= 2'),
        ('m', [0, 3], '<= 2'),
        # The repeat is no end of the list and not its own index; the full stop excludes 40.
        ('n', [5, 4, 2, 4, 6], 'repeated 4.'),
        ('m', [1, 0, 0, 2], 'repeated 0.'),
    ],
)
def test_obliqua_indices_reject_invalid_modes(config_minimal, tmp_path, field, values, reason):
    """Reject an invalid degree, an order without a degree or a repeated entry."""
    path = tmp_path / 'orbit.toml'
    path.write_text(config_minimal.read_text() + f'\n[orbit.obliqua]\n{field} = {values}\n')
    with pytest.raises(ValueError) as error:
        read_config_object(path)
    assert f'orbit.obliqua.{field} = {values!r}' in str(error.value)
    assert reason in str(error.value)
    with pytest.raises(ValueError, match=re.escape(reason)):
        Obliqua(**{field: values})


def test_obliqua_indices_are_independent(config_minimal):
    """Obliqua copies the lists of the raw input, and each instance has its own defaults."""
    raw = read_config(config_minimal)
    indices = {'n': [2, 3], 'm': [3]}
    raw['orbit']['obliqua'] = indices
    options = structure_config(raw, config_minimal).orbit.obliqua
    indices['n'].clear()
    indices['m'].append(3)
    assert options.n == [2, 3]
    assert options.m == [3]
    first, second = Obliqua(), Obliqua()
    assert first.n is not second.n
    assert first.m is not second.m


def test_obliqua_indices_on_assignment():
    """Changing either list must leave a degree for every order."""
    options = Obliqua(n=[3, 2], m=[3])
    message = 'orbit.obliqua.m = [3] must contain orders <= 2 for orbit.obliqua.n = [2]'
    with pytest.raises(ValueError, match=re.escape(message)):
        options.n = [2]
    message = 'orbit.obliqua.m = [4] must contain orders <= 3 for orbit.obliqua.n = [3, 2]'
    with pytest.raises(ValueError, match=re.escape(message)):
        options.m = [4]
    assert options.n == [3, 2]
    assert options.m == [3]


def test_obliqua_indices_reach_wrapper_unchanged(config_minimal):
    """Each order needs at least one matching degree. Both lists retain their order."""
    from proteus.orbit.obliqua import _obliqua_module_cfg

    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')

    raw = read_config(config_minimal)

    @hypothesis.given(data=st.data())
    @hypothesis.settings(derandomize=True, deadline=None)
    def check(data):
        """Preserve both lists and refuse repeats on assignment."""
        n = data.draw(st.lists(st.integers(2, 100), min_size=1, unique=True))
        m = data.draw(st.lists(st.integers(0, max(n)), min_size=1, unique=True))
        raw['orbit']['obliqua'] = {'n': n.copy(), 'm': m.copy()}
        cfg = structure_config(raw, config_minimal)
        options = _obliqua_module_cfg(cfg)
        assert options['n'] == n
        assert options['m'] == m
        with pytest.raises(ValueError, match=rf'repeated {m[0]}\.'):
            cfg.orbit.obliqua.m = [*m, m[0]]
        with pytest.raises(ValueError, match=rf'repeated {n[0]}\.'):
            cfg.orbit.obliqua.n = [*n, n[0]]

    check()
