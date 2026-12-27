"""``interior_energetics.surface_flux_law``: its values and the settings that 'follow' needs."""

from __future__ import annotations

import pytest
from helpers import PROTEUS_ROOT

from proteus.config import read_config, structure_config
from proteus.config._interior import Interior

pytest.importorskip('hypothesis')
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

ALLOWED = {
    'interior_energetics': {
        'module': 'aragog',
        'surface_bc_mode': 'flux',
        'aragog': {'solver_method': 'cvode', 'core_bc': 'energy_balance'},
    },
    'atmos_clim': {'module': 'agni', 'surf_state': 'skin', 'surface_d': 0.01},
    'planet': {'prevent_warming': False},
}


# settings that another check asks for next to a value of the test
WITH = {
    ('interior_energetics.aragog.lid_mush_base', True): {
        'interior_energetics.aragog.rheology.enabled': True
    },
    ('atmos_clim.module', 'dummy'): {'atmos_clim.rayleigh': False},
    ('atmos_clim.surface_d', 'saturation'): {'atmos_clim.surface_k': 'saturation'},
}


def load(law, chosen=None):
    """Load a configuration with ``law`` on top of ALLOWED and the ``chosen`` settings."""
    raw = read_config(PROTEUS_ROOT / 'input' / 'minimal.toml')
    for section, fields in ALLOWED.items():
        raw[section] = {
            **raw.get(section, {}),
            **{k: dict(v) if isinstance(v, dict) else v for k, v in fields.items()},
        }
    raw['interior_energetics']['surface_flux_law'] = law
    for field, value in (chosen or {}).items():
        *path, name = field.split('.')
        part = raw
        for key in path:
            part = part.setdefault(key, {})
        part[name] = value
    return structure_config(raw, 'case.toml')


def test_the_flux_is_held_by_default():
    """A configuration without the field runs with the held flux."""
    assert Interior.__attrs_attrs__.surface_flux_law.default == 'held'
    assert load('held').interior_energetics.surface_flux_law == 'held'


@pytest.mark.parametrize('core_bc', ['quasi_steady', 'energy_balance', 'core_module'])
@pytest.mark.parametrize('surface_d', [0.01, 'convection'])
def test_a_flux_that_follows_the_surface_loads(core_bc, surface_d):
    """The law runs on 3 core boundaries, with a layer of fixed thickness or from convection."""
    config = load(
        'follow',
        {'interior_energetics.aragog.core_bc': core_bc, 'atmos_clim.surface_d': surface_d},
    )
    assert config.interior_energetics.surface_flux_law == 'follow'
    assert config.interior_energetics.aragog.core_bc == core_bc
    assert config.atmos_clim.surface_d == surface_d


@pytest.mark.parametrize(
    'setting, value',
    [
        ('interior_energetics.module', 'spider'),
        ('interior_energetics.module', 'dummy'),
        ('interior_energetics.surface_bc_mode', 'grey_body'),
        ('interior_energetics.const_properties', True),
        ('interior_energetics.aragog.solver_method', 'radau'),
        ('interior_energetics.aragog.core_bc', 'gradient'),
        ('interior_energetics.aragog.lid_mush_base', True),
        ('atmos_clim.module', 'janus'),
        ('atmos_clim.module', 'dummy'),
        ('atmos_clim.surf_state', 'fixed'),
        ('atmos_clim.surface_d', 'saturation'),
        ('planet.prevent_warming', True),
    ],
)
def test_a_setting_without_the_law_is_refused_by_name(setting, value):
    """The message names the law and the setting that does not go with it. The held flux loads
    with each of these settings, so the refusal comes from the law."""
    chosen = {setting: value, **WITH.get((setting, value), {})}
    with pytest.raises(ValueError, match="surface_flux_law = 'follow'") as error:
        load('follow', chosen)
    assert setting in str(error.value) and repr(value) in str(error.value)
    assert load('held', chosen).interior_energetics.surface_flux_law == 'held'


@settings(max_examples=200, deadline=None)
@given(
    st.sampled_from([None, True, False, 0, 1.0, float('nan'), 'Follow', 'none', '', ['held']])
    | st.text().filter(lambda s: s not in ('held', 'follow'))
)
def test_any_other_value_of_the_law_is_refused(value):
    """The field takes the 2 names and nothing else."""
    with pytest.raises(ValueError, match='surface_flux_law'):
        Interior(surface_flux_law=value)
    assert Interior(surface_flux_law='follow').surface_flux_law == 'follow'
