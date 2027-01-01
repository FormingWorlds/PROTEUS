"""Tests for atmos_clim config validators."""

from __future__ import annotations

import logging
import math
import re
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from proteus.config import read_config, structure_config
from proteus.config._atmos_clim import (
    DOC_GROUPS,
    Agni,
    AtmosClim,
    Dummy,
    surf_state_to_int,
    valid_agni,
    valid_p_obs,
    valid_rayleigh,
    valid_surface_skin,
)
from proteus.utils.data import SPECTRAL_FILE_FOLDERS

hypothesis = pytest.importorskip('hypothesis')
st = hypothesis.strategies

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _make_agni_instance(**kwargs):
    """Build a stand-in for the AtmosClim attrs instance used by valid_agni.

    On this branch, `spectral_group`, `spectral_bands`, `p_top`, and `p_obs`
    live on the parent AtmosClim class (shared with JANUS), and AGNI-specific
    fields live under `agni`.
    """
    parent_defaults = {
        'module': 'agni',
        'surf_state': 'fixed',
        'spectral_group': 'Honeyside',
        'spectral_bands': '64',
        'p_top': 1e-5,
        'num_levels': 50,
        'surf_level_density': 1.0,
        'p_obs': 1e-3,
    }
    agni_defaults = {
        'psurf_thresh': 1.0,
        'solve_energy': True,
        'latent_heat': False,
        'rainout': True,
        'spectral_file': None,
        'chemistry': 'none',
        'load_all_opacities': True,
        'real_gas': False,
        'helium_table': False,
    }
    parent_overrides = {k: kwargs.pop(k) for k in list(kwargs) if k in parent_defaults}
    parent_defaults.update(parent_overrides)
    agni_defaults.update(kwargs)
    return SimpleNamespace(agni=SimpleNamespace(**agni_defaults), **parent_defaults)


@pytest.mark.unit
def test_valid_rayleigh_rejects_dummy_module():
    """Rayleigh scattering cannot be enabled with the dummy atmos_clim
    module; the validator raises with an 'incompatible with Rayleigh
    scattering' message.
    """
    instance = SimpleNamespace(module='dummy', agni=SimpleNamespace(spectral_file=None))
    with pytest.raises(ValueError, match='incompatible with Rayleigh scattering'):
        valid_rayleigh(instance, attribute=None, value=True)
    # Discrimination: the same instance with value=False must NOT raise,
    # so the rejection is driven by the rayleigh flag, not the dummy
    # module alone. A regression that hard-raised on every call would
    # also raise here.
    assert valid_rayleigh(instance, attribute=None, value=False) is None


@pytest.mark.unit
def test_valid_rayleigh_rejects_agni_greygas():
    """Rayleigh scattering cannot be enabled with AGNI's grey-gas RT
    (no band structure to scatter in); the validator raises with a
    'grey gas is incompatible' message.
    """
    instance = SimpleNamespace(module='agni', agni=SimpleNamespace(spectral_file='greygas'))
    with pytest.raises(ValueError, match='grey gas is incompatible with Rayleigh scattering'):
        valid_rayleigh(instance, attribute=None, value=True)
    # Discrimination: swapping the spectral_file from greygas to a real
    # band-resolved path on the same AGNI instance must make the
    # validator pass. A regression that rejected every AGNI value
    # regardless of the spectral file would still raise here.
    instance.agni.spectral_file = '/path/to/sw_lw.spc'
    assert valid_rayleigh(instance, attribute=None, value=True) is None


@pytest.mark.unit
def test_valid_rayleigh_passes_when_disabled():
    """valid_rayleigh is a no-op when rayleigh is False.

    Both module='dummy' and the AGNI-greygas combination would normally
    raise; passing value=False must short-circuit before either guard.
    """
    instance = SimpleNamespace(module='dummy', agni=SimpleNamespace(spectral_file='greygas'))
    result = valid_rayleigh(instance, attribute=None, value=False)
    assert result is None  # contract: validator returns None silently on the pass path
    assert instance.module == 'dummy'  # validator must not mutate the input instance


@pytest.mark.unit
def test_valid_agni_allows_greygas_spectral_file():
    """AGNI with ``spectral_file='greygas'`` is the analytic grey-gas
    configuration; the validator accepts it silently.

    The other AGNI checks (psurf_thresh > p_top, p_obs > p_top, surf_state,
    solve_energy) all pass with the defaults; the spectral_file branch is
    what this test pins.
    """
    instance = _make_agni_instance(spectral_file='greygas')
    result = valid_agni(instance, attribute=None, value=None)
    assert result is None  # contract: validator returns None silently on the pass path
    assert instance.agni.spectral_file == 'greygas'  # no mutation of the greygas marker


@pytest.mark.unit
def test_valid_agni_rejects_missing_spectral_file_path():
    """A non-existent spectral file path raises FileNotFoundError with the
    'AGNI spectral file not found' message, so a typo in config does not
    silently fall back to a different file.
    """
    instance = _make_agni_instance(spectral_file='/this/path/does/not/exist.spc')
    with pytest.raises(FileNotFoundError, match='AGNI spectral file not found'):
        valid_agni(instance, attribute=None, value=None)
    # Discrimination: swapping to the analytic 'greygas' sentinel must
    # pass on the same instance, so the rejection is driven by the
    # missing path, not by all string spectral_files. A regression
    # that always rejected non-None spectral_file would still raise
    # here.
    instance.agni.spectral_file = 'greygas'
    assert valid_agni(instance, attribute=None, value=None) is None


@pytest.mark.unit
def test_valid_agni_requires_spectral_group_when_no_file():
    """With no explicit spectral file, ``spectral_group`` must be set so
    the runtime can construct the file path; an empty value raises.
    """
    instance = _make_agni_instance(spectral_file=None, spectral_group='')
    with pytest.raises(ValueError, match='Must set atmos_clim.spectral_group'):
        valid_agni(instance, attribute=None, value=None)
    # Discrimination: restoring a non-empty spectral_group on the same
    # instance must make the validator pass. A regression that
    # rejected every spectral_file=None instance regardless of the
    # group would still raise here.
    instance.spectral_group = 'Honeyside'
    assert valid_agni(instance, attribute=None, value=None) is None


@pytest.mark.unit
def test_valid_agni_requires_spectral_bands_when_no_file():
    """With no explicit spectral file, ``spectral_bands`` must be set so
    the runtime can construct the file path; an empty value raises.
    """
    instance = _make_agni_instance(spectral_file=None, spectral_bands='')
    with pytest.raises(ValueError, match='Must set atmos_clim.spectral_bands'):
        valid_agni(instance, attribute=None, value=None)
    # Discrimination: restoring a non-empty spectral_bands on the same
    # instance must make the validator pass. A regression that
    # rejected every spectral_file=None instance regardless of the
    # band setting would still raise here.
    instance.spectral_bands = '64'
    assert valid_agni(instance, attribute=None, value=None) is None


# ============================================================================
# Regression: aerosols + grey gas / dummy must raise
# ============================================================================


@pytest.mark.unit
def test_valid_aerosols_enabled_rejects_agni_greygas():
    """Regression: AGNI grey-gas RT has no spectral bands, so aerosol
    Mie data is either silently ignored or crashes Julia-side. The
    validator must catch this at config-load time."""
    from proteus.config._atmos_clim import valid_aerosols_enabled

    instance = SimpleNamespace(module='agni', agni=SimpleNamespace(spectral_file='greygas'))
    with pytest.raises(ValueError, match='aerosols'):
        valid_aerosols_enabled(instance, SimpleNamespace(name='aerosols_enabled'), True)
    # Discrimination: passing value=False on the same greygas instance
    # must short-circuit and return None. A regression that hard-raised
    # on greygas regardless of the aerosols flag would still raise here.
    assert (
        valid_aerosols_enabled(instance, SimpleNamespace(name='aerosols_enabled'), False)
        is None
    )


@pytest.mark.unit
def test_valid_aerosols_enabled_rejects_dummy_module():
    """Aerosols also incompatible with the dummy atmos_clim module
    (the dummy uses analytic grey-body opacity; no aerosols loop)."""
    from proteus.config._atmos_clim import valid_aerosols_enabled

    instance = SimpleNamespace(module='dummy', agni=SimpleNamespace(spectral_file=None))
    with pytest.raises(ValueError, match='Dummy atmos_clim'):
        valid_aerosols_enabled(instance, SimpleNamespace(name='aerosols_enabled'), True)
    # Discrimination: swapping the module to AGNI with a real spectral
    # file on the same instance must make the validator pass. A
    # regression that rejected every value=True call regardless of the
    # module would still raise here.
    instance.module = 'agni'
    instance.agni.spectral_file = '/path/to/sw_lw.spc'
    assert (
        valid_aerosols_enabled(instance, SimpleNamespace(name='aerosols_enabled'), True) is None
    )


@pytest.mark.unit
def test_valid_aerosols_enabled_passes_for_agni_with_path():
    """AGNI with a real band-resolved spectral file is the canonical
    aerosols-enabled configuration. Must NOT raise."""
    from proteus.config._atmos_clim import valid_aerosols_enabled

    instance = SimpleNamespace(
        module='agni', agni=SimpleNamespace(spectral_file='/path/to/sw_lw.spc')
    )
    result = valid_aerosols_enabled(instance, SimpleNamespace(name='aerosols_enabled'), True)
    assert result is None  # contract: validator returns None silently on the pass path
    assert instance.agni.spectral_file == '/path/to/sw_lw.spc'  # spectral_file unchanged


@pytest.mark.unit
def test_valid_aerosols_enabled_no_op_when_disabled():
    """A False value bypasses every guard, regardless of module.

    Both module='dummy' and the AGNI-greygas combination would normally
    raise; passing value=False must short-circuit before either guard.
    """
    from proteus.config._atmos_clim import valid_aerosols_enabled

    instance = SimpleNamespace(module='dummy', agni=SimpleNamespace(spectral_file='greygas'))
    result = valid_aerosols_enabled(instance, SimpleNamespace(name='aerosols_enabled'), False)
    assert result is None  # contract: validator returns None silently on the pass path
    assert instance.module == 'dummy'  # validator must not mutate the input instance


# ============================================================================
# valid_agni: pressure-ordering and surface-state guards
# ============================================================================


@pytest.mark.unit
def test_valid_agni_rejects_p_top_above_psurf_thresh():
    """`p_top` must sit below AGNI's `psurf_thresh`, otherwise the top-of-
    atmosphere pressure is above the surface threshold and the column is
    ill-posed; the validator raises."""
    instance = _make_agni_instance(p_top=2.0)  # psurf_thresh defaults to 1.0
    with pytest.raises(ValueError, match='p_top'):
        valid_agni(instance, attribute=None, value=None)
    # Discrimination: a p_top safely below psurf_thresh passes, so the guard
    # is the ordering, not any non-default p_top.
    instance.p_top = 1e-4
    assert valid_agni(instance, attribute=None, value=None) is None


@pytest.mark.unit
def test_valid_agni_rejects_p_top_above_p_obs():
    """`p_top` must also sit below the observation pressure `p_obs`; a p_top
    below psurf_thresh but above p_obs is still rejected."""
    # p_top=1e-2 is below psurf_thresh (1.0) but above p_obs (1e-3).
    instance = _make_agni_instance(p_top=1e-2)
    with pytest.raises(ValueError, match='p_obs'):
        valid_agni(instance, attribute=None, value=None)
    # Discrimination: lowering p_top below p_obs on the same instance passes,
    # so the rejection is the p_top/p_obs ordering specifically.
    instance.p_top = 1e-5
    assert valid_agni(instance, attribute=None, value=None) is None


@pytest.mark.unit
def test_valid_agni_skips_p_obs_ordering_check_when_p_obs_is_none():
    """p_obs=None (AGNI determines the photosphere from optical depth,
    issue #694) has no fixed pressure to compare against p_top, so the
    ordering check must not raise regardless of p_top.

    Discrimination: the same p_top=1e-2 rejected in
    test_valid_agni_rejects_p_top_above_p_obs (against a numeric p_obs of
    1e-3) must pass here once p_obs is None, so the guard is specifically
    the numeric-comparison path, not a blanket bypass of the whole function.
    """
    instance = _make_agni_instance(p_top=1e-2, p_obs=None)
    assert valid_agni(instance, attribute=None, value=None) is None
    # Discrimination: setting p_obs back to a numeric value below p_top on
    # this same instance raises, so the bypass above is specifically about
    # p_obs=None, not a coincidental pass from some other field.
    instance.p_obs = 1e-3
    with pytest.raises(ValueError, match='p_obs'):
        valid_agni(instance, attribute=None, value=None)


@pytest.mark.unit
def test_valid_p_obs_accepts_none_only_for_agni():
    """p_obs=None delegates the photosphere to AGNI's optical-depth
    determination (issue #694), which only AGNI implements; JANUS and the
    dummy module have no equivalent, so None is rejected for them.
    """
    instance = SimpleNamespace(module='agni')
    assert valid_p_obs(instance, attribute=None, value=None) is None

    for other_module in ('janus', 'dummy'):
        instance = SimpleNamespace(module=other_module)
        with pytest.raises(ValueError, match='agni'):
            valid_p_obs(instance, attribute=None, value=None)


@pytest.mark.unit
def test_valid_p_obs_rejects_non_positive_numeric_value():
    """A numeric p_obs must be a positive pressure; zero or negative values
    are not physical pressure levels.

    Edge case: exactly zero is rejected, not just negative values.
    """
    instance = SimpleNamespace(module='agni')
    with pytest.raises(ValueError, match='p_obs'):
        valid_p_obs(instance, attribute=None, value=0.0)
    with pytest.raises(ValueError, match='p_obs'):
        valid_p_obs(instance, attribute=None, value=-1e-3)
    # Discrimination: a small but positive value passes.
    assert valid_p_obs(instance, attribute=None, value=1e-10) is None


@pytest.mark.unit
def test_valid_agni_rejects_mixed_layer_surf_state():
    """AGNI has no mixed-layer surface boundary condition; selecting it raises
    rather than silently falling back to a different state."""
    instance = _make_agni_instance(surf_state='mixed_layer')
    with pytest.raises(ValueError, match='mixed_layer'):
        valid_agni(instance, attribute=None, value=None)
    # Discrimination: a supported surf_state on the same instance passes, so
    # the rejection is mixed_layer specifically, not any non-default state.
    instance.surf_state = 'skin'
    assert valid_agni(instance, attribute=None, value=None) is None


# ============================================================================
# AtmosClim properties: surf_state_int
# ============================================================================


@pytest.mark.unit
def test_surf_state_int_maps_skin_and_rejects_unknown():
    """`surf_state_int` maps the AGNI surface state to the integer code the
    Julia side expects: 'skin' -> 2, with an unknown state raising."""
    from proteus.config._atmos_clim import AtmosClim

    assert AtmosClim.surf_state_int.fget(SimpleNamespace(surf_state='skin')) == 2
    # Discrimination: 'fixed' maps to a different code (1), so the property is
    # a real mapping, not a constant.
    assert AtmosClim.surf_state_int.fget(SimpleNamespace(surf_state='fixed')) == 1
    # Error contract: an unsupported state raises rather than returning a
    # silent default integer.
    with pytest.raises(ValueError, match='surf_state'):
        AtmosClim.surf_state_int.fget(SimpleNamespace(surf_state='mixed_layer'))


# ============================================================================
# Agni: linesearch and Broyden options
# ============================================================================


@pytest.mark.unit
def test_agni_ls_default_takes_only_agni_linesearch_methods():
    """`ls_default` takes each of AGNI's linesearch methods, including 3,
    the non-monotone Armijo linesearch added in AGNI 1.14.0, and refuses a
    code AGNI does not have. AGNI would otherwise stop the solve with a
    configuration error on its first linesearch."""
    from proteus.config._atmos_clim import Agni

    for method in (0, 1, 2, 3):
        assert Agni(ls_default=method).ls_default == method
    # Edges: the codes either side of the valid range.
    for method in (-1, 4):
        with pytest.raises(ValueError, match='ls_default'):
            Agni(ls_default=method)


@pytest.mark.unit
def test_agni_defaults_to_broyden_with_the_armijo_linesearch():
    """PROTEUS defaults to Broyden jacobian updates with the non-monotone
    Armijo linesearch, the pairing AGNI intends Broyden for, although AGNI
    itself defaults to neither. Each can still be turned back."""
    from proteus.config._atmos_clim import Agni

    defaults = Agni()
    assert defaults.broyden is True
    assert defaults.ls_default == 3
    assert Agni(broyden=False).broyden is False


@pytest.mark.unit
def test_agni_loads_every_opacity_unless_asked_not_to():
    """`load_all_opacities` defaults to true, AGNI's own default, so a config
    written before the option existed loads every gas of the spectral file as
    before. A configured false is kept, and `input/all_options.toml` states the
    default."""
    from proteus.config import read_config_object
    from proteus.config._atmos_clim import Agni

    assert Agni().load_all_opacities is True
    assert Agni(load_all_opacities=False).load_all_opacities is False
    root = Path(__file__).parents[2]
    cfg = read_config_object(root / 'input' / 'all_options.toml')
    assert cfg.atmos_clim.agni.load_all_opacities is True


@pytest.mark.unit
@pytest.mark.parametrize(
    ('chemistry', 'load_all', 'warned'),
    [
        (None, False, False),
        ('eq', False, True),
        ('eq', True, False),
    ],
    ids=[
        'modelled_gases_without_chemistry',
        'eq_chemistry_with_modelled_gases_only',
        'eq_chemistry_with_all_gases',
    ],
)
def test_valid_agni_warns_when_eq_chemistry_makes_load_all_opacities_false_moot(
    monkeypatch, tmp_path, caplog, chemistry, load_all, warned
):
    """With `chemistry = "eq"` FastChem can add any gas of the spectral file, so
    AGNI loads every opacity. A configured `load_all_opacities = false` is then
    reported once, at config load, and the config value is left unchanged."""
    monkeypatch.setenv('FC_DIR', str(tmp_path))
    instance = _make_agni_instance(chemistry=chemistry, load_all_opacities=load_all)
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.config._atmos_clim'):
        assert valid_agni(instance, attribute=None, value=None) is None
    assert instance.agni.load_all_opacities is load_all
    assert ('load_all_opacities = false has no effect' in caplog.text) is warned


# ============================================================================
# Moist convection of AGNI, and the mixing where heavy vapour stops convection
# ============================================================================


def test_moist_convection_is_off_unless_asked_for():
    """Both options are off by default, `input/all_options.toml` states them, and a config file
    can set them. 'none' means that convection never stops, and a TOML integer is a number."""
    path = Path(__file__).parents[2] / 'input' / 'all_options.toml'
    raw = read_config(path)
    stated = raw['atmos_clim']['agni']
    assert (stated['convection_moist'], stated['convection_kstop']) == (False, 'none')
    assert (Agni().convection_moist, Agni().convection_kstop) == (False, None)
    for value, kept in (('none', None), (1, 1.0), (0.03, 0.03)):
        stated.update(convection_moist=True, convection_kstop=value)
        agni = structure_config(raw, path).atmos_clim.agni
        assert agni.convection_moist is True
        assert agni.convection_kstop == kept
        assert type(agni.convection_kstop) is type(kept)


@pytest.mark.parametrize('zero', [0, 0.0, -0.0])
def test_moist_convection_refuses_a_layer_without_any_mixing(zero):
    """K = 0 stops the config load, because some atmospheres then have no steady state. The
    message names a weak mixing as the way out. The smallest value of AGNI's range is valid."""
    with pytest.raises(ValueError, match='convection_kstop.*no steady state.*0.03'):
        Agni(convection_moist=True, convection_kstop=zero)
    smallest = Agni(convection_moist=True, convection_kstop=1e-8)
    assert smallest.convection_kstop == pytest.approx(1e-8)


@hypothesis.settings(derandomize=True, deadline=None)
@hypothesis.given(
    value=st.one_of(
        st.floats(),
        st.integers(),
        st.booleans(),
        st.text(max_size=5),
        st.lists(st.floats(), max_size=2),
    )
)
@hypothesis.example(value=1e-8)
@hypothesis.example(value=0.999e-8)
@hypothesis.example(value=1e8)
@hypothesis.example(value=1.001e8)
@hypothesis.example(value=-0.03)
@hypothesis.example(value=float('nan'))
@hypothesis.example(value=float('inf'))
@hypothesis.example(value=float('-inf'))
@hypothesis.example(value='none')
def test_mixing_coefficient_is_a_number_in_the_range_of_agni(value):
    """Any other value than 'none' and a number from 1e-8 to 1e8 m2/s stops the config load."""
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if value == 'none' or (number and 1e-8 <= value <= 1e8):
        kept = Agni(convection_moist=True, convection_kstop=value).convection_kstop
        assert kept == (None if value == 'none' else value)
    else:
        with pytest.raises(ValueError, match='convection_kstop'):
            Agni(convection_moist=True, convection_kstop=value)


@pytest.mark.parametrize(
    ('conflict', 'message'),
    [
        ({'latent_heat': True}, 'latent_heat = false'),
        ({'rainout': False}, 'rainout = true'),
        ({'convection': False}, 'convection = true'),
        ({'mlt_criterion': 'l'}, 'mlt_criterion = "s"'),
        (
            {'latent_heat': True, 'mlt_criterion': 'l'},
            'latent_heat = false and mlt_criterion = "s"',
        ),
    ],
    ids=['latent_heat_twice', 'no_rain', 'no_convection', 'ledoux', 'two_conflicts'],
)
def test_moist_convection_refuses_options_that_agni_cannot_combine(conflict, message):
    """Moist convection holds the heat of condensation, so `latent_heat` would count it twice. It
    also needs rain, convection and the Schwarzschild criterion. Off, or with another atmosphere
    module, the same options load."""
    moist = Agni(convection_moist=True, **conflict)
    with pytest.raises(ValueError, match=re.escape(message)):
        AtmosClim(module='agni', agni=moist)
    assert AtmosClim(module='janus', agni=moist).agni is moist
    assert AtmosClim(module='agni', agni=Agni(**conflict)).agni.convection_moist is False


def test_mixing_coefficient_needs_moist_convection():
    """Without moist convection AGNI does not look for heavy vapour, so a coefficient has no use.
    A grid can set the 2 options in any order, as only the complete config is checked."""
    agni = Agni(convection_kstop=0.03)
    with pytest.raises(ValueError, match='convection_kstop.*convection_moist = true'):
        AtmosClim(module='agni', agni=agni)
    agni.convection_moist = True
    assert AtmosClim(module='agni', agni=agni).agni.convection_kstop == pytest.approx(0.03)
    with pytest.raises(ValueError, match='convection_moist'):
        Agni(convection_moist=1)


# ============================================================================
# valid_surface_skin: a positive number, or 'saturation' for both with a skin
# ============================================================================


def _skin_instance(surface_d=0.01, surface_k=2.0, surf_state='skin'):
    """Stand-in for the AtmosClim fields that valid_surface_skin reads."""
    return SimpleNamespace(surface_d=surface_d, surface_k=surface_k, surf_state=surf_state)


@pytest.mark.unit
def test_valid_surface_skin_accepts_numbers_and_a_saturation_pair():
    """A positive float or int is accepted for each field, and 'saturation' when both
    fields hold it with surf_state='skin'."""
    for name in ('surface_d', 'surface_k'):
        attribute = SimpleNamespace(name=name)
        assert valid_surface_skin(_skin_instance(), attribute, 0.01) is None
        assert valid_surface_skin(_skin_instance(), attribute, 3) is None
        pair = _skin_instance('saturation', 'saturation')
        assert valid_surface_skin(pair, attribute, 'saturation') is None
    # A numeric skin is allowed with any surface state
    fixed = _skin_instance(surf_state='fixed')
    assert valid_surface_skin(fixed, SimpleNamespace(name='surface_d'), 1.0e-4) is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ('value', 'match'),
    [(0.0, 'positive'), (-0.01, 'positive'), (True, 'positive'), ('bogus', 'positive')],
    ids=['zero-thickness', 'negative-thickness', 'boolean', 'unknown-string'],
)
def test_valid_surface_skin_rejects_a_non_positive_or_non_numeric_value(value, match):
    """Zero, a negative value, a boolean (which would pass `> 0`) and any other string
    are refused for the skin thickness."""
    attribute = SimpleNamespace(name='surface_d')
    with pytest.raises(ValueError, match=match):
        valid_surface_skin(_skin_instance(), attribute, value)
    # Discrimination: the smallest positive value on the same instance passes
    assert valid_surface_skin(_skin_instance(), attribute, 1.0e-12) is None


@pytest.mark.unit
def test_valid_surface_skin_requires_both_fields_and_the_skin_state():
    """'saturation' on one field alone, or with surf_state other than 'skin', raises;
    the error names the field that is missing."""
    attribute_d = SimpleNamespace(name='surface_d')
    attribute_k = SimpleNamespace(name='surface_k')
    with pytest.raises(ValueError, match='surface_k'):
        valid_surface_skin(_skin_instance('saturation', 2.0), attribute_d, 'saturation')
    with pytest.raises(ValueError, match='surface_d'):
        valid_surface_skin(_skin_instance(0.01, 'saturation'), attribute_k, 'saturation')
    fixed_pair = _skin_instance('saturation', 'saturation', surf_state='fixed')
    with pytest.raises(ValueError, match="surf_state='skin'"):
        valid_surface_skin(fixed_pair, attribute_d, 'saturation')


@pytest.mark.unit
def test_saturation_skin_loads_from_toml_and_a_half_pair_is_refused(tmp_path):
    """The TOML string 'saturation' reaches both fields through the config loader, and
    a file that sets it for surface_d alone fails to load."""
    import re

    from proteus.config import read_config_object

    root = Path(__file__).resolve().parents[2]
    text = (root / 'input' / 'all_options.toml').read_text()
    text = re.sub(r'surface_d\s*=\s*0\.01', "surface_d = 'saturation'", text)
    both = re.sub(r'surface_k\s*=\s*2\.0', "surface_k = 'saturation'", text)
    (tmp_path / 'both.toml').write_text(both)
    cfg = read_config_object(tmp_path / 'both.toml')
    assert (cfg.atmos_clim.surface_d, cfg.atmos_clim.surface_k) == ('saturation', 'saturation')
    assert cfg.atmos_clim.surf_state == 'skin'

    (tmp_path / 'half.toml').write_text(text)
    with pytest.raises(ValueError, match="surface_k='saturation'"):
        read_config_object(tmp_path / 'half.toml')


# AtmosClim with the skin thickness from convection; keyword arguments set other fields
_atmos_clim = partial(AtmosClim, surface_d='convection')
_dummy_clim = partial(AtmosClim, module='dummy', rayleigh=False)


@pytest.mark.unit
def test_convection_skin_loads_with_a_conductivity_and_the_skin_state(tmp_path):
    """surface_d = 'convection' loads from TOML with a numeric surface_k and with the given
    coefficient, or with 0.089 when the file gives none; the default skin stays 1 cm."""
    from proteus.config import read_config_object

    root = Path(__file__).resolve().parents[2]
    text = (root / 'input' / 'all_options.toml').read_text()
    text, n = re.subn(r'surface_d(\s*)=\s*0\.01', r"surface_d\1= 'convection'", text)
    assert n == 1
    for line, coefficient in (('', 0.089), ('surface_convection_coefficient = 0.156', 0.156)):
        case, n = re.subn(r'surface_convection_coefficient\s*=\s*0\.089', line, text)
        assert n == 1
        (tmp_path / 'case.toml').write_text(case)
        atm = read_config_object(tmp_path / 'case.toml').atmos_clim
        assert (atm.surface_d, atm.surf_state) == ('convection', 'skin')
        assert atm.surface_k == pytest.approx(2.0, rel=1e-15)
        assert atm.surface_convection_coefficient == pytest.approx(coefficient, rel=1e-15)
    assert AtmosClim().surface_d == pytest.approx(0.01, rel=1e-15)


@pytest.mark.unit
@pytest.mark.parametrize(
    ('changes', 'match'),
    [
        ({'surf_state': 'fixed'}, "surf_state='skin'"),
        ({'surface_k': 'saturation'}, 'surface_k'),
        ({'surface_k': 'convection'}, 'surface_k'),
        ({'surface_k': math.inf}, 'surface_k'),
        ({'surface_d': 'Convection'}, 'surface_d'),
        (
            {'module': 'dummy', 'rayleigh': False, 'dummy': Dummy(fixed_flux=1.0e4)},
            'fixed_flux',
        ),
    ],
    ids=['fixed-state', 'saturation-k', 'convection-k', 'infinite-k', 'case', 'fixed-flux'],
)
def test_convection_skin_refuses_what_gives_no_layer(changes, match):
    """The layer needs the skin state, a finite conductivity and an atmosphere that solves
    the skin balance; surface_k itself never takes 'convection'."""
    with pytest.raises(ValueError, match=match):
        _atmos_clim(**changes)
    # The grey dummy atmosphere solves the balance
    assert _atmos_clim(module='dummy', rayleigh=False).surface_d == 'convection'


@pytest.mark.unit
def test_convection_coefficient_accepts_exactly_0_05_to_0_2():
    """Property: a number is accepted if and only if it lies in [0.05, 0.2]; a bool, a
    string, None, NaN and the infinities are refused, and an accepted one gives a layer."""
    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')
    from proteus.atmos_clim.surface_skin import convective_layer_thickness

    values = st.one_of(
        st.floats(allow_nan=True, allow_infinity=True),
        st.floats(0.0, 0.3),
        st.booleans(),
        st.text(max_size=5),
        st.none(),
    )

    @hypothesis.settings(max_examples=300, deadline=None)
    @hypothesis.given(values)
    @hypothesis.example(0.05)
    @hypothesis.example(0.2)
    @hypothesis.example(math.nextafter(0.05, 0.0))
    @hypothesis.example(math.nextafter(0.2, 1.0))
    @hypothesis.example(True)
    @hypothesis.example('0.089')
    def check(value):
        number = isinstance(value, float)
        if number and 0.05 <= value <= 0.2:
            c = _atmos_clim(surface_convection_coefficient=value).surface_convection_coefficient
            assert c == value
            assert 0.0 < convective_layer_thickness(1e5, 0.1, 10.0, 2.0, c) < math.inf
        else:
            with pytest.raises((TypeError, ValueError), match='surface_convection_coefficient'):
                _atmos_clim(surface_convection_coefficient=value)

    check()


@pytest.mark.unit
def test_surf_state_to_int_maps_the_effective_state():
    """The module-level mapping gives AGNI 1 for 'fixed' and 2 for 'skin', which the
    coupler uses for the state of each iteration, and raises for 'mixed_layer'."""
    assert surf_state_to_int('fixed') == 1
    assert surf_state_to_int('skin') == 2
    with pytest.raises(ValueError, match='mixed_layer'):
        surf_state_to_int('mixed_layer')


@pytest.mark.unit
def test_agni_solution_rtol_defaults_to_3e_3():
    """The AGNI relative tolerance defaults to 3e-3, not the looser 3e-2 or 0.15, which
    accept solves of a hot, thick atmosphere far off the flux balance with the
    conductive skin. `input/all_options.toml` states the default."""
    from proteus.config import read_config_object
    from proteus.config._atmos_clim import Agni

    assert Agni().solution_rtol == pytest.approx(3e-3, rel=1e-12)
    cfg = read_config_object(Path(__file__).parents[2] / 'input' / 'all_options.toml')
    assert cfg.atmos_clim.agni.solution_rtol == pytest.approx(3e-3, rel=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize('key', ['solution_atol', 'solution_rtol'])
@pytest.mark.parametrize(
    'bad',
    [True, False, 0, 0.0, -0.0, -1e-3, float('nan'), float('inf'), float('-inf'), '0.03', None],
    ids=repr,
)
def test_agni_tolerance_refuses_a_value_that_is_not_a_finite_positive_number(key, bad):
    """A bool would act as a tolerance of 1 and `inf` would accept every solve; the
    constructor refuses both, and zero, negative, NaN and non-numbers."""
    from proteus.config._atmos_clim import Agni

    with pytest.raises(ValueError, match=key) as err:
        Agni(**{key: bad})
    assert f'got {bad!r}' in str(err.value)


def _all_options_with(tmp_path, key, value):
    """all_options.toml with the AGNI tolerance `key` set to the TOML text `value`."""
    src = (Path(__file__).parents[2] / 'input' / 'all_options.toml').read_text()
    new, count = re.subn(rf'(?m)^(\s*){key}\s*=\s*[^\s#]+', rf'\g<1>{key} = {value}', src)
    assert count == 1
    path = tmp_path / 'cfg.toml'
    path.write_text(new)
    return path


@pytest.mark.unit
@pytest.mark.parametrize(
    'key, value, shown',
    [
        ('solution_rtol', 'true', 'True'),
        ('solution_rtol', '"0.03"', "'0.03'"),
        ('solution_rtol', 'inf', 'inf'),
        ('solution_atol', 'true', 'True'),
        ('solution_atol', '"0.5"', "'0.5'"),
        ('solution_atol', 'inf', 'inf'),
    ],
)
def test_toml_agni_tolerance_refuses_a_boolean_a_string_and_inf(tmp_path, key, value, shown):
    """A TOML true, a quoted number or inf for an AGNI tolerance stops the config load,
    instead of reaching the solver as 1.0, the quoted value or an infinite tolerance."""
    from proteus.config import read_config_object

    with pytest.raises(ValueError, match=f'atmos_clim.agni.{key}') as err:
        read_config_object(_all_options_with(tmp_path, key, value))
    assert f'got {shown}' in str(err.value)


@pytest.mark.unit
@pytest.mark.parametrize(
    'key, value, expected',
    [
        ('solution_rtol', '0.07', 0.07),
        ('solution_rtol', '1', 1.0),
        ('solution_atol', '0.7', 0.7),
        ('solution_atol', '2', 2.0),
    ],
)
def test_toml_agni_tolerance_keeps_a_number_as_a_float(tmp_path, key, value, expected):
    """A TOML float or integer for an AGNI tolerance loads as that value, a float, which
    differs from the default of the file."""
    from proteus.config import read_config_object
    from proteus.config._atmos_clim import Agni

    loaded = getattr(
        read_config_object(_all_options_with(tmp_path, key, value)).atmos_clim.agni, key
    )
    assert type(loaded) is float
    assert loaded == expected != getattr(Agni(), key)


def test_the_default_spectral_file_is_proudspire_64_and_is_served():
    """The default spectral file is Proudspire 64, a Generation III k-table set that
    `proteus get spectral` serves; `input/all_options.toml` states the default."""
    from proteus.config import read_config_object
    from proteus.config._atmos_clim import AtmosClim

    cfg = read_config_object(Path(__file__).parents[2] / 'input' / 'all_options.toml')
    for clim in (AtmosClim(), cfg.atmos_clim):
        assert (clim.spectral_group, clim.spectral_bands) == ('Proudspire', '64')
    assert 'Proudspire/64' in SPECTRAL_FILE_FOLDERS


_SERVED = [f.split('/') for f in SPECTRAL_FILE_FOLDERS]


@hypothesis.settings(derandomize=True, max_examples=40, deadline=None)
@hypothesis.given(
    group=st.sampled_from(sorted({g for g, _ in _SERVED}) + ['MyGroup']),
    bands=st.one_of(
        st.sampled_from(sorted({b for _, b in _SERVED})),
        st.text(max_size=4),
        st.integers(-1, 4096),
        st.booleans(),
        st.floats(allow_nan=True, allow_infinity=True),
    ),
)
@hypothesis.example(group='Proudspire', bands='64')
@hypothesis.example(group='Proudspire', bands='')
@hypothesis.example(group='Proudspire', bands=True)
@hypothesis.example(group='Honeyside', bands=float('nan'))
def test_any_spectral_file_setting_is_kept_or_stops_with_its_fix(group, bands):
    """Over any TOML value of spectral_bands, an empty string fails at read, and any other
    value reads as its string and, with no file present, stops with the fix of its case."""
    import tempfile

    import tomlkit

    from proteus.atmos_clim.common import require_spfile_path
    from proteus.config import read_config_object

    root = Path(__file__).parents[2]
    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = Path(tmp) / 'cfg.toml'
        doc = tomlkit.parse((root / 'input' / 'minimal.toml').read_text())
        doc['atmos_clim'] = {'spectral_group': group, 'spectral_bands': bands}
        cfg_path.write_text(tomlkit.dumps(doc))
        if bands == '':
            with pytest.raises(ValueError, match='Invalid configuration'):
                read_config_object(cfg_path)
            return
        cfg = read_config_object(cfg_path)
        atm = cfg.atmos_clim
        assert (atm.spectral_group, atm.spectral_bands) == (group, str(bands))
        dirs = {'fwl': tmp, 'output': str(Path(tmp) / 'out')}
        with pytest.raises(FileNotFoundError) as exc:
            require_spfile_path(dirs, cfg)
    msg = str(exc.value)
    if [group, str(bands)] in _SERVED:
        assert 'proteus get spectral' in msg
    elif group != 'MyGroup':
        assert f'{group} has no {bands!s}-band file in the manifest' in msg
    else:
        assert 'No manifest declares this group and band count' in msg


def test_a_config_file_that_names_its_spectral_file_keeps_it_and_its_path(tmp_path):
    """A config file that sets Honeyside 48 reads Honeyside 48 and the Honeyside 48
    k-table; a config file that sets no spectral file reads Proudspire 64."""
    from proteus.atmos_clim.common import get_spfile_path
    from proteus.config import read_config_object

    root = Path(__file__).parents[2]
    own = read_config_object(
        root / 'tests' / 'data' / 'agni_band_count' / 'config_minimal_h48.toml'
    )
    unset = read_config_object(root / 'input' / 'minimal.toml')
    for cfg, group, bands, record in (
        (own, 'Honeyside', '48', 'r15799652'),
        (unset, 'Proudspire', '64', 'r23838157'),
    ):
        assert (cfg.atmos_clim.spectral_group, cfg.atmos_clim.spectral_bands) == (group, bands)
        path = Path(get_spfile_path(str(tmp_path), cfg))
        assert path.parts[-4:] == (group.lower(), bands, record, f'{group}.sf')


def test_janus_refuses_continua_false():
    """JANUS always includes the gas continuum, so switching it off is refused, not ignored."""
    from proteus.config._atmos_clim import AtmosClim

    assert AtmosClim(module='janus').continua is True
    assert AtmosClim(module='agni', continua=False).continua is False
    with pytest.raises(ValueError, match='JANUS always includes the gas continuum'):
        AtmosClim(module='janus', continua=False)


def test_agni_default_transparent_pressure():
    """The default limit is 10 Pa, with a much lower pressure at the top."""
    atm = AtmosClim(module='agni')
    assert atm.agni.psurf_thresh == pytest.approx(1e-4, rel=0, abs=0)
    assert atm.p_top < 1e-4


@pytest.mark.parametrize(
    'levels, top, ratio',
    [
        (45, 1e-4, 1.044593),
        (50, 1e-4, 1.049830),
        (15, 1e-4, 1.013707),
        (15, 1e-100, 1.0001**30),
        (16, 1e-100, 1.0001**32),
    ],
    ids=['45-levels', '50-levels', 'fewest-levels', 'vanishing-top', 'vanishing-top-16-levels'],
)
def test_agni_grid_preserves_top(levels, top, ratio):
    """Bracket the smallest bottom to top pressure ratio that keeps both boundaries.

    At 1e-100 bar, 2 gaps for each level give an exact bound of 1.0001**(2 * levels).
    """

    def column(factor):
        """Set the bottom to top pressure ratio at the transition."""
        return AtmosClim(
            module='agni', num_levels=levels, p_top=top, agni=Agni(psurf_thresh=factor * top)
        )

    for factor in (1.0, ratio - 1e-6):
        with pytest.raises(ValueError, match='psurf_thresh') as error:
            column(factor)
        # The message names the smallest limit in bar.
        named = float(re.search(r'above ([\d.e+-]+) bar', str(error.value))[1])
        assert named == pytest.approx(ratio * top, rel=1e-6, abs=0)
    assert column(ratio + 1e-9).p_top == pytest.approx(top, rel=0, abs=0)


@hypothesis.given(
    st.one_of(
        st.floats(),
        st.floats(0.0, 25.0),
        st.integers(-1, 25),
        st.booleans(),
        st.text(max_size=5),
        st.none(),
    )
)
@hypothesis.example(1.0)
@hypothesis.example(20.0)
@hypothesis.example(math.nextafter(1.0, 0.0))
@hypothesis.example(math.nextafter(20.0, 21.0))
@hypothesis.example(True)
@hypothesis.example('5.5')
def test_surface_level_density_domain(value):
    """AGNI takes a number from 1 to 20; a bool, a string, None, NaN and inf are refused.

    The other modules have no such setting, so they take 1 only.
    """
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if number and 1 <= value <= 20:
        density = AtmosClim(module='agni', surf_level_density=value).surf_level_density
        assert density == value
        assert type(density) is float  # AGNI takes no integer here
    else:
        with pytest.raises(ValueError, match='surf_level_density'):
            AtmosClim(module='agni', surf_level_density=value)
    for other in (partial(AtmosClim, module='janus'), _dummy_clim):
        if number and value == 1:
            assert other(surf_level_density=value).surf_level_density == value
        else:
            with pytest.raises(ValueError, match='surf_level_density'):
                other(surf_level_density=value)


def test_surface_level_density_message_names_the_exact_value():
    """A value just outside the range is not rounded to an accepted one in the message."""
    with pytest.raises(ValueError, match=r'from 1 to 20, got 20\.000001'):
        AtmosClim(module='agni', surf_level_density=20.000001)
    with pytest.raises(ValueError, match=r'surf_level_density = 1\.0000001`'):
        AtmosClim(module='janus', surf_level_density=1.0000001)


def test_surface_level_density_reads_from_toml(tmp_path):
    """The key loads from a file; without it the levels stay evenly spaced."""
    from proteus.config import read_config_object

    text = (Path(__file__).resolve().parents[2] / 'input' / 'all_options.toml').read_text()

    def load(line):
        """Replace the line of the key and read the file."""
        case, n = re.subn(r'surf_level_density\s*=\s*1\.0', line, text)
        assert n == 1
        (tmp_path / 'case.toml').write_text(case)
        return read_config_object(tmp_path / 'case.toml').atmos_clim

    for value in ('true', '"5.5"'):
        with pytest.raises(ValueError, match='surf_level_density'):
            load(f'surf_level_density = {value}')
    for line, expected in (
        ('', 1.0),
        ('surf_level_density = 5', 5.0),
        ('surf_level_density = 5.5', 5.5),
    ):
        clim = load(line)
        assert clim.surf_level_density == pytest.approx(expected, rel=1e-15)
        assert type(clim.surf_level_density) is float
        assert clim.num_levels == 50


def test_surface_levels_tutorial_config():
    """The tutorial loads with the settings that its page describes."""
    from proteus.config import read_config_object

    root = Path(__file__).resolve().parents[2]
    config = read_config_object(root / 'input' / 'tutorials' / 'tutorial_surface_levels.toml')
    clim, stop = config.atmos_clim, config.params.stop
    assert (clim.module, clim.surf_state, clim.num_levels) == ('agni', 'fixed', 72)
    assert clim.surf_level_density == pytest.approx(5.5, rel=1e-15)
    assert stop.iters.maximum == 2
    assert stop.time.minimum == pytest.approx(1000, rel=1e-12)


@pytest.mark.parametrize('density', [1.0, 5.5, 20.0])
def test_dense_levels_keep_a_gap_in_the_thinnest_column(density):
    """The message names a surface pressure that the check accepts, and there 0.4 of a layer
    `density` times thinner than the mean one holds 3.9 pressure ratios of 1.0001."""

    def column(limit):
        """Set the lowest surface pressure of a full column [bar]."""
        return AtmosClim(
            module='agni',
            num_levels=72,
            p_top=1e-4,
            surf_level_density=density,
            agni=Agni(psurf_thresh=limit),
        )

    with pytest.raises(ValueError, match='psurf_thresh') as error:
        column(1e-4)
    assert f'surf_level_density = {density:g}' in str(error.value)
    limit = float(re.search(r'above ([\d.e+-]+) bar', str(error.value))[1])
    thinnest = 0.4 * math.log10(limit / 1e-4) / (72 * density)
    # 0.4 of the 10 ratios per layer in the check, less its end terms
    assert thinnest / math.log10(1.0001) == pytest.approx(3.92, abs=0.02)
    assert column(limit).num_levels == 72
    with pytest.raises(ValueError, match='psurf_thresh'):
        column(limit * (1 - 1e-6))


@pytest.mark.parametrize('top', [0.0, -1.0, math.nan, math.inf])
def test_agni_top_requires_a_finite_pressure(top):
    """The grid cannot take the logarithm of a nonpositive or nonfinite pressure."""
    with pytest.raises(ValueError, match='finite positive p_top'):
        AtmosClim(module='agni', p_top=top)
    assert AtmosClim(module='agni', p_top=1e-6).p_top == pytest.approx(1e-6, rel=1e-12)


def test_agni_grid_rejects_an_unrepresentable_pressure():
    """The error message must remain available when a pressure overflows in Pa."""
    with pytest.raises(ValueError, match='pressure grid'):
        AtmosClim(module='agni', p_top=1e305)
    with pytest.raises(ValueError, match='pressure grid'):
        AtmosClim(module='agni', num_levels=1000000)
    with pytest.raises(ValueError, match='surf_level_density'):
        AtmosClim(module='agni', num_levels=38000, p_top=1e-22, surf_level_density=20)


@hypothesis.given(st.one_of(st.booleans(), st.text(), st.none(), st.floats(), st.just(0.0)))
def test_agni_pressure_domain(value):
    """The field takes finite pressures of at least 0 bar and refuses every other value."""
    if isinstance(value, float) and math.isfinite(value) and value >= 0:
        assert Agni(psurf_thresh=value).psurf_thresh == value
    else:
        with pytest.raises(ValueError, match='psurf_thresh'):
            Agni(psurf_thresh=value)


@pytest.mark.parametrize('module', ['dummy', 'janus', 'agni'])
def test_only_agni_refuses_a_zero_transparent_limit(module):
    """JANUS and the dummy atmosphere never read the limit, so 0 bar loads with them."""
    agni = Agni(psurf_thresh=0.0)
    if module == 'agni':
        with pytest.raises(ValueError, match=r'agni\.psurf_thresh above 0 bar.*got 0'):
            AtmosClim(module=module, agni=agni)
    else:
        atm = AtmosClim(module=module, rayleigh=False, agni=agni)
        assert atm.agni.psurf_thresh == 0


@pytest.mark.unit
@pytest.mark.parametrize('real_gas', [True, False])
@pytest.mark.parametrize('helium_table', [True, False])
def test_valid_agni_helium_table_needs_real_gas(real_gas, helium_table):
    """The helium table acts only on real gases, so asking for it with ideal gases is refused."""
    inst = _make_agni_instance(real_gas=real_gas, helium_table=helium_table)
    if helium_table and not real_gas:
        with pytest.raises((ValueError, RuntimeError, TypeError)) as excinfo:
            valid_agni(inst, None, None)
        assert isinstance(excinfo.value, ValueError)
        assert re.search('real_gas=true.*helium_table=true', str(excinfo.value))
    else:
        assert valid_agni(inst, None, None) is None


@pytest.mark.unit
def test_helium_table_is_off_by_default():
    """A config that does not name the table keeps the Van der Waals density of helium."""
    assert Agni().helium_table is False
    assert Agni(helium_table=True).helium_table is True


@pytest.mark.unit
def test_helium_table_in_config_reference():
    """List the table once, with the other AGNI physics options."""
    groups = [fields for _, _, fields in DOC_GROUPS['Agni'] if 'helium_table' in fields]
    assert len(groups) == 1
    assert groups[0].count('helium_table') == 1
    assert 'real_gas' in groups[0]
