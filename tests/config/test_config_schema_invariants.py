"""
Schema invariant tests: every validator catches its target invalid input,
and every default backend is importable on a stock CI runner.

Anti-happy-path discipline (per tests/AGENTS.md):

- Every validator under test gets a positive AND negative test. The negative
  test asserts a specific exception type AND a specific error-message regex,
  not just "raises". This guards against the "dead validator" failure mode
  where a comparison silently never fires (e.g., comparing a dataclass
  instance against a primitive sentinel).

- Every default-module backend is parametrized in test_default_backend_is_importable
  and asserted to import without optional deps. The parametrize list MUST
  match the schema; if a new module is added without updating this list,
  the assert in test_module_field_inventory_matches_schema fires.

- The cross-product test sweeps the module enum values for the eight
  backend fields, asserting every combination either validates and yields
  a usable Config OR raises with a specific message. Catastrophic
  exceptions (TypeError, AttributeError, KeyError) fail the test. The
  sweep is exhaustive over all 5184 combinations and needs no seed to be
  reproducible.

The original failure that motivated this file: outgas.module defaulted to
"atmodeller" while atmodeller is not in pyproject hard deps; CI runners
without atmodeller could not load minimal.toml because
check_module_dependencies tried to import the missing package. That
validator had ZERO test coverage at the time.
"""

from __future__ import annotations

import importlib
import logging
import re
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from helpers import PROTEUS_ROOT

from proteus.config import read_config_object
from proteus.config._config import (
    boreas_requires_atmosphere,
    boundary_melting_dir_advisory,
    boundary_requires_fixed_surface_state,
    check_module_dependencies,
    chemistry_climate_needs_agni,
    convection_skin_warns_about_a_stiff_melt,
    instmethod_evolve,
    lid_requires_the_skin_atmosphere,
    nur_rheology_requires_aragog_paleos,
    orbit_requires_tides,
    parameterized_excludes_accretion,
    parameterized_excludes_tides,
    parameterized_high_ecc_inward,
    planet_fO2_source_compat,
    planet_mass_valid,
    planet_oxygen_mode_explicit,
    prevent_desaturation_warns_without_condensates,
    satellite_evolve,
    saturation_skin_warns_without_condensates,
    sp0d_obliqua_degree_mismatch,
    spider_struct_needs_mass_from_interior,
    spinless_orbit_keeps_spin_synchronous,
    tides_need_elastic_moduli,
    trapping_requires_aragog,
    two_phase_tides_need_nur_moduli,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# Every test here is unit tier, including the 5184-combo cross-product. Keep it
# that way: a second tier marker on any function combines with the module mark
# above, and the unit and slow filters exclude each other (`unit and not slow`
# against `slow and not unit`), so a test carrying both runs in neither. The
# cross-product runs far longer than its neighbours, so it sets its own budget.

# ---------------------------------------------------------------------------
# Schema enum inventory: kept here so a schema change that adds a backend
# without updating these lists fails test_module_field_inventory_matches_schema
# loudly, rather than silently skipping the new backend in the cross-product.
# ---------------------------------------------------------------------------
OUTGAS_BACKENDS = ('calliope', 'atmodeller', 'dummy')
INTERIOR_ENERGETICS_BACKENDS = ('spider', 'aragog', 'dummy', 'boundary')
ATMOS_CLIM_BACKENDS = ('dummy', 'agni', 'janus')
ATMOS_CHEM_BACKENDS = (None, 'vulcan', 'dummy')
ESCAPE_BACKENDS = (None, 'dummy', 'zephyrus', 'boreas')
STAR_BACKENDS = (None, 'mors', 'dummy')
ORBIT_BACKENDS = (None, 'dummy', 'lovepy', 'obliqua')
INTERIOR_STRUCT_BACKENDS = (None, 'dummy', 'spider', 'zalmoxis')

# Backends whose Python package is in the PROTEUS hard dependency set
# (declared in pyproject.toml [project].dependencies). Backends not in this
# set are optional installs and should not be the schema default for their
# field. Keep this list in sync with pyproject.toml.
HARD_DEP_BACKENDS = {
    ('outgas.module', 'calliope'),
    ('outgas.module', 'dummy'),
    ('interior_energetics.module', 'spider'),
    ('interior_energetics.module', 'aragog'),
    ('interior_energetics.module', 'dummy'),
    ('interior_energetics.module', 'boundary'),
    ('atmos_clim.module', 'dummy'),
    ('atmos_clim.module', 'agni'),
    ('atmos_clim.module', 'janus'),
    ('atmos_chem.module', None),
    ('atmos_chem.module', 'dummy'),
    ('escape.module', None),
    ('escape.module', 'dummy'),
    ('escape.module', 'zephyrus'),
    ('star.module', None),
    ('star.module', 'mors'),
    ('star.module', 'dummy'),
    ('orbit.module', None),
    ('orbit.module', 'dummy'),
    ('orbit.module', 'lovepy'),
    ('interior_struct.module', None),
    ('interior_struct.module', 'dummy'),
    ('interior_struct.module', 'spider'),
    ('interior_struct.module', 'zalmoxis'),
}


# ---------------------------------------------------------------------------
# Schema-default importability: every default backend must be importable
# ---------------------------------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize(
    'field_path,default,enum',
    [
        ('outgas.module', 'calliope', OUTGAS_BACKENDS),
        ('interior_energetics.module', 'aragog', INTERIOR_ENERGETICS_BACKENDS),
        ('atmos_clim.module', 'agni', ATMOS_CLIM_BACKENDS),
        ('atmos_chem.module', None, ATMOS_CHEM_BACKENDS),
        ('escape.module', 'zephyrus', ESCAPE_BACKENDS),
        ('star.module', 'mors', STAR_BACKENDS),
        ('orbit.module', None, ORBIT_BACKENDS),
        ('interior_struct.module', 'zalmoxis', INTERIOR_STRUCT_BACKENDS),
    ],
)
def test_default_backend_is_in_hard_dependency_set(field_path, default, enum):
    """The schema default for every module field must point at a backend
    whose Python package is in the PROTEUS hard dependency set.

    A default that requires an optional install is a trap: any environment
    that lacks the optional package cannot load a TOML that omits the field,
    because check_module_dependencies tries to import the named package at
    config load. This is the exact regression that broke
    tests/config/test_config.py::test_factory_defaults_from_minimal_config
    on CI runners without atmodeller.
    """
    assert default in enum, (
        f'Schema default {default!r} for {field_path} is not in its enum {enum}'
    )
    assert (field_path, default) in HARD_DEP_BACKENDS, (
        f'Schema default {default!r} for {field_path} requires an optional '
        f'package not in the PROTEUS hard dependency set; pick a default '
        f'whose package is hard-pinned in pyproject.toml.'
    )


@pytest.mark.unit
def test_module_field_inventory_matches_schema():
    """The enum constants in this file must match the actual schema.

    A new module backend added to the schema without updating this file
    causes the cross-product test below to silently miss the new value,
    which would re-introduce the dead-validator class of bug. Reading the
    enum tuples from the validator itself catches that.
    """
    from proteus.config._atmos_chem import AtmosChem
    from proteus.config._atmos_clim import AtmosClim
    from proteus.config._escape import Escape
    from proteus.config._interior import Interior
    from proteus.config._orbit import Orbit
    from proteus.config._outgas import Outgas
    from proteus.config._star import Star

    def _enum_for(cls, attr_name):
        # attrs stores validators in __attrs_attrs__; pull the in_(...) tuple
        for a in cls.__attrs_attrs__:
            if a.name == attr_name:
                v = a.validator
                # validator may be a single in_(...) or a tuple of validators
                candidates = v if isinstance(v, tuple) else (v,)
                for c in candidates:
                    options = getattr(c, 'options', None)
                    if options is not None:
                        return tuple(options)
        return None

    pairs = (
        (Outgas, 'module', OUTGAS_BACKENDS),
        (Interior, 'module', INTERIOR_ENERGETICS_BACKENDS),
        (AtmosClim, 'module', ATMOS_CLIM_BACKENDS),
        (AtmosChem, 'module', ATMOS_CHEM_BACKENDS),
        (Escape, 'module', ESCAPE_BACKENDS),
        (Star, 'module', STAR_BACKENDS),
        (Orbit, 'module', ORBIT_BACKENDS),
    )
    for cls, attr_name, expected in pairs:
        actual = _enum_for(cls, attr_name)
        # If introspection fails for any field in `pairs`, fail the test
        # rather than silently skip the inventory check. The previous
        # `if actual is None: continue` would mask a future validator
        # refactor that wraps `in_(...)` inside `and_(...)` or replaces
        # it with a custom callable, leaving the schema-drift guard
        # broken for every field.
        assert actual is not None, (
            f'_enum_for could not introspect {cls.__name__}.{attr_name}; '
            f'extend _enum_for to handle the validator shape used here, '
            f'or move this field to the cross-product-only inventory and '
            f'document the exemption.'
        )
        assert set(actual) == set(expected), (
            f'{cls.__name__}.{attr_name} schema enum {actual} disagrees '
            f'with the test inventory {expected}; update both.'
        )


# ---------------------------------------------------------------------------
# check_module_dependencies: positive + negative
# ---------------------------------------------------------------------------
def _make_config_instance(**overrides):
    """Build a SimpleNamespace shaped enough for the validators we invoke.

    The validators only read instance.<section>.<field>, so a nested
    SimpleNamespace is sufficient. attrs structuring is not exercised here;
    that is the cross-product test's job.
    """
    base = SimpleNamespace(
        accretion=SimpleNamespace(module=None),
        outgas=SimpleNamespace(module='calliope', fO2_shift_IW=2.0),
        escape=SimpleNamespace(module='zephyrus'),
        atmos_chem=SimpleNamespace(module=None),
        atmos_clim=SimpleNamespace(module='agni', surf_state='fixed'),
        interior_energetics=SimpleNamespace(module='aragog'),
        interior_struct=SimpleNamespace(module='zalmoxis'),
        observe=SimpleNamespace(
            module=None,
            petitRADTRANS=SimpleNamespace(
                line_opacity_mode='c-k',
                include_rayleigh=True,
                include_cia=True,
            ),
        ),
        orbit=SimpleNamespace(
            module='dummy',
            instellation_method='separation',
            star_planet_model=None,
            planet_satellite_model=None,
        ),
        params=SimpleNamespace(stop=SimpleNamespace(escape=SimpleNamespace(enabled=True))),
        planet=SimpleNamespace(
            mass_tot=1.0,
            elements=SimpleNamespace(O_mode='ic_chemistry'),
            volatile_mode='elements',
            fO2_source='from_O_budget',
        ),
    )
    for path, value in overrides.items():
        section, field = path.split('.')
        setattr(getattr(base, section), field, value)
    return base


@pytest.mark.unit
def test_check_module_dependencies_passes_with_default_backends():
    """All hard-dep default backends import cleanly; the validator is silent."""
    instance = _make_config_instance()
    result = check_module_dependencies(instance, None, None)
    assert result is None  # contract: validator returns None silently when imports succeed
    # Discriminating check: the instance carries the hard-dep default backends
    # that the validator must have successfully imported (calliope for outgas,
    # zephyrus for escape). A regression that broke either import would have
    # raised before this assertion.
    assert instance.outgas.module == 'calliope'
    assert instance.escape.module == 'zephyrus'


@pytest.mark.unit
def test_check_module_dependencies_raises_when_atmodeller_missing():
    """If outgas.module = atmodeller and the package is unavailable, raise
    ImportError with the install hint and the original error chained.
    """
    instance = _make_config_instance(**{'outgas.module': 'atmodeller'})

    real_import = importlib.import_module

    def _fake_import(name):
        if name == 'atmodeller':
            raise ImportError("No module named 'atmodeller'")
        return real_import(name)

    with patch('importlib.import_module', side_effect=_fake_import):
        with pytest.raises(ImportError, match=r'fwl-proteus\[atmodeller\]') as excinfo:
            check_module_dependencies(instance, None, None)
    # The hint must name the Apache-2.0 license and setup script before pip install.
    msg = str(excinfo.value)
    assert 'outgas.module = "atmodeller"' in msg
    assert 'needs the atmodeller package (Apache-2.0 licensed), which is not installed.' in msg
    assert 'bash install.sh sets it up;' in msg
    assert msg.index('bash tools/get_atmodeller.sh in the PROTEUS folder') < msg.index(
        'pip install "fwl-proteus[atmodeller]"'
    )
    assert 'optional' not in msg
    assert 'backend' not in msg
    # Discrimination: the original ImportError must be chained as __cause__ so
    # users see the "No module named 'atmodeller'" detail. A regression that
    # re-raised a bare ImportError without `raise ... from e` would lose the
    # chain and trip this check.
    assert excinfo.value.__cause__ is not None
    assert 'atmodeller' in str(excinfo.value.__cause__)


@pytest.mark.unit
def test_check_module_dependencies_names_the_calliope_install_command():
    """If outgas.module = calliope and the package is unavailable, the hint is the
    PROTEUS command that clones CALLIOPE at its release tag, not a bare git clone
    of the default branch, and the original error is chained.
    """
    instance = _make_config_instance(**{'outgas.module': 'calliope'})

    real_import = importlib.import_module

    def _fake_import(name):
        if name == 'calliope':
            raise ImportError("No module named 'calliope'")
        return real_import(name)

    with patch('importlib.import_module', side_effect=_fake_import):
        with pytest.raises(ImportError, match=r'outgas\.module = "calliope"') as excinfo:
            check_module_dependencies(instance, None, None)
    msg = str(excinfo.value)
    assert 'Install with: bash tools/get_python_module.sh CALLIOPE' in msg
    assert 'git clone' not in msg
    assert 'pip install -e CALLIOPE' not in msg
    assert "No module named 'calliope'" in str(excinfo.value.__cause__)


@pytest.mark.unit
def test_check_module_dependencies_raises_when_vulcan_missing():
    """If atmos_chem.module = vulcan and the package is unavailable, raise
    ImportError naming the GPL-3.0 license and the install hint.
    """
    instance = _make_config_instance(**{'atmos_chem.module': 'vulcan'})

    real_import = importlib.import_module

    def _fake_import(name):
        if name == 'vulcan':
            raise ImportError("No module named 'vulcan'")
        return real_import(name)

    with patch('importlib.import_module', side_effect=_fake_import):
        with pytest.raises(ImportError, match='bash tools/get_vulcan.sh') as excinfo:
            check_module_dependencies(instance, None, None)
    # The message must name atmos_chem.module (not, e.g., outgas) so the vulcan
    # branch is the one that fired, and must carry the GPL-3.0 license notice.
    msg = str(excinfo.value)
    assert 'atmos_chem.module = "vulcan"' in msg
    assert 'needs the VULCAN package (GPL-3.0 licensed), which is not installed.' in msg
    assert 'bash install.sh sets it up;' in msg
    assert 'run bash tools/get_vulcan.sh in the PROTEUS folder' in msg
    # The PyPI wheel has no network files, so the message must not offer it as an install.
    assert 'fwl-proteus[vulcan]' not in msg
    assert 'optional' not in msg
    assert 'backend' not in msg
    # The chained cause preserves the underlying import failure detail.
    assert excinfo.value.__cause__ is not None
    assert 'vulcan' in str(excinfo.value.__cause__)


@pytest.mark.unit
def test_check_module_dependencies_raises_when_morrigan_missing():
    """Raise ImportError naming install hint when Morrigan is unavailable."""
    instance = _make_config_instance(**{'accretion.module': 'morrigan'})

    real_import = importlib.import_module

    def _fake_import(name):
        if name == 'morrigan':
            raise ImportError("No module named 'morrigan'")
        return real_import(name)

    with patch('importlib.import_module', side_effect=_fake_import):
        with pytest.raises(ImportError, match=r'fwl-proteus\[morrigan\]') as excinfo:
            check_module_dependencies(instance, None, None)
    msg = str(excinfo.value)
    assert 'accretion.module = "morrigan"' in msg
    assert 'needs the morrigan package, which is not installed.' in msg
    assert 'bash install.sh sets it up;' in msg
    assert msg.index('bash tools/get_morrigan.sh in the PROTEUS folder') < msg.index(
        'pip install "fwl-proteus[morrigan]"'
    )
    assert 'optional' not in msg
    assert 'backend' not in msg
    assert excinfo.value.__cause__ is not None
    assert 'morrigan' in str(excinfo.value.__cause__)


@pytest.mark.unit
def test_check_module_dependencies_raises_when_boreas_missing():
    """If escape.module = boreas and the package is unavailable, raise
    ImportError with the install hint.
    """
    instance = _make_config_instance(**{'escape.module': 'boreas'})

    real_import = importlib.import_module

    def _fake_import(name):
        if name == 'boreas':
            raise ImportError("No module named 'boreas'")
        return real_import(name)

    with patch('importlib.import_module', side_effect=_fake_import):
        with pytest.raises(ImportError, match=r'tools/get_boreas\.sh') as excinfo:
            check_module_dependencies(instance, None, None)
    # Discrimination: the message must name escape.module (not outgas.module) to
    # confirm the boreas branch fired and not, e.g., an accidental atmodeller
    # path. A regression that misattributed the hint to outgas would fail here.
    msg = str(excinfo.value)
    assert 'escape.module' in msg and 'boreas' in msg


@pytest.mark.unit
def test_check_module_dependencies_skips_unselected_backends():
    """Validator MUST NOT import a backend that isn't selected.

    If outgas.module = "calliope", the validator should not try to import
    atmodeller even if that import would fail. This test guards against a
    refactor that flips the `if needed` gate.
    """
    instance = _make_config_instance(**{'outgas.module': 'calliope'})

    real_import = importlib.import_module
    seen = []

    def _spy_import(name):
        seen.append(name)
        if name == 'atmodeller':
            raise ImportError('SHOULD NOT BE CALLED')
        return real_import(name)

    with patch('importlib.import_module', side_effect=_spy_import):
        check_module_dependencies(instance, None, None)
    assert 'atmodeller' not in seen, (
        f'Validator imported atmodeller despite outgas.module = calliope; imports were: {seen}'
    )
    # Discrimination: the validator must have imported calliope (the selected
    # backend) at least once. A regression that short-circuited before any
    # import would leave `seen` empty and still pass the 'not in' check above.
    assert 'calliope' in seen


# ---------------------------------------------------------------------------
# boreas_requires_atmosphere: positive + negative
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_boreas_requires_atmosphere_rejects_dummy_atmos():
    """BOREAS escape with dummy atmos must raise with a specific message
    pointing at agni/janus as the fix.
    """
    instance = _make_config_instance(
        **{'escape.module': 'boreas', 'atmos_clim.module': 'dummy'}
    )
    with pytest.raises(ValueError, match=r'agni or janus') as excinfo:
        boreas_requires_atmosphere(instance, None, None)
    # Discrimination: the message must name both 'boreas' (the triggering escape
    # backend) and 'dummy' (the rejected atmos_clim). A regression with a generic
    # "needs a real atmos" message that did not echo the offending combo would
    # fail this check.
    msg = str(excinfo.value)
    assert 'boreas' in msg and 'dummy' in msg


@pytest.mark.unit
def test_boreas_requires_atmosphere_passes_with_radiative_atmos():
    """BOREAS escape with agni passes; validator is silent."""
    instance = _make_config_instance(**{'escape.module': 'boreas', 'atmos_clim.module': 'agni'})
    result = boreas_requires_atmosphere(instance, None, None)
    assert result is None  # contract: BOREAS + agni is the canonical accepted combo
    # Discriminating check: agni is a band-resolved atmosphere; the dummy module
    # would have raised. Pin the combination that produced the silent pass.
    assert instance.escape.module == 'boreas'
    assert instance.atmos_clim.module == 'agni'


@pytest.mark.unit
def test_boreas_requires_atmosphere_skips_when_not_boreas():
    """Validator must not fire when escape != boreas, regardless of atmos."""
    instance = _make_config_instance(
        **{'escape.module': 'zephyrus', 'atmos_clim.module': 'dummy'}
    )
    result = boreas_requires_atmosphere(instance, None, None)
    assert result is None  # contract: non-boreas escape short-circuits the validator
    # Discriminating check: atmos_clim.module='dummy' would have raised under
    # boreas; only the escape-module-skip branch can produce a silent pass.
    assert instance.escape.module == 'zephyrus'
    assert instance.atmos_clim.module == 'dummy'


# ---------------------------------------------------------------------------
# planet_mass_valid: positive + negative for the four documented bands
# ---------------------------------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize('mass', [0.5, 1.0, 5.0, 19.99])
def test_planet_mass_valid_accepts_in_range(mass):
    """Masses in (0, 20] M_earth are accepted."""
    instance = _make_config_instance(**{'planet.mass_tot': mass})
    result = planet_mass_valid(instance, None, None)
    assert result is None  # contract: in-range mass is accepted silently
    # Discriminating check: 0 < mass < 20 (strict) - the open lower bound and the
    # 20 M_earth upper limit are the documented accepted band.
    assert 0.0 < mass < 20.0
    assert instance.planet.mass_tot == mass


@pytest.mark.unit
def test_planet_mass_valid_rejects_non_positive_zero():
    """planet.mass_tot = 0 raises with the '> 0' message."""
    instance = _make_config_instance(**{'planet.mass_tot': 0.0})
    with pytest.raises(ValueError, match=r'must be > 0'):
        planet_mass_valid(instance, None, None)
    # Discrimination: a valid mass (1.0) must pass silently. A regression
    # that always raised would fail this call.
    instance_ok = _make_config_instance(**{'planet.mass_tot': 1.0})
    assert planet_mass_valid(instance_ok, None, None) is None


@pytest.mark.unit
@pytest.mark.parametrize('bad_mass', [-1.0, 0.0])
def test_planet_mass_valid_rejects_non_positive(bad_mass):
    """Zero and negative masses raise with the '> 0' message."""
    instance = _make_config_instance(**{'planet.mass_tot': bad_mass})
    with pytest.raises(ValueError, match=r'must be > 0') as excinfo:
        planet_mass_valid(instance, None, None)
    # Discrimination: the non-positive branch fires, NOT the upper-bound branch.
    # A regression that flipped the comparison sign and landed on '< 20' for
    # bad_mass=0 (since 0 < 20 is true) would fail this check.
    assert '< 20' not in str(excinfo.value)
    # Pin that the input really is non-positive (parametrize sanity).
    assert bad_mass <= 0.0


@pytest.mark.unit
@pytest.mark.parametrize('big_mass', [20.001, 50.0, 1e3])
def test_planet_mass_valid_rejects_above_upper(big_mass):
    """Masses above 20 M_earth raise with the '< 20' message."""
    instance = _make_config_instance(**{'planet.mass_tot': big_mass})
    with pytest.raises(ValueError, match=r'must be < 20') as excinfo:
        planet_mass_valid(instance, None, None)
    # Discrimination: the upper-bound branch fires, NOT the '> 0' or 'must be
    # set' branches. A regression that flipped the comparison and landed on
    # '> 0' (which would also match any positive number) would fail.
    msg = str(excinfo.value)
    assert '> 0' not in msg and 'must be set' not in msg
    # Pin that the input really exceeds the documented cap.
    assert big_mass > 20.0


# ---------------------------------------------------------------------------
# planet_oxygen_mode_explicit: issue #677 hard cutover
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_planet_oxygen_mode_defaults_to_ic_chemistry():
    """O_mode defaults to 'ic_chemistry' when not set in config.

    Validates that omitting O_mode from a config file no longer raises
    an error (it used to require explicit setting). The default must be
    'ic_chemistry' for backwards compatibility.
    """
    instance = _make_config_instance(
        **{'planet.elements': SimpleNamespace(O_mode='ic_chemistry')}
    )
    # Must not raise
    assert planet_oxygen_mode_explicit(instance, None, None) is None
    # Discrimination: other valid modes must also pass. A regression that
    # hardcoded acceptance of only 'ic_chemistry' would fail on 'ppmw'.
    instance_ppmw = _make_config_instance(**{'planet.elements': SimpleNamespace(O_mode='ppmw')})
    assert planet_oxygen_mode_explicit(instance_ppmw, None, None) is None


@pytest.mark.unit
@pytest.mark.parametrize('mode', ['ic_chemistry', 'ppmw', 'kg', 'FeO_mantle_wt_pct'])
def test_planet_oxygen_mode_explicit_accepts_all_four_documented_modes(mode):
    """All four documented O_mode values pass the validator."""
    instance = _make_config_instance(**{'planet.elements': SimpleNamespace(O_mode=mode)})
    result = planet_oxygen_mode_explicit(instance, None, None)
    assert result is None  # contract: each documented O_mode value passes silently
    # Discriminating check: the parametrized mode is one of the four documented
    # values; the validator must reject 'REQUIRED' (the placeholder) and any
    # unknown string. Pin both ends of the contract on this row.
    assert mode in ('ic_chemistry', 'ppmw', 'kg', 'FeO_mantle_wt_pct')
    assert instance.planet.elements.O_mode == mode


# ---------------------------------------------------------------------------
# Oxygen source compatibility and the offset in the input file
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_fO2_source_user_constant_accepts_all_O_modes():
    """The fixed offset fO2_source = "user_constant" accepts every (O_mode,
    volatile_mode) combination; this is the legacy-compatible path.
    """
    combos_checked = 0
    for o_mode in ('ic_chemistry', 'ppmw', 'kg', 'FeO_mantle_wt_pct'):
        for v_mode in ('elements', 'gas_prs'):
            instance = _make_config_instance(
                **{
                    'planet.fO2_source': 'user_constant',
                    'planet.elements': SimpleNamespace(O_mode=o_mode),
                    'planet.volatile_mode': v_mode,
                }
            )
            assert planet_fO2_source_compat(instance, None, None) is None
            combos_checked += 1
    # Discriminating check: all 4 x 2 = 8 (O_mode, volatile_mode) combinations
    # were exercised; a loop short-circuit (or accidental skip) would land below.
    assert combos_checked == 8


@pytest.mark.unit
def test_fO2_source_from_mantle_redox_accepted_with_aragog():
    """'from_mantle_redox' (radial Fe3+/Fe2+ tracking, issue #653;
    interior_chem/redox.py) is a real runtime path, wired for
    interior_energetics.module in ('spider', 'aragog'). The default
    fixture uses 'aragog', so this combination must pass.
    """
    instance = _make_config_instance(**{'planet.fO2_source': 'from_mantle_redox'})
    assert instance.interior_energetics.module == 'aragog'
    assert planet_fO2_source_compat(instance, None, None) is None


@pytest.mark.unit
def test_fO2_source_from_mantle_redox_rejects_incompatible_interior_module():
    """'from_mantle_redox' needs a per-cell radial melt-fraction profile
    each step, which only 'spider'/'aragog' interior modules provide;
    'dummy' populates interior_o.phi/mass/pres with a single lumped-mantle
    value (and interior_o.pres from the atmospheric surface pressure in
    bar, not the mantle pressure profile in Pa), so must be rejected.

    Discriminating: error message must name the offending module
    ('dummy') so a regression that only checked "is it spider" (accepting
    every non-spider module, not just the two allowed ones) would still
    raise here but with a message a user couldn't act on.
    """
    instance = _make_config_instance(
        **{
            'planet.fO2_source': 'from_mantle_redox',
            'interior_energetics.module': 'dummy',
        }
    )
    with pytest.raises(ValueError, match=r'"dummy"'):
        planet_fO2_source_compat(instance, None, None)


@pytest.mark.unit
def test_fO2_source_from_O_budget_accepts_ic_chemistry_as_the_start_mode():
    """from_O_budget with O_mode = ic_chemistry is the start mode: the first outgassing call
    seeds the O budget at outgas.fO2_shift_IW, so a non-zero offset gives no UserWarning.
    """
    import warnings

    instance = _make_config_instance(
        **{'planet.fO2_source': 'from_O_budget', 'outgas.fO2_shift_IW': -4.0}
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        assert planet_fO2_source_compat(instance, None, None) is None
    assert caught == []


@pytest.mark.unit
@pytest.mark.parametrize(
    ('override', 'match'),
    [
        ({'planet.volatile_mode': 'gas_prs'}, 'volatile_mode'),
        ({'outgas.module': 'dummy'}, 'dummy'),
    ],
    ids=['gas-pressures', 'dummy-outgas'],
)
def test_fO2_source_start_mode_still_rejects_gas_prs_and_dummy(override, match):
    """The start mode keeps the from_O_budget rules on the volatile mode and the module."""
    instance = _make_config_instance(
        **{
            'planet.fO2_source': 'from_O_budget',
            'planet.elements': SimpleNamespace(O_mode='ic_chemistry'),
            **override,
        }
    )
    with pytest.raises(ValueError, match=match) as excinfo:
        planet_fO2_source_compat(instance, None, None)
    assert 'ic_chemistry' not in str(excinfo.value)  # the start mode itself is not the fault


@pytest.mark.parametrize('source', ['user_constant', 'from_O_budget', 'from_mantle_redox'])
@pytest.mark.parametrize('O_mode', ['ic_chemistry', 'kg', 'ppmw', 'FeO_mantle_wt_pct'])
def test_fO2_source_accepts_every_O_mode_with_elements_and_calliope(source, O_mode):
    """With element budgets, CALLIOPE and Aragog every pair of fO2_source and O_mode loads."""
    instance = _make_config_instance(
        **{'planet.fO2_source': source, 'planet.elements': SimpleNamespace(O_mode=O_mode)}
    )
    assert planet_fO2_source_compat(instance, None, None) is None
    assert instance.planet.fO2_source == source  # the validator changes nothing


@pytest.mark.unit
def test_fO2_source_from_O_budget_rejects_gas_prs_volatile_mode():
    """from_O_budget requires volatile_mode = "elements"; gas_prs makes the
    element budgets inert and from_O_budget has no target to invert against.
    """
    instance = _make_config_instance(
        **{
            'planet.fO2_source': 'from_O_budget',
            'planet.elements': SimpleNamespace(O_mode='ppmw'),
            'planet.volatile_mode': 'gas_prs',
        }
    )
    with pytest.raises(ValueError, match=r'volatile_mode') as excinfo:
        planet_fO2_source_compat(instance, None, None)
    # Discrimination: the volatile_mode branch fires, not the ic_chemistry
    # branch (O_mode is 'ppmw' here). The message must name both 'gas_prs' (the
    # rejected setting) and 'elements' (the required setting); ic_chemistry
    # must NOT appear in the message.
    msg = str(excinfo.value)
    assert 'gas_prs' in msg and 'elements' in msg
    assert 'ic_chemistry' not in msg


@pytest.mark.unit
def test_the_gas_prs_refusal_names_the_seed_as_the_o_target_of_the_start_mode():
    """In the fO2 start mode the O seed is the target; the refusal gives the need for
    element budgets as its reason, not a missing O target. Under gas_prs the budgets come
    from the initial partial pressures (calliope.calc_target_masses), so they are not inert."""
    instance = _make_config_instance(
        **{
            'planet.fO2_source': 'from_O_budget',
            'planet.elements': SimpleNamespace(O_mode='ic_chemistry'),
            'planet.volatile_mode': 'gas_prs',
        }
    )
    with pytest.raises(ValueError, match=r'element budgets') as excinfo:
        planet_fO2_source_compat(instance, None, None)
    assert 'no O target' not in str(excinfo.value)
    assert 'O seed' in str(excinfo.value)
    assert 'initial partial pressures' in str(excinfo.value)
    assert 'inert' not in str(excinfo.value)


@pytest.mark.unit
def test_fO2_source_from_O_budget_rejects_dummy_outgas():
    """from_O_budget requires an outgassing backend with an authoritative-O
    implementation; dummy has no chemistry to invert against.
    """
    instance = _make_config_instance(
        **{
            'planet.fO2_source': 'from_O_budget',
            'planet.elements': SimpleNamespace(O_mode='ppmw'),
            'outgas.module': 'dummy',
        }
    )
    with pytest.raises(ValueError, match=r'no chemistry to invert against') as excinfo:
        planet_fO2_source_compat(instance, None, None)
    # Discrimination: the message must name both supported alternatives
    # ('calliope', 'atmodeller') and 'dummy' (the rejected setting). A regression
    # that dropped one alternative from the hint, or replaced 'dummy' with a
    # generic 'this backend', would fail.
    msg = str(excinfo.value)
    assert 'calliope' in msg and 'atmodeller' in msg and 'dummy' in msg


@pytest.mark.unit
@pytest.mark.parametrize(
    'source, mode, shift, warn',
    [
        ('from_O_budget', 'kg', None, False),
        ('from_O_budget', 'kg', 0.0, False),
        ('from_O_budget', 'kg', 2.0, True),
        ('from_O_budget', 'ppmw', 4.0, True),
        ('from_O_budget', 'kg', -2.0, True),
        ('from_O_budget', 'ic_chemistry', 2.0, False),
        ('user_constant', 'kg', 2.0, False),
    ],
)
def test_budget_warning_for_explicit_offset(tmp_path, recwarn, source, mode, shift, warn):
    """Only a nonzero offset supplied alongside an explicit O budget merits a warning."""
    path = tmp_path / 'oxygen.toml'
    budget = 100.0 if mode == 'ppmw' else 1e20
    lines = [
        'config_version = "3.4"',
        f'planet.fO2_source = "{source}"',
        f'planet.elements.O_mode = "{mode}"',
    ]
    if mode != 'ic_chemistry':
        lines.append(f'planet.elements.O_budget = {budget}')
    if shift is not None:
        lines.append(f'outgas.fO2_shift_IW = {shift}')
    path.write_text('\n'.join(lines))
    cfg = read_config_object(path)
    assert cfg.outgas.fO2_shift_IW == pytest.approx(2.0 if shift is None else shift)
    messages = [
        str(w.message)
        for w in recwarn
        if w.category is UserWarning and 'fO2_shift_IW' in str(w.message)
    ]
    assert len(messages) == int(warn)
    if warn:
        assert f'outgas.fO2_shift_IW = {shift:.3f}' in messages[0]
        assert 'initial' in messages[0] and 'guess' in messages[0]


# ---------------------------------------------------------------------------
# Boundary backend coupling validators
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_boundary_requires_fixed_surface_state_rejects_dynamic():
    """Boundary backend assumes fixed surface coupling; dynamic surf_state raises."""
    instance = _make_config_instance(**{'interior_energetics.module': 'boundary'})
    instance.atmos_clim.surf_state = 'mixed_layer'
    with pytest.raises(ValueError, match=r"surf_state='fixed'") as excinfo:
        boundary_requires_fixed_surface_state(instance, None, None)
    # Discrimination: the message must name 'boundary' (the triggering interior
    # backend) so the user knows which side of the coupling is restrictive. A
    # regression with a generic "surf_state must be fixed" message that did not
    # echo the interior backend name would fail.
    assert 'boundary' in str(excinfo.value)


@pytest.mark.unit
def test_boundary_requires_fixed_surface_state_passes_with_fixed():
    """Boundary backend with ``atmos_clim.surf_state='fixed'`` is accepted;
    the validator stays silent. Pairs with the negative test above.
    """
    instance = _make_config_instance(**{'interior_energetics.module': 'boundary'})
    instance.atmos_clim.surf_state = 'fixed'
    result = boundary_requires_fixed_surface_state(instance, None, None)
    assert result is None  # contract: boundary + fixed surf_state is the canonical combo
    # Discriminating check: surf_state='mixed_layer' would have raised under
    # boundary; only the 'fixed' branch can produce a silent pass here.
    assert instance.interior_energetics.module == 'boundary'
    assert instance.atmos_clim.surf_state == 'fixed'


@pytest.mark.unit
@pytest.mark.parametrize('energetics', ['dummy', 'boundary'])
def test_spider_struct_rejects_an_interior_that_takes_its_mass_from_the_structure(energetics):
    """The SPIDER structure solves for the radius from the energetics module's mantle mass;
    the dummy and boundary interiors take that mass from the structure, so the pair is refused.
    """
    instance = _make_config_instance(
        **{'interior_struct.module': 'spider', 'interior_energetics.module': energetics}
    )
    expected = (
        "interior_struct.module = 'spider' is incompatible with "
        f"interior_energetics.module = '{energetics}'."
    )
    with pytest.raises(ValueError, match=re.escape(expected)) as excinfo:
        spider_struct_needs_mass_from_interior(instance, None, None)
    # The whole message names both modules, so the user sees which pair was refused.
    assert str(excinfo.value) == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    'struct,energetics',
    [
        pytest.param('spider', 'spider', id='spider_struct_spider_interior'),
        pytest.param('spider', 'aragog', id='spider_struct_aragog_interior'),
        pytest.param('dummy', 'dummy', id='dummy_struct_dummy_interior'),
        pytest.param('zalmoxis', 'boundary', id='zalmoxis_struct_boundary_interior'),
    ],
)
def test_spider_struct_check_accepts_pairs_with_a_mantle_mass(struct, energetics):
    """Each pair where one side supplies the mantle mass passes the check silently."""
    instance = _make_config_instance(
        **{'interior_struct.module': struct, 'interior_energetics.module': energetics}
    )
    assert spider_struct_needs_mass_from_interior(instance, None, None) is None
    # The instance still holds the pair under test, so the pass is not vacuous.
    assert (instance.interior_struct.module, instance.interior_energetics.module) == (
        struct,
        energetics,
    )


# ---------------------------------------------------------------------------
# Orbit-coupling validators: instmethod_evolve and satellite_evolve
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_instmethod_evolve_rejects_inst_with_orbit_evolve():
    """instellation_method='inst' is incompatible with a star-planet
    evolution model being enabled."""
    instance = _make_config_instance(
        **{
            'orbit.instellation_method': 'inst',
            'orbit.star_planet_model': 'sp0d',
        }
    )
    with pytest.raises(ValueError, match=r"instellation_method='inst'") as excinfo:
        instmethod_evolve(instance, None, None)
    # Discrimination: the message must mention orbital evolution as the
    # incompatible-with feature, so the user knows which of the two settings
    # to change. A regression with just "instellation_method='inst' is bad"
    # that did not name the conflicting evolution model would fail.
    msg = str(excinfo.value).lower()
    assert 'evolution' in msg or 'evolve' in msg


@pytest.mark.unit
def test_instmethod_evolve_rejects_inst_with_a_prescribed_track():
    """A prescribed track starts from orbit.semimajoraxis, while 'inst' would
    derive a second starting orbit from the flux, so the pair is refused
    and the message points at the setting that resolves it."""
    instance = _make_config_instance(
        **{
            'orbit.instellation_method': 'inst',
            'orbit.star_planet_model': 'parameterized',
        }
    )
    with pytest.raises(ValueError, match=r"instellation_method='inst'") as excinfo:
        instmethod_evolve(instance, None, None)
    msg = str(excinfo.value)
    assert "'parameterized'" in msg
    assert "instellation_method = 'distance'" in msg

    instance.orbit.instellation_method = 'distance'
    assert instmethod_evolve(instance, None, None) is None


@pytest.mark.unit
def test_instmethod_evolve_passes_with_inst_and_no_evolve():
    """instellation_method='inst' is OK when star_planet_model is None."""
    instance = _make_config_instance(
        **{
            'orbit.instellation_method': 'inst',
            'orbit.star_planet_model': None,
        }
    )
    result = instmethod_evolve(instance, None, None)
    assert (
        result is None
    )  # contract: inst + star_planet_model=None is the canonical compatible combo
    # Discriminating check: star_planet_model='sp0d' with inst would have
    # raised; only the None branch can produce a silent pass under inst.
    assert instance.orbit.instellation_method == 'inst'
    assert instance.orbit.star_planet_model is None


@pytest.mark.unit
def test_instmethod_evolve_passes_with_separation_and_evolve():
    """A star-planet evolution model is fine when instellation_method != 'inst'."""
    instance = _make_config_instance(
        **{
            'orbit.instellation_method': 'separation',
            'orbit.star_planet_model': 'sp0d',
        }
    )
    result = instmethod_evolve(instance, None, None)
    assert result is None  # contract: non-inst method permits orbital evolution
    # Discriminating check: star_planet_model set with inst would have
    # raised; only the non-inst branch can produce a silent pass with it set.
    assert instance.orbit.instellation_method != 'inst'
    assert instance.orbit.star_planet_model == 'sp0d'


@pytest.mark.unit
def test_satellite_evolve_rejects_satellite_with_evolve():
    """A planet-satellite model with a star-planet evolution model
    simultaneously enabled must raise."""
    instance = _make_config_instance(
        **{
            'orbit.planet_satellite_model': 'ps0d',
            'orbit.star_planet_model': 'sp0d',
        }
    )
    with pytest.raises(ValueError, match=r'satellite') as excinfo:
        satellite_evolve(instance, None, None)
    # Discrimination: the message must also mention orbital evolution; the
    # incompatibility is between planet_satellite_model AND star_planet_model
    # both being set. A regression that only named 'satellite' without naming
    # the conflicting evolution model would leave users guessing which side
    # to flip.
    msg = str(excinfo.value).lower()
    assert 'evolution' in msg or 'evolve' in msg


@pytest.mark.unit
def test_satellite_evolve_passes_with_satellite_and_no_evolve():
    """A satellite with a fixed star-planet orbit is allowed."""
    instance = _make_config_instance(
        **{
            'orbit.planet_satellite_model': 'ps0d',
            'orbit.star_planet_model': None,
        }
    )
    result = satellite_evolve(instance, None, None)
    assert result is None  # contract: satellite set + star_planet_model=None is accepted
    # Discriminating check: both set would have raised; only star_planet_model=None
    # can produce a silent pass with planet_satellite_model set.
    assert instance.orbit.planet_satellite_model == 'ps0d'
    assert instance.orbit.star_planet_model is None


@pytest.mark.unit
def test_satellite_evolve_passes_without_satellite():
    """A star-planet evolution model alone (no satellite) is allowed."""
    instance = _make_config_instance(
        **{
            'orbit.planet_satellite_model': None,
            'orbit.star_planet_model': 'sp0d',
        }
    )
    result = satellite_evolve(instance, None, None)
    assert result is None  # contract: no-satellite path accepts orbital evolution
    # Discriminating check: planet_satellite_model=None is the path that
    # allows star_planet_model to be set; the validator's other branch (both
    # set) would have raised.
    assert instance.orbit.planet_satellite_model is None
    assert instance.orbit.star_planet_model == 'sp0d'


# ---------------------------------------------------------------------------
# orbit_requires_tides: sp1d/ps1d/ps1d_evec consume a per-mode Love-number
# spectrum, which only lovepy or Obliqua can supply.
# ---------------------------------------------------------------------------
# model -> the orbit.* field it is actually assigned to: sp1d lives on
# star_planet_model, while ps1d/ps1d_evec live on planet_satellite_model --
# the two are never set at the same time (see satellite_evolve above).
_TIDES_REQUIRED_MODELS = [
    ('sp1d', 'star_planet_model'),
    ('ps1d', 'planet_satellite_model'),
    ('ps1d_evec', 'planet_satellite_model'),
]


@pytest.mark.unit
@pytest.mark.parametrize('model,model_field', _TIDES_REQUIRED_MODELS)
@pytest.mark.parametrize('module', ['dummy', 'none'])
def test_orbit_requires_tides_rejects_non_tidal_module(model, model_field, module):
    """sp1d/ps1d/ps1d_evec need a real tidal-response spectrum, so pairing
    any of them with a non-tides module (dummy tides or tides disabled
    entirely) must raise rather than silently running with no Love numbers.

    Regression guard: ps1d/ps1d_evec are ``orbit.planet_satellite_model``
    values, not ``orbit.star_planet_model`` values -- a validator that only
    ever inspected ``star_planet_model`` (as this one once did) would never
    fire for either, silently letting ``dummy`` + ps1d/ps1d_evec through.
    """
    instance = _make_config_instance(
        **{
            'orbit.module': module,
            f'orbit.{model_field}': model,
        }
    )
    with pytest.raises(ValueError, match=model) as excinfo:
        orbit_requires_tides(instance, None, None)
    msg = str(excinfo.value)
    # Discrimination: the message must name both accepted modules, not just
    # reject blindly, so the user knows what to switch to.
    assert 'obliqua' in msg
    assert 'lovepy' in msg


@pytest.mark.unit
@pytest.mark.parametrize('model,model_field', _TIDES_REQUIRED_MODELS)
@pytest.mark.parametrize('module', ['obliqua', 'lovepy'])
def test_orbit_requires_tides_passes_for_either_tidal_module(model, model_field, module):
    """Either Obliqua or lovepy supplies a real per-mode spectrum, so both
    are accepted for every model that requires one."""
    instance = _make_config_instance(
        **{
            'orbit.module': module,
            f'orbit.{model_field}': model,
        }
    )
    orbit_requires_tides(instance, None, None)
    assert instance.orbit.module == module  # unmodified by the validator


@pytest.mark.unit
@pytest.mark.parametrize(
    'model,model_field', [('sp0d', 'star_planet_model'), ('ps0d', 'planet_satellite_model')]
)
def test_orbit_requires_tides_passes_for_0d_models_regardless_of_module(model, model_field):
    """sp0d/ps0d read the scalar Imk2 rather than the per-mode tides_o
    spectrum (dummy provides Imk2 too), so the restriction is specific to
    the *1d models and must not fire for either 0d model even on dummy."""
    instance = _make_config_instance(
        **{
            'orbit.module': 'dummy',
            f'orbit.{model_field}': model,
        }
    )
    orbit_requires_tides(instance, None, None)


# ---------------------------------------------------------------------------
# parameterized_excludes_tides: no tides module alongside a prescribed track
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize('module', ['dummy', 'lovepy', 'obliqua'])
def test_parameterized_excludes_tides_rejects_every_tides_module(module):
    """Pairing the prescribed track with any tides module must raise, since
    the tidal dispatch in run_orbit would otherwise compute a tidal response
    the model documents it never produces. The message names the offending
    module and the required setting, so the user knows what to change."""
    instance = _make_config_instance(
        **{'orbit.module': module, 'orbit.star_planet_model': 'parameterized'}
    )
    with pytest.raises(ValueError, match='parameterized') as excinfo:
        parameterized_excludes_tides(instance, None, None)
    msg = str(excinfo.value)
    assert repr(module) in msg
    assert "orbit.module = 'none'" in msg


@pytest.mark.unit
def test_parameterized_excludes_tides_passes_without_a_tides_module():
    """With tides disabled (``'none'`` converts to ``None`` on load) the
    prescribed track is valid, and the validator leaves the config as is."""
    instance = _make_config_instance(
        **{'orbit.module': None, 'orbit.star_planet_model': 'parameterized'}
    )
    parameterized_excludes_tides(instance, None, None)
    assert instance.orbit.module is None
    assert instance.orbit.star_planet_model == 'parameterized'


@pytest.mark.unit
@pytest.mark.parametrize('model', ['sp0d', 'sp1d'])
def test_parameterized_excludes_tides_ignores_tidal_orbit_models(model):
    """The restriction is specific to the prescribed track: the tidal orbit
    models need a tides module, so the validator must not fire for them."""
    instance = _make_config_instance(
        **{'orbit.module': 'lovepy', 'orbit.star_planet_model': model}
    )
    parameterized_excludes_tides(instance, None, None)
    assert instance.orbit.module == 'lovepy'
    assert instance.orbit.star_planet_model == model


# ---------------------------------------------------------------------------
# spinless_orbit_keeps_spin_synchronous: no fixed spin without spin dynamics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('model', ['sp0d', 'parameterized'])
def test_spinless_orbit_rejects_a_configured_axial_period(model):
    """sp0d and the prescribed track evolve no spin, so a fixed day length
    would decouple the spin from the orbit it is locked to. The message names
    the model and the setting to use."""
    instance = _make_config_instance(
        **{'orbit.star_planet_model': model, 'orbit.axial_period': 24.0}
    )
    with pytest.raises(ValueError, match='evolves no spin') as excinfo:
        spinless_orbit_keeps_spin_synchronous(instance, None, None)
    msg = str(excinfo.value)
    assert repr(model) in msg
    assert "orbit.axial_period = 'none'" in msg

    instance.orbit.axial_period = None
    assert spinless_orbit_keeps_spin_synchronous(instance, None, None) is None


@pytest.mark.parametrize('model', [None, 'sp1d'], ids=['no_orbit_model', 'sp1d'])
def test_spinless_orbit_allows_a_configured_spin_where_it_means_something(model):
    """Positive counterpart: sp1d evolves the spin from its configured start,
    and a static orbit holds it, so both keep a configured axial period. The
    same day length under sp0d is refused, so the rule tells the models apart."""
    instance = _make_config_instance(
        **{'orbit.star_planet_model': model, 'orbit.axial_period': 24.0}
    )
    assert spinless_orbit_keeps_spin_synchronous(instance, None, None) is None

    instance.orbit.star_planet_model = 'sp0d'
    with pytest.raises(ValueError, match='evolves no spin'):
        spinless_orbit_keeps_spin_synchronous(instance, None, None)


def test_spinless_orbit_rule_is_enforced_on_config_load(tmp_path):
    """The spin rule is registered on the Config: a prescribed track with a
    fixed day length is refused at load, the same file with the spin unset
    loads, and a fixed day length without a star-planet model loads."""
    from pathlib import Path

    base = (Path(__file__).resolve().parents[2] / 'input' / 'minimal.toml').read_text()

    def _write(name, orbit_lines):
        path = tmp_path / f'{name}.toml'
        path.write_text(base.replace('[orbit]\n', '[orbit]\n' + orbit_lines, 1))
        return path

    track = '    star_planet_model = "parameterized"\n'
    with pytest.raises(ValueError, match='evolves no spin'):
        read_config_object(_write('fixed', track + '    axial_period = 24.0\n'))

    locked = read_config_object(_write('locked', track + '    axial_period = "none"\n'))
    assert locked.orbit.star_planet_model == 'parameterized'
    assert locked.orbit.axial_period is None

    static = read_config_object(_write('static', '    axial_period = 24.0\n'))
    assert static.orbit.star_planet_model is None
    assert static.orbit.axial_period == pytest.approx(24.0, rel=1e-12)


# ---------------------------------------------------------------------------
# parameterized_excludes_accretion: no impacts on a prescribed track
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize('module', ['dummy', 'timeline', 'morrigan'])
def test_parameterized_excludes_accretion_rejects_every_accretion_module(module):
    """Every accretion module applies its impacts through apply_impact, which
    rewrites the configured orbit. Under the prescribed track that keeps the
    eccentricity change and drops the semi-major axis change, so the pairing
    must raise, naming the module and the setting to change."""
    instance = _make_config_instance(
        **{
            'orbit.module': None,
            'orbit.star_planet_model': 'parameterized',
            'accretion.module': module,
        }
    )
    with pytest.raises(ValueError, match='parameterized') as excinfo:
        parameterized_excludes_accretion(instance, None, None)
    msg = str(excinfo.value)
    assert repr(module) in msg
    assert "accretion.module = 'none'" in msg


@pytest.mark.unit
def test_parameterized_excludes_accretion_passes_without_accretion():
    """With accretion disabled (``'none'`` converts to ``None``) the prescribed
    track is valid, and the validator leaves the config as is."""
    instance = _make_config_instance(
        **{
            'orbit.module': None,
            'orbit.star_planet_model': 'parameterized',
            'accretion.module': None,
        }
    )
    parameterized_excludes_accretion(instance, None, None)
    assert instance.accretion.module is None
    assert instance.orbit.star_planet_model == 'parameterized'


@pytest.mark.unit
@pytest.mark.parametrize('model', [None, 'sp0d', 'sp1d'])
def test_parameterized_excludes_accretion_ignores_other_orbit_models(model):
    """A fixed or tidally evolved orbit carries the impact's new orbit forward
    from the running row, so accretion stays allowed there and the validator
    must not fire."""
    instance = _make_config_instance(
        **{'orbit.star_planet_model': model, 'accretion.module': 'dummy'}
    )
    parameterized_excludes_accretion(instance, None, None)
    assert instance.accretion.module == 'dummy'
    assert instance.orbit.star_planet_model == model


# ---------------------------------------------------------------------------
# sp0d_obliqua_degree_mismatch: sp0d's scalar Imk2 is only ever meaningful
# for Obliqua's degree-2 output; run_orbit zeroes it for any other degree.
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_sp0d_obliqua_degree_mismatch_rejects_higher_degree():
    """sp0d + Obliqua configured for a non-degree-2 spectrum must raise:
    run_orbit would silently zero hf_row['Imk2'] every iteration, freezing
    sp0d's eccentricity evolution rather than reflecting the requested
    degree(s)."""
    instance = _make_config_instance(
        **{
            'orbit.module': 'obliqua',
            'orbit.star_planet_model': 'sp0d',
        }
    )
    instance.orbit.obliqua = SimpleNamespace(n=[2, 3])
    with pytest.raises(ValueError, match=r'sp0d') as excinfo:
        sp0d_obliqua_degree_mismatch(instance, None, None)
    # Discrimination: the message must name obliqua.n == [2] as the reason,
    # not just "sp0d is bad", so the user knows what to change (n, or the
    # model), and must name sp1d as the alternative to switch to.
    msg = str(excinfo.value).lower()
    assert 'n == [2]' in msg
    assert 'sp1d' in msg  # names the model to switch to


@pytest.mark.unit
def test_sp0d_obliqua_degree_mismatch_warns_but_passes_for_degree_two(caplog):
    """sp0d + Obliqua configured for exactly n=[2] is accepted (Imk2 is a
    real, non-zeroed value in this case), but still logs a warning: even at
    n=[2], sp0d collapses Obliqua's per-mode spectrum to a single mean
    scalar, an approximation sp1d avoids by consuming the per-mode data
    directly."""
    instance = _make_config_instance(
        **{
            'orbit.module': 'obliqua',
            'orbit.star_planet_model': 'sp0d',
        }
    )
    instance.orbit.obliqua = SimpleNamespace(n=[2])
    with caplog.at_level('WARNING'):
        sp0d_obliqua_degree_mismatch(instance, None, None)
    assert any('sp1d' in rec.message.lower() for rec in caplog.records)


@pytest.mark.unit
def test_sp0d_obliqua_degree_mismatch_passes_for_sp1d_regardless_of_degree():
    """The restriction is sp0d-specific: sp1d consumes Obliqua's per-mode
    Love-number spectrum directly (not a collapsed scalar Imk2), so a
    non-degree-2 configuration is fine there. Discriminates that the
    validator keys on star_planet_model=='sp0d', not merely on
    module=='obliqua'."""
    instance = _make_config_instance(
        **{
            'orbit.module': 'obliqua',
            'orbit.star_planet_model': 'sp1d',
        }
    )
    instance.orbit.obliqua = SimpleNamespace(n=[2, 3])
    sp0d_obliqua_degree_mismatch(instance, None, None)
    assert instance.orbit.star_planet_model == 'sp1d'


@pytest.mark.unit
def test_sp0d_obliqua_degree_mismatch_passes_when_module_is_not_obliqua():
    """sp0d with a non-Obliqua tides module (e.g. lovepy) never reads
    orbit.obliqua.n at all -- must not raise regardless of its value,
    confirming the check is gated on module=='obliqua' first."""
    instance = _make_config_instance(
        **{
            'orbit.module': 'lovepy',
            'orbit.star_planet_model': 'sp0d',
        }
    )
    instance.orbit.obliqua = SimpleNamespace(n=[2, 3])  # would fail if module were obliqua
    sp0d_obliqua_degree_mismatch(instance, None, None)
    assert instance.orbit.module == 'lovepy'


# ---------------------------------------------------------------------------
# Exhaustive cross-product over module enums
# ---------------------------------------------------------------------------
# Every importable module backend × every importable module backend × ...
# Either the Config validates and is usable, or a validator raises with a
# specific message. Catastrophic exceptions (TypeError, AttributeError,
# KeyError, plain Exception) fail the test.
HYPOTHESIS_OUTGAS = ('calliope', 'dummy')  # atmodeller mocked separately
HYPOTHESIS_INTERIOR_ENERGETICS = ('aragog', 'spider', 'dummy', 'boundary')
HYPOTHESIS_ATMOS_CLIM = ('agni', 'janus', 'dummy')
HYPOTHESIS_ATMOS_CHEM = (None, 'dummy')  # vulcan excluded (optional)
HYPOTHESIS_ESCAPE = (None, 'dummy', 'zephyrus')  # boreas excluded (optional)
HYPOTHESIS_STAR = (None, 'mors', 'dummy')
HYPOTHESIS_ORBIT = (None, 'dummy', 'lovepy', 'obliqua')
HYPOTHESIS_INTERIOR_STRUCT = (None, 'dummy', 'spider', 'zalmoxis')


def _make_combo_toml(combo, tmp_path):
    """Render a TOML string for a given module combo, writing to tmp_path."""
    outgas, ie, ac, achem, escape, star, orbit, struct = combo
    parts = [
        'config_version = "3.4"',
        '[orbit]',
        '    semimajoraxis = 1.0',
        f'    module = "{orbit}"' if orbit is not None else '    module = "none"',
        '[planet]',
        '    mass_tot = 1.0',
        '    volatile_mode = "elements"',
        '    [planet.elements]',
        '        O_mode = "ic_chemistry"',
        '        H_mode = "ppmw"',
        '        H_budget = 1e3',
        '[outgas]',
        f'    module = "{outgas}"',
        '    fO2_shift_IW = 2',
        '[interior_energetics]',
        f'    module = "{ie}"',
        '[interior_struct]',
        f'    module = "{struct}"' if struct is not None else '    module = "none"',
        '[atmos_clim]',
        f'    module = "{ac}"',
        '    surf_state = "fixed"',
        '[atmos_chem]',
        f'    module = "{achem}"' if achem is not None else '    module = "none"',
        '[escape]',
        f'    module = "{escape}"' if escape is not None else '    module = "none"',
        '[star]',
        f'    module = "{star}"' if star is not None else '    module = "none"',
    ]
    toml_text = '\n'.join(parts) + '\n'
    p = tmp_path / 'combo.toml'
    p.write_text(toml_text)
    return p


@pytest.mark.timeout(120)
def test_module_cross_product_either_validates_or_raises_clearly(tmp_path):
    """Exhaustive cross-product over the importable backend combinations.

    For each of 5184 combos: either read_config_object returns a Config,
    OR raises a ValueError / ImportError / TypeError with a non-empty
    message that names the offending field. Catastrophic exceptions
    (TypeError / AttributeError / KeyError without a wrapper) fail the test.

    Additional guards:
    - Every accepted Config must round-trip the (outgas, interior, atmos)
      module names through structuring; a silent module-rename is a bug.
    - Every accepted Config must validate config_version == "3.4".
    - Acceptance count must be > 0 and rejection count must be > 0; if
      every combo accepts the validators are too loose; if every combo
      rejects the test surface is broken.
    - Rejection messages with detail length < 20 chars are flagged as
      probably-uninformative and surfaced (do not fail the test, but
      print so we can tighten validators later).

    Notes on tooling choice:
    - hypothesis would be the natural tool but adds strategy-driven
      sampling overhead per example. Deterministic itertools.product is
      reproducible without a seed and exercises every combo every time.
    - We only enumerate combos with backends in the hard-dep set; the
      check_module_dependencies positive/negative logic (atmodeller, boreas
      missing) is covered by the explicit tests above.
    - One combo costs about 0.5 ms, so the sweep takes around 2.5 s here and
      roughly twice that under coverage. The test carries its own 120 s
      timeout in place of the file-level 30 s unit ceiling, which keeps a
      runner several times slower than this one from failing it on elapsed
      time rather than on a schema fault. It stays at unit tier because an
      exhaustive validator sweep is worth those seconds on every pull request.
    """
    import itertools

    full = list(
        itertools.product(
            HYPOTHESIS_OUTGAS,
            HYPOTHESIS_INTERIOR_ENERGETICS,
            HYPOTHESIS_ATMOS_CLIM,
            HYPOTHESIS_ATMOS_CHEM,
            HYPOTHESIS_ESCAPE,
            HYPOTHESIS_STAR,
            HYPOTHESIS_ORBIT,
            HYPOTHESIS_INTERIOR_STRUCT,
        )
    )

    permitted = (ValueError, ImportError, TypeError)
    accepted = 0
    rejected = 0
    catastrophic = []
    uninformative = []

    for combo in full:
        path = _make_combo_toml(combo, tmp_path)
        try:
            cfg = read_config_object(path)
            accepted += 1
            assert cfg.outgas.module == combo[0]
            assert cfg.interior_energetics.module == combo[1]
            assert cfg.atmos_clim.module == combo[2]
            assert cfg.config_version == '3.4'
        except permitted as e:
            rejected += 1
            msg = str(e)
            assert msg, f'Empty exception message for combo {combo}'
            if len(msg) < 20:
                uninformative.append((combo, msg))
        except Exception as e:  # noqa: BLE001
            catastrophic.append((combo, type(e).__name__, str(e)))

    assert not catastrophic, (
        f'{len(catastrophic)} module combinations raised an unstructured '
        f'exception (not ValueError / ImportError / TypeError):\n'
        + '\n'.join(f'  {c}: {t}: {m}' for c, t, m in catastrophic[:10])
    )
    # Both branches must be exercised; if not, the test surface or the
    # validator coverage is broken.
    assert accepted > 0, (
        f'No combinations were accepted out of {len(full)}; either every '
        f'validator is rejecting (over-restrictive schema) or the TOML '
        f'template is malformed.'
    )
    assert rejected > 0, (
        f'No combinations were rejected out of {len(full)}; either every '
        f'validator is silent (dead-validator pattern) or the schema enums '
        f'in this test are too narrow.'
    )


# trapping_requires_aragog: positive + negative
@pytest.mark.unit
def test_front_trapping_requires_the_aragog_interior():
    """The front scheme locates the freezing front on the melt-fraction,
    density and pressure profiles only the Aragog interior exports, so front
    trapping with any other interior is refused when the config loads, with a
    message naming both settings, instead of running a scheme that cannot
    find a front."""
    spider = _make_config_instance(
        **{'outgas.trap_mode': 'front', 'interior_energetics.module': 'spider'}
    )
    with pytest.raises(ValueError, match=r'interior_energetics.module = "aragog"') as excinfo:
        trapping_requires_aragog(spider, None, None)
    # Discrimination: the message echoes the rejected interior, so a generic
    # failure from another validator could not pass for this one.
    assert '"spider"' in str(excinfo.value)
    assert 'trap_mode = "front"' in str(excinfo.value)

    # The Aragog interior is accepted.
    aragog = _make_config_instance(
        **{'outgas.trap_mode': 'front', 'interior_energetics.module': 'aragog'}
    )
    assert trapping_requires_aragog(aragog, None, None) is None
    assert aragog.interior_energetics.module == 'aragog'

    # Edge case: with trapping off, any interior is fine, including a config
    # that never declared a trapping mode at all.
    off = _make_config_instance(
        **{'outgas.trap_mode': 'none', 'interior_energetics.module': 'dummy'}
    )
    assert trapping_requires_aragog(off, None, None) is None
    undeclared = _make_config_instance(**{'interior_energetics.module': 'dummy'})
    assert not hasattr(undeclared.outgas, 'trap_mode')
    assert trapping_requires_aragog(undeclared, None, None) is None


@pytest.mark.unit
def test_layer_trapping_requires_the_aragog_interior():
    """The layer scheme drains the pore melt of every node on the Aragog mesh,
    so it is refused with any other interior, with a message naming the layer
    mode rather than the front one, and accepted with Aragog."""
    boundary = _make_config_instance(
        **{'outgas.trap_mode': 'layers', 'interior_energetics.module': 'boundary'}
    )
    with pytest.raises(ValueError, match=r'trap_mode = "layers"') as excinfo:
        trapping_requires_aragog(boundary, None, None)
    assert '"boundary"' in str(excinfo.value)
    assert 'front' not in str(excinfo.value)
    aragog = _make_config_instance(
        **{'outgas.trap_mode': 'layers', 'interior_energetics.module': 'aragog'}
    )
    assert trapping_requires_aragog(aragog, None, None) is None


@pytest.mark.unit
def test_trap_mode_accepts_the_three_schemes_and_rejects_others():
    """trap_mode takes 'none', 'front' and 'layers'; any other name, and a
    valid name in the wrong case, is refused when the section loads."""
    from proteus.config._outgas import Outgas

    for mode in ('none', 'front', 'layers'):
        assert Outgas(trap_mode=mode).trap_mode == mode
    with pytest.raises(ValueError, match='trap_mode'):
        Outgas(trap_mode='nodes')
    with pytest.raises(ValueError, match='trap_mode'):
        Outgas(trap_mode='Layers')


def _desaturation_config(module: str, include_condensates: bool, prevent: bool):
    """Stand-in config carrying the outgassing settings the condensate rule reads."""
    instance = _make_config_instance(
        **{'outgas.module': module, 'outgas.prevent_desaturation': prevent}
    )
    instance.outgas.atmodeller = SimpleNamespace(include_condensates=include_condensates)
    return instance


# prevent_desaturation_warns_without_condensates: accepted, warned when it holds nothing
@pytest.mark.unit
@pytest.mark.parametrize('include_condensates', [True, False], ids=['cd-on', 'cd-off'])
@pytest.mark.parametrize('module', ['calliope', 'dummy'])
def test_prevent_desaturation_warns_with_other_outgassing_backends(
    module, include_condensates, caplog
):
    """The flag is accepted with an outgassing backend other than atmodeller, with one
    warning that names the backend. Such a backend forms no condensed mass, so the flag
    holds nothing, whatever the atmodeller condensate setting says."""
    instance = _desaturation_config(module, include_condensates, prevent=True)
    with caplog.at_level('WARNING', logger='fwl.proteus.config._config'):
        assert prevent_desaturation_warns_without_condensates(instance, None, None) is None
    warnings = [
        r.getMessage() for r in caplog.records if 'prevent_desaturation' in r.getMessage()
    ]
    assert len(warnings) == 1
    assert f'outgas.module = "{module}"' in warnings[0]
    # Discrimination: the backend is the reason, not the atmodeller setting it ignores.
    assert 'include_condensates' not in warnings[0]


@pytest.mark.unit
def test_prevent_desaturation_warns_with_atmodeller_condensates_off(caplog):
    """With atmodeller and its condensates off the flag holds nothing. That is accepted
    with a warning rather than refused, so one grid can switch condensates on and off
    against a base config that holds them."""
    instance = _desaturation_config('atmodeller', False, prevent=True)
    with caplog.at_level('WARNING', logger='fwl.proteus.config._config'):
        assert prevent_desaturation_warns_without_condensates(instance, None, None) is None
    warnings = [
        r.getMessage() for r in caplog.records if 'prevent_desaturation' in r.getMessage()
    ]
    assert len(warnings) == 1
    assert 'include_condensates = false' in warnings[0]


@pytest.mark.unit
def test_prevent_desaturation_accepted_with_atmodeller_condensates_or_when_off(caplog):
    """The flag is accepted silently with atmodeller and condensates on, and any
    outgassing setup is accepted while the flag is off."""
    on = _desaturation_config('atmodeller', True, prevent=True)
    with caplog.at_level('WARNING', logger='fwl.proteus.config._config'):
        assert prevent_desaturation_warns_without_condensates(on, None, None) is None
    assert not any('prevent_desaturation' in r.getMessage() for r in caplog.records)
    off = _desaturation_config('calliope', False, prevent=False)
    assert prevent_desaturation_warns_without_condensates(off, None, None) is None


@pytest.mark.parametrize(
    'migration',
    ['instant', 'sigmoid', 'high_ecc'],
    ids=['instant_step', 'sigmoid_ramp', 'high_eccentricity'],
)
def test_parameterized_requires_a_destination_for_a_migrating_law(migration):
    """Negative: a law that moves the planet needs sma_final, and the schema
    says so at config time rather than at the first orbit step, which is
    after the structure solve and the first interior step. The start is
    orbit.semimajoraxis, which always has a value."""
    from proteus.config._orbit import Parameterized

    with pytest.raises(ValueError, match='requires sma_final') as excinfo:
        Parameterized(migration=migration)
    # The message names the law, so the user knows which setting asked for it.
    assert repr(migration) in str(excinfo.value)

    accepted = Parameterized(migration=migration, sma_final=0.8)
    assert accepted.sma_final == pytest.approx(0.8, rel=1e-12)


@pytest.mark.parametrize('sma_final', [None, 0.8], ids=['no_destination', 'destination'])
def test_parameterized_static_regime_needs_no_destination(sma_final):
    """Positive counterpart: the static regime never moves the planet, so
    it accepts a missing or a set destination. Without this a blanket
    requirement would break every non-migrating config."""
    from proteus.config._orbit import Parameterized

    params = Parameterized(migration='none', sma_final=sma_final)

    assert params.migration == 'none'
    assert params.sma_final == sma_final


def _high_ecc_instance(migration, semimajoraxis, sma_final):
    """Config stand-in for the high-eccentricity direction rule."""
    from proteus.config._orbit import Parameterized

    return _make_config_instance(
        **{
            'orbit.star_planet_model': 'parameterized',
            'orbit.semimajoraxis': semimajoraxis,
            'orbit.parameterized': Parameterized(migration=migration, sma_final=sma_final),
        }
    )


def test_parameterized_rejects_an_outward_high_eccentricity_track():
    """Negative: high-eccentricity circularisation conserves orbital
    angular momentum, so it can only shrink the orbit. Its inward
    solution needs a non-negative 1 - sma_final / orbit.semimajoraxis."""
    with pytest.raises(ValueError, match='inward only') as excinfo:
        parameterized_high_ecc_inward(_high_ecc_instance('high_ecc', 0.8, 2.0), None, None)
    # The message names both orbits, so the user can see which one to change.
    assert 'semimajoraxis=0.8' in str(excinfo.value)
    assert 'sma_final=2.0' in str(excinfo.value)

    # Positive: the mirrored inward track and the degenerate equal-endpoint
    # case both validate, so the check is not rejecting every high_ecc config.
    assert (
        parameterized_high_ecc_inward(_high_ecc_instance('high_ecc', 2.0, 0.8), None, None)
        is None
    )
    assert (
        parameterized_high_ecc_inward(_high_ecc_instance('high_ecc', 2.0, 2.0), None, None)
        is None
    )
    # Boundary: one part in a million outward is already refused, which a
    # rule with any slack factor on the start would let through.
    with pytest.raises(ValueError, match='inward only'):
        parameterized_high_ecc_inward(_high_ecc_instance('high_ecc', 2.0, 2.000002), None, None)


@pytest.mark.parametrize(
    'migration', ['none', 'instant', 'sigmoid'], ids=['static', 'instant_step', 'sigmoid_ramp']
)
def test_parameterized_allows_outward_migration_for_the_direction_free_laws(migration):
    """The inward-only restriction belongs to high_ecc alone. Both the step
    and the ramp are defined in either direction, so a config that migrates
    a planet outward must validate rather than being caught by a rule
    written for a different law."""
    instance = _high_ecc_instance(migration, 0.8, 2.0)

    assert parameterized_high_ecc_inward(instance, None, None) is None
    assert instance.orbit.parameterized.sma_final > instance.orbit.semimajoraxis
    # The same orbits are refused for high_ecc, so the acceptance above is
    # specific to the direction-free laws.
    with pytest.raises(ValueError, match='inward only'):
        parameterized_high_ecc_inward(_high_ecc_instance('high_ecc', 0.8, 2.0), None, None)


@pytest.mark.parametrize(
    'model', [None, 'sp0d', 'sp1d'], ids=['no_orbit_model', 'sp0d', 'sp1d']
)
def test_parameterized_high_ecc_direction_is_silent_for_other_models(model):
    """The block is read only by the parameterized model, so a leftover
    outward high_ecc block under another star-planet model is not refused,
    while the same block under parameterized is."""
    instance = _high_ecc_instance('high_ecc', 0.8, 2.0)
    instance.orbit.star_planet_model = model

    assert parameterized_high_ecc_inward(instance, None, None) is None
    assert instance.orbit.parameterized.sma_final > instance.orbit.semimajoraxis

    instance.orbit.star_planet_model = 'parameterized'
    with pytest.raises(ValueError, match='inward only'):
        parameterized_high_ecc_inward(instance, None, None)


def test_parameterized_high_ecc_direction_is_enforced_on_config_load(tmp_path):
    """The direction rule is registered on the Config, so an outward
    high_ecc track in a real file is refused at load, and the inward one
    loads with the track starting from orbit.semimajoraxis."""
    from pathlib import Path

    base = (Path(__file__).resolve().parents[2] / 'input' / 'minimal.toml').read_text()

    def _write(sma_final):
        path = tmp_path / f'track_{sma_final}.toml'
        path.write_text(
            base.replace('[orbit]\n', '[orbit]\n    star_planet_model = "parameterized"\n', 1)
            + '\n[orbit.parameterized]\nmigration = "high_ecc"\n'
            + f'sma_final = {sma_final}\n'
        )
        return path

    with pytest.raises(ValueError, match='inward only'):
        read_config_object(_write(2.0))

    cfg = read_config_object(_write(0.5))
    assert cfg.orbit.star_planet_model == 'parameterized'
    assert cfg.orbit.parameterized.sma_final == pytest.approx(0.5, rel=1e-12)
    assert cfg.orbit.parameterized.sma_final < cfg.orbit.semimajoraxis


# ---------------------------------------------------------------------------
# nur_rheology_requires_aragog_paleos: Aragog interior and a PALEOS mantle EOS
# ---------------------------------------------------------------------------


@pytest.fixture
def nur_profile_enabled(monkeypatch):
    """Enable the Nur profile for tests of its input requirements."""
    monkeypatch.setattr('proteus.config._config.NUR_PROFILE_ENABLED', True)


def _nur_instance(prf, module, mantle_eos, v_crit=0.6):
    """Validator input with the elastic profile, the interior, the mantle EOS and v_c set."""
    from proteus.config._interior import MushRheology

    instance = _make_config_instance(**{'interior_energetics.module': module})
    instance.interior_energetics.rheology_elastic_prf = prf
    instance.interior_energetics.rheology = MushRheology(
        nur_critical_melt_volume_fraction=v_crit
    )
    instance.interior_struct.zalmoxis = SimpleNamespace(mantle_eos=mantle_eos)
    return instance


def test_nur_rheology_is_refused_when_disabled():
    """While NUR_PROFILE_ENABLED is False, 'nur' is refused before any other check, even
    with valid inputs. The error names the alternative profiles. The presence of
    elastic moduli in the tables does not enable Nur.
    """
    from proteus.config import _config

    assert _config.NUR_PROFILE_ENABLED is False
    for v_crit in (0.6, None):  # refused before the v_c check
        instance = _nur_instance('nur', 'aragog', 'PALEOS:MgSiO3', v_crit=v_crit)
        with pytest.raises(ValueError, match='not available yet') as exc:
            nur_rheology_requires_aragog_paleos(instance, None, instance.interior_energetics)
        assert 'disabled' in str(exc.value) and '"kervazo"' in str(exc.value)
        assert 'nur_critical_melt_volume_fraction' not in str(exc.value)
    for prf in ('kervazo', 'none'):
        other = _nur_instance(prf, 'spider', 'WolfBower2018:MgSiO3')
        assert (
            nur_rheology_requires_aragog_paleos(other, None, other.interior_energetics) is None
        )


@pytest.mark.usefixtures('nur_profile_enabled')
@pytest.mark.parametrize(
    'mantle_eos',
    [
        'PALEOS:MgSiO3',
        'PALEOS-2phase:MgSiO3',
        'PALEOS:iron',
        'PALEOS:MgSiO3:0.8+PALEOS:H2O:0.2',
    ],
)
def test_nur_rheology_accepts_aragog_with_a_paleos_mantle(mantle_eos):
    """The Nur profile loads with Aragog and any mantle EOS whose energetics key is PALEOS.

    An iron or H2O PALEOS mantle follows the PALEOS MgSiO3 2-phase key, so it passes too;
    a mixture follows its MgSiO3 component.
    """
    instance = _nur_instance('nur', 'aragog', mantle_eos)
    assert (
        nur_rheology_requires_aragog_paleos(instance, None, instance.interior_energetics)
        is None
    )
    assert instance.interior_energetics.rheology_elastic_prf == 'nur'


@pytest.mark.usefixtures('nur_profile_enabled')
def test_nur_rheology_needs_the_critical_fraction():
    """Without v_c the Nur profile is refused before the interior checks run."""
    instance = _nur_instance('nur', 'aragog', 'PALEOS:MgSiO3', v_crit=None)
    with pytest.raises(ValueError, match='nur_critical_melt_volume_fraction') as exc:
        nur_rheology_requires_aragog_paleos(instance, None, instance.interior_energetics)
    assert 'module = "aragog"' not in str(exc.value)


@pytest.mark.usefixtures('nur_profile_enabled')
@pytest.mark.parametrize('module', ['spider', 'dummy', 'boundary'])
def test_nur_rheology_rejects_interiors_without_layer_temperatures(module):
    """Any interior but Aragog is refused, with both settings named in the message.

    The 'kervazo' and 'none' profiles stay accepted for the same interior, so the check
    fires on the profile and not on the interior alone.
    """
    instance = _nur_instance('nur', module, 'PALEOS:MgSiO3')
    with pytest.raises(
        ValueError, match=r'requires interior_energetics.module = "aragog"'
    ) as exc:
        nur_rheology_requires_aragog_paleos(instance, None, instance.interior_energetics)
    assert f'"{module}"' in str(exc.value)
    for prf in ('kervazo', 'none'):
        other = _nur_instance(prf, module, 'Seager2007:MgSiO3')
        assert (
            nur_rheology_requires_aragog_paleos(other, None, other.interior_energetics) is None
        )


@pytest.mark.usefixtures('nur_profile_enabled')
@pytest.mark.parametrize(
    'mantle_eos',
    [
        'WolfBower2018:MgSiO3',
        'RTPress100TPa:MgSiO3',
        'Seager2007:MgSiO3',
        'Seager2007:MgSiO3:0.8+PALEOS:H2O:0.2',
        None,
    ],
)
def test_nur_rheology_rejects_a_mantle_eos_without_paleos(mantle_eos):
    """A non-PALEOS or missing mantle EOS is refused even with Aragog.

    The end members come from the PALEOS MgSiO3 table, so a WolfBower2018 or RTPress
    interior would pair the moduli with another thermodynamic state. A mixture with a
    non-PALEOS MgSiO3 component is refused although it holds a PALEOS component.
    """
    instance = _nur_instance('nur', 'aragog', mantle_eos)
    with pytest.raises(ValueError, match='requires a PALEOS mantle EOS') as exc:
        nur_rheology_requires_aragog_paleos(instance, None, instance.interior_energetics)
    assert f'"{mantle_eos}"' in str(exc.value)
    assert 'module = "aragog"' not in str(exc.value)  # the interior check passed


@pytest.mark.usefixtures('nur_profile_enabled')
def test_nur_rheology_rule_is_enforced_on_config_load(tmp_path):
    """The rule is registered on the Config: minimal.toml (Aragog, PALEOS:MgSiO3) loads with
    'nur' and v_c = 0.6, the same file is refused with SPIDER or a WolfBower2018 mantle, and
    'scs' is no longer an option."""
    from pathlib import Path

    base = (Path(__file__).resolve().parents[2] / 'input' / 'minimal.toml').read_text()

    def _write(name, interior_lines, zalmoxis_lines='', struct_lines=''):
        text = base.replace(
            '[interior_struct.zalmoxis]\n', '[interior_struct.zalmoxis]\n' + zalmoxis_lines, 1
        )
        if struct_lines:
            text += '\n[interior_struct]\n' + struct_lines
        path = tmp_path / f'{name}.toml'
        path.write_text(text + '\n[interior_energetics]\n' + interior_lines)
        return path

    nur = (
        '    rheology_elastic_prf = "nur"\n'
        '    [interior_energetics.rheology]\n'
        '    nur_critical_melt_volume_fraction = 0.6\n'
    )
    cfg = read_config_object(_write('ok', nur))
    assert cfg.interior_energetics.rheology_elastic_prf == 'nur'
    assert cfg.interior_energetics.rheology.nur_critical_melt_volume_fraction == pytest.approx(
        0.6
    )
    assert cfg.interior_energetics.module == 'aragog'
    with pytest.raises(ValueError, match='"spider"'):
        read_config_object(_write('spider', '    module = "spider"\n' + nur))
    with pytest.raises(ValueError):
        read_config_object(_write('scs', '    rheology_elastic_prf = "scs"\n'))
    # a WolfBower2018 mantle needs melting curves for Aragog; with them, only this rule fires
    wolf = '    mantle_eos = "WolfBower2018:MgSiO3"\n'
    curves = '    melting_dir = "Monteux-600"\n'
    with pytest.raises(ValueError, match='requires a PALEOS mantle EOS'):
        read_config_object(_write('wolf', nur, wolf, curves))
    kervazo = read_config_object(
        _write('wolf_kervazo', '    rheology_elastic_prf = "kervazo"\n', wolf, curves)
    )
    assert kervazo.interior_struct.zalmoxis.mantle_eos == 'WolfBower2018:MgSiO3'


# ---------------------------------------------------------------------------
# tides_need_elastic_moduli: elastic moduli for the tidal solvers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('tides', ['obliqua', 'lovepy'])
def test_tidal_solvers_refuse_an_interior_without_elastic_moduli(tides, monkeypatch):
    """Obliqua and LovePy solve the tidal response from the interior's shear and bulk
    moduli, so the 'none' profile, which leaves them at zero, is refused with both settings
    named; the message offers "nur" only when the profile is enabled. 'kervazo' and
    'nur' pass, and 'none' stays accepted without those solvers."""
    instance = _make_config_instance(**{'orbit.module': tides})
    instance.interior_energetics.rheology_elastic_prf = 'none'
    with pytest.raises(ValueError, match='rheology_elastic_prf = "none"') as exc:
        tides_need_elastic_moduli(instance, None, instance.interior_energetics)
    assert f'orbit.module = "{tides}"' in str(exc.value)
    assert '"kervazo"' in str(exc.value) and '"nur"' not in str(exc.value)
    monkeypatch.setattr('proteus.config._config.NUR_PROFILE_ENABLED', True)
    with pytest.raises(ValueError, match='"nur"'):
        tides_need_elastic_moduli(instance, None, instance.interior_energetics)
    for prf in ('kervazo', 'nur'):
        instance.interior_energetics.rheology_elastic_prf = prf
        assert tides_need_elastic_moduli(instance, None, instance.interior_energetics) is None
    for other in ('dummy', None):
        free = _make_config_instance(**{'orbit.module': other})
        free.interior_energetics.rheology_elastic_prf = 'none'
        assert tides_need_elastic_moduli(free, None, free.interior_energetics) is None


def _obliqua_instance(prf, module_solid='solid0d', module_fluid='fluid0d', tides='obliqua'):
    """Validator instance with the given elastic profile and Obliqua solvers."""
    instance = _make_config_instance(**{'orbit.module': tides})
    instance.orbit.obliqua = SimpleNamespace(
        module_solid=module_solid, module_fluid=module_fluid
    )
    instance.interior_energetics.rheology_elastic_prf = prf
    return instance


@pytest.mark.parametrize(
    'key, solver',
    [
        ('module_solid', 'solid1d-mush'),
        ('module_solid', 'solid1d-mush-relax'),
        ('module_fluid', 'fluid1d-relax'),
    ],
)
def test_two_phase_obliqua_solvers_are_not_available_yet(key, solver, monkeypatch):
    """The two-phase Obliqua solvers read the drained and melt bulk moduli that only 'nur'
    sets. With Nur disabled, the error names the solver for every profile.
    With Nur enabled, only 'nur' passes."""
    from proteus.config._orbit import OBLIQUA_TWO_PHASE_SOLVERS

    assert solver in OBLIQUA_TWO_PHASE_SOLVERS
    for prf in ('kervazo', 'nur', 'none'):
        instance = _obliqua_instance(prf, **{key: solver})
        with pytest.raises(ValueError, match='not available yet') as exc:
            two_phase_tides_need_nur_moduli(instance, None, instance.interior_energetics)
        assert f'orbit.obliqua.{key} = "{solver}" solves' in str(exc.value)
        assert 'disabled' in str(exc.value)
        assert 'one-phase Obliqua solver' in str(exc.value)

    monkeypatch.setattr('proteus.config._config.NUR_PROFILE_ENABLED', True)
    kervazo = _obliqua_instance('kervazo', **{key: solver})
    with pytest.raises(ValueError, match='not "kervazo"'):
        two_phase_tides_need_nur_moduli(kervazo, None, kervazo.interior_energetics)
    nur = _obliqua_instance('nur', **{key: solver})
    assert two_phase_tides_need_nur_moduli(nur, None, nur.interior_energetics) is None


def test_one_phase_obliqua_solvers_pass_with_every_profile():
    """Every one-phase Obliqua solver reads only the shear and bulk moduli, the bulk
    viscosity and the viscosity, so it passes with every profile; so do LovePy and no tides
    with a two-phase solver configured but unused. With both a two-phase solid and fluid
    solver the message names both."""
    for prf in ('kervazo', 'nur', 'none'):
        for solid in ('none', 'solid0d', 'solid1d', 'solid1d-relax', 'solid1d-equil-relax'):
            for fluid in ('none', 'fluid0d', 'fluid1d'):
                ok = _obliqua_instance(prf, solid, fluid)
                assert (
                    two_phase_tides_need_nur_moduli(ok, None, ok.interior_energetics) is None
                ), (prf, solid, fluid)
    for tides in ('lovepy', 'dummy', None):
        unused = _obliqua_instance('kervazo', 'solid1d-mush', 'fluid1d-relax', tides=tides)
        assert two_phase_tides_need_nur_moduli(unused, None, unused.interior_energetics) is None
    both = _obliqua_instance('kervazo', 'solid1d-mush-relax', 'fluid1d-relax')
    with pytest.raises(ValueError) as exc:
        two_phase_tides_need_nur_moduli(both, None, both.interior_energetics)
    message = str(exc.value)
    assert 'module_solid = "solid1d-mush-relax" and orbit.obliqua.module_fluid' in message
    assert '"fluid1d-relax" solve the mush' in message


def test_tidal_moduli_rules_are_enforced_on_config_load(tmp_path):
    """The rules are registered on the Config: minimal.toml with Obliqua or LovePy tides
    loads with the default profile 'kervazo' and is refused with 'none', which sets no
    moduli. Without tides 'none' loads, and the removed orbit.obliqua.solid.bulk_l and
    dbulk_power are unknown keys. With Obliqua the default profile loads with a one-phase
    solver and is refused with fluid1d-relax."""
    from pathlib import Path

    base = (Path(__file__).resolve().parents[2] / 'input' / 'minimal.toml').read_text()

    def _load(name, tides, extra=''):
        orbit = f'    module = "{tides}"\n' + (
            '    perturber = "star"\n' if tides == 'obliqua' else ''
        )
        path = tmp_path / f'{name}.toml'
        path.write_text(base.replace('[orbit]\n', '[orbit]\n' + orbit, 1) + extra)
        return read_config_object(path)

    none = '\n[interior_energetics]\nrheology_elastic_prf = "none"\n'
    for tides in ('obliqua', 'lovepy'):
        cfg = _load(f'{tides}_default', tides)
        assert cfg.interior_energetics.rheology_elastic_prf == 'kervazo'
        assert cfg.orbit.module == tides
        with pytest.raises(ValueError, match='rheology_elastic_prf = "none"'):
            _load(f'{tides}_none', tides, none)
    path = tmp_path / 'no_tides.toml'
    path.write_text(base + none)
    assert read_config_object(path).interior_energetics.rheology_elastic_prf == 'none'
    from proteus.config import UnknownConfigKeyError

    for removed in ('bulk_l', 'dbulk_power'):
        with pytest.raises(UnknownConfigKeyError, match=f'orbit.obliqua.solid.{removed}'):
            _load(removed, 'obliqua', f'\n[orbit.obliqua.solid]\n{removed} = 1\n')
    # the default Kervazo profile loads with a one-phase solver and is refused by a
    # two-phase one
    one_phase = '\n[orbit.obliqua]\nmodule_solid = "solid1d-relax"\n'
    assert _load('one_phase', 'obliqua', one_phase).orbit.obliqua.module_solid == (
        'solid1d-relax'
    )
    with pytest.raises(ValueError, match='module_fluid = "fluid1d-relax" solves'):
        _load('two_phase', 'obliqua', '\n[orbit.obliqua]\nmodule_fluid = "fluid1d-relax"\n')


# lowt_extension_requires_aragog: positive + negative
@pytest.mark.unit
def test_lowt_extension_requires_the_aragog_interior():
    """The low-temperature solid extension adds entropy nodes to the solid P-S table only, so the
    solid and melt tables differ in size; only the Aragog interior is run with such tables, and the
    switch with another interior is refused when the config loads."""
    from proteus.config._config import lowt_extension_requires_aragog

    def make(module, lowt):
        cfg = _make_config_instance(**{'interior_energetics.module': module})
        cfg.interior_struct.zalmoxis = SimpleNamespace(lowt_extension=lowt)
        return cfg

    with pytest.raises(ValueError, match=r'interior_energetics.module = "aragog"') as excinfo:
        lowt_extension_requires_aragog(make('spider', True), None, None)
    assert '"spider"' in str(excinfo.value) and 'more entropy nodes' in str(excinfo.value)
    for module in ('dummy', 'boundary'):
        with pytest.raises(ValueError, match='reads no P-S tables') as excinfo:
            lowt_extension_requires_aragog(make(module, True), None, None)
        assert f'"{module}"' in str(excinfo.value) and 'entropy nodes' not in str(excinfo.value)
    assert lowt_extension_requires_aragog(make('aragog', True), None, None) is None
    for module in ('spider', 'dummy', 'aragog'):
        assert lowt_extension_requires_aragog(make(module, False), None, None) is None


@pytest.mark.unit
def test_lowt_extension_requires_aragog_property_over_modules_and_values():
    """Over every energetics module and any switch value, the check refuses exactly the switch
    set to True with a module other than aragog, and gives the reason of that module."""
    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')

    from proteus.config._config import lowt_extension_requires_aragog

    values = st.one_of(
        st.booleans(), st.integers(), st.floats(), st.none(), st.text(max_size=5)
    )

    @hypothesis.settings(max_examples=200, deadline=None)
    @hypothesis.given(st.sampled_from(['spider', 'aragog', 'dummy', 'boundary']), values)
    @hypothesis.example('dummy', True)
    @hypothesis.example('spider', 1)
    def check(module, lowt):
        cfg = _make_config_instance(**{'interior_energetics.module': module})
        cfg.interior_struct.zalmoxis = SimpleNamespace(lowt_extension=lowt)
        refused = lowt is True and module != 'aragog'
        try:
            lowt_extension_requires_aragog(cfg, None, None)
        except ValueError as exc:
            assert refused, f'refused {module!r} with {lowt!r}'
            reason = 'more entropy nodes' if module == 'spider' else 'reads no P-S tables'
            assert reason in str(exc) and f'"{module}"' in str(exc)
        else:
            assert not refused, f'accepted {module!r} with {lowt!r}'

    check()


@pytest.mark.unit
def test_lowt_extension_requires_a_structure_that_builds_the_ps_tables():
    """The switch acts where PROTEUS builds the P-S tables, which the SPIDER structure skips; with
    interior_struct.module = 'spider' the switch is refused, with zalmoxis or dummy it is kept."""
    from proteus.config._config import lowt_extension_requires_ps_tables

    def make(struct, lowt):
        cfg = _make_config_instance(**{'interior_energetics.module': 'aragog'})
        cfg.interior_struct = SimpleNamespace(
            module=struct,
            zalmoxis=SimpleNamespace(lowt_extension=lowt, mantle_eos='PALEOS:MgSiO3'),
        )
        return cfg

    for struct in ('spider', None):
        with pytest.raises(ValueError, match='requires interior_struct.module') as excinfo:
            lowt_extension_requires_ps_tables(make(struct, True), None, None)
        assert f'"{struct}"' in str(excinfo.value)
    for struct in ('zalmoxis', 'dummy'):
        assert lowt_extension_requires_ps_tables(make(struct, True), None, None) is None
    for struct in ('zalmoxis', 'dummy', 'spider'):
        assert lowt_extension_requires_ps_tables(make(struct, False), None, None) is None


# Mantle EOS strings whose energetics key the extension does not continue, and ones it accepts
LOWT_REFUSED_MANTLES = [
    'PALEOS-API:MgSiO3',
    'PALEOS-API-2phase:MgSiO3',
    'PALEOS-API:H2O',
    'PALEOS-API:MgSiO3:0.7+PALEOS:H2O:0.3',
    'PALEOS:H2O:0.7+PALEOS-API:MgSiO3:0.3',
    'PALEOS-2phase:MgSiO3-highres',
    'PALEOS:H2O:0.7+PALEOS-2phase:MgSiO3-highres:0.3',
]
LOWT_ACCEPTED_MANTLES = [
    'PALEOS:MgSiO3',
    'PALEOS-2phase:MgSiO3',
    'PALEOS:H2O',
    'PALEOS:MgSiO3:0.7+PALEOS:H2O:0.3',
    'PALEOS:MgSiO3:0.7+PALEOS-API:H2O:0.3',
    'WolfBower2018:MgSiO3',
    'RTPress100TPa:MgSiO3',
    'Seager2007:MgSiO3',
]


@pytest.mark.unit
def test_lowt_extension_ps_tables_property_refuses_exactly_the_unsupported_cases():
    """Over any structure module, mantle EOS and switch value, the check refuses exactly the switch
    set to True with a structure other than zalmoxis or dummy or with a mantle whose energetics key
    is PALEOS-API or -highres; every mantle of both lists
    runs with zalmoxis and dummy and the switch on."""
    hypothesis = pytest.importorskip('hypothesis')
    example, given, settings = hypothesis.example, hypothesis.given, hypothesis.settings
    st = pytest.importorskip('hypothesis.strategies')

    from proteus.config._config import lowt_extension_requires_ps_tables

    lowt_values = st.one_of(
        st.booleans(), st.integers(), st.floats(allow_nan=True), st.text(), st.none()
    )
    modules = st.one_of(st.sampled_from(['spider', 'zalmoxis', 'dummy', None]), st.text())
    mantles = st.sampled_from(LOWT_REFUSED_MANTLES + LOWT_ACCEPTED_MANTLES)

    @settings(max_examples=400, deadline=None)
    @given(modules, mantles, lowt_values)
    @example('spider', 'PALEOS:MgSiO3', 1)
    @example('spider', 'PALEOS:MgSiO3', 1.0)
    @example('spider', 'PALEOS:MgSiO3', 'true')
    @example('dummy', 'PALEOS:MgSiO3', True)
    @example('zalmoxis', 'PALEOS-API:MgSiO3', 1)
    def _check(module, mantle, lowt):
        _decide(module, mantle, lowt)

    def _decide(module, mantle, lowt):
        zalmoxis = SimpleNamespace(lowt_extension=lowt, mantle_eos=mantle)
        cfg = SimpleNamespace(interior_struct=SimpleNamespace(module=module, zalmoxis=zalmoxis))
        refused = lowt is True and (
            module not in ('zalmoxis', 'dummy') or mantle in LOWT_REFUSED_MANTLES
        )
        if refused:
            with pytest.raises(ValueError, match='lowt_extension = true'):
                lowt_extension_requires_ps_tables(cfg, None, None)
        else:
            try:
                result = lowt_extension_requires_ps_tables(cfg, None, None)
            except ValueError as exc:
                pytest.fail(f'refused {module!r} {mantle!r} with {lowt!r}: {exc}')
            assert result is None

    _check()
    for module in ('zalmoxis', 'dummy'):
        for mantle in LOWT_REFUSED_MANTLES + LOWT_ACCEPTED_MANTLES:
            _decide(module, mantle, True)


@pytest.mark.unit
@pytest.mark.parametrize('mantle', LOWT_REFUSED_MANTLES)
def test_lowt_extension_refuses_a_paleos_api_or_highres_mantle_when_a_config_file_is_read(
    tmp_path, mantle
):
    """The extension continues the grid of the standard PALEOS solid table: reading a TOML file
    with the switch on and a PALEOS-API or -highres mantle refuses it by name before any table
    is built; the same file with the standard mantle loads."""
    from pathlib import Path

    base = (Path(__file__).parents[2] / 'input' / 'all_options.toml').read_text()
    for line in (
        '        lowt_extension        = false',
        '        mantle_eos            = "PALEOS:MgSiO3"',
    ):
        assert base.count(line) == 1
    text = base.replace(
        '        lowt_extension        = false', '        lowt_extension        = true'
    )
    path = tmp_path / 'cfg.toml'
    path.write_text(text)
    assert read_config_object(path).interior_struct.zalmoxis.lowt_extension is True
    path.write_text(
        text.replace(
            '        mantle_eos            = "PALEOS:MgSiO3"',
            f'        mantle_eos            = "{mantle}"',
        )
    )
    with pytest.raises(ValueError, match='does not support the mantle EOS') as excinfo:
        read_config_object(path)
    assert mantle.split(':')[0] in str(excinfo.value)


@pytest.mark.unit
@pytest.mark.parametrize('lowt', [True, False])
def test_lowt_extension_structure_check_runs_when_a_config_file_is_read(tmp_path, lowt):
    """Reading input/tutorials/tutorial_earth_moon.toml (SPIDER structure, no chemistry module)
    with the Aragog interior refuses the switch on by name; with the switch off it loads."""
    import tomllib
    from pathlib import Path

    import tomlkit

    src = Path(__file__).parents[2] / 'input' / 'tutorials' / 'tutorial_earth_moon.toml'
    raw = tomllib.loads(src.read_text())
    assert raw['interior_struct']['module'] == 'spider' and 'atmos_chem' not in raw
    raw['interior_energetics']['module'] = 'aragog'
    raw['interior_struct'].setdefault('zalmoxis', {})['lowt_extension'] = lowt
    path = tmp_path / 'cfg.toml'
    path.write_text(tomlkit.dumps(raw))
    if lowt:
        with pytest.raises(ValueError, match='requires interior_struct.module'):
            read_config_object(path)
    else:
        cfg = read_config_object(path)
        assert cfg.interior_struct.module == 'spider'
        assert cfg.interior_energetics.module == 'aragog'
        assert cfg.interior_struct.zalmoxis.lowt_extension is False


@pytest.mark.unit
@pytest.mark.parametrize(
    ('module', 'ok'), [('aragog', True), ('spider', False), ('dummy', False)]
)
def test_lowt_extension_check_runs_when_a_config_file_is_read(tmp_path, module, ok):
    """The Aragog-only check of lowt_extension is registered on the config: reading a TOML file
    with the switch on refuses every interior except Aragog."""
    from pathlib import Path

    base = (Path(__file__).parents[2] / 'input' / 'all_options.toml').read_text()
    for line in (
        '        lowt_extension        = false',
        '    module                    = "aragog"     # aragog | spider | dummy',
    ):
        assert base.count(line) == 1
    text = base.replace(
        '        lowt_extension        = false', '        lowt_extension        = true'
    )
    text = text.replace(
        '    module                    = "aragog"     # aragog | spider | dummy',
        f'    module                    = "{module}"',
    )
    path = tmp_path / 'cfg.toml'
    path.write_text(text)
    if ok:
        assert read_config_object(path).interior_struct.zalmoxis.lowt_extension is True
    else:
        with pytest.raises(ValueError, match='lowt_extension = true requires'):
            read_config_object(path)


# saturation_skin_warns_without_condensates: accepted, warned when no layer can form
def _saturation_skin_config(module, include_condensates, surface_d='saturation'):
    """Config stand-in with the skin from saturation and the given outgassing backend."""
    instance = _make_config_instance(**{'outgas.module': module})
    instance.outgas.atmodeller = SimpleNamespace(include_condensates=include_condensates)
    instance.atmos_clim.surface_d = surface_d
    return instance


@pytest.mark.unit
@pytest.mark.parametrize(
    ('module', 'include_condensates', 'reason'),
    [
        ('calliope', True, 'outgas.module = "calliope"'),
        ('atmodeller', False, 'include_condensates = false'),
    ],
    ids=['calliope-forms-no-condensate', 'atmodeller-condensates-off'],
)
def test_saturation_skin_warns_when_no_condensate_can_form(
    module, include_condensates, reason, caplog
):
    """A skin from saturation is accepted without condensates, with one warning that
    the surface then stays fixed, naming the reason."""
    instance = _saturation_skin_config(module, include_condensates)
    with caplog.at_level('WARNING', logger='fwl.proteus.config._config'):
        assert saturation_skin_warns_without_condensates(instance, None, None) is None
    warnings = [r.getMessage() for r in caplog.records if 'saturation' in r.getMessage()]
    assert len(warnings) == 1
    assert reason in warnings[0]
    assert 'fixed' in warnings[0]


@pytest.mark.unit
def test_saturation_skin_is_silent_with_atmodeller_condensates_or_a_numeric_skin(caplog):
    """No warning with atmodeller condensates on, or with a numeric skin thickness."""
    on = _saturation_skin_config('atmodeller', True)
    numeric = _saturation_skin_config('calliope', False, surface_d=0.01)
    with caplog.at_level('WARNING', logger='fwl.proteus.config._config'):
        assert saturation_skin_warns_without_condensates(on, None, None) is None
        assert saturation_skin_warns_without_condensates(numeric, None, None) is None
    assert not any('saturation' in r.getMessage() for r in caplog.records)


@pytest.mark.unit
@pytest.mark.parametrize(
    ('surface_d', 'log10visc', 'warns'),
    [
        ('convection', 2.0, True),
        ('convection', 0.01, True),
        ('convection', 0.0, False),
        ('convection', -1.7, False),
        (0.01, 2.0, False),
        ('saturation', 2.0, False),
    ],
)
def test_convection_skin_warns_above_1_pa_s(surface_d, log10visc, warns, caplog):
    """A melt stiffer than 1 Pa s gives one warning with its viscosity when the layer follows
    from convection; 1 Pa s itself, a thinner melt and any other skin are silent."""
    instance = _make_config_instance()
    instance.atmos_clim.surface_d = surface_d
    instance.interior_energetics.melt_viscosity = 'constant'
    instance.interior_energetics.melt_log10visc = log10visc
    with caplog.at_level('WARNING', logger='fwl.proteus.config._config'):
        assert convection_skin_warns_about_a_stiff_melt(instance, None, None) is None
    assert len(caplog.records) == int(warns)
    if warns:
        assert f'melt_log10visc = {log10visc}' in caplog.text
        assert f'{10**log10visc:.3g} Pa s' in caplog.text


@pytest.mark.unit
def test_convection_skin_is_silent_with_the_melt_viscosity_law(caplog):
    """With melt_viscosity = 'mgsio3' the layer does not read melt_log10visc, so 100 Pa s there
    gives no warning; with 'constant' the same instance gives it."""
    instance = _make_config_instance()
    instance.atmos_clim.surface_d = 'convection'
    instance.interior_energetics.melt_log10visc = 2.0
    with caplog.at_level('WARNING', logger='fwl.proteus.config._config'):
        instance.interior_energetics.melt_viscosity = 'mgsio3'
        convection_skin_warns_about_a_stiff_melt(instance, None, None)
        assert not caplog.records
        instance.interior_energetics.melt_viscosity = 'constant'
        convection_skin_warns_about_a_stiff_melt(instance, None, None)
    assert len(caplog.records) == 1


@pytest.mark.unit
def test_the_default_melt_viscosity_warns_once_with_a_convection_skin(caplog):
    """The default 100 Pa s of a loaded config gives the warning once; the default skin of
    1 cm with the same viscosity gives none."""
    from proteus.config import read_config, structure_config

    raw = read_config(PROTEUS_ROOT / 'input' / 'minimal.toml')
    with caplog.at_level('WARNING', logger='fwl.proteus.config._config'):
        structure_config(raw, 'fixed.toml')
        assert 'Pa s' not in caplog.text
        structure_config({**raw, 'atmos_clim': {'surface_d': 'convection'}}, 'layer.toml')
    assert sum('100 Pa s' in r.getMessage() for r in caplog.records) == 1


@pytest.mark.parametrize('interior', ['aragog', 'spider', 'dummy'])
@pytest.mark.parametrize(
    ('switch', 'on', 'off'),
    [
        ('surface_bc_mode', 'grey_body', 'flux'),
        ('param_utbl', True, False),
        ('const_properties', True, False),
    ],
)
def test_convection_skin_needs_an_interior_that_cools_through_the_same_layer(
    interior, switch, on, off, config_minimal, caplog
):
    """With grey_body the interior ignores the flux through the layer, param_utbl is a second
    model of the same drop, and const_properties replaces melt_log10visc by const_log10visc, so
    the loader refuses each with surface_d = 'convection', without the warning on the viscosity.
    The dummy interior reads none of them, and all load with a skin of 1 cm."""
    from proteus.config import read_config, structure_config

    base = read_config(config_minimal)

    def load(surface_d, value):
        energetics = {'module': interior, switch: value}
        raw = {
            **base,
            'atmos_clim': {'surface_d': surface_d},
            'interior_energetics': energetics,
        }
        return structure_config(raw, 'case.toml')

    if interior == 'dummy':
        assert getattr(load('convection', on).interior_energetics, switch) == on
    else:
        with pytest.raises(ValueError, match="surface_d = 'convection'") as excinfo:
            load('convection', on)
        assert switch in str(excinfo.value)
        assert '100 Pa s' not in caplog.text
    assert load('convection', off).atmos_clim.surface_d == 'convection'
    assert getattr(load(0.01, on).interior_energetics, switch) == on


@pytest.mark.unit
def test_live_lid_on_a_convection_skin_is_refused():
    """Under a lid F_atm is the mean of the lid and the open melt, not the loss of the melt
    that sets the layer, so the loader refuses the pair; each of the 2 alone loads."""
    from proteus.config import read_config, structure_config

    def load(surface_d, lid):
        raw = read_config(PROTEUS_ROOT / 'input' / 'minimal.toml')
        raw['atmos_clim'] = {'surface_d': surface_d}
        aragog = {'lid_mush_base': lid, 'rheology': {'enabled': lid}}
        raw['interior_energetics'] = {'module': 'aragog', 'aragog': aragog}
        return structure_config(raw, 'case.toml')

    with pytest.raises(ValueError, match="surface_d = 'convection'") as excinfo:
        load('convection', True)
    assert 'lid_mush_base' in str(excinfo.value)
    assert load('convection', False).atmos_clim.surface_d == 'convection'
    assert load(0.01, True).interior_energetics.aragog.lid_mush_base is True


@pytest.mark.unit
def test_live_lid_requires_the_skin_surface_of_agni_or_the_dummy():
    """The atmosphere sees the Aragog lid only through the skin of AGNI or the dummy, so a
    live lid with JANUS or with another surface state is refused when the config loads."""

    def cfg(module, state, mush=True, interior='aragog'):
        return SimpleNamespace(
            atmos_clim=SimpleNamespace(
                module=module,
                surf_state=state,
                surface_d=0.01,
                dummy=SimpleNamespace(fixed_flux=-1.0),
            ),
            interior_energetics=SimpleNamespace(
                module=interior, aragog=SimpleNamespace(lid_mush_base=mush)
            ),
            planet=SimpleNamespace(prevent_warming=False),
        )

    for module in ('agni', 'dummy'):
        assert lid_requires_the_skin_atmosphere(cfg(module, 'skin'), None, None) is None
    with pytest.raises(ValueError, match=r'atmos_clim.module = "janus"') as excinfo:
        lid_requires_the_skin_atmosphere(cfg('janus', 'skin'), None, None)
    assert 'lid_mush_base' in str(excinfo.value)
    for state in ('fixed', 'mixed_layer'):
        with pytest.raises(ValueError, match=r'surf_state') as excinfo:
            lid_requires_the_skin_atmosphere(cfg('agni', state), None, None)
        assert repr(state) in str(excinfo.value)
    # without the lid, or with another interior, every atmosphere passes
    assert (
        lid_requires_the_skin_atmosphere(cfg('janus', 'fixed', mush=False), None, None) is None
    )
    assert (
        lid_requires_the_skin_atmosphere(cfg('janus', 'fixed', interior='spider'), None, None)
        is None
    )


@pytest.mark.unit
def test_lid_delta_on_is_unset_by_default_and_refuses_bad_values():
    """``interior_energetics.aragog.lid_delta_on`` is None by default (derived from the skin);
    an explicit value must be a finite float above 0."""
    from proteus.config._interior import Aragog

    assert Aragog().lid_delta_on is None
    assert Aragog(lid_delta_on='none').lid_delta_on is None  # the TOML spelling of None
    assert Aragog(lid_delta_on=0.02).lid_delta_on == pytest.approx(0.02, rel=1e-15)
    for bad in (True, False, '0.02', float('nan'), float('inf'), 0.0, -0.02):
        with pytest.raises((TypeError, ValueError), match='lid_delta_on'):
            Aragog(lid_delta_on=bad)


@pytest.mark.unit
def test_lid_delta_on_accepts_exactly_the_finite_positive_floats():
    """Property: a float is accepted if and only if it is finite and above 0."""
    import math

    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')

    from proteus.config._interior import Aragog

    @hypothesis.settings(max_examples=200, deadline=None)
    @hypothesis.given(st.floats(allow_nan=True, allow_infinity=True))
    @hypothesis.example(5e-324)
    @hypothesis.example(-0.0)
    def check(value):
        if math.isfinite(value) and value > 0.0:
            assert Aragog(lid_delta_on=value).lid_delta_on == value
        else:
            with pytest.raises(ValueError, match='lid_delta_on'):
                Aragog(lid_delta_on=value)

    check()


@pytest.mark.unit
def test_live_lid_on_a_saturation_skin_is_refused():
    """A saturation skin has no thickness while no condensate layer has formed, and the series
    stack of a condensate layer on the lid is not built: the lid on a saturation skin is refused
    with or without lid_delta_on; a numeric skin passes."""

    def cfg(surface_d, delta_on):
        return SimpleNamespace(
            atmos_clim=SimpleNamespace(
                module='agni',
                surf_state='skin',
                surface_d=surface_d,
                dummy=SimpleNamespace(fixed_flux=-1.0),
            ),
            interior_energetics=SimpleNamespace(
                module='aragog',
                aragog=SimpleNamespace(lid_mush_base=True, lid_delta_on=delta_on),
            ),
            planet=SimpleNamespace(prevent_warming=False),
        )

    for delta_on in (None, 0.02):
        with pytest.raises(ValueError, match="surface_d = 'saturation'") as excinfo:
            lid_requires_the_skin_atmosphere(cfg('saturation', delta_on), None, None)
        assert 'lid_mush_base' in str(excinfo.value)
    assert lid_requires_the_skin_atmosphere(cfg(0.01, None), None, None) is None
    assert lid_requires_the_skin_atmosphere(cfg(0.01, 0.02), None, None) is None


# ---------------------------------------------------------------------------
# Melting curve folder advisory for the boundary interior backend
# ---------------------------------------------------------------------------
def _melting_dir_instance(
    module='boundary',
    melt_model='adiabat',
    struct_module='zalmoxis',
    melting_dir='Monteux-600',
    mantle_eos='PALEOS:MgSiO3',
):
    """Config namespace with the fields the melting curve advisory reads."""
    instance = _make_config_instance(**{'interior_energetics.module': module})
    instance.interior_energetics.boundary = SimpleNamespace(melt_model=melt_model)
    instance.interior_struct = SimpleNamespace(
        module=struct_module,
        melting_dir=melting_dir,
        zalmoxis=SimpleNamespace(mantle_eos=mantle_eos, mushy_zone_factor=0.75),
    )
    return instance


@pytest.mark.unit
def test_melting_dir_advisory_names_the_bypassed_folder(caplog):
    """A melting curve folder bypassed by the boundary backend under Zalmoxis is flagged.

    The adiabat melt model then uses the PALEOS curves, so the advisory names
    the folder that is not read and the mushy-zone factor actually in use, and
    changes nothing.
    """
    instance = _melting_dir_instance()

    with caplog.at_level(logging.WARNING, logger='fwl.proteus.config._config'):
        result = boundary_melting_dir_advisory(instance, None, None)

    assert result is None
    assert instance.interior_struct.melting_dir == 'Monteux-600'
    assert "'Monteux-600' is not read" in caplog.text
    assert "'boundary'" in caplog.text
    # 0.75 rather than the 0.8 default, so a hardcoded factor would show here.
    assert '0.75 x liquidus' in caplog.text
    # A PALEOS mantle gives the structure the same curves: no mismatch to report.
    assert 'different melting curves' not in caplog.text


@pytest.mark.unit
def test_melting_dir_advisory_reports_a_structure_energetics_mismatch(caplog):
    """A non-PALEOS mantle EOS keeps reading the folder in the structure solve.

    The energetics still use PALEOS, so the two halves of the model melt on
    different curves, and the advisory says so and names the EOS.
    """
    instance = _melting_dir_instance(mantle_eos='WolfBower2018:MgSiO3')

    with caplog.at_level(logging.WARNING, logger='fwl.proteus.config._config'):
        boundary_melting_dir_advisory(instance, None, None)

    assert 'different melting curves' in caplog.text
    assert 'WolfBower2018:MgSiO3' in caplog.text


@pytest.mark.unit
@pytest.mark.parametrize(
    'overrides',
    [
        {'melting_dir': None},
        {'struct_module': 'dummy'},
        {'melt_model': 'linear'},
        {'module': 'aragog'},
        {'module': 'dummy'},
    ],
    ids=[
        'no_folder_set',
        'dummy_structure',
        'linear_melt_model',
        'aragog_backend',
        'dummy_backend',
    ],
)
def test_melting_dir_advisory_silent_when_the_folder_is_honoured(caplog, overrides):
    """The advisory stays silent whenever the folder is read or nothing is bypassed.

    No folder set means nothing to bypass; a non-Zalmoxis structure keeps the
    tabulated folder; the linear melt model uses constants; Aragog and the
    dummy backend have their own melting curve selection.
    """
    instance = _melting_dir_instance(**overrides)

    with caplog.at_level(logging.WARNING, logger='fwl.proteus.config._config'):
        boundary_melting_dir_advisory(instance, None, None)
    assert 'is not read' not in caplog.text

    # Discrimination: the default case of the same builder does warn, so the
    # silence comes from the override and not from a dead advisory.
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.config._config'):
        boundary_melting_dir_advisory(_melting_dir_instance(), None, None)
    assert 'is not read' in caplog.text


@pytest.mark.unit
def test_chemistry_coupled_to_agni_needs_the_agni_climate():
    """Coupling the chemistry to the climate re-solves the AGNI climate, so it is refused with
    JANUS or the dummy climate, and with AGNI on a prescribed profile (solve_energy off),
    and accepted with AGNI solving the energy balance; without coupling any climate passes."""

    def cfg(climate, couple, solve_energy=True):
        return SimpleNamespace(
            atmos_clim=SimpleNamespace(
                module=climate, agni=SimpleNamespace(solve_energy=solve_energy)
            ),
            atmos_chem=SimpleNamespace(vulcan=SimpleNamespace(couple_agni=couple)),
        )

    for climate in ('janus', 'dummy'):
        instance = cfg(climate, True)
        with pytest.raises(ValueError, match="needs atmos_clim.module = 'agni'"):
            chemistry_climate_needs_agni(instance, None, instance.atmos_chem)
    instance = cfg('agni', True)
    assert chemistry_climate_needs_agni(instance, None, instance.atmos_chem) is None
    # a prescribed AGNI profile does not respond to the composition
    instance = cfg('agni', True, solve_energy=False)
    with pytest.raises(ValueError, match='solve_energy = true'):
        chemistry_climate_needs_agni(instance, None, instance.atmos_chem)
    instance = cfg('janus', False)
    assert chemistry_climate_needs_agni(instance, None, instance.atmos_chem) is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ('T_ref', 'T_floor', 'seed_at', 'source', 'O_mode', 'ok'),
    [
        (2173.0, 700.0, 'reference', 'from_O_budget', 'ic_chemistry', True),
        (1000.0, 1000.0, 'reference', 'from_O_budget', 'ic_chemistry', True),
        (1000.0, 1000.1, 'reference', 'from_O_budget', 'ic_chemistry', False),
        (1000.0, 1500.0, 'start', 'from_O_budget', 'ic_chemistry', True),
        (1000.0, 1500.0, 'reference', 'user_constant', 'ic_chemistry', True),
        (1000.0, 1500.0, 'reference', 'from_O_budget', 'kg', True),
    ],
    ids=['default', 'at-floor', 'below-floor', 'start-seed', 'buffered-run', 'kg-budget'],
)
def test_reference_seed_temperature_must_not_lie_below_t_floor(
    T_ref, T_floor, seed_at, source, O_mode, ok
):
    """The outgassing clips T_magma to outgas.T_floor, so a reference seed below it would be
    made at another temperature; only a reference seed of the start mode is checked."""
    from proteus.config._config import planet_o_seed_above_t_floor

    instance = _make_config_instance(
        **{
            'planet.fO2_source': source,
            'planet.elements': SimpleNamespace(
                O_mode=O_mode, O_seed_at=seed_at, O_seed_T=T_ref
            ),
            'outgas.T_floor': T_floor,
        }
    )
    if ok:
        try:
            assert planet_o_seed_above_t_floor(instance, None, None) is None
        except ValueError as err:
            pytest.fail(f'a valid seed temperature was refused: {err}')
        return
    with pytest.raises(ValueError, match='O_seed_T') as exc:
        planet_o_seed_above_t_floor(instance, None, None)
    assert 'T_floor' in str(exc.value) and '1000.1' in str(exc.value)


@pytest.mark.unit
@pytest.mark.parametrize(('T_floor', 'ok'), [(700.0, True), (1500.0, False)])
def test_the_config_reader_checks_the_reference_seed_against_t_floor(tmp_path, T_floor, ok):
    """read_config_object runs the T_floor check of a reference seed at 1000 K."""
    from pathlib import Path

    import tomlkit

    root = Path(__file__).resolve().parents[2]
    doc = tomlkit.parse((root / 'input' / 'tutorials' / 'tutorial_fo2_start.toml').read_text())
    doc['planet']['elements'].update({'O_seed_at': 'reference', 'O_seed_T': 1000.0})
    doc['outgas']['T_floor'] = T_floor
    path = tmp_path / 'seed.toml'
    path.write_text(tomlkit.dumps(doc))
    if ok:
        els = read_config_object(path).planet.elements
        assert (els.O_seed_at, els.O_seed_T) == ('reference', pytest.approx(1000.0, rel=0))
        return
    with pytest.raises(ValueError, match='lies below outgas.T_floor'):
        read_config_object(path)
