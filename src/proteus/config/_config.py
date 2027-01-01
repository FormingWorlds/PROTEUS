from __future__ import annotations

import logging
import math
import os
from functools import reduce
from operator import attrgetter

import tomlkit
from attrs import asdict, define, field

from ._accretion import Accretion
from ._atmos_chem import AtmosChem
from ._atmos_clim import AtmosClim
from ._converters import dict_replace_none
from ._escape import Escape
from ._interior import _STEP_CAP_FIELDS, Interior
from ._observe import Observe
from ._orbit import Orbit
from ._outgas import Outgas
from ._params import Params
from ._planet import Planet
from ._star import Star
from ._struct import Struct

log = logging.getLogger('fwl.' + __name__)


def spada_zephyrus(instance, attribute, value):
    """ZEPHYRUS escape wants the MORS star module with the Spada evolution tracks.

    Energy-limited escape needs the XUV flux those tracks provide, so the "el"
    scheme requires them. The dispatcher stays meaningful without XUV (boil-off
    and Jeans escape do not need it), so it only warns.
    """
    if (instance.escape.module == 'zephyrus') and not (
        (instance.star.module == 'mors') and (instance.star.mors.tracks == 'spada')
    ):
        if instance.escape.uses_dispatcher:
            log.warning(
                'ZEPHYRUS without MORS and the Spada tracks: the XUV-driven escape '
                'branches see the XUV flux of the configured star model.'
            )
            return
        raise ValueError('ZEPHYRUS must be used with MORS and the Spada evolution tracks')


def instmethod_dummy(instance, attribute, value):
    """Instellation method 'inst' is only available with the dummy star module."""
    if (instance.orbit.instellation_method == 'inst') and not (instance.star.module == 'dummy'):
        raise ValueError("Instellation method can only be 'inst' when star.module=dummy ")


def instmethod_evolve(instance, attribute, value):
    """Orbital evolution cannot be combined with instellation method 'inst'.

    'inst' derives the semi-major axis from the flux, while every star-planet
    model, a prescribed track included, starts from orbit.semimajoraxis.
    """
    if (instance.orbit.instellation_method == 'inst') and (
        instance.orbit.star_planet_model is not None
    ):
        raise ValueError(
            "Planet orbital evolution not supported for `instellation_method='inst'`: "
            f'orbit.star_planet_model = {instance.orbit.star_planet_model!r} starts from '
            "orbit.semimajoraxis, so set instellation_method = 'distance'"
        )


def satellite_evolve(instance, attribute, value):
    """Star-planet orbital evolution and the planet-satellite model are mutually exclusive."""
    if (
        instance.orbit.star_planet_model is not None
        and instance.orbit.planet_satellite_model is not None
    ):
        raise ValueError(
            'Planet orbital evolution cannot be used simultaneously with a satellite'
        )


def tides_enabled_orbit(instance, attribute, value):
    """Interior tidal heating requires an tides module to be enabled."""
    if (instance.interior_energetics.heat_tidal) and (instance.orbit.module is None):
        raise ValueError('Interior tidal heating requires a tides module to be enabled')


def obliqua_requires_perturber(instance, attribute, value):
    """The Obliqua tidal-response module requires an explicit perturber."""
    if instance.orbit.module == 'obliqua' and instance.orbit.perturber is None:
        raise ValueError(
            "orbit.module = 'obliqua' requires orbit.perturber to be explicitly set to "
            "'star' or 'satellite' (it has no default tidal-forcing body to fall back on)"
        )


def spectrum_matches_perturber(instance, attribute, value):
    """The planet's tidal spectrum must be forced by the body whose orbit it evolves.

    The tidal module computes the planet response to ``orbit.perturber`` only:
    sp1d reads the response to the star, ps1d and ps1d_evec the response to
    the satellite.
    """
    orbit = instance.orbit
    if orbit.star_planet_model == 'sp1d':
        needed = 'star'
    elif orbit.planet_satellite_model in ('ps1d', 'ps1d_evec'):
        needed = 'satellite'
    else:
        return
    if orbit.perturber != needed:
        model = orbit.star_planet_model or orbit.planet_satellite_model
        raise ValueError(
            f'orbit model {model!r} requires orbit.perturber = {needed!r}, '
            f'got {orbit.perturber!r}'
        )


def sp0d_obliqua_degree_mismatch(instance, attribute, value):
    """sp0d's closed-form is by definition the n=2 Love number. Obliqua can compute
    arbitrary tidal degree(s), block the mismatch.
    """
    if instance.orbit.module == 'obliqua' and instance.orbit.star_planet_model == 'sp0d':
        if instance.orbit.obliqua.n != [2]:
            raise ValueError(
                "orbit.star_planet_model = 'sp0d' requires orbit.obliqua.n == [2]: "
                'set orbit.obliqua.n = [2] to use sp0d with Obliqua, or use'
                "orbit.star_planet_model = 'sp1d' instead."
            )
        log.warning(
            "orbit.star_planet_model = 'sp0d' with orbit.module = 'obliqua': Imk2 is "
            "the mean of Obliqua's per-mode Im(k2) spectrum collapsed to a single "
            'scalar, which discards the eccentricity-dependent mode weighting sp1d '
            'uses directly. This is an approximation, least accurate at high or '
            "rapidly-changing eccentricity. Prefer orbit.star_planet_model = 'sp1d'"
            ' when using Obliqua.'
        )


def orbit_requires_tides(instance, attribute, value):
    """sp1d, ps1d, and ps1d_evec require at least Lovepy, but ideally the Obliqua
    tidal-response module: all three read the full per-mode spectrum in
    ``tides_o``, which ``dummy`` never populates. ``sp0d`` reads the scalar
    ``Imk2``, and ``ps0d`` the tidal heat flux ``F_tidal`` that the interior computes
    from the heating rates. ``dummy`` provides ``Imk2`` and the heating rates, so these 2
    models also work with it; see "Compatibility between orbit models and tidal
    modules" in docs/Explanations/orbit.md.
    """
    needs_full_spectrum = instance.orbit.star_planet_model == 'sp1d' or (
        instance.orbit.planet_satellite_model in ('ps1d', 'ps1d_evec')
    )
    if needs_full_spectrum and instance.orbit.module not in ('obliqua', 'lovepy'):
        raise ValueError(
            "orbit.star_planet_model = 'sp1d' or orbit.planet_satellite_model = "
            "'ps1d'/'ps1d_evec' requires orbit.module = 'obliqua' or 'lovepy'"
        )


def parameterized_excludes_tides(instance, attribute, value):
    """The parameterized model prescribes the orbit as a closed-form track
    and exchanges no energy with the interior, so no tides module can run
    alongside it; see "Star-planet models" in docs/Explanations/orbit.md.
    """
    if (
        instance.orbit.star_planet_model == 'parameterized'
        and instance.orbit.module is not None
    ):
        raise ValueError(
            "orbit.star_planet_model = 'parameterized' requires orbit.module = 'none' "
            f'(got {instance.orbit.module!r}): a prescribed migration track computes no tides'
        )


def spinless_orbit_keeps_spin_synchronous(instance, attribute, value):
    """sp0d and parameterized evolve no spin, so the planet stays synchronous
    and orbit.axial_period must be unset; see "Star-planet models" in
    docs/Explanations/orbit.md.
    """
    model = instance.orbit.star_planet_model
    if model in ('sp0d', 'parameterized') and instance.orbit.axial_period is not None:
        raise ValueError(
            f'orbit.star_planet_model = {model!r} evolves no spin, so the planet is kept '
            "synchronous with its orbit and requires orbit.axial_period = 'none' "
            f'(got {instance.orbit.axial_period!r})'
        )


def parameterized_high_ecc_inward(instance, attribute, value):
    """The high-eccentricity law circularises at fixed orbital angular momentum,
    which can only shrink the orbit, so its final semi-major axis must not
    exceed the initial one, orbit.semimajoraxis.
    """
    params = instance.orbit.parameterized
    if (
        instance.orbit.star_planet_model == 'parameterized'
        and params.migration == 'high_ecc'
        and params.sma_final is not None
        and params.sma_final > instance.orbit.semimajoraxis
    ):
        raise ValueError(
            'High-eccentricity migration is inward only and requires '
            'orbit.parameterized.sma_final <= orbit.semimajoraxis, got '
            f'semimajoraxis={instance.orbit.semimajoraxis} and sma_final={params.sma_final}'
        )


def parameterized_excludes_accretion(instance, attribute, value):
    """Reject giant impacts with the parameterized star-planet model.

    After the migration epoch the track sets the semi-major axis every step,
    so an impact's new semi-major axis would be lost while its eccentricity
    change persisted; see "Star-planet models" in docs/Explanations/orbit.md.
    """
    if (
        instance.orbit.star_planet_model == 'parameterized'
        and instance.accretion.module is not None
    ):
        raise ValueError(
            "orbit.star_planet_model = 'parameterized' requires accretion.module = 'none' "
            f'(got {instance.accretion.module!r}): the prescribed track overwrites the '
            'semi-major axis an impact sets but keeps its eccentricity change'
        )


CURRENT_CONFIG_VERSION = '3.4'

# Earlier format version -> the settings whose defaults changed in the step after it
_CHANGED_DEFAULTS = {
    '3.0': 'escape.zephyrus.scheme = "el" and atmos_clim.p_top = 1e-6',
    '3.1': 'atmos_clim.spectral_group = "Honeyside" and atmos_clim.spectral_bands = "48"',
    '3.2': 'planet.fO2_source = "user_constant"',
    '3.3': 'atmos_clim.agni.psurf_thresh = 0.1 and outgas.spherical_mass = false and '
    'interior_energetics.aragog.separation_heat = "interval"',
}


def valid_config_version(instance, attribute, value):
    """Refuse a config file written for another format version.

    The migration tool pins the implicit settings for escape, top pressure,
    spectral files, oxygen fugacity, the AGNI pressure limit [bar], the gas mass rule and
    the heat of moving melt.
    AGNI uses the configured gas continuum.
    """
    if value in _CHANGED_DEFAULTS:
        versions = list(_CHANGED_DEFAULTS)
        pins = ' and '.join(_CHANGED_DEFAULTS[v] for v in versions[versions.index(value) :])
        warning = (
            'For AGNI with a spectral file, the gas continuum can change the results of a translated file. '
            if value in ('3.0', '3.1')
            else ''
        )
        raise ValueError(
            f'Config file version "{value}" predates defaults of version '
            f'"{CURRENT_CONFIG_VERSION}". Translate it with '
            f'`python tools/migrate_config_v3.py <file>`, which sets {pins} '
            f'for omitted settings. {warning}'
            'See docs/How-to/config.md, "Format versions".'
        )
    if value != CURRENT_CONFIG_VERSION:
        raise ValueError(
            f'Config file version "{value}" is not compatible with this version of PROTEUS '
            f'(requires config_version = "{CURRENT_CONFIG_VERSION}"). '
            f'Please update your configuration file to match the current format. '
            f'See input/all_options.toml for the full reference.'
        )


def check_module_dependencies(instance, attribute, value):
    """Check that required external packages are importable for the selected modules."""
    import importlib

    checks = {
        'calliope': (
            instance.outgas.module == 'calliope',
            'calliope',
            'outgas.module = "calliope" requires the calliope package. '
            'Install with: bash tools/get_python_module.sh CALLIOPE',
        ),
        'atmodeller': (
            instance.outgas.module == 'atmodeller',
            'atmodeller',
            'outgas.module = "atmodeller" needs the atmodeller package (Apache-2.0 licensed), '
            'which is not installed. bash install.sh sets it up; to add it alone, run '
            'bash tools/get_atmodeller.sh in the PROTEUS folder, or pip install '
            '"fwl-proteus[atmodeller]".',
        ),
        'vulcan': (
            instance.atmos_chem.module == 'vulcan',
            'vulcan',
            'atmos_chem.module = "vulcan" needs the VULCAN package (GPL-3.0 licensed), '
            'which is not installed. bash install.sh sets it up; to add it alone, run '
            'bash tools/get_vulcan.sh in the PROTEUS folder (the fwl-vulcan wheel from PyPI '
            'has no network files).',
        ),
        'boreas': (
            instance.escape.module == 'boreas',
            'boreas',
            'escape.module = "boreas" requires the optional boreas package. '
            'Install it with: bash tools/get_boreas.sh',
        ),
        'morrigan': (
            instance.accretion.module == 'morrigan',
            'morrigan',
            'accretion.module = "morrigan" needs the morrigan package, which is not installed. '
            'bash install.sh sets it up; to add it alone, run bash tools/get_morrigan.sh '
            'in the PROTEUS folder, or pip install "fwl-proteus[morrigan]".',
        ),
    }

    for name, (needed, pkg, msg) in checks.items():
        if needed:
            try:
                importlib.import_module(pkg)
            except ImportError as e:
                raise ImportError(f'{msg}\n  Original error: {e}') from e


# Interiors that cannot carry a giant impact, and the reason each cannot, keyed
# by `interior_energetics.module`. One entry per line so a new interior adds a
# line rather than editing a sentence.
_ACCRETION_INCOMPATIBLE_INTERIORS = {
    'spider': 'SPIDER has no supported re-melt path',
    'boundary': (
        'the boundary interior does not forward its interior state object to '
        'the time-stepper, so the step cannot be shortened to land on a '
        'scheduled impact'
    ),
}


def check_accretion_interior_compatibility(instance, attribute, value):
    """Reject accretion runs on an interior that cannot apply an impact.

    A giant impact re-melts the mantle and has to be applied at the state the
    timeline places it at. An interior that cannot do both is refused here at
    configuration load rather than at the first impact, which can be many hours
    into a run. SPIDER keeps its state in a restart file written by the external
    binary; the boundary interior never forwards its interior state object to the
    time-stepper, so the step cannot be capped to land on the impact and impacts
    would be applied late by an unbounded amount, or several would collapse onto
    the end of one long step. Furthermore, interior_struct.module == 'spider' is
    refused because SPIDER structure solves do not support non-thermal solves
    during giant impacts.
    """
    if instance.accretion.module is None:
        return

    interior = instance.interior_energetics.module
    reason = _ACCRETION_INCOMPATIBLE_INTERIORS.get(interior)
    if reason is not None:
        raise ValueError(
            "accretion.module = '"
            + str(instance.accretion.module)
            + "' cannot run with interior_energetics.module = '"
            + str(interior)
            + "': a giant impact re-melts the mantle and has to be applied where "
            'the timeline places it, but '
            + reason
            + ". Use interior_energetics.module = 'aragog' (or 'dummy' for a test)."
        )

    if instance.interior_struct.module == 'spider':
        raise ValueError(
            f"accretion.module = '{instance.accretion.module}' cannot run with "
            "interior_struct.module = 'spider': SPIDER structure solve does not "
            'support non-thermal solves during giant impacts.'
        )


def check_accretion_remelt_source(instance, attribute, value):
    """Reject accretion.remelt = 'computed' without a module that reports a melt fraction.

    Morrigan reports the melt mass fraction of each merger and a timeline file can
    carry it as a column; the analytical module and no module have none to apply.
    """
    acc = instance.accretion
    if acc.remelt == 'computed' and acc.module not in ('morrigan', 'timeline'):
        raise ValueError(
            "accretion.remelt = 'computed' needs an accretion module that reports a melt "
            "fraction: 'morrigan', or 'timeline' with an f_melt column; got "
            f'accretion.module = {acc.module!r}'
        )


def check_accretion_vapourise_compatibility(instance, attribute, value):
    """Reject accretion runs that also vapourise rock into the atmosphere.

    The two models keep incompatible books on the rock-forming elements. Rock
    vapourisation moves rock mass into the atmosphere without debiting it from
    the interior, which is why those elements are deliberately left out of
    ``M_ele`` and the whole-planet mass. An impact, in contrast, grows the
    planet's rock through the structure solve and conserves the per-element
    volatile budgets across that growth, and it sizes both the atmosphere it
    strips and the volatiles the impactor delivers from those same per-element
    columns. Run together, the vapour column would be stripped and delivered as
    though it were a tracked volatile budget while the mass it stands for is
    accounted nowhere, so the combination is refused at configuration load.
    """
    if instance.accretion.module is not None and instance.outgas.vapourise:
        raise ValueError(
            "accretion.module = '"
            + str(instance.accretion.module)
            + "' cannot run with outgas.vapourise = true: rock vapour adds "
            'rock-forming mass to the atmosphere that the whole-planet mass does '
            'not track, and an impact sizes its atmospheric stripping and volatile '
            'delivery from budgets that do. Disable one of the two.'
        )


def check_accretion_core_stratification_compatibility(instance, attribute, value):
    """Reject accretion runs with a stratified Aragog core_module core.

    An impact refits the core and books the heat of its temperature lift from the
    full-core heat content, while a stratified core evolves only its convecting
    volume, so the booked lift would not be the heat the solver integrates.
    """
    interior = instance.interior_energetics
    if (
        instance.accretion.module is not None
        and interior.module == 'aragog'
        and interior.aragog.core_bc == 'core_module'
        and interior.aragog.core_module.stratification
    ):
        raise ValueError(
            f"accretion.module = '{instance.accretion.module}' cannot run with "
            'interior_energetics.aragog.core_module.stratification = true: the core heat '
            'booked at an impact is the full-core content, while a stratified core evolves '
            'only its convecting volume. Disable one of the two.'
        )


def check_gas_pressure_requirements(instance, attribute, value):
    """Reject mantle pressures that follow the gas without the modules that do it: Zalmoxis
    writes the surface pressure of its solve, and Aragog adds the change to its mesh. Constant
    properties give a temperature that does not depend on the pressure."""
    if instance.interior_struct.zalmoxis.gas_pressure != 'follow':
        return
    modules = (instance.interior_struct.module, instance.interior_energetics.module)
    if modules != ('zalmoxis', 'aragog'):
        raise ValueError(
            "interior_struct.zalmoxis.gas_pressure = 'follow' needs interior_struct.module = "
            f"'zalmoxis' and interior_energetics.module = 'aragog', not '{modules[0]}' and "
            f"'{modules[1]}'."
        )
    if instance.interior_energetics.const_properties:
        raise ValueError(
            "interior_struct.zalmoxis.gas_pressure = 'follow' needs "
            'interior_energetics.const_properties = false: the temperature of the rock follows '
            'the pressure through the entropy tables.'
        )


def check_core_module_requirements(instance, attribute, value):
    """Reject an Aragog core_module core that its structure or solver cannot serve.

    The core profile is fitted to the core mass and the central pressure, which only the
    Zalmoxis structure provides, its CMB flux needs the entropy EOS tables, and Aragog
    refuses the resolved shell of a stratified core on Radau. A stratified core cannot be
    carried across a structure update, because Aragog gives no heat content for a
    stratified budget, so it needs a structure that is solved once: no dynamic update and
    no baseline re-solve after the start. The heat law of the solid iron acts in the
    core module only, so a law without it is refused.
    """
    interior = instance.interior_energetics
    if interior.module != 'aragog' or interior.aragog.core_bc != 'core_module':
        law = interior.aragog.core_module.solid_creep
        if law != 'none':
            raise ValueError(
                f'interior_energetics.aragog.core_module.solid_creep = {law!r} needs '
                "module = 'aragog' with core_bc = 'core_module'; elsewhere it has no effect."
            )
        return
    if instance.interior_struct.module != 'zalmoxis':
        raise ValueError(
            "interior_energetics.aragog.core_bc = 'core_module' needs "
            f"interior_struct.module = 'zalmoxis', not '{instance.interior_struct.module}': "
            'the core profile is fitted to the core mass and the central pressure of the '
            'Zalmoxis structure.'
        )
    if interior.const_properties:
        raise ValueError(
            "interior_energetics.aragog.core_bc = 'core_module' needs "
            'interior_energetics.const_properties = false: the CMB flux of the core model '
            'is computed with the entropy EOS tables, which constant properties do not load.'
        )
    if not interior.aragog.core_module.stratification:
        return
    if interior.aragog.solver_method == 'radau':
        raise ValueError(
            'interior_energetics.aragog.core_module.stratification = true needs '
            "interior_energetics.aragog.solver_method = 'cvode' or 'bdf', not 'radau'."
        )
    if (
        instance.interior_struct.zalmoxis.update_interval > 0
        or instance.planet.temperature_mode != 'liquidus_super'
    ):
        raise ValueError(
            'interior_energetics.aragog.core_module.stratification = true needs a structure '
            'that is solved once: interior_struct.zalmoxis.update_interval = 0 and '
            "planet.temperature_mode = 'liquidus_super'. The core is carried across a "
            'structure update with its heat content, which Aragog does not give for a '
            'stratified core.'
        )


def chemistry_climate_needs_agni(instance, attribute, value):
    """Refuse coupling the chemistry to AGNI unless AGNI solves the climate.

    A prescribed AGNI profile does not respond to the composition, so it cannot be coupled.
    """
    if not value.vulcan.couple_agni:
        return
    if instance.atmos_clim.module != 'agni':
        raise ValueError(
            "atmos_chem.vulcan.couple_agni = true needs atmos_clim.module = 'agni'"
        )
    if not instance.atmos_clim.agni.solve_energy:
        raise ValueError(
            'atmos_chem.vulcan.couple_agni = true needs atmos_clim.agni.solve_energy = true'
        )


def boreas_requires_atmosphere(instance, attribute, value):
    """BOREAS escape requires a radiative atmosphere (not dummy)."""
    if (instance.escape.module == 'boreas') and (instance.atmos_clim.module == 'dummy'):
        raise ValueError(
            'escape.module = "boreas" requires a radiative atmosphere model (agni or janus), '
            'not atmos_clim.module = "dummy". BOREAS needs per-level T/P/composition profiles.'
        )


def trapping_requires_aragog(instance, attribute, value):
    """The front and layer trapping schemes read the profiles the Aragog interior exports."""
    trap_mode = getattr(instance.outgas, 'trap_mode', 'none')
    interior = instance.interior_energetics.module
    if trap_mode in ('front', 'layers') and interior != 'aragog':
        raise ValueError(
            f'outgas.trap_mode = "{trap_mode}" requires interior_energetics.module = '
            f'"aragog", not "{interior}". The {trap_mode} scheme reads the melt fraction, '
            'density and gravity profiles that only the Aragog interior exports.'
        )


# PALEOS v2 supplies the elastic moduli. The Nur profile remains disabled.
NUR_PROFILE_ENABLED = False


def tides_need_elastic_moduli(instance, attribute, value):
    """Obliqua and LovePy solve the tidal response from the interior's elastic moduli."""
    tides = instance.orbit.module
    if tides in ('obliqua', 'lovepy') and value.rheology_elastic_prf == 'none':
        raise ValueError(
            f'orbit.module = "{tides}" solves the tidal response from the shear and bulk '
            'moduli of the interior, which interior_energetics.rheology_elastic_prf = "none" '
            f'does not set; select {_elastic_choices()}'
        )


def _elastic_choices() -> str:
    """The elastic profiles a tides run can select now."""
    return '"nur" (PALEOS end members) or "kervazo"' if NUR_PROFILE_ENABLED else '"kervazo"'


def two_phase_tides_need_nur_moduli(instance, attribute, value):
    """The two-phase Obliqua solvers need the drained and melt bulk moduli of 'nur'.

    The Kervazo et al. (2021) fits treat the mush as one phase and leave those moduli at
    zero, so while ``NUR_PROFILE_ENABLED`` is False the solvers in
    ``OBLIQUA_TWO_PHASE_SOLVERS`` are refused with every profile.
    """
    from ._orbit import OBLIQUA_TWO_PHASE_SOLVERS

    if instance.orbit.module != 'obliqua':
        return
    obliqua = instance.orbit.obliqua
    chosen = [
        f'orbit.obliqua.{key} = "{getattr(obliqua, key)}"'
        for key in ('module_solid', 'module_fluid')
        if getattr(obliqua, key) in OBLIQUA_TWO_PHASE_SOLVERS
    ]
    if not chosen:
        return
    verb = 'solves' if len(chosen) == 1 else 'solve'
    what = (
        f'{" and ".join(chosen)} {verb} the mush as a solid and a melt phase, from the '
        'drained and melt bulk moduli of interior_energetics.rheology_elastic_prf = "nur"'
    )
    if not NUR_PROFILE_ENABLED:
        raise ValueError(
            f'{what}, which is not available yet because the Nur profile is disabled. '
            'Select a one-phase Obliqua solver.'
        )
    if value.rheology_elastic_prf != 'nur':
        raise ValueError(
            f'{what}; select "nur" or a one-phase Obliqua solver, not '
            f'"{value.rheology_elastic_prf}"'
        )


def nur_rheology_requires_aragog_paleos(instance, attribute, value):
    """The Nur elastic profile needs v_c, the Aragog interior and a PALEOS mantle EOS.

    It is refused outright while ``NUR_PROFILE_ENABLED`` is False.

    The Nur profile also needs its critical melt volume fraction. The scheme reads the
    per-layer pressure and temperature that only the Aragog interior resolves, and takes
    its solid and melt end members from the PALEOS MgSiO3 solid and liquid tables, so the
    mantle EOS must have a PALEOS energetics key
    (:func:`proteus.utils.helper.energetics_eos_key`) for the moduli to follow the same
    thermodynamics as the interior.
    """
    from proteus.utils.constants import PALEOS_REGISTRY_KEYS
    from proteus.utils.helper import energetics_eos_key

    prf = getattr(value, 'rheology_elastic_prf', 'none')
    if prf != 'nur':
        return
    if not NUR_PROFILE_ENABLED:
        raise ValueError(
            'interior_energetics.rheology_elastic_prf = "nur" is not available yet. '
            'The profile is disabled even with the PALEOS v2 tables. '
            'Select "kervazo" or "none".'
        )
    if value.rheology.nur_critical_melt_volume_fraction is None:
        raise ValueError(
            'interior_energetics.rheology_elastic_prf = "nur" needs '
            'interior_energetics.rheology.nur_critical_melt_volume_fraction (melt volume '
            'fraction in (0, 1)); a sandstone value is not assumed for the crystal-melt mush'
        )
    if value.module != 'aragog':
        raise ValueError(
            f'interior_energetics.rheology_elastic_prf = "{prf}" requires '
            f'interior_energetics.module = "aragog", not "{value.module}". The scheme reads '
            'the per-layer pressure and temperature that only the Aragog interior resolves.'
        )
    mantle = getattr(getattr(instance.interior_struct, 'zalmoxis', None), 'mantle_eos', None)
    key = energetics_eos_key(mantle or '')
    if key not in PALEOS_REGISTRY_KEYS:
        raise ValueError(
            f'interior_energetics.rheology_elastic_prf = "{prf}" requires a PALEOS mantle EOS, '
            f'not interior_struct.zalmoxis.mantle_eos = "{mantle}" (energetics key: {key}). '
            'The end members come from the PALEOS MgSiO3 solid and liquid tables.'
        )


def lid_seal_requirements(instance, attribute, value):
    """The lid seal reads the Aragog mesh, freezes the CALLIOPE chemistry while it holds,
    and applies unfractionated escape; it handles front trapping but not the layer scheme."""
    if not getattr(getattr(instance.outgas, 'lid_seal', None), 'enabled', False):
        return
    interior = instance.interior_energetics.module
    if interior != 'aragog':
        raise ValueError(
            'outgas.lid_seal.enabled = true requires interior_energetics.module = "aragog", '
            f'not "{interior}". The seal reads the melt fraction and radius of the mesh '
            'cells that only the Aragog interior exports.'
        )
    if getattr(instance.outgas, 'trap_mode', 'none') == 'layers':
        raise ValueError(
            'outgas.lid_seal.enabled = true cannot be combined with outgas.trap_mode = '
            '"layers": the seal holds the melt inventory and counts the crystals of front '
            'trapping alone, while the layer scheme buries and returns volatiles node by node.'
        )
    if instance.params.stop.solid.freeze_volatiles:
        raise ValueError(
            'outgas.lid_seal.enabled = true cannot be combined with '
            'params.stop.solid.freeze_volatiles = true: both freeze the melt inventory. '
            'Set one of them to false.'
        )
    if instance.outgas.vapourise:
        raise ValueError(
            'outgas.lid_seal.enabled = true cannot be combined with outgas.vapourise = true: '
            'the leak sets the surface pressure from the volatile species alone.'
        )
    if instance.outgas.module != 'calliope':
        raise ValueError(
            'outgas.lid_seal.enabled = true requires outgas.module = "calliope", not '
            f'"{instance.outgas.module}": the leak rebuilds the pressures as CALLIOPE does.'
        )
    if instance.outgas.calliope.solubility_H2 != 'none':
        raise ValueError(
            'outgas.lid_seal.enabled = true cannot be combined with '
            f'outgas.calliope.solubility_H2 = "{instance.outgas.calliope.solubility_H2}": the '
            'leak has no dissolved equilibrium of H2 and would release all of it.'
        )
    if instance.outgas.calliope.melt_oxygen != 'none':
        raise ValueError(
            'outgas.lid_seal.enabled = true requires outgas.calliope.melt_oxygen = "none", not '
            f'"{instance.outgas.calliope.melt_oxygen}": the leak moves S and N out of the melt '
            'without the O that they set free there.'
        )
    if instance.escape.effective_reservoir not in ('outgas', 'bulk'):
        raise ValueError(
            'outgas.lid_seal.enabled = true requires unfractionated escape, '
            f'not escape.reservoir = "{instance.escape.effective_reservoir}": a held step scales the '
            'atmosphere uniformly. With ZEPHYRUS, set escape.zephyrus.scheme = "el".'
        )
    zalmoxis = instance.interior_struct.module == 'zalmoxis'
    if zalmoxis and not instance.interior_struct.zalmoxis.dry_mantle:
        raise ValueError(
            'outgas.lid_seal.enabled = true cannot be combined with '
            'interior_struct.zalmoxis.dry_mantle = false: the structure reads the melt '
            'volatiles, which the seal holds apart.'
        )


def prevent_desaturation_warns_without_condensates(instance, attribute, value):
    """prevent_desaturation holds nothing unless atmodeller forms condensates."""
    outgas = instance.outgas
    if outgas.prevent_desaturation is not True:
        return
    if outgas.module != 'atmodeller':
        log.warning(
            'outgas.prevent_desaturation = true has no effect with outgas.module = '
            '"%s": only atmodeller forms condensates',
            outgas.module,
        )
    elif not outgas.atmodeller.include_condensates:
        log.warning(
            'outgas.prevent_desaturation = true has no effect with '
            'outgas.atmodeller.include_condensates = false'
        )


def h2_law_warnings(instance, attribute, value):
    """Warnings only: where an H2 law of CALLIOPE has no effect, and where its H2 has no volume.

    Another outgassing module does not read the law. A wet Zalmoxis mantle counts the
    dissolved H2 at the density of the silicate.
    """
    law, module = instance.outgas.calliope.solubility_H2, instance.outgas.module
    struct = instance.interior_struct
    if law == 'none':
        return
    if module != 'calliope':
        log.warning(
            'outgas.calliope.solubility_H2 = "%s" has no effect with outgas.module = "%s"%s',
            law,
            module,
            ': set outgas.atmodeller.solubility_H2' if module == 'atmodeller' else '',
        )
    elif struct.module == 'zalmoxis' and not struct.zalmoxis.dry_mantle:
        log.warning(
            'outgas.calliope.solubility_H2 = "%s": the structure counts the dissolved H2 at the '
            'density of the silicate, so the radius is too small (about 1 %% for 0.3 wt%% of H2 '
            'in the melt of 1 Earth mass)',
            law,
        )


def saturation_skin_warns_without_condensates(instance, attribute, value):
    """A skin from saturation stays fixed unless atmodeller forms condensates."""
    if instance.atmos_clim.surface_d != 'saturation':
        return
    outgas = instance.outgas
    if outgas.module != 'atmodeller':
        log.warning(
            "atmos_clim.surface_d = 'saturation' keeps the surface fixed with "
            'outgas.module = "%s": only atmodeller forms condensates',
            outgas.module,
        )
    elif not outgas.atmodeller.include_condensates:
        log.warning(
            "atmos_clim.surface_d = 'saturation' keeps the surface fixed with "
            'outgas.atmodeller.include_condensates = false'
        )


def convection_skin_warns_about_a_stiff_melt(instance, attribute, value):
    """With surface_d = 'convection' and melt_viscosity = 'constant', warn when
    interior_energetics.melt_log10visc is above 0 (1 Pa s), which is stiffer than a hot melt."""
    log10visc = instance.interior_energetics.melt_log10visc
    if instance.atmos_clim.surface_d != 'convection' or log10visc <= 0:
        return
    if instance.interior_energetics.melt_viscosity != 'constant':
        return
    log.warning(
        "atmos_clim.surface_d = 'convection' derives the skin thickness from "
        'interior_energetics.melt_log10visc = %s (%.3g Pa s). Liquid MgSiO3 at 1 bar has '
        'about 0.2 Pa s at 2000 K and less when it is hotter; the thickness goes as the '
        "viscosity to the power 1/4. melt_viscosity = 'mgsio3' follows the temperature",
        log10visc,
        10.0**log10visc,
    )


def convection_skin_needs_a_matching_interior(instance, attribute, value):
    """With surface_d = 'convection' and Aragog or SPIDER, refuse
    interior_energetics.surface_bc_mode = 'grey_body', which ignores the flux through the layer,
    interior_energetics.param_utbl, a second model of the same temperature drop, and
    interior_energetics.const_properties, which replaces melt_log10visc by const_log10visc."""
    if instance.atmos_clim.surface_d != 'convection':
        return
    if instance.interior_energetics.module not in ('aragog', 'spider'):
        return
    if instance.interior_energetics.surface_bc_mode == 'grey_body':
        setting = "surface_bc_mode = 'grey_body'"
        why = 'the interior then cools as a bare black body and ignores the flux of the layer'
    elif instance.interior_energetics.param_utbl:
        setting = 'param_utbl = true'
        why = 'it is a second model of the temperature drop over this layer'
    elif instance.interior_energetics.const_properties:
        setting = 'const_properties = true'
        why = 'the interior then uses const_log10visc, not melt_log10visc'
    else:
        return
    raise ValueError(
        f'interior_energetics.{setting} cannot be used with atmos_clim.surface_d = '
        f"'convection': {why}"
    )


def observe_resolved_atmosphere(instance, attribute, value):
    """Synthetic observations require a spatially resolved atmosphere (not dummy)."""
    if (instance.observe.module is not None) and (instance.atmos_clim.module == 'dummy'):
        raise ValueError('Observational synthesis requires that atmos_clim != dummy')


def lid_requires_the_skin_atmosphere(instance, attribute, value):
    """A live Aragog lid acts on the atmosphere only through the skin of AGNI or the dummy.

    The fixed-flux dummy (``fixed_flux > 0``), the skins from saturation and from convection,
    and ``prevent_warming`` are refused with the lid.

    The interior-side rules of the lid are in ``_interior._check_aragog_lid``.
    """
    ie = instance.interior_energetics
    if ie.module != 'aragog' or not ie.aragog.lid_mush_base:
        return
    atm = instance.atmos_clim
    if atm.module == 'janus':
        raise ValueError(
            'interior_energetics.aragog.lid_mush_base = true needs atmos_clim.module = "agni" '
            'or "dummy", not atmos_clim.module = "janus": JANUS does not read the lid.'
        )
    if atm.surf_state != 'skin':
        raise ValueError(
            'interior_energetics.aragog.lid_mush_base = true needs atmos_clim.surf_state = '
            f"'skin', got {atm.surf_state!r}: only the skin carries the lid to the atmosphere."
        )
    fixed_flux = atm.dummy.fixed_flux
    if atm.module == 'dummy' and fixed_flux > 0:
        raise ValueError(
            'interior_energetics.aragog.lid_mush_base = true cannot be used with '
            f'atmos_clim.dummy.fixed_flux = {fixed_flux!r}: the fixed-flux dummy returns its '
            'flux without the skin, so the lid does not reach the atmosphere.'
        )
    if instance.planet.prevent_warming:
        raise ValueError(
            'interior_energetics.aragog.lid_mush_base = true cannot be used with '
            'planet.prevent_warming = true: prevent_warming raises F_atm to at least 1e-8 W m-2 '
            'and keeps T_magma from rising, so the two parts of the lid surface would lose a flux '
            'that the atmosphere did not solve.'
        )
    if atm.surface_d == 'saturation':
        raise ValueError(
            'interior_energetics.aragog.lid_mush_base = true cannot be used with '
            "atmos_clim.surface_d = 'saturation': that skin has no thickness while no condensate "
            'layer has formed, and a condensate layer over the lid is not modelled.'
        )
    if atm.surface_d == 'convection':
        raise ValueError(
            'interior_energetics.aragog.lid_mush_base = true cannot be used with '
            "atmos_clim.surface_d = 'convection': under a lid F_atm is the mean over the lid and "
            'the open melt, and the skin thickness needs the heat loss of the open melt.'
        )


def surface_flux_law_needs_aragog_and_agni(instance, attribute, value):
    """``surface_flux_law = 'follow'`` needs Aragog with CVODE, EOS tables and no mush-base lid,
    an AGNI atmosphere over a skin that is not from saturation, and ``prevent_warming`` off."""
    ie, atm = instance.interior_energetics, instance.atmos_clim
    if ie.surface_flux_law == 'held':
        return
    ara, pre = ie.aragog, 'interior_energetics.'
    needs = (
        (f'{pre}module', ie.module, ('aragog',)),
        (f'{pre}surface_bc_mode', ie.surface_bc_mode, ('flux',)),
        (f'{pre}const_properties', ie.const_properties, (False,)),
        (f'{pre}aragog.solver_method', ara.solver_method, ('cvode',)),
        (
            f'{pre}aragog.core_bc',
            ara.core_bc,
            ('quasi_steady', 'energy_balance', 'core_module'),
        ),
        (f'{pre}aragog.lid_mush_base', ara.lid_mush_base, (False,)),
        ('atmos_clim.module', atm.module, ('agni',)),
        ('atmos_clim.surf_state', atm.surf_state, ('skin',)),
        ('planet.prevent_warming', instance.planet.prevent_warming, (False,)),
    )
    for name, got, allowed in needs:
        if got not in allowed:
            raise ValueError(
                f"{pre}surface_flux_law = 'follow' needs {name} = "
                f'{" or ".join(map(repr, allowed))}, got {got!r}'
            )
    if atm.surface_d == 'saturation':
        raise ValueError(
            f"{pre}surface_flux_law = 'follow' cannot be used with atmos_clim.surface_d = "
            "'saturation': that skin has no thickness while no condensate layer has formed"
        )


def janus_escape_atmosphere(instance, attribute, value):
    """ZEPHYRUS escape with JANUS requires the escape stop criterion to be enabled."""
    if (
        (instance.escape.module == 'zephyrus')
        and (instance.atmos_clim.module == 'janus')
        and (not instance.params.stop.escape.enabled)
    ):
        raise ValueError(
            'When using escape.zephyrus with JANUS, params.stop.escape must be True.'
        )


def planet_mass_valid(instance, attribute, value):
    """Validate that mass_tot is within range."""
    mass_tot = instance.planet.mass_tot
    if mass_tot <= 0:
        raise ValueError('The total planet mass must be > 0')
    if mass_tot > 20:
        raise ValueError('The total planet mass must be < 20 M_earth')


def planet_oxygen_mode_explicit(instance, attribute, value):
    """Validate O_mode in planet.elements.

    Whole-planet oxygen accounting requires every config to declare how
    the IC O budget is interpreted. Valid modes: 'ic_chemistry' (default,
    defer to CALLIOPE equilibrium), 'ppmw', 'kg', 'FeO_mantle_wt_pct'.
    """
    # O_mode is now validated by the attrs in_() validator on the field
    # itself. This function remains as a hook for cross-field checks
    # (e.g. fO2_source compatibility) that reference O_mode.
    pass


def planet_liquidus_super_needs_tables(instance, attribute, value):
    """Require a P-S table route for ``temperature_mode = "liquidus_super"``.

    The spider and aragog interior modules build the ``liquidus_super``
    initial condition on interior P-S tables, which the interior wrapper
    supplies for the ``"zalmoxis"``, ``"spider"`` and ``"dummy"`` structure
    modules. With no structure module, no table set is provided
    and the initial condition has nothing to solve on.
    """
    if value.temperature_mode != 'liquidus_super':
        return
    if instance.interior_energetics.module not in ('spider', 'aragog'):
        return
    if instance.interior_struct.module is None:
        raise ValueError(
            "planet.temperature_mode = 'liquidus_super' has no valid route with "
            'interior_struct.module = None under interior_energetics.module = '
            f"'{instance.interior_energetics.module}': no P-S table set is provided. "
            "Set interior_struct.module to 'spider', 'dummy' or 'zalmoxis', or "
            'choose another planet.temperature_mode.'
        )


def energetics_needs_a_thermal_mantle_eos(instance, attribute, value):
    """Require a PALEOS or temperature-dependent energetics key for SPIDER or Aragog.

    Under the Zalmoxis structure the energetics read the tables and melting
    curves of the mantle's energetics key; a Seager2007, Chabrier or analytic
    key has none, so the run would read another set as a stand-in.
    """
    from proteus.utils.constants import PALEOS_EOS_PREFIXES, TDEP_EOS_PREFIXES
    from proteus.utils.helper import energetics_eos_key

    struct = instance.interior_struct
    zc = struct.zalmoxis if struct.module == 'zalmoxis' else None
    if value.module not in ('spider', 'aragog') or zc is None:
        return
    key = energetics_eos_key(zc.mantle_eos)
    if not (key or '').startswith(PALEOS_EOS_PREFIXES + TDEP_EOS_PREFIXES):
        raise ValueError(
            f"interior_energetics.module = '{value.module}' with mantle_eos="
            f"'{zc.mantle_eos}' has no energetics tables (energetics key: {key}). "
            'Use a PALEOS, WolfBower2018 or RTPress100TPa mantle EOS, or an MgSiO3 component '
            'of one of them in a mixture.'
        )


def aragog_needs_melting_curves(instance, attribute, value):
    """Require ``interior_struct.melting_dir`` for Aragog without a PALEOS table set.

    Aragog reads a solidus and a liquidus in every mode, from the generated
    PALEOS set or from ``melting_dir``. SPIDER is checked when the run starts
    instead: a resumed run continues on its kept P-S tables, and a
    ``const_properties`` run reads no curves.
    """
    from proteus.utils.helper import generates_paleos_tables

    if value.module != 'aragog' or instance.interior_struct.melting_dir is not None:
        return
    if generates_paleos_tables(instance.interior_struct):
        return
    raise ValueError(
        "interior_energetics.module = 'aragog' needs interior_struct.melting_dir unless Zalmoxis "
        'generates a PALEOS table set (a PALEOS mantle EOS under the Zalmoxis structure; a mixture '
        'follows its MgSiO3 component). The dummy structure requires it with any mantle EOS. '
        'Set melting_dir to a melting curve name (e.g. "Monteux-600").'
    )


def dummy_struct_mantle_eos(instance, attribute, value):
    """Check the mantle EOS that the dummy structure hands to SPIDER or Aragog.

    A mixture with two MgSiO3 sources has no energetics key and is rejected. With a
    PALEOS energetics key the solve uses the PALEOS P-S set and its curves, so a set
    ``melting_dir`` is passed to Aragog but does not change the solve; one warning says so.
    """
    from proteus.utils.constants import PALEOS_REGISTRY_KEYS
    from proteus.utils.helper import energetics_eos_key

    struct = instance.interior_struct
    if struct.module != 'dummy':
        return
    if value.module not in ('spider', 'aragog'):
        return
    key = energetics_eos_key(struct.zalmoxis.mantle_eos)
    if struct.melting_dir is not None and key in PALEOS_REGISTRY_KEYS:
        log.warning(
            'interior_struct.melting_dir=%r does not change the solve: with module = "dummy" '
            'and the PALEOS mantle EOS %s, %s uses the PALEOS P-S set and its curves.',
            struct.melting_dir,
            struct.zalmoxis.mantle_eos,
            value.module,
        )


def planet_fO2_source_compat(instance, attribute, value):
    """Check planet.fO2_source against the volatile mode and the selected modules.

    Rejection rules:

    1. ``fO2_source = "from_mantle_redox"`` (the radial Fe3+/Fe2+ fO2
       framework, issue #653, Schaefer et al. 2024;
       ``interior_chem/redox.py``) requires a per-cell radial
       melt-fraction profile each step, so requires
       ``interior_energetics.module`` to be ``"spider"`` or ``"aragog"``.
       The ``dummy`` and ``boundary`` interior modules populate
       ``interior_o.phi/mass/pres`` with a single lumped-mantle value
       (not a radial profile, and not even the same physical quantity for
       pressure -- ``boundary``/``dummy`` set it from the atmospheric
       surface pressure, in bar, not the mantle pressure profile in Pa),
       which would silently pin the tracker to the shallow (Cpx/Opx)
       partition-coefficient regime and track a fictitious one-cell
       "profile" instead of real fractional crystallization.

    2. ``fO2_source = "from_O_budget"`` with ``O_mode = "ic_chemistry"`` is
       the fO2 start mode (``proteus.outgas.fo2_start``): the first
       outgassing call solves at ``outgas.fO2_shift_IW`` and its O mass is
       the budget from then on. It is accepted; rules 3 and 4 apply.

    3. ``fO2_source = "from_O_budget"`` requires the volatile budget to
       be set element-wise: the solve holds the O target (the budget, or
       the seed in the fO2 start mode) together with the element budgets
       of the other volatiles from ``planet.elements``. Under
       ``volatile_mode = "gas_prs"`` those budgets come from the initial
       partial pressures, which this source does not support. Switch
       ``volatile_mode`` to ``"elements"`` or pick a different fO2_source.

    4. The default ``fO2_source = "from_O_budget"`` requires CALLIOPE or
       atmodeller to solve for the oxygen fugacity from the free oxygen mass.

    ``fO2_source = "user_constant"`` accepts every O_mode and
    every volatile_mode. ``fO2_source = "from_mantle_redox"`` is likewise
    unconstrained by O_mode/volatile_mode; only rule 1 above applies to it.
    """
    fO2_source = instance.planet.fO2_source
    volatile_mode = instance.planet.volatile_mode

    if fO2_source == 'from_mantle_redox':
        interior_module = instance.interior_energetics.module
        if interior_module not in ('spider', 'aragog'):
            raise ValueError(
                'planet.fO2_source = "from_mantle_redox" requires a '
                'per-cell radial melt-fraction profile each step, which '
                'only interior_energetics.module = "spider" or "aragog" '
                f'provide (got "{interior_module}"). Switch the interior '
                'module, or set fO2_source back to "user_constant" or '
                '"from_O_budget".'
            )

    if fO2_source == 'from_O_budget' and (
        volatile_mode == 'gas_prs' or instance.outgas.module == 'dummy'
    ):
        reason = (
            'The dummy module has no chemistry to invert against.'
            if instance.outgas.module == 'dummy'
            else 'To use the O seed or budget, replace initial partial pressures with element budgets.'
        )
        raise ValueError(
            'planet.fO2_source = "from_O_budget" requires planet.volatile_mode = "elements" '
            'and a chemistry solver for the oxygen inventory. '
            f'Got planet.volatile_mode = "{volatile_mode}" and outgas.module = '
            f'"{instance.outgas.module}". {reason} Set planet.fO2_source = "user_constant" '
            'or use "calliope" or "atmodeller" with element inventories.'
        )


def planet_o_seed_above_t_floor(instance, attribute, value):
    """The reference seed of the fO2 start mode lies at or above outgas.T_floor.

    The outgassing clips its temperature to T_floor, so a lower O_seed_T would seed at
    another temperature than the one set.
    """
    planet, elements = instance.planet, instance.planet.elements
    if (
        planet.fO2_source == 'from_O_budget'
        and elements.O_mode == 'ic_chemistry'
        and elements.O_seed_at == 'reference'
        and elements.O_seed_T < instance.outgas.T_floor
    ):
        raise ValueError(
            f'planet.elements.O_seed_T = {elements.O_seed_T} K lies below '
            f'outgas.T_floor = {instance.outgas.T_floor} K, to which the outgassing clips '
            'its temperature. Raise O_seed_T within 1000 to 3000 K, lower T_floor, '
            'or set planet.elements.O_seed_at = "start".'
        )


def boundary_melting_dir_advisory(instance, attribute, value):
    """Advise when a configured melting curve folder is bypassed by the boundary backend.

    With the Zalmoxis structure module, the adiabat melt model of the boundary
    backend always uses the PALEOS solidus and liquidus, so a
    `interior_struct.melting_dir` set alongside is not read by the energetics.
    Nothing is changed; the advisory makes the substitution visible, and names
    the case where the structure solve still reads the folder.
    """
    if instance.interior_energetics.module != 'boundary':
        return
    if instance.interior_energetics.boundary.melt_model != 'adiabat':
        return

    struct = instance.interior_struct
    if struct.module != 'zalmoxis' or struct.melting_dir is None:
        return

    message = (
        "interior_struct.melting_dir = '%s' is not read by the 'boundary' interior "
        'backend: with the Zalmoxis structure module its adiabat melt model uses '
        'the PALEOS MgSiO3 liquidus and a solidus of %.2f x liquidus '
        '(interior_struct.zalmoxis.mushy_zone_factor).'
    )
    args = [struct.melting_dir, float(struct.zalmoxis.mushy_zone_factor)]

    mantle_eos = struct.zalmoxis.mantle_eos
    if not mantle_eos.startswith('PALEOS'):
        message += (
            " The structure solve with mantle_eos = '%s' still reads the folder, "
            'so the structure and the energetics use different melting curves.'
        )
        args.append(mantle_eos)

    log.warning(message, *args)


def boundary_requires_fixed_surface_state(instance, attribute, value):
    """Boundary backend assumes a fixed surface state coupling."""
    if (instance.interior_energetics.module == 'boundary') and (
        instance.atmos_clim.surf_state != 'fixed'
    ):
        raise ValueError(
            "Must set atmos_clim.surf_state='fixed' when interior_energetics.module='boundary'"
        )


def spider_struct_needs_mass_from_interior(instance, attribute, value):
    """Refuse the SPIDER structure with an interior that takes its mass from the structure.

    The SPIDER structure finds the interior radius from the mantle mass that the
    energetics module returns for each trial radius. The dummy and boundary
    interiors take their mantle mass from the structure (M_int - M_core), so the
    radius solve would have no mantle mass to work with.
    """
    struct_module = instance.interior_struct.module
    energetics = instance.interior_energetics.module
    if struct_module == 'spider' and energetics in ('dummy', 'boundary'):
        raise ValueError(
            "interior_struct.module = 'spider' is incompatible with "
            f"interior_energetics.module = '{energetics}'."
        )


def skin_lid_onset(config) -> float | None:
    """Default onset thickness [m] of the Aragog sub-grid lid, None without a fixed skin.

    ``solid_cond * surface_d / surface_k``: a linear lid of the solid conductivity has at
    this thickness the conductance of the skin. A skin from saturation or convection has no
    fixed thickness.
    """
    atm = config.atmos_clim
    # with a number in surface_d the skin validator makes surface_k a number too
    if isinstance(atm.surface_d, str):
        return None
    solid_cond = float(config.interior_energetics.solid_cond)
    return solid_cond * float(atm.surface_d) / float(atm.surface_k)


@define
class Config:
    """Root config parameters.

    Attributes
    ----------
    config_version: str
        Version of the configuration file format. Set it in every file: a file without it
        counts as version 3.0 and does not load.
    params: Params
        Parameters for code execution, output files, time-stepping, convergence.
    star: Star
        Stellar parameters, model selection.
    orbit: Orbit
        Orbital and star-system parameters.
    planet: Planet
        Bulk planet properties (mass, initial volatile inventory).
    interior_struct: Struct
        Planetary structure calculation (radius, composition, Zalmoxis).
    interior_energetics: Interior
        Magma ocean / mantle energetics model parameters, model selection.
    outgas: Outgas
        Outgassing parameters (fO2, etc) and included volatiles.
    atmos_clim: AtmosClim
        Planetary atmosphere climate parameters, model selection.
    atmos_chem: AtmosChem
        Planetary atmosphere chemistry parameters, model selection.
    escape: Escape
        Atmospheric escape parameters, model selection.
    accretion: Accretion
        Late accretion / delivery model selection.
    observe: Observe
        Synthetic observations.
    """

    params: Params = field(factory=Params)
    star: Star = field(factory=Star)
    orbit: Orbit = field(
        factory=Orbit,
        validator=(
            instmethod_dummy,
            instmethod_evolve,
            satellite_evolve,
            obliqua_requires_perturber,
            spectrum_matches_perturber,
            sp0d_obliqua_degree_mismatch,
            orbit_requires_tides,
            parameterized_excludes_tides,
            parameterized_high_ecc_inward,
            spinless_orbit_keeps_spin_synchronous,
        ),
    )
    planet: Planet = field(
        factory=Planet,
        validator=(
            planet_mass_valid,
            planet_oxygen_mode_explicit,
            planet_fO2_source_compat,
            planet_o_seed_above_t_floor,
            planet_liquidus_super_needs_tables,
        ),
    )
    interior_struct: Struct = field(factory=Struct)
    interior_energetics: Interior = field(
        factory=Interior,
        validator=(
            tides_enabled_orbit,
            boundary_requires_fixed_surface_state,
            boundary_melting_dir_advisory,
            energetics_needs_a_thermal_mantle_eos,
            aragog_needs_melting_curves,
            dummy_struct_mantle_eos,
            nur_rheology_requires_aragog_paleos,
            tides_need_elastic_moduli,
            two_phase_tides_need_nur_moduli,
            spider_struct_needs_mass_from_interior,
        ),
    )
    outgas: Outgas = field(
        factory=Outgas,
        validator=(
            trapping_requires_aragog,
            lid_seal_requirements,
            prevent_desaturation_warns_without_condensates,
            h2_law_warnings,
        ),
    )
    atmos_clim: AtmosClim = field(
        factory=AtmosClim,
        validator=(
            convection_skin_needs_a_matching_interior,
            lid_requires_the_skin_atmosphere,
            surface_flux_law_needs_aragog_and_agni,
            saturation_skin_warns_without_condensates,
            convection_skin_warns_about_a_stiff_melt,
        ),
    )
    atmos_chem: AtmosChem = field(factory=AtmosChem, validator=chemistry_climate_needs_agni)
    escape: Escape = field(
        factory=Escape,
        validator=(spada_zephyrus, janus_escape_atmosphere, boreas_requires_atmosphere),
    )
    accretion: Accretion = field(factory=Accretion)
    observe: Observe = field(factory=Observe, validator=(observe_resolved_atmosphere,))

    config_version: str = field(
        default=CURRENT_CONFIG_VERSION,
        validator=(
            valid_config_version,
            check_module_dependencies,
            check_accretion_interior_compatibility,
            check_accretion_remelt_source,
            check_accretion_vapourise_compatibility,
            check_accretion_core_stratification_compatibility,
            check_core_module_requirements,
            check_gas_pressure_requirements,
            parameterized_excludes_accretion,
        ),
    )

    def linked_defaults(self) -> dict[str, bool | float | str | None]:
        """Value in use of each unset setting whose default follows other settings.

        Returns
        -------
        dict
            The value by dotted key. None for a thickness that the setting would refuse: a
            skin from saturation or convection has no lid onset thickness, and an extreme input
            can give 0 or infinity. A setting with a given value is absent.
        """
        lid_seal = self.outgas.lid_seal
        in_use = {
            'accretion.remelt': self.accretion.remelt_mode,
            'escape.hill_clamp': self.escape.effective_hill_clamp,
            'escape.reservoir': self.escape.effective_reservoir,
            'escape.zephyrus.tidal': self.escape.zephyrus.effective_tidal,
            'interior_energetics.aragog.lid_delta_on': skin_lid_onset(self),
            'outgas.lid_seal.delta_open': lid_seal.delta_open_value,
            'outgas.lid_seal.phi_open': lid_seal.phi_open_value,
        }
        return {
            key: None if isinstance(v, float) and not 0.0 < v < math.inf else v
            for key, v in in_use.items()
            if attrgetter(key)(self) is None
        }

    def write(self, out: str, overrides: dict | None = None):
        """
        Write configuration to a new TOML file.

        Parameters
        ----------
        out
            Output path for the TOML file.
        overrides
            Dotted-path values to substitute in the written file, e.g.
            ``{'interior_energetics.aragog.phi_step_cap': 0.1}``. Lets a
            caller record a resolved value (one a module derives from a
            config default at runtime) without mutating this Config object.
        """

        # Convert to dictionary
        cfg = dict(asdict(self))

        # Replace None with "none"
        cfg = dict_replace_none(cfg)

        # Apply any resolved-value overrides
        if overrides:
            # Imported here to avoid a module-level import cycle: orphans
            # imports Config from this module.
            from .orphans import UnknownConfigKeyError

            for dotted_key, value in overrides.items():
                segments = dotted_key.split('.')
                *parents, leaf = segments
                node = cfg
                for depth, key in enumerate(parents):
                    if not isinstance(node, dict) or key not in node:
                        failing = '.'.join(segments[: depth + 1])
                        raise UnknownConfigKeyError(
                            f"Override key '{dotted_key}' does not match the schema: "
                            f"no config section '{failing}'."
                        )
                    node = node[key]
                if not isinstance(node, dict) or leaf not in node:
                    raise UnknownConfigKeyError(
                        f"Override key '{dotted_key}' does not match the schema: "
                        f"no config field '{dotted_key}'."
                    )
                if isinstance(node[leaf], dict):
                    raise UnknownConfigKeyError(
                        f"Override key '{dotted_key}' targets a config section, "
                        f'not a field; refusing to replace the whole section.'
                    )
                # Route None through the same None -> "none" handling used above,
                # so a None override does not reach tomlkit as a bare None.
                node[leaf] = 'none' if value is None else value

        # An Aragog step cap still at its 0.0 schema default (no override
        # replaced it above) is ambiguous with an explicit, disabling 0.0
        # once written to TOML, so omit the key and let a reload fall back
        # to the same schema default it already carries here.
        interior_energetics = cfg.get('interior_energetics')
        if (
            isinstance(interior_energetics, dict)
            and interior_energetics.get('module') == 'aragog'
        ):
            aragog = interior_energetics.get('aragog')
            if isinstance(aragog, dict):
                for field_name in _STEP_CAP_FIELDS:
                    if aragog.get(field_name) == 0.0:
                        del aragog[field_name]

        # A setting whose default follows other settings is left out while it is unset, so
        # the file keeps the default and loads without the warning for the text "none".
        for dotted_key in self.linked_defaults():
            *parents, leaf = dotted_key.split('.')
            table = reduce(dict.get, parents, cfg)
            if table[leaf] == 'none':
                del table[leaf]

        # Write a temporary file next to out and move it into place, so a write that stops
        # part-way (a full disk) leaves the previous file whole.
        tmp = f'{out}.tmp'
        try:
            with open(tmp, 'w') as hdl:
                tomlkit.dump(cfg, hdl)
            os.replace(tmp, out)
        except BaseException:
            try:  # the cleanup must not hide the error of the write
                os.remove(tmp)
            except OSError:
                pass
            raise
