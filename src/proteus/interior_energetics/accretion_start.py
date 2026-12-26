"""Start of the mantle and the core from the heat of accretion and core formation.

``planet.temperature_mode = 'accretion'`` with the Zalmoxis structure and a PALEOS mantle. The
planet keeps a share of the energy that its growth and its core formation release (White & Li
2025). This heat warms the rock and the iron at 1 bar from the temperature of star light and melts
them, which gives the surface temperature. The mantle below lies on the isentrope through that
temperature, read from the P-S tables of the energetics. The structure solve, the core temperature
at the core-mantle boundary and the start of the energetics all take this isentrope.

References
----------
White, N. I. & Li, J. (2025). JGRP, 130, e2024JE008550.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import numpy as np

from proteus.utils.constants import M_earth
from proteus.utils.helper import eos_components

if TYPE_CHECKING:
    from aragog.eos.entropy import EntropyEOS

    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

# Pressure at which the planet takes up the heat, and the first pressure of the P-S tables [Pa]
P_HEAT = 1.0e5

# Widest solidus, as a share of the liquidus, whose melting interval the P-S tables resolve
MAX_MUSHY_ZONE_FACTOR = 0.95

# Limits that each accepted start keeps; a start outside of them stops the run
HEAT_CLOSURE_RTOL = 1.0e-4  # heat of the start against the heat that the planet keeps
MASS_RTOL = 1.0e-6  # structure mass against its target; also the tolerance of the solves
T_PROFILE_ATOL = 1.0  # structure temperature against the isentrope [K]

# Number of structure solves before the start counts as not converged
MAX_STRUCTURE_SOLVES = 15


def check_accretion_setup(config: Config) -> None:
    """Stop an accretion run whose planet or solver the heat balance does not describe.

    ``Proteus.start`` calls this for a new run, before it clears the output folder. The
    configuration file itself stays valid, so that the output of finished runs can still be read.

    Raises
    ------
    ValueError
        With ``planet.temperature_mode = 'accretion'``, for a planet that is not iron under pure
        MgSiO3 from PALEOS, for energetics without the P-S tables, or for a structure solver
        without a mass tolerance. The message names each setting to change.
    """
    if config.planet.temperature_mode != 'accretion':
        return
    struct, zalmoxis = config.interior_struct, config.interior_struct.zalmoxis
    rock = ['PALEOS:MgSiO3'], ['PALEOS-2phase:MgSiO3']
    needs = {
        "interior_struct.module = 'zalmoxis'": struct.module == 'zalmoxis',
        "core_eos of iron, such as 'PALEOS:iron'": all(
            core.endswith(':iron') for core in eos_components(zalmoxis.core_eos)
        ),
        "mantle_eos = 'PALEOS:MgSiO3' or 'PALEOS-2phase:MgSiO3'": (
            eos_components(zalmoxis.mantle_eos) in rock
        ),
        "ice_layer_eos = 'none'": zalmoxis.ice_layer_eos is None,
        "outer_solver = 'newton'": zalmoxis.outer_solver == 'newton',
        f'mushy_zone_factor <= {MAX_MUSHY_ZONE_FACTOR}': (
            zalmoxis.mushy_zone_factor <= MAX_MUSHY_ZONE_FACTOR
        ),
        'interior_energetics.const_properties = false': (
            not config.interior_energetics.const_properties
        ),
    }
    missing = [need for need, met in needs.items() if not met]
    if missing:
        raise ValueError(
            f"planet.temperature_mode = 'accretion' needs {' and '.join(missing)}: "
            'the heat balance holds for iron and MgSiO3 on the PALEOS tables'
        )


def heat_curve(config: Config, core_mass_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """Temperature [K] and enthalpy [J/kg] of the planet at 1 bar, with the heat of melting.

    The rock melts between the solidus and the liquidus that the run uses.
    """
    from zalmoxis.energetics import isobaric_heat_curve

    from proteus.interior_struct.zalmoxis import (
        load_zalmoxis_material_dictionaries,
        load_zalmoxis_solidus_liquidus_functions,
        resolve_2phase_mgsio3_paths,
    )

    mantle_eos = config.interior_struct.zalmoxis.mantle_eos
    materials = load_zalmoxis_material_dictionaries()
    solid, liquid = resolve_2phase_mgsio3_paths(mantle_eos, materials, required=True)
    solidus, liquidus = load_zalmoxis_solidus_liquidus_functions(mantle_eos, config)
    iron = materials['PALEOS:iron']['eos_file']
    return isobaric_heat_curve(
        iron, solid, liquid, solidus, liquidus, core_mass_fraction, pressure=P_HEAT
    )


def _kept_heat(config: Config, mass: float, core_mass_fraction: float) -> tuple[float, float]:
    """Heat of accretion and heat of core formation that the planet keeps [J/kg of planet]."""
    from zalmoxis.energetics import retained_heat

    planet = config.planet
    return retained_heat(mass, core_mass_fraction, planet.f_accretion, planet.f_differentiation)


def _last_temperature(eos: EntropyEOS) -> float:
    """Highest temperature at 1 bar in the P-S tables, of the last entropy with table data [K]."""
    S_end = eos.S_max if eos.domain is None else float(eos.domain.melt.ends(P_HEAT)[1])
    return eos.temperature_scalar(P_HEAT, S_end)


def set_start_temperature(config: Config, hf_row: dict, eos: EntropyEOS) -> None:
    """Write the surface temperature of the start and its parts to the row.

    Parameters
    ----------
    config : Config
        PROTEUS configuration.
    hf_row : dict
        Row with ``T_eqm`` [K] and the volatile inventories. The masses are the targets of the
        structure solve of this row. A positive ``T_eqm`` below the tables counts as their first
        temperature, 100 K. The row gets ``T_surface_initial``, ``T_surf_accr``,
        ``DeltaT_accretion``, ``DeltaT_differentiation`` [K], ``U_grav_undiff`` and
        ``U_grav_diff`` [J].
    eos : EntropyEOS
        P-S tables of the energetics.

    Raises
    ------
    InitialConditionError
        If the kept heat warms the planet past the last temperature of the tables.
    """
    from zalmoxis.energetics import incompressible_binding_energies, warmed_temperature

    from proteus.interior_energetics.common import InitialConditionError
    from proteus.interior_struct.zalmoxis import load_zalmoxis_configuration

    target = load_zalmoxis_configuration(config, hf_row)
    mass, core_fraction = target['planet_mass'], target['core_mass_fraction']
    accretion, core_formation = _kept_heat(config, mass, core_fraction)
    heat = accretion + core_formation
    T_eqm = float(hf_row['T_eqm'])
    curve, T_end = heat_curve(config, core_fraction), _last_temperature(eos)
    try:
        T_surf = warmed_temperature(T_eqm, heat, curve, T_end)
    except ValueError as exc:
        raise InitialConditionError(
            "planet.temperature_mode = 'accretion' has no start for "
            f'{mass / M_earth:.3f} Earth masses of rock and iron: {exc}'
        ) from exc

    warming = T_surf - max(T_eqm, float(curve[0][0]))
    share = accretion / heat if heat > 0.0 else 0.0
    hf_row['T_surface_initial'] = hf_row['T_surf_accr'] = T_surf
    hf_row['DeltaT_accretion'] = share * warming
    hf_row['DeltaT_differentiation'] = warming - hf_row['DeltaT_accretion']
    hf_row['U_grav_undiff'], hf_row['U_grav_diff'] = incompressible_binding_energies(
        mass, core_fraction
    )
    log.info(
        'Accretion start: %.3g MJ/kg of accretion and %.3g MJ/kg of core formation warm '
        '%.3f Earth masses from %.0f K to %.1f K at 1 bar',
        accretion / 1e6,
        core_formation / 1e6,
        mass / M_earth,
        T_eqm,
        T_surf,
    )


def start_entropy(hf_row: dict, eos: EntropyEOS) -> float:
    """Entropy [J/kg/K] of the isentrope through ``T_surface_initial`` of the row at 1 bar.

    Raises
    ------
    InitialConditionError
        If the row has no start temperature: the tables would give the end of their range.
    """
    from proteus.interior_energetics.common import InitialConditionError

    T_start = float(hf_row['T_surface_initial'])
    if not 0.0 < T_start < np.inf:
        raise InitialConditionError(
            f'The row has no temperature of the accretion start: T_surface_initial = {T_start} K'
        )
    return float(eos.entropy_at_temperature(P_HEAT, T_start))


def solve_accretion_start(
    config: Config, eos_dir: str, outdir: str, hf_row: dict, num_spider_nodes: int = 0
) -> str | None:
    """Solve the structure on the isentrope of the accretion start.

    Each solve takes the mantle temperature from the isentrope, and starts the core profile at the
    isentrope of the core-mantle boundary of the structure before. The solves repeat until the
    structure that comes out has its mantle and the start of its core on the isentrope at its own
    pressures.

    Parameters
    ----------
    config : Config
        PROTEUS configuration.
    eos_dir : str
        Directory of the P-S tables of the energetics.
    outdir : str
        Output directory with ``data/zalmoxis_output.dat`` of the last structure solve.
    hf_row : dict
        Row with a structure; gets the start temperature (:func:`set_start_temperature`), the
        structure of the start and ``DeltaT_adiabat`` [K].
    num_spider_nodes : int
        Basic nodes of the SPIDER mesh file; 0 writes none.

    Returns
    -------
    str or None
        Path of the SPIDER mesh file.

    Raises
    ------
    InitialConditionError
        If the start lies outside of the tables.
    RuntimeError
        If a solve fails, the solves do not converge, or the start breaks a limit of this module.
    """
    from proteus.interior_energetics.common import _load_entropy_eos
    from proteus.interior_energetics.wrapper import _solve_structure_with_adiabat_or_rollback

    eos = _load_entropy_eos(eos_dir)
    set_start_temperature(config, hf_row, eos)
    entropy = start_entropy(hf_row, eos)

    def isentrope(_r, P):
        """Temperature [K] at the pressure ``P`` [Pa]."""
        return eos.temperature_scalar(max(float(P), P_HEAT), entropy)

    for n in range(1, MAX_STRUCTURE_SOLVES + 1):
        T_core = isentrope(None, hf_row['P_cmb'])
        mesh_file, solved = _solve_structure_with_adiabat_or_rollback(
            config,
            outdir,
            hf_row,
            num_spider_nodes,
            isentrope,
            core_t_anchor=T_core,
            newton_tol=MASS_RTOL,
        )
        if not solved:
            raise RuntimeError(f'Accretion start: structure solve {n} on the isentrope failed')
        P, T = np.loadtxt(
            os.path.join(outdir, 'data', 'zalmoxis_output.dat'), usecols=(1, 4), unpack=True
        )
        T_cmb = isentrope(None, hf_row['P_cmb'])
        misses = [t - isentrope(None, p) for p, t in zip(P, T)]
        miss = np.max(np.abs([T_core - T_cmb, *misses]))  # NaN if a node has no temperature
        log.info('Accretion start: solve %d is %.2g K off the isentrope', n, miss)
        if miss < T_PROFILE_ATOL:
            break
    else:
        raise RuntimeError(
            f'Accretion start: the structure is {miss:.3g} K off the isentrope after '
            f'{MAX_STRUCTURE_SOLVES} solves, limit {T_PROFILE_ATOL} K'
        )
    check_start(config, hf_row, eos, entropy, P)
    hf_row['DeltaT_adiabat'] = T_cmb - hf_row['T_surface_initial']
    log.info(
        'Accretion start: %.1f K at 1 bar, %.0f K at the core-mantle boundary (%.1f GPa)',
        hf_row['T_surface_initial'],
        T_cmb,
        hf_row['P_cmb'] / 1e9,
    )
    return mesh_file


def check_start(
    config: Config, hf_row: dict, eos: EntropyEOS, entropy: float, P: np.ndarray
) -> None:
    """Stop the run when an accepted start breaks an invariant.

    - The heat from ``T_eqm`` to the temperature of ``entropy`` at 1 bar equals the heat that the
      solved planet keeps, within ``HEAT_CLOSURE_RTOL``.
    - The structure has its target mass within ``MASS_RTOL``.
    - Each pressure ``P`` [Pa] of the mantle lies in the P-S tables at ``entropy`` [J/kg/K].

    Raises
    ------
    InitialConditionError
        If the isentrope leaves the tables.
    RuntimeError
        If the heat or the mass does not close.
    """
    from proteus.interior_energetics.common import InitialConditionError

    mass, core_fraction = hf_row['M_int'], hf_row['M_core'] / hf_row['M_int']
    kept = sum(_kept_heat(config, mass, core_fraction))
    ends = float(hf_row['T_eqm']), eos.temperature_scalar(P_HEAT, entropy)
    h_star_light, h_surface = np.interp(ends, *heat_curve(config, core_fraction))
    taken = h_surface - h_star_light
    # 1 J/kg is the round-off when the planet keeps no heat
    if not abs(taken - kept) <= HEAT_CLOSURE_RTOL * kept + 1.0:
        raise RuntimeError(
            f'Accretion start: the start holds {taken:.6g} J/kg and the planet keeps {kept:.6g} '
            f'J/kg, limit {HEAT_CLOSURE_RTOL:.0e} of it'
        )

    mass_error = abs(mass / hf_row['M_int_target'] - 1.0)
    if not mass_error <= MASS_RTOL:
        raise RuntimeError(
            f'Accretion start: the structure misses its target mass by {mass_error:.2e}, limit '
            f'{MASS_RTOL:.0e}'
        )

    outside = np.max(P) > eos.P_max
    if eos.domain is not None:
        cells = eos.domain.lookup_distances(eos, np.maximum(P, P_HEAT), entropy)[0]
        outside = outside or not np.all(cells <= 0.0)
    if outside:
        raise InitialConditionError(
            f'Accretion start: the isentrope of {hf_row["T_surface_initial"]:.0f} K at 1 bar '
            f'leaves the P-S tables between 1 bar and {np.max(P) / 1e9:.0f} GPa'
        )
