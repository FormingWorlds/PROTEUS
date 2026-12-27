# Conductive surface skin: thickness and conductivity of the layer below the atmosphere.

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import numpy as np

from proteus.config._atmos_clim import surf_state_to_int
from proteus.utils.constants import (
    CONDENSATE_HELD_MASS_KG,
    CONDENSATE_SATURATED_ACTIVITY,
    SKIN_RESISTANCE_MIN,
    SURFACE_LAYER_FLUX_MIN,
    SURFACE_MELT_DENSITY,
    SURFACE_MELT_EXPANSIVITY,
    SURFACE_MELT_HEAT_CAPACITY,
    condensate_conductivity,
    condensate_density,
)
from proteus.utils.helper import UpdateStatusfile
from proteus.utils.melt_viscosity import melt_viscosity

if TYPE_CHECKING:
    import pandas as pd

    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)


def saturated_condensate_mass(hf_row: dict) -> dict[str, float]:
    """Mass of each condensate that forms a layer at the surface.

    A condensate forms a layer when its activity reaches
    ``CONDENSATE_SATURATED_ACTIVITY``, or when its mass is above
    ``CONDENSATE_HELD_MASS_KG``, which counts a layer held by
    ``outgas.prevent_desaturation`` at any activity.

    Parameters
    ----------
    hf_row : dict
        Current helpfile row, with ``{c}_cd_kg`` [kg] and ``{c}_cd_activity`` [1].

    Returns
    -------
    dict[str, float]
        Condensed mass [kg] of each condensate with a layer, keyed by Hill formula.
    """
    masses = {}
    for c in condensate_density.keys():
        mass = float(hf_row[f'{c}_cd_kg'])
        activity = float(hf_row[f'{c}_cd_activity'])
        if not (np.isfinite(mass) and np.isfinite(activity)):
            log.warning(
                'Non-finite mass or activity for %s: mass = %s, activity = %s',
                c,
                mass,
                activity,
            )
            mass = 0.0
            activity = 0.0
        held = mass > CONDENSATE_HELD_MASS_KG
        saturated = activity >= CONDENSATE_SATURATED_ACTIVITY
        if mass > 0 and (held or saturated):
            masses[c] = mass
    return masses


def condensate_layer_thickness(hf_row: dict) -> dict[str, float]:
    """Thickness of each saturated condensate layer spread over the whole surface.

    Parameters
    ----------
    hf_row : dict
        Current helpfile row, with ``R_int`` [m] and the condensate columns.

    Returns
    -------
    dict[str, float]
        Layer thickness ``m_c / (rho_c * 4 pi R_int**2)`` [m], keyed by Hill formula.
    """
    area = 4.0 * np.pi * float(hf_row['R_int']) ** 2
    return {
        c: mass / (condensate_density[c] * area)
        for c, mass in saturated_condensate_mass(hf_row).items()
    }


def convective_layer_thickness(
    flux: float,
    viscosity: float,
    gravity: float,
    conductivity: float,
    coefficient: float,
    density: float = SURFACE_MELT_DENSITY,
    heat_capacity: float = SURFACE_MELT_HEAT_CAPACITY,
    expansivity: float = SURFACE_MELT_EXPANSIVITY,
) -> float:
    """Thickness of the thermal boundary layer on top of a convecting magma ocean.

    A magma ocean of depth D convects the flux F = C k dT / D Ra^(1/3), with the Rayleigh
    number Ra = alpha g dT D^3 rho^2 cp / (eta k) and the temperature drop dT over the layer.
    D cancels. The layer conducts the same flux, F = k dT / d, so
    d = [eta k^2 / (C^3 rho^2 cp alpha g F)]^(1/4).

    Solomatov (2015), Treatise on Geophysics 9, eqs. 19 and 20,
    doi:10.1016/B978-0-444-53802-4.00155-X; Solomatov & Stevenson (1993), eq. 41,
    doi:10.1029/92JE02948.

    Parameters
    ----------
    flux : float
        Heat loss of the magma ocean F [W m-2], held at or above ``SURFACE_LAYER_FLUX_MIN``.
    viscosity : float
        Dynamic viscosity of the melt eta [Pa s].
    gravity : float
        Surface gravity g [m s-2].
    conductivity : float
        Thermal conductivity of the layer k [W m-1 K-1].
    coefficient : float
        Coefficient C of the heat flux law [1], 0.089 for a free surface.
    density : float
        Density of the melt rho [kg m-3].
    heat_capacity : float
        Isobaric heat capacity of the melt cp [J kg-1 K-1].
    expansivity : float
        Thermal expansivity of the melt alpha [K-1].

    Returns
    -------
    float
        Layer thickness d [m].

    Raises
    ------
    RuntimeError
        If the input gives no finite thickness above 0, or a quantity other than the flux is
        not above 0.
    """
    melt = (density, heat_capacity, expansivity, viscosity, conductivity)
    denominator = coefficient**3 * density**2 * heat_capacity * expansivity * gravity
    denominator *= max(flux, SURFACE_LAYER_FLUX_MIN)
    thickness = math.nan
    if math.isfinite(flux) and all(x > 0.0 for x in (*melt, coefficient, gravity, denominator)):
        thickness = math.sqrt(conductivity) * (viscosity / denominator) ** 0.25
    if not 0.0 < thickness < math.inf:
        raise RuntimeError(
            'The surface layer has no thickness for a heat loss of '
            f'{flux:.6g} W m-2, a melt viscosity of {viscosity:.6g} Pa s and a gravity of '
            f'{gravity:.6g} m s-2.'
        )
    return thickness


def update_surface_skin(
    config: Config, hf_row: dict, hf_all: pd.DataFrame | None = None
) -> str:
    """Write the skin thickness and conductivity for this iteration into `hf_row`.

    This is the only writer of the two columns, which every atmosphere module reads.
    Numeric config values are written as they are. With 'convection' the thickness
    follows from the viscosity of the melt at ``T_magma`` and ``P_surf`` and from ``F_atm`` of
    the last converged atmosphere solve in ``hf_all``, see ``convective_layer_thickness``;
    before the first one, from ``F_atm`` of the row before, or from the guess of the start in
    the first row. With 'saturation' the condensate layers are stacked in series,
    d = sum(d_i) and k = d / sum(d_i / k_i), and a stack with a resistance d / k below
    SKIN_RESISTANCE_MIN writes zeros (a fixed surface).

    Sets:
     - ``hf_row['boundary_layer_conductivity']`` [W m-1 K-1]
     - ``hf_row['boundary_layer_thickness']`` [m]

    Parameters
    ----------
    config : Config
        PROTEUS configuration, read for the kind of the skin and the melt viscosity.
    hf_row : dict
        Current helpfile row. 'convection' reads ``F_atm`` [W m-2] of the row before and
        ``gravity`` [m s-2], 'saturation' the inputs of `condensate_layer_thickness`.
    hf_all : pandas.DataFrame, optional
        Committed rows, read for ``atm_converged`` and ``F_atm`` with 'convection'; None in the
        first row.

    Returns
    -------
    str
        The surface state used by the atmosphere module.
    """

    atm = config.atmos_clim
    if atm.surface_d == 'convection':
        state, k_tot = atm.surf_state, float(atm.surface_k)
        pressure = hf_row['P_surf'] * 1e5  # bar to Pa
        if pressure < 0 and config.interior_energetics.melt_viscosity != 'constant':
            raise RuntimeError(f'Negative surface pressure of {pressure} Pa.')
        viscosity = float(melt_viscosity(config, hf_row['T_magma'], pressure))
        converged = [] if hf_all is None else hf_all['F_atm'][hf_all['atm_converged'] == 1.0]
        flux = float(converged.iloc[-1] if len(converged) else hf_row['F_atm'])
        d_tot = convective_layer_thickness(
            flux,
            viscosity,
            float(hf_row['gravity']),
            k_tot,
            atm.surface_convection_coefficient,
        )
        log.info(
            'Surface skin from convection: d = %.3e m at F = %.3e W m-2, %.3g Pa s',
            d_tot,
            flux,
            viscosity,
        )

    elif atm.surface_d != 'saturation':
        state, d_tot, k_tot = atm.surf_state, float(atm.surface_d), float(atm.surface_k)

    else:
        # sum thickness and thermal resistance over the condensate stack
        thickness = condensate_layer_thickness(hf_row)
        d_sum = sum(thickness.values())
        resistance = sum(d_c / condensate_conductivity[c] for c, d_c in thickness.items())

        # a negligible stack (or none) leaves the surface fixed
        state, d_tot, k_tot = 'fixed', 0.0, 0.0
        if resistance >= SKIN_RESISTANCE_MIN:
            state, d_tot, k_tot = 'skin', d_sum, d_sum / resistance

        # inform
        log.info(
            'Surface skin from sat: %s, d = %.3e m, k = %.3e W m-1 K-1', state, d_tot, k_tot
        )

    # set values and return the skin state
    hf_row['boundary_layer_conductivity'] = k_tot
    hf_row['boundary_layer_thickness'] = d_tot
    return state


def effective_surf_state(config: Config, hf_row: dict) -> str:
    """Surface state for this iteration: 'fixed' while a saturation skin is absent."""
    if not (config.atmos_clim.surface_d == 'saturation'):
        return config.atmos_clim.surf_state
    return 'skin' if hf_row['boundary_layer_thickness'] > 0 else 'fixed'


def assert_skin_carries_flux(dirs: dict, hf_row: dict, flux: float, limit: float) -> None:
    """Stop the run if the skin does not carry the flux of a converged atmosphere solve.

    Parameters
    ----------
    dirs : dict
        Directories of the run; a failed check writes status 22 there.
    hf_row : dict
        Current helpfile row after the atmosphere step: ``T_magma`` and ``T_surf`` [K],
        ``boundary_layer_thickness`` [m] and ``boundary_layer_conductivity`` [W m-1 K-1].
    flux : float
        Net upward flux at the surface that the atmosphere module solved [W m-2], before
        ``planet.prevent_warming`` limits ``F_atm``.
    limit : float
        Largest difference to the skin flux that the solver of the module accepts [W m-2].

    Raises
    ------
    RuntimeError
        If the two fluxes differ by more than the limit, or a value is not finite.
    """
    conductance = hf_row['boundary_layer_conductivity'] / hf_row['boundary_layer_thickness']
    skin_flux = conductance * (hf_row['T_magma'] - hf_row['T_surf'])
    if not abs(skin_flux - flux) <= limit < math.inf:
        UpdateStatusfile(dirs, 22)
        raise RuntimeError(
            f'The surface layer does not carry the atmosphere flux: it conducts {skin_flux:.6g} '
            f'W m-2, the atmosphere takes {flux:.6g} W m-2, and the limit is {limit:.3g} W m-2.'
        )


def agni_sol_type(config: Config, hf_row: dict) -> int:
    """AGNI surface boundary condition code for this iteration."""
    if not (config.atmos_clim.surface_d == 'saturation'):
        return int(config.atmos_clim.surf_state_int)
    return surf_state_to_int(effective_surf_state(config, hf_row))
