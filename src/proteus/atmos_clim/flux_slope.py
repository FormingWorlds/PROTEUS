"""Slope of the atmosphere heat flux with the temperature of the melt below the surface layer.

With ``interior_energetics.surface_flux_law = 'follow'`` the interior loses
``F_atm + F_atm_slope * (T - F_atm_T_magma)`` [W m-2] inside a step, with T the surface
temperature of the mantle. This module gives the slope of a solved column. A row with the held
flux has ``F_atm_T_magma = 0``.

A layer of conductance ``G = k / d`` [W m-2 K-1] joins the melt and the outer surface. The last
residual of the AGNI column is ``F - G (T_magma - T_surf)``, and no other residual holds
T_magma. So ``J dx = G dT_magma e_n`` at the solution, with J the Jacobian of the residuals and
e_n the unit vector of the last one, and ``dT_surf / dT_magma = G [J^-1]_nn``. The slope is
``G (1 - G [J^-1]_nn)``, between 0 and G, at a fixed composition of the gas.
"""

from __future__ import annotations

import logging
import math
from functools import cache
from typing import TYPE_CHECKING

from proteus.utils.constants import SURFACE_LAYER_FLUX_MIN
from proteus.utils.melt_viscosity import melt_viscosity_change

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

# Change of T_magma [K] in which a flux that follows the surface counts as settled
SETTLED_DT_MAGMA = 1.0

# Largest distance of T_magma from the temperature of a solved flux: as a share of that
# temperature, and of the change that takes the line to zero. The line of a black body, or of a
# layer from convection above one, is then within 9 % of its flux.
REFERENCE_DISTANCE_MAX = 0.1
REFERENCE_LINE_SHARE_MAX = 0.4

# Change of T_magma [K] that a step may always make. The flux goes to zero at the balance with the
# star, and without this limit so would the length of a step.
LINE_CHANGE_MIN = 5.0

# Distance [K] at which a line is always used. A row that keeps its heat loss over the shortest
# step is up to 5 % more than LINE_CHANGE_MIN away: the solver may pass the end of a step so far.
REFERENCE_CHANGE_MIN = 5.5

# The Jacobian comes from the central differences of the AGNI solver, with its default step and
# relaxation arguments, at the composition of the solution.
_JULIA = """
module ProteusFluxSlope
import AGNI, LinearAlgebra
const S = AGNI.solver.solve_energy

"Change of the surface temperature per kelvin of magma temperature, NaN without a usable matrix."
function surface_share(atmos; latent, convect, sens, cond)
    # AGNI takes these by position; with sol_type 2 the unknowns end with T_surf
    central, order, sol_type, deep = true, 2, 2, true
    oceans, chem, rainout = false, false, false  # AGNI reads them only with compose_jac
    easy_sf, tmp_pad, fd_rel, fd_abs, compose_jac = 1.0, 5.0, 1e-4, 1e-5, false
    n = atmos.nlev_c + 1
    x = Float64[atmos.tmp[1:n-1]; atmos.tmp_surf]
    J, r = zeros(n, n), zeros(n)
    ok, code = Ref(true), Ref(first(instances(S.STATUSCODE)))
    try
        done = S._calc_jac_res!(atmos, copy(x), J, r, central, order, fill(true, n), sol_type,
                                oceans, chem, rainout, latent, convect, sens, cond, deep,
                                easy_sf, tmp_pad, ok, code, fd_rel, fd_abs, compose_jac)
        done && ok[] && all(isfinite, J) || return NaN
        e = zeros(n)
        e[end] = atmos.skin_k / atmos.skin_d
        return (J \\ e)[end]
    catch err
        # numbers without a solution; an error of the call itself has to stop the run
        err isa Union{DomainError, InexactError, LinearAlgebra.SingularException} || rethrow()
        return NaN
    finally
        # back to the solution; the solver ends with radtrans! too, for the contribution function
        S._fev!(atmos, copy(x), r, sol_type, oceans, chem, rainout, latent, convect, sens, cond,
                deep, easy_sf, ok, code)
        AGNI.energy.radtrans!(atmos, true, calc_cf=true)
    end
end
end
ProteusFluxSlope.surface_share
"""


@cache
def _surface_share():
    """The Julia function of ``_JULIA``, compiled at its first use in the process."""
    from juliacall import Main as jl

    return jl.seval(_JULIA)


def _layer_thins(row: dict, config: Config) -> bool:
    """True where the layer gets thinner as the net flux ``F_atm`` [W m-2] of the row rises: with a
    layer from convection, above the flux at which its thickness is held."""
    return config.atmos_clim.surface_d == 'convection' and row['F_atm'] > SURFACE_LAYER_FLUX_MIN


def _viscosity_factor(row: dict, config: Config) -> float:
    """Factor on the slope, 0 or above, for a layer that gets thinner as hotter magma gets less viscous.

    Convection gives ``d ~ (eta / F)^(1/4)``. With ``F = (k / d) (T_magma - T_surf)`` the change of
    the viscosity eta multiplies the slope at a fixed eta by
    ``1 - (T_magma - T_surf) / 4 * d(ln eta)/dT``. ``row`` holds ``T_magma`` and ``T_surf`` [K] and
    ``P_surf`` [bar]; a constant viscosity gives 1 and reads none of them. A stored row without
    a finite pressure and a finite ``T_magma`` above 0 K gives NaN.
    """
    if (
        config.atmos_clim.surface_d != 'convection'
        or config.interior_energetics.melt_viscosity == 'constant'
    ):
        return 1.0
    T_magma, pressure = float(row['T_magma']), float(row['P_surf']) * 1e5  # bar to Pa
    if not (0.0 < T_magma < math.inf and math.isfinite(pressure)):
        return math.nan
    drop = T_magma - float(row['T_surf'])
    return max(0.0, 1.0 - drop / 4.0 * melt_viscosity_change(config, T_magma, pressure))


def _column_slope(atmos, config: Config, solve: dict) -> float:
    """Slope [W m-2 K-1] from the converged AGNI column, or NaN without a usable matrix.

    Notes
    -----
    A layer from convection gets thinner as its flux rises, F ~ (T_magma - T_surf)^(4/3), so its
    conductance is 4/3 k/d and not k/d. With s_column the slope at a fixed thickness and
    ``1/s = 1/s_column - 1/G + 3/(4 G)`` the slope is ``s_column / (1 - s_column / (4 G))``.
    :func:`_viscosity_factor` adds the change of the melt viscosity.
    """
    agni = config.atmos_clim.agni
    share = float(
        _surface_share()(
            atmos,
            latent=agni.latent_heat,
            convect=agni.convection,
            sens=agni.sens_heat,
            cond=agni.conduction,
        )
    )
    if share < -0.01 or share > 1.01:
        log.warning('The surface takes %.4g of a change of T_magma, outside 0 to 1', share)
    # above 1 a hotter planet radiates less; below 0 or without a number the matrix is wrong
    if not -0.01 <= share < math.inf:
        return math.nan
    conductance = float(atmos.skin_k / atmos.skin_d)
    slope = conductance * (1.0 - min(max(share, 0.0), 1.0))
    if _layer_thins(solve, config):
        slope /= 1.0 - slope / (4.0 * conductance)
    return slope * _viscosity_factor(solve, config)


def black_body_slope(row: dict, config: Config) -> float:
    """Slope [W m-2 K-1] of a surface without gas: 4 F_olr / T_surf in series with the layer.

    Parameters
    ----------
    row : dict
        ``F_atm`` and ``F_olr`` [W m-2], ``T_surf`` [K] and ``boundary_layer_thickness`` [m] of a
        solved row. A surface without a temperature or a finite outgoing flux has the slope 0.
    config : Config
        Configuration, read for the conductivity and the kind of the layer. A layer from
        convection with a viscosity that changes with temperature also reads ``T_magma`` [K] and
        ``P_surf`` [bar] of the row.
    """
    if not (0.0 < row['F_olr'] < math.inf and row['T_surf'] > 0.0):
        return 0.0
    resistance = float(row['boundary_layer_thickness']) / float(config.atmos_clim.surface_k)
    if _layer_thins(row, config):
        resistance *= 0.75  # conductance 4/3 k/d, see _column_slope
    slope = 1.0 / (float(row['T_surf']) / (4.0 * float(row['F_olr'])) + resistance)
    return slope * _viscosity_factor(row, config)


def solved_flux_slope(atmos, config: Config, hf_row: dict, output: dict) -> float:
    """Slope of the net flux of an AGNI solve with the magma temperature.

    Parameters
    ----------
    atmos : AGNI.atmosphere.Atmos_t
        Column after the solve.
    config : Config
        Configuration, read for the settings of AGNI and the kind of the layer.
    hf_row : dict
        Current helpfile row, read for the ``T_magma`` [K] and ``P_surf`` [bar] of the solve and
        for the thickness of the layer under a black body.
    output : dict
        Output of the solve: ``F_atm`` and ``F_olr`` [W m-2], ``T_surf`` [K], ``agni_converged``
        and ``atm_nonphysical``.

    Returns
    -------
    float
        Slope [W m-2 K-1], 0 or above. Without gas the slope of a black body, which is exact
        there. Also where the column gives no slope, because it did not converge or its matrix is
        not usable: the slope of an older row belongs to another temperature.
    """
    solve = {**hf_row, **output}
    if output['agni_converged'] and not output['atm_nonphysical']:
        if bool(atmos.transparent):
            return black_body_slope(solve, config)
        slope = _column_slope(atmos, config, solve)
        if math.isfinite(slope):
            return slope
    slope = black_body_slope(solve, config)
    log.warning('No slope from this atmosphere column; %.4g W m-2 K-1 from a black body', slope)
    return slope


def line_change(flux: float, slope: float, share: float, least: float) -> float:
    """Change of T_magma [K] in which a line of ``slope`` [W m-2 K-1] takes the ``share`` of its
    ``flux`` [W m-2]: ``least`` [K] or more, infinite for a slope of 0, and NaN where the flux or
    the slope is not finite."""
    if not (math.isfinite(flux) and math.isfinite(slope)):
        return math.nan
    return max(share * abs(flux) / slope, least) if slope else math.inf


def near_reference(T_magma: float, T_ref: float, flux: float, slope: float) -> bool:
    """True where the line of ``slope`` [W m-2 K-1] through the ``flux`` [W m-2] at ``T_ref`` [K]
    holds at ``T_magma`` [K]."""
    distance = abs(T_magma - T_ref)
    return distance < REFERENCE_DISTANCE_MAX * T_ref and distance <= line_change(
        flux, slope, REFERENCE_LINE_SHARE_MAX, REFERENCE_CHANGE_MIN
    )


def follows_surface(row: dict) -> bool:
    """True where the row holds the law of a flux that follows the magma temperature."""
    return row.get('F_atm_T_magma', 0.0) > 0.0


def flux_law(row: dict, config: Config) -> tuple[float, float]:
    """Slope [W m-2 K-1] and reference temperature [K] of the flux after a solved row.

    A row that was written with the held flux has neither; its law is that of a black body at its
    ``T_magma``.
    """
    if follows_surface(row):
        return float(row['F_atm_slope']), float(row['F_atm_T_magma'])
    return black_body_slope(row, config), float(row['T_magma'])


def first_heat_loss(row: dict) -> float:
    """Heat loss [W m-2] at the start of the step after a row: ``F_atm``, moved along its slope
    to the ``T_magma`` of the row where the row holds the law."""
    flux = float(row['F_atm'])
    if follows_surface(row):
        flux += float(row['F_atm_slope']) * (
            float(row['T_magma']) - float(row['F_atm_T_magma'])
        )
    return flux
