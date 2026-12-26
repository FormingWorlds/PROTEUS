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

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

# The Jacobian comes from the central differences of the AGNI solver, with its default step and
# relaxation arguments; the last call puts the column back to its solution.
_JULIA = """
module ProteusFluxSlope
import AGNI, LinearAlgebra
const S = AGNI.solver.solve_energy

"Change of the surface temperature per kelvin of magma temperature, NaN without a usable matrix."
function surface_share(atmos; oceans, chem, rainout, latent, convect, sens, cond)
    n = atmos.nlev_c + 1
    x = Float64[atmos.tmp[1:n-1]; atmos.tmp_surf]
    J, r = zeros(n, n), zeros(n)
    ok, code = Ref(true), Ref(first(instances(S.STATUSCODE)))
    done = S._calc_jac_res!(atmos, copy(x), J, r, true, 2, fill(true, n), 2, oceans, chem,
                            rainout, latent, convect, sens, cond, true, 1.0, 5.0, ok, code,
                            1e-4, 1e-5, false)
    S._fev!(atmos, copy(x), r, 2, oceans, chem, rainout, latent, convect, sens, cond, true, 1.0,
            ok, code)
    done && ok[] || return NaN
    e = zeros(n)
    e[end] = atmos.skin_k / atmos.skin_d
    try
        return (J \\ e)[end]
    catch err
        err isa LinearAlgebra.SingularException || rethrow()
        return NaN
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


def _column_slope(atmos, config: Config) -> float:
    """Slope at a fixed layer thickness [W m-2 K-1] from the converged AGNI column, or NaN."""
    agni = config.atmos_clim.agni
    share = float(
        _surface_share()(
            atmos,
            oceans=agni.oceans,
            chem=agni.chemistry == 'eq',
            rainout=agni.rainout,
            latent=agni.latent_heat,
            convect=agni.convection,
            sens=agni.sens_heat,
            cond=agni.conduction,
        )
    )
    return float(atmos.skin_k / atmos.skin_d) * (1.0 - min(max(share, 0.0), 1.0))


def black_body_slope(row: dict, config: Config) -> float:
    """Slope [W m-2 K-1] of a surface without gas: 4 F_olr / T_surf in series with the layer.

    Parameters
    ----------
    row : dict
        ``F_olr`` [W m-2], ``T_surf`` [K] and ``boundary_layer_thickness`` [m] of a solved row.
    config : Config
        Configuration, read for the conductivity and the kind of the layer.
    """
    conductance = float(config.atmos_clim.surface_k) / float(row['boundary_layer_thickness'])
    if config.atmos_clim.surface_d == 'convection':
        conductance *= 4.0 / 3.0
    slope = 4.0 * float(row['F_olr']) / float(row['T_surf'])
    return slope * conductance / (slope + conductance)


def solved_flux_slope(atmos, config: Config, hf_row: dict, output: dict) -> float:
    """Slope of the net flux of an AGNI solve with the magma temperature.

    Parameters
    ----------
    atmos : AGNI.atmosphere.Atmos_t
        Column after the solve.
    config : Config
        Configuration, read for the settings of AGNI and the kind of the layer.
    hf_row : dict
        Current helpfile row, which still holds ``F_atm_slope`` and ``F_atm_T_magma`` of the row
        before.
    output : dict
        Output of the solve: ``F_olr`` [W m-2], ``T_surf`` [K], ``agni_converged`` and
        ``atm_nonphysical``.

    Returns
    -------
    float
        Slope [W m-2 K-1], 0 or above. Without gas the slope of a black body, which is exact
        there. Where the column gives no slope (it did not converge, or its matrix is singular),
        the slope of the row before, else that of a black body.

    Notes
    -----
    A layer from convection gets thinner as its flux rises, F ~ (T_magma - T_surf)^(4/3), so its
    conductance is 4/3 k/d and not k/d. With ``1/s = 1/s_column - 1/G + 3/(4 G)`` the slope is
    ``s_column / (1 - s_column / (4 G))``.
    """
    black_body = black_body_slope({**hf_row, **output}, config)
    if bool(atmos.transparent):
        return black_body
    slope = math.nan
    if output['agni_converged'] and not output['atm_nonphysical']:
        slope = _column_slope(atmos, config)
        if config.atmos_clim.surface_d == 'convection':
            slope /= 1.0 - slope * float(atmos.skin_d / atmos.skin_k) / 4.0
    if math.isfinite(slope):
        return slope
    before = float(hf_row['F_atm_T_magma']) > 0.0
    slope = float(hf_row['F_atm_slope']) if before else black_body
    log.warning(
        'No slope from this atmosphere column; %.4g W m-2 K-1 from %s',
        slope,
        'the row before' if before else 'a black body',
    )
    return slope


def first_heat_loss(row: dict) -> float:
    """Heat loss [W m-2] at the start of the step after a row: ``F_atm``, moved along its slope
    to the ``T_magma`` of the row where the row holds the law (``F_atm_T_magma`` above 0)."""
    flux, T_ref = float(row['F_atm']), float(row.get('F_atm_T_magma', 0.0))
    if T_ref > 0.0:
        flux += float(row['F_atm_slope']) * (float(row['T_magma']) - T_ref)
    return flux
