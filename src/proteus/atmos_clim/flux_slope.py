"""Temperature derivative of the heat flux of an AGNI column at fixed composition."""

from __future__ import annotations

import math
from functools import cache

# The Jacobian comes from the central differences of the AGNI solver at the composition of the
# solution. The notes of ``lid_column_tangent`` give the reason for the step.
_JULIA = """
module ProteusFluxSlope
import AGNI, LinearAlgebra
const S = AGNI.solver.solve_energy

"Half the distance between 2 nodes of the Planck table at `T` [K], relative to the temperature."
function half_node(planck, T)
    planck.l_planck_tbl || return 2.3e-3  # a polynomial has no nodes; as in the table of AGNI
    nodes = planck.t_ref_planck .* planck.theta_planck_tbl[0:planck.n_deg_fit]
    k = clamp(searchsortedlast(nodes, T), 1, length(nodes) - 1)
    return tanh(log(nodes[k+1] / nodes[k]) / 2)
end

"Change of the surface temperature per kelvin of magma temperature, NaN without a usable matrix."
function surface_share(atmos; latent, convect, sens, cond)
    # AGNI takes these by position; with sol_type 2 the unknowns end with T_surf
    central, order, sol_type, deep = true, 2, 2, true
    oceans, chem, rainout = false, false, false  # AGNI reads them only with compose_jac
    easy_sf, compose_jac = 1.0, false
    fd_rel, fd_abs = half_node(atmos.spectrum.Planck, atmos.tmp_surf), 0.0
    tmp_pad = Inf  # it only caps the step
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


def lid_column_tangent(atmos, agni, output: dict) -> tuple[float, float]:
    """Return dF/dT_melt [W m-2 K-1] and dT_surf/dT_melt [1] for the lid.

    Parameters
    ----------
    atmos : AGNI.atmosphere.Atmos_t
        Converged column with the effective conductance G of the lid and open skin.
    agni : object
        Transport settings of the atmosphere solve.
    output : dict
        Solved surface temperature [K] and outgoing radiation [W m-2].

    Notes
    -----
    Only the last residual F - G (T_melt - T_surf) contains T_melt. Its Jacobian
    gives the surface share q = G [J^-1]_nn and the slope G (1 - q).
    SOCRATES interpolates the Planck function linearly between temperatures that AGNI spaces
    evenly in log T (6.8 K apart at 1490 K). A step of half this spacing puts the 2 ends of the
    central difference at the same relative place in neighbouring intervals, where the leading
    interpolation errors cancel. What remains comes from the change of the interval width and of
    the curvature with temperature. A small step near a node can make the slope of the surface
    too large by a factor of 2, because the ground and the lowest cell exchange about 1e5 times
    more heat per kelvin than the column loses. The spacing is read at the surface temperature
    from the spectral file in use, whose nodes can differ from those of AGNI.
    A transparent column has the black body slope in series with G.
    A share of zero marks an unavailable derivative. A share of one gives a
    measured slope of zero.
    """
    d = float(atmos.skin_d)
    if not 0.0 < d < math.inf:
        return 0.0, 0.0
    g = float(atmos.skin_k) / d
    if not 0.0 < g < math.inf:
        return 0.0, 0.0
    if atmos.transparent:
        t, olr = output['T_surf'], output['F_olr']
        if not (0.0 < t < math.inf and 0.0 <= olr < math.inf):
            return 0.0, 0.0
        share = g / (g + 4.0 * olr / t)
    elif agni.solve_energy:
        share = float(
            _surface_share()(
                atmos,
                latent=agni.latent_heat,
                convect=agni.convection,
                sens=agni.sens_heat,
                cond=agni.conduction,
            )
        )
    else:
        return 0.0, 0.0
    if not math.isfinite(share) or share == 0.0:
        return 0.0, 0.0
    if 1.0 < share <= 1.0 + 1.0e-9:
        share = 1.0
    return g * (1.0 - share), share
