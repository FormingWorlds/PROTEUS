from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import erf

from proteus.interior_energetics import rheology_paleos as rpal
from proteus.utils.constants import B_ein
from proteus.utils.helper import UpdateStatusfile

if TYPE_CHECKING:
    from proteus.config import Config
    from proteus.interior_energetics.common import Interior_t

log = logging.getLogger('fwl.' + __name__)


V_FLOOR = 1e-15  # floor of v and 1 - v in the bulk viscosity (finite and positive)

# Tides modules that solve the tidal response from the interior's elastic moduli
TIDES_WITH_MODULI = ('obliqua', 'lovepy')


def tides_read_moduli(config: Config) -> bool:
    """Whether the selected tides module reads the interior's elastic moduli."""
    return config.orbit.module in TIDES_WITH_MODULI


def tides_solve_two_phase(config: Config) -> bool:
    """Whether the tides solve the mush as a solid and a melt phase.

    Obliqua then takes ``bulk`` as the grain modulus and builds the saturated modulus
    from the drained frame; every other solver takes ``bulk`` as the layer's modulus.
    """
    from proteus.config._orbit import OBLIQUA_TWO_PHASE_SOLVERS

    if config.orbit.module != 'obliqua':
        return False
    ob = config.orbit.obliqua
    return ob.module_solid in OBLIQUA_TWO_PHASE_SOLVERS or (
        ob.module_fluid in OBLIQUA_TWO_PHASE_SOLVERS
    )


# ============================================================================
# Kervazo et al. (2021) fits
# ============================================================================


@dataclass
class rheo_t:
    dotl: float
    delta: float
    xi: float
    gamma: float
    phist: float


# Lookup parameters for rheological properties
#     Taken from Kervazo+21 (https://doi.org/10.1051/0004-6361/202039433), Table 3.
#     Their phi_* is the critical crystal fraction of Costa et al. (2009); the law below
#     takes the melt fraction, so phist is the critical melt fraction 1 - phi_*.
# The melt viscosity of the fit is 1 Pa s, whatever the configured melt viscosity is.
par_visc = rheo_t(1.0, 25.7, 1.17e-9, 5.0, 1.0 - 0.569)
# The melt shear modulus of the fit is 10 Pa, far below the 1e10 Pa commonly adopted for
# the unrelaxed melt shear modulus.
par_shear = rheo_t(10.0, 2.10, 7.08e-7, 5.0, 1.0 - 0.597)
# The three profiles collapse at different critical melt fractions.
par_bulk = rheo_t(1e9, 2.62, 0.102, 5.0, 1.0 - 0.712)


# Evaluate big Phi at a given layer
def _bigphi(phi: float, par: rheo_t):
    # Kervazo+21 Eq. 2
    return (1.0 - phi) / (1.0 - par.phist)


# Evaluate big F at a given layer
def _bigf(phi: float, par: rheo_t):
    # Kervazo+21 Eq. 3
    numer = np.pi**0.5 * _bigphi(phi, par) * (1.0 + _bigphi(phi, par) ** par.gamma)
    denom = 2.0 * (1.0 - par.xi)
    return (1.0 - par.xi) * erf(numer / denom)


# Evaluate rheological parameter at a given layer
def eval_rheoparam(phi: float, which: str, dirs: dict | None = None):
    # Kervazo+21 Eq. 1
    match which:
        case 'visc':
            par = par_visc
        case 'shear':
            par = par_shear
        case 'bulk':
            par = par_bulk
        case _:
            if dirs is not None:
                UpdateStatusfile(dirs, 20)  # generic error: not a parameter of the fits
            raise ValueError(f"Invalid rheological parameter '{which}'")
    # Evaluate parameter
    numer = 1.0 + _bigphi(phi, par) ** par.delta
    denom = (1.0 - _bigf(phi, par)) ** (B_ein * (1 - par.phist))
    return par.dotl * numer / denom


def update_viscosity_kervazo(interior_o: Interior_t, dirs: dict | None = None) -> None:
    """Set ``interior_o.visc`` from the melt fraction (the dummy interior's viscosity).
    Note: this overwrites the viscosity parameters in the config, see table above.
    """
    for i, p in enumerate(interior_o.phi):
        interior_o.visc[i] = eval_rheoparam(p, 'visc', dirs)


def update_rheology_kervazo(interior_o: Interior_t, dirs: dict | None = None) -> None:
    """Set the moduli and the bulk viscosity of the tides from the melt fraction.

    ``shear`` and ``bulk`` follow the fits of Kervazo et al. (2021), and the bulk viscosity
    is their Eq. 4, ``eta / phi`` on the current ``interior_o.visc``. The fits treat the
    mush as one phase and give no drained or melt bulk modulus, so those
    profiles are zero; the config refuses the two-phase Obliqua solvers that read them.
    """
    for i, p in enumerate(interior_o.phi):
        interior_o.shear[i] = eval_rheoparam(p, 'shear', dirs)
        interior_o.bulk[i] = eval_rheoparam(p, 'bulk', dirs)
    # one-phase fits: no two-phase moduli
    n_lev = len(interior_o.phi)
    interior_o.bulkd = np.zeros(n_lev)
    interior_o.bulk_liq = np.zeros(n_lev)

    # Kervazo+21 Eq. 4
    interior_o.bulk_visc = np.asarray(interior_o.visc, float) / (
        np.maximum(np.asarray(interior_o.phi, float), V_FLOOR)
    )


# ============================================================================
# common functions of the mush moduli
# ============================================================================


def volume_fraction(phi, rho_sol, rho_liq):
    """Melt volume fraction from the melt mass fraction and the phase densities."""
    phi = np.clip(np.asarray(phi, float), 0.0, 1.0)
    return phi * rho_sol / (phi * rho_sol + (1.0 - phi) * rho_liq)


def interior_porosity(interior_o) -> np.ndarray:
    """Melt volume fraction of each layer, from the interior's own phase densities.

    Uses the solid and melt densities at the phase boundary where the interior exports
    them (Aragog), averaged from the basic nodes to the layers; otherwise (SPIDER, dummy)
    the melt mass fraction stands in for it.
    """
    phi = np.clip(np.asarray(interior_o.phi, float), 0.0, 1.0)
    rs, rl = (getattr(interior_o, k, None) for k in ('rho_solid_b', 'rho_melt_b'))
    if rs is None or rl is None:
        return phi
    rs, rl = np.asarray(rs, float), np.asarray(rl, float)
    ok = rs.shape == rl.shape == (phi.size + 1,) and np.all(np.isfinite(rs) & (rs > 0))
    if not (ok and np.all(np.isfinite(rl) & (rl > 0))):
        log.warning('Phase-boundary densities unusable; melt mass fraction used as porosity')
        return phi
    return volume_fraction(phi, 0.5 * (rs[1:] + rs[:-1]), 0.5 * (rl[1:] + rl[:-1]))


def bulk_viscosity(eta, v):
    """Bulk (compaction) viscosity [Pa s], ``zeta = (4/3) eta (1 - v) / v``.

    Prud'homme and Bird (1978, J. Non-Newtonian Fluid Mech. 3, 261), as given by Simpson,
    Spiegelman and Weinstein (2010, eq. 11b).
    """
    v = np.asarray(v, float)
    return (
        4.0
        / 3.0
        * np.asarray(eta, float)
        * np.maximum(1.0 - v, V_FLOOR)
        / np.maximum(v, V_FLOOR)
    )


def hs_shear_bounds(v, kappa_sol, mu_sol, kappa_liq, mu_liq):
    """Hashin-Shtrikman (1963) shear bounds [Pa] for solid with melt fraction ``v``."""
    kappa_sol, mu_sol, kappa_liq, mu_liq = (
        np.asarray(x, float) for x in (kappa_sol, mu_sol, kappa_liq, mu_liq)
    )
    delta = mu_sol - mu_liq
    a_liq = 6.0 * (kappa_liq + 2.0 * mu_liq) / (5.0 * mu_liq * (3.0 * kappa_liq + 4.0 * mu_liq))
    a_sol = 6.0 * (kappa_sol + 2.0 * mu_sol) / (5.0 * mu_sol * (3.0 * kappa_sol + 4.0 * mu_sol))
    lo = mu_liq + (1.0 - v) * delta / (1.0 + a_liq * v * delta)
    hi = mu_sol - v * delta / (1.0 - a_sol * (1.0 - v) * delta)
    return lo, hi


def hs_void_upper(v, kappa_sol, mu_sol):
    """Hashin-Shtrikman upper bounds [Pa] on the bulk and shear moduli with empty pores."""
    zeta = mu_sol / 6.0 * (9.0 * kappa_sol + 8.0 * mu_sol) / (kappa_sol + 2.0 * mu_sol)
    kappa = 4.0 * kappa_sol * mu_sol * (1.0 - v) / (4.0 * mu_sol + 3.0 * v * kappa_sol)
    return kappa, mu_sol * (1.0 - v) * zeta / (zeta + v * mu_sol)


# ============================================================================
# Modified Voigt (nur) for the crystal-melt mush
# ============================================================================


def liquidus_temperature(pres) -> np.ndarray:
    """Liquidus temperature [K] at ``pres`` [Pa] for a PALEOS mantle.

    The Nur profile requires a PALEOS mantle EOS, for which the run's melting curves use
    the Zalmoxis ``'PALEOS-liquidus'`` (Belonoshko et al. 2005 below 2.55 GPa, Fei et al.
    2021 above; see ``load_zalmoxis_solidus_liquidus_functions``), so the crystals are
    capped at the same curve the interior melts on.
    """
    from zalmoxis.melting_curves import get_melting_curve_function

    liquidus = get_melting_curve_function('PALEOS-liquidus')
    return np.asarray(liquidus(np.asarray(pres, float)), float).reshape(np.shape(pres))


def nur_critical_volume_fraction(config: Config, dirs: dict | None = None) -> float:
    """Configured critical melt volume fraction for the Nur model.

    The value is deliberately required when ``rheology_elastic_prf='nur'``: a sandstone
    value should not silently be assumed to apply to a crystal-melt mush.
    """
    rh = config.interior_energetics.rheology
    value = getattr(rh, 'nur_critical_melt_volume_fraction', None)
    if value is None:
        if dirs is not None:
            UpdateStatusfile(dirs, 20)  # configuration error
        raise ValueError(
            'Set interior_energetics.rheology.nur_critical_melt_volume_fraction '
            "(melt volume fraction in (0, 1)) when rheology_elastic_prf='nur'"
        )
    value = float(value)
    if not np.isfinite(value) or not 0.0 < value < 1.0:
        if dirs is not None:
            UpdateStatusfile(dirs, 20)  # configuration error
        raise ValueError('nur_critical_melt_volume_fraction must lie strictly between 0 and 1')
    return value


def _check_nur_inputs(em: dict, v_crit: float, dirs: dict | None = None) -> float:
    """Validate the critical fraction and the end members of the Nur model."""
    v_crit = float(v_crit)
    if not np.isfinite(v_crit) or not 0.0 < v_crit < 1.0:
        if dirs is not None:
            UpdateStatusfile(dirs, 20)  # configuration error
        raise ValueError('v_crit must lie strictly between 0 and 1')
    for name in ('rho_sol', 'rho_liq', 'kappa_sol', 'mu_sol', 'kappa_liq', 'mu_liq'):
        # NaN here means the layer's (P, T) fell where the PALEOS tables have no data
        if not np.all(np.isfinite(em[name]) & (np.asarray(em[name]) > 0.0)):
            if dirs is not None:
                UpdateStatusfile(dirs, 21)  # interior model error
            raise ValueError(f'Nur rheology: end member {name} missing or not positive')
    return v_crit


def _nur_shear(v, v_crit: float, em: dict):
    """Shear modulus [Pa] of the critical-porosity model with a finite melt shear modulus."""
    k_s, mu_s, k_l, mu_l = em['kappa_sol'], em['mu_sol'], em['kappa_liq'], em['mu_liq']
    lo, hi = hs_shear_bounds(v, k_s, mu_s, k_l, mu_l)
    mu_c, _ = hs_shear_bounds(v_crit, k_s, mu_s, k_l, mu_l)
    x = np.clip(v / v_crit, 0.0, 1.0)
    below = (1.0 - x) * mu_s + x * mu_c
    return np.clip(np.where(v < v_crit, below, lo), lo, hi)


def nur_effective_moduli(phi, em: dict, v_crit: float, dirs: dict | None = None) -> dict:
    """Saturated effective moduli of the modified Voigt bound of Nur et al. (1998, p. 361)."""
    v_crit = _check_nur_inputs(em, v_crit, dirs)
    k_s, k_l = em['kappa_sol'], em['kappa_liq']
    v = volume_fraction(phi, em['rho_sol'], em['rho_liq'])
    k_at_crit = 1.0 / ((1.0 - v_crit) / k_s + v_crit / k_l)
    x = np.clip(v / v_crit, 0.0, 1.0)
    k_below = (1.0 - x) * k_s + x * k_at_crit
    k_reuss = 1.0 / ((1.0 - v) / k_s + v / k_l)
    k_eff = np.where(v <= v_crit, k_below, k_reuss)
    return {
        'bulk': np.asarray(k_eff, float),
        'shear': np.asarray(_nur_shear(v, v_crit, em), float),
    }


def nur_framework_moduli(phi, em: dict, v_crit: float, dirs: dict | None = None) -> dict:
    """Nur critical-porosity model as drained-frame inputs for the tidal code."""
    v_crit = _check_nur_inputs(em, v_crit, dirs)
    v = volume_fraction(phi, em['rho_sol'], em['rho_liq'])
    frame = np.maximum(1.0 - v / v_crit, 0.0)
    # Avoid a tiny positive frame modulus when round-off leaves v infinitesimally below v_c.
    frame = np.where(v >= v_crit * (1.0 - 1e-12), 0.0, frame)
    k_hi, _ = hs_void_upper(v, em['kappa_sol'], em['mu_sol'])
    return {
        'shear': np.asarray(_nur_shear(v, v_crit, em), float),
        'bulkd': np.asarray(np.minimum(em['kappa_sol'] * frame, k_hi), float),
        'bulk': np.asarray(em['kappa_sol'], float),
    }


def update_rheology_nur(
    interior_o: Interior_t, config: Config, dirs: dict | None = None
) -> None:
    """Set moduli with the Nur critical-porosity framework model.

    ``bulk`` is the grain modulus for the two-phase Obliqua solvers and the saturated
    modulus of the modified Voigt bound for the one-phase solvers and LovePy.

    The viscosity itself remains supplied by the selected interior viscosity law. The
    resulting ``bulk_visc`` is computed from that viscosity
    and the local melt volume fraction.
    """
    # Solid and melt end members at each layer's own (P, T); the tables are parsed once
    # per process and cached on disk, so this is cheap on every coupling step.
    paths = rpal.table_paths(dirs)
    mush = rpal.load_mush(paths['solid'], paths['liquid'], dirs=dirs)
    # Crystals cannot be hotter than the liquidus: a fully molten layer takes the solid at
    # the liquidus instead of near the solid table's stability edge, where mu collapses
    t_liq = liquidus_temperature(interior_o.pres)
    em = mush.endmembers(interior_o.pres, interior_o.temp, t_solid_max=t_liq)

    # Drained frame, grain and melt bulk moduli plus the suspension shear modulus
    v_crit = nur_critical_volume_fraction(config, dirs)
    out = nur_framework_moduli(interior_o.phi, em, v_crit, dirs)
    interior_o.shear = out['shear']
    if tides_solve_two_phase(config):
        interior_o.bulk = out['bulk']  # grain modulus; the solver adds the melt
    else:
        # one-phase solvers take the layer's saturated (undrained) modulus
        interior_o.bulk = nur_effective_moduli(interior_o.phi, em, v_crit, dirs)['bulk']
    interior_o.bulkd = out['bulkd']
    interior_o.bulk_liq = np.asarray(em['kappa_liq'], float)

    # The interior's melt fraction phi is by mass; the bulk viscosity and the undrained
    # (Gassmann) modulus that Obliqua builds need the melt volume fraction.
    v = volume_fraction(interior_o.phi, em['rho_sol'], em['rho_liq'])
    interior_o.porosity = np.asarray(v, float)  # the melt fraction the tidal module takes
    interior_o.bulk_visc = bulk_viscosity(interior_o.visc, v)


# ============================================================================
# Warnings at the start of a run
# ============================================================================


def viscous_critical_melt_fraction(config: Config) -> tuple[float, str]:
    """Melt fraction by which the interior viscosity has dropped to its melt branch, and
    where it comes from.

    The dummy interior uses the Kervazo et al. (2021) viscosity fit, whose critical melt
    fraction is ``par_visc.phist``. The other interiors blend the viscosity across
    ``rfront_loc`` with the width ``rfront_wid`` (``phase_transition_width`` for the
    boundary module), so the transition is complete near centre plus width.
    """
    ie = config.interior_energetics
    if ie.module == 'dummy':
        return float(par_visc.phist), 'the Kervazo et al. (2021) viscosity fit'
    if ie.module == 'boundary':
        return float(ie.rfront_loc + ie.phase_transition_width), (
            'rfront_loc + phase_transition_width'
        )
    return float(ie.rfront_loc + ie.rfront_wid), 'rfront_loc + rfront_wid'


def rigidity_critical_melt_fraction(config: Config) -> tuple[float | None, str]:
    """Melt fraction at which the elastic moduli lose the crystal framework, and where it
    comes from: the Nur critical melt volume fraction, or the critical melt fraction of the
    Kervazo et al. (2021) shear fit. None without elastic moduli."""
    prf = config.interior_energetics.rheology_elastic_prf
    if prf == 'nur':
        value = config.interior_energetics.rheology.nur_critical_melt_volume_fraction
        return (None if value is None else float(value)), 'nur_critical_melt_volume_fraction'
    if prf == 'kervazo':
        return float(par_shear.phist), 'the Kervazo et al. (2021) shear fit'
    return None, ''


def warn_tidal_rheology(config: Config) -> list[str]:
    """Warn at the start of a run about the elastic moduli the tides take.

    Only for the tides modules that read the moduli. With the Kervazo fits, warns that
    their melt shear modulus is the relaxed one. For any profile, warns when the viscous
    transition lies above the melt fraction at which the moduli lose the crystal
    framework: the viscosity rises steeply as the crystals approach maximum packing (a
    critical melt fraction near 0.45, Costa et al. 2009), while a connected crystal
    network keeps a finite rigidity below maximum packing, up to a melt fraction near 0.6
    (Mader et al. 2013; Saar et al. 2001). Returns the warnings.
    """
    if config.orbit.module not in TIDES_WITH_MODULI:
        return []
    messages = []
    if config.interior_energetics.rheology_elastic_prf == 'kervazo':
        messages.append(
            'Tidal elastic moduli from the Kervazo et al. (2021) fits: their melt shear '
            f'modulus is {par_shear.dotl:.0f} Pa, the relaxed modulus, while the '
            'viscoelastic laws of the tides take the unrelaxed modulus, which levels off '
            'near 1e10 Pa. Partially molten layers are far too soft in shear; '
            'rheology_elastic_prf = "nur" takes the unrelaxed melt modulus from PALEOS.'
        )
    v_eta, eta_from = viscous_critical_melt_fraction(config)
    v_mu, mu_from = rigidity_critical_melt_fraction(config)
    # the 1e-9 margin keeps the round-off of centre + width from flagging equal values
    if v_mu is not None and v_eta > v_mu + 1e-9:
        message = (
            f'The interior viscosity reaches its melt branch near a melt fraction of '
            f'{v_eta:.3g} ({eta_from}), above the {v_mu:.3g} at which the elastic moduli '
            f'lose the crystal framework ({mu_from}). A crystal network keeps its rigidity '
            'below maximum packing, so the viscous transition should come first (near 0.45, '
            'with the moduli vanishing near 0.6); the tidal response of the mush mixes the '
            'two out of order.'
        )
        if config.interior_energetics.rheology_elastic_prf == 'nur':
            message += (
                ' The viscosity takes the melt mass fraction and the Nur critical fraction '
                'the volume fraction, so values close together compare only roughly.'
            )
        messages.append(message)
    for message in messages:
        log.warning(message)
    return messages
