# Dummy atmosphere module
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from proteus.atmos_clim.common import clip_radius_to_hill, lid_boundary
from proteus.atmos_clim.surface_skin import effective_surf_state
from proteus.utils.constants import const_R, const_sigma, gas_list
from proteus.utils.helper import UpdateStatusfile
from proteus.utils.phys import absorbed_stellar_flux

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)


def _fluxes(config: Config, hf_row: dict, x: float) -> dict:
    """Longwave, shortwave and net flux [W m-2] of the dummy atmosphere at the surface ``x`` [K]."""
    gamma = config.atmos_clim.dummy.gamma
    albedo_s = config.atmos_clim.surf_greyalbedo
    fl_U_LW = const_sigma * (x - gamma * x) ** 4.0
    fl_D_SW = absorbed_stellar_flux(hf_row['F_ins'], float(hf_row['albedo_pl']), config.orbit)
    fl_U_SW = fl_D_SW * albedo_s
    fl_N = fl_U_LW + fl_U_SW - fl_D_SW
    return {'fl_U_LW': fl_U_LW, 'fl_D_SW': fl_D_SW, 'fl_U_SW': fl_U_SW, 'fl_N': fl_N}


def net_flux(config: Config, hf_row: dict, T_surf: float) -> float:
    """Net upward flux [W m-2] of the dummy atmosphere at the surface temperature ``T_surf`` [K]."""
    return float(_fluxes(config, hf_row, T_surf)['fl_N'])


def _scale_height(hf_row: dict, T_surf: float) -> float:
    """Scale height [m] of the gas at ``T_surf`` [K]; 0 without gas, whose molar mass is 0."""
    mmw = hf_row['atm_kg_per_mol']
    return const_R * T_surf / (mmw * hf_row['gravity']) if mmw != 0.0 else 0.0


# Run the dummy atmosphere module
def RunDummyAtm(dirs: dict, config: Config, hf_row: dict):
    # Gas composition for escape equal to surface composition
    log.debug('Running dummy atmosphere...')

    # Gamma factor: VERY simple parameterisation for the radiative properties of the atmosphere.
    # It represents a measure of the radiating temperature of the atmosphere above the
    #    surface, relative to the surface temperature itself
    # Setting this to 0 will result in an entirely transparent atmosphere
    # Setting this to 1 will result in an OLR of zero

    # Fixed-flux mode: bypass all grey-body computation
    fixed_flux = getattr(config.atmos_clim.dummy, 'fixed_flux', -1.0)
    if isinstance(fixed_flux, (int, float)) and fixed_flux > 0:
        log.info('Using fixed atmospheric flux: %.3e W/m2', fixed_flux)
        T_surf_atm = float(hf_row['T_magma'])
        atm_H = _scale_height(hf_row, T_surf_atm)
        R_obs = hf_row['R_int'] + atm_H * config.atmos_clim.dummy.height_factor
        # The dummy XUV level sits at the observed radius, limited to the Hill
        # radius; there is no profile to re-read pressure or temperature from.
        R_xuv = clip_radius_to_hill(config, hf_row, R_obs)
        output = {
            'T_surf': T_surf_atm,
            'F_atm': fixed_flux,
            'skin_balance': None,  # no surface balance is solved
            'F_olr': fixed_flux,
            'F_sct': 0.0,
            'R_obs': R_obs,
            'albedo': 0.0,
            'p_xuv': hf_row['P_surf'],
            'R_xuv': R_xuv,
            'p_obs': hf_row['P_surf'],
            'T_obs': T_surf_atm,
            'g_obs': hf_row['gravity'] * (hf_row['R_int'] / R_obs) ** 2,
            'T_xuv': T_surf_atm,
            'g_xuv': hf_row['gravity'] * (hf_row['R_int'] / R_xuv) ** 2,
            'ocean_areacov': 0.0,
            'ocean_maxdepth': 0.0,
            'P_surf_clim': hf_row['P_surf'],
        }
        for g in gas_list:
            hf_row[f'{g}_vmr_xuv'] = float(hf_row.get(f'{g}_vmr', 0.0))
        return output

    # Parameters
    skin_d, skin_k, T_melt = lid_boundary(hf_row)
    surf_state = effective_surf_state(config, hf_row)

    # Copy variables
    T_magma = float(hf_row['T_magma'])

    # fixed T_Surf
    if surf_state == 'fixed':
        log.info('Calculating fluxes with dummy atmosphere')
        if config.interior_energetics.module == 'boundary':
            T_surf_atm = hf_row['T_surf']
        else:
            T_surf_atm = T_magma
        fluxes = _fluxes(config, hf_row, T_surf_atm)
        skin_balance = None

    # conductive lid
    elif surf_state == 'skin':
        log.info('Calculating fluxes with dummy atmosphere and CBL')
        from scipy.optimize import root_scalar

        # We need to solve for the state where fl_N = f_skn
        # This function takes T_surf_atm as the input value, and returns fl_N - f_skn
        def _resid(x):
            F_skn = skin_k / skin_d * (T_melt - x)
            _f = _fluxes(config, hf_row, x)
            return _f['fl_N'] - F_skn

        xtol = 1.0e-7  # K
        r = root_scalar(
            _resid, method='secant', x0=T_magma, x1=T_magma - 10.0, xtol=xtol, maxiter=40
        )
        if not (r.converged and r.root > 0.0):
            UpdateStatusfile(dirs, 22)
            raise RuntimeError('Could not find solution for T_surf with dummy_atmosphere')
        log.debug('    Found solution after %d iterations' % int(r.iterations))
        T_surf_atm = float(r.root)
        fluxes = _fluxes(config, hf_row, T_surf_atm)
        # xtol as a flux: the change of _resid per K, where only fl_U_LW ~ T^4 and F_skn vary
        slope = skin_k / skin_d + 4.0 * fluxes['fl_U_LW'] / T_surf_atm  # W m-2 K-1
        # Rounding of T_surf and of each flux, at most 4 machine epsilons
        flux_sum = slope * T_surf_atm + fluxes['fl_U_SW'] + fluxes['fl_D_SW']  # W m-2
        rounding = 4.0 * np.finfo(float).eps * flux_sum
        skin_balance = (fluxes['fl_N'], xtol * slope + rounding)

    else:
        UpdateStatusfile(dirs, 20)
        raise ValueError('Invalid surface state chosen for dummy_atmosphere')

    # Require that the net flux must be upward
    F_atm_lim = fluxes['fl_N']
    if config.planet.prevent_warming:
        F_atm_lim = max(1.0e-8, F_atm_lim)

    # Print if a limit was applied
    if not np.isclose(F_atm_lim, fluxes['fl_N']):
        log.warning('Change in F_atm [W m-2] limited in this step!')
        log.warning('    %g  ->  %g' % (fluxes['fl_N'], F_atm_lim))

    # Scale height used to calculate observed radius
    atm_H = _scale_height(hf_row, T_surf_atm)
    R_obs = hf_row['R_int'] + atm_H * config.atmos_clim.dummy.height_factor

    # Bond albedo - handle zero instellation case to avoid divide by zero
    if fluxes['fl_D_SW'] <= 0.0:
        bond_albedo = 0.0
    else:
        bond_albedo = fluxes['fl_U_SW'] / fluxes['fl_D_SW']

    # Return result
    log.info('    T_surf     =  %.3e  K' % T_surf_atm)
    log.info('    F_atm      =  %.3e  W m-2' % F_atm_lim)
    log.info('    F_olr      =  %.3e  W m-2' % fluxes['fl_U_LW'])
    log.info('    F_sct      =  %.3e  W m-2' % fluxes['fl_U_SW'])

    # Pack output
    output = {}
    output['T_surf'] = T_surf_atm
    output['F_atm'] = F_atm_lim  # Net flux at TOA
    output['skin_balance'] = skin_balance  # W m-2, not in the helpfile
    output['F_olr'] = fluxes['fl_U_LW']  # OLR
    output['F_sct'] = fluxes['fl_U_SW']  # Scattered SW flux
    output['R_obs'] = R_obs
    output['albedo'] = bond_albedo
    output['p_xuv'] = hf_row['P_surf']
    # The XUV level sits at the observed radius, limited to the Hill radius
    R_xuv = clip_radius_to_hill(config, hf_row, R_obs)
    output['R_xuv'] = R_xuv
    output['p_obs'] = hf_row['P_surf']
    # For the dummy climate model, the observed temperature is the surface temperature.
    # Use the locally computed value to avoid requiring hf_row["T_surf"] in unit tests.
    output['T_obs'] = T_surf_atm
    output['g_obs'] = hf_row['gravity'] * (hf_row['R_int'] / R_obs) ** 2
    output['T_xuv'] = T_surf_atm
    output['g_xuv'] = hf_row['gravity'] * (hf_row['R_int'] / R_xuv) ** 2
    output['ocean_areacov'] = 0.0
    output['ocean_maxdepth'] = 0.0
    output['P_surf_clim'] = hf_row['P_surf']

    for g in gas_list:
        hf_row[f'{g}_vmr_xuv'] = float(hf_row.get(f'{g}_vmr', 0.0))

    return output
