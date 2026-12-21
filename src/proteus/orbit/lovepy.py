# Lovepy tidal heating module
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import juliacall
import numpy as np
from juliacall import Main as jl

from proteus.interior_energetics.common import Interior_t
from proteus.orbit.common import Tides_t
from proteus.utils.helper import UpdateStatusfile
from proteus.utils.julia_common import make_julia_converters

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

# LovePy-precision-bound converters
_jlarr, _, _jlsca = make_julia_converters('LovePy')


def import_lovepy():
    log.debug('Import lovepy...')
    jl.seval('using LovePy')


def store_lovepy_tides(omega: float, imk2: float, config: Config, tides_o: Tides_t):
    """Store LovePy's hardcoded tidal modes (n,m,k), forcing frequency, and
    Im(k2) in tides_o, so the legacy LovePy module is compatible with
    `sp1d`, `ps1d`, and `ps1d_evec`. LovePy itself assumes e<<1 and spin-orbit
    synchronisation, which the 1d orbit models do not require (see "Tidal
    response modules" in docs/Explanations/orbit.md).

    Parameters
    ----------
        omega: float
            Angular frequency of rotation
        imk2: float
            Imaginary part of k2 love number
        tides_o: Tides_t
            Struct containing tidal arrays at current time.
    """

    omega = float(omega)
    imk2 = float(imk2)

    sign = np.sign(omega)
    LN = -sign * 1j * np.abs(imk2)

    # Collect tidal mode information
    # Note that these modes are hardcoded into Lovepy.
    nmk = np.array(([2, 0, 1], [2, 2, 1], [2, 2, 3]), dtype=int)
    # Note we only have acces to the imaginary part of k2, so we set the real part to 0.0.
    LNk = np.array((-LN, LN, -LN), dtype=complex)
    # Note we consistently drop the minus sign on the East/West ward component of the
    # forcing frequency and the imaginary part of the k2 love number.
    sigma = np.array((-omega, omega, -omega), dtype=float)

    # Store tidal mode information in tides_o object
    storage = tides_o.add(primary='planet', perturber=config.orbit.perturber)
    storage.nmk = nmk
    storage.sigma = sigma
    storage.LNk = LNk


def run_lovepy(
    hf_row: dict, dirs: dict, interior_o: Interior_t, tides_o: Tides_t, config: Config
) -> float:
    """Run the lovepy tidal heating module.

    Sets the interior tidal heating and returns Im(k2) love number.

    Parameters
    ----------
        hf_row : dict
            Dictionary of current runtime variables
        dirs: dict
            Dictionary of directories.
        interior_o: Interior_t
            Struct containing interior arrays at current time.
        tides_o: Tides_t
            Struct containing tidal arrays at current time.
        config: Config
            PROTEUS config object
    Returns
    ----------
        Imk2_love: float
    """

    if config.orbit.perturber == 'star':
        log.debug('Running Lovepy for star-planet tides...')

        # Calculate orbital frequency of rotation
        omega = _jlsca(2 * np.pi / hf_row['orbital_period'])

        # Convert planet-star orbital eccentricity
        ecc = _jlsca(hf_row['eccentricity'])

    elif config.orbit.perturber == 'satellite':
        log.debug('Running Lovepy for satellite-planet tides...')

        # Calculate orbital frequency of rotation
        omega = _jlsca(2 * np.pi / hf_row['orbital_period_sat'])

        # Convert planet-satellite orbital eccentricity
        ecc = _jlsca(hf_row['eccentricity_sat'])

    else:
        UpdateStatusfile(dirs, 26)
        raise ValueError(
            f"run_lovepy requires config.orbit.perturber to be 'star' or 'satellite', "
            f'got {config.orbit.perturber!r}'
        )

    # Copy arrays
    arr_keys = ('density', 'visc', 'shear', 'bulk', 'mass', 'radius')
    lov = {k: np.array(getattr(interior_o, k), copy=True, dtype=float) for k in arr_keys}

    # Reverse arrays if using SPIDER
    #  Such that i=0 is at the CMB
    if config.interior_energetics.module == 'spider':
        for k in arr_keys:
            lov[k] = lov[k][::-1]

    # Get viscous region and check if fully liquid
    i_top = 0  # index of topmost cell which has visc>visc_thresh
    # The boundary backend publishes one layer under its linear melt model, shells under the adiabat.
    module = config.interior_energetics.module
    single_layer = module == 'dummy' or (module == 'boundary' and interior_o.nlev_s == 1)
    if single_layer:
        if lov['visc'][0] < config.orbit.lovepy.visc_thresh:
            # Store empty tidal mode information
            store_lovepy_tides(omega, 0.0, config, tides_o)
            return 0.0

        # Construct arrays for lovepy (we need two cells, three edges here)
        for k in arr_keys:
            if k == 'radius':
                rmid = np.median(lov['radius'])
                arr = [lov['radius'][0], rmid, lov['radius'][1]]
                lov[k] = _jlarr(arr[:])
            else:
                arr = [lov[k][0], lov[k][0]]
                lov[k] = _jlarr(arr[:])

    else:
        # for spider/aragog, loop from bottom upwards
        for i in range(interior_o.nlev_s):
            if lov['visc'][i] >= config.orbit.lovepy.visc_thresh:
                i_top = i

        # fully liquid
        if i_top <= 1:
            # Store empty tidal mode information
            store_lovepy_tides(omega, 0.0, config, tides_o)
            return 0.0

        # Construct arrays for lovepy
        for k in arr_keys:
            if k == 'radius':
                i = i_top + 1
            else:
                i = i_top
            lov[k] = _jlarr(lov[k][:i])

    # Calculate heating using lovepy
    try:
        power_prf, power_blk, Imk2 = jl.calc_lovepy_tides(
            omega,
            ecc,
            lov['density'],
            lov['radius'],
            lov['visc'],
            lov['shear'],
            lov['bulk'],
            ncalc=int(config.orbit.lovepy.ncalc),
        )
    except juliacall.JuliaError as e:
        UpdateStatusfile(dirs, 26)
        log.error(e)
        raise RuntimeError('Encountered problem when running lovepy module')

    # Extract result and store
    if single_layer:
        # Both shells have the same density. LovePy gives the inner shell zero power.
        interior_o.tides[0] = np.average(
            power_prf, weights=np.diff(np.asarray(lov['radius']) ** 3)
        )

    else:
        # Pad power array to make it full length
        tides = np.zeros(np.shape(interior_o.tides), dtype=float)
        tides[:i_top] = power_prf[:]
        tides[0] = tides[1]

        # Store result, flipping for SPIDER
        if config.interior_energetics.module == 'spider':
            interior_o.tides[:] = tides[::-1]
        else:
            interior_o.tides[:] = tides[:]

        # Verify result against bulk calculation
        power_blk /= np.sum(lov['mass'])
        log.debug('    power from bulk calc: %.3e W kg-1' % power_blk)

    # Store tidal mode information
    store_lovepy_tides(omega, float(Imk2), config, tides_o)

    # Return imaginary part of k2 love number
    return float(Imk2)
