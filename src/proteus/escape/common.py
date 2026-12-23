# Shared functions used by escape calculation
from __future__ import annotations

import logging
import math

from proteus.utils.constants import element_list

log = logging.getLogger('fwl.' + __name__)

# Largest mass of one element that counts as absent, as a share of a thin atmosphere [1].
THIN_THRESHOLD_FRAC = 1.0e-3

# ``outgas.mass_thresh`` applies as it is where the atmosphere at the stop pressure weighs
# at least this many times more; it is then at most 1 % of that atmosphere.
THIN_STOP_FACTOR = 100.0


def mass_threshold(config, hf_row: dict) -> float:
    """Mass below which an element counts as absent [kg].

    Escape deletes H, C, N, S and O below it, the desiccation check and the chemistry solve
    leave them out, and escape stops when its whole reservoir is below it. It is
    ``outgas.mass_thresh``, unless the run stops at a pressure ``p_stop`` whose atmosphere is
    lighter than ``THIN_STOP_FACTOR`` times ``mass_thresh``. Then it is
    ``min(mass_thresh, THIN_THRESHOLD_FRAC * max(M_atm, m_stop))``, so that it cannot halt
    escape above ``p_stop`` and 5 elements deleted together are at most 0.5 % of the
    atmosphere (5 % where ``mass_thresh`` applies as it is).

    ``m_stop = 4 pi R_int^2 p_stop / gravity`` is the hydrostatic mass of a thin atmosphere:
    4.9e15 kg at 0.001 bar for 1 Earth mass.

    Parameters
    ----------
    config : Config
        Read for ``outgas.mass_thresh`` [kg] and ``params.stop.escape`` (``p_stop`` in bar).
    hf_row : dict
        Read for ``M_atm`` [kg], ``R_int`` [m] and ``gravity`` [m s-2]. A row where one of
        them is missing, or not positive and finite, gives ``mass_thresh``; ``M_atm`` can be 0.

    Returns
    -------
    float
        The threshold [kg], in (0, ``outgas.mass_thresh``].
    """
    thresh = config.outgas.mass_thresh
    gravity, r = float(hf_row.get('gravity', 0.0)), float(hf_row.get('R_int', 0.0))
    if not (gravity > 0.0 and r > 0.0 and config.params.stop.escape.enabled):
        return thresh
    p_stop = config.params.stop.escape.p_stop * 1.0e5  # Pa
    m_stop = 4.0 * math.pi * r * r * p_stop / gravity
    if not 0.0 < m_stop < THIN_STOP_FACTOR * thresh:
        return thresh
    m_atm = float(hf_row.get('M_atm', math.nan))
    if not 0.0 <= m_atm < math.inf:
        return thresh
    return min(thresh, THIN_THRESHOLD_FRAC * max(m_atm, m_stop))


def calc_unfract_fluxes(hf_row: dict, reservoir: str, min_thresh: float):
    """Calculate elemental escape rates, without fractionating.

    Updates the elemental escape fluxes in hf_row.

    Whole-planet O accounting (issue #677): O is part of the partitioning
    denominator and carries its own ``esc_rate_O``. ``esc_rate_total``
    (Zephyrus's bulk MLR) physically includes the O atoms leaving in
    H2O / CO2 / SO2, so it is distributed over all element mass fractions
    (O included) and the per-element rates sum back to the bulk MLR.

    Parameters
    ----------
    hf_row : dict
        Dictionary of helpfile variables, at this iteration only
    reservoir: str
        Element reservoir representing the escaping composition (bulk, outgas)
    min_thresh: float
        The :func:`mass_threshold` [kg]. Below this reservoir total no
        per-element escape rates are computed.
    """

    # which composition sets bulk escape?
    match reservoir:
        case 'bulk':  # bulk planet
            key = '_kg_total'
        case 'outgas':  # atmosphere
            key = '_kg_atm'
        case _:
            raise ValueError(f"Invalid escape reservoir '{reservoir}'")

    # Calculate mass of elements in reservoir. Issue #677: O is now in
    # the denominator so sum(esc_rate_e for e in element_list) ==
    # esc_rate_total to within rounding, instead of equalling
    # esc_rate_total only after excluding O.
    res = {}
    for e in element_list:
        res[e] = float(hf_row.get(e + key, 0.0))
    M_vols = sum(list(res.values()))

    # check if we just desiccated the planet...
    if M_vols < min_thresh:
        log.debug('    Total mass of volatiles below threshold in escape calculation')
        return

    # calculate the current mass mixing ratio for each element
    #     if escape is unfractionating, this should be conserved
    for e in res.keys():
        emr = res[e] / M_vols
        log.debug('    %2s (%s) mass ratio = %.2e ' % (e, reservoir, emr))
        hf_row['esc_rate_' + e] = hf_row['esc_rate_total'] * emr
