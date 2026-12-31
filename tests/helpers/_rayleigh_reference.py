"""Measured Rayleigh scattering of CO, SO2 and H2S for the unit and the AGNI tests."""

from __future__ import annotations

import numpy as np
from scipy import constants

# Polarisability [C m2 V-1] and depolarisation ratio at 514.5 nm: Bogaard et al. (1978), Table 1
_POLARISABILITY = {
    'CO': (2.223e-40, 0.00519),
    'SO2': (4.389e-40, 0.01850),
    'H2S': (4.267e-40, 0.00061),
}
CO_MEASURED = (6.19e-31, 0.40e-31)  # [m2] at 532.2 nm: Sneep and Ubachs (2005), Table 2


def from_polarisability(gas):
    """Cross section [m2] of a gas at 514.5 nm from its polarisability and polarised ratio."""
    alpha, ratio = _POLARISABILITY[gas]
    volume = alpha / (4 * np.pi * constants.epsilon_0)
    delta = 2 * ratio / (1 + ratio)
    king = (6 + 3 * delta) / (6 - 7 * delta)
    return 8 * np.pi / 3 * (2 * np.pi / 514.5e-9) ** 4 * volume**2 * king
