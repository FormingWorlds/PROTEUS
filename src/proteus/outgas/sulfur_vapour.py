"""Sulfur vapour S2 to S8 between the outgassing and the atmosphere (``outgas.sulfur_vapour``).

CALLIOPE solves the true pressure of S2 and gives S3 to S8 beside it. AGNI takes every atom of
S2 to S8 as S2 and splits it again at the pressure and temperature of each layer, since the
split changes with height and the atoms do not. This module turns one description into the
other. "Model moles" count all these atoms as S2, so a gas has at least as many model moles as
true moles; ``n`` is true moles per model mole.

| Column | Meaning |
|---|---|
| ``S2_bar``, ``S3_S8_bar`` | true pressures of S2 and of S3 to S8 together |
| ``S2_vmr`` | share of the model moles, as the ``_vmr`` of each other gas; they add up to 1 |
| ``S2_kg_*``, ``S2_mol_*`` | mass and model moles of S2 to S8 |
| ``atm_kg_per_mol`` | true mean molar mass: ``M_atm`` over ``n`` times the model moles |
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from proteus.utils.constants import gas_list

RTOL = 1e-6  # largest relative miss of the checks of one row


def sulfur_vapour_on(config) -> bool:
    """Whether the run forms S3 to S8 (``outgas.sulfur_vapour``)."""
    return config.outgas.sulfur_vapour is True


def outgas_temperature(config, hf_row: dict) -> float:
    """Temperature [K] of the gas at the magma surface, as the outgassing solve takes it."""
    return max(float(hf_row['T_magma']), float(config.outgas.T_floor))


def split(x: float, p: float, temp: float) -> tuple[float, float]:
    """Split the sulfur of a gas into S2 and S3 to S8.

    With ``r = (1 - x) / x`` and the constants ``p_k = K_k p_2^(k/2)`` of CALLIOPE, the pressures
    of S2 to S8 solve ``sum_k (1 + r k/2) p_k = p``; the second term is the other gases.

    Parameters
    ----------
    x : float
        Share of S2 to S8 in the model moles, 0 to 1.
    p : float
        Total pressure [bar].
    temp : float
        Temperature [K].

    Returns
    -------
    n : float
        True moles per model mole, in (0, 1].
    p_s2 : float
        Pressure of the S2 molecules [bar].

    Raises
    ------
    ValueError
        If ``x`` is outside 0 to 1 by more than round-off, or ``p`` is negative or not finite,
        or ``temp`` is not positive and finite.
    """
    from calliope.sulfur import HALF_ATOMS, ln_constants

    if not (0.0 <= x <= 1.0 + 1e-9 and 0.0 <= p < math.inf and 0.0 < temp < math.inf):
        raise ValueError(f'No sulfur vapour at x = {x}, p = {p} bar, T = {temp} K')
    if x < 1e-300 or p == 0.0:  # 1 / x must be a finite float
        return 1.0, 0.0
    x = min(x, 1.0)
    half = np.append(1.0, HALF_ATOMS)  # k/2 of S2 to S8
    ln_k = np.append(0.0, ln_constants(temp))
    ln_w = np.log1p((1.0 - x) / x * half) + ln_k

    def excess(ln_p2):
        return np.logaddexp.reduce(ln_w + half * ln_p2) - math.log(p)

    # at the root each of the 7 terms is at most p; at high - ln 7 none is above p / 7
    high = np.min((math.log(p) - ln_w) / half)
    ln_p2 = brentq(excess, high - 2.0, high + 1e-6, xtol=1e-14, rtol=1e-14)
    atoms = np.sum(half * np.exp(ln_k + half * ln_p2))
    return min(1.0, float(p * x / atoms)), math.exp(ln_p2)


def true_per_model(config, hf_row: dict) -> float:
    """``n`` of the gas at the magma surface, 1 without ``outgas.sulfur_vapour``."""
    if not sulfur_vapour_on(config):
        return 1.0
    temp = outgas_temperature(config, hf_row)
    return split(float(hf_row['S2_vmr']), float(hf_row['P_surf']), temp)[0]


def store_solve(hf_row: dict, result: dict, temp: float) -> None:
    """Write a CALLIOPE state with S3 to S8 into the row, after its other gases.

    Parameters
    ----------
    hf_row : dict
        Helpfile row that holds the columns of ``result`` for the gases of ``gas_list``.
    result : dict
        State of the CALLIOPE solve, with fields of S3 to S8.
    temp : float
        Temperature of the solve [K].
    """
    large = {f'S{k}': k / 2 for k in range(3, 9)}
    p_large = sum(result[f'{s}_bar'] for s in large)
    p_atoms = result['S2_bar'] + sum(half * result[f'{s}_bar'] for s, half in large.items())
    p_model = result['P_surf'] - result['S2_bar'] - p_large + p_atoms
    hf_row['S3_S8_bar'] = p_large
    for gas in gas_list:
        hf_row[f'{gas}_vmr'] = hf_row.get(f'{gas}_bar', 0.0) / p_model
    hf_row['S2_vmr'] = p_atoms / p_model
    for part in ('atm', 'liquid', 'solid', 'total'):
        hf_row[f'S2_kg_{part}'] += sum(result[f'{s}_kg_{part}'] for s in large)
        hf_row[f'S2_mol_{part}'] += sum(
            half * result[f'{s}_mol_{part}'] for s, half in large.items()
        )
    check_row(hf_row, temp)


def set_surface_gas(hf_row: dict, temp: float) -> None:
    """Set the true pressures and the mean molar mass from the composition of the row.

    For a gas whose masses, mixing ratios and ``P_surf`` are set without a CALLIOPE solve. A
    lower pressure or temperature moves sulfur between S2 and S8, so the pressures of a
    composition do not scale with ``P_surf``.

    Parameters
    ----------
    hf_row : dict
        Helpfile row; ``{gas}_vmr``, ``{gas}_mol_atm``, ``M_atm`` and ``P_surf`` are read.
    temp : float
        Temperature at the surface [K].
    """
    p = float(hf_row['P_surf'])
    moles = sum(float(hf_row[f'{gas}_mol_atm']) for gas in gas_list)
    if p <= 0.0 or moles <= 0.0:
        hf_row['S3_S8_bar'] = 0.0
        return
    n, p_s2 = split(float(hf_row['S2_vmr']), p, temp)
    for gas in gas_list:
        hf_row[f'{gas}_bar'] = float(hf_row[f'{gas}_vmr']) * p / n
    others = sum(hf_row[f'{gas}_bar'] for gas in gas_list if gas != 'S2')
    hf_row['S2_bar'] = p_s2
    hf_row['S3_S8_bar'] = max(0.0, p - others - p_s2)
    hf_row['atm_kg_per_mol'] = float(hf_row['M_atm']) / (n * moles)
    check_row(hf_row, temp)


def check_row(hf_row: dict, temp: float) -> None:
    """Stop the run if the pressures of the row are not those of its composition.

    Raises
    ------
    RuntimeError
        If the pressures do not add up to ``P_surf``, the mixing ratios not to 1, or the split
        of ``S2_vmr`` at ``P_surf`` does not give ``S2_bar``, each to ``RTOL``.
    """
    p = float(hf_row['P_surf'])
    n, p_s2 = split(float(hf_row['S2_vmr']), p, temp)
    total = sum(float(hf_row[f'{gas}_bar']) for gas in gas_list) + float(hf_row['S3_S8_bar'])
    shares = sum(float(hf_row[f'{gas}_vmr']) for gas in gas_list)
    misses = {
        'sum of the pressures': total / p - 1.0,
        'sum of the mixing ratios': shares - 1.0,
        'pressure of S2': (p_s2 - float(hf_row['S2_bar'])) / p,
    }
    if not 0.0 < n <= 1.0 or any(not abs(miss) <= RTOL for miss in misses.values()):
        raise RuntimeError(
            f'Sulfur vapour at {temp:.1f} K and {p:.4g} bar is not consistent: n = {n:.6g}, '
            + ', '.join(f'{name} off by {miss:.2e}' for name, miss in misses.items())
        )
