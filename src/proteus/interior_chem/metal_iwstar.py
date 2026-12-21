"""Fe metal saturation of a silicate melt against the liquid Fe - liquid FeO buffer IW*.

Follows Hirschmann (2022) GCA 328, 221-241, Sections 2-3. Molten alloy and molten
silicate equilibrate through

    Fe(liquid alloy) + 1/2 O2 = FeO(liquid silicate)                    [his Eq 1]

whose buffer, with pure liquid Fe and pure liquid FeO as standard states, he calls
IW*. The fO2 of the melt comes from his Eq 21 (``redox._log10_fO2``), the same
relation that gives the radial fO2 profile and the surface fO2, so the metal test
and the profile use one oxidation model. The metal activity implied by the melt is

    log10 a_Fe = log10(gamma_FeO * X_FeO) - (log10 fO2 - log10 fO2_IW*) / 2

and metal of activity ``a_fe_metal`` (1 for pure Fe; about 0.8 for the core alloys
of his Table 1) forms where a_Fe >= a_fe_metal, i.e. where

    Delta-IW* <= 2 log10(gamma_FeO * X_FeO / a_fe_metal).

The disproportionation 3 FeO = 2 FeO1.5 + Fe implied here is twice the Eq 21
oxidation FeO + 1/4 O2 = FeO1.5 minus the IW* reaction. It needs no separate
Gibbs energy of liquid FeO1.5, whose metallurgical values Hirschmann (2022,
Section 3.2) describes as poorly established; ``disproportionation.py`` uses
them (Kowalski & Spencer 1995, as Schaefer et al. 2024).

IW* follows his Eq 8,

    log10 fO2_IW* = 2 (G_FeO(l) - G_Fe(l) - G_O2 / 2 + int (V_FeO - V_Fe) dP) / (R T ln 10),

with the Kowalski & Spencer (1995) liquid Fe and FeO Gibbs energies of
``disproportionation.py``, the O2 gas function of Schaefer et al.'s archived
``deltaGFeOFeO15_Deng.m`` and the Komabayashi (2014) liquid FeO and Fe volumes of
``eos_deng.py``. It reproduces the IW* of Hirschmann (2022) Table 1 for Earth
(2250-4100 K, 28-53 GPa) within 0.03 log units.

Like ``disproportionation.py`` it takes numbers and returns numbers;
``redox.py`` owns the state and decides whether to apply the result.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from proteus.interior_chem import eos_deng
from proteus.interior_chem.disproportionation import (
    GAMMA_FEO,
    R,
    _g_fe_liquid,
    _g_feo_liquid,
)

P_1BAR_GPA = 1.0e-4  # 1 bar in GPa: the buffer carries no pressure term at or below it


def g_o2(T):
    """Gibbs energy of O2 gas [J/mol] at T [K].

    The two-branch polynomial (split at 3300 K) of Schaefer et al.'s archived
    ``deltaGFeOFeO15_Deng.m``, on the same reference as the Kowalski & Spencer
    (1995) Fe and FeO functions it is combined with."""
    T = np.asarray(T, dtype=float)
    lo = (
        -13137.5203
        + 525809.556 / T
        + 25.3200332 * T
        - 33.627603 * T * np.log(T)
        - 1.19159274e-3 * T**2
        + 1.3561111e-8 * T**3
    )
    hi = (
        -27973.4908
        + 8766421.4 / T
        + 62.5195726 * T
        - 37.9072074 * T * np.log(T)
        - 8.5048377e-4 * T**2
        + 2.1440978e-8 * T**3
    )
    return np.where(T < 3300.0, lo, hi)


def log10_fO2_iwstar(T, P_gpa):
    """log10 fO2 [bar] of the IW* buffer, liquid Fe + 1/2 O2 = liquid FeO, at T [K]
    and P [GPa] (Hirschmann 2022 Eq 8). Broadcasts over arrays.

    The pressure term int (V_FeO - V_Fe) dP uses the Komabayashi (2014) liquids
    from 1 bar; points at or below 1 bar get none. Komabayashi's database covers
    up to 350 GPa and 7000 K (``eos_deng.P_KOMA_MAX``, ``T_KOMA_MAX``); beyond it
    the volumes are extrapolated, which ``eos_deng`` reports once per process."""
    T, P = np.broadcast_arrays(np.asarray(T, dtype=float), np.asarray(P_gpa, dtype=float))
    if np.any(~(T > 0.0)):
        raise ValueError('log10_fO2_iwstar needs T > 0 K')
    dG = _g_feo_liquid(T) - _g_fe_liquid(T) - 0.5 * g_o2(T)
    dG = np.array(dG, dtype=float)
    hp = P > P_1BAR_GPA
    if np.any(hp):
        dG[hp] += eos_deng._int_V_FeO(T[hp], P[hp]) - eos_deng._int_V_Fe(T[hp], P[hp])
    return 2.0 * dG / (R * T * np.log(10.0))


def saturation_dIW(n2: float, n_sil: float, a_fe_metal: float = 1.0) -> float:
    """Delta-IW* at which the melt coexists with metal of activity ``a_fe_metal``:
    2 log10(gamma_FeO X_FeO / a_fe_metal), X_FeO = n2 / n_sil (single-cation basis).
    The melt is supersaturated below it."""
    _check_metal_activity(a_fe_metal)
    if n2 <= 0.0 or n_sil <= 0.0:
        raise ValueError(f'saturation_dIW needs n2 > 0 and n_sil > 0, got {n2}, {n_sil}')
    return 2.0 * float(np.log10(GAMMA_FEO * n2 / n_sil / a_fe_metal))


def log10_activity_fe(
    log10_fO2, log10_fO2_iw, n2: float, n_sil: float, a_fe_metal: float = 1.0
):
    """log10(a_Fe / a_fe_metal) of the metal the melt would coexist with, per cell.

    ``log10_fO2`` is the melt fO2 (Eq 21 at the cell T and P) and ``log10_fO2_iw``
    the IW* buffer there; >= 0 means supersaturated in metal of activity
    ``a_fe_metal``. NaN propagates from either input."""
    dIW = np.asarray(log10_fO2, dtype=float) - np.asarray(log10_fO2_iw, dtype=float)
    return 0.5 * (saturation_dIW(n2, n_sil, a_fe_metal) - dIW)


def solve_extent(
    log10_fO2: float,
    log10_fO2_iw: float,
    n2: float,
    n3: float,
    n_sil: float,
    slope: float,
    a_fe_metal: float = 1.0,
) -> float:
    """Moles of metal xi that bring one supersaturated cell to a_Fe = a_fe_metal.

    3 FeO -> 2 FeO1.5 + Fe changes the melt to n2 - 3 xi, n3 + 2 xi and
    n_sil - xi; Fe and O are conserved identically. Eq 21 is linear in
    log10(n3 / n2) with slope ``slope`` = 1 / a (``redox._A``) at fixed T, P
    and melt composition, so the fO2 after the reaction is
    log10_fO2 + slope * [log10((n3 + 2 xi) / (n2 - 3 xi)) - log10(n3 / n2)].
    log10 a_Fe then decreases monotonically from its value at xi = 0 to -inf at
    xi -> n2 / 3, so one root exists when the cell starts supersaturated.
    Returns 0 for an undersaturated cell (forward reaction only, as the
    disproportionation step) or an empty reservoir."""
    _check_metal_activity(a_fe_metal)
    if not slope > 0.0:
        raise ValueError(f'solve_extent needs slope > 0, got {slope}')
    if n2 <= 0.0 or n3 <= 0.0 or n_sil <= 0.0:
        return 0.0
    if not (np.isfinite(log10_fO2) and np.isfinite(log10_fO2_iw)):
        return 0.0
    lr0 = np.log10(n3 / n2)

    def g(xi):
        n_feo, n_sil_x = n2 - 3.0 * xi, n_sil - xi
        lf = log10_fO2 + slope * (np.log10((n3 + 2.0 * xi) / n_feo) - lr0)
        return 0.5 * (saturation_dIW(n_feo, n_sil_x, a_fe_metal) - (lf - log10_fO2_iw))

    if g(0.0) <= 0.0:
        return 0.0
    hi = n2 / 3.0 * (1.0 - 1e-12)
    if g(hi) > 0.0:  # cannot happen for finite inputs: g -> -inf as n_feo -> 0
        return hi
    return float(brentq(g, 0.0, hi, xtol=1e-30, rtol=1e-14, maxiter=200))


def _check_metal_activity(a_fe_metal: float) -> None:
    if not 0.0 < a_fe_metal <= 1.0:
        raise ValueError(f'a_fe_metal must lie in (0, 1], got {a_fe_metal}')
