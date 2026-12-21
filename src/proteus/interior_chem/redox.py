"""Melt Fe3+/Fe2+ redox tracking during fractional crystallization.

Implements the radial Fe3+/Fe2+ tracking framework referenced by
planet.fO2_source = 'from_mantle_redox' (issue #653). Tracks the global
Fe3+/Fe2+ reservoirs in the melt as the mantle crystallizes, using
prescribed (not equilibrium-derived) partition coefficients between melt
and newly formed solid, one step at a time inside the coupling loop.

Physics summary (docs/Explanations/redox.md gives the full derivation):

  Step 1-2  initial melt iron inventory: Fe2+ from the ferrous FeO fraction
            W_FET, Fe3+ = Fe2+ * f_0 / (1 - f_0) on top of it
  Step 3    new solid mass each step, from the decrease in local melt
            fraction (delta_phi), using the mass-invariant _s grid. A cell
            with phi < PHI_SOLID (0.15) counts as solid throughout (phi set
            to 0 on entry), so its last trace of melt crystallises when it
            crosses the threshold. With config.planet.interior_chem.metal_saturation False
            there is no threshold: the solver's phi is used as is
  Step 3b   a cell whose phi rises remelts first the solid the tracker
            formed in it, the most recent, taken as homogeneous, and returns
            the remelted share of that solid's Fe2+ and Fe3+ to the melt.
            Solid present at the first call holds no tracked iron, and metal
            is not redissolved
  Step 3c   below a global melt mass fraction of MELT_FRACTION_MIN the
            tracker holds its last state, phi_prev included, and resumes
            from it once the melt fraction is back above the threshold.
            With constant D < 1 fractional crystallisation enriches the melt
            in iron without bound as it vanishes (C ~ F**(D - 1)): with the
            MgSiO3 D(Fe2+) of 0.44-0.535 the melt FeO + FeO1.5, 0.09 of
            the melt mass at the start, reaches 0.36-0.48 of it at 0.05 and
            exceeds it below 0.006-0.014
  Step 3d   a step that would leave more FeO + FeO1.5 in the melt than
            the melt mass is not applied; the tracker holds as in Step 3c
            and warns once, until the melt can carry its iron again
  Step 4   redistribute the *previous* step's global Fe3+/Fe2+ reservoirs
            across cells in proportion to local melt mass -- this is what
            makes the Fe3+/Fe2+ ratio spatially uniform: only the absolute
            per-cell amounts vary, not the ratio itself
  Step 5-6  Fe3+/Fe2+ moles entering the new solid, via depth-dependent
            partition coefficients for both species (bridgmanite at
            P >= P_CUTOFF_GPA, a 1:1 Cpx/Opx mix at lower pressure). The
            solid of each cell equilibrates with that cell's residual melt
            (batch mass balance per step, as Schaefer et al. 2024), which
            keeps every reservoir in [0, n] for any step size
  Step 7-9  update the global reservoirs and the resulting ferric
            fraction / Fe3+/Fe2+ redox ratio
  Step 9a-9h  Fe metal saturation, run between every pair of
            crystallization steps when config.planet.interior_chem.metal_saturation is
            True (default False). With the option False the step is
            skipped entirely: a_Fe is not evaluated, no metal forms, and
            the a_Fe helpfile columns hold 0 and -1.
            Between crystallization and the fO2 evaluation -- Schaefer
            et al. (2024) Section 2.7 "add an additional step in between each
            crystallization step to check for metal saturation" -- the melt
            is tested against the disproportionation reaction
            3FeO = 2FeO1.5 + Fe. The metal activity

                a_Fe = K(T,P) * GAMMA * n2^3 / (n3^2 * n_sil)

            is evaluated per cell; a_Fe >= 1 means supersaturated. Only the
            most supersaturated cell can host equilibrium, because Step 4
            makes the melt homogeneous, so one scalar root find on the
            reaction extent xi suffices. Fe and O conservation are identities
            under that parameterisation. Metal is deposited where it formed
            and does not move, so n_fe_metal_cell is spatially resolved while
            the melt stays uniform; only the forward reaction is applied
            (xi >= 0), so metal is never redissolved. Because metal
            removes Fe but leaves the O behind, saturation drives Fe3+/FeT
            *up*, and the melt is buffered at the saturation value regardless
            of f_0. The equilibrium constant always carries int(dV dP) from
            the Deng et al. (2020) EOS (interior_chem/eos_deng.py): at depth
            2*V(FeO1.5) + V(Fe) < 3*V(FeO), and that volume change is what
            makes disproportionation favourable there. Cells outside the EOS
            envelope (T > 6500 K or P > 136 GPa) are excluded from the
            check. See interior_chem/disproportionation.py for the
            derivation.
  Step 10   surface fO2 via Hirschmann (2022) GCA 328 Eq 21 (= Schaefer
            et al. 2024 Eq 13) at 1 bar, with the pressure/EOS term
            (integral of Delta V dP) zero, using the single melt
            Fe3+/Fe2+ after Step 9a-9h, at the outgassing temperature
            max(T_magma, outgas.T_floor). This is Schaefer's surface
            calculation (fO2lowP_H22.m, "without the high pressure term",
            P = 0.0001 GPa), while the disproportionation in Step 9 always
            carries the pressure term. Delta-IW uses the Hirschmann (2021)
            IW buffer at 1 bar and the same temperature, as Schaefer et al.
            (2024) do (IW_H21.m, makefigures_Earth.m). Separately (Step
            10a), a radial fO2 profile is evaluated in every melt cell at
            that cell's T. With metal_saturation or fO2_pressure_term True it
            is taken at the cell P, WITH int(dV dP) for FeO + 1/4 O2 =
            FeO1.5 from redox_dV_eos (Schaefer Eq 10-11,
            interior_chem/eos_deng.int_dV_dP_oxidation; the oxidation dV,
            not the disproportionation dV of Step 9c), and its Delta-IW
            against Hirschmann (2021) at the cell (T, P); otherwise both at
            1 bar. Both Delta-IW values use CALLIOPE's Hirschmann (2021)
            buffer (_iw_buffer), the one the outgassing converts back with.
            Delta-IW at depth is NaN above 100 GPa, the calibration limit of
            the fit, and cells above 3000 K are flagged as extrapolated in T
            in the snapshot. The profile is
            stored in the interior snapshot as a diagnostic; it does not
            feed the outgassing.

BSE starting composition and partition coefficients are literature values
(McDonough 2003 via Hirschmann 2022 for the oxide wt%; Schaefer et al. 2024
for the partition coefficients, see below). They are module constants rather
than config fields, matching the "physics defaults, not user knobs"
treatment of comparable fixed stoichiometry elsewhere in the outgas
package (e.g. proteus.outgas.dummy._ELEMENT_TO_SPECIES).

Only the MgSiO3 phases are used: bridgmanite, clinopyroxene and
orthopyroxene. All D are solid/melt ratios of mass concentration, the
basis Schaefer et al. (2024) use. D(Fe3+) is the Table 3 value of each
mineral (Opx through Eq 6). D(Fe2+) is the experimental mineral/melt
D(FeO) compiled in their Table S1 (bridgmanite 0.44 +- 0.19, Cpx
0.38 +- 0.23, Opx 0.69 +- 0.46), from which they derive the exchange
coefficients Kd(Fe/Mg) of their Table S2. Their model applies only those
Kd, so the D(FeO) it produces against a magma-ocean liquid is lower
(bridgmanite 0.385, Cpx 0.33, Opx 0.36 in their archived 1000 km run);
those values make Fe3+/FeT fall at every depth, whereas Table S1 gives
the fall in the lower mantle and the rise at lower pressure of their
models. That rise has a different cause here (pyroxene D(Fe2+) above
D(Fe3+)) than in their models (mainly olivine, D(Fe3+) = 0), and its sign
lies within the Table S1 uncertainties. The 1:1 Cpx/Opx mix follows the
equal Cpx and Opx fractions of their 2.5-15 GPa layer. The bulk
mantle/melt D(FeO) = 0.85 that Schaefer et al. (2024, Section 2.5) quote
is for fertile upper-mantle peridotite (olivine, Opx, Cpx, spinel), not
for any of these minerals. docs/Validation/interior_chem/redox.md gives
the benchmark against their run.

config.planet.interior_chem.partition_coefficients = 'bulk_BSE' replaces the MgSiO3
values with the bulk D of the full mineral assemblage of each Schaefer et
al. (2024) layer (their P_layers: 1, 2.5, 15, 18, 22 GPa; mineral fractions
from their planetparams files). Both bulk D are medians over all 1000 draws
and all steps of each layer in their archived 1000 km run (f_0 = 0.1):
D = sum_i(f_i X_i) / X_liquid with the oxide mass fractions X of their
output.mat. D(Fe3+) matches their Fig. S3 and lies above the Table 3 mean
in the lower mantle (0.83 against 0.95 x 0.75) because their draws are
truncated at zero. The draws whose mass balance converges at every step
are not used alone: convergence depends on the D(Fe3+) draw, which biases
their median (0.96 in the lower mantle). The layer below 1 GPa, which
their runs never reach, takes the 1-2.5 GPa values. On their
crystallisation sequence these follow their mean Fe3+/FeT within 0.005.

config.planet.interior_chem.partition_coefficients = 'mgsio3_kd' keeps the
'mgsio3' values except D(Fe2+) at P >= P_CUTOFF_GPA, which follows the Fe-Mg
exchange coefficient K_D(P, T) of bridgmanite (Dragulet & Stixrude 2024) and,
from 180 GPa, post-perovskite (Dragulet & Stixrude 2026), in
interior_chem/partitioning.py. Because K_D fixes cation ratios, this set
counts the melt in the (Mg,Fe)SiO3 basis: Fe2+ as FeSiO3, Fe3+ as FeO1.5 and
the rest as MgSiO3, so Mg follows from the masses without being tracked. In
each deep cell the new solid and the residual melt satisfy K_D exactly
(solved per step, not a D held over the step), the Step 3d bound counts Fe2+
as FeSiO3 (the melt has no Mg left), and the metal step counts the non-iron
cations from the current reservoirs. D(Fe2+) is then recomputed every step
from the cell temperature and the melt, and D_fe2_cell records the value for
solid forming from the current melt. Fe3+ keeps the 'mgsio3' D: the K_D
studies treat ferrous iron only.

Two choices are config fields: the initial ferric fraction f_0
(``planet.interior_chem.ferric_fraction_initial``, default 0.1), the least well
constrained of these numbers, and which set of partition coefficients is
used (``planet.interior_chem.partition_coefficients``, 'mgsio3', 'bulk_BSE' or
'mgsio3_kd'). The
coefficient values themselves stay fixed.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import numpy as np
from calliope.oxygen_fugacity import OxygenFugacity

from proteus.interior_chem import disproportionation as dispro
from proteus.interior_chem import eos_deng
from proteus.interior_chem import metal_iwstar as miw
from proteus.interior_chem import metal_relaxation as mrel
from proteus.interior_chem import partitioning as kdp
from proteus.interior_chem.partitioning import MU_FEO15, MU_FESIO3, MU_MGSIO3
from proteus.utils.constants import element_mmw, secs_per_year

if TYPE_CHECKING:
    from proteus.config import Config
    from proteus.interior_energetics.common import Interior_t

log = logging.getLogger('fwl.' + __name__)

# Step 0: fixed inputs (McDonough 2003 BSE, Schaefer et al. 2024 Table 1). W_FET
# is Fe2+ only (Table 1 lists FeO and FeO1.5 apart); Fe3+ comes on top from f_0.
W_FET = 0.08  # ferrous FeO mass fraction in the melt (dimensionless)
MU_FEO = 0.07184  # molar mass of FeO in kg/mol (= 71.84 g/mol)
# MU_FEO15, MU_MGSIO3 and MU_FESIO3 [kg/mol] come from interior_chem/partitioning.py
# Published default of config.planet.interior_chem.ferric_fraction_initial; the dataclass
# placeholder until _init_state sets the configured value.
F_0 = 0.10  # initial ferric fraction Fe3+/FeT (Schaefer et al. 2024)

# Below this melt fraction a cell counts as solid throughout the tracker (Step 3
# in the module docstring); applied only with planet.interior_chem.metal_saturation True.
PHI_SOLID = 0.15

# Below this global melt mass fraction the tracker holds its last state (Step 3c).
MELT_FRACTION_MIN = 0.05

P_1BAR_GPA = 1.0e-4  # 1 bar in GPa, the pressure of the surface fO2 (Schaefer et al. 2024)

P_CUTOFF_GPA = 22.0  # bridgmanite at and above this pressure, Cpx/Opx below

# Fe2+: experimental D(FeO), Schaefer et al. (2024) Table S1 (module docstring)
D_FE2_BRG = 0.44  # bridgmanite/melt
D_FE2_CPX = 0.38  # clinopyroxene/melt
D_FE2_OPX = 0.69  # orthopyroxene/melt
D_FE2_SHALLOW = (D_FE2_CPX + D_FE2_OPX) / 2  # 1:1 Cpx/Opx

D_FE3_BRG = 0.75  # bridgmanite/melt (Table 3)
D_FE3_CPX = 0.45  # clinopyroxene/melt (Table 3, Mallmann & O'Neill 2009)
D_FE3_OPX = 0.70 * D_FE3_CPX  # orthopyroxene/melt = D_opx/cpx x D_cpx/melt (Eq 6)
D_FE3_SHALLOW = (D_FE3_CPX + D_FE3_OPX) / 2  # 1:1 Cpx/Opx

# 'bulk_BSE': bulk D of each Schaefer et al. (2024) layer, deepest last; layer
# k spans BULK_P_BOUNDS_GPA[k-1] <= P < [k]. Values: module docstring.
BULK_P_BOUNDS_GPA = (1.0, 2.5, 15.0, 18.0, 22.0)
BULK_D_FE2 = (0.97, 0.97, 0.39, 0.42, 0.59, 0.45)
BULK_D_FE3 = (0.76, 0.76, 0.30, 1.14, 1.60, 0.83)
PARTITION_PRESCRIPTIONS = ('mgsio3', 'bulk_BSE', 'mgsio3_kd')
# a_Fe models of the metal step (Step 9d): Kowalski & Spencer disproportionation, or
# Eq 13 against the liquid Fe-FeO buffer IW* (metal_iwstar.py, Hirschmann 2022).
METAL_MODELS = ('disproportionation', 'iwstar')

# BSE starting composition (wt%)
_WT_OXIDES = {
    'FeO': 7.82,
    'MgO': 38.3,
    'SiO2': 45.5,
    'CaO': 3.58,
    'Al2O3': 4.49,
    'FeO15': 0.36,
    'Na2O': 0.0,
    'K2O': 0.0,
    'TiO2': 0.0,
    'P2O5': 0.0,
}

# Hirschmann (2022) Eq 21 fixed coefficients
_R = 8.31447
# The Stanford archive (https://doi.org/10.25740/yg376bh0915) uses 0.19317
# in fO2lowP_H22.m. Schaefer et al. (2024), Table 4, give 0.1917.
_A = 0.19317
_B = -4.51412 / 2.303
_C_PARAM = 9574.293 / 2.303
_DELTA_CP = 33.25
_T0 = 1673.15
_YS = [
    y / 2.303
    for y in (
        -1198.4,
        -426.82,
        1138.371,
        4232.933,
        6650.972,
        7998.434,
        -10298.6,
        -2866.92,
        -2663.74,
    )
]


def _compute_mole_fractions():
    """Single-cation-basis oxide mole fractions for Hirschmann (2022) Eq 21.

    Na2O, K2O, Al2O3 and P2O5 have 2 cations per formula unit and are
    expressed per single cation, matching Hirschmann's point (2)
    modification to Eq 20.
    """
    M = {
        'SiO2': 60.08,
        'TiO2': 79.87,
        'MgO': 40.30,
        'CaO': 56.08,
        'Na2O': 61.98,
        'K2O': 94.20,
        'P2O5': 141.94,
        'Al2O3': 101.96,
        'FeO': 71.84,
        'FeO15': 79.84,
    }
    cations_per_unit = {
        'SiO2': 1,
        'TiO2': 1,
        'MgO': 1,
        'CaO': 1,
        'Na2O': 2,
        'K2O': 2,
        'P2O5': 2,
        'Al2O3': 2,
        'FeO': 1,
        'FeO15': 1,
    }
    n_cation = {k: cations_per_unit[k] * _WT_OXIDES[k] / M[k] for k in M}
    n_total = sum(n_cation.values())
    return {k: v / n_total for k, v in n_cation.items()}


def _log10_fO2(redox_ratio, T, X: dict, int_dV_dP=0.0):
    """log10(fO2), Hirschmann (2022) Eq 21 / Schaefer et al. (2024) Eq 13.

    ``T`` [K] and ``int_dV_dP`` [J/mol, oxidation reaction FeO -> FeO1.5,
    1 bar to P] may be arrays of the same shape; ``redox_ratio`` is
    X_FeO1.5 / X_FeO. Eq 13 carries the pressure term as
    -int(dV dP)/(R T ln10) on the Fe3+/Fe2+ side, so at fixed ratio it
    raises log10(fO2) by int(dV dP)/(a R T ln10)."""
    T = np.asarray(T, dtype=float)
    Xi = [X['SiO2'], X['TiO2'], X['MgO'], X['CaO'], X['Na2O'], X['K2O'], X['P2O5'], X['Al2O3']]
    loggammas_const = (
        _YS[0] * Xi[0]
        + _YS[1] * Xi[1]
        + _YS[2] * Xi[2]
        + _YS[3] * Xi[3]
        + _YS[4] * Xi[4]
        + _YS[5] * Xi[5]
        + _YS[6] * Xi[6]
        + _YS[7] * Xi[7] * Xi[0]
        + _YS[8] * Xi[0] * Xi[2]
    )
    logXFe3Fe2 = math.log10(redox_ratio)
    dG_RT = (
        _B + _C_PARAM / T - (_DELTA_CP / _R / math.log(10)) * (1 - _T0 / T - np.log(T / _T0))
    )
    pressure_term = np.asarray(int_dV_dP, dtype=float) / (_R * T * math.log(10))
    loggammas = loggammas_const / T
    return (logXFe3Fe2 - dG_RT + pressure_term - loggammas) / _A


def _log10_fO2_surface(redox_ratio: float, T: float, X: dict) -> float:
    """log10(fO2) at 1 bar: Eq 13 with int(dV dP) = 0."""
    return float(_log10_fO2(redox_ratio, T, X, 0.0))


def _log10_fO2_profile(
    redox_ratio: float,
    temp: np.ndarray,
    P_gpa: np.ndarray,
    X: dict,
    pressure_term: bool = True,
    eos_model: str = 'deng2020',
) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell log10(fO2) from Eq 13 at each cell's (T, P).

    Returns (log10_fO2, valid). Cells outside the envelope of the melt EOS
    ``eos_model`` (eos_deng.ENVELOPE; 'deng2020': T > T_CEILING or
    P > P_EXERCISED) have no pressure term and are NaN, flagged False in
    ``valid``. ``pressure_term=False`` drops int(dV dP),
    i.e. Eq 13 at 1 bar and each cell's T, so no EOS envelope applies and
    every finite-T cell is valid."""
    if not pressure_term:
        temp = np.asarray(temp, dtype=float)
        valid = np.isfinite(temp)
        prof = np.where(valid, _log10_fO2(redox_ratio, temp, X, 0.0), np.nan)
        return prof, valid
    I_ox, valid = eos_deng.int_dV_dP_oxidation(temp, P_gpa, model=eos_model)
    prof = np.where(valid, _log10_fO2(redox_ratio, temp, X, I_ox), np.nan)
    return prof, valid


# CALLIOPE name of the surface buffer: the outgassing turns fO2_shift_IW_mantle back into
# an absolute fO2 with it (outgas/calliope.py); at 1 bar it is the Hirschmann (2021) fit.
IW_BUFFER = 'sastre27'
try:
    _IW = OxygenFugacity(IW_BUFFER)
except ValueError as err:  # a CALLIOPE before 26.12.5 has no sastre27 buffer
    import calliope

    raise ImportError(
        f'PROTEUS needs fwl-calliope>=26.12.5 for the {IW_BUFFER} IW buffer; '
        f'installed: {getattr(calliope, "__version__", "unknown")}'
    ) from err

# Calibration range of the Hirschmann (2021) IW fit. Delta-IW at depth is NaN above
# IW_P_MAX_GPA; cells above IW_T_MAX_K are kept and flagged as extrapolated.
IW_P_MAX_GPA = 100.0
IW_T_MAX_K = 3000.0


def _iw_buffer(T, P_gpa):
    """log10(fO2) of the Hirschmann (2021) IW buffer at (T [K], P [GPa]), from
    CALLIOPE's pressure-dependent ``OxygenFugacity.hirschmann`` fit, called directly. The
    outgassing uses the surface name ``IW_BUFFER`` (sastre27), which equals this fit at 1 bar.
    Broadcasts over arrays.

    CALLIOPE evaluates the fcc-hcp iron boundary (Hirschmann 2021 Eq 18) at T
    held to 1000-4300 K, so at 1 bar the buffer stays on the fcc/bcc branch
    at any temperature. Calibrated for 1e-4 to 100 GPa and 1000 to 3000 K.
    """
    return _IW.hirschmann(T, np.asarray(P_gpa, dtype=float) * 1.0e4)


def _partition_coefficients(
    pres, coefficient_set: str = 'mgsio3'
) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell solid/melt partition coefficients (D_Fe2+, D_Fe3+), ratios of
    mass concentration, for cell pressures ``pres`` [Pa].

    'mgsio3': bridgmanite at and above P_CUTOFF_GPA, the 1:1 Cpx/Opx mix
    below it. 'bulk_BSE': the bulk value of the Schaefer et al. (2024)
    layer that holds the pressure. 'mgsio3_kd': the 'mgsio3' values; its
    D(Fe2+) at and above P_CUTOFF_GPA is replaced each step from K_D
    (``_kd_cells``). Raises ValueError for any other name."""
    P_gpa = np.asarray(pres, dtype=float) / 1e9
    if coefficient_set in ('mgsio3', 'mgsio3_kd'):
        brg = P_gpa >= P_CUTOFF_GPA
        return (
            np.where(brg, D_FE2_BRG, D_FE2_SHALLOW),
            np.where(brg, D_FE3_BRG, D_FE3_SHALLOW),
        )
    if coefficient_set == 'bulk_BSE':
        layer = np.digitize(P_gpa, BULK_P_BOUNDS_GPA)
        return np.asarray(BULK_D_FE2)[layer], np.asarray(BULK_D_FE3)[layer]
    raise ValueError(
        f'unknown partition-coefficient set {coefficient_set!r}; '
        f'expected one of {PARTITION_PRESCRIPTIONS}'
    )


def _fe_into_new_solid_cells(
    n_fe2: float,
    n_fe3: float,
    M_melt_cell: np.ndarray,
    new_solid_mass: np.ndarray,
    D_fe2_cell: np.ndarray,
    D_fe3_cell: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Step 4-6 (Eq 9-17): moles of Fe2+ and Fe3+ [mol] that enter the solid
    formed this step, per cell.

    The melt reservoirs ``n_fe2``, ``n_fe3`` [mol] are spread over the cells
    in proportion to the melt mass ``M_melt_cell`` [kg] at the start of the
    step (Step 4). In each cell the new solid ``new_solid_mass`` [kg], a
    fraction s of the cell's melt, equilibrates with the residual melt at
    concentration ratio D, so the cell's share n_c of a reservoir splits as

        solid: n_c s D / (1 - s + s D),    melt: n_c (1 - s) / (1 - s + s D)

    (Schaefer et al. 2024 mass balance). Each part lies in [0, n_c] for any
    s in [0, 1] and D >= 0, and s = 1 moves all of n_c into the solid. The
    caller guarantees a positive total melt mass."""
    M_melt_all = float(np.sum(M_melt_cell))
    melt = M_melt_cell > 0
    safe_M = np.where(melt, M_melt_cell, 1.0)
    share = np.where(melt, M_melt_cell / M_melt_all, 0.0)
    s = np.where(melt, np.clip(new_solid_mass / safe_M, 0.0, 1.0), 0.0)

    def into_solid(n, D):
        # s = 1 empties the cell whatever D; the denominator is > 0 otherwise
        denom = np.where(s < 1.0, 1.0 - s + s * D, 1.0)
        return share * n * np.where(s < 1.0, s * D / denom, 1.0)

    return into_solid(n_fe2, D_fe2_cell), into_solid(n_fe3, D_fe3_cell)


def _kd_cells(
    state: MeltRedoxState, pres: np.ndarray, temp: np.ndarray, crystallising: np.ndarray
) -> np.ndarray:
    """'mgsio3_kd': Fe-Mg exchange coefficient per cell, NaN below
    P_CUTOFF_GPA where the constant Cpx/Opx D applies. Cells outside the
    fitted T (or P) range take the edge value; logged once per run, counting
    only the ``crystallising`` cells (bool mask), whose K_D sets the split."""
    P_gpa = np.asarray(pres, dtype=float) / 1e9
    kd, clamped = kdp.kd_fe_mg(P_gpa, temp)
    deep = P_gpa >= P_CUTOFF_GPA
    used = clamped & deep & np.asarray(crystallising, dtype=bool)
    if np.any(used) and not state.kd_clamp_logged:
        state.kd_clamp_logged = True
        log.warning(
            'Melt redox (mgsio3_kd): %d crystallising cell(s) lie outside the fitted K_D '
            'range (bridgmanite %s K, post-perovskite %s K, P <= %g GPa) and take its edge value',
            int(np.sum(used)),
            kdp.KD_T_RANGE['bdg'],
            kdp.KD_T_RANGE['ppv'],
            kdp.P_PPV_MAX_GPA,
        )
    return np.where(deep, kd, np.nan)


def _metal_mass(state: MeltRedoxState) -> float:
    """Mass [kg] of the Fe metal formed so far. It has left the melt, so the
    melt the tracker works with is the interior's melt mass less this
    (_melt_mass). Per mole it is the mass the FeO units of 3 FeO = 2 FeO1.5 +
    Fe lose, 3 MU_FEO - 2 MU_FEO15 (MU_Fe to 1e-4), so the iron oxides and
    the metal keep their total mass exactly."""
    return float(np.sum(state.n_fe_metal_cell)) * (3.0 * MU_FEO - 2.0 * MU_FEO15)


def _melt_mass(state: MeltRedoxState, M_interior) -> float | np.ndarray:
    """Melt mass [kg] left after metal separation: ``M_interior`` [kg], the
    interior's melt mass (a total or per cell), less the metal, which is
    taken from the well-mixed melt in proportion to its mass. Never below 0."""
    M_interior = np.asarray(M_interior, dtype=float)
    total = float(np.sum(M_interior))
    if total <= 0.0:
        return M_interior if M_interior.ndim else float(M_interior)
    out = M_interior * max(0.0, 1.0 - _metal_mass(state) / total)
    return out if out.ndim else float(out)


def _free_sio2_mass(state: MeltRedoxState) -> float:
    """'mgsio3_kd': mass [kg] of the SiO2 that 3 FeSiO3 = 2 FeO1.5 + Fe +
    3 SiO2 left in the melt. It holds no Mg and is taken as incompatible:
    it stays in the melt as it crystallises. Per mole MU_FESIO3 - MU_FEO, so
    with _metal_mass the iron-bearing units keep their mass and the
    implied melt Mg is unchanged by the reaction."""
    return state.n_sio2_free_melt * (MU_FESIO3 - MU_FEO)


def _set_kd_d_fe2(state: MeltRedoxState, kd_cell: np.ndarray, M_melt: float) -> None:
    """'mgsio3_kd': store in ``state.D_fe2_cell`` the D(Fe2+) of solid that
    forms now from the uniform melt of mass ``M_melt`` [kg] (after metal
    separation) in each K_D
    cell (diagnostic; the step itself uses ``_fe_into_new_solid_cells_kd``)."""
    if M_melt <= 0.0 or state.n_fe2_melt <= 0.0:
        return
    M_sil = M_melt - _free_sio2_mass(state)
    n_mg = float(kdp.melt_n_mg(M_sil, state.n_fe2_melt, state.n_fe3_melt))
    x_liq = state.n_fe2_melt / (state.n_fe2_melt + max(n_mg, 0.0))
    c_fe3_solid = state.D_fe3_cell * state.n_fe3_melt / M_melt
    d = kdp.d_fe2_equilibrium(kd_cell, x_liq, state.n_fe2_melt / M_melt, c_fe3_solid)
    state.D_fe2_cell = np.where(np.isfinite(kd_cell), d, state.D_fe2_cell)


def _fe_into_new_solid_cells_kd(
    n_fe2: float,
    n_fe3: float,
    M_melt_cell: np.ndarray,
    new_solid_mass: np.ndarray,
    D_fe2_cell: np.ndarray,
    D_fe3_cell: np.ndarray,
    kd_cell: np.ndarray,
    m_other: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """'mgsio3_kd' Step 4-6: ``_fe_into_new_solid_cells``, with the Fe2+ of
    every cell where ``kd_cell`` is finite instead split so that the new
    solid and the residual melt of the cell satisfy the exchange
    coefficient (partitioning.fe2_into_solid_kd, (Mg,Fe)SiO3 basis). Fe3+
    and the shallow cells keep the constant-D split. ``m_other`` [kg] is the
    melt mass that holds no Mg (_free_sio2_mass), shared like the iron."""
    dn2, dn3 = _fe_into_new_solid_cells(
        n_fe2, n_fe3, M_melt_cell, new_solid_mass, D_fe2_cell, D_fe3_cell
    )
    M_melt_all = float(np.sum(M_melt_cell))
    melt = M_melt_cell > 0
    share = np.where(melt, M_melt_cell / M_melt_all, 0.0)
    s = np.where(
        melt, np.clip(new_solid_mass / np.where(melt, M_melt_cell, 1.0), 0.0, 1.0), 0.0
    )
    use = np.isfinite(kd_cell) & (s > 0.0)
    if np.any(use):
        dn2_kd = kdp.fe2_into_solid_kd(
            share[use] * n_fe2,
            share[use] * n_fe3,
            dn3[use],
            M_melt_cell[use],
            s[use],
            kd_cell[use],
            share[use] * m_other,
        )
        dn2 = dn2.copy()
        dn2[use] = dn2_kd
    return dn2, dn3


def _fe_into_new_solid(
    n_fe2: float,
    n_fe3: float,
    M_melt_cell: np.ndarray,
    new_solid_mass: np.ndarray,
    D_fe2_cell: np.ndarray,
    D_fe3_cell: np.ndarray,
) -> tuple[float, float]:
    """``_fe_into_new_solid_cells`` summed over cells [mol]."""
    dn2, dn3 = _fe_into_new_solid_cells(
        n_fe2, n_fe3, M_melt_cell, new_solid_mass, D_fe2_cell, D_fe3_cell
    )
    return float(np.sum(dn2)), float(np.sum(dn3))


def _fe_from_remelted_solid(
    state: MeltRedoxState, phi: np.ndarray, mass: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Step 3b: moles of Fe2+ and Fe3+ [mol] per cell that return to the melt
    because the cell's melt fraction rose from ``state.phi_prev`` to ``phi``,
    and the tracked solid mass [kg] that remelted with them.

    The remelted mass (phi - phi_prev) * mass [kg] comes first out of the
    solid the tracker formed in the cell (``state.m_solid_cell``), the most
    recent solid, which is taken as homogeneous: the cell returns the
    remelted share of the iron it holds. Remelt beyond that mass is solid
    present at the first call, which holds no tracked iron."""
    remelt = np.clip(phi - state.phi_prev, 0.0, None) * mass
    m_back = np.minimum(remelt, state.m_solid_cell)
    safe = np.where(state.m_solid_cell > 0, state.m_solid_cell, 1.0)
    frac = np.where(state.m_solid_cell > 0, m_back / safe, 0.0)
    return frac * state.n_fe2_solid_cell, frac * state.n_fe3_solid_cell, m_back


def _update_ratios(state: MeltRedoxState) -> None:
    """Step 8-9 (Eq 20-24): derive ferric fraction and redox ratio from the
    reservoirs. Called after crystallization, and again after the metal step
    if any metal formed or dissolved."""
    n_FeT_melt = state.n_fe3_melt + state.n_fe2_melt
    if n_FeT_melt > 0:
        state.ferric_frac = state.n_fe3_melt / n_FeT_melt
        state.redox_ratio = state.ferric_frac / (1.0 - state.ferric_frac)


@dataclass
class MeltRedoxState:
    """Persistent Fe3+/Fe2+ tracking state, one instance per run (held at
    Interior_t.redox_state), carried across coupling-loop timesteps."""

    n_fe3_melt: float
    n_fe2_melt: float
    phi_prev: np.ndarray
    D_fe3_cell: np.ndarray
    D_fe2_cell: np.ndarray
    # Fe metal per cell [mol]; it stays where it formed while Step 4
    # homogenises the melt.
    n_fe_metal_cell: np.ndarray
    # Solid formed by the tracker in each cell [kg] and the Fe2+ and Fe3+ it
    # holds [mol], returned to the melt on remelting.
    m_solid_cell: np.ndarray
    n_fe2_solid_cell: np.ndarray
    n_fe3_solid_cell: np.ndarray
    # Per-cell metal activity, overwritten each step. Diagnostic only, but
    # logged even when below 1 so the distance from the buffer is visible.
    a_fe_cell: np.ndarray
    # Staggered index of the cell with the largest a_Fe this step, which takes
    # any metal formed; -1 when no cell was tested.
    a_fe_max_cell: int = -1
    ferric_frac: float = F_0
    redox_ratio: float = field(default=F_0 / (1.0 - F_0))
    # Initial FeO1.5 mass fraction of the melt, set from f_0 in Step 2 and held
    # fixed; enters the non-iron melt mass in the metal step.
    w_feo15: float = 0.0
    # 'mgsio3_kd': SiO2 [mol] that disproportionation of FeSiO3 left in the melt,
    # 3 per mole of metal; it holds no Mg (_free_sio2_mass).
    n_sio2_free_melt: float = 0.0
    # Per-cell log10(fO2) from Eq 13 with int(dV dP) (Step 10a), NaN outside
    # the melt or the EOS envelope. Overwritten each step. Diagnostic only;
    # fO2_cell is the uppermost melt cell, the shallowest point of it.
    log10_fO2_cell: np.ndarray | None = None
    # The same profile as Delta-IW against Hirschmann (2021) at each cell's
    # (T, P), Schaefer et al.'s convention. NaN where the profile is, and above IW_P_MAX_GPA.
    dIW_H21_cell: np.ndarray | None = None
    # True where dIW_H21_cell is finite and the cell is above IW_T_MAX_K (the
    # buffer is extrapolated in T there). Recomputed each step, not stored.
    iw_T_extrapolated_cell: np.ndarray | None = None
    # 'iwstar' metal model only: log10_fO2_cell minus the liquid Fe-FeO buffer IW* per cell, and
    # the Delta-IW* below which the melt is supersaturated in metal. Recomputed each step.
    dIW_star_cell: np.ndarray | None = None
    dIW_star_sat: float = float('nan')
    # False when both profiles are pressure-free (metal_saturation off):
    # no int(dV dP) in log10_fO2_cell and IW_H21 taken at 1 bar.
    profile_pressure_term: bool = True
    fO2_cell: int = -1
    # True while the global melt fraction is below MELT_FRACTION_MIN (Step 3c)
    melt_exhausted: bool = False
    eos_coverage_logged: bool = False
    # Step 3d warning issued for the current episode; runtime only, not stored.
    iron_overflow_logged: bool = False
    # 'mgsio3_kd' warning that a cell lies outside the K_D fit; runtime only.
    kd_clamp_logged: bool = False
    # Convective delivery time [s] to the tested cell this step (metal_relaxation.py);
    # NaN when not evaluated. Runtime only, not stored.
    tau_metal_s: float = float('nan')
    X: dict = field(default_factory=_compute_mole_fractions)


def _init_state(
    phi: np.ndarray,
    mass: np.ndarray,
    pres: np.ndarray,
    f_0: float,
    coefficient_set: str = 'mgsio3',
    temp: np.ndarray | None = None,
) -> MeltRedoxState:
    """Step 1-2 (Eq 1-3): seed the global Fe3+/Fe2+ reservoirs from the
    interior state at the first call, and the per-cell partition
    coefficients of ``coefficient_set`` (config.planet.interior_chem.partition_coefficients)
    from the (time-invariant) pressure profile.

    W_FET is the ferrous FeO fraction, so it fixes n_Fe2 directly. Fe3+ is
    then set so that n_Fe3 / (n_Fe2 + n_Fe3) = f_0, which rearranges to
    n_Fe3 = n_Fe2 * f_0 / (1 - f_0). Total iron is n_Fe2 + n_Fe3.

    ``f_0`` is the initial ferric fraction Fe3+/FeT, from
    config.planet.interior_chem.ferric_fraction_initial. The config validator confines
    it to the open interval (0, 1); it is re-checked here because this
    function is also called directly by tests and callers that bypass
    the config layer, and f_0 in {0, 1} silently produces a degenerate
    redox ratio rather than an error."""
    if not 0.0 < f_0 < 1.0:
        raise ValueError(f'initial ferric fraction must lie in (0, 1), got {f_0}')

    M_melt_0 = float(np.sum(phi * mass))
    n_fe2_0 = (W_FET * M_melt_0) / MU_FEO
    n_fe3_0 = n_fe2_0 * f_0 / (1.0 - f_0)
    w_feo15 = n_fe3_0 * MU_FEO15 / M_melt_0 if M_melt_0 > 0.0 else 0.0

    D_fe2_cell, D_fe3_cell = _partition_coefficients(pres, coefficient_set)

    state = MeltRedoxState(
        n_fe3_melt=n_fe3_0,
        n_fe2_melt=n_fe2_0,
        phi_prev=phi.copy(),
        D_fe3_cell=D_fe3_cell,
        D_fe2_cell=D_fe2_cell,
        n_fe_metal_cell=np.zeros_like(phi),
        m_solid_cell=np.zeros_like(phi),
        n_fe2_solid_cell=np.zeros_like(phi),
        n_fe3_solid_cell=np.zeros_like(phi),
        a_fe_cell=np.zeros_like(phi),
        ferric_frac=f_0,
        redox_ratio=f_0 / (1.0 - f_0),
        w_feo15=w_feo15,
    )
    if coefficient_set == 'mgsio3_kd':
        if temp is None:
            raise ValueError("partition_coefficients 'mgsio3_kd' needs the cell temperatures")
        no_solid = np.zeros(np.shape(pres), dtype=bool)
        _set_kd_d_fe2(state, _kd_cells(state, pres, temp, no_solid), M_melt_0)
    return state


def _metal_saturation_step(
    state: MeltRedoxState,
    temp: np.ndarray,
    pres: np.ndarray,
    phi: np.ndarray,
    mass: np.ndarray,
    eos_model: str = 'deng2020',
    location: str = 'base',
    feo_volume: str = 'komabayashi2014',
    fesio3_basis: bool = False,
    transit: Callable[[int], float] | None = None,
    dt_s: float = 0.0,
    model: str = 'disproportionation',
    a_fe_metal: float = 1.0,
) -> float:
    """Step 9a-9h: check the melt for Fe-metal saturation and, if it is
    supersaturated, react it towards equilibrium. Returns the reaction extent xi
    [mol], which because the Fe stoichiometric coefficient is 1 is also the
    moles of metal formed. Always >= 0: the back-reaction is disabled.

    ``model`` (config.planet.interior_chem.metal_saturation_model) sets how a_Fe
    is evaluated: 'disproportionation', the equilibrium constant of
    3FeO = 2FeO1.5 + Fe from the Kowalski & Spencer (1995) Gibbs energies
    (disproportionation.py, Schaefer et al. 2024); 'iwstar', the Eq 13 fO2 of
    the profile against the liquid Fe - liquid FeO buffer IW* (metal_iwstar.py,
    Hirschmann 2022), so that the metal test and the profile share one
    oxidation model. With 'iwstar', a_fe_cell holds a_Fe / ``a_fe_metal``, the
    activity relative to that of the metal that forms (1 at saturation).

    Schaefer et al. (2024) Section 2.7 "add an additional step in between
    each crystallization step to check for metal saturation". The melt
    either is or is not supersaturated. Called only with
    config.planet.interior_chem.metal_saturation True; with it False (the default) the
    caller skips this step, so a_Fe is never evaluated.

    Runs between crystallization (Steps 3-9) and the surface fO2 (Step 10),
    matching Schaefer et al. (2024) Section 2.7, who "add an additional step
    in between each crystallization step to check for metal saturation".
    Step 10 must see the corrected redox ratio, hence the ordering.

    ``location`` (config.planet.interior_chem.metal_saturation_cell) picks the
    cell that is tested and reacts: 'base', the deepest melt cell (highest
    pressure), as Schaefer et al. (2024) evaluate at the base of the magma
    ocean; 'max_afe', the melt cell with the largest a_Fe. With 'base' the
    step is skipped when that cell lies outside the EOS envelope.
    ``feo_volume`` (config.planet.interior_chem.feo_volume) is the liquid FeO
    volume of the pressure term (eos_deng.FEO_VOLUMES). ``fesio3_basis``
    ('mgsio3_kd') counts the non-iron cations from the current reservoirs in
    the (Mg,Fe)SiO3 basis instead of the initial FeO fraction, and removes the
    metal from the melt: the residual melt keeps the 3 SiO2 of each reaction
    (n_sio2_free_melt) and no Mg is created.

    ``transit`` (None: equilibrium within the step) maps the tested cell to
    the convective delivery time tau [s] to it (metal_relaxation.py); only
    the fraction 1 - exp(-dt_s / tau) of the equilibrium extent is then
    applied over the step of ``dt_s`` [s], and tau is kept in
    ``state.tau_metal_s``.

    Mutates ``state`` in place: n_fe2_melt, n_fe3_melt, n_fe_metal_cell,
    a_fe_cell and, with ``fesio3_basis``, n_sio2_free_melt. Does NOT
    recompute the derived ratios -- the caller does that
    via _update_ratios, so the update is skipped when nothing happened.
    """
    # Step 9b: the non-Fe melt is MgSiO3, counted as MgO + SiO2 (two single-cation
    # units, the basis of Schaefer's nsil); without the 2, a_Fe rises ~1.9x.
    state.a_fe_max_cell = -1
    state.tau_metal_s = float('nan')
    M_melt = float(np.sum(phi * mass))
    if _melt_mass(state, M_melt) <= 0.0:
        return 0.0
    n2, n3 = state.n_fe2_melt, state.n_fe3_melt
    if fesio3_basis:
        # 'mgsio3_kd': MgO + SiO2 of the MgSiO3, the SiO2 of each FeSiO3 and the free SiO2
        M_sil = _melt_mass(state, M_melt) - _free_sio2_mass(state)
        n_mg = float(kdp.melt_n_mg(M_sil, n2, n3))
        n_other = 2.0 * max(n_mg, 0.0) + n2 + state.n_sio2_free_melt
    else:
        # Non-iron mass excludes the FeO and the FeO1.5 of Step 2; the interior's
        # melt mass, since the metal that left the melt took no MgSiO3 with it.
        n_other = 2.0 * M_melt * (1.0 - W_FET - state.w_feo15) / MU_MGSIO3
    n_sil = n_other + n2 + n3

    # Step 9d: a_Fe per cell. Only T and P vary with cell; the composition
    # factor is one scalar because Step 4 makes the melt uniform.
    melt = phi > 0.0
    P_gpa = pres / 1e9
    if model == 'iwstar':
        a_fe, eos_valid, lf_cell, iw_cell = _a_fe_iwstar(
            state, temp, P_gpa, n2, n3, n_sil, eos_model, a_fe_metal
        )
    elif model == 'disproportionation':
        # Always with the pressure term, which makes disproportionation favourable at
        # depth; without it the shallow cool melt would saturate first.
        a_fe, eos_valid = dispro.activity_Fe_metal(
            temp,
            n2,
            n3,
            n_sil,
            P_gpa=P_gpa,
            use_P_term=True,
            eos_model=eos_model,
            feo_volume=feo_volume,
        )
    else:
        raise ValueError(
            f'unknown metal_saturation_model {model!r}; expected one of {METAL_MODELS}'
        )
    a_fe = np.where(melt & eos_valid, a_fe, 0.0)
    state.a_fe_cell = a_fe

    # Step 9e: one cell is tested and reacts, the magma-ocean base (Schaefer) or
    # the most supersaturated melt cell.
    if location == 'base' and np.any(melt):
        base = int(np.argmax(np.where(melt, P_gpa, -np.inf)))
        usable = np.zeros_like(melt)
        usable[base] = bool(eos_valid[base])
    elif location in ('base', 'max_afe'):
        usable = melt & eos_valid
    else:
        raise ValueError(
            f"unknown metal_saturation_cell {location!r}; expected 'base' or 'max_afe'"
        )
    if not np.any(usable):
        # All melt outside the EOS envelope, common early when metal is most
        # likely: warn once rather than pass silently.
        if not state.eos_coverage_logged:
            state.eos_coverage_logged = True
            log.warning(
                'No %s lies inside the Fe-disproportionation EOS '
                'envelope (%s melt EOS: %s); metal saturation '
                'cannot be evaluated while that holds.',
                'magma-ocean base cell' if location == 'base' else 'melt cell',
                eos_model,
                eos_deng.ENVELOPE[eos_model],
            )
        return 0.0
    cstar = int(np.argmax(np.where(usable, a_fe, -np.inf)))
    state.a_fe_max_cell = cstar
    if transit is not None:
        state.tau_metal_s = transit(cstar)

    # Forward reaction only: metal that has formed is never redissolved, so an
    # undersaturated melt is left untouched even if metal is present.
    if a_fe[cstar] < 1.0:
        return 0.0  # undersaturated, no metal forms

    # Step 9f: the only equation solved. One scalar unknown, monotonic in xi,
    # bracketed automatically by the saturation test; xi >= 0 (no back-reaction).
    if model == 'iwstar':
        xi = miw.solve_extent(
            float(lf_cell[cstar]), float(iw_cell[cstar]), n2, n3, n_sil, 1.0 / _A, a_fe_metal
        )
    else:
        K, _ = dispro.K_eq(
            temp[cstar],
            P_gpa[cstar],
            use_P_term=True,
            eos_model=eos_model,
            feo_volume=feo_volume,
        )
        xi = dispro.solve_extent(float(K), n2, n3, n_sil, n_metal_avail=0.0)
    if transit is not None:
        xi *= mrel.relaxed_fraction(dt_s, state.tau_metal_s)
    if xi <= 0.0:
        return 0.0

    # Step 9g: apply. Fe and O conservation are identities here.
    # Metal is deposited where it formed and does not move; the radial
    # field builds up over many steps as cstar migrates with the front.
    state.n_fe2_melt = n2 - 3.0 * xi
    state.n_fe3_melt = n3 + 2.0 * xi
    state.n_fe_metal_cell[cstar] += xi
    if fesio3_basis:
        state.n_sio2_free_melt += 3.0 * xi
    if model == 'iwstar':
        state.dIW_star_sat = miw.saturation_dIW(state.n_fe2_melt, n_sil - xi, a_fe_metal)
    return xi


def _a_fe_iwstar(
    state: MeltRedoxState,
    temp: np.ndarray,
    P_gpa: np.ndarray,
    n2: float,
    n3: float,
    n_sil: float,
    eos_model: str,
    a_fe_metal: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Step 9d for the 'iwstar' model (metal_iwstar.py, Hirschmann 2022).

    Returns a_Fe / ``a_fe_metal`` per cell, the mask of cells inside the
    ``eos_model`` envelope, and the Eq 13 log10 fO2 and IW* log10 fO2 per cell
    that the extent solve of the tested cell needs. Sets state.dIW_star_sat to
    the Delta-IW* at which the current melt saturates."""
    lf, valid = _log10_fO2_profile(
        n3 / n2, temp, P_gpa, state.X, pressure_term=True, eos_model=eos_model
    )
    iw = miw.log10_fO2_iwstar(temp, P_gpa)
    la = miw.log10_activity_fe(lf, iw, n2, n_sil, a_fe_metal)
    ok = valid & np.isfinite(la)
    with np.errstate(over='ignore'):
        a_fe = np.where(ok, 10.0 ** np.where(ok, la, 0.0), 0.0)
    state.dIW_star_sat = miw.saturation_dIW(n2, n_sil, a_fe_metal)
    return a_fe, ok, lf, iw


def write_fO2_profile_ncdf(fpath: str, state: MeltRedoxState | None) -> bool:
    """Append the Step 10 fO2 profile to an interior snapshot ``_int.nc``.

    Adds (or overwrites) ``log10_fO2_s`` on the snapshot's ``staggered``
    dimension -- absolute log10(fO2/bar) from Eq 13 at each cell's (T, P),
    NaN in solid cells and outside the Deng EOS envelope --, ``dIW_H21_s``,
    the same profile relative to the Hirschmann (2021) IW buffer at each
    cell's (T, P) as Schaefer et al. (2024) report Delta-IW (NaN above
    100 GPa; the ``T_extrapolated`` attribute flags cells above 3000 K), and the scalar
    ``fO2_top_index``, the staggered index of the uppermost melt cell
    (diagnostic: ``fO2_shift_IW_mantle`` is evaluated at 1 bar). With
    ``planet.interior_chem.metal_saturation`` and ``fO2_pressure_term`` both false
    the profiles are pressure-free (no int(dV dP), IW_H21 at 1 bar); the
    ``pressure_term`` attribute (0 or 1)
    of each variable records which. Returns True if written.

    The snapshot is written by the interior backend before the redox step
    runs, so this is called afterwards on the same file. Skips, with a log
    message, when there is no profile yet, no file, or a length mismatch.
    """
    import netCDF4 as nc

    if state is None or state.log10_fO2_cell is None:
        return False
    if not os.path.isfile(fpath):
        log.debug('No interior snapshot at %s; fO2 profile not written', fpath)
        return False
    prof = np.asarray(state.log10_fO2_cell, dtype=float)
    with nc.Dataset(fpath, mode='a') as ds:
        if 'staggered' not in ds.dimensions or len(ds.dimensions['staggered']) != prof.size:
            log.warning(
                'fO2 profile (%d cells) does not match the staggered grid of %s; not written',
                prof.size,
                fpath,
            )
            return False
        _put_fO2_profile(ds, state)
        _put_tracker_state(ds, state)
    return True


def _snapshot_path(config: Config, dirs: dict, time: float) -> str | None:
    """Path of the file holding the redox output for ``time``: the Aragog
    ``data/<time>_int.nc`` or the SPIDER ``data/<time>_redox.nc``; None for
    other interior modules."""
    from proteus.utils.helper import format_subyear_time

    stem = os.path.join(dirs['output'], 'data', format_subyear_time(float(time)))
    module = config.interior_energetics.module
    if module == 'aragog':
        return stem + '_int.nc'
    if module == 'spider':
        return stem + '_redox.nc'
    return None


def store_profile_snapshot(
    config: Config, dirs: dict, time: float, interior_o: Interior_t, hf_row: dict
) -> str | None:
    """Store the Step 10a fO2 profile and the tracker state with the
    interior output for ``time``.

    Aragog writes ``data/<time>_int.nc`` inside its solve, before the redox
    step runs, so the profile is appended to that file. SPIDER writes JSON
    from the C binary and has no ``_int.nc``, so it gets a standalone
    ``data/<time>_redox.nc``. Other interior modules are rejected for this
    fO2 source at config load. Returns the path written, or None when
    nothing was written (another fO2 source, no profile yet, no file).
    """
    if config.planet.fO2_source != 'from_mantle_redox':
        return None
    path = _snapshot_path(config, dirs, time)
    state = interior_o.redox_state
    if path is None:
        return None
    if config.interior_energetics.module == 'aragog':
        return path if write_fO2_profile_ncdf(path, state) else None
    return path if write_redox_ncdf(path, state, float(time), interior_o, hf_row) else None


def write_redox_ncdf(
    fpath: str,
    state: MeltRedoxState | None,
    time: float,
    interior_o: Interior_t,
    hf_row: dict,
) -> bool:
    """Write a standalone per-step redox snapshot ``<time>_redox.nc``.

    For interior backends with no ``_int.nc`` to append to (SPIDER, whose
    per-step output is JSON written by the C binary). Self-contained: the
    fO2 profile is stored with the staggered P, T and phi it was computed
    on, plus the step's scalars. Returns True if written.
    """
    import netCDF4 as nc

    if state is None or state.log10_fO2_cell is None:
        return False
    prof = np.asarray(state.log10_fO2_cell, dtype=float)
    with nc.Dataset(fpath, mode='w') as ds:
        ds.description = 'PROTEUS melt redox snapshot (interior_chem/redox.py)'
        ds.createDimension('staggered', prof.size)

        def _add(name, data, units):
            v = ds.createVariable(name, np.float64, ('staggered',))
            v[:] = np.asarray(data, dtype=float)
            v.units = units

        _add('pres_s', np.asarray(interior_o.pres, dtype=float) / 1e9, 'GPa')
        _add('temp_s', interior_o.temp, 'K')
        _add('phi_s', interior_o.phi, '')
        _put_fO2_profile(ds, state)
        _put_tracker_state(ds, state)

        for name, value, units in (
            ('time', time, 'yr'),
            ('fO2_shift_IW_mantle', hf_row['fO2_shift_IW_mantle'], 'log10 units rel. IW'),
            ('ferric_frac_mantle', hf_row['ferric_frac_mantle'], ''),
        ):
            v = ds.createVariable(name, np.float64)
            v.assignValue(float(value))
            v.units = units
    return True


def _put_fO2_profile(ds, state: MeltRedoxState) -> None:
    """Create or overwrite log10_fO2_s and fO2_top_index in an open dataset
    that already has a ``staggered`` dimension of the profile's length."""
    if 'log10_fO2_s' in ds.variables:
        v = ds['log10_fO2_s']
    else:
        v = ds.createVariable('log10_fO2_s', np.float64, ('staggered',))
    v[:] = np.asarray(state.log10_fO2_cell, dtype=float)
    v.units = 'log10(bar)'
    v.long_name = 'melt oxygen fugacity, Hirschmann (2022) Eq 21 / Schaefer et al. (2024) Eq 13'
    with_p = state.profile_pressure_term
    v.pressure_term = np.int32(with_p)
    v.comment = (
        'Evaluated at each cell T and P with the FeO-FeO1.5 '
        'int(dV dP) (Deng et al. 2020); NaN in solid cells and '
        'outside the EOS envelope'
        if with_p
        else 'Evaluated at each cell T and 1 bar, without int(dV dP) '
        '(metal_saturation and fO2_pressure_term false); NaN in solid cells'
    )
    if state.dIW_H21_cell is not None:
        if 'dIW_H21_s' in ds.variables:
            w = ds['dIW_H21_s']
        else:
            w = ds.createVariable('dIW_H21_s', np.float64, ('staggered',))
        w[:] = np.asarray(state.dIW_H21_cell, dtype=float)
        w.units = 'log10 units rel. IW'
        w.pressure_term = np.int32(with_p)
        w.long_name = (
            'log10_fO2_s relative to the Hirschmann (2021) IW buffer at each cell T and '
            + ('P' if with_p else '1 bar')
        )
        w.comment = (
            'Schaefer et al. (2024) buffer convention (IW_H21.m), CALLIOPE '
            'OxygenFugacity.hirschmann; NaN where log10_fO2_s is NaN and above '
            'P_calibration_max_GPa; T_extrapolated = 1 marks cells above '
            'T_calibration_max_K, where the buffer is extrapolated in temperature'
        )
        w.P_calibration_max_GPa = IW_P_MAX_GPA
        w.T_calibration_max_K = IW_T_MAX_K
        flags = state.iw_T_extrapolated_cell
        if flags is None:
            flags = np.zeros(np.size(state.dIW_H21_cell), dtype=bool)
        w.T_extrapolated = np.asarray(flags, dtype=np.int8)
    if state.dIW_star_cell is not None:
        if 'dIW_star_s' in ds.variables:
            s = ds['dIW_star_s']
        else:
            s = ds.createVariable('dIW_star_s', np.float64, ('staggered',))
        s[:] = np.asarray(state.dIW_star_cell, dtype=float)
        s.units = 'log10 units rel. IW*'
        s.long_name = (
            'log10_fO2_s relative to the liquid Fe - liquid FeO buffer IW* '
            'at each cell T and P'
        )
        s.comment = (
            "metal_saturation_model 'iwstar' (metal_iwstar.py, Hirschmann 2022 Eq 8); the melt "
            'is supersaturated in metal where dIW_star_s < saturation_dIW_star'
        )
        s.saturation_dIW_star = float(state.dIW_star_sat)
    if 'fO2_top_index' in ds.variables:
        t = ds['fO2_top_index']
    else:
        t = ds.createVariable('fO2_top_index', np.int32)
    t.assignValue(int(state.fO2_cell))
    t.comment = (
        'staggered index of the uppermost melt cell (diagnostic; '
        'fO2_shift_IW_mantle is evaluated at 1 bar, not here)'
    )


# MeltRedoxState fields stored as ``redox_<name>`` so a resume continues the
# tracker; X is a module constant and the fO2 profiles are recomputed each step.
_STATE_CELL = {
    'phi_prev': '',
    'D_fe3_cell': '',
    'D_fe2_cell': '',
    'n_fe_metal_cell': 'mol',
    'm_solid_cell': 'kg',
    'n_fe2_solid_cell': 'mol',
    'n_fe3_solid_cell': 'mol',
    'a_fe_cell': '',
}
# Cell fields a snapshot written before they existed may lack (read_tracker_state).
_STATE_CELL_OPTIONAL = ('D_fe2_cell', 'm_solid_cell', 'n_fe2_solid_cell', 'n_fe3_solid_cell')
_STATE_SOLID = ('m_solid_cell', 'n_fe2_solid_cell', 'n_fe3_solid_cell')
_STATE_FLOAT = {
    'n_fe3_melt': 'mol',
    'n_fe2_melt': 'mol',
    'ferric_frac': '',
    'redox_ratio': '',
    'w_feo15': '',
    'n_sio2_free_melt': 'mol',
}
# Float fields a snapshot written before they existed may lack; they read as 0.
_STATE_FLOAT_OPTIONAL = ('n_sio2_free_melt',)
_STATE_INT = ('a_fe_max_cell', 'fO2_cell')
_STATE_BOOL = ('melt_exhausted', 'eos_coverage_logged', 'profile_pressure_term')


def _put_tracker_state(ds, state: MeltRedoxState) -> None:
    """Create or overwrite the ``redox_*`` tracker-state variables in an open
    dataset that has a ``staggered`` dimension of the state's length."""

    def var(name, dtype, dims=()):
        key = 'redox_' + name
        return ds[key] if key in ds.variables else ds.createVariable(key, dtype, dims)

    for name, units in _STATE_CELL.items():
        v = var(name, np.float64, ('staggered',))
        v[:] = np.asarray(getattr(state, name), dtype=float)
        v.units = units
    for name, units in _STATE_FLOAT.items():
        v = var(name, np.float64)
        v.assignValue(float(getattr(state, name)))
        v.units = units
    for name in _STATE_INT + _STATE_BOOL:
        var(name, np.int32).assignValue(int(getattr(state, name)))
    ds.redox_state_comment = (
        'redox_* variables: melt-redox tracker state after this step '
        '(interior_chem/redox.py MeltRedoxState), read back on resume'
    )


def read_tracker_state(fpath: str) -> MeltRedoxState | None:
    """Rebuild the MeltRedoxState stored by ``_put_tracker_state`` in
    ``fpath``. Returns None when the file is missing or carries no state
    (a snapshot written before the state was stored)."""
    import netCDF4 as nc

    if not os.path.isfile(fpath):
        return None
    with nc.Dataset(fpath) as ds:
        ds.set_auto_mask(False)
        if 'redox_n_fe2_melt' not in ds.variables:
            return None
        cell = [
            n
            for n in _STATE_CELL
            if n not in _STATE_CELL_OPTIONAL or 'redox_' + n in ds.variables
        ]
        kw = {n: np.array(ds['redox_' + n][:], dtype=float) for n in cell}
        kw.update(
            {
                n: float(ds['redox_' + n][...])
                for n in _STATE_FLOAT
                if n not in _STATE_FLOAT_OPTIONAL or 'redox_' + n in ds.variables
            }
        )
        kw.update({n: int(ds['redox_' + n][...]) for n in _STATE_INT})
        kw.update({n: bool(int(ds['redox_' + n][...])) for n in _STATE_BOOL})
    if 'D_fe2_cell' not in kw:
        # Stored before D(Fe2+) was per cell: take the regime of the stored D(Fe3+)
        brg = np.isclose(kw['D_fe3_cell'], D_FE3_BRG)
        kw['D_fe2_cell'] = np.where(brg, D_FE2_BRG, D_FE2_SHALLOW)
        log.warning(
            'Melt-redox state in %s has no per-cell D(Fe2+); using the current '
            'bridgmanite and Cpx/Opx values from here on',
            fpath,
        )
    if not all(n in kw for n in _STATE_SOLID):
        kw.update({n: np.zeros_like(kw['phi_prev']) for n in _STATE_SOLID})
        log.warning(
            'Melt-redox state in %s has no solid iron per cell; solid formed '
            'before this step returns no iron to the melt if it remelts',
            fpath,
        )
    return MeltRedoxState(**kw)


def restore_tracker_state(
    config: Config, dirs: dict, time: float, interior_o: Interior_t
) -> bool:
    """On resume, load the tracker state stored with the snapshot of the
    resume row at ``time`` [yr] into ``interior_o.redox_state``.

    Without it the first resumed step would reseed the reservoirs from
    ``planet.interior_chem.ferric_fraction_initial`` and drop the metal inventory. A
    snapshot without stored state (written before it was stored) is logged
    as a warning and the tracker restarts. Returns True if restored.
    """
    if config.planet.fO2_source != 'from_mantle_redox':
        return False
    path = _snapshot_path(config, dirs, time)
    state = read_tracker_state(path) if path is not None else None
    if state is None:
        log.warning(
            'Resume: no melt-redox tracker state at t = %.3f yr (%s); the tracker '
            'restarts from planet.interior_chem.ferric_fraction_initial = %.4g, so Fe3+/FeT and '
            'the metal inventory are reset at this step',
            float(time),
            path,
            float(config.planet.interior_chem.ferric_fraction_initial),
        )
        return False
    interior_o.redox_state = state
    log.info(
        'Resume: melt-redox tracker restored from %s (Fe3+/FeT = %.4f, metal = %.3e mol)',
        path,
        state.ferric_frac,
        float(np.sum(state.n_fe_metal_cell)),
    )
    return True


def effective_melt_fraction(phi, phi_solid: float = PHI_SOLID) -> np.ndarray:
    """Solver melt fraction with cells below ``phi_solid`` set to 0 (solid).

    ``phi_solid = 0`` keeps the solver's value, only clipping round-off
    negatives to 0. Used when the metal-saturation step is off: the
    threshold exists to keep trace melt from hosting the binding cell, so
    without the reaction crystallization follows the real melt fraction.
    """
    phi = np.asarray(phi, dtype=float)
    return np.where(phi < phi_solid, 0.0, np.maximum(phi, 0.0))


def global_melt_fraction(phi, mass) -> float:
    """Melt mass over the mass of all cells [dimensionless]; 0 without mass."""
    mass = np.asarray(mass, dtype=float)
    total = float(np.sum(mass))
    return float(np.sum(np.asarray(phi, dtype=float) * mass)) / total if total > 0 else 0.0


def _advance_or_hold(
    state: MeltRedoxState,
    phi: np.ndarray,
    mass: np.ndarray,
    pres: np.ndarray | None = None,
    temp: np.ndarray | None = None,
    coefficient_set: str = 'mgsio3',
) -> None:
    """Step 3-9 for one later call: hold the state while the global melt
    fraction is below MELT_FRACTION_MIN (Step 3c), otherwise move iron
    between melt and solid for the change from ``state.phi_prev`` to ``phi``.

    While held, ``phi_prev`` keeps the last tracked profile, so the first call
    back above the threshold applies the whole change since then: the cells
    that froze crystallise and the cells that remelted return their iron.

    'mgsio3_kd' needs the cell pressures ``pres`` [Pa] and temperatures
    ``temp`` [K]: its D(Fe2+) follows K_D(P, T) and the melt composition, and
    its Step 3d counts Fe2+ as FeSiO3."""
    kd = coefficient_set == 'mgsio3_kd'
    if kd and (pres is None or temp is None):
        raise ValueError(
            "partition_coefficients 'mgsio3_kd' needs cell pressures and temperatures"
        )
    if global_melt_fraction(phi, mass) < MELT_FRACTION_MIN:
        if not state.melt_exhausted:
            state.melt_exhausted = True
            log.info(
                'Melt redox tracking: global melt fraction below %.3g, holding '
                'ferric_frac=%.6f until it rises above it',
                MELT_FRACTION_MIN,
                state.ferric_frac,
            )
        return
    if state.melt_exhausted:
        state.melt_exhausted = False
        log.info(
            'Melt redox tracking: global melt fraction back above %.3g, tracking resumes',
            MELT_FRACTION_MIN,
        )

    # Step 3b: iron of the solid that remelted since the previous tracked call
    back_fe2, back_fe3, m_back = _fe_from_remelted_solid(state, phi, mass)
    remelted = bool(np.any(back_fe2 + back_fe3 > 0))

    # Step 3 (Eq 4-6): new solid from the decrease in melt fraction; Step 4
    # (Eq 9-11): the previous melt mass per cell carries the reservoirs
    new_solid_mass = mass * np.clip(state.phi_prev - phi, 0.0, None)
    M_melt_cell = _melt_mass(state, state.phi_prev * mass)
    crystallised = float(np.sum(M_melt_cell)) > 0
    delta_n_fe2 = delta_n_fe3 = np.zeros_like(phi)
    kd_cell = _kd_cells(state, pres, temp, new_solid_mass > 0) if kd else None
    if crystallised:
        # Step 5-7 (Eq 12-19): Fe2+/Fe3+ into the new solid, out of the melt
        args = (
            state.n_fe2_melt,
            state.n_fe3_melt,
            M_melt_cell,
            new_solid_mass,
            state.D_fe2_cell,
            state.D_fe3_cell,
        )
        if kd:
            delta_n_fe2, delta_n_fe3 = _fe_into_new_solid_cells_kd(
                *args, kd_cell, _free_sio2_mass(state)
            )
        else:
            delta_n_fe2, delta_n_fe3 = _fe_into_new_solid_cells(*args)
    n_fe2 = state.n_fe2_melt - float(np.sum(delta_n_fe2)) + float(np.sum(back_fe2))
    n_fe3 = state.n_fe3_melt - float(np.sum(delta_n_fe3)) + float(np.sum(back_fe3))

    # Step 3d: the melt cannot hold more iron oxide than its own mass; a step that
    # would make it so is not applied and the tracker holds as in Step 3c.
    M_melt = _melt_mass(state, float(np.sum(phi * mass)))
    mu_fe2, m_other = (MU_FESIO3, _free_sio2_mass(state)) if kd else (MU_FEO, 0.0)
    if _melt_iron_oxide_exceeds_melt(state, n_fe2, n_fe3, M_melt, mu_fe2, m_other):
        return
    state.iron_overflow_logged = False

    state.n_fe2_melt, state.n_fe3_melt = n_fe2, n_fe3
    state.m_solid_cell = state.m_solid_cell + new_solid_mass - m_back
    state.n_fe2_solid_cell = state.n_fe2_solid_cell + delta_n_fe2 - back_fe2
    state.n_fe3_solid_cell = state.n_fe3_solid_cell + delta_n_fe3 - back_fe3

    if crystallised or remelted:
        # Step 8-9 (Eq 20-24): ferric fraction and redox ratio
        _update_ratios(state)
    if kd:
        _set_kd_d_fe2(state, kd_cell, M_melt)
    state.phi_prev = phi.copy()


def _melt_iron_oxide_exceeds_melt(
    state: MeltRedoxState,
    n_fe2: float,
    n_fe3: float,
    M_melt: float,
    mu_fe2: float = MU_FEO,
    m_other: float = 0.0,
) -> bool:
    """Step 3d: True when the melt FeO + FeO1.5 of the reservoirs ``n_fe2``,
    ``n_fe3`` [mol] would weigh more than the melt ``M_melt`` [kg] it is
    dissolved in, which no mass balance allows. Logs a warning with the mass
    ratio once per episode (``state.iron_overflow_logged``). ``mu_fe2``
    [kg/mol] is the mass carried per Fe2+: MU_FEO, or MU_FESIO3 for
    'mgsio3_kd', where the check means the melt has no Mg left; there
    ``m_other`` [kg] adds the free SiO2 (_free_sio2_mass). ``M_melt`` is the
    melt left after metal separation (_melt_mass).

    Constant D < 1 enriches the melt in iron without bound as it vanishes
    (Step 3c); MELT_FRACTION_MIN normally stops the tracker first, and this
    check holds it wherever that threshold does not."""
    M_ox = n_fe2 * mu_fe2 + n_fe3 * MU_FEO15 + m_other
    if M_melt > 0.0 and M_ox <= M_melt:
        return False
    if not state.iron_overflow_logged:
        state.iron_overflow_logged = True
        log.warning(
            'Melt redox tracking: this step would leave %.3e kg of FeO + FeO1.5 in '
            '%.3e kg of melt (ratio %.3g > 1); the step is not applied and '
            'ferric_frac=%.6f is held until the melt can carry its iron again',
            M_ox,
            M_melt,
            M_ox / M_melt if M_melt > 0.0 else float('inf'),
            state.ferric_frac,
        )
    return True


def _relaxation_mode(interior_o: Interior_t, config: Config, dt: float | None) -> str:
    """config.planet.interior_chem.metal_saturation_relaxation, checked before
    the tracker changes any state: 'convective_transit' needs the step ``dt``
    [yr] and the eddy diffusivity of the interior solver (only Aragog has it)."""
    mode = str(config.planet.interior_chem.metal_saturation_relaxation)
    if mode not in mrel.RELAXATION_MODES:
        raise ValueError(
            f'unknown metal_saturation_relaxation {mode!r}; expected one of '
            f'{mrel.RELAXATION_MODES}'
        )
    if mode == 'convective_transit':
        if dt is None:
            raise ValueError("metal_saturation_relaxation 'convective_transit' needs dt")
        if getattr(interior_o, 'eddy_diff_b', None) is None:
            raise ValueError(
                "metal_saturation_relaxation 'convective_transit' needs the eddy "
                'diffusivity of the interior solver, which only the Aragog '
                "interior provides (interior_energetics.module = 'aragog')"
            )
    return mode


def _convective_transit(
    interior_o: Interior_t, phi: np.ndarray, pres: np.ndarray, config: Config
) -> Callable[[int], float]:
    """Delivery time [s] from the top of the melt column (the shallowest cell
    with ``phi`` > 0) to a given cell, at the mixing-length velocity of the
    interior solver (metal_relaxation.py). Raises when the interior provides
    no eddy diffusivity (only Aragog does)."""
    radius = np.asarray(interior_o.radius, dtype=float)
    profile = str(config.interior_energetics.mixing_length)
    v_cell = mrel.cell_velocity(radius, interior_o.eddy_diff_b, profile)
    i_top = int(np.argmin(np.where(phi > 0.0, pres, np.inf)))
    return lambda i: mrel.transit_time(radius, v_cell, i, i_top)


def update_melt_redox(
    interior_o: Interior_t, hf_row: dict, config: Config, dt: float | None = None
) -> None:
    """Advance the melt Fe3+/Fe2+ tracking by one coupling-loop timestep,
    compute the radial Eq 13 fO2 profile (diagnostic), and write the
    surface (1 bar) Delta-IW into hf_row. ``dt`` [yr] is the interior step
    just taken; only the 'convective_transit' metal relaxation reads it.

    No-op unless config.planet.fO2_source == 'from_mantle_redox'. Call
    once per run_interior invocation, after interior_o.phi/mass/pres/temp
    are finalised for this step.

    Writes:
        hf_row['fO2_shift_IW_mantle'] - surface (1 bar) Delta-IW this step
        hf_row['ferric_frac_mantle']  - global melt Fe3+/FeT this step

    The surface value is not that of a cell at depth: its pressure term
    against the 1-bar buffer would shift it by tens of log units once the
    shallow melt has frozen. Below outgas.T_floor, Eq 13 gives offsets of -10
    or lower that the chemistry cannot solve, hence max(T_magma, T_floor).
    """
    if config.planet.fO2_source != 'from_mantle_redox':
        return

    # Effective melt fraction for every step below: phi < PHI_SOLID is solid,
    # unless metal saturation is off, where the solver's phi is used as is.
    react = bool(config.planet.interior_chem.metal_saturation)
    eos_model = str(config.planet.interior_chem.redox_dV_eos)
    location = str(config.planet.interior_chem.metal_saturation_cell)
    feo_volume = str(config.planet.interior_chem.feo_volume)
    metal_model = str(config.planet.interior_chem.metal_saturation_model)
    a_fe_metal = float(config.planet.interior_chem.metal_activity)
    at_start = bool(config.planet.interior_chem.metal_saturation_at_start)
    phi = effective_melt_fraction(interior_o.phi, PHI_SOLID if react else 0.0)
    mass = np.asarray(interior_o.mass, dtype=float)
    pres = np.asarray(interior_o.pres, dtype=float)

    first_call = interior_o.redox_state is None
    relaxation = _relaxation_mode(interior_o, config, dt) if react else 'none'

    coefficient_set = str(config.planet.interior_chem.partition_coefficients)
    temp = np.asarray(interior_o.temp, dtype=float)
    if first_call:
        f_0 = float(config.planet.interior_chem.ferric_fraction_initial)
        interior_o.redox_state = _init_state(phi, mass, pres, f_0, coefficient_set, temp)
        interior_o.redox_state.melt_exhausted = (
            global_melt_fraction(phi, mass) < MELT_FRACTION_MIN
        )
        log.info(
            'Melt redox tracking initialised: n_FeT_melt=%.3e mol, f_0=%.3f, '
            'partition coefficients %s',
            interior_o.redox_state.n_fe3_melt + interior_o.redox_state.n_fe2_melt,
            f_0,
            coefficient_set,
        )
    else:
        state = interior_o.redox_state
        if state.phi_prev.shape != phi.shape:
            raise ValueError(
                f'Melt-redox state has {state.phi_prev.size} cells but the interior '
                f'grid has {phi.size}; a resumed state must match the run grid'
            )
        _advance_or_hold(state, phi, mass, pres, temp, coefficient_set)

    state = interior_o.redox_state

    # Step 9a-9h: Fe metal saturation, only with planet.interior_chem.metal_saturation True (a_Fe
    # is not evaluated otherwise); on the first call only with metal_saturation_at_start.
    xi = 0.0
    checked = react and (at_start or not first_call) and not state.melt_exhausted
    state.dIW_star_sat = float('nan')
    transit = None
    if checked:
        if relaxation == 'convective_transit':
            transit = _convective_transit(interior_o, phi, pres, config)
        xi = _metal_saturation_step(
            state,
            temp,
            pres,
            phi,
            mass,
            eos_model,
            location,
            feo_volume,
            fesio3_basis=coefficient_set == 'mgsio3_kd',
            transit=transit,
            dt_s=float(dt or 0.0) * secs_per_year,
            model=metal_model,
            a_fe_metal=a_fe_metal,
        )
        if xi != 0.0:
            _update_ratios(state)

    # Step 10a: diagnostic radial fO2 profile, Eq 13 at each cell's (T, P) with
    # int(dV dP) and IW_H21(T, P); at 1 bar unless metal saturation or fO2_pressure_term.
    with_p = react or bool(config.planet.interior_chem.fO2_pressure_term)
    P_gpa = pres / 1e9
    melt = phi > 0.0
    prof, _ = _log10_fO2_profile(
        state.redox_ratio, temp, P_gpa, state.X, pressure_term=with_p, eos_model=eos_model
    )
    P_buffer = P_gpa if with_p else np.full_like(P_gpa, P_1BAR_GPA)
    state.profile_pressure_term = with_p
    state.log10_fO2_cell = np.where(melt, prof, np.nan)
    dIW = state.log10_fO2_cell - _iw_buffer(temp, P_buffer)
    state.dIW_H21_cell = np.where(P_buffer > IW_P_MAX_GPA, np.nan, dIW)
    state.iw_T_extrapolated_cell = np.isfinite(state.dIW_H21_cell) & (temp > IW_T_MAX_K)
    if react and metal_model == 'iwstar':
        state.dIW_star_cell = state.log10_fO2_cell - miw.log10_fO2_iwstar(temp, P_gpa)
    candidates = melt if np.any(melt) else np.ones_like(melt, dtype=bool)
    state.fO2_cell = int(np.argmin(np.where(candidates, pres, np.inf)))

    # Step 10b: surface Delta-IW at 1 bar without int(dV dP) (Schaefer fO2lowP_H22.m),
    # at the temperature the outgassing solves at, max(T_magma, outgas.T_floor);
    # module docstring, Step 10.
    T_floor = float(config.outgas.T_floor)
    T_magma = float(hf_row['T_magma'])
    T_out = max(T_magma, T_floor)
    if T_out > T_magma:
        log.warning(
            'Melt redox: T_magma = %.1f K is below outgas.T_floor = %.1f K; '
            'surface fO2 and Delta-IW are evaluated at %.1f K, the temperature '
            'the outgassing uses',
            T_magma,
            T_floor,
            T_out,
        )
    log10_fO2_surf = _log10_fO2_surface(state.redox_ratio, T_out, state.X)
    dIW = log10_fO2_surf - float(_IW(T_out))

    hf_row['fO2_shift_IW_mantle'] = dIW
    hf_row['ferric_frac_mantle'] = state.ferric_frac

    # Per-step summary at INFO, so the metal state is visible without DEBUG
    n_metal_total = float(np.sum(state.n_fe_metal_cell))
    if first_call and not at_start:
        metal_msg = 'not checked (first step)'
    elif state.melt_exhausted:
        metal_msg = 'not checked (melt fraction below %.3g)' % MELT_FRACTION_MIN
    elif not react:
        metal_msg = 'not checked (metal saturation off)'
    elif xi > 0.0:
        metal_msg = 'metal formed (%.3e mol this step)' % xi
    else:
        metal_msg = 'no metal formed'
    tau_yr = state.tau_metal_s / secs_per_year if transit is not None else float('nan')
    if not math.isnan(tau_yr):
        metal_msg += '; convective delivery time %.3e yr (dt = %.3e yr)' % (tau_yr, dt)
    log.info(
        'Metal redox state: %s; cumulative metal=%.3e mol, '
        'Fe3+/FeT=%.4f, surface dIW=%+.3f (1 bar, T=%.0f K)',
        metal_msg,
        n_metal_total,
        state.ferric_frac,
        dIW,
        T_out,
    )

    # Step 11: metal-saturation diagnostics, written whether or not the check ran.
    # With saturation off a_Fe is never evaluated, so it is reported as 0.
    # a_Fe of the tested cell (the maximum with 'max_afe', the base with 'base'),
    # which is where any metal formed this step was deposited. -1: no cell tested.
    tested = state.a_fe_max_cell
    hf_row['a_fe_max_mantle'] = float(state.a_fe_cell[tested]) if react and tested >= 0 else 0.0
    hf_row['a_fe_max_cell_mantle'] = float(state.a_fe_max_cell if checked else -1)
    hf_row['n_fe_metal_mantle'] = float(np.sum(state.n_fe_metal_cell))
    # Same cumulative metal as a mass: moles times the molar mass of Fe.
    hf_row['fe_metal_kg_mantle'] = hf_row['n_fe_metal_mantle'] * element_mmw['Fe']
    # Reaction extent this step: moles of metal formed (>= 0; no
    # redissolution).
    hf_row['n_fe_metal_step_mantle'] = xi
    # Convective delivery time to the tested cell [yr]; -1 when not evaluated
    # (relaxation 'none' or no cell tested), inf when convection does not reach it.
    hf_row['tau_metal_mantle'] = -1.0 if math.isnan(tau_yr) else tau_yr
