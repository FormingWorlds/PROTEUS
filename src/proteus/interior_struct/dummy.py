"""Dummy interior structure module using Noack & Lasbleis (2020) scaling laws.

Analytical parameterizations for rocky planet interior structure, calibrated
against full interior structure models for 0.8-2 M_Earth with variable iron
content. Provides all radial profiles (P, rho, g, T) needed by SPIDER/Aragog
without EOS tables or iterative solvers.

Reference: Noack & Lasbleis (2020), A&A 638, A129.
    "Parameterisations of interior properties of rocky planets"
    https://doi.org/10.1051/0004-6361/202037723
"""

from __future__ import annotations

import logging
import os
import tempfile
from typing import TYPE_CHECKING

import numpy as np

from proteus.interior_struct.common import volatile_mass_change
from proteus.utils.constants import (
    FEI2021_LIQUIDUS_P_CALIB_PA,
    M_earth,
    const_G,
    noble_gases,
    vol_element_list,
)
from proteus.utils.phys import surface_gravity
from proteus.utils.structure_estimate import (
    iron_fractions as _iron_fractions,
)
from proteus.utils.structure_estimate import (
    nl20_core_radius_km,
    nl20_planet_radius_km,
)

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

# Earth mass in kg (for scaling law normalization)
M_EARTH_KG = M_earth

# Interior masses [M_earth] the Noack & Lasbleis (2020) laws are fitted over
NL20_MASS_RANGE = (0.8, 2.0)


def inventory_mass(hf_row: dict) -> float:
    """Return the element inventory [kg] that ``M_ele`` sums: ``vol_element_list + noble_gases``
    less the O that the rock mass still holds, ``O_kg_from_silicate``."""
    total = sum(float(hf_row.get(e + '_kg_total', 0.0)) for e in vol_element_list + noble_gases)
    return total - float(hf_row.get('O_kg_from_silicate', 0.0))


def planet_mass_target(config: Config, hf_row: dict) -> float:
    """Return the total planet mass [kg]: ``planet.mass_tot`` plus the ``M_volatile_change`` ledger."""
    return config.planet.mass_tot * M_EARTH_KG + volatile_mass_change(hf_row)


def interior_mass_target(config: Config, hf_row: dict) -> float:
    """Return the interior mass [kg]: the planet mass less the element inventory."""
    return planet_mass_target(config, hf_row) - inventory_mass(hf_row)


def _interior_mass(config: Config, hf_row: dict) -> float:
    """Return ``interior_mass_target`` [kg]; raise when it is not finite and positive."""
    m_vol = inventory_mass(hf_row)
    if not np.isfinite(m_vol):
        raise RuntimeError(
            f'Dummy structure: the volatile inventory is not finite ({m_vol!r} kg).'
        )
    M_p = interior_mass_target(config, hf_row)
    if not (np.isfinite(M_p) and M_p > 0.0):
        raise RuntimeError(
            f'Dummy structure: interior mass {M_p!r} kg is not finite and positive; the '
            'volatile inventory must stay below planet.mass_tot plus M_volatile_change.'
        )
    return M_p


def warn_on_leaving_fit_range(m_prev: float, m_new: float) -> None:
    """Warn when the interior mass [kg] leaves the Noack & Lasbleis (2020) fit range.

    A previous mass outside the range does not warn again; 0 or NaN is no previous solve.
    """
    lo, hi = NL20_MASS_RANGE
    new_outside = not lo <= m_new / M_EARTH_KG <= hi
    prev_outside = m_prev > 0.0 and not lo <= m_prev / M_EARTH_KG <= hi  # NaN, 0: no solve
    if new_outside and not prev_outside:
        log.warning(
            'Dummy structure: interior mass %.3f M_earth is outside the %.1f-%.1f M_earth '
            'range that the Noack & Lasbleis (2020) laws are fitted over.',
            m_new / M_EARTH_KG,
            lo,
            hi,
        )


def restore_structure_mass(config: Config, hf_all, last_init: dict) -> None:
    """Set a missing ``M_int_struct`` in the last row of a resumed helpfile ``hf_all``.

    A run saved without the column resumes with 0 (or NaN). The structure mass is then
    ``interior_mass_target`` of the last init row ``last_init`` plus all the impactor rock
    accreted up to the last row: ``planet.mass_tot`` of the configuration holds none of it, so
    call this before ``restore_accretion_state``. ``M_int`` is not used, since an energetics
    module can set it. The main loop reads its first row from ``hf_all``.

    Raises
    ------
    RuntimeError
        If that mass is not finite and positive.
    """
    last = hf_all.index[-1]
    stored = float(hf_all.at[last, 'M_int_struct'])
    if stored == 0.0 or np.isnan(stored):
        rock = float(hf_all.at[last, 'M_accreted_rock'])
        mass = interior_mass_target(config, last_init) + rock
        if not 0.0 < mass < np.inf:
            raise RuntimeError(
                f'Cannot resume: the mass rule of the last init row plus M_accreted_rock of the '
                f'last row ({rock!r} kg) gives M_int_struct = {mass!r} kg, which is not finite '
                'and positive.'
            )
        hf_all.loc[last, 'M_int_struct'] = mass


def _refuse_another_level_count(config: Config, time: float, outdir: str) -> None:
    """Raise if the interior snapshot at ``time`` [yr] holds another number of levels than
    ``interior_energetics.num_levels``. The stored profile counts only when the snapshot gives
    no level count: an interrupted write can cut it, and the rewrite repairs it."""
    from proteus.interior_energetics.aragog_resume import read_snapshot_levels

    num_levels = int(config.interior_energetics.num_levels)
    path, levels = read_snapshot_levels(outdir, time)
    if levels is None:
        path = os.path.join(outdir, 'data', 'zalmoxis_output.dat')
        if not os.path.isfile(path):
            return
        try:
            levels = np.loadtxt(path, ndmin=2).shape[0]
            if levels == 0:
                raise ValueError('it holds no level')
        except ValueError as err:
            raise RuntimeError(
                f'Resume refused: {path} cannot be read ({err}), and no interior snapshot '
                f'at {time:.6e} yr holds the entropy to resume from. Start the run again '
                'from t = 0.'
            ) from err
    if levels != num_levels:
        raise RuntimeError(
            f'Resume refused: interior_energetics.num_levels = {num_levels}, but {path} '
            f'holds {levels} levels. Set num_levels to the value of the run.'
        )


def rewrite_structure_profile(config: Config, row: dict, outdir: str) -> None:
    """Write the mantle profile of a resumed row again, for Aragog to read.

    The profile file holds the last structure solve, which a later impact can have replaced.
    The structure is solved at ``M_int_struct`` of the row in a scratch directory, and its
    files replace those of the run only after every check here has passed, so a resume that
    this function refuses changes no file. ``row`` is not changed.

    Parameters
    ----------
    config : Config
        PROTEUS configuration of the resumed run.
    row : dict
        Helpfile row that the run resumes from. Read: ``Time`` [yr], ``M_int_struct``,
        ``M_int``, ``M_core`` [kg], ``R_core``, ``R_int`` [m] and ``core_density`` [kg m-3].
    outdir : str
        Output directory of the run; the profile goes to ``data/zalmoxis_output.dat``.

    Raises
    ------
    RuntimeError
        If a saved mass, radius or core density is not finite and positive, a stored level
        count is not ``interior_energetics.num_levels``, or ``M_int`` is more than 1e-9 off
        ``M_int_struct``. Also if the solved ``M_core``, ``R_core``, ``R_int`` or
        ``core_density`` is more than 1e-9 off the row.
    """
    core_units = {'M_core': 'kg', 'R_core': 'm', 'R_int': 'm', 'core_density': 'kg m-3'}
    for key, unit in {'M_int_struct': 'kg', 'M_int': 'kg', **core_units}.items():
        raw = row.get(key)
        value = np.nan if raw is None else float(raw)
        if not 0.0 < value < np.inf:
            raise RuntimeError(
                f'Resume refused: {key} = {value!r} {unit} of the last row '
                'is not finite and positive, so the dummy structure profile cannot be written.'
            )
    mass = float(row['M_int_struct'])
    if not np.isclose(row['M_int'], mass, rtol=1e-9, atol=0.0):
        raise RuntimeError(
            f'Resume refused: M_int = {row["M_int"]:.9e} kg of the last row is not the mass of '
            f'the dummy structure, M_int_struct = {mass:.9e} kg. The run integrated Aragog on '
            'another mantle profile, such as the Adams-Williamson profile that some PROTEUS '
            'versions use with the dummy structure. Start the run again from t = 0, or resume '
            'it with the PROTEUS version that wrote it.'
        )
    _refuse_another_level_count(config, float(row['Time']), outdir)
    with tempfile.TemporaryDirectory(dir=outdir) as scratch:
        solved = dict(row)
        solve_dummy_structure(config, solved, scratch, mass=mass, check_range=False)
        for key in ('M_core', 'R_core', 'R_int', 'core_density'):
            if not np.isclose(solved[key], row[key], rtol=1e-9, atol=0.0):
                raise RuntimeError(
                    f'Resume refused: the dummy structure at M_int_struct = {mass:.9e} kg gives '
                    f'{key} = {solved[key]:.9e}, the last row {row[key]:.9e}. Either '
                    'interior_struct.core_frac or core_frac_mode differs from the run, or '
                    'M_int_struct is not the mass of the structure solve that set the row.'
                )
        os.makedirs(os.path.join(outdir, 'data'), exist_ok=True)
        for name in os.listdir(os.path.join(scratch, 'data')):
            os.replace(os.path.join(scratch, 'data', name), os.path.join(outdir, 'data', name))


def rescale_mantle_split(hf_row: dict, m_mantle_trial: float) -> None:
    """Scale ``M_mantle_liquid`` and ``M_mantle_solid`` from ``m_mantle_trial`` to ``M_mantle``.

    The interior step of an init loop splits the mantle of the structure it was given; the
    melt fraction of that split holds for the mantle the secant solve then finds.
    """
    if m_mantle_trial > 0.0:
        scale = hf_row['M_mantle'] / m_mantle_trial
        liquid, solid = hf_row['M_mantle_liquid'] * scale, hf_row['M_mantle_solid'] * scale
        hf_row['M_mantle_liquid'], hf_row['M_mantle_solid'] = liquid, solid


def solve_dummy_structure(
    config: Config,
    hf_row: dict,
    outdir: str,
    num_spider_nodes: int = 0,
    mass: float | None = None,
    check_range: bool = True,
):
    """Solve interior structure using Noack & Lasbleis (2020) scaling laws.

    Parameters
    ----------
    config : Config
        PROTEUS configuration.
    hf_row : dict
        Helpfile row (updated in place).
    outdir : str
        Output directory.
    num_spider_nodes : int
        Number of SPIDER mesh nodes (0 = no SPIDER mesh file).
    mass : float or None
        Interior mass [kg] to solve for, recorded as ``M_int_struct``. None takes
        ``interior_mass_target``, the planet mass less the inventory of ``hf_row``: a
        trial of the init stage that neither records the mass nor warns.
    check_range : bool
        Warn when an explicit mass leaves the fit range of the scaling laws; the
        trial masses of the secant solve do not.

    Returns
    -------
    spider_mesh_file : str or None
        Path to the SPIDER mesh file, if generated.

    Raises
    ------
    RuntimeError
        If the inventory is not finite, or the interior mass is not finite and
        positive, as when the inventory is at least the planet mass.
    """
    if mass is None:
        M_p = _interior_mass(config, hf_row)  # [kg]
    else:
        M_p = float(mass)
        if not (np.isfinite(M_p) and M_p > 0.0):
            raise RuntimeError(
                f'Dummy structure: trial interior mass {M_p!r} kg of the secant solve is not '
                'finite and positive.'
            )
    m_ratio = M_p / M_EARTH_KG
    if mass is not None and check_range:
        warn_on_leaving_fit_range(float(hf_row.get('M_int_struct') or 0.0), M_p)

    # Iron fractions
    x_cmf, x_fe, x_fem = _iron_fractions(
        config.interior_struct.core_frac,
        config.interior_struct.core_frac_mode,
        mass_tot_M_earth=m_ratio,
    )
    log.debug(
        'Dummy structure: M_p=%.4f M_earth, core_frac=%.3f (%s), x_cmf=%.3f',
        m_ratio,
        config.interior_struct.core_frac,
        config.interior_struct.core_frac_mode,
        x_cmf,
    )

    # --- Noack & Lasbleis (2020) scaling laws ---

    # NL20 Eq. 5 / Eq. 9, shared with structure_estimate so the radius-mode
    # core-fraction inversion round-trips to the same R_c/R_p here.
    R_p_km = nl20_planet_radius_km(x_fe, m_ratio)
    R_p = R_p_km * 1e3  # [m]
    R_c_km = nl20_core_radius_km(x_cmf, m_ratio)
    R_c = R_c_km * 1e3  # [m]

    # Clamp core radius to be smaller than planet radius
    if R_c >= R_p:
        R_c = 0.9 * R_p
        log.warning('Core radius clamped to 0.9 * R_p (%.0f km)', R_c / 1e3)

    # Eq. 11: Average core density [kg/m^3]
    rho_c = x_cmf * M_p / (4.0 / 3.0 * np.pi * R_c**3)

    # Eq. 12: Average mantle density [kg/m^3]
    rho_m = (1.0 - x_cmf) * M_p / (4.0 / 3.0 * np.pi * (R_p**3 - R_c**3))

    # Eq. 13: Surface gravitational acceleration [m/s^2]
    g_surf = surface_gravity(M_p, R_p)

    # Eq. 14: CMB gravitational acceleration [m/s^2]
    g_cmb = const_G * x_cmf * M_p / R_c**2

    # Eq. 15: Average mantle gravity
    g_m_av = 0.5 * (g_surf + g_cmb)

    # Eq. 16: CMB pressure [Pa]
    P_cmb = g_m_av * rho_m * (R_p - R_c)  # [Pa]

    # Eq. 19: Average mantle heat capacity [J/kg/K]
    Cp_m = 1275.0 - 585.0 * x_fem**1.06

    # Eq. 18: Average mantle thermal expansivity [1/K]
    alpha_m = (13.0 + 0.738 * x_cmf - 11.0 * m_ratio**0.04) * 1e-5

    # Core mass and mantle mass
    M_core = x_cmf * M_p

    # Core heat capacity (Dulong-Petit for iron, ~450 J/kg/K)
    cfg_heatcap = config.interior_struct.core_heatcap
    core_heatcap = 450.0 if cfg_heatcap == 'self' else float(cfg_heatcap)

    log.info(
        'Dummy structure (Noack & Lasbleis 2020): '
        'R_p=%.0f km, R_c=%.0f km, M_p=%.2e kg, X_CMF=%.3f, X_Fe=%.3f',
        R_p_km,
        R_c_km,
        M_p,
        x_cmf,
        x_fe,
    )
    log.info(
        '  rho_core=%.0f kg/m^3, rho_mantle=%.0f kg/m^3, g_surf=%.2f m/s^2, P_cmb=%.1f GPa',
        rho_c,
        rho_m,
        g_surf,
        P_cmb * 1e-9,
    )

    # The dummy (Noack & Lasbleis) structure derives core density from the core
    # mass fraction and planet mass, so a numeric core_density is not applied
    # here (unlike core_heatcap above). Warn rather than silently diverge from
    # the configured value.
    cfg_density = getattr(config.interior_struct, 'core_density', 'self')
    if cfg_density != 'self' and not np.isclose(float(cfg_density), rho_c, rtol=1e-3):
        log.warning(
            'Configured core_density=%.0f kg/m^3 is not applied by the dummy '
            '(Noack & Lasbleis) structure, which derives rho_core=%.0f kg/m^3 '
            "from the core mass fraction and planet mass. Set core_density='self' "
            "or use interior_struct.module='zalmoxis' to control it.",
            float(cfg_density),
            rho_c,
        )

    # --- Build radial profiles on a mesh ---

    num_levels = config.interior_energetics.num_levels
    N = num_levels  # staggered nodes (mantle only, CMB to surface)

    # Radii: mantle from R_c to R_p (ascending)
    r_stag = np.linspace(R_c, R_p, N)

    # Pressure: linear hydrostatic (Eq. 16 generalized)
    P_stag = P_cmb * (1.0 - (r_stag - R_c) / (R_p - R_c))
    P_stag = np.maximum(P_stag, 1e5)  # floor at 1 bar

    # Density: linear interpolation between rho_c at CMB and rho_m at surface
    # (simplified; real profile has a jump at CMB)
    rho_stag = rho_m * np.ones(N)

    # Gravity: linear interpolation
    g_stag = g_cmb + (g_surf - g_cmb) * (r_stag - R_c) / (R_p - R_c)

    # Temperature profile from planet.temperature_mode
    T_stag = _build_temperature_profile(
        config, r_stag, P_stag, R_c, R_p, alpha_m, Cp_m, rho_m, g_m_av
    )

    # --- Update hf_row ---

    hf_row['R_int'] = R_p
    hf_row['R_core'] = R_c
    hf_row['M_int'] = M_p
    if mass is not None:
        hf_row['M_int_struct'] = M_p
    hf_row['M_core'] = M_core
    hf_row['gravity'] = g_surf
    hf_row['core_density'] = rho_c
    hf_row['core_heatcap'] = core_heatcap

    # --- Write output files ---

    data_dir = os.path.join(outdir, 'data')
    os.makedirs(data_dir, exist_ok=True)

    # zalmoxis_output.dat: mantle profiles (CMB to surface, ascending r)
    output_file = os.path.join(data_dir, 'zalmoxis_output.dat')
    data = np.column_stack([r_stag, P_stag, rho_stag, g_stag, T_stag])
    np.savetxt(output_file, data, fmt='%.17e', header='r[m] P[Pa] rho[kg/m3] g[m/s2] T[K]')
    log.info('Dummy structure output: %s', output_file)

    # zalmoxis_output_temp.txt: temperature on Aragog mesh
    temp_file = os.path.join(data_dir, 'zalmoxis_output_temp.txt')
    np.savetxt(temp_file, T_stag)

    # SPIDER mesh file (if requested)
    spider_mesh_file = None
    if num_spider_nodes > 0:
        spider_mesh_file = _write_spider_mesh(
            data_dir,
            r_stag,
            P_stag,
            rho_stag,
            g_stag,
            R_c,
            R_p,
            num_spider_nodes,
        )

    return spider_mesh_file


def _build_temperature_profile(config, r_stag, P_stag, R_c, R_p, alpha_m, Cp_m, rho_m, g_m_av):
    """Build temperature profile based on planet.temperature_mode.

    Parameters
    ----------
    config : Config
    r_stag : ndarray
        Radii [m], ascending from CMB to surface.
    P_stag : ndarray
        Pressure [Pa].
    R_c, R_p : float
        Core and planet radii [m].
    alpha_m, Cp_m : float
        Mantle thermal expansivity [1/K] and heat capacity [J/kg/K].
    rho_m : float
        Mantle density [kg/m^3].
    g_m_av : float
        Average mantle gravity [m/s^2].

    Returns
    -------
    T_stag : ndarray
        Temperature at each radius [K].
    """
    mode = config.planet.temperature_mode
    T_surf = config.planet.tsurf_init
    N = len(r_stag)

    if mode == 'isothermal':
        return np.full(N, T_surf)

    elif mode == 'isentropic':
        # Entropy-based IC: T from the analytical formula T = T_ref * exp((S-S_ref)/Cp).
        # When paired with const_properties, the interior solver uses this same formula.
        # The structure module just needs a reasonable T profile for hf_row initialization.
        # Use the adiabatic profile from T_surf as a proxy.
        T = np.zeros(N)
        T[-1] = T_surf
        for i in range(N - 2, -1, -1):
            dr = r_stag[i + 1] - r_stag[i]
            dTdr = -alpha_m * T[i + 1] * g_m_av / Cp_m
            T[i] = T[i + 1] - dTdr * dr
        return T

    elif mode == 'linear':
        T_center = config.planet.tcenter_init
        return T_center + (T_surf - T_center) * (r_stag - R_c) / (R_p - R_c)

    elif mode == 'adiabatic':
        # Adiabatic gradient: dT/dr = -alpha * T * g / Cp (negative = T increases inward)
        # Integrate from surface (r_stag[-1]) inward
        # Use Noack & Lasbleis Eq. 22 approach with nabla_ad ~ alpha * g * T / (rho * Cp)
        T = np.zeros(N)
        T[-1] = T_surf  # surface
        for i in range(N - 2, -1, -1):
            dr = r_stag[i + 1] - r_stag[i]  # positive (ascending mesh)
            # dT/dr < 0 (T increases inward), so T[i] > T[i+1]
            dTdr = -alpha_m * T[i + 1] * g_m_av / Cp_m
            T[i] = T[i + 1] - dTdr * dr  # subtract because dr > 0 and dT/dr < 0
        return T

    elif mode == 'liquidus_super':
        # Coarse CMB-anchored placeholder T(r) for the dummy structure only:
        # T_cmb = T_liq_Fei2021(P_cmb) + delta_T_super, integrated upward with
        # constant alpha/Cp/g. The energetics initial entropy does not use this
        # anchor; it is solved on the run's P-S tables, so this anchor affects
        # only the dummy structure's density profile.
        try:
            from zalmoxis.melting_curves import paleos_liquidus
        except (ImportError, ModuleNotFoundError) as e:
            raise RuntimeError(
                'liquidus_super mode requires Zalmoxis '
                '(zalmoxis.melting_curves.paleos_liquidus); import failed: '
                f"{e}. Use temperature_mode='adiabatic_from_cmb' for a "
                'structure-solver-free initial condition.'
            )

        P_cmb = float(P_stag[0])
        if P_cmb > FEI2021_LIQUIDUS_P_CALIB_PA:
            log.warning(
                'Dummy liquidus_super: P_cmb=%.0f GPa exceeds the Fei+2021 '
                'MgSiO3 melting-curve calibration (~%.0f GPa); the CMB anchor '
                'is an extrapolation at this planet mass.',
                P_cmb / 1e9,
                FEI2021_LIQUIDUS_P_CALIB_PA / 1e9,
            )
        T_liq = float(paleos_liquidus(P_cmb))
        delta = float(config.planet.delta_T_super)
        T_cmb = T_liq + delta
        log.info(
            'Dummy liquidus_super: P_cmb=%.2e Pa -> T_liq_Fei2021=%.0f K '
            '+ delta_T_super=%.0f K = T_cmb=%.0f K',
            P_cmb,
            T_liq,
            delta,
            T_cmb,
        )
        T = np.zeros(N)
        T[0] = T_cmb
        for i in range(1, N):
            dr = r_stag[i] - r_stag[i - 1]
            dTdr = -alpha_m * T[i - 1] * g_m_av / Cp_m
            T[i] = T[i - 1] + dTdr * dr  # T decreases outward
        # The constant-coefficient linearized adiabat can overshoot downward
        # over a deep, high-gravity mantle and dip below the liquidus toward
        # the surface. Clamp to the local liquidus so the profile stays molten,
        # consistent with the superliquidus intent of this mode.
        T_liq_profile = paleos_liquidus(P_stag)
        undershoot = T < T_liq_profile
        if np.any(undershoot):
            log.warning(
                'Dummy liquidus_super: linearized adiabat dipped below the '
                'liquidus at %d of %d levels; clamping those to the local '
                'liquidus to keep the initial profile molten.',
                int(np.count_nonzero(undershoot)),
                N,
            )
            T = np.maximum(T, T_liq_profile)
        return T

    elif mode == 'accretion':
        # White & Li (2025) computes T_surf from accretion energy.
        # For the dummy module, use a simplified version:
        # T_cmb from Noack & Lasbleis Eq. 20 (hot silicate melting)
        fe_m = 0.1  # Earth-like mantle iron number
        P_cmb_GPa = P_stag[0] * 1e-9
        T_cmb = 5400.0 * (P_cmb_GPa / 140.0) ** 0.48 / (1.0 - np.log(1.0 - fe_m))
        # Adiabat from CMB to surface
        T = np.zeros(N)
        T[0] = T_cmb
        for i in range(1, N):
            dr = r_stag[i] - r_stag[i - 1]
            dTdr = -alpha_m * T[i - 1] * g_m_av / Cp_m
            T[i] = T[i - 1] + dTdr * dr  # T decreases outward
        # Store computed T_surf for downstream use
        log.info(
            'Dummy accretion mode: T_cmb=%.0f K, T_surf=%.0f K (from CMB melting curve)',
            T_cmb,
            T[-1],
        )
        return T

    elif mode == 'adiabatic_from_cmb':
        # Adiabat anchored at the user-specified CMB temperature, integrated
        # upward from the CMB to the surface. Used when the planet IC is
        # parameterised by a known T_cmb rather than by T_surf (adiabatic)
        # or by an accretion / liquidus calibration. Same gradient form as
        # the other CMB-anchored modes; only the anchor differs.
        T_cmb = config.planet.tcmb_init
        T = np.zeros(N)
        T[0] = T_cmb
        for i in range(1, N):
            dr = r_stag[i] - r_stag[i - 1]
            dTdr = -alpha_m * T[i - 1] * g_m_av / Cp_m
            T[i] = T[i - 1] + dTdr * dr  # T decreases outward
        return T

    else:
        raise ValueError(f"Unknown temperature_mode: '{mode}'")


def _write_spider_mesh(data_dir, r_stag, P_stag, rho_stag, g_stag, R_c, R_p, num_nodes):
    """Write SPIDER-format mesh file.

    SPIDER convention: radii from surface to CMB, gravity negated.
    """
    # Basic nodes (N): surface to CMB.
    # SPIDER convention: -n N means N basic nodes, N-1 staggered nodes.
    # This matches the Zalmoxis mesh convention.
    N = num_nodes
    r_basic = np.linspace(R_p, R_c, N)
    P_basic = np.interp(r_basic, r_stag, P_stag)
    rho_basic = np.interp(r_basic, r_stag, rho_stag)
    g_basic = -np.interp(r_basic, r_stag, g_stag)  # SPIDER: negative = inward

    # Staggered nodes (N-1): midpoints
    r_stag_spider = 0.5 * (r_basic[:-1] + r_basic[1:])
    P_stag_spider = np.interp(r_stag_spider, r_stag, P_stag)
    rho_stag_spider = np.interp(r_stag_spider, r_stag, rho_stag)
    g_stag_spider = -np.interp(r_stag_spider, r_stag, g_stag)

    mesh_file = os.path.join(data_dir, 'spider_mesh.dat')
    with open(mesh_file, 'w') as f:
        f.write(f'# {N} {N - 1}\n')
        for i in range(N):
            f.write(
                f'{r_basic[i]:.17e} {P_basic[i]:.17e} {rho_basic[i]:.17e} {g_basic[i]:.17e}\n'
            )
        for i in range(N - 1):
            f.write(
                f'{r_stag_spider[i]:.17e} {P_stag_spider[i]:.17e} '
                f'{rho_stag_spider[i]:.17e} {g_stag_spider[i]:.17e}\n'
            )

    log.info('Dummy SPIDER mesh: %s (%d basic + %d staggered nodes)', mesh_file, N, N - 1)
    return mesh_file


def equilibrate_dummy_structure(
    config: Config,
    hf_row: dict,
    outdir: str,
    solve_inventory,
    num_spider_nodes: int = 0,
    rtol: float = 1e-10,
    max_solves: int = 30,
) -> list[float]:
    """Solve the dummy interior mass together with the inventory it sets.

    A ppmw budget scales with the mantle mass, so the inventory and the
    interior mass depend on each other. This finds ``M_int`` with
    ``M_int + M_vol(M_int) = mass_tot M_earth + M_volatile_change`` by the
    secant method on ``M_int``; each residual solves the structure at ``M_int``
    and then calls ``solve_inventory`` to set the element totals of ``hf_row``.
    The first residual takes the totals ``hf_row`` already holds. A step that would
    leave no interior scales the trial mass by ``target / (M_int + M_vol)`` instead,
    which is exact for an inventory proportional to ``M_int``.

    Parameters
    ----------
    config : Config
        PROTEUS configuration.
    hf_row : dict
        Helpfile row (updated in place).
    outdir : str
        Output directory.
    solve_inventory : callable
        Sets the element totals of ``hf_row`` for its current structure.
    num_spider_nodes : int
        Number of SPIDER mesh nodes (0 = no SPIDER mesh file).
    rtol : float
        Residual tolerance, relative to the planet mass.
    max_solves : int
        Most structure solves before the solve stops.

    Returns
    -------
    list of float
        Residual of each structure solve, relative to the planet mass.

    Raises
    ------
    RuntimeError
        If the inventory is not finite or not below the planet mass, or the residual stays
        above ``rtol`` after ``max_solves`` solves.
    """
    target = planet_mass_target(config, hf_row)

    def finite(r):
        if not np.isfinite(r):
            raise RuntimeError(
                'Dummy structure: the volatile inventory or M_int is not finite.'
            )
        return r

    def residual(x):
        solve_dummy_structure(
            config, hf_row, outdir, num_spider_nodes, mass=x, check_range=False
        )
        hf_row['M_mantle'] = hf_row['M_int'] - hf_row['M_core']
        solve_inventory()
        return finite(target - inventory_mass(hf_row) - x)

    def step(x, r):
        return x + r if x + r > 0.0 else x * target / (target - r)

    m_prev = float(hf_row.get('M_int_struct') or 0.0)
    x0 = float(hf_row['M_int'])
    r0 = finite(target - inventory_mass(hf_row) - x0)
    x1 = step(x0, r0)
    r1 = residual(x1)
    history = [r1 / target]
    while abs(r1) > rtol * target and len(history) < max_solves:
        x_next = x1 - r1 * (x1 - x0) / (r1 - r0) if x1 != x0 and r1 != r0 else 0.0
        x0, r0, x1 = x1, r1, (x_next if x_next > 0.0 else step(x1, r1))
        r1 = residual(x1)
        history.append(r1 / target)
    _interior_mass(config, hf_row)  # an inventory at the planet mass leaves no interior
    if abs(r1) > rtol * target:
        raise RuntimeError(
            f'Dummy structure: interior mass did not converge in {len(history)} solves '
            f'(residual {r1 / target:.3e} of the planet mass).'
        )
    log.info(
        'Dummy structure: interior mass %.6f M_earth after %d solves',
        x1 / M_EARTH_KG,
        len(history),
    )
    warn_on_leaving_fit_range(m_prev, x1)
    return history


def check_planet_mass(config: Config, hf_row: dict, rtol: float = 1e-9) -> None:
    """Raise when ``M_planet`` differs from ``mass_tot M_earth + M_volatile_change`` by more than ``rtol``.

    Raises
    ------
    RuntimeError
        If the planet mass does not close on the target.
    """
    target = planet_mass_target(config, hf_row)
    miss = float(hf_row['M_planet']) - target
    if not abs(miss) <= rtol * target:
        raise RuntimeError(
            f'Dummy structure: M_planet = {hf_row["M_planet"]:.9e} kg differs from planet.mass_tot '
            f'plus M_volatile_change = {target:.9e} kg by {miss / target:.3e}.'
        )


def refuse_whole_mass_interior(config: Config, hf_row: dict) -> None:
    """Refuse to resume a dummy run whose interior holds the whole of ``planet.mass_tot``.

    ``hf_row`` is the last init-stage row of the run, where one structure solve set the core
    and the inventory, and ``planet.mass_tot`` is its configured value; the rock that impacts
    added by that row (``M_accreted_rock``) is added to it.

    In such a run the volatile inventory is added on top of ``planet.mass_tot``. The
    core marks which interior a run holds: the dummy core of an interior at
    ``planet.mass_tot M_earth`` or at that mass less the inventory. An energetics
    module can move the core slightly (SPIDER by about 1e-7 of it), so the row
    takes the interior of the nearer core. A run with an inventory below 1e-6 of the
    planet mass has the same structure under both rules and resumes.

    Raises
    ------
    RuntimeError
        If the row's core is nearer the core of an interior at ``planet.mass_tot M_earth``
        or is not finite, or the inventory leaves no interior.
    """
    m_tot = config.planet.mass_tot * M_EARTH_KG + float(hf_row.get('M_accreted_rock') or 0.0)
    m_vol = inventory_mass(hf_row)
    core = float(hf_row.get('M_core', 0.0))
    for name, value in (
        ('planet.mass_tot plus M_accreted_rock', m_tot),
        ('the volatile inventory', m_vol),
        ('M_volatile_change', float(hf_row.get('M_volatile_change') or 0.0)),
        ('M_core', core),
    ):
        if not np.isfinite(value):
            raise RuntimeError(f'Cannot resume: {name} of the last init row is not finite.')
    if abs(m_vol) <= 1e-6 * m_tot:
        return
    m_int = m_tot + volatile_mass_change(hf_row) - m_vol
    if not m_int > 0.0:
        raise RuntimeError(
            f'Cannot resume: the volatile inventory of {m_vol:.6e} kg leaves no interior in '
            f'planet.mass_tot plus the accreted rock and M_volatile_change ({m_tot:.6e} kg).'
        )
    struct = config.interior_struct

    def core_of(m):
        return (
            m
            * _iron_fractions(
                struct.core_frac, struct.core_frac_mode, mass_tot_M_earth=m / M_EARTH_KG
            )[0]
        )

    if not abs(core - core_of(m_int)) <= abs(core - core_of(m_tot)):
        raise RuntimeError(
            'Cannot resume: the dummy structure of this run holds the whole of planet.mass_tot '
            f'({m_tot:.6e} kg) with the volatile inventory of {m_vol:.6e} kg on top, while the '
            'dummy structure holds planet.mass_tot less that inventory. '
            'Start the run again from t = 0 (proteus start without --resume).'
        )
