"""Helpers shared by the interior structure modules and their consumers."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

from proteus.utils.constants import noble_gases, vol_element_list

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

# Dissolved share of M_int above which a dry structure warns: P_surf is then 1 to 2 % off.
DRY_GRAVITY_WARN_SHARE = 4e-3


def initial_surface_temperature(config: Config, hf_row: dict | None) -> float:
    """Surface temperature at which the run starts [K]: ``T_surface_initial`` of the row, which only
    the accretion start writes, else ``planet.tsurf_init``."""
    T_start = float((hf_row or {}).get('T_surface_initial') or 0.0)
    return T_start if T_start > 0.0 else float(config.planet.tsurf_init)


def solvus_radius(
    config: Config,
    R_solvus: float | None,
    R_outer: float | None,
    R_inner: float | None = 0.0,
) -> float | None:
    """Return the solvus radius when the global-miscibility frame applies.

    With ``interior_struct.zalmoxis.global_miscibility`` the atmosphere lower
    boundary and the SPIDER domain move from the magma-ocean surface to the
    solvus. That frame applies only when a structure solve has written a
    physical solvus: finite and strictly between the inner (core) radius and
    the outer radius. The helpfile row initialises ``R_solvus`` to 0, and a
    zero must not reach a module as a boundary radius. Config validation
    currently rejects ``global_miscibility = true`` for every structure module
    (the Zalmoxis binodal handoff, tracker #64, is not implemented), so in a
    validated run this returns None.

    Parameters
    ----------
    config : Config
        PROTEUS configuration.
    R_solvus : float or None
        Solvus radius from the helpfile row [m].
    R_outer : float or None
        Outer radius the solvus must lie inside [m].
    R_inner : float or None
        Inner (core) radius the solvus must lie outside [m]; None or 0 means no
        inner bound beyond positivity.

    Returns
    -------
    float or None
        The solvus radius [m], or None when miscibility is off or no valid
        solvus is present.
    """
    if not config.interior_struct.zalmoxis.global_miscibility:
        return None
    if R_solvus is None or R_outer is None:
        return None
    R_sol, R_out = float(R_solvus), float(R_outer)
    R_in = float(R_inner) if R_inner is not None else 0.0
    if not (math.isfinite(R_sol) and math.isfinite(R_out) and math.isfinite(R_in)):
        return None
    if max(R_in, 0.0) < R_sol < R_out:
        return R_sol
    return None


def tracks_volatile_mass(config: Config) -> bool:
    """Whether ``M_volatile_change`` is recorded: the Zalmoxis and dummy structures solve a whole-planet target."""
    return config.interior_struct.module in ('zalmoxis', 'dummy')


def volatile_mass_change(hf_row: dict) -> float:
    """Return ``M_volatile_change`` [kg]; zero when absent (older helpfile, structures without the ledger).

    Raises
    ------
    RuntimeError
        If the column is not finite, which would corrupt the structure target.
    """
    change = float(hf_row.get('M_volatile_change') or 0.0)
    if not math.isfinite(change):
        raise RuntimeError(
            f'M_volatile_change is not finite ({change!r}); the ledger is corrupt.'
        )
    return change


def stored_core_target(hf_row: dict) -> float:
    """Return ``M_core_target`` [kg]; zero when absent (another structure, older helpfile).

    Raises
    ------
    ValueError
        If the column is not finite or is negative, which is not a core mass.
    """
    stored = float(hf_row.get('M_core_target') or 0.0)
    if not math.isfinite(stored) or stored < 0.0:
        raise ValueError(
            f'M_core_target is not a core mass ({stored!r} kg); the helpfile row is corrupt.'
        )
    return stored


def stored_dissolved_target(hf_row: dict) -> float:
    """Return ``M_dissolved_target`` [kg], or zero when absent (dry mantle, another structure).

    Raises
    ------
    ValueError
        If the column is not finite or is negative, which is not a dissolved mass.
    """
    stored = float(hf_row.get('M_dissolved_target') or 0.0)
    if not math.isfinite(stored) or stored < 0.0:
        raise ValueError(
            f'M_dissolved_target is not a dissolved mass ({stored!r} kg). '
            'The helpfile row is corrupt.'
        )
    return stored


def warn_dry_gravity(config: Config, hf_row: dict) -> bool:
    """Warn when the melt holds enough volatiles to change the surface gravity.

    ``gravity`` is G ``M_int`` / ``R_int``^2. With a dry structure neither value holds the
    dissolved volatiles, which add mass and expand the mantle. For dissolved water the
    expansion is the larger effect, so ``gravity`` and ``P_surf`` are too high. The melt
    under a sealed lid counts as well. The row is not changed.

    Parameters
    ----------
    config : Config
        PROTEUS configuration; read for the structure module and ``zalmoxis.dry_mantle``.
    hf_row : dict
        Current helpfile row. Read: ``M_int``, and ``<e>_kg_liquid`` and ``<e>_kg_sealed``
        of the volatile elements and noble gases [kg].

    Returns
    -------
    bool
        True when the dissolved share of ``M_int`` is above ``DRY_GRAVITY_WARN_SHARE`` and the
        warning was logged.
    """
    struct = config.interior_struct
    zalmoxis = struct.module == 'zalmoxis'
    if zalmoxis and not struct.zalmoxis.dry_mantle:
        return False
    dissolved = sum(
        float(hf_row.get(f'{e}_kg_{r}', 0.0))
        for e in (*vol_element_list, *noble_gases)
        for r in ('liquid', 'sealed')
    )
    if not dissolved > DRY_GRAVITY_WARN_SHARE * float(hf_row['M_int']):
        return False
    log.warning(
        'The melt holds %.3e kg of dissolved volatiles, %.2f %% of M_int. The surface gravity '
        'and radius leave them out; for dissolved water, gravity and P_surf are too high.%s '
        'Size of the error: https://proteus-framework.org/PROTEUS/Explanations/model.html'
        '#the-gravity-with-dissolved-volatiles',
        dissolved,
        100.0 * dissolved / float(hf_row['M_int']),
        ' interior_struct.zalmoxis.dry_mantle = false puts dissolved water into the mantle '
        'density; it cannot be combined with outgas.lid_seal.enabled.'
        if zalmoxis
        else '',
    )
    return True


def record_volatile_change(config: Config, hf_row: dict, delta: float) -> None:
    """Add ``delta`` [kg] to ``M_volatile_change`` when the structure records it.

    The whole-planet target of the Zalmoxis and dummy structures is ``mass_tot`` plus ``M_volatile_change``
    less the volatiles the structure does not hold, so a volatile change left
    out of the column would come back as rock at the next structure solve.
    The column and ``delta`` are checked with every structure: a non-finite
    value in the helpfile is corruption whether or not the column is read.

    Raises
    ------
    RuntimeError
        If the column or ``delta`` is not finite.
    """
    change = volatile_mass_change(hf_row)
    if not math.isfinite(delta):
        raise RuntimeError(f'volatile mass change is not finite ({delta!r})')
    if tracks_volatile_mass(config):
        hf_row['M_volatile_change'] = change + delta


def debit_escaped_mass(config: Config, hf_row: dict, escaped: float) -> None:
    """Record the mass an escape step removed from the element budgets.

    Applied with the Zalmoxis and dummy structures, with or without accretion. The debit
    includes any element the step set to zero below the outgassing threshold,
    which ``esc_kg_cumulative`` does not count: that mass leaves the budgets, so
    the target drops with it, and oxygen the chemistry recomputes from the melt
    is mass the mantle supplied.
    The column is checked on every call, with every structure and also when
    nothing escaped.

    Parameters
    ----------
    config : Config
        Model configuration; read for the structure module.
    hf_row : dict
        Current helpfile row; ``M_volatile_change`` is lowered in place.
    escaped : float
        Element mass the escape step removed from the budgets [kg].
    """
    record_volatile_change(config, hf_row, -escaped if 0.0 < escaped < math.inf else 0.0)
