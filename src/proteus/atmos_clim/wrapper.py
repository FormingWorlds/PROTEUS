# Generic atmosphere wrapper
from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from numpy import pi, unique

if TYPE_CHECKING:
    from proteus.config import Config

from proteus.atmos_clim.common import (
    LID_RESID_WARN,
    Atmos_t,
    LevelsSource,
    LidOpenFluxError,
    check_lid_inputs,
    clip_radius_to_hill,
    lid_acts,
    lid_open_flux,
    lid_open_residual,
    require_spfile_path,
)
from proteus.atmos_clim.escape_profile import store_escape_profile
from proteus.atmos_clim.flux_slope import flux_law, near_reference
from proteus.atmos_clim.surface_skin import assert_skin_carries_flux, effective_surf_state
from proteus.star.wrapper import flux_weighted_distance
from proteus.utils.constants import const_R, gas_list
from proteus.utils.helper import UpdateStatusfile, format_subyear_time

log = logging.getLogger('fwl.' + __name__)

# Photospheric and XUV level properties of the solved structure, carried together so
# each level describes one structure. Fluxes and the surface have their own rule
# (FLUX_KEYS, `rejected_row_carries`).
LEVEL_KEYS = ('R_obs', 'p_obs', 'T_obs', 'g_obs', 'R_xuv', 'p_xuv', 'T_xuv', 'g_xuv')

# Phrase used for each level source in the substitution warning.
_SOURCE_PHRASE = {
    LevelsSource.CONVERGED_SOLVE: 'last converged solve',
    LevelsSource.COMMITTED_ROW: 'last committed row',
}

# Composition at the XUV level, read off the same structure and used by BOREAS
# to set the mean molecular weight of the outflow. Carried with the levels, so
# a held radius is never combined with the composition of a rejected structure.
XUV_VMR_KEYS = tuple(f'{gas}_vmr_xuv' for gas in gas_list)

# Fluxes that set the energy balance, carried as a group from the last converged solve
# when a column cannot set it (`albedo` is the module's key for bond_albedo). F_atm_slope and
# F_atm_T_magma are the law of F_atm inside an interior step, 0 with the held flux.
FLUX_KEYS = ('F_atm', 'F_olr', 'F_sct', 'albedo', 'F_atm_slope', 'F_atm_T_magma')

# The flagged column, counted since the last converged physical solve, that ends the
# run with status 22.
ATMOS_NONPHYSICAL_MAX = 3

# Rejected solves in a row that take the fluxes of the last converged one, at any T_magma.
ATMOS_REJECTED_CARRY_MAX = 3

# The same limit while T_magma and T_surf stay within ATMOS_REJECTED_NEAR_DT [K].
ATMOS_REJECTED_NEAR_MAX = 30
ATMOS_REJECTED_NEAR_DT = 1.0

# Change of a small heat loss that a rejected solve can make with its own flux [W m-2]: 10 times
# the default absolute tolerance of the AGNI solver.
ATMOS_REJECTED_CHANGE_MIN = 5.0

# Number of consecutive iterations on carried levels after which the run says so
# at error level. Long enough that a solver which stumbles for an iteration or
# two passes unremarked, short enough to appear while a run is still worth
# steering.
CARRIED_LEVELS_ALERT = 10


def _finite_levels(source: dict, keys) -> dict:
    """Read the level properties out of `source`, skipping the unusable ones.

    A key is taken only when it is present and its value is finite. A solver
    that returns NaN for a level has not measured it, so storing that value
    would replace the fallback with something that cannot be fallen back on.
    """
    out = {}
    for key in keys:
        if key not in source:
            continue
        val = float(source[key])
        if np.isfinite(val):
            out[key] = val
    return out


def _alert_on_long_streak(atmos_o: Atmos_t):
    """Report a long run of iterations whose levels the run did not resolve.

    A streak this long is no longer a solver that stumbled once. The interior
    keeps evolving while the levels stand still, so escape is computed on a
    planet that has moved on, and the deadlock detector cannot see it: that
    detector fires only when the interior has stopped moving as well.
    """
    if atmos_o.levels_stale_iters >= CARRIED_LEVELS_ALERT:
        log.error(
            'Atmosphere levels have been unresolved for %d consecutive iterations; '
            'escape is running on a structure this run has not converged',
            atmos_o.levels_stale_iters,
        )


def carry_converged_levels(atmos_o: Atmos_t, hf_row: dict, previous_row: dict | None = None):
    """Carry the photospheric and XUV levels across a solve that was rejected.

    A solver that rejects its solution still returns an atmospheric structure,
    and the levels read off that structure can sit far outside the planet. The
    energy-limited escape rate goes as the cube of the XUV radius, so a rejected
    structure otherwise becomes a large mass-loss rate that looks like a
    physical result. Each converged solve records its levels; a rejected one has
    its levels replaced by that record, and the substitution is logged.

    Modules without a nonlinear solve (JANUS, dummy, and AGNI's transparent and
    prescribed-temperature branches) always report convergence, so this records
    their levels and never substitutes.

    The record of converged levels lives only in memory, so a resumed run starts
    without one. If the first solve after the resume is rejected, the fallback is
    taken from the last helpfile row instead: that row was written before this
    run began, and it is the state escape used on the resumed iteration anyway.
    The warning states which of the two sources was used, because a helpfile row
    is not guaranteed to come from a converged solve.

    The helpfile fallback applies to the first solve only. If every solve since
    then was rejected, the record is empty, but each helpfile row written since
    the resume contains rejected levels too, so there is nothing better to read
    back and the rejected levels are kept.

    Parameters
    ----------
        atmos_o : Atmos_t
            Atmosphere struct. Carries the convergence flag of the solve that
            has just run, and the record of converged levels, which this
            function updates.
        hf_row : dict
            Simulation variables for this iteration, modified in place. Holds
            the levels the atmosphere module has just written.
        previous_row : dict, optional
            The last committed row, used only when this run's first solve is
            rejected.
    """

    keys = LEVEL_KEYS + XUV_VMR_KEYS
    atmos_o.solves_seen += 1

    # Solve was accepted: its levels become the ones to fall back on. Merged
    # rather than replaced, so a module that reports one level intermittently
    # does not empty the record of that level.
    if atmos_o.converged:
        atmos_o.levels_converged.update(_finite_levels(hf_row, keys))
        atmos_o.levels_source = LevelsSource.CONVERGED_SOLVE
        atmos_o.levels_stale_iters = 0
        return

    # First solve of this run, and it failed. The last committed row predates
    # the run, which is the situation a resumed run is in, so fall back on that.
    if atmos_o.solves_seen == 1 and previous_row:
        atmos_o.levels_converged.update(_finite_levels(previous_row, keys))
        atmos_o.levels_source = LevelsSource.COMMITTED_ROW

    # Counts every iteration whose levels this run did not resolve itself, so a
    # run with nothing to fall back on is counted too. That case is the worse
    # of the two, since escape then runs on the rejected structure directly.
    atmos_o.levels_stale_iters += 1

    if not atmos_o.levels_converged:
        log.warning(
            'Atmosphere solve did not converge and no earlier levels are '
            'available; using the levels of the rejected structure '
            '(%d consecutive iterations)',
            atmos_o.levels_stale_iters,
        )
        _alert_on_long_streak(atmos_o)
        return

    log.warning(
        'Atmosphere solve did not converge; holding levels from the %s '
        '(%d consecutive iterations)',
        _SOURCE_PHRASE[atmos_o.levels_source],
        atmos_o.levels_stale_iters,
    )
    _alert_on_long_streak(atmos_o)

    for key in LEVEL_KEYS:
        if key in atmos_o.levels_converged and key in hf_row:
            log.debug(
                '    %-5s %.5e  ->  %.5e'
                % (key, float(hf_row[key]), atmos_o.levels_converged[key])
            )
    for key in keys:
        if key in atmos_o.levels_converged and key in hf_row:
            hf_row[key] = atmos_o.levels_converged[key]


def _flux_regime(row: dict, config: Config) -> dict:
    """State shared by rows that can use the same atmospheric fluxes.

    The impact count, stellar scaling and lid state are dimensionless. A saturation
    skin can form or change between solves, so its thickness [m] and conductivity
    [W m-1 K-1] must also match for the recorded surface offset to apply.
    """
    regime = {
        'n_impacts': float(row.get('n_impacts_applied', 0.0)),
        'bol_scale': float(row.get('bol_scale', 1.0)),
        'lid': float(lid_acts(row)),
    }
    if config.atmos_clim.surface_d == 'saturation':
        regime['boundary_layer_thickness'] = float(row['boundary_layer_thickness'])
        if regime['boundary_layer_thickness'] > 0.0:
            regime['boundary_layer_conductivity'] = float(row['boundary_layer_conductivity'])
    return regime


def _skin_drop(row: dict, config: Config, T_surf: float) -> dict:
    """Temperature drop over the skin of a converged solve, for the rows that carry its flux.

    Parameters
    ----------
    row : dict
        Row of the solve, with ``T_magma`` [K] and ``boundary_layer_thickness`` [m].
    config : Config
        Configuration, read for the kind of the skin.
    T_surf : float
        Surface temperature of the solve [K].

    Returns
    -------
    dict
        ``surface_offset``, the drop ``T_magma - T_surf`` [K]. Under a layer from convection
        also its ``boundary_layer_thickness`` [m], or {} for a row without such a layer.
    """
    drop = {'surface_offset': float(row['T_magma']) - T_surf}
    if config.atmos_clim.surface_d != 'convection':
        return drop
    thickness = float(row['boundary_layer_thickness'])
    return drop | {'boundary_layer_thickness': thickness} if thickness > 0.0 else {}


def rejected_row_carries(
    record: dict, hf_row: dict, hf_all, rejected: int, config: Config
) -> bool:
    """Whether a rejected solve that passes the column check takes the recorded fluxes.

    A solve that ends before it converges can miss the flux at the top by a factor of 2 and
    more, while the flux of the last converged solve is still close for a few rows, and for
    more rows while ``T_magma`` and ``T_surf`` hardly move. Both count, because the boundary
    interior steps ``T_surf`` on its own. Under a layer from convection only ``T_magma``
    counts: that interior allows no layer, and ``T_surf`` moves with the thickness. When a
    rejected row uses its own flux, it changes the mantle and ends the longer carry until a
    solve converges. Under a live lid the conductance between the melt and the surface can
    change by orders of magnitude in 1 step, so the last flux can be far off.

    Parameters
    ----------
    record : dict
        Fluxes, `_flux_regime`, ``T_magma`` and ``T_surf`` [K] of the last converged solve and,
        for a skin, its `_skin_drop`; or {}.
    hf_row : dict
        Current helpfile row, before the output of this solve is stored.
    hf_all : pandas.DataFrame
        Committed rows, with ``atm_fluxes_carried``; not read for the first solves in a row.
    rejected : int
        Solves without convergence in a row, this one included.
    config : Config
        Selects the kind of the skin: constant, from convection or from saturation.

    Returns
    -------
    bool
        False without a record of the same `_flux_regime` and under a live lid. With a flux that
        follows the surface also where ``T_magma`` left the range of its line, in which case the
        interior would refuse the recorded flux. Otherwise
        True for the first ``ATMOS_REJECTED_CARRY_MAX`` solves in a row, and up to
        ``ATMOS_REJECTED_NEAR_MAX`` when all rows since the converged one carried and the
        temperatures that count are within ``ATMOS_REJECTED_NEAR_DT`` of the record.
    """
    if lid_acts(hf_row) or not _flux_regime(hf_row, config).items() <= record.items():
        return False
    if config.interior_energetics.surface_flux_law == 'follow' and not near_reference(
        hf_row['T_magma'], record['T_magma'], record['F_atm'], record['F_atm_slope']
    ):
        return False
    if rejected <= ATMOS_REJECTED_CARRY_MAX:
        return True
    near = all(
        abs(hf_row[key] - record[key]) <= ATMOS_REJECTED_NEAR_DT
        for key in ('T_magma', 'T_surf')
        if key == 'T_magma' or config.atmos_clim.surface_d != 'convection'
    )
    carried = hf_all['atm_fluxes_carried'].tail(rejected - 1) == 1.0
    return bool(rejected <= ATMOS_REJECTED_NEAR_MAX and near and carried.all())


def own_flux_is_wrong(record: dict, hf_row: dict) -> bool:
    """Whether the own flux of a rejected solve cannot be the heat loss of the planet.

    The flux of the last converged solve is the reference. The own flux is wrong with the other
    sign, or when it differs from the reference by more than the size of the reference (at least
    ``ATMOS_REJECTED_CHANGE_MIN``). The slope of the reference times the change of ``T_magma`` moves
    the limit on the side to which the flux moves. Under a live lid the flux can change by
    orders of magnitude in 1 step, so only the sign counts, also when the lid comes or goes.

    Parameters
    ----------
    record : dict
        ``Atmos_t.fluxes_converged``: ``F_atm`` [W m-2], its slope [W m-2 K-1], ``T_magma`` [K]
        and `_flux_regime` of the last converged solve; or {}.
    hf_row : dict
        Row of the rejected solve, with its own ``F_atm`` [W m-2].

    Returns
    -------
    bool
        False without a converged solve since the last impact and with the same star scaling.
    """
    if not record or record['n_impacts'] != hf_row['n_impacts_applied']:
        return False
    if not np.isclose(record['bol_scale'], hf_row['bol_scale'], rtol=1e-9, atol=0.0):
        return False
    good, flux = record['F_atm'], hf_row['F_atm']
    if min(good, flux) < 0 < max(good, flux):
        return True
    if lid_acts(hf_row) or record['lid']:
        return False
    limit = max(ATMOS_REJECTED_CHANGE_MIN, abs(good))
    shift = record.get('F_atm_slope', 0.0) * (hf_row['T_magma'] - record['T_magma'])
    return not good - limit + min(shift, 0.0) <= flux <= good + limit + max(shift, 0.0)


def _fluxes_from_rows(hf_all, config: Config) -> dict:
    """Record of the last committed row with a usable converged solve, or {} without one.

    A usable row passes the checks of a live column that are possible from the helpfile:
    finite fluxes and surface, ``T_surf > 0`` and ``F_olr > 0``. The surface offset
    ``T_magma - T_surf`` is recorded only for a row with a skin, as for a live solve.

    Parameters
    ----------
    hf_all : pandas.DataFrame or None
        Committed rows of the run.
    config : Config
        Configuration, read for the surface state of the row.

    Returns
    -------
    dict
        ``F_atm``, ``F_olr``, ``F_sct`` [W m-2], ``albedo``, ``T_magma``, ``T_surf`` [K],
        the keys of `_flux_regime` and, under a skin, of `_skin_drop`; empty when no
        row passes.

    Notes
    -----
    A row written before the band check existed can hold a column at the fill value
    with ``atm_converged = +1``; its ``F_olr`` (the band count) is positive, so the
    helpfile alone cannot reject it.
    """
    if hf_all is None or 'atm_converged' not in hf_all.columns:
        return {}
    for _, series in hf_all[hf_all['atm_converged'] == 1.0].iloc[::-1].iterrows():
        row = series.to_dict()
        rec = {key: row[key] for key in ('F_atm', 'F_olr', 'F_sct', 'T_magma', 'T_surf')}
        rec['albedo'] = row['bond_albedo']
        row.setdefault('boundary_layer_thickness', 0.0)
        if config.interior_energetics.surface_flux_law == 'follow':
            rec['F_atm_slope'], rec['F_atm_T_magma'] = flux_law(row, config)
        rec |= _flux_regime(row, config)
        if effective_surf_state(config, row) == 'skin':
            rec |= _skin_drop(row, config, float(row['T_surf']))
        rec = {key: float(val) for key, val in rec.items()}
        usable = all(np.isfinite(list(rec.values())))
        if usable and rec['T_surf'] > 0.0 and rec['F_olr'] > 0.0:
            return rec
    return {}


def carry_converged_fluxes(
    atmos_o: Atmos_t,
    atm_output: dict,
    hf_row: dict,
    hf_all,
    config: Config,
    dirs: dict,
    nonphysical: str,
):
    """Keep a column that cannot set the energy balance out of the coupling.

    A converged, physical solve records its fluxes. A column that holds the
    AGNI fill value or a non-finite or non-positive flux or temperature takes
    the recorded fluxes instead, and its solve counts as not converged. A rejected
    column without such a fault takes them too where `rejected_row_carries` says so. Under a
    skin, its surface keeps the offset ``T_magma - T_surf`` of the recorded skin
    solve at this step's ``T_magma``, so it stays continuous with the converged
    rows; otherwise, or where that would not be positive, it stays the input. A layer from
    convection can have another thickness d than in that solve and a constant conductivity, so its
    offset is scaled with d and the layer conducts the flux of the recorded solve.

    The record lives in memory. When it is empty (a resumed run), it is read
    from the last committed row with a converged solve.

    Parameters
    ----------
    atmos_o : Atmos_t
        Atmosphere struct with the convergence flag of this solve, the flux
        record and the count of non-physical solves since the last converged
        physical one; updated.
    atm_output : dict
        Module output of this solve, modified in place before it reaches the row.
    hf_row : dict
        Current helpfile row, read for ``T_magma`` and the surface input.
    hf_all : pandas.DataFrame or None
        Committed rows, read when the record is empty and from the fourth rejected solve on.
    config : Config
        Configuration, read for the surface state of this step.
    dirs : dict
        Directories, for the status file.
    nonphysical : str
        Reason the column cannot set the energy balance, empty when it can.

    Returns
    -------
    bool
        True when the row takes its fluxes from the record.

    Raises
    ------
    RuntimeError
        With status 22, when no converged solve exists to carry from, or at the
        ``ATMOS_NONPHYSICAL_MAX``-th non-physical solve since the last converged one.
    """
    skin = effective_surf_state(config, hf_row) == 'skin'
    if atmos_o.converged and not nonphysical:
        atmos_o.nonphysical_iters = 0
        atmos_o.fluxes_converged = _flux_regime(hf_row, config) | {
            key: float(atm_output[key]) for key in FLUX_KEYS if key in atm_output
        }
        T_magma = float(hf_row['T_magma'])
        T_surf = float(atm_output.get('T_surf', hf_row['T_surf']))
        atmos_o.fluxes_converged |= {'T_magma': T_magma, 'T_surf': T_surf}
        if 'T_surf' in atm_output and skin:
            atmos_o.fluxes_converged |= _skin_drop(hf_row, config, T_surf)
        return False

    atmos_o.converged = False
    atmos_o.nonphysical_iters += bool(nonphysical)
    rejected = atmos_o.levels_stale_iters + 1  # counts this solve
    source = 'last converged solve'
    if 'F_atm' not in atmos_o.fluxes_converged:
        atmos_o.fluxes_converged = _fluxes_from_rows(hf_all, config)
        source = 'last committed row with a converged solve'
    record = atmos_o.fluxes_converged
    if not nonphysical and not rejected_row_carries(record, hf_row, hf_all, rejected, config):
        return False
    if not record:
        UpdateStatusfile(dirs, 22)
        raise RuntimeError(
            f'Atmosphere column cannot set the energy balance ({nonphysical}) and no '
            'converged solve exists to take the fluxes from; the run stops here.'
        )
    if atmos_o.nonphysical_iters >= ATMOS_NONPHYSICAL_MAX:
        UpdateStatusfile(dirs, 22)
        raise RuntimeError(
            f'Atmosphere column cannot set the energy balance in '
            f'{atmos_o.nonphysical_iters} solves since the last converged one ({nonphysical}).'
        )

    in_gap = not nonphysical and hf_row.get('atm_fluxes_carried', 0.0) == 1.0
    log.log(
        logging.DEBUG if in_gap else logging.WARNING,
        'Atmosphere column cannot set the energy balance (%s); F_atm %.6g -> %.6g W m-2 '
        'from the %s (%d since the last converged solve)',
        nonphysical or 'the solve did not converge',
        float(atm_output['F_atm']),
        record['F_atm'],
        source,
        rejected,
    )
    atm_output.update({key: record[key] for key in FLUX_KEYS if key in record})
    atm_output['T_surf'] = float(hf_row['T_surf'])
    if skin and 'surface_offset' in record:
        offset = record['surface_offset']
        if config.atmos_clim.surface_d == 'convection':
            offset *= hf_row['boundary_layer_thickness'] / record['boundary_layer_thickness']
        T_surf = float(hf_row['T_magma']) - offset
        if T_surf > 0.0:
            atm_output['T_surf'] = T_surf
    return True


def restore_atmos_counts(atmos_o: Atmos_t, hf_row: dict):
    """Set the atmosphere counts of a resumed run from its last committed row.

    A count that is absent (a helpfile written before its column existed) or not
    finite reads as 0.

    Parameters
    ----------
    atmos_o : Atmos_t
        Atmosphere struct of the resumed run; ``levels_stale_iters`` and
        ``nonphysical_iters`` are set.
    hf_row : dict
        Last committed helpfile row.
    """
    stale = hf_row.get('atm_levels_stale', 0.0)
    flagged = hf_row.get('atm_nonphysical_iters', 0.0)
    atmos_o.levels_stale_iters = int(stale) if np.isfinite(stale) else 0
    atmos_o.nonphysical_iters = int(flagged) if np.isfinite(flagged) else 0


def realign_xuv_gravity(hf_row: dict, radius: float):
    """Place the XUV gravity at a radius that has been moved on its own.

    The level properties describe one height and are carried as a group, so
    moving the radius by itself leaves a pressure, temperature and gravity
    belonging to a different one. Gravity is the only one recoverable from the
    radius alone, by the inverse-square form the dummy and JANUS modules use to
    place it, so it is the only one brought along. AGNI reads gravity off the
    profile it solved, which is not held once the solve is behind us, so the
    radius-only form is the closest available estimate on every module.

    Pressure, temperature and the composition in ``XUV_VMR_KEYS`` keep the
    values the last converged solve read, at the height it read them from. A
    reading from a nearby height is worth more than none: ``p_xuv`` is what
    AGNI and JANUS derive ``R_xuv`` from when ``xuv_defined_by_radius`` is off,
    BOREAS builds the outflow mean molecular weight from the composition, and
    every helpfile column is required to stay finite.

    The gravity is left alone rather than invalidated where the planet is
    unknown, for the same reason: a stale gravity is readable and a missing one
    is not.

    Parameters
    ----------
        hf_row : dict
            Simulation variables for this iteration, modified in place.
        radius : float
            The radius the level now sits at [m].
    """
    if 'g_xuv' not in hf_row:
        return

    gravity = float(hf_row.get('gravity', np.nan))
    r_int = float(hf_row.get('R_int', np.nan))
    placeable = (
        np.isfinite(radius)
        and radius > 0.0
        and np.isfinite(gravity)
        and np.isfinite(r_int)
        and r_int > 0.0
    )
    if placeable:
        hf_row['g_xuv'] = gravity * (r_int / radius) ** 2


def lid_or_stop(dirs: dict, fn, hf_row: dict):
    """``fn(hf_row)`` for :func:`check_lid_inputs` or :func:`lid_open_flux`; a refusal writes status 22."""
    try:
        return fn(hf_row)
    except LidOpenFluxError:
        UpdateStatusfile(dirs, 22)
        raise


def run_atmosphere(
    atmos_o: Atmos_t,
    config: Config,
    dirs: dict,
    loop_counter: dict,
    wl: list,
    fl: list,
    update_stellar_spectrum: bool,
    hf_all: pd.DataFrame,
    hf_row: dict,
    write_data: bool = True,
):
    """Run Atmosphere submodule.

    Generic function to run an atmospheric simulation with either JANUS, AGNI or dummy.
    Writes into the hf_row generic variable passed as an arguement.

    Parameters
    ----------
        atmos_o: Atmos_t
            Atmosphere struct
        config : Config
            Configuration options and other variables
        dirs : dict
            Dictionary containing paths to directories
        loop_counter : dict
            Dictionary containing iteration information
        wl : list
            Wavelength [nm]
        fl : list
            Flux at 1 AU [erg s-1 cm-2 nm-1]
        update_stellar_spectrum : bool
            Spectral file path
        hf_all : pd.DataFrame
            Dataframe containing simulation variables (now and historic)
        hf_row : dict
            Dictionary containing simulation variables for current iteration
        write_data : bool, optional
            Whether to write data to files, by default True

    """

    log.info('Solving atmosphere...')
    lid_or_stop(dirs, check_lid_inputs, hf_row)

    # Update bond albedo
    if config.atmos_clim.albedo_pl > 1.0e-9:
        # Warn if invalid
        if config.atmos_clim.rayleigh:
            log.warning(
                'Physically inconsistent options selected: '
                '`albedo_pl > 0` and `rayleigh = True`'
            )
        if config.atmos_clim.cloud_enabled:
            log.warning(
                'Physically inconsistent options selected: '
                '`albedo_pl > 0` and `cloud_enabled = True`'
            )

        # Update value of input albedo
        hf_row['albedo_pl'] = float(config.atmos_clim.albedo_pl)
        log.debug(f'Set albedo by config: {hf_row["albedo_pl"] * 100:.3f}%')

    else:
        # Held at zero
        hf_row['albedo_pl'] = 0.0

    # Handle new surface temperature; a saturation skin is 'fixed' until a layer forms
    surf_state = effective_surf_state(config, hf_row)
    if config.interior_energetics.module == 'boundary':
        # T_surf is already advanced by the Boundary backend's ODE, so the
        # atmosphere wrapper must not overwrite it.
        pass

    elif surf_state == 'mixed_layer':
        # Argument order: (current hf_row, previous committed row). The
        # function integrates forward from hf_pre['Time'] to hf_cur['Time']
        # starting at hf_pre['T_surf'].
        hf_row['T_surf'] = ShallowMixedOceanLayer(hf_row, hf_all.iloc[-1].to_dict())

    elif surf_state == 'fixed':
        hf_row['T_surf'] = hf_row['T_magma']

    # elif surf_state=='skin':
    #    Don't do anything here, because this will be handled by the atmosphere model.

    if config.atmos_clim.module == 'janus':
        # Import
        from proteus.atmos_clim.janus import InitAtm, InitStellarSpectrum, RunJANUS

        # Run JANUS
        no_atm = bool(atmos_o._atm is None)
        if no_atm and not config.params.resume:
            hf_row['T_surf'] = hf_row['T_magma']

        # Init atm object if first iteration or change in stellar spectrum
        if no_atm or update_stellar_spectrum:
            spectral_file_nostar = require_spfile_path(dirs, config)

            wl = np.array(wl)
            fl = np.array(fl)
            idx = unique(wl, return_index=True)[1]
            wl_un = wl[idx]
            fl_un = fl[idx]

            InitStellarSpectrum(dirs, wl_un, fl_un, spectral_file_nostar)
            atmos_o._atm = InitAtm(dirs, config)

        atmos_o._atm_janus_last, atm_output = RunJANUS(
            atmos_o._atm, dirs, config, hf_row, hf_all, write_data=write_data
        )

    elif config.atmos_clim.module == 'agni':
        # Import
        from proteus.atmos_clim.agni import (
            activate_julia,
            deallocate_atmos,
            init_agni_atmos,
            run_agni,
            update_agni_atmos,
        )

        # Run AGNI
        # Initialise atmosphere struct
        no_atm = bool(atmos_o._atm is None)
        # AGNI disables gas opacity on a transparent column. Allocate it again
        # when the surface pressure returns to the full regime.
        restore_column = (
            getattr(atmos_o._atm, 'transparent', False)
            and hf_row['P_surf'] >= config.atmos_clim.agni.psurf_thresh
        )
        if no_atm or update_stellar_spectrum or restore_column:
            log.debug('Initialise new atmosphere struct')

            # first run?
            if no_atm:
                activate_julia(dirs, config.atmos_clim.agni.verbosity)
                if not config.params.resume:
                    hf_row['T_surf'] = hf_row['T_magma']
            else:
                deallocate_atmos(atmos_o._atm)

            # The spectrum of the last update. Only the first build can use the cache.
            star_name = format_subyear_time(hf_row['star_spec_time']) + '.sflux'
            star_file = os.path.join(dirs['output'], 'data', star_name)
            atmos_o._atm = init_agni_atmos(
                dirs,
                config,
                hf_row,
                use_cache=no_atm,
                star_file=star_file,
                row_times=None if hf_all is None else hf_all['Time'],
            )

            # Check allocation was ok
            if not bool(atmos_o._atm.is_alloc):
                UpdateStatusfile(dirs, 22)
                raise RuntimeError('Atmosphere struct not allocated')

        # Update profile
        atmos_o._atm = update_agni_atmos(atmos_o._atm, hf_row, dirs, config)

        # Run solver
        atmos_o._atm, atm_output = run_agni(
            atmos_o._atm,
            loop_counter['total'],
            dirs,
            config,
            hf_row,
            write_data=write_data,
        )

    elif config.atmos_clim.module == 'dummy':
        # Import
        from proteus.atmos_clim.dummy import RunDummyAtm

        # Run dummy atmosphere model
        atm_output = RunDummyAtm(dirs, config, hf_row)

    # Capture the atmosphere convergence flag onto the transient struct
    # (not persisted to helpfile). AGNI sets this; JANUS and dummy always
    # succeed and default to True.
    atmos_o.converged = bool(atm_output.pop('agni_converged', True))
    skin_balance = atm_output.pop('skin_balance', (np.nan, np.nan))  # NaN fails the check
    fluxes_carried = carry_converged_fluxes(
        atmos_o, atm_output, hf_row, hf_all, config, dirs, atm_output.pop('atm_nonphysical', '')
    )
    if hf_row.get('atm_fluxes_carried', 0.0) == 1.0 and not fluxes_carried:
        log.warning(
            'Atmosphere fluxes no longer carried after %d solves in a row without convergence; '
            'F_atm %.6g W m-2 from this solve, which %s',
            atmos_o.levels_stale_iters,
            float(atm_output['F_atm']),
            'converged' if atmos_o.converged else 'did not converge',
        )
    store_escape_profile(atmos_o, config, hf_row)

    # Store variables common to `hf_row` and `atm_output`. A solve without a slope leaves the held
    # flux in the row, also where a resumed row holds the slope of another setting.
    atm_output = {'F_atm_slope': 0.0, 'F_atm_T_magma': 0.0, **atm_output}
    for key in atm_output.keys():
        if key in hf_row.keys():
            hf_row[key] = atm_output[key]

    # Keep escape and the observables off a structure the solver rejected. This
    # runs on the merged row, after the module output and the module's direct
    # writes to `hf_row` are both in place, and before the quantities derived
    # from the levels below.
    previous_row = None
    if hf_all is not None and len(hf_all) > 0:
        previous_row = hf_all.iloc[-1].to_dict()
    carry_converged_levels(atmos_o, hf_row, previous_row=previous_row)

    # A carried radius can come from a row written before the clip existed, or
    # under a different Hill radius, so bound it here as well. The rate escape
    # computes goes as the cube of this radius, so the bound wins; the gravity
    # is then placed at the radius the bound left behind. The finiteness test is
    # on the RESULT rather than on the carried value, because a radius of NaN
    # compares unequal to everything: testing it there skips the placement in
    # the one case where the bound does supply a real radius.
    if hasattr(config, 'escape') and 'R_xuv' in hf_row:
        carried = float(hf_row['R_xuv'])
        clipped = clip_radius_to_hill(config, hf_row, carried)
        hf_row['R_xuv'] = clipped
        if np.isfinite(clipped) and clipped != carried:
            realign_xuv_gravity(hf_row, clipped)

    # A flat layer with other modules and for a first column without the mass of a shell. A
    # failed column says nothing: 0 stays until one converges.
    if config.atmos_clim.module != 'agni' or (
        atmos_o.converged and not hf_row.get('atm_mass_factor')
    ):
        hf_row['atm_mass_factor'], hf_row['atm_extended'] = 1.0, 0.0

    # Persist the solve outcome, so a row whose levels were carried can be
    # identified from the output alone rather than from the log.
    hf_row['atm_converged'] = 1.0 if atmos_o.converged else -1.0
    hf_row['atm_levels_stale'] = float(atmos_o.levels_stale_iters)
    hf_row['atm_nonphysical_iters'] = float(atmos_o.nonphysical_iters)
    hf_row['atm_fluxes_carried'] = 1.0 if fluxes_carried else 0.0
    # JANUS gives no limit for its surface balance
    atm = config.atmos_clim
    if atm.surface_d == 'convection' and atm.module != 'janus' and atmos_o.converged:
        assert_skin_carries_flux(dirs, hf_row, *skin_balance)

    # Copy special cases
    hf_row['rho_obs'] = 3 * hf_row['M_planet'] / (4 * pi * hf_row['R_obs'] ** 3)
    hf_row['F_net'] = hf_row['F_int'] - hf_row['F_atm']
    hf_row['lid_F_open'] = lid_or_stop(dirs, lid_open_flux, hf_row)
    hf_row['lid_F_resid'] = lid_open_residual(hf_row)
    if not abs(hf_row['lid_F_resid']) <= LID_RESID_WARN:  # 0 without a live lid; NaN warns
        log.warning(
            'Lid open part: atmosphere residual %.4g W m-2 per total area at t = %.6e yr '
            '(above %g W m-2 or not finite): the atmosphere flux and the skin balance of the call differ',
            hf_row['lid_F_resid'],
            float(hf_row.get('Time', float('nan'))),
            LID_RESID_WARN,
        )
    hf_row['bond_albedo'] = atm_output['albedo']

    # Calculate bolometric observables (measured at infinite distance)
    update_bolometry(hf_row)

    # Estimate WTG parameter
    update_wtg_surf(hf_row)


def write_atmosphere_snapshot(atmos_o: Atmos_t, config: Config, dirs: dict, hf_row: dict):
    """Write the current atmosphere state to a NetCDF snapshot.

    Uses the corresponding module's writer, as appropriate.

    Arguments
    ---------
        atmos_o : Atmos_t
            Atmosphere struct
        config : Config
            Configuration options for PROTEUS
        dirs : dict
            Dictionary containing paths to directories
        hf_row : dict
            Dictionary containing simulation variables for current iteration
    """

    # Get time from this iteration
    time = float(hf_row['Time'])

    # Use AGNI writer
    if config.atmos_clim.module == 'agni':
        from proteus.atmos_clim.agni import write_atmos_ncdf

        if atmos_o._atm is None:
            log.warning('Cannot write atmosphere; AGNI struct unallocated')
            return

        write_atmos_ncdf(atmos_o._atm, dirs, time)

    # Use JANUS writer
    elif config.atmos_clim.module == 'janus':
        from proteus.atmos_clim.janus import write_atmos_ncdf

        # The solved column, not `_atm`: JANUS copies `_atm` before it
        # integrates and resamples the copy, so `_atm` carries no profile of
        # its own, only the surface boundary condition and the fluxes written
        # back onto it. Its arrays are sized for the integration grid while
        # those fluxes are on the radiative one, so it cannot be written as a
        # single consistent snapshot.
        if atmos_o._atm_janus_last is None:
            log.warning('Cannot write atmosphere; JANUS has not solved a column yet')
            return

        write_atmos_ncdf(atmos_o._atm_janus_last, dirs, time)

    # Otherwise, write no atmosphere NetCDF


def update_wtg_surf(hf_row: dict):
    """
    Update WTG parameter [1]; 0 for a planet without gas, whose mean molar mass is 0.

    https://royalsocietypublishing.org/doi/full/10.1098/rspa.2016.0107
    """

    if hf_row['atm_kg_per_mol'] == 0.0:
        hf_row['wtg_surf'] = 0.0
        return
    omega = 2 * pi / hf_row['axial_period']  # Angular rotation rate
    R_mix = const_R / hf_row['atm_kg_per_mol']  # Specific gas constant
    hf_row['wtg_surf'] = (R_mix * hf_row['T_surf']) ** 0.5 / (omega * hf_row['R_int'])


def update_bolometry(hf_row: dict):
    """
    Update bolometric observables (transit depth, contrast ratio.)

    https://link.springer.com/content/pdf/10.1007/978-3-319-30648-3_40-1.pdf
    """

    # Transit depth
    hf_row['transit_depth'] = (hf_row['R_obs'] / hf_row['R_star']) ** 2.0

    # Eclipse depth. F_ins is the flux at the flux-weighted distance, not at
    # the stellar surface, and can be zero when bol_scale is applied.
    if hf_row['F_ins'] == 0.0:
        hf_row['eclipse_depth'] = 0.0
    else:
        hf_row['eclipse_depth'] = ((hf_row['F_olr'] + hf_row['F_sct']) / hf_row['F_ins']) * (
            hf_row['R_obs'] / flux_weighted_distance(hf_row)
        ) ** 2.0


def ShallowMixedOceanLayer(hf_cur: dict, hf_pre: dict):
    # This scheme is not typically used, but it maintained here from legacy code
    from scipy.integrate import solve_ivp

    log.info('>>>>>>>>>> Flux convergence scheme <<<<<<<<<<<')

    # For SI conversion
    yr = 3.154e7  # s

    # Last T_surf and time from atmosphere, K
    t_cur = hf_cur['Time'] * yr
    t_pre = hf_pre['Time'] * yr
    Ts_pre = hf_pre['T_surf']

    # Properties of the shallow mixed ocean layer
    c_p_layer = 1000  # J kg-1 K-1
    rho_layer = 3000  # kg m-3
    depth_layer = 1000  # m

    def ocean_evolution(t, y):
        # Specific heat of mixed ocean layer
        mu = c_p_layer * rho_layer * depth_layer  # J K-1 m-2
        # RHS of ODE
        RHS = -hf_cur['F_net'] / mu
        return RHS

    # Solve ODE
    sol_curr = solve_ivp(ocean_evolution, [t_pre, t_cur], [Ts_pre])

    # New current surface temperature from shallow mixed layer
    Ts_cur = sol_curr.y[0][-1]  # K

    return Ts_cur
