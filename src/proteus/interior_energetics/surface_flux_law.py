"""Heat loss of the mantle that follows the magma temperature inside an Aragog step.

``interior_energetics.surface_flux_law = 'follow'`` gives Aragog the flux of the atmosphere row,
its slope and the temperature it belongs to. Aragog then loses
``F(t) = F_atm + F_atm_slope * (T(t) - F_atm_T_magma)`` [W m-2] with T(t) the temperature of its
surface node (``T_magma``), and the row books the mean of F(t) over the step as ``F_int``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from proteus.atmos_clim.flux_slope import (
    LINE_CHANGE_MIN,
    first_heat_loss,
    flux_law,
    follows_surface,
    line_change,
    near_reference,
)
from proteus.interior_energetics.common import allowed_rise
from proteus.utils.melt_viscosity import melt_viscosity_reach

if TYPE_CHECKING:
    from proteus.config import Config

# Largest change of the surface temperature in 1 Aragog step [K]. The flux of a black body leaves
# its tangent at 2000 K by 0.5 % of the heat within a fall of 100 K, and by 5 % within 300 K.
SURFACE_CHANGE_MAX = 100.0

# Largest part of the heat loss that the line takes away in 1 step. The flux through a layer from
# convection leaves its tangent within this part by 1.5 % of the heat or less.
STEP_LINE_SHARE_MAX = 0.3

# Aragog refuses a call that its limit of the surface change ended past this multiple of the limit.
STEP_CAP_OVERSHOOT = 1.05

# Share of `allowed_rise` from which a step that a rejected solve heats counts as limited: Aragog
# ends such a step at 1/1.05 of this rise, so the row has nothing to cut.
LIMITED_RISE_SHARE = 0.9

# Largest difference between the booked mean flux and the sum over the steps of the solver,
# relative to the largest flux in the step. Both take the trapezoid rule over the same nodes.
STEP_HEAT_RTOL = 1.0e-6


class FluxReferenceError(RuntimeError):
    """The heat loss of the row belongs to another magma temperature, so the step has no law."""


class StepHeatError(RuntimeError):
    """The heat that a step books is not the heat of its flux, so the run cannot go on."""


def start_flux_law(solver, hf_row: dict, config: Config) -> bool:
    """Give the solver the law of the next step; with the held flux it stays as it is.

    Parameters
    ----------
    solver : EntropySolver
        Aragog solver before the step, with the ``F_atm`` of the row.
    hf_row : dict
        Row at the start of the step, with ``F_atm_slope`` [W m-2 K-1] and ``F_atm_T_magma`` [K].
        A solved row that was written with the held flux has no slope; the step then takes that
        of a black body at the ``T_magma`` of the row.
    config : Config
        Configuration, read for ``surface_flux_law``, ``tmagma_atol`` [K] and ``tmagma_rtol``.

    Returns
    -------
    bool
        True when the flux follows the magma temperature in this step. False with the held flux,
        and before the first atmosphere solve, whose flux has no temperature.

    Raises
    ------
    FluxReferenceError
        If the heat loss of the row or its slope is not finite, or if the loss belongs to a
        temperature that is too far from ``T_magma`` (see `near_reference`), or to an unknown one:
        a row of a run with the held flux whose atmosphere solve failed. The solver is then
        unchanged.

    Notes
    -----
    The step ends when the surface has changed by ``SURFACE_CHANGE_MAX``, or by the change in
    which the line takes ``STEP_LINE_SHARE_MAX`` of the heat loss at its start, if that is less.
    It also ends 1 K below the temperature where the law of the melt viscosity starts to hold its
    value, because the slope is several times smaller there.
    Where the surface gains heat at the start of the step, the step also ends before it warms by
    more than `allowed_rise`: the row cuts a larger rise, and the solver would not know of it.
    A change of ``LINE_CHANGE_MIN`` is always free.
    """
    if config.interior_energetics.surface_flux_law != 'follow':
        return False
    solved = bool(hf_row['F_olr'] > 0.0 and hf_row['T_surf'] > 0.0)
    slope, T_ref, limit = None, None, None
    if solved:
        slope, T_ref = flux_law(hf_row, config)
        _check_reference(hf_row, slope, T_ref)
        loss = first_heat_loss(hf_row)
        reach = line_change(loss, slope, STEP_LINE_SHARE_MAX, LINE_CHANGE_MIN)
        # from the temperature of the line, because a carried line can start past the held value
        held = melt_viscosity_reach(config, T_ref) + 1.0 - (T_ref - float(hf_row['T_magma']))
        limit = min(SURFACE_CHANGE_MAX, max(LINE_CHANGE_MIN, min(reach, held)))
        if loss < 0.0:
            rise = allowed_rise(config, float(hf_row['T_magma'])) / STEP_CAP_OVERSHOOT
            limit = min(limit, max(rise, LINE_CHANGE_MIN))
    bc = solver.parameters.boundary_conditions
    bc.surface_flux_slope, bc.surface_flux_reference_temperature = slope, T_ref
    solver.parameters.energy.surface_temperature_step_cap = limit
    solver.keep_energy_trace = solved
    return solved


def _check_reference(hf_row: dict, slope: float, T_ref: float) -> None:
    """Raise a `FluxReferenceError` where the line of ``slope`` [W m-2 K-1] through the ``F_atm`` of
    the row at ``T_ref`` [K] does not hold at its ``T_magma``."""
    if hf_row.get('atm_converged', 1.0) == -1.0 and not follows_surface(hf_row):
        raise FluxReferenceError(
            'The atmosphere solve of the row failed, and the row does not give the magma '
            'temperature of its heat loss'
        )
    T_magma, flux = float(hf_row['T_magma']), float(hf_row['F_atm'])
    if not near_reference(T_magma, T_ref, flux, slope):
        raise FluxReferenceError(
            f'The heat loss of the row, {flux:.6g} W m-2 with a slope of {slope:.4g} W m-2 K-1 at '
            f'a magma temperature of {T_ref:.6g} K, does not give the loss at the {T_magma:.6g} K '
            'of the step'
        )


def rejected_solve_heats_to_limit(hf_row: dict, output: dict, config: Config) -> bool:
    """True where a rejected atmosphere solve heated the mantle up to the rise that a row keeps.

    Parameters
    ----------
    hf_row : dict
        Row at the start of a step with `start_flux_law`. A carried flux is not its own.
    output : dict
        Output of the step, with ``F_int`` [W m-2] and ``T_magma`` [K].
    config : Config
        Configuration, read for ``tmagma_atol`` [K] and ``tmagma_rtol``.
    """
    own_flux = hf_row['atm_converged'] == -1.0 and hf_row['atm_fluxes_carried'] != 1.0
    limit = LIMITED_RISE_SHARE * allowed_rise(config, hf_row['T_magma'])
    rise = output['T_magma'] - hf_row['T_magma']
    return bool(own_flux and output['F_int'] < 0.0 and rise > limit)


def check_step_heat(solver, F_int: float) -> None:
    """Compare the booked mean flux with the law, summed over the steps of the solver.

    The sum takes the law of the row at the surface temperature of each accepted state. It does
    not read the heat integral of the solver, from which ``F_int`` comes.

    Parameters
    ----------
    solver : EntropySolver
        Aragog solver after a step with `start_flux_law`.
    F_int : float
        Booked heat of the step over its area and the time that the solver ran [W m-2].

    Raises
    ------
    StepHeatError
        If the 2 means differ by more than ``STEP_HEAT_RTOL`` of the largest flux in the step.
    """
    from aragog.solver.energy_stream import surface_node_temperature

    t, y = solver.solution.energy_trace
    bc = solver.parameters.boundary_conditions
    S_top = [solver.state.basic_entropy(cells)[-1] for cells in y[: solver._n_stag].T]
    T = np.ravel(surface_node_temperature(solver, np.array(S_top)))
    flux = bc.outer_boundary_value + bc.surface_flux_slope * (
        T - bc.surface_flux_reference_temperature
    )
    mean = np.trapezoid(flux, t) / (t[-1] - t[0])
    limit = STEP_HEAT_RTOL * np.abs(flux).max()
    if not abs(F_int - mean) <= limit:
        raise StepHeatError(
            f'The booked heat loss of the step, {F_int:.8g} W m-2, is not the mean of the law '
            f'over the step, {mean:.8g} W m-2 (limit {limit:.3g} W m-2)'
        )
