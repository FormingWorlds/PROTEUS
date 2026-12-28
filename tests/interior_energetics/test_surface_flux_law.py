"""The law of the surface flux inside an Aragog step: what the solver gets, and the check of the
booked heat."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq

from proteus.atmos_clim.surface_skin import convective_layer_thickness
from proteus.interior_energetics.common import allowed_rise
from proteus.interior_energetics.surface_flux_law import (
    SURFACE_CHANGE_MAX,
    FluxReferenceError,
    StepHeatError,
    check_step_heat,
    rejected_solve_heats_to_limit,
    start_flux_law,
)
from proteus.utils.constants import const_sigma
from proteus.utils.melt_viscosity import melt_viscosity

pytest.importorskip('hypothesis')
from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]


def config(law='follow', melt='constant', atol=20.0, rtol=0.02):
    return SimpleNamespace(
        interior_energetics=SimpleNamespace(
            surface_flux_law=law,
            melt_viscosity=melt,
            melt_log10visc=-1.0,
            tmagma_atol=atol,
            tmagma_rtol=rtol,
        ),
        atmos_clim=SimpleNamespace(surface_k=2.0, surface_d=0.01),
    )


def solver_stand_in(flux=1.0e4):
    """An Aragog solver as it is before a step with a held flux [W/m2]."""
    bc = SimpleNamespace(
        outer_boundary_value=flux,
        surface_flux_slope=None,
        surface_flux_reference_temperature=None,
    )
    energy = SimpleNamespace(surface_temperature_step_cap=None)
    return SimpleNamespace(
        parameters=SimpleNamespace(boundary_conditions=bc, energy=energy),
        keep_energy_trace=False,
    )


def row(**kw):
    """A solved row at the start of a step."""
    return {
        'F_atm': 1.0e4,
        'F_olr': 1.2e4,
        'T_surf': 1950.0,
        'T_magma': 2000.0,
        'F_atm_slope': 18.4,
        'F_atm_T_magma': 1990.0,
        'boundary_layer_thickness': 0.01,
        'atm_converged': 1.0,
        'atm_fluxes_carried': 0.0,
        **kw,
    }


def given_to(solver):
    bc = solver.parameters.boundary_conditions
    return (
        bc.surface_flux_slope,
        bc.surface_flux_reference_temperature,
        solver.parameters.energy.surface_temperature_step_cap,
        solver.keep_energy_trace,
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('slope', [18.4, 0.0])
def test_the_solver_gets_the_pair_of_the_row(slope):
    """The slope of the row, also 0, and the temperature that belongs to F_atm, which is not
    T_magma of the row after a rejected atmosphere solve."""
    solver = solver_stand_in()
    assert start_flux_law(solver, row(F_atm_slope=slope), config()) is True
    assert given_to(solver) == (slope, 1990.0, SURFACE_CHANGE_MAX, True)


def test_the_held_flux_leaves_the_solver_as_it_is():
    """No law with the held flux, and none before the first atmosphere solve, whose row has no
    outgoing flux yet."""
    for hf_row, law in (
        (row(), 'held'),
        (row(F_olr=0.0, F_atm_T_magma=0.0), 'follow'),
        (row(T_surf=0.0, F_atm_T_magma=0.0), 'follow'),
    ):
        solver = solver_stand_in()
        assert start_flux_law(solver, hf_row, config(law)) is False
        assert given_to(solver) == (None, None, None, False)


def test_a_row_without_a_flux_takes_the_old_law_from_the_solver():
    """The solver object stays the same from step to step. A step without a law then does not run
    with the slope, the temperature and the limit of the step before."""
    solver = solver_stand_in()
    assert start_flux_law(solver, row(), config()) is True
    assert start_flux_law(solver, row(F_olr=0.0), config()) is False
    assert given_to(solver) == (None, None, None, False)


@pytest.mark.physics_invariant
def test_a_row_without_the_law_starts_with_a_black_body():
    """A resume from a run with the held flux: 4 F_olr / T_surf = 24.6 W/m2/K in series with the
    layer of 200 W/m2/K, from the T_magma of the row."""
    solver = solver_stand_in()
    before = row(F_atm_slope=0.0, F_atm_T_magma=0.0)
    assert start_flux_law(solver, before, config())
    slope, T_ref, _, _ = given_to(solver)
    assert slope == pytest.approx(1.0 / (1950.0 / 4.8e4 + 1.0 / 200.0), rel=1e-12)
    assert 21.0 < slope < 24.0 and T_ref == before['T_magma']


@pytest.mark.physics_invariant
@settings(max_examples=100, deadline=None)
@given(T_ref=st.floats(300.0, 8000.0), share=st.floats(-0.0999, 0.0999))
def test_a_heat_loss_near_its_temperature_is_close_to_a_black_body(T_ref, share):
    """Up to 10 % from the temperature of the heat loss the solver gets the law. The line then
    leaves the curve sigma T^4 by less than 9 % of the flux, at each temperature."""
    solver = solver_stand_in()
    flux = const_sigma * T_ref**4
    T = T_ref * (1.0 + share)
    hf_row = row(F_atm=flux, F_atm_slope=4.0 * flux / T_ref, F_atm_T_magma=T_ref, T_magma=T)
    assert start_flux_law(solver, hf_row, config()) is True
    slope, T_given, _, _ = given_to(solver)
    line = flux + slope * (T - T_given)
    assert T_given == T_ref and abs(line / (const_sigma * T**4) - 1.0) < 0.09


@pytest.mark.physics_invariant
@pytest.mark.parametrize('T_ref', [600.0, 2559.0])
@pytest.mark.parametrize('ratio', [914.0 / 2559.0, 0.899, 1.101, 2.0])
def test_a_heat_loss_far_from_its_temperature_is_refused(T_ref, ratio):
    """A row can carry the heat loss of an earlier solve while the magma cools or an impact heats
    it. A line of 283 W/m2/K through 181123 W/m2 at 2559 K gives -284000 W/m2 at 914 K: the mantle
    would take up heat. The solver then keeps its settings."""
    solver = solver_stand_in()
    slope = 4.0 * 1.81123e5 / T_ref
    far = row(F_atm=1.81123e5, F_atm_slope=slope, F_atm_T_magma=T_ref, T_magma=ratio * T_ref)
    with pytest.raises(FluxReferenceError, match='does not give the loss at the'):
        start_flux_law(solver, far, config())
    assert given_to(solver) == (None, None, None, False)
    assert start_flux_law(solver, far, config('held')) is False


def solved_layer(T_magma, emissivity, T_balance, melt='constant'):
    """A row at the balance of a grey surface, a layer from convection of 2 W/m/K and light from
    the star that would keep the planet at ``T_balance`` [K]; without the law of the flux."""
    light = emissivity * const_sigma * T_balance**4
    eta = float(melt_viscosity(config(melt=melt), T_magma, 1.0e5))

    def thickness(T_surf):
        flux = emissivity * const_sigma * T_surf**4 - light
        return flux, convective_layer_thickness(flux, eta, 10.0, 2.0, 0.089)

    def rest(T_surf):
        flux, d = thickness(T_surf)
        return flux * d - 2.0 * (T_magma - T_surf)

    T_surf = brentq(rest, T_balance, T_magma, xtol=1e-9)
    flux, d = thickness(T_surf)
    return row(
        F_atm=flux,
        F_olr=flux + light,
        T_surf=T_surf,
        T_magma=T_magma,
        P_surf=1.0,
        boundary_layer_thickness=d,
        F_atm_slope=0.0,
        F_atm_T_magma=0.0,
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('emissivity', [1.0, 0.1, 0.01])
@pytest.mark.parametrize(
    'T_magma, T_balance, melt',
    [
        (1500.0, 1430.0, 'constant'),
        (1700.0, 1550.0, 'constant'),
        (2000.0, 0.0, 'constant'),
        (1401.0, 0.0, 'mgsio3'),
        (1420.0, 0.0, 'mgsio3'),
        (1500.0, 0.0, 'mgsio3'),
        (1500.0, 1430.0, 'mgsio3'),
        (1700.0, 0.0, 'mgsio3'),
        (2000.0, 0.0, 'mgsio3'),
    ],
)
def test_a_step_loses_the_heat_of_the_curved_flux(T_magma, T_balance, melt, emissivity):
    """The mean heat loss of a step that ends at its limit is within 2 % of the real one: a grey
    surface over a layer from convection, solved again at each temperature on the way. Near the
    balance with the star the flux is small and a fall of 100 K passes the balance."""
    law = config(melt=melt)
    law.atmos_clim.surface_d = 'convection'
    start = solved_layer(T_magma, emissivity, T_balance, melt)
    solver = solver_stand_in()
    assert start_flux_law(solver, start, law) is True
    slope, T_ref, limit, _ = given_to(solver)
    T = np.linspace(T_magma, T_magma - limit, 41)
    line = start['F_atm'] + slope * (T - T_ref)
    real = np.array([solved_layer(x, emissivity, T_balance, melt)['F_atm'] for x in T])
    assert line.min() > 0.0 and real.min() > 0.0
    time_line, time_real = np.trapezoid(1.0 / line, -T), np.trapezoid(1.0 / real, -T)
    assert time_real / time_line == pytest.approx(1.0, abs=0.02)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('emissivity', [1.0, 0.1])
@pytest.mark.parametrize('T_magma', [1500.0, 2000.0])
@pytest.mark.parametrize('above', [2.0, 4.0, 5.5, 8.0, 12.0])
def test_a_step_near_the_balance_with_the_star_stays_near_the_curve(T_magma, above, emissivity):
    """A few kelvin above the balance the step may go on for 5 K, and the line can reach zero
    before that. A magma that cools along it is then at no moment more than 1.4 K warmer than one
    that cools along the real flux. The heat capacity is the same, so it does not count."""
    law = config()
    law.atmos_clim.surface_d = 'convection'
    solver, start = solver_stand_in(), solved_layer(T_magma, emissivity, T_magma - above)
    assert start_flux_law(solver, start, law) is True
    slope, _, limit, _ = given_to(solver)
    assert limit == pytest.approx(5.0, rel=1e-12)
    fall = np.linspace(0.0, min(limit, 0.9999 * start['F_atm'] / slope), 400)
    time = -np.log(1.0 - slope * fall / start['F_atm']) / slope
    fall_real = above * (1.0 - np.geomspace(1.0, 1e-4, 100))
    pace = [
        1.0 / solved_layer(T_magma - x, emissivity, T_magma - above)['F_atm'] for x in fall_real
    ]
    behind = (
        np.interp(time, cumulative_trapezoid(pace, fall_real, initial=0.0), fall_real) - fall
    )
    assert behind.min() > -0.02 and behind.max() < 1.4


@pytest.mark.physics_invariant
@pytest.mark.parametrize('sign', [1.0, -1.0])
def test_a_steep_line_ends_the_step_before_it_reaches_zero(sign):
    """At 1401 K a melt whose viscosity rises as it cools gives 14250 W/m2 with 162 W/m2/K, so the
    line is at zero 88 K below. The step ends after 0.3 of this; with a carried flux, after 0.3 of
    what is left of it. A planet that warms has the same limit."""
    steep = {'F_atm': sign * 14250.0, 'F_atm_slope': 162.0, 'F_atm_T_magma': 1401.0}
    for behind, left in ((0.0, 14250.0), (20.0, 14250.0 - 162.0 * 20.0)):
        solver = solver_stand_in()
        start = row(**steep, T_magma=1401.0 - sign * behind)
        assert start_flux_law(solver, start, config()) is True
        assert given_to(solver)[2] == pytest.approx(0.3 * left / 162.0, rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'T_ref, T_magma, limit',
    [
        (1401.0, 1401.0, 5.0),
        (1420.0, 1420.0, 21.0),
        (1420.0, 1410.0, 11.0),
        (1401.0, 1399.0, 5.0),
        (1401.0, 1396.0, 5.0),
        (1399.0, 1399.0, 100.0),
    ],
)
def test_a_line_from_above_1400_K_is_not_used_far_below(T_ref, T_magma, limit):
    """Below 1400 K the viscosity of the melt is held, so the slope there is several times smaller. A
    step ends 1 K below, and a carried line from above that is already past it gets the shortest
    step. A line that was found below 1400 K has the usual limit."""
    solver = solver_stand_in()
    start = row(F_atm=1.425e4, F_atm_slope=20.0, F_atm_T_magma=T_ref, T_magma=T_magma)
    assert start_flux_law(solver, start, config(melt='mgsio3')) is True
    assert given_to(solver)[2] == pytest.approx(limit, abs=1e-9)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('T_balance', [1800.0, 2400.0])
def test_magma_that_warms_through_1400_K_misses_less_than_a_quarter_of_the_heat(T_balance):
    """From 1399 K the slope knows the held viscosity, and above 1400 K the melt gets thinner, so
    the real surface takes up more heat than the line. In the time of a step the line then warms
    46 K and the real surface 58 K: 20.8 % and 21.5 % of the heat of the step is missing. Without
    the limit of the row the step goes on for 100 K and misses 41 % and 46 %."""
    warmer = np.linspace(1399.0, 1620.0, 222)
    gain = [-solved_layer(T, 1.0, T_balance, 'mgsio3')['F_atm'] for T in warmer]
    time = cumulative_trapezoid(1.0 / np.array(gain), warmer, initial=0.0)
    for atol, least, most in ((20.0, 0.20, 0.23), (1e9, 0.40, 0.47)):
        law = config(melt='mgsio3', atol=atol)
        law.atmos_clim.surface_d = 'convection'
        solver, start = solver_stand_in(), solved_layer(1399.0, 1.0, T_balance, 'mgsio3')
        assert start_flux_law(solver, start, law) is True
        slope, _, limit, _ = given_to(solver)
        time_line = -np.log(1.0 + slope * limit / start['F_atm']) / slope
        real = np.interp(time_line, time, warmer) - 1399.0
        assert least < 1.0 - limit / real < most


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None)
@given(
    flux=st.floats(-1e7, 1e7),
    slope=st.floats(0.0, 1e6),
    T_magma=st.floats(300.0, 6000.0),
    atol=st.floats(0.0, 200.0),
    rtol=st.floats(0.0, 0.2),
)
@example(flux=-9.5e4, slope=86.2, T_magma=1930.0, atol=20.0, rtol=0.02)
@example(flux=9.5e4, slope=86.2, T_magma=1930.0, atol=20.0, rtol=0.02)
@example(flux=-9.5e4, slope=86.2, T_magma=1930.0, atol=0.0, rtol=0.0)
def test_a_step_that_warms_ends_within_the_rise_that_a_row_keeps(
    flux, slope, T_magma, atol, rtol
):
    """A row keeps a rise of T_magma up to `allowed_rise` and cuts the rest, which the solver does
    not see. A step that starts with a gain of heat ends before that, also when the solver passes
    its limit by the 5 % that it may, but not below 5 K. A step that cools does not change."""
    start = row(F_atm=flux, F_atm_slope=slope, F_atm_T_magma=T_magma, T_magma=T_magma)
    solver, free, law = solver_stand_in(), solver_stand_in(), config(atol=atol, rtol=rtol)
    assert start_flux_law(solver, start, law) and start_flux_law(free, start, config(atol=1e9))
    limit, limit_free = given_to(solver)[2], given_to(free)[2]
    if flux < 0.0:
        assert 1.05 * limit <= max(allowed_rise(law, T_magma), 5.25) * (1.0 + 1e-12)
        assert limit >= 5.0
    else:
        assert limit == limit_free


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None)
@given(flux=st.floats(-1e7, 1e7), slope=st.floats(0.0, 1e6), behind=st.floats(-150.0, 150.0))
@example(flux=33541.0, slope=245.0, behind=145.0)
@example(flux=33541.0, slope=245.0, behind=50.0)
@example(flux=1000.0, slope=162.0, behind=5.25)
@example(flux=1000.0, slope=0.0, behind=5.25)
@example(flux=-1e6, slope=1000.0, behind=50.0)
def test_a_line_is_used_only_near_its_temperature(flux, slope, behind):
    """The limit of the step is 5 K to 100 K, or to 73 K to 79 K where the atmosphere heats the
    mantle, whatever the flux and the slope. A flux that the solver takes keeps 0.6 of its size at
    the start of the step, except within 5.5 K. In the first example the line is at -1980 W/m2 at
    2855 K, less than 10 % below its 3000 K, where the melt still loses heat. The 2 with 5.25 K
    are the end of a step of 5 K, which the solver may pass by 5 %. In the last one the limit
    comes from the rise at T_magma, 75.2 K, and not from that at the reference, 76.2 K."""
    solver = solver_stand_in()
    start = row(F_atm=flux, F_atm_slope=slope, F_atm_T_magma=3000.0, T_magma=3000.0 - behind)
    near = abs(start['T_magma'] - 3000.0) <= 5.5
    if near or slope * abs(start['T_magma'] - 3000.0) <= 0.4 * abs(flux):
        assert start_flux_law(solver, start, config()) is True
        limit, left = given_to(solver)[2], flux - slope * behind
        share = 0.3 * abs(left) / slope if slope > 0.0 else np.inf
        rise = (20.0 + 0.02 * start['T_magma']) / 1.05 if left < 0.0 else np.inf
        assert limit == pytest.approx(min(100.0, rise, max(5.0, share)), rel=1e-12)
    else:
        with pytest.raises(FluxReferenceError, match='does not give the loss at the'):
            start_flux_law(solver, start, config())
        assert given_to(solver) == (None, None, None, False)


@pytest.mark.parametrize('converged', [-1.0, 0.0, 1.0])
def test_a_failed_solve_without_its_temperature_is_refused(converged):
    """A resume with the law from a run with the held flux: a row whose atmosphere solve failed
    can hold the flux of an earlier solve and does not say at which temperature. An older helpfile
    has no column for the carried flux, so the outcome of the solve decides. A row with its own
    solve, or without an outcome (0), starts with a black body."""
    solver = solver_stand_in()
    before = row(
        F_atm_slope=0.0, F_atm_T_magma=0.0, atm_converged=converged, atm_fluxes_carried=0.0
    )
    if converged < 0.0:
        with pytest.raises(FluxReferenceError, match='atmosphere solve of the row failed'):
            start_flux_law(solver, before, config())
        assert given_to(solver) == (None, None, None, False)
    else:
        assert start_flux_law(solver, before, config()) is True
        assert given_to(solver)[1] == before['T_magma']


def test_a_failed_solve_with_its_temperature_keeps_the_law():
    """A rejected column of a run with the law keeps its slope and temperature in the row."""
    solver = solver_stand_in()
    assert start_flux_law(solver, row(atm_converged=-1.0), config()) is True
    assert given_to(solver)[:2] == (18.4, 1990.0)


@pytest.mark.parametrize(
    'temperatures',
    [
        {'F_atm_T_magma': np.inf},
        {'T_magma': np.nan},
        {'T_magma': 0.0, 'F_atm_T_magma': 0.0},
        {'T_magma': -100.0},
    ],
)
def test_a_line_without_a_distance_is_refused(temperatures):
    """Infinite, missing, zero and negative temperatures start no step with the law."""
    solver = solver_stand_in()
    with pytest.raises(FluxReferenceError, match='does not give the loss at the'):
        start_flux_law(solver, row(**temperatures), config())
    assert given_to(solver) == (None, None, None, False)


@pytest.mark.parametrize('flux', [1.0e4, 0.0, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('slope', [18.4, 0.0, -0.0, np.nan, np.inf])
def test_a_line_without_a_number_is_refused(flux, slope):
    """A flux or a slope that is not finite gives no law, also at its own temperature and also
    together with a slope of 0. Finite ones do."""
    solver = solver_stand_in()
    start = row(F_atm=flux, F_atm_slope=slope, F_atm_T_magma=2000.0, T_magma=2000.0)
    if np.isfinite([flux, slope]).all():
        assert start_flux_law(solver, start, config()) is True
        assert given_to(solver)[:2] == (slope, 2000.0)
    else:
        with pytest.raises(FluxReferenceError, match='does not give the loss at the'):
            start_flux_law(solver, start, config())
        assert given_to(solver) == (None, None, None, False)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('before', 'F_int', 'rise', 'marked'),
    [
        pytest.param({}, -9.0e4, 60.0 / 1.05, True, id='end_of_the_step'),
        pytest.param({}, -9.0e4, 54.5, True, id='above_the_share'),
        pytest.param({}, -9.0e4, 54.0, False, id='at_the_share'),
        pytest.param({}, 9.0e4, -57.0, False, id='cooling'),
        pytest.param({}, 27.0, 57.0, False, id='internal_heat'),
        pytest.param({}, 0.0, 57.0, False, id='no_net_heat'),
        pytest.param({'atm_converged': 1.0}, -9.0e4, 57.0, False, id='solved'),
        pytest.param({'atm_converged': 0.0}, -9.0e4, 57.0, False, id='no_outcome'),
        pytest.param({'atm_fluxes_carried': 1.0}, -9.0e4, 57.0, False, id='carried_flux'),
    ],
)
def test_only_a_rejected_solve_that_heats_to_the_limit_is_marked(before, F_int, rise, marked):
    """From 2000 K a row keeps a rise of 60 K, and Aragog ends the step at 1/1.05 of it. The mark
    starts above 0.9 of the limit, 54 K. A rise by internal heat, by a converged solve or by the
    flux that a row carries from one is real."""
    start = row(atm_converged=-1.0) | before
    output = {'F_int': F_int, 'T_magma': 2000.0 + rise}
    assert rejected_solve_heats_to_limit(start, output, config()) is marked
    assert rise < allowed_rise(config(), start['T_magma'])  # the row cuts nothing


@pytest.mark.parametrize('law', ['follow', 'held'])
@pytest.mark.parametrize('dt_actual', [30.0, 0.0, 30.0 - 4e-5])
@pytest.mark.parametrize(
    ('carried', 'T_end', 'marked'),
    [(0.0, 2057.0, 1), (1.0, 2057.0, 0), (0.0, 2005.0, 0)],
    ids=['to_the_limit', 'carried_flux', 'small_rise'],
)
def test_a_step_books_and_checks_the_heat_of_the_law(
    monkeypatch, law, dt_actual, carried, T_end, marked
):
    """``run_solver`` gives the solver the law before the solve, books the mean of the step and
    compares it with the law. The held flux, and a call without time, get no check. A step that
    ends 4e-5 yr before a giant impact at 50 million yr is booked up to the impact; the check then
    takes the heat over the time that the solver ran. A rejected atmosphere solve that heats this
    step by 57 of the 60 K that a row keeps is marked. A carried flux and a rise of 5 K are not."""
    from proteus.interior_energetics import aragog

    seen = []
    solver = solver_stand_in()
    solver._S0 = np.zeros(3)
    follows = law == 'follow'
    out = SimpleNamespace(dt_actual=dt_actual)

    def solve(hf_row, interior_o, S0_entry):
        seen.append(given_to(solver))
        return out

    def build(out, hf_row, follows=None, **kw):
        seen.append(follows)
        return {'F_int': -77.0, 'T_magma': T_end}

    monkeypatch.setattr(aragog, '_call_start', lambda *a: {'progress': None})
    monkeypatch.setattr(aragog, 'check_step_heat', lambda s, F: seen.append((s is solver, F)))
    runner = SimpleNamespace(
        _use_jax=False,
        _solve_with_retry=solve,
        _correct_lid_cap=lambda hf_row, interior_o, S0_entry, out, snap: out,
        _build_helpfile_output=build,
        _store_profiles=lambda interior_o, out, temp_melt: None,
        _config=config(law),
    )
    runner._config.interior_energetics.surface_bc_mode = 'flux'
    runner._config.interior_energetics.aragog = SimpleNamespace(core_bc='quasi_steady')
    interior_o = SimpleNamespace(aragog_solver=solver, t_next_impact=5.0e7 + 30.0)
    start = row(Time=5.0e7, atm_converged=-1.0, atm_fluxes_carried=carried)
    time, output = aragog.AragogRunner.run_solver(
        runner, start, interior_o, {}, write_data=False
    )
    booked = 30.0 if dt_actual else 0.0  # [yr]
    mark = {'T_magma_clipped': marked} if follows and dt_actual else {}
    assert (time, output) == (5.0e7 + booked, {'F_int': -77.0, 'T_magma': T_end} | mark)
    given_law = (
        (18.4, 1990.0, SURFACE_CHANGE_MAX, True) if follows else (None, None, None, False)
    )
    assert seen[:2] == [given_law, follows]
    checked = [(True, -77.0 * booked / dt_actual)] if follows and dt_actual else []
    assert seen[2:] == checked


START = 4.5e4  # [yr] time of the solver at the start of the step


def solved_step(patch, t, T, slope):
    """A solver after a step whose surface had the temperatures ``T`` [K] at the times ``t`` [yr],
    under a flux of 2000 W/m2 at 2000 K with ``slope`` [W/m2/K]. Returns it with that flux."""
    solver = solver_stand_in(2000.0)
    start_flux_law(solver, row(F_atm_slope=slope, F_atm_T_magma=2000.0), config())
    solver._n_stag = 2
    # the surface node lies 7 above the mean of its cell, and the last entry is no cell
    solver.solution = SimpleNamespace(energy_trace=(t, np.array([T + 9.0, T - 7.0, 0.0 * T])))
    solver.state = SimpleNamespace(basic_entropy=lambda cells: cells + 7.0)
    patch.setattr('aragog.solver.energy_stream.surface_node_temperature', lambda s, S: S)
    return solver, 2000.0 + slope * (T - 2000.0)


@pytest.mark.physics_invariant
def test_the_booked_heat_is_the_mean_of_the_law(monkeypatch):
    """A surface that falls by 80 K at a constant rate loses 2000 W/m2 at the start, 400 at the
    end and 1200 in the mean. The flux at the start, at the end, a mean that is 0.001 % off and a
    value that is no number stop the run."""
    t = START + np.array([0.0, 1e-3, 0.5, 7.0, 40.0])
    solver, flux = solved_step(monkeypatch, t, 2000.0 - 2.0 * (t - START), 20.0)
    np.testing.assert_allclose(flux[[0, -1]], [2000.0, 400.0], rtol=0, atol=0)
    assert check_step_heat(solver, 1200.0) is None
    for wrong in (2000.0, 400.0, 1200.0 * 1.00001, 1200.0 * 0.99999, float('nan')):
        with pytest.raises(StepHeatError, match='not the mean of the law'):
            check_step_heat(solver, wrong)


@pytest.mark.physics_invariant
@settings(max_examples=100, deadline=None)
@given(
    steps=st.lists(st.floats(1e-3, 1e4), min_size=1, max_size=20),
    falls=st.lists(st.floats(-90.0, 90.0), min_size=21, max_size=21),
    slope=st.floats(0.0, 700.0),
)
def test_a_step_with_few_uneven_nodes_passes_with_its_own_mean(steps, falls, slope):
    """Aragog books the trapezoid sum over the nodes of its solver, however uneven they are. This
    sum passes also where the surface cools and warms again, and with a slope of 0. A mean that is
    off by 1e-5 of the largest flux does not."""
    t = START + np.r_[0.0, np.cumsum(steps)]
    with pytest.MonkeyPatch.context() as patch:
        solver, flux = solved_step(patch, t, 2000.0 - np.array(falls[: t.size]), slope)
        mean = sum(0.5 * (flux[1:] + flux[:-1]) * np.diff(t)) / (t[-1] - t[0])
        assert check_step_heat(solver, mean) is None
        for error in (-1e-5, 1e-5):
            with pytest.raises(StepHeatError, match='not the mean of the law'):
                check_step_heat(solver, mean + error * np.abs(flux).max())
