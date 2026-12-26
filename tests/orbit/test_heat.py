"""Tests of the tidal heat that the interior takes in a step (``proteus.orbit.heat``).

Invariants: the heat given to the interior and the heat still owed equal the energy that the
orbit and the spin lost, over any sequence of early stops, failed solves and retries; the heat
is never negative.

The analytic bodies of ``test_response`` stand in for Obliqua. See
docs/Validation/orbit/response.md.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from proteus.interior_energetics.common import Interior_t, get_C_planet
from proteus.interior_energetics.resolved_mantle import tidal_power
from proteus.orbit import hansen
from proteus.orbit import orbit as orbit_mod
from proteus.orbit.common import Tides_t
from proteus.orbit.heat import keep_call_heat, plan_heat
from proteus.orbit.resume import restore_orbit, save_orbit
from proteus.orbit.wrapper import _update_tides, run_orbit
from proteus.utils.constants import const_G, secs_per_year
from tests.orbit.test_response import (
    INERTIA,
    MASS,
    MODES,
    MOTION,
    MSTAR,
    SMA,
    cold,
    finish_figure,
    hansen_nodes,  # noqa: F401
    kept_modes,
    ocean,
    orbit_config,
    planet_row,
    present_loss,
    rate_parameters,
    sampled,
    spin_ratio,
)
from tests.orbit.test_resume import PROFILES

pytest.importorskip('hypothesis')
from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# Heating per unit mass relative to its mean, and the heated mass of the layers [kg]
SHAPE = np.array([0.2, 0.9, 1.7])
LAYERS = np.array([1.0, 2.0, 1.0]) * 1e24
EDGES = np.array([0.55, 0.7, 0.85, 1.0]) * 6.371e6  # radius of the layer edges [m]
SOLVE_ORBIT = orbit_mod.solve_ivp


class Run:
    """Main loop of a planet whose interior only records its tidal heat.

    Each step plans the heat, solves the interior, advances the orbit and calls the tide, in
    the order of ``Proteus.start``.
    """

    def __init__(self, monkeypatch, loss, spin, ecc, module='aragog'):
        self.loss = sampled(loss)
        self.row = planet_row(spin, ecc, tidal_heat_owed=0.0, Q_tidal_W=0.0)
        self.row['step_dE_Q_tidal_J'] = 0.0  # SPIDER leaves it at 0
        self.config = orbit_config()
        self.config.interior_energetics = SimpleNamespace(module=module, heat_tidal=True)
        self.interior = Interior_t(4)
        self.interior.radius = EDGES[::-1] if module == 'spider' else EDGES
        shells = 4 / 3 * np.pi * np.abs(np.diff(self.interior.radius**3))
        self.interior.density = LAYERS / shells
        # SPIDER has a second mass, from the density of its mesh, which it does not heat
        self.interior.mass = LAYERS * ([1.1, 1.2, 1.8] if module == 'spider' else 1.0)
        self.interior.write_tides = Mock()
        self.clock, self.given, self.solver_steps = self.row['Time'], 0.0, 0
        monkeypatch.setattr(orbit_mod, 'solve_ivp', self.solve_orbit)
        self.dirs = {'output': ''}
        self.response = Mock(return_value=self.loss)
        monkeypatch.setattr(orbit_mod, 'planet_response', self.response)
        monkeypatch.setattr('proteus.orbit.common.get_C_planet', lambda *_: None)
        self.tides = kept_modes()
        self.tides.dt_yr = 100.0  # first substep [yr]
        self.call()

    def solve_orbit(self, **kwargs):
        """Solve the orbit and count the steps, each of which rounds the semi-major axis."""
        solution = SOLVE_ORBIT(**kwargs)
        self.solver_steps += solution.t.size - 1
        return solution

    def call(self):
        """Love numbers and heating profile at the present rotation."""
        row, spin = self.row, spin_ratio(self.row)
        entry = self.tides.get('planet', 'star')
        entry.LNk = kept_modes(self.loss, spin).get('planet', 'star').LNk
        row['orbital_period'] = 2 * np.pi / MOTION * (row['semimajorax'] / SMA) ** 1.5
        state = (2 * np.pi / row['axial_period'], row['semimajorax'], row['eccentricity'])
        power = orbit_mod._sp1d_rates(state, rate_parameters(), present_loss(self.loss))[1]
        self.interior.tides = power * SHAPE / np.dot(SHAPE, LAYERS)
        keep_call_heat(self.config, self.tides, self.interior)

    def plan(self, dt):
        """Plan the heat of a step and return the heating profile [W/kg]."""
        self.interior.tidal_start_yr, solver_steps = self.clock, self.solver_steps
        plan_heat(dt, self.row, self.config, self.dirs, self.interior)
        self.solver_steps = solver_steps  # the trial does not move the orbit
        return self.interior.tides.copy()

    def energy(self):
        """Energy [J] of spin and orbit."""
        spin = 2 * np.pi / self.row['axial_period']
        orbit = const_G * MSTAR * MASS / (2 * self.row['semimajorax'])
        return INERTIA * spin**2 / 2 - orbit

    def round_off(self):
        """Rounding error [J] of the change of the orbital energy over a step of 1 substep."""
        return 2 * np.finfo(float).eps * abs(self.energy())

    def state(self):
        """Spin rate [rad/s] and semi-major axis [m]."""
        return 2 * np.pi / self.row['axial_period'], self.row['semimajorax']

    def lost_since(self, before):
        """Energy [J] that spin and orbit lost since this state.

        The last digit of the orbital energy is 1e-6 of the loss of a short step, so the
        difference of the states comes first.
        """
        (spin_0, sma_0), (spin, sma) = before, self.state()
        from_orbit = const_G * MSTAR * MASS * (sma_0 - sma) / (2 * sma_0 * sma)
        return INERTIA * (spin_0 - spin) * (spin_0 + spin) / 2 + from_orbit

    def step(self, dt, solved=1.0):
        """Take a step of dt years, of which the interior solves the given fraction.

        Returns the mean power [W] in the interior and the energy [J] that spin and orbit lose.
        """
        heat, before = self.plan(dt), self.state()
        interior, row = self.interior, self.row
        end = interior.tidal_start_yr + solved * dt
        if self.config.interior_energetics.module == 'aragog' and not solved:
            self.clock += dt  # Aragog has no time of its own
        interior.tidal_end_yr, interior.tidal_dt_yr = end, end - interior.tidal_start_yr
        power = tidal_power(heat, LAYERS)
        taken = power * interior.tidal_dt_yr * secs_per_year
        if solved:
            row['Q_tidal_W'], self.clock = power, end
        if self.config.interior_energetics.module == 'aragog':
            # A hot layer expands in the step, so the power at its end is below the mean
            row['Q_tidal_W'], row['step_dE_Q_tidal_J'] = 0.9 * power, taken
        interior.dt = end - row['Time'] if solved and end > row['Time'] else dt
        row['Time'] += interior.dt
        self.given += taken
        orbit_mod.evolve_orbit_star(row, self.config, {}, self.tides, interior)
        lost = self.lost_since(before)
        self.call()
        return power, lost


# ---------------------------------------------------------------------------
# One step
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'module,loss,spin,dt,first',
    [
        ('aragog', ocean, 1.5, 300.0, 100.0),
        ('spider', ocean, 1.5, 300.0, 100.0),
        ('aragog', cold, 1.7, 1e5, 100.0),
        ('aragog', cold, 1.7, 1e5, 1.0),
    ],
)
def test_repeated_step_gives_the_interior_the_energy_of_the_orbit(
    monkeypatch, module, loss, spin, dt, first
):
    """The interior takes the energy that spin and orbit lose in the step, with the shape of
    the last call, and nothing stays owed. The power of the call is wrong by more than 20 %.
    A first substep of 1 yr is accepted with the Love numbers of the call, which a later
    substep outdates."""
    run = Run(monkeypatch, loss, spin, 0.1, module)
    run.tides.dt_yr = first
    call = run.interior.tides.copy()
    heat = run.plan(dt)
    power, lost = run.step(dt)
    assert lost > 0
    assert power * dt * secs_per_year == pytest.approx(lost, rel=1e-6)
    assert abs(tidal_power(call, LAYERS) / power - 1) > 0.2
    np.testing.assert_allclose(heat / call, heat[0] / call[0], rtol=1e-12)
    assert abs(run.row['tidal_heat_owed']) < 1e-12 * lost
    # Both plans and the orbit step share 1 table
    assert run.response.call_count == 1


@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['aragog', 'spider'])
@pytest.mark.parametrize('age,dt', [(1e3, 4.0), (4.5e9, 1e-3)])
def test_kept_step_gives_the_interior_the_energy_of_the_orbit(monkeypatch, module, age, dt):
    """Far from a resonance a step keeps the Love numbers of the call. The interior still takes
    the energy that spin and orbit lose, here within 0.5 % of the power of the call, and an
    early stop leaves the rest owed. At the age of the Sun a double resolves 1e-6 yr."""
    run = Run(monkeypatch, cold, 1.7, 0.1, module)
    run.row['Time'] = run.clock = age
    call = run.interior.tides.copy()
    heat = run.plan(dt)
    np.testing.assert_allclose(heat / call, heat[0] / call[0], rtol=1e-12)
    np.testing.assert_allclose(heat, call, rtol=5e-3)
    power, lost = run.step(dt)
    assert power * dt * secs_per_year == pytest.approx(lost, rel=1e-6, abs=run.round_off())
    balance = run.given + run.row['tidal_heat_owed']
    assert balance == pytest.approx(lost, rel=1e-6, abs=run.round_off())
    # An early stop shortens the orbit step as well
    lost += run.step(dt, solved=0.3)[1]
    balance = run.given + run.row['tidal_heat_owed']
    assert balance == pytest.approx(lost, rel=1e-6, abs=2 * run.round_off())
    run.response.assert_not_called()


@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['aragog', 'spider'])
def test_kept_step_after_the_planet_grew_books_the_energy_of_the_orbit(monkeypatch, module):
    """A new structure makes the planet 1 % larger between the interior step and the orbit step.
    The loss grows with the fifth power of the radius, and the interior has already taken the
    heat of the old radius. The rest stays owed: without it 5.1 % of that heat is missing."""
    run = Run(monkeypatch, cold, 1.7, 0.1, module)
    run.interior.write_tides.side_effect = lambda *_: run.row.update(
        R_int=1.01 * run.row['R_int']
    )
    _, lost = run.step(4.0)
    run.response.assert_not_called()
    balance = run.given + run.row['tidal_heat_owed']
    assert balance == pytest.approx(lost, rel=1e-6, abs=run.round_off())
    assert run.row['tidal_heat_owed'] / run.given == pytest.approx(0.0510, abs=2e-4)


def second_call(monkeypatch, run, modes, love):
    """Let the orbit step refuse the modes of the last call, and Obliqua return these modes and
    Love numbers with another heating profile. Returns the list of the largest harmonics asked."""
    pytest.importorskip('juliacall')
    calls = []

    def check(_, spectra, orbit):
        if len(spectra[0][0]) < len(modes):
            raise hansen.HansenResponseError('missing harmonic')

    def run_obliqua(hf_row, dirs, interior, tides, config):
        calls.append(config.orbit.obliqua.k_max)
        entry = tides.get('planet', 'star')
        entry.nmk, entry.LNk = modes.copy(), love.copy()
        interior.tides[:] = interior.tides[::-1].copy()
        return 0.1

    monkeypatch.setattr(orbit_mod, 'check_tidal_response', check)
    monkeypatch.setattr('proteus.orbit.obliqua.run_obliqua', run_obliqua)
    monkeypatch.setattr('proteus.orbit.common.kmin_kmax_for_e', lambda _: (-20, 40))
    run.config.orbit.planet_satellite_model = None
    vars(run.config.orbit.obliqua).update(n=[2], k_min='none', k_max='none')
    return calls


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'loss,spin,dt,table',
    [(cold, 1.7, 4.0, True), (ocean, 1.5, 300.0, True), (ocean, 1.5, 300.0, False)],
    ids=['kept', 'repeated', 'repeated_without_table'],
)
def test_second_tidal_call_within_a_step_keeps_the_energy(monkeypatch, loss, spin, dt, table):
    """Above e = 0.9 a step can need harmonics that the last call lacks, and then calls the tide
    again. Here the second call returns 3 times the loss. The interior still takes the energy
    that spin and orbit lose, with the shape of the last call. The trial of the step leaves the
    Love numbers of that call in place."""
    run = Run(monkeypatch, loss, spin, 0.1)
    run.row['M_planet'] = (1 + 1e-4) * MASS  # the orbit moves the mass M_int, without the air
    love = 3 * run.tides.get('planet', 'star').LNk
    calls = second_call(monkeypatch, run, np.vstack([MODES, (2, 2, 17)]), np.append(love, 1.0))
    if not table:
        monkeypatch.setattr(orbit_mod, 'planet_response', lambda *_: None)
    call = run.tides.call_heat.copy()
    heat = run.plan(dt)
    assert calls == [40]
    np.testing.assert_array_equal(run.tides.get('planet', 'star').nmk, MODES)
    np.testing.assert_allclose(heat / call, heat[0] / call[0], rtol=1e-12)
    before, taken = run.energy(), tidal_power(heat, LAYERS) * dt * secs_per_year
    run.interior.dt = run.interior.tidal_dt_yr = dt
    run.row['step_dE_Q_tidal_J'] = taken
    orbit_mod.evolve_orbit_star(run.row, run.config, {}, run.tides, run.interior)
    assert calls == [40, 40]
    np.testing.assert_array_equal(run.tides.call_heat, call)
    np.testing.assert_array_equal(run.interior.tides, heat)
    # The energy of the orbit has 1e12 times the energy of the step in its last digits
    assert before - run.energy() == pytest.approx(taken, rel=1e-6)
    assert abs(run.row['tidal_heat_owed']) < 1e-9 * taken
    if not table or loss is cold:
        # The power of the last call is wrong by a factor of 2 or more
        assert taken > 2 * tidal_power(call, LAYERS) * dt * secs_per_year


@pytest.mark.physics_invariant
def test_energy_after_a_second_tidal_call_leaves_out_the_contraction(monkeypatch):
    """The moment of inertia rises by 5 % in the step, which takes 50 times the tidal loss from
    the spin at constant spin momentum S. The tidal loss is the integral of -spin dS less the
    gain of the orbit, here with the mean spin of 40 equal substeps."""
    run = Run(monkeypatch, cold, 1.7, 0.1)
    second_call(monkeypatch, run, MODES, 3 * run.tides.get('planet', 'star').LNk)
    entry = run.tides.get('planet', 'star')
    entry.nmk, entry.LNk = entry.nmk[1:], entry.LNk[1:]
    monkeypatch.setattr(orbit_mod, 'planet_response', lambda *_: None)
    monkeypatch.setattr(
        'proteus.orbit.common.get_C_planet', lambda row, *_: row.update(C_int=1.05 * INERTIA)
    )
    run.config.orbit.solver.dt_max_yr = run.tides.dt_yr = 0.1
    run.interior.dt = 4.0
    row = run.row
    spin, sma = 2 * np.pi / row['axial_period'], row['semimajorax']
    momentum = INERTIA * spin
    lost, _ = orbit_mod.follow_response(row, run.config, {}, run.tides, run.interior)
    assert row['C_int'] == pytest.approx(1.05 * INERTIA, rel=1e-12)
    spin_end = 2 * np.pi / row['axial_period']
    from_spin = (momentum - row['C_int'] * spin_end) * (spin + spin_end) / 2
    to_orbit = const_G * MSTAR * MASS * (row['semimajorax'] - sma) / (2 * sma**2)
    assert lost == pytest.approx(from_spin - to_orbit, rel=5e-3)
    assert INERTIA * spin**2 / 2 * (1 - 1 / 1.05) > 50 * lost


@pytest.mark.physics_invariant
@pytest.mark.parametrize('spin,sampled_calls', [(1.5, 1), (1.7, 0)])
def test_resonance_of_a_harmonic_from_a_second_tidal_call(monkeypatch, spin, sampled_calls):
    """The last call lacks the harmonic m = 2, k = 3. When a second call within the step adds it,
    the step at the 3:2 resonance uses the loss at the present rotation, and a step far from
    the resonance keeps the Love numbers."""
    run = Run(monkeypatch, cold, spin, 0.1)
    entry = run.tides.get('planet', 'star')
    calls = second_call(monkeypatch, run, MODES, entry.LNk)
    others = np.any(MODES != (2, 2, 3), axis=1)
    entry.nmk, entry.LNk = MODES[others], entry.LNk[others]
    run.plan(4.0)
    assert calls == [40]
    assert run.response.call_count == sampled_calls


@pytest.mark.physics_invariant
def test_step_within_the_first_year_keeps_the_heat_of_the_call(monkeypatch):
    """The orbit does not advance before 1 yr, so it cannot give the heat of such a step."""
    run = Run(monkeypatch, cold, 1.5001, 0.1)
    run.row['Time'] = run.clock = 0.0
    call = run.interior.tides.copy()
    np.testing.assert_array_equal(run.plan(1.0), call)
    run.response.assert_not_called()
    assert np.all(run.plan(1e5) != call)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('loss,spin', [(cold, 1.7), (ocean, 1.5), (ocean, 1.5 - 2.4e-9)])
def test_spider_that_starts_a_year_behind_keeps_the_heat_of_the_call(monkeypatch, loss, spin):
    """The first 2 steps are 1 yr long, and SPIDER starts 1 yr behind the model time. The orbit
    has booked no heat for that year, but the second step of SPIDER must not go without heat.
    A day length rounded to 9 digits starts beside a resonance and needs the response at once."""
    run = Run(monkeypatch, loss, spin, 0.1, 'spider')
    run.row['Time'], run.clock = 1.0, 0.0
    call = run.interior.tides.copy()
    np.testing.assert_array_equal(run.plan(1.0), call)
    run.row['tidal_heat_owed'] = 0.5 * tidal_power(call, LAYERS) * secs_per_year
    np.testing.assert_allclose(run.plan(1.0), 0.5 * call, rtol=1e-12)


@pytest.mark.physics_invariant
def test_retry_starts_from_the_profile_of_the_call(monkeypatch, tmp_path):
    """A failed attempt leaves no trace in the heat of the next, shorter attempt, and SPIDER
    reads the heat of its own attempt from the file."""
    first, second = (Run(monkeypatch, ocean, 1.45, 0.1, 'spider') for _ in range(2))
    call = first.interior.tides.copy()
    del first.interior.write_tides
    first.dirs = {'output': str(tmp_path)}
    (tmp_path / 'data').mkdir()
    long = first.plan(1e3)
    for heat, dt in ((long, 1e3), (second.plan(100.0), 100.0)):
        np.testing.assert_array_equal(first.plan(dt), heat)
        file = np.loadtxt(tmp_path / 'data' / 'tides_recent.dat')
        np.testing.assert_allclose(file[:, 1], heat, rtol=1e-7)
    assert tidal_power(long, LAYERS) < 0.9 * tidal_power(first.interior.tides, LAYERS)
    assert second.response.call_count == 2  # shared by both runs, 1 call each
    # An attempt that keeps the Love numbers leaves no table for the orbit step after it
    np.testing.assert_allclose(first.plan(1e-2), call, rtol=1e-2)
    assert first.tides.response is None
    np.testing.assert_array_equal(first.plan(1e3), long)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('failure', ['status', 'stiff', 'tables'])
def test_each_attempt_of_aragog_takes_the_heat_of_its_own_interval(monkeypatch, failure):
    """Aragog shortens a failed step by itself. Each attempt then takes the energy that the
    orbit loses in the shorter interval, and a second solve of the call the energy of the
    full one again."""
    entropy_solver = pytest.importorskip('aragog.solver.entropy_solver')
    from proteus.interior_energetics.aragog import AragogRunner

    run, other = (Run(monkeypatch, ocean, 1.5, 0.1) for _ in range(2))
    start, attempts = run.row['Time'], []
    controls = SimpleNamespace(start_time=start, end_time=start + 1e3, rtol=1e-6, max_steps=9)
    outputs = [SimpleNamespace(status=-1, T_core=4e3, dt_actual=0.0) for _ in range(5)]
    outputs[-1].status = 0
    if failure == 'stiff':
        for output in outputs:
            output.cvode_flag, output.cvode_flag_name = -1, 'TOO_MUCH_WORK'

    source = run.interior.tides  # Aragog holds this array and does not read it again

    def solve():
        attempts.append((controls.end_time - start, source.copy()))
        if failure == 'tables' and len(attempts) < 5:
            raise entropy_solver.AcceptedStateRangeError('outside the tables')

    solver = SimpleNamespace(
        parameters=SimpleNamespace(solver=controls),
        _max_steps=9,
        _S0=np.zeros(3),
        _last_compression_J=0.0,
        reset=lambda: None,
        solve=solve,
        get_state=lambda: outputs[len(attempts) - 1],
        set_initial_dSdr_cmb=lambda _: None,
    )
    monkeypatch.setattr(AragogRunner, '_refresh_entropy_eos', lambda *_: None)
    runner = AragogRunner.__new__(AragogRunner)
    runner.aragog_solver, runner._config, runner._dirs = solver, run.config, run.dirs
    run.config.planet = SimpleNamespace(mass_tot=1.0)
    run.config.interior_energetics.aragog = SimpleNamespace(core_bc='quasi_steady')
    run.interior.tidal_start_yr = start
    runner._solve_with_retry(run.row, run.interior)
    intervals = [dt for dt, _ in attempts]
    assert (
        intervals[0] == pytest.approx(1e3, abs=1e-9)
        and intervals[-1] <= 500
        and len(intervals) == 5
    )
    controls.end_time = start + 1e3
    done, solver.get_state = len(attempts), lambda: outputs[-1]
    runner._solve_with_retry(run.row, run.interior)
    assert attempts[done][0] == pytest.approx(1e3, abs=1e-9)
    for dt, heat in attempts:
        np.testing.assert_array_equal(heat, other.plan(dt))
    assert tidal_power(attempts[4][1], LAYERS) > 1.1 * tidal_power(attempts[0][1], LAYERS)


@pytest.mark.physics_invariant
def test_heat_owed_to_the_orbit_waits_and_never_cools_the_mantle(monkeypatch):
    """An interior that took too much heat gets none until the orbit has lost as much."""
    run = Run(monkeypatch, cold, 1.7, 0.1)
    per_step = tidal_power(run.interior.tides, LAYERS) * 4 * secs_per_year
    run.row['tidal_heat_owed'] = -2.5 * per_step
    powers = [run.step(4.0)[0] for _ in range(4)]
    assert powers[:2] == [0.0, 0.0]
    # The power of the call changes by less than 2 % over the 4 steps
    np.testing.assert_allclose(
        np.array(powers[2:]) * 4 * secs_per_year / per_step, [0.5, 1.0], atol=0.02
    )
    assert abs(run.row['tidal_heat_owed']) < 1e-9 * per_step


@pytest.mark.physics_invariant
def test_heat_owed_to_a_planet_without_tides_spreads_evenly(monkeypatch):
    """A planet that is back in a circular lock has no tidal heat and no profile. The heat still
    owed then goes to all layers with the same power per unit mass."""
    run = Run(monkeypatch, ocean, 1.0, 0.0)
    run.interior.tides = np.zeros(3)
    keep_call_heat(run.config, run.tides, run.interior)
    assert (run.plan(1e3) < 1e-30).all()
    run.row['tidal_heat_owed'] = 1e20
    heat = run.plan(1e3)
    assert np.dot(heat, LAYERS) * 1e3 * secs_per_year == pytest.approx(1e20, rel=1e-12)
    np.testing.assert_allclose(heat, heat[0], rtol=1e-14)
    run.step(1e3)
    assert abs(run.row['tidal_heat_owed']) < 1e8


@pytest.mark.physics_invariant
@pytest.mark.filterwarnings('ignore:divide by zero')
@pytest.mark.parametrize(
    'layer,owed,mass',
    [
        (-0.1, 0, 1),
        (-0.1, 1e24, 1),
        (np.nan, 0, 1),
        (1, np.nan, 1),
        (1, np.inf, 1),
        (0, 1e24, 0),
    ],
)
def test_heat_that_is_negative_or_not_finite_stops_the_run(
    monkeypatch, tmp_path, layer, owed, mass
):
    """A layer that would lose heat to the tide, or take an unlimited amount, stops the run
    before the interior can read it, also when the total power is positive."""
    run = Run(monkeypatch, cold, 1.7, 0.1)
    del run.interior.write_tides
    run.dirs = {'output': str(tmp_path)}
    run.tides.call_heat *= [layer, 1, 1] if mass else 0
    run.tides.heated_mass *= mass
    run.row['tidal_heat_owed'] = owed
    with pytest.raises(ValueError, match='Tidal heating'):
        run.plan(4.0)
    assert not list(tmp_path.iterdir())


@pytest.mark.physics_invariant
def test_attempt_without_a_length_keeps_the_heat_of_the_call(monkeypatch):
    """At the age of the Sun, half of the shortest step of the clock has no length. Heat that
    is still owed then waits: it cannot enter the mantle in no time."""
    run = Run(monkeypatch, cold, 1.7, 0.1)
    run.row['Time'] = run.clock = 4.5e9
    run.row['tidal_heat_owed'] = 1e22
    call = run.interior.tides.copy()
    assert run.plan(0.0).tobytes() == call.tobytes()
    assert tidal_power(run.plan(1.0), LAYERS) > tidal_power(call, LAYERS)


@pytest.mark.parametrize('module', ['aragog', 'spider'])
@pytest.mark.parametrize('kind', [RuntimeError, ValueError])
def test_failed_trial_of_the_orbit_is_not_a_failed_interior_solve(
    monkeypatch, tmp_path, module, kind
):
    """The interior solvers count a RuntimeError as their own failure and go on. An error of the
    orbit, such as an eccentricity outside the Hansen table (a ValueError), stops the run with
    the status of the orbit instead."""
    run = Run(monkeypatch, ocean, 1.5, 0.1, module)
    run.dirs = {'output': str(tmp_path)}
    run.response.side_effect = kind('no response')
    with pytest.raises(ArithmeticError, match='orbit') as error:
        run.plan(300.0)
    assert not isinstance(error.value, RuntimeError)
    assert 'no response' in str(error.value.__cause__)
    assert (tmp_path / 'status').read_text().splitlines()[0] == '26'
    run.interior.write_tides.assert_not_called()


@pytest.mark.physics_invariant
@pytest.mark.parametrize('spin,dt', [(1.5, 300.0), (1.7, 4.0)], ids=['resonance', 'kept'])
def test_orbit_step_after_an_impact_takes_the_response_of_the_molten_mantle(
    monkeypatch, spin, dt
):
    """A giant impact melts the mantle between the interior step and the orbit step. The orbit
    then loses the energy of the new mantle, and the heat owed is the difference from the heat
    that the old mantle took. This holds also where a step without an impact keeps the Love
    numbers of the last call."""
    run, molten, solid = (Run(monkeypatch, ocean, spin, 0.1) for _ in range(3))
    after = sampled(lambda sigma: 0.3 * ocean(sigma))
    monkeypatch.setattr(
        orbit_mod,
        'planet_response',
        lambda _row, _dirs, interior, *_: after if interior.impact_reset else run.loss,
    )
    molten.interior.impact_reset = True
    run.interior.write_tides.side_effect = lambda *_: setattr(
        run.interior, 'impact_reset', True
    )
    call = tidal_power(run.interior.tides, LAYERS) * dt * secs_per_year
    (power, lost), taken = run.step(dt), run.given
    assert power == solid.step(dt)[0]
    assert lost == molten.step(dt)[1]
    assert taken + run.row['tidal_heat_owed'] == pytest.approx(lost, rel=1e-6)
    assert lost < 0.9 * taken
    if spin > 1.6:
        assert lost == pytest.approx(0.3 * call, rel=0.02)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('dt,error', [(5.0, 1e-3), (500.0, 0.1)])
def test_repeated_step_without_a_table_gives_the_energy_of_the_orbit(monkeypatch, dt, error):
    """When no response can be sampled, the step repeats with the Love numbers of the call. The
    interior takes the energy that the orbit loses, not the power of the call over the step."""
    run = Run(monkeypatch, ocean, 1.5, 0.1)
    run.response.return_value = None
    call = tidal_power(run.interior.tides, LAYERS)
    power, lost = run.step(dt)
    assert run.response.call_count == 2
    assert run.given + run.row['tidal_heat_owed'] == pytest.approx(lost, rel=1e-6)
    assert abs(run.row['tidal_heat_owed']) < 1e-9 * lost
    assert abs(call / power - 1) > error


@pytest.mark.physics_invariant
@pytest.mark.parametrize('dt', [1e-2, 1.0])
def test_weak_tide_heats_when_the_orbit_cannot_resolve_its_loss(monkeypatch, dt):
    """The last digit of the semi-major axis holds 4e18 J, more than this tide dissipates in a
    step. The heat of each step is the power of the tide over the step, which does not change
    here, and not the rounded change of the orbit. Without a table the step always repeats."""
    run = Run(monkeypatch, lambda sigma: 1e-6 * ocean(sigma), 1.5, 0.1)
    run.response.return_value = None
    call = tidal_power(run.interior.tides, LAYERS)
    assert call * dt * secs_per_year < 1e18
    for _ in range(3):
        assert run.step(dt)[0] == pytest.approx(call, rel=1e-6)
    assert abs(run.row['tidal_heat_owed']) < 1e-6 * run.given


@pytest.mark.physics_invariant
def test_repeat_without_an_accepted_substep_gives_no_heat(monkeypatch):
    """An orbit that does not move loses no energy, so the mantle takes none."""
    run = Run(monkeypatch, ocean, 1.5, 0.1)
    advance = orbit_mod._advance_sp1d
    signature = inspect.signature(advance)

    def stall(*args, **kwargs):
        """Keep the state in the run that has a response table."""
        if signature.bind(*args, **kwargs).arguments.get('response') is None:
            advance(*args, **kwargs)

    monkeypatch.setattr(orbit_mod, '_advance_sp1d', stall)
    power, lost = run.step(300.0)
    assert run.response.call_count == 1
    assert (power, lost, run.row['tidal_heat_owed']) == (0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Balance over many steps
# ---------------------------------------------------------------------------

SOLVED = st.sampled_from([1.0, 1.0, 1.0, 0.37, 0.05, 0.0])


@pytest.mark.physics_invariant
@pytest.mark.timeout(75)
@pytest.mark.parametrize('module', ['aragog', 'spider'])
def test_balance_closes_over_early_stops_and_failed_solves(monkeypatch, module):
    """The heat in the interior and the heat owed equal the energy that spin and orbit lost."""

    @settings(max_examples=12, deadline=None)
    @given(
        spin=st.floats(1.001, 1.7),
        steps=st.lists(st.tuples(st.floats(1, 3), SOLVED), min_size=2, max_size=5),
    )
    @example(spin=1.5, steps=[(2.5, 0.05), (2.5, 1.0), (2.5, 1.0)])
    @example(spin=1.5, steps=[(2.5, 0.0), (2.0, 1.0), (2.5, 1.0)])
    @example(spin=1.5, steps=[(2.5, 0.0), (2.5, 0.0), (2.9, 0.37), (1.0, 1.0)])
    @example(spin=1.0564695119087215, steps=[(1.0, 0.05), (1.0, 1.0)])
    def check(spin, steps):
        run = Run(monkeypatch, ocean, spin, 0.1, module)
        total = 0.0
        for log_dt, solved in steps:
            power, lost = run.step(10**log_dt, solved)
            assert power >= 0 and (run.interior.tides >= 0).all()
            total += lost
        balance = run.given + run.row['tidal_heat_owed']
        # Each solver step rounds the orbital energy by at most half its last digit
        round_off = run.solver_steps * np.finfo(float).eps / 2 * abs(run.energy())
        assert balance == pytest.approx(total, abs=1e-6 * total + round_off)
        assert round_off < 5e-3 * total

    check()


@pytest.mark.physics_invariant
def test_kept_step_books_the_heat_of_the_orbit_at_any_lag(monkeypatch):
    """SPIDER starts up to 8 yr behind the model time, with or without the heat of that lag
    still owed. The planned power spreads the heat of the orbit and the heat owed over the
    longer of the step and the lag. The heat given and the heat owed change by the energy that
    spin and orbit lose, to the rounding of the clocks and of the orbit."""

    @settings(max_examples=60, deadline=None)
    @given(
        age=st.sampled_from([9.0, 1e3, 4.5e9]),
        lag=st.floats(0, 8),
        dt=st.floats(1e-3, 8),
        solved=st.sampled_from([1.0, 0.3, 0.0]),
        paid=st.booleans(),
    )
    @example(age=1e3, lag=3e-5, dt=4.0, solved=1.0, paid=True)
    @example(age=1e3, lag=3e-5, dt=4.0, solved=1.0, paid=False)
    @example(age=1e3, lag=3.0, dt=4.0, solved=1.0, paid=True)
    @example(age=9.0, lag=0.0, dt=1e-8, solved=0.0, paid=True)
    @example(age=4.5e9, lag=0.0, dt=2e-6, solved=0.0, paid=True)
    def check(age, lag, dt, solved, paid):
        run = Run(monkeypatch, cold, 1.7, 0.1, 'spider')
        call = tidal_power(run.interior.tides, LAYERS) * secs_per_year
        run.row['Time'], run.clock = age, age - lag
        lag, clock_J = age - run.clock, call * 8 * np.spacing(age)
        owed = run.row['tidal_heat_owed'] = 0.0 if paid else call * lag
        heat = max(call * max(dt - lag, 0) + owed, 0) / max(dt, lag)
        if paid and dt <= lag:  # no heat to plan from
            heat = call
        power, lost = run.step(dt, solved)
        # The power of the call changes by less than 0.5 % in 8 yr
        assert power * secs_per_year == pytest.approx(heat, rel=5e-3, abs=clock_J / dt)
        run.response.assert_not_called()
        booked = run.given + run.row['tidal_heat_owed'] - owed
        # A failed solve has no end time, so its balance has no rounding of the clock
        rounding = run.round_off() + (clock_J if solved else 1e-15 * owed)
        assert booked == pytest.approx(lost, rel=1e-6, abs=rounding)

    check()


@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['aragog', 'spider'])
def test_next_step_pays_for_a_failed_solve(monkeypatch, module):
    """After a skipped solve the orbit has moved on alone. The next solve takes the heat of
    both steps: SPIDER over the longer interval from its own time, Aragog as a higher power."""
    run = Run(monkeypatch, cold, 1.7, 0.1, module)
    call = tidal_power(run.interior.tides, LAYERS)
    _, lost = run.step(4.0, solved=0.0)
    owed = run.row['tidal_heat_owed']
    assert owed == pytest.approx(lost, rel=1e-6, abs=run.round_off())
    power, _ = run.step(8.0)
    assert power == pytest.approx(call * (1.0 if module == 'spider' else 1.5), rel=5e-3)
    assert abs(run.row['tidal_heat_owed']) < 1e-9 * call * 8 * secs_per_year


@pytest.mark.physics_invariant
def test_spider_far_behind_takes_the_heat_at_the_rate_of_the_orbit(monkeypatch):
    """SPIDER lags 4 yr after a failed solve. A step of 1 yr covers a quarter of that interval
    and takes a quarter of the heat owed, not all of it at 5 times the power. The step that
    reaches the model time pays the rest at the same power. The tolerance of 1 % covers the
    power that the planet loses as it spins down."""
    run = Run(monkeypatch, cold, 1.7, 0.1, 'spider')
    call = tidal_power(run.interior.tides, LAYERS)
    run.step(4.0, solved=0.0)
    for dt in (1.0, 3.9):
        assert run.step(dt)[0] == pytest.approx(call, rel=1e-2)
        owed = call * (run.row['Time'] - run.clock) * secs_per_year
        assert run.row['tidal_heat_owed'] == pytest.approx(owed, rel=1e-2)
    assert run.step(4.1)[0] == pytest.approx(call, rel=1e-2)
    assert abs(run.row['tidal_heat_owed']) < 1e-9 * call * 4 * secs_per_year


# ---------------------------------------------------------------------------
# Connections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'change,planned',
    [
        ({}, True),
        ({'star_planet_model': 'sp0d'}, False),
        ({'module': 'lovepy'}, False),
        ({'interior': 'dummy'}, False),
        ({'interior': 'boundary'}, False),
        ({'interior': 'spider'}, True),
        ({'heat_tidal': False}, False),
    ],
)
@pytest.mark.physics_invariant
def test_only_an_interior_that_takes_the_heat_plans_it(change, planned):
    """The other models keep the heat of the call and owe nothing."""
    config = orbit_config()
    config.interior_energetics = SimpleNamespace(
        module=change.get('interior', 'aragog'), heat_tidal=change.get('heat_tidal', True)
    )
    for key in ('star_planet_model', 'module'):
        setattr(config.orbit, key, change.get(key, getattr(config.orbit, key)))
    interior, tides = Interior_t(4), kept_modes()
    tides.response = 'table of the last step'
    interior.tides, interior.radius = SHAPE.copy(), EDGES
    interior.density = LAYERS / (4 / 3 * np.pi * np.diff(EDGES**3))
    keep_call_heat(config, tides, interior)
    assert (interior.tides_o is tides) == planned
    if planned:
        assert tides.response is None
        np.testing.assert_array_equal(tides.call_heat, SHAPE)
        np.testing.assert_allclose(tides.heated_mass, LAYERS, rtol=1e-12)
        assert tides.call_heat is not interior.tides
    else:
        assert tides.call_heat is None


def test_tidal_call_keeps_its_profile_for_the_next_step(monkeypatch):
    """The stored profile is that of the finished call, not the zeros at its start."""
    pytest.importorskip('juliacall')

    def run_obliqua(hf_row, dirs, interior, *_):
        interior.tides[:] = SHAPE
        return 0.1

    monkeypatch.setattr('proteus.orbit.obliqua.run_obliqua', run_obliqua)
    config = orbit_config()
    config.orbit.planet_satellite_model, config.orbit.obliqua.n = None, [2]
    config.interior_energetics.heat_tidal = True
    interior, tides, row = Interior_t(4), kept_modes(), {}
    _update_tides(row, config, {}, tides, interior)
    assert row['Imk2'] == pytest.approx(0.1, rel=1e-12)
    assert interior.tides_o is tides
    np.testing.assert_array_equal(tides.call_heat, SHAPE)


@pytest.mark.physics_invariant
def test_restart_without_a_snapshot_books_the_heat_of_the_first_step(monkeypatch):
    """The first interior step then takes a stored profile, here with twice the heat of the
    present response. The excess is owed back, also when the orbit keeps the Love numbers."""
    pytest.importorskip('juliacall')
    run = Run(monkeypatch, cold, 1.7, 0.1)
    present, config = run.tides.call_heat, run.config

    def run_obliqua(hf_row, dirs, interior, tides, *_):
        interior.tides[:] = present
        tides.interactions[:] = run.tides.interactions
        return 0.1

    monkeypatch.setattr('proteus.orbit.obliqua.run_obliqua', run_obliqua)
    config.orbit.planet_satellite_model, config.orbit.obliqua.n = None, [2]
    config.orbit.satellite = SimpleNamespace(include_satellite=False)
    stop = SimpleNamespace(disint=SimpleNamespace(offset_spin=0, offset_roche=0))
    config.params = SimpleNamespace(stop=stop)
    row = run.row
    row.update(dict.fromkeys(('M_sat', 'semimajorax_sat', 'plan_sat_am'), 0.0))
    row.update(R_obs=6.4e6, R_xuv=6.4e6, Time=row['Time'] + 4.0)
    run.interior.tides, run.interior.tides_o = 2 * present, None
    run.interior.dt = run.interior.tidal_dt_yr = 4.0
    call = tidal_power(present, LAYERS) * 4 * secs_per_year
    row['step_dE_Q_tidal_J'] = 2 * call
    before = run.state()
    # Many short substeps would each round the orbit that the test compares with
    tides = Tides_t(needs_response=True, dt_yr=100.0)
    run_orbit(row, config, {}, tides, run.interior)
    run.response.assert_not_called()
    lost = run.lost_since(before)
    assert lost == pytest.approx(call, rel=5e-3)
    balance = 2 * call + row['tidal_heat_owed']
    assert balance == pytest.approx(lost, rel=1e-6, abs=run.round_off())
    np.testing.assert_array_equal(run.interior.tides, present)


@pytest.mark.physics_invariant
@pytest.mark.usefixtures('snapshot_hansen_limits')
def test_restart_during_repeated_steps_is_exact(monkeypatch, tmp_path):
    """The orbit snapshot holds each profile behind the response table, so the first step after
    a restart plans the same heat and ends at the same orbit to the last bit."""
    run = Run(monkeypatch, ocean, 1.5, 0.1)
    monkeypatch.setattr('proteus.orbit.common.get_C_planet', get_C_planet)
    run.config.orbit.perturber, run.config.orbit.planet_satellite_model = 'star', None
    run.tides.get('planet', 'star').sigma = MOTION * np.arange(len(MODES))
    run.row.update(core_density=1.1e4, tidal_heat_owed=3e24)
    for i, key in enumerate(PROFILES):
        setattr(run.interior, key, (i + 1) * SHAPE)
    run.interior.density, run.interior.mass = 4e3 * SHAPE, LAYERS.copy()
    run.interior.radius = EDGES
    get_C_planet(run.row, run.config, run.interior)
    keep_call_heat(run.config, run.tides, run.interior)
    saved = {key: getattr(run.interior, key).copy() for key in PROFILES}

    def response(row, dirs, interior, *_):
        """Loss that depends on each profile that the table needs, with the same weight."""
        scale = np.mean([np.mean(getattr(interior, key) / saved[key]) for key in PROFILES])
        return sampled(lambda sigma: ocean(sigma) * scale)

    monkeypatch.setattr(orbit_mod, 'planet_response', response)
    save_orbit(run.config.orbit, tmp_path, run.row, run.tides, run.interior)
    interior, row = Interior_t(4), dict(run.row)
    interior.write_tides = Mock()
    tides = restore_orbit(run.config.orbit, tmp_path, row, interior)
    keep_call_heat(run.config, tides, interior)
    heat = run.plan(300.0)
    assert abs(tidal_power(heat, LAYERS) / tidal_power(tides.call_heat, LAYERS) - 1) > 0.05
    interior.tidal_start_yr = row['Time']
    plan_heat(300.0, row, run.config, {'output': ''}, interior)
    assert interior.tides.tobytes() == heat.tobytes()
    for state, tide, planet in ((run.row, run.tides, run.interior), (row, tides, interior)):
        planet.dt = planet.tidal_dt_yr = 300.0
        state['Q_tidal_W'] = tidal_power(planet.tides, LAYERS)
        orbit_mod.evolve_orbit_star(state, run.config, {}, tide, planet)
    assert run.row == row
    assert row['tidal_heat_owed'] != 0
    # The heat would show an error in any one of the profiles
    for key in PROFILES:
        tides.response = None
        setattr(interior, key, 1.1 * saved[key])
        plan_heat(300.0, row, run.config, {'output': ''}, interior)
        other = interior.tides.copy()
        setattr(interior, key, saved[key])
        tides.response = None
        plan_heat(300.0, row, run.config, {'output': ''}, interior)
        assert np.all(other != interior.tides), key


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_interior_of_a_despinning_planet_takes_the_energy_lost(monkeypatch, validation_plot):
    """Heat of the interior against the energy that spin and orbit lose, over 8 steps.

    The energy comes from the state alone: C w^2 / 2 for the spin and -G M m / (2 a) for the
    orbit. A liquid planet starts at 1.5 orbital frequencies and a cold one at 1.7. In each
    run the interior stops early after 30 % and 60 % of a step and fails in 1 step. The heat
    and the heat owed equal the energy after each step to 1e-6, and the heat alone equals it
    at the end to 1 %. The power of the last call misses it by more than 10 %.
    """
    solved, planets = (1, 0.3, 1, 0, 1, 0.6, 1, 1), {}
    for name, loss, spin, dt in (('Liquid', ocean, 1.5, 300.0), ('Cold', cold, 1.7, 700.0)):
        run = Run(monkeypatch, loss, spin, 0.1)
        start, first, call, rows = run.energy(), run.row['Time'], 0.0, [(0.0,) * 4]
        for part in solved:
            power = tidal_power(run.tides.call_heat, LAYERS)
            run.step(dt, solved=part)
            call += power * run.interior.tidal_dt_yr * secs_per_year
            lost = start - run.energy()
            assert run.given + run.row['tidal_heat_owed'] == pytest.approx(lost, rel=1e-6)
            rows.append((run.row['Time'] - first, lost, run.given, call))
        time, lost, heat, call = planets[name] = np.array(rows).T
        assert heat[-1] == pytest.approx(lost[-1], rel=0.01)
        assert np.max(np.abs(call[1:] / heat[1:] - 1)) > 0.1
        # The failed solve gives no heat, and the next step gives the heat of both
        assert heat[4] == heat[3] < 0.95 * lost[4]
        assert heat[5] == pytest.approx(lost[5], rel=1e-6)

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
        for ax, (name, (time, lost, heat, call)) in zip(axes, planets.items()):
            ax.plot(time / 1e3, lost / 1e26, '-', label='energy lost')
            ax.plot(time / 1e3, heat / 1e26, 'o', label='heat taken')
            ax.plot(time / 1e3, call / 1e26, 's', fillstyle='none', label='heat of the call')
            ax.set_title(f'{name} planet')
            ax.set_xlabel('Time [kyr]')
        axes[0].set_ylabel(r'Energy [$10^{26}$ J]')
        return finish_figure(fig, axes[1])

    validation_plot(figure, 'orbit_response_heat_balance')
