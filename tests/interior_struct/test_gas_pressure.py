"""Tests of the mantle pressures that follow the gas (``interior_struct/gas_pressure.py``).

Invariants: the mantle and the structure solve of one row use the same surface pressure; Aragog
reads the pressure that the solve wrote without a changed digit; the change is counted once, at the
top and at the core-mantle boundary; a resume starts at the surface pressure of the last step.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip('hypothesis')
pytest.importorskip('zalmoxis')
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from proteus.config._struct import Zalmoxis
from proteus.interior_struct.gas_pressure import (
    TOP_TOLERANCE,
    check_gas_pressure,
    row_of_last_step,
    surface_pressure_line,
    surface_pressure_now,
)
from proteus.interior_struct.zalmoxis import _get_target_surface_pressure

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

BAR = 1.0e5  # [Pa]
P_FILE = np.array([1.4e11, 7.0e10, 5.5386e9])  # mantle pressures of a solve [Pa], base first
P_SOLVE = P_FILE[-1]  # its surface pressure [Pa]


def _config(gas_pressure='follow', resume=False, start_gas=0.0):
    """Settings that the module reads; ``start_gas`` is the partial pressure of H2O [bar]."""
    return SimpleNamespace(
        interior_struct=SimpleNamespace(zalmoxis=Zalmoxis(gas_pressure=gas_pressure)),
        planet=SimpleNamespace(gas_prs=SimpleNamespace(H2O=start_gas)),
        params=SimpleNamespace(resume=resume),
    )


def _solver(pressure, now, solved=P_SOLVE):
    """A solver with the mantle pressures ``pressure`` [Pa] at the surface pressure ``now``."""
    mesh = SimpleNamespace(gas_pressure_now=now, eos_surface_pressure=solved)
    return SimpleNamespace(
        parameters=SimpleNamespace(mesh=mesh),
        _P_basic_flat=np.asarray(pressure, dtype=float),
        structure_pressure_cmb=float(P_FILE[0]),
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'row, start_gas, expected',
    [
        ({'P_surf': 55386.28029869276}, 5000.0, 5538628029.869276),
        ({'P_surf': 0.0}, 5000.0, 5.0e8),
        ({'P_surf': np.nan}, 5000.0, 5.0e8),
        ({}, 0.0, 101325.0),
        ({'P_surf': 0.0, 'Time': 2.0e6}, 0.0, 101325.0),
    ],
    ids=['gas', 'start_gas', 'not_finite', 'start_without_gas', 'all_gas_lost'],
)
def test_the_mantle_follows_the_surface_pressure_of_a_solve_on_the_same_row(
    row, start_gas, expected
):
    """The mantle gets the surface pressure [Pa] that a structure solve on this row takes, also
    before the first outgassing and after the loss of all gas, so a solve and a mantle on the same
    row differ by 0 Pa. A mantle that takes ``P_surf`` alone would start 5 kbar too low. With
    ``last_solve``, the default, it gets none."""
    config = _config(start_gas=start_gas)
    now = surface_pressure_now(config, row)
    assert now == pytest.approx(expected, rel=1e-15)
    assert now == _get_target_surface_pressure(config, row)
    for setting in ('last_solve', Zalmoxis().gas_pressure):
        assert surface_pressure_now(_config(setting, start_gas=start_gas), row) is None


@pytest.mark.physics_invariant
def test_a_planet_without_gas_does_not_get_its_start_gas_again():
    """A planet that started with 5,000 bar and lost all gas has bare rock at 1 atm. With the start
    gas the mantle would be 5,000 bar too high. A pressure that is missing, infinite or no number
    is not replaced once the run has begun, so Aragog refuses it."""
    config = _config(start_gas=5000.0)
    lost = surface_pressure_now(config, {'P_surf': 0.0, 'Time': 1.0})
    assert lost == pytest.approx(101325.0, rel=1e-15)
    assert surface_pressure_now(config, {'P_surf': 0.0, 'Time': 0.0}) == pytest.approx(5.0e8)
    for bad in (np.nan, np.inf, -1.0):
        now = surface_pressure_now(config, {'P_surf': bad, 'Time': 1.0})
        np.testing.assert_equal(now, bad)
    assert np.isnan(surface_pressure_now(config, {'Time': 1.0}))


@pytest.mark.physics_invariant
@settings(max_examples=60, deadline=None)
@given(solved=st.floats(0.0, 1.0e12), now=st.floats(0.0, 1.0e12))
def test_aragog_reads_the_surface_pressure_of_the_solve_exactly(tmp_path_factory, solved, now):
    """The last line of the structure file gives Aragog the pressure of the solve without a
    changed digit, and the change of the gas follows from it with its sign."""
    from aragog.parser import _MeshParameters, read_structure_file

    r = np.linspace(3.48e6, 6.371e6, 5)
    file = tmp_path_factory.mktemp('structure') / 'zalmoxis_output.dat'
    np.savetxt(file, np.column_stack([r, 1e11 - 1e4 * (r - r[0]), 5e3 + 0 * r, r / r, r / r]))
    with open(file, 'a') as f:
        f.write(surface_pressure_line(solved))
    mesh = _MeshParameters(
        outer_radius=r[-1],
        inner_radius=r[0],
        number_of_nodes=5,
        mixing_length_profile='constant',
        core_density=1.05e4,
        eos_method=2,
        eos_file=str(file),
        gas_pressure_now=now,
    )
    read_structure_file(mesh)
    assert mesh.eos_surface_pressure == solved
    assert mesh.gas_pressure_change == now - solved


CHANGE = 1.0e8  # rise of the surface pressure since the solve [Pa]


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'pressure, counted_once',
    [
        (P_FILE + CHANGE, True),
        (P_FILE, False),
        (P_FILE + 2.0 * CHANGE, False),
        (P_FILE - CHANGE, False),
        (P_FILE + CHANGE - 200.0 * BAR, False),
        (P_FILE + [0.0, 0.0, CHANGE], False),
        (P_FILE + [CHANGE, CHANGE, 0.0], False),
        (P_FILE + np.nan, False),
    ],
    ids=[
        'once',
        'not_at_all',
        'twice',
        'wrong_sign',
        'solve_of_a_row_before',
        'at_the_top_alone',
        'not_at_the_top',
        'not_finite',
    ],
)
def test_a_change_that_is_not_counted_once_stops_the_run(pressure, counted_once):
    """The gas added 1,000 bar since the solve. A mantle that holds this change once passes; each
    other mantle raises an error that names both surface pressures. With ``last_solve`` the check
    does not read the solver."""
    solver = _solver(pressure, P_SOLVE + CHANGE)
    if counted_once:
        assert check_gas_pressure(_config(), solver) is None
    else:
        with pytest.raises(RuntimeError, match='5.538600e.09 Pa.*5.638600e.09 Pa') as err:
            check_gas_pressure(_config(), solver)
        assert 'core-mantle boundary' in str(err.value)
    assert check_gas_pressure(_config('last_solve'), None) is None


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'now, solved', [(P_SOLVE, P_SOLVE), (P_SOLVE + CHANGE, None)], ids=['no_change', 'no_line']
)
def test_a_mantle_at_the_pressures_of_the_file_is_not_refused(now, solved):
    """Without a change since the solve, or with a structure file that does not name its surface
    pressure, the mantle keeps the pressures of the file, whose outermost node can be at 0 Pa.
    The same pressures with a known change are refused."""
    padded = P_FILE * [1.0, 1.0, 0.0]
    assert check_gas_pressure(_config(), _solver(padded, now, solved)) is None
    with pytest.raises(RuntimeError, match='wrong by'):
        check_gas_pressure(_config(), _solver(padded, P_SOLVE + CHANGE))


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None)
@given(now=st.floats(1.01325e5, 3.0e10), times=st.sampled_from([-1.0, 0.0, 2.0]))
def test_the_check_separates_one_count_from_any_other(now, times):
    """For every surface pressure from 1 atm to 300 kbar, a rise or a fall counted once passes, and
    the same change counted -1, 0 or 2 times is refused when it is above the tolerance."""
    change = now - P_SOLVE
    assert check_gas_pressure(_config(), _solver(P_FILE + change, now)) is None
    assume(abs(change) > 1.01 * TOP_TOLERANCE)
    with pytest.raises(RuntimeError, match='wrong by'):
        check_gas_pressure(_config(), _solver(P_FILE + times * change, now))


def _rows(before, last, impacts=(0.0, 0.0)):
    """Helpfile rows with these surface pressures [bar] and counts of giant impacts."""
    return pd.DataFrame({'P_surf': [1.0, before, last], 'n_impacts_applied': [0.0, *impacts]})


def test_a_resume_starts_at_the_surface_pressure_of_the_last_step():
    """The interior step of the last row used the gas of the row before (4,000 bar, not the
    5,000 bar of its own outgassing), so the solver of a resume starts there; all other values of
    the row stay, and the row itself does not change. A row before without gas at time 0 stands
    for the start gas, and a later one for bare rock at 1 atm."""
    hf_all = _rows(4000.0, 5000.0)
    hf_row = {**hf_all.iloc[-1].to_dict(), 'R_int': 6.4e6}
    given_row = dict(hf_row)
    start = row_of_last_step(_config(resume=True), hf_row, hf_all)
    assert start == {**given_row, 'P_surf': pytest.approx(4000.0, rel=1e-15)}
    assert hf_row == given_row

    config = _config(resume=True, start_gas=3000.0)
    for time, bar in ((0.0, 3000.0), (1.0, 1.01325)):
        hf_all = _rows(0.0, 5000.0).assign(Time=[0.0, time, 2.0])
        start = row_of_last_step(config, hf_all.iloc[-1].to_dict(), hf_all)
        assert surface_pressure_now(config, start) == pytest.approx(bar * BAR, rel=1e-14)


@pytest.mark.parametrize(
    'config, hf_all',
    [
        (_config('last_solve', resume=True), _rows(4000.0, 5000.0)),
        (_config(resume=False), _rows(4000.0, 5000.0)),
        (_config(resume=True), None),
        (_config(resume=True), _rows(4000.0, 5000.0).iloc[-1:]),
        (_config(resume=True), _rows(4000.0, 5000.0, impacts=(0.0, 1.0))),
    ],
    ids=['last_solve', 'new_run', 'no_table', 'first_row', 'impact_in_the_last_row'],
)
def test_the_row_itself_starts_the_solver_where_no_gas_step_is_open(config, hf_all):
    """Nothing to repeat: the solver is built on the row of the resume, the same object, so the
    set-up is that of a run without this option."""
    impacts = 0.0 if hf_all is None else float(hf_all.iloc[-1]['n_impacts_applied'])
    hf_row = {'P_surf': 5000.0, 'n_impacts_applied': impacts}
    assert row_of_last_step(config, hf_row, hf_all) is hf_row
    assert hf_row['P_surf'] == pytest.approx(5000.0)
