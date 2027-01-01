"""Tests of the mantle pressures that follow the gas (``interior_struct/gas_pressure.py``).

Invariants: the mantle and the structure solve of one row use the same surface pressure; Aragog
reads the pressure that the solve wrote without a changed digit; the change is counted once, in
each node and cell of the mantle; a resume starts at the surface pressure of the last step.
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
from scipy.interpolate import PchipInterpolator

from proteus.config._struct import Zalmoxis
from proteus.interior_struct.gas_pressure import (
    check_gas_pressure,
    row_of_last_step,
    surface_pressure_line,
    surface_pressure_now,
)
from proteus.interior_struct.zalmoxis import _get_target_surface_pressure

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

BAR = 1.0e5  # [Pa]
R_FILE = np.array([3.5e6, 5.0e6, 6.4e6])  # radii of the structure file [m]
P_FILE = np.array([1.4e11, 7.0e10, 5.5386e9])  # mantle pressures of its solve [Pa], base first
P_SOLVE = P_FILE[-1]  # its surface pressure [Pa]
R_CELL = np.array([4.2e6, 6.39e6])  # radii of the 2 cells [m], the upper one just below the top
P_CELL = PchipInterpolator(R_FILE, P_FILE)(R_CELL)  # their pressures in the file [Pa]


def _config(gas_pressure='follow', resume=False, start_gas=0.0):
    """Settings that the module reads; ``start_gas`` is the partial pressure of H2O [bar]."""
    return SimpleNamespace(
        interior_struct=SimpleNamespace(zalmoxis=Zalmoxis(gas_pressure=gas_pressure)),
        planet=SimpleNamespace(gas_prs=SimpleNamespace(H2O=start_gas)),
        params=SimpleNamespace(resume=resume),
    )


def _solver(nodes, cells, solved=P_SOLVE, file=P_FILE):
    """A solver with the pressures ``nodes`` and ``cells`` [Pa] on a solve with the pressures
    ``file`` and the surface pressure ``solved``."""
    mesh = SimpleNamespace(eos_radius=R_FILE, eos_pressure=file, eos_surface_pressure=solved)
    return SimpleNamespace(
        parameters=SimpleNamespace(mesh=mesh),
        _P_basic_flat=np.asarray(nodes, dtype=float),
        _P_stag_flat=np.asarray(cells, dtype=float),
        _r_basic_flat=R_FILE,
        _r_stag_flat=R_CELL,
    )


def _check(now, solver, gas_pressure='follow'):
    """Check ``solver`` on a row with the surface pressure ``now`` [Pa]."""
    return check_gas_pressure(_config(gas_pressure), {'P_surf': now / BAR, 'Time': 1.0}, solver)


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
    assert surface_pressure_now(_config('last_solve', start_gas=start_gas), row) is None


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
    columns = np.column_stack([r, 1e11 - 1e4 * (r - r[0]), 5e3 + 0 * r, r / r, r / r])
    np.savetxt(file, columns, footer=surface_pressure_line(solved).rstrip(), comments='')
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


@pytest.mark.physics_invariant
@pytest.mark.parametrize('padded', [False, True], ids=['surface', 'zero_surface_row'])
def test_mantle_pressure_after_a_fall_of_100000_bar(tmp_path, padded):
    """A fall from 140000 to 40000 bar shifts nodes and cells once, down to the gas pressure."""
    from aragog.mesh.pressure_eos import UserDefinedEOS
    from aragog.parser import _MeshParameters, read_structure_file

    solved = 140_000.0 * BAR
    row = {'Time': 1.0, 'P_surf': 40_000.0}
    now = surface_pressure_now(_config(), row)
    profile = np.array([1.4e11, 7.0e10, 0.0 if padded else solved])
    file = tmp_path / 'zalmoxis_output.dat'
    columns = np.column_stack([R_FILE, profile, [5000.0, 4500.0, 4000.0], [10.0] * 3])
    np.savetxt(file, columns, footer=surface_pressure_line(solved).strip(), comments='')
    mesh = _MeshParameters(
        outer_radius=R_FILE[-1],
        inner_radius=R_FILE[0],
        number_of_nodes=len(R_FILE),
        mixing_length_profile='constant',
        core_density=1.05e4,
        eos_method=2,
        eos_file=str(file),
        gas_pressure_now=now,
    )
    read_structure_file(mesh)
    eos = UserDefinedEOS(mesh, R_FILE[:, None])
    eos.set_staggered_pressure(R_CELL[:, None])
    nodes, cells = eos.basic_pressure.ravel(), eos.staggered_pressure.ravel()
    solver = _solver(nodes, cells, solved, profile)
    check_gas_pressure(_config(), row, solver)
    assert mesh.gas_pressure_change == pytest.approx(-1.0e10, abs=1.0)
    assert min(nodes.min(), cells.min()) >= 4.0e9
    assert nodes[-1] == pytest.approx(4.0e9, abs=1.0)
    if padded:
        assert cells[-1] == pytest.approx(4.0e9, abs=1.0)
    with pytest.raises(RuntimeError, match='wrong by'):
        check_gas_pressure(_config(), row, _solver(profile, cells, solved, profile))


CHANGE = 1.0e8  # rise of the surface pressure since the solve [Pa]


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'nodes, cells',
    [
        pytest.param(0.0, 0.0, id='not_at_all'),
        pytest.param(2.0, 2.0, id='twice'),
        pytest.param(-1.0, -1.0, id='wrong_sign'),
        pytest.param(0.8, 0.8, id='gas_of_a_row_before'),
        pytest.param(1.0, 0.0, id='not_in_the_cells'),
        pytest.param(1.0, [1.0, 0.0], id='not_in_the_top_cell'),
        pytest.param([1.0, 0.0, 1.0], 1.0, id='not_in_an_inner_node'),
        pytest.param([0.0, 0.0, 1.0], 1.0, id='at_the_top_alone'),
        pytest.param([1.0, 1.0, 0.0], 1.0, id='not_at_the_top'),
        pytest.param(np.nan, 1.0, id='not_a_number'),
        pytest.param([np.inf, 1.0, 1.0], 1.0, id='infinite_base'),
        pytest.param(1.0, [np.nan, 1.0], id='cell_without_a_number'),
    ],
)
def test_a_change_that_is_not_counted_once_stops_the_run(nodes, cells):
    """Reject a wrong or nonfinite pressure in any mantle node or cell after a 1,000 bar rise."""
    now = P_SOLVE + CHANGE
    wrong = _solver(P_FILE + np.multiply(nodes, CHANGE), P_CELL + np.multiply(cells, CHANGE))
    with pytest.raises(RuntimeError, match='5.538600e.09 Pa.*5.638600e.09 Pa.*wrong by'):
        _check(now, wrong)
    assert _check(now, None, 'last_solve') is None


@pytest.mark.physics_invariant
def test_the_pressure_check_uses_the_coupling_row():
    """The same mantle passes on its own row and fails after a further 1,000 bar rise."""
    now = P_SOLVE + CHANGE
    once = _solver(P_FILE + CHANGE, P_CELL + CHANGE)
    assert _check(now, once) is None
    with pytest.raises(RuntimeError, match='wrong by'):
        _check(now + CHANGE, once)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'now, solved', [(P_SOLVE, P_SOLVE), (P_SOLVE + CHANGE, None)], ids=['no_change', 'no_line']
)
def test_a_mantle_at_the_pressures_of_the_file_is_not_refused(now, solved):
    """Without a change since the solve, or with a structure file that does not name its surface
    pressure, the mantle keeps the pressures of the file, whose outermost node can be at 0 Pa.
    With a known change this node is at the surface pressure, and 0 Pa is refused."""
    padded = P_FILE * [1.0, 1.0, 0.0]
    cells = PchipInterpolator(R_FILE, padded)(R_CELL)
    assert _check(now, _solver(padded, cells, solved, padded)) is None
    assert cells[1] + CHANGE < P_SOLVE  # the top cell lies below the gas, as the top node
    floor = np.maximum(cells + CHANGE, P_SOLVE + CHANGE)
    assert _check(P_SOLVE + CHANGE, _solver(P_FILE + CHANGE, floor, file=padded)) is None
    for wrong in ((padded + CHANGE, floor), (P_FILE + CHANGE, cells + CHANGE)):
        with pytest.raises(RuntimeError, match='wrong by'):
            _check(P_SOLVE + CHANGE, _solver(*wrong, file=padded))


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'extra', [CHANGE, -CHANGE, np.nan], ids=['more', 'less', 'not_a_number']
)
def test_a_mantle_that_keeps_old_gas_is_refused_at_the_pressure_of_the_solve(extra):
    """The gas is back at the surface pressure of the solve. A mantle, or its cells alone, that
    still holds the gas of a row before is refused, also where no change is left to add."""
    assert _check(P_SOLVE, _solver(P_FILE, P_CELL)) is None
    for nodes, cells in ((P_FILE + extra, P_CELL + extra), (P_FILE, P_CELL + extra)):
        with pytest.raises(RuntimeError, match='wrong by'):
            _check(P_SOLVE, _solver(nodes, cells))


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'top, node, refused',
    [(4.9, 0.0, False), (5.1, 0.0, True), (0.0, 0.009, False), (0.0, 0.011, True)],
    ids=['top_in', 'top_out', 'node_in', 'node_out'],
)
def test_the_check_allows_5_bar_at_the_top_and_10_mbar_in_a_node(top, node, refused):
    """The solve may miss its surface pressure by 5 bar at the last row of the file, and each node
    may miss the shifted pressure of the file by 10 mbar; each limit holds alone."""
    file = P_FILE + [0.0, 0.0, top * BAR]
    cells = PchipInterpolator(R_FILE, file)(R_CELL)
    solver = _solver(file + CHANGE + [node * BAR, 0.0, 0.0], cells + CHANGE, file=file)
    if refused:
        with pytest.raises(RuntimeError, match='wrong by'):
            _check(P_SOLVE + CHANGE, solver)
    else:
        assert _check(P_SOLVE + CHANGE, solver) is None


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None)
@given(now=st.floats(1.01325e5, 3.0e10), times=st.sampled_from([-1.0, 0.0, 2.0]))
def test_the_check_separates_one_count_from_any_other(now, times):
    """For every surface pressure from 1 atm to 300 kbar, a rise or a fall counted once passes, and
    the same change counted -1, 0 or 2 times is refused when it is above 10 mbar."""
    change = now - P_SOLVE
    lowest = (now / BAR) * BAR
    once = _solver(np.maximum(P_FILE + change, lowest), P_CELL + change)
    assert _check(now, once) is None
    assume(abs(change) > 1.1e3)
    with pytest.raises(RuntimeError, match='wrong by'):
        _check(now, _solver(P_FILE + times * change, P_CELL + times * change))


def _rows(before, last, impacts=(0.0, 0.0)):
    """Helpfile rows with these surface pressures [bar] and counts of giant impacts."""
    return pd.DataFrame({'P_surf': [1.0, before, last], 'n_impacts_applied': [0.0, *impacts]})


@pytest.mark.physics_invariant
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
def test_no_row_starts_the_solver_where_no_gas_step_is_open(config, hf_all):
    """Nothing to repeat: the solver is built on the row of the resume, so the set-up is that of
    a run without this option."""
    impacts = 0.0 if hf_all is None else float(hf_all.iloc[-1]['n_impacts_applied'])
    hf_row = {'P_surf': 5000.0, 'n_impacts_applied': impacts}
    assert row_of_last_step(config, hf_row, hf_all) is None
    assert hf_row['P_surf'] == pytest.approx(5000.0)
