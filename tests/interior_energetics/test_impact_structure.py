"""Tests for ``interior_energetics/impact_structure.py``: the structure after a giant impact.

Invariants:

- the mantle mass below a radius is the exact integral of a piecewise linear density,
- a cell keeps its share of the mantle mass and its entropy when the planet grows; the cells
  fill the mantle of the new structure, and pressure falls outward,
- the core-mantle boundary keeps its entropy; a core with its own temperature keeps that,
- a structure is accepted only at the temperature of the interior, else the run stops.

The whole impact on a toy planet is tested in tests/accretion/test_wrapper_impact_structure.py.

See also:
- docs/How-to/testing.md: Running, writing, and marking tests; coverage and CI
"""

from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('hypothesis')
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.interior_energetics import impact_structure as im  # noqa: E402
from tests.accretion.test_wrapper_impact_structure import (  # noqa: E402
    ToyRun,
    remelted,
    toy_entropy,
    toy_temperature,
    write_structure,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

CONFIG = SimpleNamespace(
    interior_energetics=SimpleNamespace(
        module='aragog', aragog=SimpleNamespace(core_bc='energy_balance')
    ),
    interior_struct=SimpleNamespace(module='zalmoxis'),
)


def linear_mass(r0, r1, rho0, rho1, r):
    """Mass [kg] from r0 to r for a density linear between (r0, rho0) and (r1, rho1)."""
    b = (rho1 - rho0) / (r1 - r0)
    a = rho0 - b * r0
    return 4.0 * np.pi * (a * (r**3 - r0**3) / 3.0 + b * (r**4 - r0**4) / 4.0)


def structure(r_core, r_int, rho_cmb, rho_top, n=150):
    """Structure table and row of a mantle with a density linear in radius."""
    r = np.linspace(r_core, r_int, n)
    rho = np.interp(r, [r_core, r_int], [rho_cmb, rho_top])
    P = np.interp(r, [r_core, r_int], [1.5e11, 1.0e7])
    T = toy_temperature(P, 3000.0)
    m_mantle = linear_mass(r_core, r_int, rho_cmb, rho_top, r_int)
    row = {'R_int': r_int, 'R_core': r_core, 'M_core': 2.0e24, 'M_int': 2.0e24 + m_mantle}
    return np.column_stack([r, P, rho, np.full(n, 10.0), T]), row


def interior(cell_mass, S=3000.0, eos=True):
    """Interior state whose Aragog cells hold the masses ``cell_mass`` [kg], from the CMB up."""
    cell_mass = np.asarray(cell_mass, dtype=float)
    volume = np.full((cell_mass.size, 1), 2.0e19)
    mesh = SimpleNamespace(staggered_effective_density=cell_mass.reshape(-1, 1) / volume)
    table = SimpleNamespace(temperature=toy_temperature) if eos else None
    return SimpleNamespace(
        _last_entropy=np.full(cell_mass.size, S),
        temp=np.full(cell_mass.size, 1234.0),
        aragog_solver=SimpleNamespace(
            entropy_eos=table, _volume_flat=volume, evaluator=SimpleNamespace(mesh=mesh)
        ),
    )


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_mass_below_is_the_exact_integral_of_a_linear_density():
    """Four levels give the closed-form integral of 4 pi r^2 rho for a density that falls
    linearly from 5600 to 4000 kg/m3; a trapezoid sum on these levels is off by 0.09 %."""
    r = np.linspace(3.5e6, 6.4e6, 4)
    rho = np.interp(r, [r[0], r[-1]], [5600.0, 4000.0])
    exact = linear_mass(r[0], r[-1], rho[0], rho[-1], r)
    below = im.mass_below(r, rho)
    np.testing.assert_allclose(below, exact, rtol=1e-12)
    trapezoid = np.trapezoid(4.0 * np.pi * r**2 * rho, r)
    assert abs(trapezoid / below[-1] - 1.0) > 8e-4
    assert below[0] == 0.0 and np.all(np.diff(below) > 0.0)


@pytest.mark.physics_invariant
@settings(max_examples=40, deadline=None)
@given(
    r_core=st.floats(1.0e6, 6.0e6),
    thickness=st.floats(1.0e5, 6.0e6),
    rho_top=st.floats(2.5e3, 6.0e3),
    contrast=st.floats(1.0, 2.5),
    masses=st.lists(st.floats(1.0e21, 1.0e23), min_size=1, max_size=60),
    S=st.floats(1500.0, 5000.0),
)
def test_carried_cells_keep_their_mass_share_and_entropy(
    r_core, thickness, rho_top, contrast, masses, S
):
    """For any mantle and any cell masses: the cells fill the new mantle from the core to the
    surface, each with its old share of the mass; T is that of the entropy at the new pressure."""
    table, row = structure(r_core, r_core + thickness, contrast * rho_top, rho_top)
    state = interior(masses, S)
    with tempfile.TemporaryDirectory() as out:
        os.makedirs(os.path.join(out, 'data'))
        write_structure(out, table)
        im.carry_to_structure({'output': out}, CONFIG, row, state)
    r = state.radius
    assert (r[0], r[-1]) == pytest.approx((row['R_core'], row['R_int']), rel=1e-12)
    assert np.all(np.diff(r) > 0.0) and np.all(np.diff(state.pres) < 0.0)
    ends = (row['R_core'], row['R_int'], contrast * rho_top, rho_top)
    enclosed = linear_mass(*ends, r) / linear_mass(*ends, row['R_int'])
    np.testing.assert_allclose(enclosed[1:], np.cumsum(masses) / np.sum(masses), atol=2e-5)
    assert np.sum(state.mass) == pytest.approx(row['M_int'] - row['M_core'], rel=1e-10)
    volume = 4.0 / 3.0 * np.pi * np.diff(r**3)
    np.testing.assert_allclose(state.density * volume, state.mass, rtol=1e-12)
    np.testing.assert_allclose(state.temp, toy_temperature(state.pres, S), rtol=1e-14)


@pytest.mark.physics_invariant
def test_constant_properties_keep_the_cell_temperature(tmp_path):
    """Without an entropy table T does not depend on pressure, so a cell keeps its T; the mesh
    still moves to the structure of the row."""
    (tmp_path / 'data').mkdir()
    table, row = structure(3.5e6, 7.0e6, 6000.0, 4100.0)
    write_structure(tmp_path, table)
    state = interior([1.0e23, 2.0e23, 3.0e23], eos=False)
    im.carry_to_structure({'output': str(tmp_path)}, CONFIG, row, state)
    np.testing.assert_array_equal(state.temp, [1234.0] * 3)
    assert state.radius[-1] == pytest.approx(7.0e6, rel=1e-12)


@pytest.mark.parametrize(
    'case, error',
    [
        ('no file', FileNotFoundError),
        ('other radius', RuntimeError),
        ('nan density', ValueError),
        ('other columns', RuntimeError),
    ],
)
def test_a_structure_file_that_does_not_fit_the_row_is_refused(tmp_path, case, error):
    """A missing or damaged structure file, or one of another planet than the row, raises and
    leaves the stored profiles as they were."""
    (tmp_path / 'data').mkdir()
    table, row = structure(3.5e6, 7.0e6, 6000.0, 4100.0)
    if case == 'other radius':
        row['R_int'] *= 1.0 + 2.0e-6
    if case == 'nan density':
        table[70, 2] = np.nan
    if case == 'other columns':
        table = table[:, :4]
    if case != 'no file':
        write_structure(tmp_path, table)
    state = interior([1.0e23, 2.0e23])
    with pytest.raises(error):
        im.carry_to_structure({'output': str(tmp_path)}, CONFIG, row, state)
    assert not hasattr(state, 'radius')
    np.testing.assert_array_equal(state.temp, [1234.0] * 2)


@pytest.mark.physics_invariant
@settings(max_examples=60, deadline=None)
@given(
    T_node=st.floats(1500.0, 9000.0),
    P_old=st.floats(2.0e10, 6.0e11),
    growth=st.floats(0.5, 3.0),
    offset=st.floats(-300.0, 300.0),
    core_bc=st.sampled_from(['energy_balance', 'quasi_steady', 'core_module']),
)
def test_the_boundary_temperature_follows_the_pressure_at_constant_entropy(
    T_node, P_old, growth, offset, core_bc
):
    """The CMB node goes to the temperature of its entropy at the new pressure, and a core
    without its own temperature moves by the same number of kelvin. A core_module core keeps its
    temperature, so the contrast at its boundary changes."""
    config = SimpleNamespace(
        interior_energetics=SimpleNamespace(aragog=SimpleNamespace(core_bc=core_bc))
    )
    eos = SimpleNamespace(temperature=toy_temperature)
    row = {'P_cmb': growth * P_old, 'T_cmb': T_node + offset, 'T_cmb_node': T_node}
    im.carry_cmb_temperature(config, row, eos, float(toy_entropy(P_old, T_node)))
    # At constant entropy the toy adiabat gives T ~ (1 + P / 30 GPa)^0.3
    expected = T_node * ((1.0 + growth * P_old / 3.0e10) / (1.0 + P_old / 3.0e10)) ** 0.3
    assert row['T_cmb_node'] == pytest.approx(expected, rel=1e-10)
    shift = 0.0 if core_bc == 'core_module' else expected - T_node
    assert row['T_cmb'] == pytest.approx(T_node + offset + shift, rel=1e-10)


@pytest.mark.physics_invariant
def test_the_misfit_is_the_mass_weighted_mean_of_the_absolute_difference(tmp_path):
    """Two cells with 3 and 1 parts of the mass, 1 % colder and 5 % hotter than the structure at
    3000 K: (3 x 0.01 + 0.05) / 4 = 0.02. The signed mean, -0.005, and the plain mean of the
    two, 0.03, fall outside."""
    (tmp_path / 'data').mkdir()
    table, _ = structure(3.5e6, 7.0e6, 6000.0, 4100.0)
    table[:, 4] = 3000.0
    write_structure(tmp_path, table)
    state = SimpleNamespace(
        radius=np.array([3.5e6, 6.0e6, 7.0e6]),
        mass=np.array([3.0, 1.0]),
        temp=3000.0 / np.array([1.01, 0.95]),
    )
    assert im.temperature_misfit(str(tmp_path), state) == pytest.approx(0.02, rel=1e-12)
    state.temp = np.array([3000.0, 3000.0])
    assert im.temperature_misfit(str(tmp_path), state) == 0.0


@pytest.mark.physics_invariant
def test_the_cell_at_the_melt_front_asks_for_no_new_solve(tmp_path):
    """1 of 79 cells of equal mass, at the jump of the temperature, is 10 % off: the misfit is
    0.10 / 79 = 0.0013, below the limit. An rms, 0.10 / sqrt(79) = 0.011, exceeds the limit, and
    more solves do not remove it. A miss of 1 % in every cell asks for a solve."""
    (tmp_path / 'data').mkdir()
    table, _ = structure(3.5e6, 7.0e6, 6000.0, 4100.0)
    table[:, 4] = 3000.0
    write_structure(tmp_path, table)
    miss = np.zeros(79)
    miss[70] = 0.10
    state = SimpleNamespace(
        radius=np.linspace(3.5e6, 7.0e6, 80), mass=np.ones(79), temp=3000.0 / (1.0 + miss)
    )
    misfit = im.temperature_misfit(str(tmp_path), state)
    assert misfit == pytest.approx(0.10 / 79, rel=1e-9)
    assert misfit < im.IMPACT_T_RTOL < 0.10 / np.sqrt(79)
    state.temp = np.full(79, 3000.0 / 1.01)
    assert im.temperature_misfit(str(tmp_path), state) > im.IMPACT_T_RTOL


@pytest.mark.parametrize(
    'energetics, struct', [('dummy', 'zalmoxis'), ('aragog', 'dummy'), ('boundary', 'zalmoxis')]
)
def test_other_modules_keep_the_structure_of_the_impact_solve(energetics, struct):
    """Only an Aragog mantle on a Zalmoxis structure is settled; any other pair returns before it
    reads a file or changes the row."""
    config = SimpleNamespace(
        interior_energetics=SimpleNamespace(module=energetics),
        interior_struct=SimpleNamespace(module=struct),
    )
    row, state = {'R_int': 7.0e6}, SimpleNamespace(temp=1.0)
    im.settle_structure_after_impact({'output': '/nonexistent'}, config, row, state)
    assert row == {'R_int': 7.0e6}
    assert vars(state) == {'temp': 1.0}


@pytest.mark.physics_invariant
@pytest.mark.parametrize('part', ['mantle', 'core', 'nan core'])
def test_a_structure_off_the_interior_temperature_stops_the_run(monkeypatch, tmp_path, part):
    """When the solves do not take up the temperature of the mantle or of the core the run stops
    with interior status 21, after the largest number of solves, instead of going on with a
    wrong radius."""
    import proteus.utils.helper as helper

    status = []
    monkeypatch.setattr(helper, 'UpdateStatusfile', lambda dirs, code: status.append(code))
    run = ToyRun(monkeypatch, tmp_path, remelted(0.3))
    if part == 'mantle':
        monkeypatch.setattr(im, 'temperature_misfit', lambda *a: 2.0 * im.IMPACT_T_RTOL)
    else:  # a core temperature that no solve reaches, or none at all
        factor = np.nan if part == 'nan core' else 1.0 + 2.0 * im.IMPACT_T_RTOL
        carry = im.carry_cmb_temperature

        def drift(config, hf_row, *args):
            carry(config, hf_row, *args)
            hf_row['T_cmb'] = T_last[0] = T_last[0] * factor

        T_last = [run.row['T_cmb']]
        monkeypatch.setattr(im, 'carry_cmb_temperature', drift)
        # A row without a usable T_cmb gives the core table the deepest mantle temperature
        table = 'proteus.interior_energetics.wrapper._structure_core_table'
        monkeypatch.setattr(table, lambda *a, **k: 5000.0)
    with pytest.raises(RuntimeError, match='does not take the temperature'):
        run.impact()
    assert status == [21]
    assert len(run.solves) == im.IMPACT_MAX_SOLVES
