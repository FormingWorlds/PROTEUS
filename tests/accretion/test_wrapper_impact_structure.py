"""Tests for the structure that ``apply_impact`` leaves behind (``accretion/wrapper.py``).

The impact, the re-solve and the structure update of the same iteration run for real on a toy
planet: a hydrostatic mantle with a closed-form density and adiabat replaces Zalmoxis, a solver
that places cells of equal mass on the structure file replaces Aragog, and the re-melt is reduced
to the state it leaves on this solver (entropy per cell on the mesh from before the impact).
Invariants:

- the structure has the temperature of the re-melted cells at their share of the mantle mass, and
  its core that of the core-mantle boundary at the new pressure,
- radius and pressure agree with the planet solved directly on the re-melted entropy,
- the row and the profiles hold one state, on the structure of the row,
- the update after an impact compares with the state after the impact, and is accepted; a failed
  solve is repeated at the next time, also after a resume.

See also:
- docs/How-to/testing.md: Running, writing, and marking tests; coverage and CI
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from proteus.accretion.wrapper import apply_impact
from proteus.interior_energetics.adiabat import mesh_path
from proteus.interior_energetics.aragog import AragogRunner
from proteus.interior_energetics.wrapper import update_structure_from_interior
from proteus.utils import helper
from proteus.utils.constants import M_earth, const_G
from tests.accretion.test_wrapper import _impact_event, _impact_handler

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

CORE_FRAC = 0.325
RHO_CORE = 1.2e4  # [kg m-3] at 5000 K
S_MOLTEN = 3300.0  # entropy of the molten adiabat [J kg-1 K-1]
S_COOL = 2700.0  # entropy of the mantle before the impact
N_CELL = 40


def toy_temperature(P, S):
    """Temperature [K] of the toy silicate at pressure P [Pa] and entropy S [J kg-1 K-1]."""
    return 2500.0 * (1.0 + np.asarray(P) / 3.0e10) ** 0.3 * np.exp((S - 3000.0) / 1500.0)


def toy_entropy(P, T):
    """Entropy [J kg-1 K-1] of the toy silicate, the inverse of :func:`toy_temperature`."""
    return 3000.0 + 1500.0 * np.log(T / toy_temperature(P, 3000.0))


def toy_density(P, T):
    """Density [kg m-3] of the toy silicate, with a thermal expansivity of 5e-5 K-1."""
    return 4100.0 * (1.0 + P / 1.2e11) ** 0.45 * (1.0 - 5.0e-5 * (T - 3000.0))


def toy_core_table(T_cmb, P_cmb):
    """Core temperature table (P [Pa], T [K]) through ``T_cmb`` at ``P_cmb``, T linear in P."""
    return np.array([1.0, 3.0]) * P_cmb, np.array([1.0, 1.8]) * T_cmb


def toy_planet(mass, temperature, T_core=None):
    """Hydrostatic toy planet of ``mass`` [kg]; ``temperature(share, r, P)`` gives T [K].

    Integrated on the mantle mass, so it shares no grid with the code under test. The core
    expands by 2e-5 K-1 at ``T_core(P_cmb)`` [K], by default the mantle temperature there.
    """
    m_core = CORE_FRAC * mass
    share = np.linspace(0.0, 1.0, 400)
    m = m_core + share * (mass - m_core)
    rho = np.full(share.size, 5.0e3)
    T_top = 5000.0
    for _ in range(80):
        rho_core = RHO_CORE * (1.0 - 2.0e-5 * (T_top - 5000.0))
        r_core = np.cbrt(3.0 * m_core / (4.0 * np.pi * rho_core))
        shells = np.diff(m) * 0.5 * (1.0 / rho[1:] + 1.0 / rho[:-1]) * 3.0 / (4.0 * np.pi)
        r = np.cbrt(r_core**3 + np.concatenate(([0.0], np.cumsum(shells))))
        weight = const_G * m / (4.0 * np.pi * r**4)
        dP = np.diff(m) * 0.5 * (weight[1:] + weight[:-1])
        P = 1.0e7 + np.concatenate((np.cumsum(dP[::-1])[::-1], [0.0]))
        T = temperature(share, r, P)
        T_top = T[0] if T_core is None else T_core(P[0])
        rho = 0.5 * (rho + toy_density(P, T))
    row = {
        'R_int': r[-1],
        'R_core': r_core,
        'M_int': mass,
        'M_int_target': mass,
        'M_core': m_core,
        'P_cmb': P[0],
        'gravity': const_G * mass / r[-1] ** 2,
    }
    return row, np.column_stack([r, P, rho, const_G * m / r**2, T])


def on_entropy(S_cell):
    """T(share, r, P) of a mantle whose cells of equal mass hold the entropies ``S_cell``."""
    edges = np.linspace(0.0, 1.0, len(S_cell) + 1)
    middle = 0.5 * (edges[1:] + edges[:-1])
    return lambda share, r, P: toy_temperature(P, np.interp(share, middle, S_cell))


def write_structure(outdir, table):
    """Write a structure table as the Zalmoxis output file of the run."""
    np.savetxt(mesh_path(outdir), table, fmt='%.17e')


def toy_solver(table, S):
    """Stand-in for the Aragog solver: a structure table and one entropy per cell."""
    return SimpleNamespace(
        parameters=SimpleNamespace(), table=table, _S0=np.asarray(S, dtype=float)
    )


def toy_state(solver, hf_row=None):
    """State of the toy solver: cells of equal mass on the levels of its structure table."""
    r, P, rho = solver.table[:, :3].T
    m = np.linspace(0.0, 1.0, r.size)  # the toy levels are equal steps of the mantle mass
    edges = np.interp(np.linspace(0.0, 1.0, N_CELL + 1), m, r)
    middle = 0.5 * (edges[1:] + edges[:-1])
    pres, density = np.interp(middle, r, P), np.interp(middle, r, rho)
    phi = np.clip((solver._S0 - 2600.0 - 200.0 * pres / 1.5e11) / 400.0, 0.0, 1.0)
    return SimpleNamespace(
        r_basic=edges,
        P_stag=pres,
        T_stag=toy_temperature(pres, solver._S0),
        phi_stag=phi,
        visc_stag=10.0 ** (21.0 - 20.0 * phi),
        rho_stag=density,
        mass_stag=4.0 / 3.0 * np.pi * np.diff(edges**3) * density,
        T_cmb=float(toy_temperature(P[0], solver._S0[0])),
    )


def toy_columns(out, hf_row, **kwargs):
    """Melt-state columns of a toy state."""
    phi = float(np.average(out.phi_stag, weights=out.mass_stag))
    columns = dict.fromkeys(('Phi_global', 'Phi_global_vol'), phi)
    columns |= dict.fromkeys(('T_magma', 'T_pot'), float(out.T_stag[-1]))
    return columns | {'T_cmb': out.T_cmb, 'T_cmb_node': out.T_cmb, 'RF_depth': 1.0 - phi}


class ToyRun:
    """Handler of a cooled planet of 1 Earth mass that an impactor of 0.5 Earth masses strikes."""

    def __init__(self, monkeypatch, tmp_path, S_after, first_solve='adiabat', **zalmoxis):
        import proteus.interior_energetics.wrapper as wrapper
        import proteus.interior_struct.zalmoxis as zal

        (tmp_path / 'data').mkdir()
        self.out = str(tmp_path)
        self.dirs = {'output': self.out}
        self.S_after = np.asarray(S_after, dtype=float)
        self.first_solve = first_solve
        self.solves = []  # R_int [m] of each solve on the interior temperature
        self.fail = False
        self.overshoot = 0.0  # distance [m] of the last file level above R_int
        self.volatiles = 0.0  # mass [kg] that the solves on the interior add to the planet
        self.handler = handler = _impact_handler(mass_tot=1.0)
        config = handler.config
        config.interior_energetics.module = 'aragog'
        config.interior_energetics.num_levels = N_CELL + 1
        config.interior_energetics.surface_bc_mode = 'flux'
        config.interior_energetics.aragog = SimpleNamespace(core_bc='energy_balance')
        config.interior_struct.core_frac = CORE_FRAC
        settings = dict(
            update_interval=1.0e9,
            update_min_interval=0.0,
            update_dphi_abs=0.05,
            update_dtmagma_frac=0.05,
            update_stale_ceiling=0.0,
            update_dw_comp_abs=0.05,
            mesh_convergence_interval=10.0,
            mesh_max_shift=0.05,
            dry_mantle=True,
        )
        config.interior_struct.zalmoxis = SimpleNamespace(**(settings | zalmoxis))
        handler.directories = self.dirs

        row, table = toy_planet(M_earth, on_entropy([S_COOL] * 2))
        write_structure(self.out, table)
        self.row = handler.hf_row
        self.row.update(
            row,
            Time=6000.0,
            M_mantle=row['M_int'] - row['M_core'],
            boundary_layer_thickness=0.01,
        )
        handler.interior_o = self.interior = SimpleNamespace(
            structure_stale=False,
            structure_core_table=None,
            zalmoxis_fail_count=0,
            write_structure_stale=lambda *a: None,
            impact_reset=False,
        )
        self.set_state(table, [S_COOL] * N_CELL)
        self.row.update(toy_columns(toy_state(self.interior.aragog_solver), self.row))
        self.row.update(
            struct_ref_time=5000.0,
            struct_ref_T_magma=self.row['T_magma'],
            struct_ref_Phi=self.row['Phi_global'],
        )

        def core_table(config, interior_o, row, t_anchor=None, t_fallback=None):
            return toy_core_table(row['T_cmb'] if t_anchor is None else t_anchor, row['P_cmb'])

        monkeypatch.setattr(wrapper, 'solve_structure', self.impact_solve)
        monkeypatch.setattr(wrapper, 'remelt_mantle', self.remelt)
        monkeypatch.setattr(wrapper, '_structure_core_table', core_table)
        monkeypatch.setattr(wrapper, '_clear_jax_caches_after_resolve', lambda *a: None)
        monkeypatch.setattr(wrapper, '_use_superliquidus_adiabat_ic', lambda c: True)
        monkeypatch.setattr(wrapper, 'evaluate_molten_state', toy_state)
        for name, toy in (
            ('_apply_structure_update', self.follow_file),
            ('_build_helpfile_output', toy_columns),
        ):
            monkeypatch.setattr(AragogRunner, name, staticmethod(toy))
        monkeypatch.setattr(zal, 'zalmoxis_solver', self.interior_solve)

    def set_state(self, table, S):
        """Put the live solver on ``table`` with the entropies ``S`` and store its profiles."""
        self.interior.aragog_solver = toy_solver(table, S)
        self.interior._last_entropy = np.asarray(S, dtype=float)
        AragogRunner._store_profiles(self.interior, toy_state(self.interior.aragog_solver))

    def follow_file(self, config, hf_row, interior_o, dt, hf_all=None):
        """The structure update of the solver: its mesh moves to the file, a cell keeps its S."""
        interior_o.aragog_solver.table = np.loadtxt(mesh_path(self.out))
        interior_o.aragog_solver._S0 = interior_o._last_entropy

    def impact_solve(self, dirs, config, hf_all, hf_row, outdir, **kwargs):
        """The structure solve of the impact: grown planet on the molten adiabat or linear in r,
        with the core temperature from before the impact."""
        mass = config.planet.mass_tot * M_earth
        profile = on_entropy([S_MOLTEN] * 2)
        if self.first_solve == 'linear':
            profile = lambda share, r, P: 5000.0 - 2000.0 * share  # noqa: E731
        T_core = hf_row['T_cmb']
        row, table = toy_planet(mass, profile, lambda P: T_core)
        write_structure(self.out, table)
        self.first = row
        hf_row.update(row, M_mantle=row['M_int'] - row['M_core'])

    def remelt(self, dirs, config, hf_row, interior_o, event=None, f=1.0):
        """State that the re-melt leaves: new entropies on the mesh from before the impact."""
        self.f_remelt = f
        self.set_state(interior_o.aragog_solver.table, self.S_after)
        hf_row.update(toy_columns(toy_state(interior_o.aragog_solver), hf_row))

    def interior_solve(self, config, outdir, hf_row, **kwargs):
        """Zalmoxis on the temperature handed over by the interior, read by radius."""
        from zalmoxis.structure_model import core_temperature

        if self.fail:
            raise RuntimeError('toy solve failed')
        r_T, T = kwargs['temperature_arrays']
        row, table = toy_planet(
            config.planet.mass_tot * M_earth + self.volatiles,
            lambda share, r, P: np.interp(r, r_T, T),
            lambda P: core_temperature(P, kwargs['core_temperature_arrays']),
        )
        table[-1, 0] += self.overshoot
        write_structure(self.out, table)
        hf_row.update(row)
        self.solves.append(row['R_int'])
        return row['R_core'], None

    def impact(self, f_melt=0.4):
        """Apply the impact, then the structure update of the same iteration."""
        masses = {'M_target_before': 1.0, 'M_impactor': 0.5, 'M_merged_after': 1.5}
        event = _impact_event(f_melt=f_melt, **{k: m * M_earth for k, m in masses.items()})
        apply_impact(self.handler, event)
        assert self.handler.config.planet.mass_tot == pytest.approx(1.5, rel=1e-12)
        self.update()

    def update(self):
        """The structure update that the main loop calls in each iteration."""
        update_structure_from_interior(self.dirs, self.handler.config, self.row, self.interior)

    def step_to(self, S, years):
        """One interior step on the mesh of the present structure to the entropies ``S``."""
        self.set_state(np.loadtxt(mesh_path(self.out)), S)
        self.row['Time'] += years
        self.row.update(toy_columns(toy_state(self.interior.aragog_solver), self.row))

    def reference(self, S):
        """Row of the grown planet solved directly on the cell entropies ``S``."""
        return toy_planet(self.handler.config.planet.mass_tot * M_earth, on_entropy(S))[0]


def remelted(f):
    """Entropy of each cell, from the CMB up, after the outer mass fraction ``f`` melted."""
    S = np.full(N_CELL, S_COOL)
    S[N_CELL - round(f * N_CELL) :] = S_MOLTEN
    return S


@pytest.mark.physics_invariant
@pytest.mark.parametrize('update_interval', [0.0, 1.0e9], ids=['static', 'dynamic'])
@pytest.mark.parametrize('first_solve', ['adiabat', 'linear'])
@pytest.mark.parametrize('f', [0.0, 0.1, 0.3, 1.0])
def test_structure_after_an_impact_follows_the_remelted_mantle(
    monkeypatch, tmp_path, f, first_solve, update_interval
):
    """After an impact R_int and R_core agree within 0.1 % and P_cmb within 1 % with the planet
    solved directly on the re-melted entropy, for each melted share, with and without structure
    updates, and also when the impact solve kept its linear temperature guess."""
    run = ToyRun(
        monkeypatch, tmp_path, remelted(f), first_solve, update_interval=update_interval
    )
    run.impact()
    expected = run.reference(run.S_after)
    assert run.row['R_int'] == pytest.approx(expected['R_int'], rel=1e-3)
    assert run.row['R_core'] == pytest.approx(expected['R_core'], rel=1e-3)
    assert run.row['P_cmb'] == pytest.approx(expected['P_cmb'], rel=1e-2)
    assert run.row['struct_ref_T_magma'] == run.row['T_magma'] > 0.0


@pytest.mark.physics_invariant
def test_the_core_takes_the_temperature_of_its_boundary_at_the_new_pressure(
    monkeypatch, tmp_path
):
    """After a full re-melt the mantle of the impact solve is right and its core, still at the
    temperature from before the impact, is more than 1 % too small in radius. The row then holds
    the temperature of the bottom cell at the CMB pressure of the new planet, more than 5 % above
    that at the old one, and the core has the radius for it."""
    run = ToyRun(monkeypatch, tmp_path, remelted(1.0))
    P_before = run.row['P_cmb']
    run.impact()
    expected = run.reference(run.S_after)
    assert run.first['R_core'] < 0.99 * expected['R_core']
    assert run.row['R_core'] == pytest.approx(expected['R_core'], rel=2e-4)
    T_cmb = toy_temperature(run.row['P_cmb'], S_MOLTEN)
    assert run.row['T_cmb'] == pytest.approx(T_cmb, rel=1e-12)
    assert run.row['T_cmb_node'] == pytest.approx(T_cmb, rel=1e-12)
    assert run.row['T_cmb'] > 1.05 * toy_temperature(P_before, S_MOLTEN)
    # the table starts at the CMB of the impact solve; its first slope goes on below
    P, T = run.interior.structure_core_table
    T_solved = T[0] + (T[1] - T[0]) / (P[1] - P[0]) * (run.row['P_cmb'] - P[0])
    assert run.row['P_cmb'] < P[0]
    assert T_solved == pytest.approx(T_cmb, rel=5e-3)


@pytest.mark.physics_invariant
def test_the_row_and_the_profiles_hold_the_state_on_the_final_structure(monkeypatch, tmp_path):
    """After a partial re-melt all profiles and melt columns are those of the re-melted cells on
    the final structure: the higher pressure lowers the melt fraction below that of the re-melt
    on the old mesh. The live solver keeps this old mesh for the next interior step."""
    run = ToyRun(monkeypatch, tmp_path, remelted(0.3))
    old_mesh = run.interior.aragog_solver.table
    run.impact()
    row, interior = run.row, run.interior
    state = toy_state(toy_solver(np.loadtxt(mesh_path(run.out)), run.S_after))
    assert (state.r_basic[0], state.r_basic[-1]) == (row['R_core'], row['R_int'])
    for stored, name in (
        ('radius', 'r_basic'),
        ('mass', 'mass_stag'),
        ('density', 'rho_stag'),
        ('pres', 'P_stag'),
        ('temp', 'T_stag'),
        ('phi', 'phi_stag'),
        ('visc', 'visc_stag'),
    ):
        np.testing.assert_array_equal(getattr(interior, stored), getattr(state, name))
    phi = np.average(state.phi_stag, weights=state.mass_stag)
    phi_old_mesh = np.mean(toy_state(toy_solver(old_mesh, run.S_after)).phi_stag)
    assert row['Phi_global'] == pytest.approx(phi, rel=1e-12)
    assert row['Phi_global'] < 0.98 * phi_old_mesh
    assert row['M_mantle_liquid'] == pytest.approx(phi * row['M_mantle'], rel=1e-12)
    assert np.sum(interior.mass) == pytest.approx(row['M_mantle'], rel=2e-3)
    assert interior.aragog_solver.table is old_mesh


@pytest.mark.physics_invariant
def test_the_mantle_mass_follows_a_structure_that_takes_up_volatiles(monkeypatch, tmp_path):
    """When the solves after an impact add dissolved volatiles to the planet, the mantle mass and
    the solid and liquid parts are those of the final structure, not of the impact solve."""
    run = ToyRun(monkeypatch, tmp_path, remelted(0.3))
    run.volatiles = 5.0e22
    run.impact()
    row = run.row
    assert row['M_int'] == pytest.approx(1.5 * M_earth + 5.0e22, rel=1e-12)
    assert row['M_int'] - row['M_core'] - row['M_mantle'] == pytest.approx(0.0, abs=1e15)
    parts = row['M_mantle_liquid'] + row['M_mantle_solid']
    assert parts == pytest.approx(row['M_mantle'], rel=1e-12)
    assert row['M_mantle'] - (run.first['M_int'] - run.first['M_core']) > 3.0e22


@pytest.mark.physics_invariant
def test_the_melted_share_of_the_impact_reaches_the_remelt(monkeypatch, tmp_path):
    """With a computed re-melt the share on the event is the one that the re-melt gets, and the
    structure is solved for the state that it leaves, not for a molten mantle."""
    run = ToyRun(monkeypatch, tmp_path, remelted(0.3))
    run.handler.config.accretion.remelt_mode = 'computed'
    solid = SimpleNamespace(enabled=True, phi_crit=0.01)
    run.handler.config.params.stop = SimpleNamespace(solid=solid)
    run.impact(f_melt=0.3)
    assert run.f_remelt == pytest.approx(0.3, rel=1e-12)
    assert run.row['R_int'] == pytest.approx(run.reference(run.S_after)['R_int'], rel=1e-3)
    assert run.row['R_int'] < 0.995 * run.first['R_int']


@pytest.mark.physics_invariant
def test_the_cooling_update_after_an_impact_is_accepted(monkeypatch, tmp_path):
    """The mantle cools by 300 J/kg/K after a full re-melt. The update is accepted, because the
    guard compares with the radius of the grown planet, and gives the radius of the cooled one."""
    run = ToyRun(monkeypatch, tmp_path, remelted(1.0))
    run.impact()
    r_impact = run.row['R_int']
    cooled = np.full(N_CELL, S_MOLTEN - 300.0)
    run.step_to(cooled, years=5.0e3)
    run.update()
    assert run.row['R_int'] == pytest.approx(run.reference(cooled)['R_int'], rel=1e-3)
    assert run.row['R_int'] < 0.999 * r_impact
    assert run.row['struct_ref_time'] == run.row['Time']


@pytest.mark.physics_invariant
def test_cells_hotter_than_the_molten_adiabat_raise_the_radius(monkeypatch, tmp_path):
    """Cells above the molten adiabat keep their entropy at an impact. The structure takes them
    up, so its radius rises above that of the impact solve, against the cooling guard."""
    hot = np.full(N_CELL, S_MOLTEN)
    hot[: N_CELL // 2] += 300.0
    run = ToyRun(monkeypatch, tmp_path, hot)
    run.impact()
    r_molten = run.reference(np.full(N_CELL, S_MOLTEN))['R_int']
    assert run.row['R_int'] == pytest.approx(run.reference(hot)['R_int'], rel=1e-3)
    assert run.row['R_int'] > 1.002 * r_molten


@pytest.mark.physics_invariant
@pytest.mark.parametrize('update_min_interval', [0.0, 1.0e6])
@pytest.mark.parametrize('resume', [False, True])
def test_a_failed_solve_after_an_impact_is_repeated_at_each_new_time(
    monkeypatch, tmp_path, resume, update_min_interval
):
    """When the solve on the re-melted mantle fails, the structure of the impact solve stays with
    its file. Each later time solves again until one solve succeeds, at an unchanged mantle state
    that starts no trigger, within the smallest update interval, and also after a resume."""
    run = ToyRun(monkeypatch, tmp_path, remelted(0.3), update_min_interval=update_min_interval)
    run.fail = True
    run.impact()
    r_molten = run.first['R_int']
    assert run.interior.structure_stale is True
    assert run.row['R_int'] == pytest.approx(r_molten, rel=1e-12)
    assert np.loadtxt(mesh_path(run.out))[-1, 0] == pytest.approx(r_molten, rel=1e-12)
    assert not getattr(run.handler, '_baseline_structure_done', False)
    run.update()
    assert run.interior.zalmoxis_fail_count == 1  # not twice at one time

    if resume:
        run.interior.structure_core_table = None
        run.interior.zalmoxis_fail_count = 0
    failures = run.interior.zalmoxis_fail_count
    run.row['Time'] += 100.0
    run.update()
    assert run.interior.zalmoxis_fail_count == failures + 1
    run.fail = False
    run.row['Time'] += 100.0
    run.update()
    assert len(run.solves) == 1 and run.interior.structure_stale is False
    assert run.row['R_int'] == pytest.approx(run.reference(run.S_after)['R_int'], rel=2e-3)
    assert run.row['R_int'] < 0.995 * r_molten
    run.row['Time'] += 100.0
    run.update()
    assert len(run.solves) == 1  # the accepted structure is the reference again


@pytest.mark.physics_invariant
@pytest.mark.parametrize('cause', ['solver', 'mesh above R_int'])
def test_a_failed_solve_stops_a_run_without_structure_updates(monkeypatch, tmp_path, cause):
    """Nothing repeats a failed solve in a run without structure updates, so the run stops with
    status 21, on the last accepted structure. A mesh that ends 1 km above R_int, which the
    interior solver refuses, is a failed solve."""
    status = []
    monkeypatch.setattr(helper, 'UpdateStatusfile', lambda dirs, code: status.append(code))
    run = ToyRun(monkeypatch, tmp_path, remelted(0.3), update_interval=0.0)
    run.fail = cause == 'solver'
    run.overshoot = 1.0e3
    with pytest.raises(RuntimeError, match='solve 1 failed.*no structure updates'):
        run.impact()
    assert status == [21]
    assert run.row['R_int'] == run.first['R_int']
    assert np.loadtxt(mesh_path(run.out))[-1, 0] == run.first['R_int']


def test_the_settled_impact_counts_as_the_first_solve_on_the_interior(monkeypatch, tmp_path):
    """The first step after the initial stage solves the structure once on the interior
    temperature. An impact in this step has done it; one in the initial stage has not."""
    run = ToyRun(monkeypatch, tmp_path, remelted(1.0))
    run.impact()
    assert run.handler._baseline_structure_done is True

    (tmp_path / 'init').mkdir()
    early = ToyRun(monkeypatch, tmp_path / 'init', remelted(1.0))
    early.handler.init_stage = True
    early.handler._baseline_structure_done = False
    early.impact()
    assert early.handler._baseline_structure_done is False
    assert len(early.solves) == len(run.solves) > 0


@pytest.mark.physics_invariant
def test_an_update_after_a_skipped_interior_step_reads_the_cells_at_their_mass_share(
    monkeypatch, tmp_path
):
    """When the stored profiles are still on the mesh of an earlier, smaller planet, the update
    moves them to the structure of the row before the solve reads the temperature by radius."""
    run = ToyRun(monkeypatch, tmp_path, remelted(1.0))
    small = run.interior.aragog_solver.table
    run.impact()
    cooled = np.full(N_CELL, S_MOLTEN - 300.0)
    run.step_to(cooled, years=5.0e3)
    AragogRunner._store_profiles(run.interior, toy_state(toy_solver(small, cooled)))
    before = len(run.solves)
    run.update()
    assert len(run.solves) == before + 1
    assert run.row['R_int'] == pytest.approx(run.reference(cooled)['R_int'], rel=1e-3)
    assert run.interior.radius[-1] > 1.05 * small[-1, 0]
