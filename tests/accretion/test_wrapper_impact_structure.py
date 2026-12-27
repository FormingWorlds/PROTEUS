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
  solve stops the run with status 21.

See also:
- docs/How-to/testing.md: Running, writing, and marking tests; coverage and CI
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('zalmoxis')

from zalmoxis.invariants import StructureInvariantError

from proteus.accretion.wrapper import apply_impact
from proteus.interior_energetics import aragog_core_impact
from proteus.interior_energetics import impact_structure as im
from proteus.interior_energetics.adiabat import mesh_path
from proteus.interior_energetics.aragog import AragogRunner
from proteus.interior_energetics.common import Interior_t
from proteus.interior_energetics.wrapper import update_structure_from_interior
from proteus.interior_struct.zalmoxis import ZalmoxisMissingEOSFilesError
from proteus.utils.constants import M_earth, const_G
from proteus.utils.helper import (
    STATUS_MISSING,
    MissingDataError,
    ReadStatus,
    UpdateStatusfile,
)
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
    """Handler of a cooled planet of 1 Earth mass that an impactor of 0.5 Earth masses strikes.

    The impact melts the share ``f`` of the mantle; ``S_after`` replaces the cell entropies that
    this share gives.
    """

    def __init__(
        self,
        monkeypatch,
        tmp_path,
        f,
        first_solve='adiabat',
        S_after=None,
        superliquidus=True,
        **zalmoxis,
    ):
        import proteus.interior_energetics.wrapper as wrapper
        import proteus.interior_struct.zalmoxis as zal

        (tmp_path / 'data').mkdir()
        self.out = str(tmp_path)
        self.dirs = {'output': self.out}
        self.f, self.S_after = f, S_after
        self.first_solve = first_solve
        self.solves = []  # R_int [m] of each solve on the interior temperature
        self.good_solves = np.inf  # number of solves before the solver fails
        self.overshoot = 0.0  # distance [m] of the last file level above R_int
        self.volatiles = 0.0  # mass [kg] that the solves on the interior add to the planet
        self.handler = handler = _impact_handler(mass_tot=1.0)
        config = handler.config
        config.interior_energetics.module = 'aragog'
        config.interior_energetics.num_levels = N_CELL + 1
        config.interior_energetics.surface_bc_mode = 'flux'
        config.interior_energetics.rheology_elastic_prf = 'kervazo'
        config.interior_energetics.grain_size = 1.0e-3
        config.orbit.module = None
        config.accretion.remelt_mode = 'computed'
        solid = SimpleNamespace(enabled=False, phi_crit=0.01)
        config.params.stop = SimpleNamespace(solid=solid)
        config.interior_energetics.aragog = SimpleNamespace(core_bc='energy_balance')
        config.interior_energetics.const_properties = False
        config.interior_energetics.melt_viscosity = 'constant'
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
            mantle_eos='PALEOS:MgSiO3',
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
        handler.interior_o = self.interior = Interior_t(N_CELL + 1)
        self.set_state(table, [S_COOL] * N_CELL)
        self.row.update(
            struct_ref_time=5000.0,
            struct_ref_T_magma=self.row['T_magma'],
            struct_ref_Phi=self.row['Phi_global'],
            struct_converged=0.0,  # no solve yet, as at the start of each step
        )

        def core_table(config, interior_o, row, t_anchor=None, t_fallback=None):
            return toy_core_table(row['T_cmb'] if t_anchor is None else t_anchor, row['P_cmb'])

        monkeypatch.setattr(wrapper, 'solve_structure', self.impact_solve)
        monkeypatch.setattr(wrapper, 'remelt_mantle', self.remelt)
        monkeypatch.setattr(wrapper, '_structure_core_table', core_table)
        monkeypatch.setattr(wrapper, '_clear_jax_caches_after_resolve', lambda *a: None)
        monkeypatch.setattr(wrapper, '_use_superliquidus_adiabat_ic', lambda c: superliquidus)
        monkeypatch.setattr(wrapper, 'evaluate_molten_state', toy_state)
        follow_file = staticmethod(self.follow_file)
        monkeypatch.setattr(AragogRunner, '_apply_structure_update', follow_file)
        monkeypatch.setattr(AragogRunner, '_build_helpfile_output', staticmethod(toy_columns))
        monkeypatch.setattr(zal, 'zalmoxis_solver', self.interior_solve)

    def set_state(self, table, S):
        """Put the live solver on ``table`` with the entropies ``S`` and store its profiles."""
        self.interior.aragog_solver = toy_solver(table, S)
        self.interior._last_entropy = np.asarray(S, dtype=float)
        out = toy_state(self.interior.aragog_solver)
        AragogRunner._store_profiles(self.interior, out, None)
        self.row.update(toy_columns(out, self.row))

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
        if self.S_after is None:
            self.S_after = remelted(f)
        self.set_state(interior_o.aragog_solver.table, self.S_after)

    def interior_solve(self, config, outdir, hf_row, **kwargs):
        """Zalmoxis on the temperature handed over by the interior, read by radius."""
        from zalmoxis.structure_model import core_temperature

        if len(self.solves) >= self.good_solves:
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

    def impact(self):
        """Apply the impact, then the structure update of the same iteration."""
        masses = {'M_target_before': 1.0, 'M_impactor': 0.5, 'M_merged_after': 1.5}
        event = _impact_event(f_melt=self.f, **{k: m * M_earth for k, m in masses.items()})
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
    run = ToyRun(monkeypatch, tmp_path, f, first_solve, update_interval=update_interval)
    run.impact()
    expected = run.reference(remelted(f))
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
    run = ToyRun(monkeypatch, tmp_path, 1.0)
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
    assert len(run.solves) == 1  # the table starts at T_cmb of the new planet at once


@pytest.mark.physics_invariant
def test_the_row_and_the_profiles_hold_the_state_on_the_final_structure(monkeypatch, tmp_path):
    """After a partial re-melt all profiles and melt columns are those of the re-melted cells on
    the final structure: the higher pressure lowers the melt fraction below that of the re-melt
    on the old mesh. The live solver keeps this old mesh for the next interior step."""
    run = ToyRun(monkeypatch, tmp_path, 0.3)
    old_mesh = run.interior.aragog_solver.table
    run.impact()
    row, interior = run.row, run.interior
    state = toy_state(toy_solver(np.loadtxt(mesh_path(run.out)), run.S_after))
    ends = (state.r_basic[0], state.r_basic[-1])
    assert ends == pytest.approx((row['R_core'], row['R_int']), rel=1e-12)
    for stored, name in (
        ('radius', 'r_basic'),
        ('mass', 'mass_stag'),
        ('density', 'rho_stag'),
        ('pres', 'P_stag'),
        ('temp', 'T_stag'),
        ('phi', 'phi_stag'),
        ('visc', 'visc_stag'),
    ):
        np.testing.assert_allclose(
            getattr(interior, stored), getattr(state, name), rtol=1e-12, err_msg=stored
        )
    phi = np.average(state.phi_stag, weights=state.mass_stag)
    phi_old_mesh = np.mean(toy_state(toy_solver(old_mesh, run.S_after)).phi_stag)
    assert row['Phi_global'] == pytest.approx(phi, rel=1e-12)
    assert row['Phi_global'] < 0.98 * phi_old_mesh
    assert row['M_mantle_liquid'] == pytest.approx(phi * row['M_mantle'], rel=1e-12)
    assert np.sum(interior.mass) == pytest.approx(row['M_mantle'], rel=2e-3)
    np.testing.assert_allclose(interior.porosity, state.phi_stag, rtol=1e-12)  # of the tides
    assert interior.aragog_solver.table is old_mesh


@pytest.mark.physics_invariant
def test_the_mantle_mass_follows_a_structure_that_takes_up_volatiles(monkeypatch, tmp_path):
    """When the solves after an impact add dissolved volatiles to the planet, the mantle mass and
    the solid and liquid parts are those of the final structure, not of the impact solve, and the
    planet mass counts the dissolved part once."""
    run = ToyRun(monkeypatch, tmp_path, 0.3, dry_mantle=False)
    run.volatiles = run.row['M_dissolved_target'] = 5.0e22
    run.row['H_kg_total'] = 6.0e22  # 1e22 kg of it in the atmosphere
    run.impact()
    row = run.row
    assert row['M_int'] == pytest.approx(1.5 * M_earth + 5.0e22, rel=1e-12)
    assert row['M_int'] - row['M_core'] - row['M_mantle'] == pytest.approx(0.0, abs=1e15)
    assert row['M_planet'] == pytest.approx(1.5 * M_earth + 6.0e22, rel=1e-12)  # counted once
    parts = row['M_mantle_liquid'] + row['M_mantle_solid']
    assert parts == pytest.approx(row['M_mantle'], rel=1e-12)
    assert row['M_mantle'] - (run.first['M_int'] - run.first['M_core']) > 3.0e22


@pytest.mark.physics_invariant
def test_the_cooling_update_after_an_impact_is_accepted(monkeypatch, tmp_path):
    """The mantle cools by 300 J/kg/K after a full re-melt. The update is accepted, because the
    guard compares with the radius of the grown planet, and gives the radius of the cooled one."""
    run = ToyRun(monkeypatch, tmp_path, 1.0)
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
    run = ToyRun(monkeypatch, tmp_path, 1.0, S_after=hot)
    run.impact()
    r_molten = run.reference(np.full(N_CELL, S_MOLTEN))['R_int']
    assert run.row['R_int'] == pytest.approx(run.reference(hot)['R_int'], rel=1e-3)
    assert run.row['R_int'] > 1.002 * r_molten


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'good_solves, overshoot, zalmoxis',
    [
        (0, 0.0, {}),
        (1, 0.0, {}),
        (2, 0.0, {'update_interval': 0.0}),
        (np.inf, 2.0, {}),
        (np.inf, 2.0, {'superliquidus': False}),
    ],
    ids=['solve 1', 'solve 2', 'solve 3, static', 'mesh', 'mesh, isothermal start'],
)
def test_a_failed_solve_after_an_impact_stops_the_run(
    monkeypatch, tmp_path, good_solves, overshoot, zalmoxis
):
    """When a solve after an impact fails, the run stops with status 21, with and without
    structure updates, and the row and the file keep the last accepted structure. A mesh that
    ends 2 m above R_int, which the interior solver refuses, is a failed solve too."""
    monkeypatch.setattr(im, 'IMPACT_T_RTOL', 8.0e-4)  # f = 0.3 then takes 3 solves
    run = ToyRun(monkeypatch, tmp_path, 0.3, **zalmoxis)
    run.good_solves, run.overshoot = good_solves, overshoot
    kept = 0 if overshoot else good_solves
    with pytest.raises(RuntimeError, match=f'solve {kept + 1} failed'):
        run.impact()
    assert ReadStatus(run.out) == 21 and run.interior.structure_stale is True
    r_kept = run.solves[kept - 1] if kept else run.first['R_int']
    assert run.row['R_int'] == np.loadtxt(mesh_path(run.out))[-1, 0] == r_kept
    assert run.row['struct_converged'] == -1.0  # the last solve of the row failed


def a_stop_in_a_solver():
    """The error of a solver that wraps the interrupt which stopped it."""
    error = RuntimeError('solve ended')
    error.__cause__ = KeyboardInterrupt()
    return error


@pytest.mark.parametrize(
    'where, error, code',
    [
        ('impact solve', ValueError('no core fit'), 21),
        ('core table', ValueError('no core fit'), 21),
        ('new solve', StructureInvariantError('mass'), 21),
        ('trial evaluation', RuntimeError('entropy off the table'), 21),
        ('new solve', KeyboardInterrupt(), STATUS_MISSING),
        ('new solve', a_stop_in_a_solver(), STATUS_MISSING),
        ('impact solve', MissingDataError('no table'), STATUS_MISSING),
        ('impact solve', ZalmoxisMissingEOSFilesError('no table'), STATUS_MISSING),
        ('new solve', ZalmoxisMissingEOSFilesError('no table'), STATUS_MISSING),
    ],
    ids='impact_solve core_table invariant trial stop wrapped_stop data EOS EOS_new'.split(),
)
def test_an_error_in_the_interior_of_an_impact_keeps_its_type_and_gives_status_21(
    monkeypatch, tmp_path, where, error, code
):
    """Any error of the structure or the interior during an impact ends the run with status 21,
    and the caller gets the original exception. A stopped run and a missing table, which are no
    failure of the interior model, get their status in ``Proteus.start``."""
    import proteus.interior_energetics.wrapper as wrapper
    import proteus.interior_struct.zalmoxis as zal

    target = {
        'impact solve': (wrapper, 'solve_structure'),
        'core table': (wrapper, '_structure_core_table'),
        'new solve': (zal, 'zalmoxis_solver'),
        'trial evaluation': (wrapper, 'evaluate_molten_state'),
    }[where]

    def fail(*args, **kwargs):
        raise error

    run = ToyRun(monkeypatch, tmp_path, 0.3)
    monkeypatch.setattr(*target, fail)
    with pytest.raises(type(error)) as caught:
        run.impact()
    assert caught.value is error
    assert ReadStatus(run.out) == code


@pytest.mark.parametrize(
    'crystallized, phi_crit, frozen_below',
    [(False, 0.999, -1.0), (True, 0.01, -1.0), (True, 0.999, 1.0)],
    ids=['not yet stopped', 'starts again', 'stays stopped'],
)
def test_the_solves_of_an_impact_know_if_the_outgassing_of_the_step_runs(
    monkeypatch, tmp_path, crystallized, phi_crit, frozen_below
):
    """An impact step cannot stop the volatile exchange, also with a melt fraction below
    phi_crit. An exchange that has stopped starts again when the re-melt leaves more melt than
    phi_crit. The structure then takes the melt that the outgassing of this step leaves."""
    run = ToyRun(monkeypatch, tmp_path, 0.3)
    run.handler.crystallized = crystallized
    run.handler.config.params.stop.solid.phi_crit = phi_crit
    run.row['_Phi_frozen_below'] = 1.0 if crystallized else phi_crit
    solve, seen = run.interior_solve, []

    def spy(config, outdir, hf_row, **kwargs):
        seen.append(hf_row['_Phi_frozen_below'])
        return solve(config, outdir, hf_row, **kwargs)

    monkeypatch.setattr('proteus.interior_struct.zalmoxis.zalmoxis_solver', spy)
    run.impact()
    assert seen and set(seen) == {frozen_below}
    assert run.handler.crystallized is (frozen_below > 0.0)


def test_an_impact_keeps_the_status_that_the_failed_call_wrote(monkeypatch, tmp_path):
    """The re-melt of an interior without one writes status 20 (configuration), and the run
    ends with it, not with the interior status 21."""
    run = ToyRun(monkeypatch, tmp_path, 0.3)

    def refuse(dirs, *args, **kwargs):
        UpdateStatusfile(dirs, 20)
        raise NotImplementedError('no re-melt')

    monkeypatch.setattr('proteus.interior_energetics.wrapper.remelt_mantle', refuse)
    with pytest.raises(NotImplementedError, match='no re-melt'):
        run.impact()
    assert ReadStatus(run.out) == 20


@pytest.mark.physics_invariant
def test_the_impact_heat_is_booked_once_for_any_number_of_solves(monkeypatch, tmp_path):
    """The re-melt books its heat once. The structure update inside each of the 4 state
    evaluations books heat too, as the solver does, but on copies: the row and the interior
    state keep the heat of the re-melt."""
    monkeypatch.setattr(im, 'IMPACT_T_RTOL', 8.0e-4)  # f = 0.3 then takes 3 solves
    run = ToyRun(monkeypatch, tmp_path, 0.3)
    booked = dict(step_dE_impact_J=1e31, step_dE_impact_core_J=3e30)
    remelt, evaluations = run.remelt, []

    def book(row, interior):
        for key, heat in booked.items():
            row[key] = row.get(key, 0.0) + heat
        interior.booked = getattr(interior, 'booked', 0) + 1

    def remelt_with_heat(dirs, config, hf_row, interior_o, *args, **kwargs):
        remelt(dirs, config, hf_row, interior_o, *args, **kwargs)
        book(hf_row, interior_o)

    def follow_with_heat(config, hf_row, interior_o, dt, hf_all=None):
        run.follow_file(config, hf_row, interior_o, dt)
        book(hf_row, interior_o)
        evaluations.append(hf_row)

    monkeypatch.setattr('proteus.interior_energetics.wrapper.remelt_mantle', remelt_with_heat)
    monkeypatch.setattr(AragogRunner, '_apply_structure_update', staticmethod(follow_with_heat))
    run.impact()
    assert len(run.solves) == 3 and len(evaluations) == 4
    assert {k: run.row[k] for k in booked} == booked and run.interior.booked == 1


@pytest.mark.parametrize('init_stage', [False, True])
def test_the_solves_of_an_impact_replace_the_first_solve_on_the_interior(
    monkeypatch, tmp_path, init_stage
):
    """The first step after the initial stage solves the structure once on the interior
    temperature. An impact in this step does it; an impact in the initial stage does not."""
    run = ToyRun(monkeypatch, tmp_path, 1.0)
    run.handler.init_stage = init_stage
    run.handler._baseline_structure_done = False
    run.impact()
    assert run.handler._baseline_structure_done is not init_stage
    assert run.interior.structure_stale is False


def test_an_impact_without_new_solves_leaves_the_first_solve_to_the_next_step(
    monkeypatch, tmp_path
):
    """An interior without the solves after the impact, such as the dummy, still needs the one
    structure solve on its temperature in the first step after the initial stage."""
    run = ToyRun(monkeypatch, tmp_path, 1.0)
    run.handler._baseline_structure_done = False
    monkeypatch.setattr(im, 'settle_structure_after_impact', lambda *args: False)
    monkeypatch.setattr(run, 'update', lambda: None)  # the impact alone
    run.impact()
    assert run.handler._baseline_structure_done is False
    assert run.solves == [] and run.row['R_int'] == run.first['R_int']


@pytest.mark.physics_invariant
def test_the_core_is_lifted_again_at_the_pressure_of_each_structure(monkeypatch, tmp_path):
    """A core with its own temperature takes that of the mantle base at the CMB pressure of the
    impact solve, and again at that of each solve after it."""
    pressures = []
    monkeypatch.setattr(
        aragog_core_impact, 'lift_core_again', lambda row, _: pressures.append(row['P_cmb'])
    )
    run = ToyRun(monkeypatch, tmp_path, 0.3)
    run.impact()
    assert len(pressures) == len(run.solves) + 1 >= 2
    assert (pressures[0], pressures[-1]) == (run.first['P_cmb'], run.row['P_cmb'])


@pytest.mark.physics_invariant
def test_an_update_after_a_skipped_interior_step_reads_the_cells_at_their_mass_share(
    monkeypatch, tmp_path
):
    """When the stored profiles are still on the mesh of an earlier, smaller planet, the update
    moves them to the structure of the row before the solve reads the temperature by radius."""
    run = ToyRun(monkeypatch, tmp_path, 1.0)
    small = run.interior.aragog_solver.table
    run.impact()
    cooled = np.full(N_CELL, S_MOLTEN - 300.0)
    run.step_to(cooled, years=5.0e3)
    AragogRunner._store_profiles(run.interior, toy_state(toy_solver(small, cooled)), None)
    before = len(run.solves)
    run.update()
    assert len(run.solves) == before + 1
    assert run.row['R_int'] == pytest.approx(run.reference(cooled)['R_int'], rel=1e-3)
    assert run.interior.radius[-1] > 1.05 * small[-1, 0]
    np.testing.assert_array_equal(run.interior.porosity, run.interior.phi)  # tidal rheology
