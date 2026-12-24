"""Tests for the structure that ``apply_impact`` leaves behind (``accretion/wrapper.py``).

The impact, the re-solve and the structure update of the same iteration run for real on a toy
planet: a hydrostatic mantle with a closed-form density and adiabat replaces Zalmoxis, and the
re-melt is reduced to the state it leaves on the interior (entropy per cell on the mesh from
before the impact). Invariants:

- the structure has the temperature of the re-melted cells at their share of the mantle mass, and
  its core that of the core-mantle boundary at the new pressure,
- radius and pressure agree with the planet solved directly on the re-melted entropy,
- the update after an impact compares with the state after the impact, and is accepted.

See also:
- docs/How-to/testing.md: Running, writing, and marking tests; coverage and CI
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest

from proteus.accretion.wrapper import apply_impact
from proteus.interior_energetics.wrapper import update_structure_from_interior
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


def toy_planet(mass, temperature, T_core=None):
    """Hydrostatic toy planet of ``mass`` [kg]; ``temperature(share, r, P)`` gives T [K].

    Integrated on the mantle mass, so it shares no grid with the code under test. The core
    expands by 2e-5 K-1 at ``T_core`` [K], by default the temperature at its boundary.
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
        T_top = T[0] if T_core is None else T_core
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
    np.savetxt(os.path.join(outdir, 'data', 'zalmoxis_output.dat'), table, fmt='%.17e')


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
        self.handler = handler = _impact_handler(mass_tot=1.0)
        config = handler.config
        config.interior_energetics.module = 'aragog'
        config.interior_energetics.num_levels = N_CELL + 1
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
            T_magma=float(table[-1, 4]),
            T_cmb=float(table[0, 4]),
            T_cmb_node=float(table[0, 4]),
            Phi_global=0.6,
            M_mantle=row['M_int'] - row['M_core'],
            struct_ref_time=5000.0,
            struct_ref_T_magma=float(table[-1, 4]),
            struct_ref_Phi=0.6,
        )
        handler.interior_o = self.interior = self.stored_profiles(table, [S_COOL] * N_CELL)

        monkeypatch.setattr(wrapper, 'solve_structure', self.impact_solve)
        monkeypatch.setattr(wrapper, 'remelt_mantle', self.remelt)
        monkeypatch.setattr(
            wrapper, '_structure_core_table', lambda c, i, row, **k: row['T_cmb']
        )
        monkeypatch.setattr(wrapper, '_clear_jax_caches_after_resolve', lambda *a: None)
        monkeypatch.setattr(wrapper, '_use_superliquidus_adiabat_ic', lambda c: True)
        monkeypatch.setattr(zal, 'zalmoxis_solver', self.interior_solve)

    def stored_profiles(self, table, S):
        """Interior state on the mesh of ``table`` with cells of equal mass."""
        r, P, rho = table[:, 0], table[:, 1], table[:, 2]
        m = np.linspace(0.0, 1.0, r.size)  # the toy levels are equal steps of the mantle mass
        edges = np.interp(np.linspace(0.0, 1.0, N_CELL + 1), m, r)
        middle = 0.5 * (edges[1:] + edges[:-1])
        volume = 4.0 / 3.0 * np.pi * np.diff(edges**3)
        pres = np.interp(middle, r, P)
        mesh = SimpleNamespace(staggered_effective_density=np.interp(middle, r, rho))
        return SimpleNamespace(
            radius=edges,
            temp=toy_temperature(pres, np.asarray(S, dtype=float)),
            pres=pres,
            _last_entropy=np.asarray(S, dtype=float),
            structure_stale=False,
            zalmoxis_fail_count=0,
            write_structure_stale=lambda *a: None,
            impact_reset=False,
            aragog_solver=SimpleNamespace(
                entropy_eos=SimpleNamespace(
                    temperature=toy_temperature, entropy_at_temperature=toy_entropy
                ),
                _P_basic_flat=np.interp(edges, r, P),
                _volume_flat=volume,
                evaluator=SimpleNamespace(mesh=mesh),
            ),
        )

    def impact_solve(self, dirs, config, hf_all, hf_row, outdir, **kwargs):
        """The structure solve of the impact: grown planet on the molten adiabat or linear in r,
        with the core temperature from before the impact."""
        mass = config.planet.mass_tot * M_earth
        profile = on_entropy([S_MOLTEN] * 2)
        if self.first_solve == 'linear':
            profile = lambda share, r, P: 5000.0 - 2000.0 * share  # noqa: E731
        row, table = toy_planet(mass, profile, hf_row['T_cmb'])
        write_structure(self.out, table)
        self.first = row
        hf_row.update(row, M_mantle=row['M_int'] - row['M_core'])

    def remelt(self, dirs, config, hf_row, interior_o, event=None, f=1.0):
        """State that the re-melt leaves: new entropies on the mesh from before the impact."""
        interior_o._last_entropy = self.S_after.copy()
        interior_o.temp = toy_temperature(interior_o.pres, self.S_after)
        P_cmb = interior_o.aragog_solver._P_basic_flat[0]
        T_cmb = float(toy_temperature(P_cmb, self.S_after[0]))
        hf_row.update(T_magma=float(interior_o.temp[-1]), T_cmb=T_cmb, T_cmb_node=T_cmb)
        hf_row['Phi_global'] = float(np.mean(self.S_after > 3000.0))

    def interior_solve(self, config, outdir, hf_row, **kwargs):
        """Zalmoxis on the temperature handed over by the interior, read by radius."""
        if self.fail:
            raise RuntimeError('toy solve failed')
        r_T, T = kwargs['temperature_arrays']
        row, table = toy_planet(
            config.planet.mass_tot * M_earth,
            lambda share, r, P: np.interp(r, r_T, T),
            kwargs['core_temperature_arrays'],
        )
        write_structure(self.out, table)
        hf_row.update(row)
        self.solves.append(row['R_int'])
        return row['R_core'], None

    def impact(self):
        """Apply the impact, then the structure update of the same iteration."""
        masses = {'M_target_before': 1.0, 'M_impactor': 0.5, 'M_merged_after': 1.5}
        event = _impact_event(**{key: m * M_earth for key, m in masses.items()})
        apply_impact(self.handler, event)
        assert self.handler.config.planet.mass_tot == pytest.approx(1.5, rel=1e-12)
        self.update()

    def update(self):
        """The structure update that the main loop calls in each iteration."""
        update_structure_from_interior(self.dirs, self.handler.config, self.row, self.interior)

    def step_to(self, S, years):
        """One interior step on the mesh of the present structure to the entropies ``S``."""
        table = np.loadtxt(os.path.join(self.out, 'data', 'zalmoxis_output.dat'))
        self.handler.interior_o = self.interior = self.stored_profiles(table, S)
        self.row['Time'] += years
        T_cmb = float(toy_temperature(self.row['P_cmb'], S[0]))
        self.row.update(T_magma=float(self.interior.temp[-1]), T_cmb=T_cmb, T_cmb_node=T_cmb)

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
    assert run.row['struct_ref_T_magma'] == run.row['T_magma']


@pytest.mark.physics_invariant
def test_the_core_takes_the_temperature_of_its_boundary_at_the_new_pressure(
    monkeypatch, tmp_path
):
    """After a full re-melt the mantle of the impact solve is right and its core, still at the
    temperature from before the impact, is more than 1 % too small in radius. The row then holds
    the temperature of the bottom cell at the CMB pressure of the new planet, not of the old
    one, and the core has the radius for it."""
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
    assert run.interior.radius[-1] == pytest.approx(run.row['R_int'], rel=1e-12)
    assert run.interior.radius[0] == pytest.approx(run.row['R_core'], rel=1e-12)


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
def test_a_failed_solve_after_an_impact_is_tried_again(monkeypatch, tmp_path):
    """When the solve on the re-melted mantle fails, the structure of the impact solve stays with
    its file. The next step solves the grown planet at the right temperature."""
    run = ToyRun(monkeypatch, tmp_path, remelted(0.3))
    run.fail = True
    run.impact()
    r_molten = run.first['R_int']
    table = np.loadtxt(tmp_path / 'data' / 'zalmoxis_output.dat')
    assert run.interior.structure_stale is True
    assert run.row['R_int'] == pytest.approx(r_molten, rel=1e-12)
    assert table[-1, 0] == pytest.approx(run.row['R_int'], rel=1e-12)

    run.fail = False
    run.update()
    assert run.solves == [] and run.interior.zalmoxis_fail_count == 1  # not twice at one time
    run.step_to(run.S_after, years=100.0)
    run.update()
    assert len(run.solves) == 1
    assert run.row['R_int'] == pytest.approx(run.reference(run.S_after)['R_int'], rel=2e-3)
    assert run.row['R_int'] < 0.995 * r_molten


@pytest.mark.physics_invariant
def test_an_update_after_a_skipped_interior_step_reads_the_cells_at_their_mass_share(
    monkeypatch, tmp_path
):
    """When the stored profiles are still on the mesh of an earlier, smaller planet, the update
    moves them to the structure of the row before the solve reads the temperature by radius."""
    run = ToyRun(monkeypatch, tmp_path, remelted(1.0))
    small = run.interior.radius.copy()
    run.impact()
    cooled = np.full(N_CELL, S_MOLTEN - 300.0)
    run.step_to(cooled, years=5.0e3)
    run.interior.radius = small
    before = len(run.solves)
    run.update()
    assert len(run.solves) == before + 1
    assert run.row['R_int'] == pytest.approx(run.reference(cooled)['R_int'], rel=1e-3)
    assert run.interior.radius[-1] > 1.05 * small[-1]
