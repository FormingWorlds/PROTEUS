"""Tests of the start from the heat of accretion (``proteus.interior_energetics.accretion_start``).

The rock, the iron and the P-S tables are toys with closed forms: constant heat capacities, a heat
of melting, and T = T_1bar (P / 1 bar)^k at constant entropy. The structure solver is a toy planet
whose radius grows with the mean mantle temperature. The melting curve is the one of the run.

Invariants:
- The heat of the start equals the heat that the planet keeps.
- Structure, core table and energetics lie on 1 isentrope, for each ``tsurf_init``.
- The surface temperature grows with each source of heat.
- No later structure solve changes the start temperature.
"""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from proteus.config import read_config_object
from proteus.interior_energetics import accretion_start
from proteus.interior_energetics import wrapper as wmod
from proteus.interior_energetics.common import InitialConditionError, compute_initial_entropy
from proteus.interior_struct import zalmoxis as zmod
from proteus.interior_struct.common import initial_surface_temperature
from proteus.utils.constants import M_earth
from proteus.utils.coupler import ZeroHelpfileRow

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

ROOT = Path(__file__).parents[2]
CMF = 0.32
C_FE, C_SOL, C_LIQ = 800.0, 1200.0, 1700.0  # heat capacities [J/kg/K]
T_MELT = 1831.013  # liquidus of the run at 1 bar [K]
L_ROCK = 7.0e5  # heat of melting at the liquidus [J/kg]
K_AD = 0.065  # d ln T / d ln P of the toy isentrope
S_END = 4200.0  # last entropy of the toy tables [J/kg/K], 4933 K at 1 bar
P_TABLE = 1.0e12


def _write_table(path, T, h, s):
    """1 bar row of a PALEOS table with enthalpy ``h`` [J/kg] and entropy ``s`` [J/kg/K]."""
    rho = 4000.0
    rows = (
        f'{1e5:.8e} {t:.12e} {rho} {hi - 1e5 / rho:.12e} {si:.12e} 1.0 1.0 1.0 0.3 solid\n'
        for t, hi, si in zip(T, h, s)
    )
    path.write_text('# synthetic\n' + ''.join(rows))
    return str(path)


@pytest.fixture(scope='module')
def tables(tmp_path_factory):
    """Iron, solid rock and liquid rock with constant heat capacities."""
    folder = tmp_path_factory.mktemp('tables')
    T = np.geomspace(100.0, 5500.0, 900)
    cold, hot = T[T < 2400], T[T > 1000]
    offset = (C_SOL - C_LIQ) * T_MELT + L_ROCK
    return (
        _write_table(folder / 'iron.dat', T, C_FE * T, C_FE * np.log(T)),
        _write_table(folder / 'solid.dat', cold, C_SOL * cold, C_SOL * np.log(cold)),
        _write_table(folder / 'liquid.dat', hot, C_LIQ * hot + offset, C_LIQ * np.log(hot)),
    )


def _enthalpy(T, solidus=0.8 * T_MELT, liquidus=T_MELT, cmf=CMF):
    """Closed form of the enthalpy of the toy planet at 1 bar [J/kg]."""
    solid, liquid = C_SOL * T, C_LIQ * (T - T_MELT) + C_SOL * T_MELT + L_ROCK
    melt = np.clip((T - solidus) / (liquidus - solidus), 0.0, 1.0)
    return cmf * C_FE * T + (1 - cmf) * ((1 - melt) * solid + melt * liquid)


class ToyEOS:
    """P-S tables with T = 300 K exp(S / 1500) (P / 1 bar)^K_AD, valid up to S_END and P_TABLE."""

    P_max, S_max = P_TABLE, 9000.0

    def __init__(self):
        ends = SimpleNamespace(ends=lambda P: (0.0, S_END))
        self.domain = SimpleNamespace(melt=ends, lookup_distances=self._distances)

    @staticmethod
    def _distances(eos, P, S):
        return np.maximum(np.broadcast_to(S, np.shape(P)) - S_END, 0.0), None, None

    def temperature_scalar(self, P, S):
        return 300.0 * np.exp(S / 1500.0) * (P / 1e5) ** K_AD

    def entropy_at_temperature(self, P, T):
        return 1500.0 * np.log(T / 300.0 / (P / 1e5) ** K_AD)


class ToyPlanet:
    """Stand-in of ``zalmoxis_solver``: takes T(r) of the last structure, so the profile converges
    over several solves; the hotter the mantle, the larger the planet. With ``at_pressure`` its
    nodes take the temperature function at their new pressures, as in a solve without JAX."""

    def __init__(self):
        self.calls, self.fail_from, self.drift, self.mass_miss = [], np.inf, 0.0, 0.0
        self.node_error, self.mass_jump, self.at_pressure = 0.0, 0.0, False

    def __call__(self, config, outdir, hf_row, num_spider_nodes=0, **kwargs):
        self.calls.append(dict(kwargs, T_start=hf_row.get('T_surface_initial')))
        if len(self.calls) >= self.fail_from:
            raise RuntimeError('toy solve failed')
        if (kwargs.get('newton_tol') or 1.0) < self.mass_jump:
            raise RuntimeError('no radius gives the mass within the tolerance')
        target = zmod.load_zalmoxis_configuration(config, hf_row)
        T_surf, arrays = target['surface_temperature'], kwargs.get('temperature_arrays')
        r_T = arrays or (np.array([3.0e6, 6.0e6]), np.array([2.2 * T_surf, T_surf]))
        mean = float(np.mean(r_T[1])) + self.drift * len(self.calls)
        R = 6.4e6 * (1 + 3e-5 * (mean - 3000.0))
        r = np.linspace(0.54 * R, R, 40)
        P_cmb = 1.4e11 * (6.4e6 / R) ** 4 * target['planet_mass'] / M_earth
        P = np.linspace(P_cmb, 1e5, 40)
        T = np.interp(r, *r_T)
        if self.at_pressure and 'temperature_function' in kwargs:
            T = np.array([kwargs['temperature_function'](x, p) for x, p in zip(r, P)])
        T[20] += self.node_error
        path = Path(outdir) / 'data' / 'zalmoxis_output.dat'
        np.savetxt(path, np.c_[r, P, np.full(40, 4e3), np.full(40, 9.8), T])
        mass = target['planet_mass']
        hf_row.update(
            M_int=mass * (1 + self.mass_miss + self.mass_jump), M_int_target=mass, R_int=R
        )
        hf_row.update(
            M_core=target['core_mass_target'], R_core=r[0], P_cmb=P_cmb, P_center=4e11
        )
        return r[0], None


@pytest.fixture(scope='module')
def config_file():
    """All options, with the accretion start of a planet of iron and MgSiO3."""
    config = read_config_object(str(ROOT / 'input' / 'all_options.toml'))
    config.planet.temperature_mode = 'accretion'
    config.planet.mass_tot = 1.0
    config.interior_struct.core_frac = CMF
    config.interior_struct.zalmoxis.mantle_eos = 'PALEOS:MgSiO3'
    return config


@pytest.fixture
def world(tmp_path, monkeypatch, tables, config_file):
    """The configuration, the row, the toy tables and the toy planet of 1 test."""
    iron, solid, liquid = tables
    registry = {'PALEOS:iron': {'eos_file': iron}}
    monkeypatch.setattr(zmod, 'load_zalmoxis_material_dictionaries', lambda: registry)
    monkeypatch.setattr(zmod, 'resolve_2phase_mgsio3_paths', lambda *a, **k: (solid, liquid))
    monkeypatch.setattr(
        zmod,
        'generate_spider_tables',
        lambda *a: dict.fromkeys(('eos_dir', 'solidus_path', 'liquidus_path'), 'tables'),
    )
    planet, eos = ToyPlanet(), ToyEOS()
    monkeypatch.setattr(zmod, 'zalmoxis_solver', planet)
    for module in ('common', 'wrapper'):
        monkeypatch.setattr(
            f'proteus.interior_energetics.{module}._load_entropy_eos', lambda d: eos
        )
    anchors = []
    monkeypatch.setattr(
        wmod, '_structure_core_table', lambda c, i, row, anchor: anchors.append(anchor)
    )
    monkeypatch.setattr(wmod, 'run_interior', lambda *a, **k: None)
    (tmp_path / 'data').mkdir()
    row = ZeroHelpfileRow()
    row['T_eqm'] = 280.0
    return SimpleNamespace(
        config=copy.deepcopy(config_file),
        row=row,
        eos=eos,
        planet=planet,
        anchors=anchors,
        outdir=str(tmp_path),
        dirs={},
    )


def _start(world, **kwargs):
    """The first structure of a run."""
    wmod.determine_interior_radius_with_zalmoxis(
        world.dirs, world.config, None, world.row, world.outdir, **kwargs
    )
    return world.row


def _kept(mass, f_a=0.04, f_d=0.50, cmf=CMF):
    from zalmoxis.energetics import retained_heat

    return sum(retained_heat(mass, cmf, f_a, f_d))


@pytest.mark.physics_invariant
def test_the_start_holds_the_heat_that_the_planet_keeps(world):
    """The rock of 1 Earth mass melts; the start without its heat of melting is 180 K hotter."""
    row = _start(world)
    T_surf, kept = row['T_surface_initial'], _kept(M_earth)
    assert _enthalpy(T_surf) - _enthalpy(280.0) == pytest.approx(kept, rel=1e-4)
    dry = 280.0 + kept / (CMF * C_FE + (1 - CMF) * C_SOL)
    assert dry - T_surf > 180.0
    parts = [row['DeltaT_accretion'], row['DeltaT_differentiation']]
    assert 280.0 + sum(parts) == pytest.approx(T_surf, rel=1e-12)
    assert parts[0] / parts[1] == pytest.approx(
        _kept(M_earth, f_d=0) / _kept(M_earth, 0), rel=1e-9
    )
    assert row['T_surf_accr'] == T_surf
    assert row['U_grav_diff'] > row['U_grav_undiff'] > 2.0e32


@pytest.mark.physics_invariant
def test_each_start_closes_the_heat_or_names_the_end_of_the_tables(tables, config_file):
    """Over all masses, orbits and shares: the heat closes and no start is colder than star light,
    or the run stops because the tables end. A start below 100 K counts as 100 K."""
    pytest.importorskip('hypothesis')
    from hypothesis import example, given, settings
    from hypothesis import strategies as st

    @settings(max_examples=60, deadline=None)
    @given(
        mass=st.floats(0.05, 10.0),
        T_eqm=st.floats(3.0, 2500.0),
        f_a=st.floats(0.0, 0.2),
        f_d=st.floats(0.0, 1.0),
    )
    @example(mass=1.0, T_eqm=280.0, f_a=0.0, f_d=0.0)
    @example(mass=1.0, T_eqm=40.0, f_a=0.0, f_d=0.0)
    @example(mass=10.0, T_eqm=2500.0, f_a=0.2, f_d=1.0)
    @example(mass=1.0, T_eqm=1894.0, f_a=1e-40, f_d=0.0)
    def check(mass, T_eqm, f_a, f_d):
        config = copy.deepcopy(config_file)
        config.planet.mass_tot, config.planet.f_accretion, config.planet.f_differentiation = (
            mass,
            f_a,
            f_d,
        )
        row = dict(ZeroHelpfileRow(), T_eqm=T_eqm)
        kept, T_low = _kept(mass * M_earth, f_a, f_d), max(T_eqm, 100.0)
        room = _enthalpy(300 * np.exp(S_END / 1500)) - _enthalpy(T_low)
        iron, solid, liquid = tables
        with (
            patch.object(zmod, 'load_zalmoxis_material_dictionaries') as registry,
            patch.object(zmod, 'resolve_2phase_mgsio3_paths', return_value=(solid, liquid)),
        ):
            registry.return_value = {'PALEOS:iron': {'eos_file': iron}}
            if kept > room * (1 + 1e-3):
                with pytest.raises(
                    InitialConditionError, match='above the end of the tables at 4933 K'
                ):
                    accretion_start.set_start_temperature(config, row, ToyEOS())
                assert row['T_surface_initial'] == 0.0
            elif kept < room * (1 - 1e-3):
                accretion_start.set_start_temperature(config, row, ToyEOS())
                T_surf = row['T_surface_initial']
                assert _enthalpy(T_surf) - _enthalpy(T_low) == pytest.approx(
                    kept, rel=2e-4, abs=20.0
                )
                assert T_surf >= T_low and row['DeltaT_accretion'] >= 0.0
                warming = row['DeltaT_accretion'] + row['DeltaT_differentiation']
                assert T_low + warming == pytest.approx(T_surf, rel=1e-12)

    check()


@pytest.mark.physics_invariant
def test_structure_core_and_energetics_start_on_one_isentrope(world):
    """The first solve starts at the surface temperature, the others on the isentrope through it,
    until the profile of the structure is within 1 K of it. The energetics take its entropy."""
    row = _start(world)
    S = compute_initial_entropy(world.config, row, spider_eos_dir='tables')
    P, T = np.loadtxt(world.outdir + '/data/zalmoxis_output.dat', usecols=(1, 4), unpack=True)
    isentrope = row['T_surface_initial'] * (P / 1e5) ** K_AD
    np.testing.assert_allclose(T, isentrope, atol=accretion_start.T_PROFILE_ATOL)
    assert world.eos.temperature_scalar(1e5, S) == pytest.approx(row['T_surface_initial'])
    T_cmb = row['T_surface_initial'] * (row['P_cmb'] / 1e5) ** K_AD
    assert world.anchors[-1] == pytest.approx(T_cmb, abs=accretion_start.T_PROFILE_ATOL)
    assert row['DeltaT_adiabat'] == pytest.approx(T_cmb - row['T_surface_initial'], rel=1e-9)
    first, *others = world.planet.calls
    assert 'temperature_function' not in first and len(others) > 1
    assert {call['newton_tol'] for call in others} == {accretion_start.MASS_RTOL}
    assert {call['T_start'] for call in world.planet.calls} == {row['T_surface_initial']}


@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['aragog', 'dummy', 'boundary', 'spider'])
def test_the_start_does_not_depend_on_tsurf_init(world, module):
    """``tsurf_init`` of 1000 K and of 8000 K give the same start, for each energetics module."""
    world.config.interior_energetics.module = module
    rows = []
    for tsurf in (1000.0, 8000.0):
        world.config.planet.tsurf_init = tsurf
        world.row = dict(ZeroHelpfileRow(), T_eqm=280.0)
        rows.append(_start(world))
        assert initial_surface_temperature(world.config, world.row) < 3000.0
    assert rows[0] == rows[1]
    assert rows[0]['T_surface_initial'] > 1500.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('mzf', [0.8, 0.95], ids=['default', 'narrow'])
def test_the_start_follows_the_melting_curve_of_the_run(world, monkeypatch, mzf):
    """At 0.6 Earth masses the start is partly molten. A liquidus 300 K lower melts more rock with
    the same heat, so the start is colder, also with a narrow melting interval."""
    world.config.planet.mass_tot = 0.6
    world.config.interior_struct.zalmoxis.mushy_zone_factor = mzf
    paleos = _start(world)['T_surface_initial']
    liquidus = T_MELT - 300.0

    def lower(*args, **kwargs):
        return None, lambda P: np.full(np.shape(P), liquidus)

    monkeypatch.setattr('zalmoxis.melting_curves.get_solidus_liquidus_functions', lower)
    second = _start(world)['T_surface_initial']
    assert paleos - second > 50.0
    for start, end in ((paleos, T_MELT), (second, liquidus)):
        assert start > mzf * end
        kept = _kept(0.6 * M_earth) + _enthalpy(280.0)
        assert _enthalpy(start, mzf * end, end) == pytest.approx(kept, rel=1e-4)


def test_a_planet_too_large_for_the_tables_stops_before_its_structure_is_solved(world):
    """The error names the mass, the temperature that the heat would give and the table end."""
    world.config.planet.mass_tot = 9.0
    with pytest.raises(InitialConditionError) as err:
        _start(world)
    for text in ("temperature_mode = 'accretion'", '9.000 Earth masses', 'end of the tables'):
        assert text in str(err.value)
    assert '4933 K' in str(err.value)
    assert world.planet.calls == [] and world.row['T_surface_initial'] == 0.0


def test_a_failed_solve_on_the_isentrope_stops_the_run(world):
    """A start on the profile of the solve before would put structure and energetics on 2 profiles."""
    world.planet.fail_from = 3
    with pytest.raises(RuntimeError, match='structure solve 2 on the isentrope failed'):
        _start(world)
    assert len(world.planet.calls) == 3


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'fault, value, miss',
    [('drift', 200.0, r'[\d.]+'), ('node_error', 1.5, '1.5'), ('node_error', np.nan, 'nan')],
    ids=['drift', 'one_node', 'nan'],
)
def test_a_start_that_does_not_converge_stops_the_run(world, fault, value, miss):
    """A structure that grows with every solve never meets the isentrope of its pressures, and 1
    node off the isentrope or without a temperature is enough to refuse a structure."""
    setattr(world.planet, fault, value)
    with pytest.raises(RuntimeError, match=f'is {miss} K off the isentrope after 15 solves'):
        _start(world)
    assert len(world.planet.calls) == 1 + accretion_start.MAX_STRUCTURE_SOLVES


@pytest.mark.physics_invariant
@pytest.mark.parametrize('at_pressure', [False, True], ids=['profile', 'function'])
def test_the_core_of_the_start_begins_on_the_isentrope_at_its_own_boundary(world, at_pressure):
    """A solve that evaluates the isentrope at its new pressures puts every mantle node on it at
    once, while the core still has the temperature at the boundary of the structure before."""
    world.planet.at_pressure = at_pressure
    row = _start(world)
    S = accretion_start.start_entropy(row, world.eos)
    boundary = world.eos.temperature_scalar(row['P_cmb'], S)
    assert abs(world.anchors[0] - boundary) > 10.0
    assert abs(world.anchors[-1] - boundary) < accretion_start.T_PROFILE_ATOL
    assert row['T_surface_initial'] + row['DeltaT_adiabat'] == pytest.approx(boundary)


@pytest.mark.physics_invariant
def test_the_core_starts_on_the_isentrope_when_the_structure_before_gives_no_profile(
    world, monkeypatch
):
    """The solve then has no mantle profile to take the core temperature from, and still gets it."""
    monkeypatch.setattr(wmod, '_sample_adiabat_temperature_arrays', lambda *a: None)
    world.planet.at_pressure = True
    row = _start(world)
    assert len(world.anchors) == len(world.planet.calls) - 1 > 0
    assert world.anchors[-1] == pytest.approx(row['T_surface_initial'] + row['DeltaT_adiabat'])


@pytest.mark.physics_invariant
@pytest.mark.parametrize('T_eqm', [280.0, 1700.0])
def test_a_planet_that_keeps_no_heat_starts_at_the_temperature_of_star_light(world, T_eqm):
    """Both shares are 0. The start then holds only the error of the entropy that the tables give
    for a temperature, here 1e-5 J/kg/K, and it passes."""
    world.config.planet.f_accretion = world.config.planet.f_differentiation = 0.0
    world.row['T_eqm'] = T_eqm
    exact = world.eos.entropy_at_temperature
    world.eos.entropy_at_temperature = lambda P, T: exact(P, T) + 1e-5
    row = _start(world)
    assert row['T_surface_initial'] == pytest.approx(T_eqm, rel=1e-9)
    assert row['DeltaT_accretion'] == pytest.approx(0.0, abs=1e-6)
    assert row['DeltaT_adiabat'] > 100.0


@pytest.mark.physics_invariant
def test_the_start_accepts_the_small_jumps_of_the_structure_mass(world):
    """The mass of a solved structure jumps by up to 9e-7 of it between radii that differ by 1 cm,
    so a solve cannot count on a tighter tolerance. The start accepts such a jump."""
    world.planet.mass_jump = 9e-7
    row = _start(world)
    assert row['M_int'] / row['M_int_target'] - 1.0 == pytest.approx(9e-7, rel=1e-6)
    assert row['T_surface_initial'] > 1500.0


@pytest.mark.physics_invariant
def test_the_solves_of_the_start_end_with_the_check_of_its_invariants(world):
    """A structure 3e-6 off its mass passes every solve, and the check at the end refuses it."""
    world.planet.mass_miss = 3e-6
    with pytest.raises(RuntimeError, match='misses its target mass by 3.00e-06, limit 1e-06'):
        _start(world)
    assert len(world.planet.calls) > 2 and world.row['DeltaT_adiabat'] == 0.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'edit, error, message',
    [
        ({'entropy': 0.5}, RuntimeError, 'the start holds .* and the planet keeps'),
        ({'entropy': -0.5}, RuntimeError, 'the start holds .* and the planet keeps'),
        ({'entropy': np.nan}, RuntimeError, 'the start holds nan'),
        ({'M_int': 3e-6}, RuntimeError, 'misses its target mass by 3.00e-06, limit 1e-06'),
        ({'M_int': np.nan}, (RuntimeError, ValueError), 'nan'),
        ({'P': 1.1 * P_TABLE}, InitialConditionError, 'leaves the P-S tables'),
        ({'S_END': 100.0}, InitialConditionError, 'leaves the P-S tables'),
    ],
    ids=['heat+', 'heat-', 'heat-nan', 'mass', 'mass-nan', 'pressure', 'entropy'],
)
def test_a_start_that_breaks_an_invariant_stops_the_run(
    world, monkeypatch, edit, error, message
):
    """Each invariant alone: heat (0.5 J/kg/K is 3.5e-4 of it), mass, pressure and entropy range.
    The check changes no value of the row."""
    row = _start(world)
    S = accretion_start.start_entropy(row, world.eos)
    P = np.array([row['P_cmb'], 1e5])
    accretion_start.check_start(world.config, row, world.eos, S, P)
    row['M_int'] *= 1.0 + edit.get('M_int', 0.0)
    if 'S_END' in edit:
        monkeypatch.setitem(globals(), 'S_END', edit['S_END'])
    S += edit.get('entropy', 0.0)
    P[0] = edit.get('P', P[0])
    before = dict(row)
    with pytest.raises(error, match=message):
        accretion_start.check_start(world.config, row, world.eos, S, P)
    assert row == before


@pytest.mark.physics_invariant
def test_tables_without_a_window_end_at_their_last_entropy(world):
    """P-S tables without validity masks have no ``domain``: the start then takes ``S_max``."""
    world.eos.domain = None
    assert accretion_start._last_temperature(world.eos) == pytest.approx(300 * np.exp(6.0))
    T_surf = _start(world)['T_surface_initial']
    assert _enthalpy(T_surf) - _enthalpy(280.0) == pytest.approx(_kept(M_earth), rel=1e-4)


@pytest.mark.physics_invariant
def test_the_equilibration_loop_solves_the_start_of_each_composition(world):
    """The volatiles take mass from rock and iron, so the planet keeps less heat; the loop ends on
    the start that closes for the last composition."""
    dry = _start(world)['T_surface_initial']

    def inventories(dirs, config, row):
        row['H_kg_total'] = 0.05 * M_earth

    with (
        patch(
            'proteus.outgas.wrapper.calc_target_elemental_inventories', side_effect=inventories
        ),
        patch('proteus.outgas.wrapper.run_outgassing'),
    ):
        wmod.equilibrate_initial_state(world.dirs, world.config, world.row, world.outdir)
    row = world.row
    assert row['M_int'] < 0.96 * M_earth
    share = row['M_core'] / row['M_int']
    ends = np.array([280.0, row['T_surface_initial']])
    heat = np.diff(_enthalpy(ends, cmf=share))[0]
    assert row['T_surface_initial'] < dry - 20.0
    assert heat == pytest.approx(_kept(row['M_int'], cmf=share), rel=1e-4)
    assert 'temperature_function' in world.planet.calls[-1]


@pytest.mark.physics_invariant
def test_the_structure_after_an_impact_keeps_the_start_temperature(world):
    """The solve after a giant impact has a heavier planet; the start values of the row stay, and
    the internal profile of that solve starts at them."""
    before = dict(_start(world))
    world.config.planet.mass_tot = 1.3
    n = len(world.planet.calls)
    row = _start(world, thermal_solve=False)
    keys = (
        'T_surface_initial',
        'T_surf_accr',
        'DeltaT_accretion',
        'DeltaT_adiabat',
        'U_grav_diff',
    )
    assert {k: row[k] for k in keys} == {k: before[k] for k in keys}
    assert row['M_int'] > 1.29 * M_earth and len(world.planet.calls) == n + 1
    anchor = zmod._resolve_zalmoxis_anchor_temperatures(world.config, row, 'accretion')
    assert anchor[1] == before['T_surface_initial'] != world.config.planet.tsurf_init


def test_the_start_entropy_needs_the_tables_of_the_energetics(config_file, tmp_path):
    """Without a table directory there is no fallback entropy: the run stops."""
    row = {'T_surface_initial': 2000.0}
    for folder in (None, str(tmp_path / 'none')):
        with pytest.raises(FileNotFoundError, match='table directory not found'):
            compute_initial_entropy(config_file, row, spider_eos_dir=folder)
    assert row == {'T_surface_initial': 2000.0}


@pytest.mark.physics_invariant
@pytest.mark.parametrize('start', [0.0, np.nan, -5.0, np.inf])
def test_a_row_without_a_start_temperature_gives_no_entropy(world, start):
    """The tables would give the entropy of their coldest or their hottest rock for such a row."""
    world.row['T_surface_initial'] = start
    with pytest.raises(InitialConditionError, match='T_surface_initial'):
        compute_initial_entropy(world.config, world.row, spider_eos_dir='tables')
    world.row['T_surface_initial'] = 1900.0
    entropy = compute_initial_entropy(world.config, world.row, spider_eos_dir='tables')
    assert world.eos.temperature_scalar(1e5, entropy) == pytest.approx(1900.0)


@pytest.mark.parametrize('start, expected', [(1900.0, 1900.0), (0.0, 3200.0), (None, 3200.0)])
def test_the_initial_surface_temperature_is_that_of_the_accretion_start_when_there_is_one(
    start, expected
):
    """Zero, the value of every other start mode, and a row without the key give ``tsurf_init``."""
    config = SimpleNamespace(planet=SimpleNamespace(tsurf_init=3200.0))
    row = {} if start is None else {'T_surface_initial': start}
    assert initial_surface_temperature(config, row) == pytest.approx(expected, rel=1e-15)
    assert initial_surface_temperature(config, None) == pytest.approx(3200.0, rel=1e-15)
