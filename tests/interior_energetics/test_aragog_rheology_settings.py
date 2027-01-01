"""Settings of the Arrhenius viscosity law of solid rock, from the config file to Aragog.

Sources under test: ``interior_energetics.aragog.rheology`` of ``proteus.config`` (fields
``g_homologous``, ``t_sol_0`` and ``arrhenius_t_ref``) and ``solid_rheology_kwargs`` of
``proteus.interior_energetics.aragog_phase``, on the NumPy and on the JAX path.

The law is eta = 10**solid_log10visc * exp(g (T_sol(P) / T - t_sol_0 / arrhenius_t_ref)).
Invariants: with ``t_sol_0 = arrhenius_t_ref`` the viscosity at the local solidus is
``10**solid_log10visc`` at every pressure; it rises when the rock cools; a config without the
fields gives the parameters and the viscosity of the Aragog defaults, bit for bit.
"""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

pytest.importorskip('hypothesis')

from aragog.rheology import SolidRheologyParams  # noqa: E402
from hypothesis import example, given  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.config import read_config_object  # noqa: E402
from proteus.config._interior import Rheology  # noqa: E402
from proteus.interior_energetics.aragog_phase import (  # noqa: E402
    build_jax_phase_params,
    solid_rheology_kwargs,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]

MINIMAL = Path(__file__).parents[2] / 'input' / 'minimal.toml'
CONFIG = read_config_object(MINIMAL)
LAW = {'g_homologous': 13.18, 't_sol_0': 1464.8, 'arrhenius_t_ref': 1464.8}
FIELDS = tuple(LAW)
FRACTIONS = (1.0, 0.9, 0.8)  # temperature over the local solidus
S_SOL, S_LIQ = 2000.0, 3000.0  # entropy of the test solidus and liquidus [J/kg/K]


def _config(folder, rheology):
    """Load a config file with the ``rheology`` table and the SPIDER structure (no mesh file)."""
    lines = '\n'.join(f'    {key} = {value}' for key, value in rheology.items())
    path = folder / 'user.toml'
    path.write_text(
        MINIMAL.read_text()
        + "\n[interior_struct]\n    module = 'spider'\n    core_frac_mode = 'radius'\n"
        '    core_density = 10738.0\n    core_heatcap = 880.0\n'
        "    melting_dir = 'Monteux-600'\n    eos_dir = 'WolfBower2018_MgSiO3'\n"
        '[interior_energetics]\n    solid_log10visc = 18.0\n'
        f'[interior_energetics.aragog.rheology]\n{lines}\n'
    )
    return read_config_object(path)


def _solidus(pressure):
    """Solidus temperature [K] of the test tables at a pressure [Pa]."""
    return 1464.8 + 1.5e-8 * pressure


def _write_tables(folder):
    """Write P-S tables with T = _solidus(P) * S / S_SOL, which linear interpolation keeps exact."""
    p, s = np.meshgrid(np.linspace(0.0, 4.0e11, 5), np.linspace(1000.0, 4000.0, 7))
    slope = 1.5e-8 * s / S_SOL  # dT/dP at constant entropy [K/Pa]
    values = {
        'temperature': _solidus(p) * s / S_SOL,
        'density': np.full(p.shape, 4500.0),
        'heat_capacity': np.full(p.shape, 1200.0),
        'adiabat_temp_grad': slope,
    }
    folder.mkdir()
    for name, value in values.items():
        rows = np.column_stack([p.ravel(), s.ravel(), value.ravel()])
        for phase, factor in (('solid', 1.0), ('melt', 0.9 if name == 'density' else 1.0)):
            header = f'5 {p.shape[1]} {p.shape[0]}\n\n\n\n1.0 1.0 {factor}'
            np.savetxt(folder / f'{name}_{phase}.dat', rows, header=header, fmt='%.17g')
    for name, entropy in (('solidus', S_SOL), ('liquidus', S_LIQ)):
        rows = np.column_stack([p[0], np.full(p.shape[1], entropy)])
        header = f'5 {p.shape[1]}\n\n\n\n1.0 1.0'
        np.savetxt(folder / f'{name}_P-S.dat', rows, header=header, fmt='%.17g')


def _table_solver(folder, config):
    """Build and initialise the Aragog solver on the test tables."""
    from proteus.interior_energetics.aragog import AragogRunner
    from tests.interior_energetics.test_aragog import _seed_lookup_tables

    tables = folder / 'tables'
    _write_tables(tables)
    _seed_lookup_tables(folder)
    hf_row = {
        'R_int': 6.371e6, 'R_core': 3.48e6, 'M_core': 1.9e24, 'gravity': 9.81,
        'T_magma': 3000.0, 'T_eqm': 255.0, 'F_atm': 100.0,
    }  # fmt: skip
    interior_o = MagicMock(tides=np.zeros(config.interior_energetics.num_levels - 1))
    interior_o._spider_eos_dir = str(tables)
    with patch('proteus.interior_energetics.aragog.FWL_DATA_DIR', folder):
        AragogRunner.setup_solver(config, hf_row, interior_o, str(folder))
    solver = interior_o.aragog_solver
    solver.initialize()
    return solver


def _viscosities(folder, config):
    """Solid viscosity [Pa s] at T = f * T_sol(P), per f in FRACTIONS and per mesh node.

    ``AragogRunner.setup_solver`` builds the real Aragog solver from ``config``; its phase
    evaluator gives the NumPy values and ``evaluate_phase`` with the built PhaseParams the JAX
    values, at the pressures of the mesh.
    """
    from aragog.jax.eos import EntropyEOS_JAX
    from aragog.jax.phase import evaluate_phase

    tables = folder / 'tables'
    solver = _table_solver(folder, config)
    node = solver.state.phase_basic
    pressure = np.asarray(node.pressure, dtype=float).ravel()
    assert pressure.min() >= 0.0 and pressure.max() > 1.0e11  # the mesh spans a mantle
    eos, params = EntropyEOS_JAX(tables), build_jax_phase_params(config)
    numpy_path, jax_path = [], []
    for fraction in FRACTIONS:
        entropy = np.full(pressure.size, fraction * S_SOL)
        node.set_entropy(entropy)
        node.update()
        np.testing.assert_allclose(
            np.ravel(node.temperature()), fraction * _solidus(pressure), rtol=1e-12
        )
        numpy_path.append(np.ravel(node.eta_diff()).copy())
        jax_path.append(np.asarray(evaluate_phase(eos, params, pressure, entropy).eta_diff))
    return np.array(numpy_path), np.array(jax_path)


@pytest.mark.physics_invariant
def test_the_config_law_gives_its_viscosity_at_the_solidus_and_below(tmp_path):
    """The law with g = 13.18 and T_ref = T_sol,0 = 1464.8 K gives 1e18 Pa s at the local
    solidus and 27.0e18 Pa s at 0.8 T_sol, at every pressure of the mesh, on both paths. The
    Aragog defaults, which a dropped field leaves in place, give 22.8 and 437 times as much."""
    config = _config(tmp_path, {'enabled': 'true', **LAW})
    for path in _viscosities(tmp_path, config):
        want = [1.0e18, 1.0e18 * math.exp(13.18 / 9.0), 1.0e18 * math.exp(13.18 / 4.0)]
        np.testing.assert_allclose(path, np.outer(want, np.ones(path.shape[1])), rtol=1e-9)
        assert path[2, 0] == pytest.approx(27.0e18, rel=2e-3)
        assert np.all(np.diff(path, axis=0) > 0)  # colder rock is stiffer
    default = 1.0e18 * np.exp(25.0 * (1.0 / np.array([1.0, 0.8]) - 1400.0 / 1600.0))
    assert np.all(default / [1.0e18, 27.0e18] > 20.0)


@pytest.mark.physics_invariant
def test_the_two_reference_temperatures_keep_their_places(tmp_path):
    """With t_sol_0 = 1500 K and T_ref = 1600 K the viscosity at each node is that of the formula
    on both paths. The formula with the 2 temperatures swapped is off by a factor above 5."""
    g, t_sol_0, t_ref = 13.18, 1500.0, 1600.0
    law = {'g_homologous': g, 't_sol_0': t_sol_0, 'arrhenius_t_ref': t_ref}
    config = _config(tmp_path, {'enabled': 'true', **law})
    want = 1.0e18 * np.exp(g * (1.0 / np.array(FRACTIONS) - t_sol_0 / t_ref))
    for path in _viscosities(tmp_path, config):
        np.testing.assert_allclose(path, np.outer(want, np.ones(path.shape[1])), rtol=1e-9)
    assert math.exp(g * (t_ref / t_sol_0 - t_sol_0 / t_ref)) > 5.0


@pytest.mark.physics_invariant
def test_a_config_without_the_fields_keeps_the_aragog_law_bit_for_bit(tmp_path):
    """With the rheology on and no other field set, the parameters are the Aragog defaults and
    the viscosity of both paths is that of a solver which gets ``SolidRheologyParams()``."""
    from proteus.interior_energetics import aragog, aragog_phase

    config = _config(tmp_path, {'enabled': 'true'})
    default = {'rheology': SolidRheologyParams(enabled=True)}
    assert solid_rheology_kwargs(config) == default
    from_config = _viscosities(tmp_path, config)
    (tmp_path / 'direct').mkdir()
    with (
        patch.object(aragog, 'solid_rheology_kwargs', return_value=default),
        patch.object(aragog_phase, 'solid_rheology_kwargs', return_value=default),
    ):
        direct = _viscosities(tmp_path / 'direct', config)
    for got, want in zip(from_config, direct, strict=True):
        assert got.tobytes() == want.tobytes()
        assert np.all(got > 0) and np.all(np.diff(got, axis=0) > 0)


def test_the_proteus_defaults_are_the_aragog_defaults():
    """Every field of the config table that Aragog has too holds the Aragog default."""
    config, aragog = Rheology(), SolidRheologyParams()
    for name in (*FIELDS, 'mlt_bottom_slope'):
        assert getattr(config, name) == getattr(aragog, name)
    assert [getattr(config, name) for name in FIELDS] == pytest.approx([25.0, 1400.0, 1600.0])


@pytest.mark.parametrize('name', FIELDS)
@given(value=st.floats(allow_nan=True, allow_infinity=True) | st.integers(-10, 10**6))
@example(value=5e-324)
@example(value=1.7976931348623157e308)
@example(value=10**400)
@example(value=math.nan)
def test_a_law_field_is_a_positive_finite_number(name, value):
    """A number above 0 and finite is kept, an int as a float; 0, a negative number, NaN, the
    infinities and an int that no float holds raise an error with the name of the field."""
    if 0 < value <= 1.7976931348623157e308:
        kept = getattr(Rheology(enabled=True, **{name: value}), name)
        assert kept == value and type(kept) is float
    else:
        with pytest.raises(ValueError, match=name):
            Rheology(enabled=True, **{name: value})


@pytest.mark.parametrize('name', FIELDS)
@pytest.mark.parametrize('value', [True, False, None, '1500.0', [1500.0]])
def test_a_law_field_that_is_not_a_number_is_refused(name, value):
    """A bool, which Python counts as an int, None, a string and a list raise an error with the
    name of the field, also without a config file."""
    with pytest.raises((TypeError, ValueError), match=name):
        Rheology(enabled=True, **{name: value})
    assert getattr(Rheology(enabled=True, **{name: 1500}), name) == 1500


@pytest.mark.parametrize('name', FIELDS)
@pytest.mark.parametrize('value', ['true', '"1500.0"', '[1500.0]', 'nan', 'inf', '0', '-1.0'])
def test_a_config_file_refuses_a_bad_law_field(tmp_path, name, value):
    """A TOML bool, string, array, NaN, infinity, 0 or a negative number stops the load with
    the name of the field; the same file with a number loads."""
    with pytest.raises(ValueError, match=rf'aragog\.rheology\.{name}: '):
        _config(tmp_path, {'enabled': 'true', name: value})
    config = _config(tmp_path, {'enabled': 'true', name: 1500})
    assert getattr(config.interior_energetics.aragog.rheology, name) == 1500


@pytest.mark.parametrize('name', FIELDS)
def test_a_law_field_with_the_rheology_off_is_refused(tmp_path, name):
    """With the rheology off the solid viscosity is constant, so a law value that the run would
    ignore stops the load, and the message names the field and the switch. The default value,
    which the record of every run holds, loads."""
    with pytest.raises(ValueError, match=rf'rheology\.{name} = {LAW[name]} needs') as err:
        _config(tmp_path, {name: LAW[name]})
    assert 'enabled = true' in str(err.value)
    default = getattr(SolidRheologyParams(), name)
    config = _config(tmp_path, {'enabled': 'false', name: default})
    assert solid_rheology_kwargs(config) == {}


@given(
    g=st.floats(1e-3, 1e3),
    t_sol_0=st.floats(1.0, 1e5),
    t_ref=st.floats(1.0, 1e5),
    slope=st.floats(1e-6, 1.0),
)
def test_every_law_reaches_both_paths_unchanged(g, t_sol_0, t_ref, slope):
    """All 4 configured values reach the keyword of the NumPy solid phase and the JAX
    PhaseParams bit for bit, each in its own place, and the rest keep the Aragog defaults."""
    law = dict(g_homologous=g, t_sol_0=t_sol_0, arrhenius_t_ref=t_ref, mlt_bottom_slope=slope)
    CONFIG.interior_energetics.aragog.rheology = Rheology(enabled=True, **law)
    want = SolidRheologyParams(enabled=True, **law)
    assert solid_rheology_kwargs(CONFIG)['rheology'] == want
    assert build_jax_phase_params(CONFIG).rheology == want


@pytest.mark.physics_invariant
@pytest.mark.parametrize('limited', [False, True])
@pytest.mark.parametrize('mode', ['mean', 'local'])
def test_mush_buoyancy_from_toml_to_adiabat(tmp_path, mode, limited):
    """At 25% melt the 2 laws give distinct adiabatic gradients on the same tables."""
    import inspect

    from aragog.jax.eos import EntropyEOS_JAX
    from aragog.jax.phase import evaluate_phase
    from aragog.parser import _PhaseMixedParameters

    from proteus.interior_energetics.aragog_phase import check_solver_buoyancy

    if 'mush_buoyancy' not in inspect.signature(_PhaseMixedParameters).parameters:
        pytest.skip('Requires Aragog with mush_buoyancy')
    _config(tmp_path, {})
    path = tmp_path / 'user.toml'
    with path.open('a') as stream:
        stream.write(
            f"\n[interior_energetics.aragog]\nmush_buoyancy = '{mode}'\n"
            f'separation_follows_temperature = {str(limited).lower()}\n'
        )
    config = read_config_object(path)
    solver = _table_solver(tmp_path, config)
    params = build_jax_phase_params(config)
    check_solver_buoyancy(config, solver=solver, jax_params=params)
    assert params.mush_buoyancy == mode
    assert params.separation_follows_temperature is limited
    assert solver.parameters.energy.separation_follows_temperature is limited
    node = solver.state.phase_basic
    fraction = 0.25
    pressure = np.ravel(node.pressure)
    entropy = np.full(pressure.size, S_SOL + fraction * (S_LIQ - S_SOL))
    node.set_entropy(entropy)
    node.update()
    jax_phase = evaluate_phase(EntropyEOS_JAX(tmp_path / 'tables'), params, pressure, entropy)

    # At fixed pressure the tables give T proportional to S and constant phase densities.
    # Units: delta_t [K], rho [kg/m^3], alpha [1/K], gradients alpha T/Cp [kg K/J].
    rho = 1 / ((1 - fraction) / 4500 + fraction / 4050)
    delta_t = _solidus(pressure) * (S_LIQ - S_SOL) / S_SOL
    alpha_local = rho * (1 / 4050 - 1 / 4500) / delta_t
    alpha_mean = (4500 - 4050) / rho / delta_t

    def coefficient(alpha, reference_entropy):
        """Apply the positive map to expansivity [1/K] and return alpha T/Cp [kg K/J]."""
        positive = 0.5 * (alpha + np.hypot(alpha, 1e-8))
        return positive * delta_t / (S_LIQ - S_SOL) * entropy / reference_entropy

    gradient_local = coefficient(alpha_local, entropy)
    gradient_mean = coefficient(alpha_mean, (S_SOL + S_LIQ) / 2)
    assert np.all(np.abs(gradient_mean / gradient_local - 1) > 0.01)
    expected = gradient_local if mode == 'local' else gradient_mean
    actual = -node.dTdrs() / node.gravitational_acceleration()
    np.testing.assert_allclose(np.ravel(actual), expected, rtol=1e-10)
    jax_value = (
        jax_phase.thermal_expansivity * jax_phase.temperature / jax_phase.flow_heat_capacity
    )
    np.testing.assert_allclose(np.ravel(jax_value), expected, rtol=1e-10)
