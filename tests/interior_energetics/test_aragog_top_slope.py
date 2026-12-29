"""Settings of the top slope of the viscous mixing length, from the config file to Aragog.

Sources under test: ``interior_energetics.aragog.rheology`` of ``proteus.config`` (fields
``s_top_inf`` and ``c_theta``), ``solid_rheology_kwargs`` of
``proteus.interior_energetics.aragog_phase`` and the solver that ``AragogRunner`` builds, on
the NumPy and on the JAX path.

The slope is s_top = s_top_inf + (1 - s_top_inf) exp(-c_theta max(theta, 0)), with theta the
Frank-Kamenetskii parameter of the lid. Invariants: both values reach the solver as the
file gives them; the limits and the defaults are those of Aragog; a smaller slope carries less
heat, and a config file without the fields gives the result of the Aragog defaults, bit for bit.
"""

from __future__ import annotations

import copy
import math
import sys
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
from proteus.interior_energetics.aragog import AragogRunner  # noqa: E402
from proteus.interior_energetics.aragog_phase import (  # noqa: E402
    build_jax_phase_params,
    solid_rheology_kwargs,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]

MINIMAL = Path(__file__).parents[2] / 'input' / 'minimal.toml'
CONFIG = read_config_object(MINIMAL)
PAIR = {'s_top_inf': 0.25, 'c_theta': 0.5}  # both differ from the defaults 0.22 and 0.15
FIELDS = tuple(PAIR)
N_LEVELS = 40  # the smallest mesh that the config takes
S_SOL, S_LIQ = 2000.0, 3000.0  # entropy of the test solidus and liquidus [J/kg/K]


def _config(folder, rheology, backend='numpy'):
    """Load a config file with the ``rheology`` table and the SPIDER structure (no mesh file)."""
    lines = '\n'.join(f'    {key} = {value}' for key, value in rheology.items())
    path = folder / 'user.toml'
    path.write_text(
        MINIMAL.read_text()
        + "\n[interior_struct]\n    module = 'spider'\n    core_frac_mode = 'radius'\n"
        '    core_density = 10738.0\n    core_heatcap = 880.0\n'
        "    melting_dir = 'Monteux-600'\n    eos_dir = 'WolfBower2018_MgSiO3'\n"
        f'[interior_energetics]\n    num_levels = {N_LEVELS}\n    solid_log10visc = 18.0\n'
        f"[interior_energetics.aragog]\n    backend = '{backend}'\n"
        f'[interior_energetics.aragog.rheology]\n{lines}\n'
    )
    return read_config_object(path)


def _write_tables(folder, solidus=None):
    """Write P-S tables with T = T_sol(P) S / S_SOL for a solidus in K on 0 to 400 GPa."""
    if solidus is None:
        solidus = 1464.8 + 1.5e-8 * np.linspace(0.0, 4e11, 5)
    pressure = np.linspace(0.0, 4e11, len(solidus))
    p, s = np.meshgrid(pressure, np.linspace(500.0, 4000.0, 8))
    values = {
        'temperature': solidus * s / S_SOL,
        'density': np.full(p.shape, 4500.0),
        'heat_capacity': np.full(p.shape, 1200.0),
        'adiabat_temp_grad': np.gradient(solidus, pressure) * s / S_SOL,  # K/Pa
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


def _solver(folder, config, solidus=None):
    """Return the initialised Aragog solver that ``AragogRunner`` builds from ``config``."""
    from tests.interior_energetics.test_aragog import _seed_lookup_tables

    tables = folder / 'tables'
    _write_tables(tables, solidus)
    _seed_lookup_tables(folder)
    hf_row = {
        'R_int': 6.371e6, 'R_core': 3.48e6, 'M_core': 1.9e24, 'gravity': 9.81,
        'T_magma': 1400.0, 'T_eqm': 255.0, 'F_atm': 100.0,
    }  # fmt: skip
    interior_o = MagicMock(tides=np.zeros(N_LEVELS - 1), _spider_eos_dir=str(tables))
    with patch('proteus.interior_energetics.aragog.FWL_DATA_DIR', folder):
        AragogRunner.setup_solver(config, hf_row, interior_o, str(folder))
        interior_o.aragog_solver.initialize()
        AragogRunner._maybe_install_jax_cvode_factory(config, interior_o, str(folder))
    return interior_o.aragog_solver


def _held(rheology):
    """The two values of a parameter object of Aragog, in the order of ``FIELDS``."""
    return [getattr(rheology, name) for name in FIELDS]


@pytest.mark.parametrize('backend', ['numpy', 'jax'])
def test_both_values_of_a_config_file_are_at_the_solver(tmp_path, backend):
    """The solver built from a file with both fields holds them: in the evaluator of the NumPy
    right-hand side and in the callback that the JAX path gives to CVODE. The defaults, which a
    dropped field leaves in place, differ in both."""
    config = _config(tmp_path, {'enabled': 'true', **PAIR}, backend)
    solver = _solver(tmp_path, config)
    assert _held(solver.state.phase_basic._rheology) == list(PAIR.values())
    if backend == 'numpy':
        assert solver._jax_cvode_factory is None
    else:
        rhs, _ = solver._jax_cvode_factory(_unit_scales(), 'energy_balance')
        assert _held(rhs.rheology) == list(PAIR.values())
    assert all(a != b for a, b in zip(PAIR.values(), _held(SolidRheologyParams()), strict=True))


def _unit_scales():
    """Scales of 1 for the state of the solver: N_LEVELS - 1 cells and the CMB gradient."""
    from aragog.jax.nondim import NonDimScales

    return NonDimScales(state_scale=np.ones(N_LEVELS), t_ref=1.0, rhs_scale=np.ones(N_LEVELS))


def _cold_top(folder, rheology, backend='numpy'):
    """The solver of a config file with the ``rheology`` table, on a solid mantle with a cold top."""
    folder.mkdir()
    solver = _solver(folder, _config(folder, {'enabled': 'true', **rheology}, backend))
    entropy = np.linspace(1900.0, 1700.0, N_LEVELS - 1)
    entropy[-3:] = (1600.0, 1300.0, 1000.0)
    solver.set_initial_entropy(entropy)
    solver.state.update(entropy, 0.0)
    return solver


@pytest.mark.physics_invariant
@pytest.mark.parametrize('pair', [(0.22, 0.5), (0.3, 0.5), (0.3, 0.0)])
def test_the_convective_flux_follows_the_law_of_the_configured_pair(tmp_path, pair):
    """The viscous convective flux scales as the 4th power of the mixing length, so where the
    top slope sets the length a pair changes the flux of the default pair by the 4th power of
    the ratio of the 2 slopes, each at the theta of its own lid. With c_theta = 0 the slope is
    1. The deep mantle, where the bottom slope sets the length, keeps its flux. The 3rd power
    and the pair with its values swapped miss the ratio."""
    default = _cold_top(tmp_path / 'default', {}).state
    state = _cold_top(tmp_path / 'pair', dict(zip(FIELDS, pair, strict=True))).state

    def slope(lid, s_top_inf, c_theta):
        theta = float(lid['theta'])
        assert 15.0 < theta < 25.0
        return s_top_inf + (1.0 - s_top_inf) * math.exp(-c_theta * theta)

    ratio = np.ravel(state._jconv)[1:-1] / np.ravel(default._jconv)[1:-1]
    slope_ratio = slope(state.lid_state, *pair) / slope(default.lid_state, 0.22, 0.15)
    np.testing.assert_allclose(ratio[-10:], slope_ratio**4, rtol=1e-9)
    np.testing.assert_allclose(ratio[:10], 1.0, rtol=1e-12)
    swapped = slope(state.lid_state, *pair[::-1]) / slope(default.lid_state, 0.22, 0.15)
    for wrong in (slope_ratio**3, swapped**4):
        assert abs(wrong - slope_ratio**4) > 0.05 * slope_ratio**4


@pytest.mark.physics_invariant
def test_one_solver_call_reads_the_pair_and_keeps_the_default(tmp_path):
    """In one call of 1 kyr less heat reaches the cell below the cold top with the faster decay
    0.5 than with the default pair, and more with the larger end value 0.3. A file without the
    fields gives the bytes of a solver that gets ``SolidRheologyParams(enabled=True)``."""
    from proteus.interior_energetics import aragog

    def gain(name, rheology):
        solver = _cold_top(tmp_path / name, rheology)
        solver.parameters.solver.end_time = 1.0e3
        solver.solve()
        return np.asarray(solver.entropy_staggered[:, -1]) - solver.entropy_staggered[:, 0]

    absent = gain('absent', {})
    default = {'rheology': SolidRheologyParams(enabled=True)}
    with patch.object(aragog, 'solid_rheology_kwargs', return_value=default):
        assert gain('direct', {}).tobytes() == absent.tobytes()
    assert 0.0 < gain('decay', {'c_theta': 0.5})[-3] < 0.9 * absent[-3]
    assert gain('end_value', {'s_top_inf': 0.3})[-3] > 1.1 * absent[-3]


@pytest.mark.physics_invariant
def test_the_jax_right_hand_side_equals_numpy_and_keeps_the_default(tmp_path):
    """The JAX callback of CVODE gives the entropy change of the NumPy right-hand side for a
    pair and for the defaults, and the pair changes it. Without the fields it gives the bytes
    of a callback that gets ``SolidRheologyParams(enabled=True)``."""
    from proteus.interior_energetics import aragog, aragog_phase

    def change(name, rheology):
        solver = _cold_top(tmp_path / name, rheology, 'jax')
        rhs, _ = solver._jax_cvode_factory(_unit_scales(), 'energy_balance')
        state = np.append(np.ravel(solver.state.entropy_staggered), 0.0)
        out = np.empty(N_LEVELS)
        assert rhs(0.0, state, out) == 0
        return out, np.ravel(solver._dSdt_single(0.0, state))

    absent, absent_numpy = change('absent', {})
    pair, pair_numpy = change('pair', PAIR)
    np.testing.assert_allclose(absent, absent_numpy, rtol=0, atol=1e-10 * np.ptp(absent))
    np.testing.assert_allclose(pair, pair_numpy, rtol=0, atol=1e-10 * np.ptp(pair))
    assert np.max(np.abs(pair - absent)) > 1e-6 * np.ptp(absent)
    default = {'rheology': SolidRheologyParams(enabled=True)}
    with (
        patch.object(aragog, 'solid_rheology_kwargs', return_value=default),
        patch.object(aragog_phase, 'solid_rheology_kwargs', return_value=default),
    ):
        assert change('direct', {})[0].tobytes() == absent.tobytes()


def test_the_proteus_defaults_are_the_aragog_defaults():
    """The two config defaults are those of Aragog, 0.22 and 0.15."""
    assert _held(Rheology()) == _held(SolidRheologyParams())
    assert _held(Rheology()) == pytest.approx([0.22, 0.15])


def _accepted(cls, name, value):
    try:
        return getattr(cls(enabled=True, **{name: value}), name) == value
    except (TypeError, ValueError):
        return False


@pytest.mark.parametrize('name', FIELDS)
@given(value=st.floats(allow_nan=True, allow_infinity=True) | st.integers(-10, 10**6))
@example(value=0)
@example(value=1)
@example(value=1.0000000000000002)
@example(value=5e-324)
@example(value=1.7976931348623157e308)
@example(value=math.nan)
def test_a_value_is_kept_where_aragog_keeps_it(name, value):
    """``s_top_inf`` is in (0, 1] and ``c_theta`` is 0 or more, both finite. The config keeps
    and refuses the same numbers as Aragog, and stores an int as a float."""
    want = 0 < value <= 1 if name == 's_top_inf' else 0 <= value < math.inf
    assert _accepted(SolidRheologyParams, name, value) is want
    assert _accepted(Rheology, name, value) is want
    if want:
        assert type(getattr(Rheology(enabled=True, **{name: value}), name)) is float


@pytest.mark.parametrize('name', FIELDS)
@pytest.mark.parametrize('value', [True, False, None, '0.5', [0.5], 10**400])
def test_a_value_that_is_not_a_finite_number_is_refused(name, value):
    """A bool, which Python counts as an int, None, a string, a list and an int that no float
    holds raise an error with the name of the field, also without a config file."""
    with pytest.raises((TypeError, ValueError), match=name):
        Rheology(enabled=True, **{name: value})
    assert getattr(Rheology(enabled=True, **{name: 1}), name) == 1


@pytest.mark.parametrize('name', FIELDS)
@pytest.mark.parametrize(
    'value', ['true', 'false', '"0.5"', '"none"', '[0.5]', 'nan', 'inf', '-inf', '-0.5']
)
def test_a_config_file_refuses_a_bad_value(tmp_path, name, value):
    """A TOML bool, string, array, NaN, infinity or a negative number stops the load with the
    name of the field; the same file with a number loads."""
    with pytest.raises(ValueError, match=rf'aragog\.rheology\.{name}: '):
        _config(tmp_path, {'enabled': 'true', name: value})
    config = _config(tmp_path, {'enabled': 'true', name: 0.5})
    assert getattr(config.interior_energetics.aragog.rheology, name) == pytest.approx(0.5)


def test_the_limits_of_the_two_fields_differ_at_0_and_above_1(tmp_path):
    """A slope of 0 or above 1 stops the load; a decay of 0 or above 1 loads."""
    for value in (0, 1.5):
        with pytest.raises(ValueError, match=r'aragog\.rheology\.s_top_inf: .*in \(0, 1\]'):
            _config(tmp_path, {'enabled': 'true', 's_top_inf': value})
        config = _config(tmp_path, {'enabled': 'true', 'c_theta': value})
        assert config.interior_energetics.aragog.rheology.c_theta == value


@pytest.mark.parametrize('name', FIELDS)
def test_a_value_with_the_rheology_off_is_refused(tmp_path, name):
    """With the rheology off the solver does not read the slope, so a value above or below the
    default stops the load, and the message names the field and the switch. The default, which
    the record of every run holds, loads."""
    for value in (PAIR[name], 0.1):
        with pytest.raises(ValueError, match=rf'rheology\.{name} = {value} needs') as err:
            _config(tmp_path, {name: value})
        assert 'enabled = true' in str(err.value)
    with pytest.raises(ValueError, match=f'{name} must be'):  # the limits come first
        Rheology(enabled=False, **{name: -0.5})
    default = getattr(SolidRheologyParams(), name)
    config = _config(tmp_path, {'enabled': 'false', name: default})
    assert solid_rheology_kwargs(config) == {}


@given(s_top_inf=st.floats(1e-6, 1.0), c_theta=st.floats(0.0, 1e3), slope=st.floats(1e-6, 1.0))
def test_every_pair_reaches_both_paths_unchanged(s_top_inf, c_theta, slope):
    """The configured values reach the keyword of the NumPy solid phase and the JAX PhaseParams
    bit for bit, each in its own place, and the rest keep the Aragog defaults."""
    law = dict(s_top_inf=s_top_inf, c_theta=c_theta, mlt_bottom_slope=slope)
    config = copy.deepcopy(CONFIG)
    config.interior_energetics.aragog.rheology = Rheology(enabled=True, **law)
    want = SolidRheologyParams(enabled=True, **law)
    assert solid_rheology_kwargs(config)['rheology'] == want
    assert build_jax_phase_params(config).rheology == want


def test_the_default_table_loads_without_an_import_of_aragog(monkeypatch):
    """A config with the default pair, given or not, needs no Aragog; another value asks it for
    the limits."""
    monkeypatch.setitem(sys.modules, 'aragog.rheology', None)  # an import then fails
    assert _held(Rheology()) == _held(Rheology(enabled=True, s_top_inf=0.22, c_theta=0.15))
    for name, value in PAIR.items():
        with pytest.raises(ImportError, match='aragog.rheology'):
            Rheology(enabled=True, **{name: value})
