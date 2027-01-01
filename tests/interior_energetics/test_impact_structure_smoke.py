"""Tests for ``interior_energetics/impact_structure.py`` with a real Aragog solver.

A 30-level solver on the P-S tables of a PROTEUS run holds a re-melted mantle on
the mesh of a planet of 1 Earth mass; the structure file is that of a planet of 1.5 Earth masses.
The tables are found at ``ARAGOG_TEST_EOS_DIR`` or ``$FWL_DATA/aragog/spider_eos``; without them
the file skips. Invariants:

- the state on the new structure is the state of the next real structure update, bit for bit,
- on mass levels each share of the mantle mass keeps its entropy,
- the live solver and its heat bookings do not change.
"""

from __future__ import annotations

import copy
import dataclasses
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from proteus.config._interior import AragogCoreModule
from proteus.interior_energetics.aragog import AragogRunner
from proteus.interior_energetics.aragog_core import core_module_params, freeze_core_profile
from proteus.interior_energetics.aragog_core_impact import lift_core_again, remelt_core_module
from proteus.interior_energetics.impact_structure import state_on_structure
from proteus.interior_energetics.wrapper import evaluate_molten_state
from proteus.utils.constants import M_earth, const_G
from tests.accretion.test_wrapper_impact_structure import (
    on_entropy,
    toy_planet,
    write_structure,
)

_EOS_DIR = Path(
    os.environ.get('ARAGOG_TEST_EOS_DIR')
    or f'{os.environ.get("FWL_DATA", "")}/aragog/spider_eos'
)

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.timeout(60),
    pytest.mark.skipif(not _EOS_DIR.is_dir(), reason=f'no P-S tables at {_EOS_DIR}'),
]


def _structure(tmp_path, mass, S):
    """Write the structure file of a planet of ``mass`` [kg] on one adiabat; return its row."""
    row, table = toy_planet(mass, on_entropy([S] * 2))
    write_structure(tmp_path, table)
    # A core of nearly uniform density: its centre is 5 % above the pressure of a uniform one
    P_core = 1.05 * 3.0 * const_G * row['M_core'] ** 2 / (8.0 * np.pi * row['R_core'] ** 4)
    return row | {'P_center': row['P_cmb'] + P_core}


def _cell_shares(tmp_path, faces):
    """Mantle mass share [1] at the middle of the cells between ``faces`` [m], summed here from
    the density of the structure file."""
    r, rho = np.loadtxt(tmp_path / 'data' / 'zalmoxis_output.dat', usecols=(0, 2), unpack=True)
    shells = np.diff(r**3) * 0.5 * (rho[1:] + rho[:-1])
    share = np.interp(faces, r, np.append(0.0, np.cumsum(shells)) / np.sum(shells))
    return 0.5 * (share[1:] + share[:-1])


@pytest.fixture(
    params=[
        (False, 'energy_balance', 'constant'),
        (True, 'energy_balance', 'mgsio3'),
        (True, 'core_module', 'constant'),
    ],
    ids=['radius levels', 'mass levels', 'core module'],
)
def remelted_planet(request, tmp_path):
    """Config, grown row and interior state between an impact re-melt and the next solve."""
    from aragog.solver.entropy_solver import EntropySolver

    from proteus.interior_energetics.aragog import _cached_entropy_eos
    from tests.interior_energetics.test_aragog_core_balance_smoke import _parameters

    (tmp_path / 'data').mkdir()
    row = _structure(tmp_path, M_earth, 2700.0)
    mass_coordinates, core_bc, melt_viscosity = request.param
    parameters = _parameters()
    parameters.mesh = dataclasses.replace(
        parameters.mesh,
        outer_radius=row['R_int'],
        inner_radius=row['R_core'],
        number_of_nodes=30,
        mass_coordinates=mass_coordinates,
        eos_method=2,
        eos_file=str(tmp_path / 'data' / 'zalmoxis_output.dat'),
    )
    parameters.phase_mixed.melt_viscosity = melt_viscosity
    core = AragogCoreModule()
    config = SimpleNamespace(
        interior_energetics=SimpleNamespace(
            const_properties=False,
            melt_viscosity=melt_viscosity,
            aragog=SimpleNamespace(core_bc=core_bc, core_module=core),
        ),
        interior_struct=SimpleNamespace(
            module='zalmoxis',
            core_frac=0.325,
            zalmoxis=SimpleNamespace(gas_pressure='last_solve'),
        ),
        params=SimpleNamespace(resume=False),
    )
    interior = SimpleNamespace()
    parameters.boundary_conditions.core_bc = core_bc
    if core_bc == 'core_module':
        parameters.boundary_conditions.core_module_params = core_module_params(
            config, row, interior, ''
        )
    solver = EntropySolver(parameters, entropy_eos=_cached_entropy_eos(str(_EOS_DIR)))
    solver.reset()  # reads the structure file
    assert solver.state.phase_basic._melt_viscosity == melt_viscosity
    S = np.where(np.arange(29) < 20, 2600.0, 3300.0)  # the outer third is molten
    solver.set_initial_entropy(S)

    interior.__dict__.update(
        ic=2,
        aragog_solver=solver,
        tides=np.zeros(29),
        _spider_eos_dir=str(_EOS_DIR),
        _last_entropy=S,
        _core_heat_pre_impact=8.0e30,  # [J], of the core before the impact
        remelt_pending_reset=True,
    )
    freeze_core_profile(interior)
    AragogRunner._store_profiles(interior, evaluate_molten_state(solver, {'Time': 6.0e3}), None)
    interior.shares = _cell_shares(tmp_path, interior.radius)
    row = _structure(tmp_path, 1.5 * M_earth, 3300.0)
    if core_bc == 'core_module':
        remelt_core_module(row, interior, solver, 2500.0, S[0])  # a core colder than the base
        lift_core_again(row, interior)
    row.update(Time=6.0e3, F_atm=1.0e5, T_surf=2500.0, T_magma=2500.0, T_eqm=255.0)
    return config, row, interior


def _values(solver):
    """Numbers and arrays of the solver and its parameters, copied."""
    kept = {k: v for k, v in vars(solver).items() if isinstance(v, (float, int, np.ndarray))}
    parameters = vars(solver.parameters)
    groups = [vars(parameters[name]) for name in ('mesh', 'boundary_conditions', 'solver')]
    return copy.deepcopy([kept, *groups])


@pytest.mark.physics_invariant
def test_the_state_is_that_of_the_next_structure_update(remelted_planet, tmp_path):
    """The state on the grown structure equals the state of the live solver after the structure
    update of the next interior solve, in every profile. Until then the live solver keeps its
    mesh, its start vector and the impact heat it has to book."""
    config, row, interior = remelted_planet
    solver = interior.aragog_solver
    before, kept_row = _values(solver), dict(row)
    booked = {k: v for k, v in vars(interior).items() if k[0] == '_' or 'pending' in k}
    pending = dict(getattr(interior, '_core_refit_pending', {}))
    P_old = float(interior.pres[0])
    out = state_on_structure(config, row, interior)

    np.testing.assert_equal(_values(solver), before)
    assert row == kept_row
    assert interior.aragog_solver is solver and solver._solution is None
    assert booked == {k: v for k, v in vars(interior).items() if k[0] == '_' or 'pending' in k}
    assert pending == getattr(interior, '_core_refit_pending', {})
    ends = interior.radius[0], interior.radius[-1]
    assert ends == pytest.approx((row['R_core'], row['R_int']), rel=1e-12)
    assert interior.pres[0] > 1.2 * P_old

    AragogRunner._apply_structure_update(config, row, interior, dt=0.0)
    live = evaluate_molten_state(solver, row)
    for name in ('r_basic', 'P_stag', 'T_stag', 'phi_stag', 'visc_stag', 'mass_stag'):
        np.testing.assert_array_equal(getattr(out, name), getattr(live, name))
    np.testing.assert_array_equal(out.T_basic, live.T_basic)
    if config.interior_energetics.melt_viscosity == 'constant':
        assert interior.temp_melt is None
    else:
        np.testing.assert_array_equal(
            interior.temp_melt, solver.state.phase_staggered.temperature().ravel()
        )
    # Mass levels carry S by mass share, radius levels by volume share, 4 J/kg/K from it here
    limit = 0.1 if solver.parameters.mesh.mass_coordinates else 5.0
    S_old, shares = interior._last_entropy, _cell_shares(tmp_path, live.r_basic)
    S_new = solver._S0[: S_old.size]
    assert np.max(np.abs(S_new - np.interp(shares, interior.shares, S_old))) < limit
    assert np.max(np.abs(S_new - S_old)) > 50.0  # the entropy did not stay with its node
    if pending:
        assert interior._core_refit_pending is None and interior._core_impact_booked[0] > 0.0
    else:
        assert interior._core_heat_pre_impact is None and interior._core_impact_heat != 0.0
