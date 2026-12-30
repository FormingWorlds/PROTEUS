"""Slow-tier validation of ``src/proteus/atmos_clim/column_mass.py`` with the real AGNI.

The grey-gas scheme sets up the AGNI struct without a spectral file. No radiative transfer
runs: the tests use the hydrostatic integration of AGNI alone. The opacities do not matter.

Invariants covered:
  - the trial column of an isothermal ideal gas has the analytic mass
  - the pressure solve ends where the column of AGNI holds the atmosphere
  - a trial leaves every number, array and dictionary of the struct unchanged

See docs/How-to/testing.md and docs/Explanations/test_framework.md.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.constants import G, R
from scipy.integrate import quad

pytestmark = [pytest.mark.slow, pytest.mark.timeout(1200)]

ROOT = Path(__file__).parents[2]
M_INT, R_INT = 4.72 * 5.972e24, 9.817e6
T_GAS, X_H2 = 2000.0, 0.85
GRAVITY = G * M_INT / R_INT**2

# Text of every field that a trial may change, to compare two states
_DUMP = """
function (a)
    io = IOBuffer()
    for f in fieldnames(typeof(a))
        v = isdefined(a, f) ? getfield(a, f) : nothing
        if v isa AbstractDict && f != :gas_dat
            foreach(k -> print(io, f, k, v[k]), sort(collect(keys(v))))
        elseif v isa Union{Number, AbstractArray, AbstractString}
            print(io, f, v)
        end
    end
    return String(take!(io))
end
"""


def _row(p_surf, x_h2=X_H2, M_int=M_INT):
    """Helpfile row of an isothermal H2 and He atmosphere on a 4.72 Earth-mass interior."""
    from proteus.utils.coupler import ZeroHelpfileRow

    row = ZeroHelpfileRow()
    row.update(
        T_surf=T_GAS, T_magma=T_GAS, P_surf=p_surf, gravity=G * M_int / R_INT**2, R_int=R_INT, M_int=M_int,
        R_xuv=R_INT, p_xuv=1e-5, F_ins=1000.0, hill_radius=1.0e10, axial_period=1.0e9,
        H2_vmr=x_h2, He_vmr=1.0 - x_h2,
    )  # fmt: skip
    return row


@pytest.fixture(scope='module')
def agni(tmp_path_factory):
    """AGNI struct with the grey-gas scheme and an ideal gas, its config and directories."""
    from proteus.atmos_clim import agni as A
    from proteus.config import read_config_object
    from proteus.utils.coupler import set_directories

    config = read_config_object(str(ROOT / 'input' / 'dummy.toml'))
    config.atmos_clim.module = 'agni'
    config.atmos_clim.num_levels = 100
    config.atmos_clim.p_top = 1e-6
    a = config.atmos_clim.agni
    a.spectral_file, a.surf_material, a.chemistry = 'greygas', 'greybody', 'none'
    a.real_gas = a.rainout = a.oceans = a.solve_energy = False
    out = tmp_path_factory.mktemp('column')
    (out / 'data').mkdir()
    config.params.out.path = str(out)
    dirs = set_directories(config)
    dirs['temp'] = str(out)
    A.activate_julia(dirs, 0)
    atmos = A.init_agni_atmos(dirs, config, _row(100.0), star_file='')
    A.update_agni_atmos(atmos, _row(100.0), dirs, config)
    return atmos, config, dirs


def _isothermal():
    """p [Pa] and T [K] of the last converged column."""
    return [0.1, 1.0e7], [T_GAS, T_GAS]


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_trial_column_has_the_mass_of_the_isothermal_law(agni):
    """100 bar of H2 and He at 2000 K: the column mass matches the density law of an isothermal
    ideal gas in the field of a point mass, integrated to the pressure at the top.

    The gas has 3e-5 of the interior mass, so its own gravity does not matter. A thin shell
    at this pressure is 16 % short.
    """
    from proteus.atmos_clim import agni as A
    from proteus.atmos_clim.column_mass import trial_column_mass

    atmos, config, dirs = agni
    # The struct holds another composition, interior and pressure than the trial
    A.update_agni_atmos(atmos, _row(30.0, x_h2=0.2, M_int=0.7 * M_INT), dirs, config)
    mass = trial_column_mass(atmos, config, dirs, _row(100.0), _isothermal())

    mmw = X_H2 * 2.01588e-3 + (1.0 - X_H2) * 4.0026e-3
    lam = G * M_INT * mmw / (R * T_GAS * R_INT)
    rho0 = 1.0e7 * mmw / (R * T_GAS)
    # The top is at p_top = 1e-6 bar: 1 - R / r = ln(P_surf / p_top) / lam
    top = R_INT / (1.0 - np.log(1.0e8) / lam)
    exact = quad(
        lambda r: 4.0 * np.pi * r**2 * rho0 * np.exp(-lam * (1.0 - R_INT / r)), R_INT, top
    )[0]
    assert mass == pytest.approx(exact, rel=1e-2)
    thin = 4.0 * np.pi * R_INT**2 * 1.0e7 / GRAVITY
    assert mass / thin > 1.1


@pytest.mark.physics_invariant
def test_the_solve_and_its_trials_leave_the_struct_unchanged(agni):
    """The solve ends where the column of AGNI holds 2e22 kg, below the pressure of a thin
    shell, and the struct is the same as before in every field."""
    from proteus.atmos_clim.column_mass import trial_column_mass
    from proteus.outgas.column_pressure import solve_column_pressure

    atmos, config, dirs = agni
    dump = agni_dump()
    before = str(dump(atmos))
    mass, row = 2.0e22, _row(0.0)
    thin = mass * GRAVITY / (4.0 * np.pi * R_INT**2) * 1e-5

    def partition():
        row.update(H2_kg_atm=mass, P_surf=thin / row['atm_mass_ratio'])

    def column(row):
        return trial_column_mass(atmos, config, dirs, row, _isothermal())

    solve_column_pressure(row, partition, column)
    assert column(row) == pytest.approx(mass, rel=2e-4)
    assert 0.5 * thin < row['P_surf'] < 0.95 * thin
    assert str(dump(atmos)) == before
    # Control: the same comparison sees a change of one field
    atmos.p_boa = 1.01 * float(atmos.p_boa)
    assert str(dump(atmos)) != before


def agni_dump():
    """The Julia function that writes the state of the struct as text."""
    from juliacall import Main as jl

    return jl.seval(_DUMP)
