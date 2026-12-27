"""Solved AGNI columns of a sulfur-rich planet of 1 Earth mass with sulfur vapour S2 to S8.

Each of 4 surface states is solved from a colder and from a hotter start column. The solved
columns are compared with separate thermodynamics (``tests/helpers/_sulfur_reference.py``).

Invariants asserted: the heat loss does not depend on the start of the solve; the convective
layers follow the isentrope of the reacting gas; only the sulfur atoms in S2 absorb.

Validation record: docs/Validation/atmos_clim/sulfur_vapour.md
See also docs/How-to/testing.md and docs/Explanations/test_framework.md
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from helpers import PROTEUS_ROOT

import proteus.atmos_clim.agni as agni_mod
from proteus.atmos_clim.common import get_spfile_path
from proteus.config import read_config_object
from proteus.utils.coupler import set_directories
from proteus.utils.data import download_spectral_file
from tests.helpers._sulfur_reference import closed_gradient, closed_split

pytestmark = [
    pytest.mark.slow,
    pytest.mark.timeout(12000),  # all 8 solves count in the first test
    pytest.mark.skipif(
        os.environ.get('PROTEUS_CI_NIGHTLY', '0') != '1',
        reason='runs the compiled AGNI, in the nightly tier',
    ),
]

STORE = PROTEUS_ROOT / 'tests' / 'data' / 'agni_band_count'
FLUX_SCALE = 8.0  # stellar flux at the planet, times the flux at Earth of the stored star
F_EARTH = 1030.0  # all wavelengths at 1 AU [W m-2]; 953 of it at the stored 300 to 2500 nm

# surface pressure [bar], surface temperature [K], mole fractions with all sulfur of S2 to S8 as S2
STATES = {
    '1400 bar': (
        1400.0,
        1700.0,
        {'S2': 0.30, 'N2': 0.35, 'CO2': 0.10, 'H2S': 0.10, 'SO2': 0.05},
    ),
    '1500 bar': (
        1500.0,
        1700.0,
        {'S2': 0.35, 'N2': 0.30, 'CO2': 0.10, 'H2S': 0.10, 'SO2': 0.05},
    ),
    '900 bar': (900.0, 1700.0, {'S2': 0.58, 'N2': 0.17, 'CO2': 0.05, 'H2S': 0.05, 'SO2': 0.05}),
    '500 bar': (500.0, 1800.0, {'S2': 0.22, 'N2': 0.28, 'CO2': 0.15, 'H2S': 0.15, 'SO2': 0.10}),
}
STARTS = {'colder': 0.11, 'hotter': 0.07}  # d ln T / d ln P of the start column
R_CP_S2 = 0.232  # R / cp of the 900 bar gas at about 900 K, without S3 to S8


def _config(out):
    """Configuration of the columns, with Rayleigh scattering and real gases on."""
    cfg = read_config_object(STORE / 'config_dense.toml')
    cfg.params.out.path = out
    cfg.outgas.sulfur_vapour = True
    clim = cfg.atmos_clim
    clim.spectral_group, clim.spectral_bands = 'Proudspire', '64'
    clim.albedo_pl = 0.0
    clim.p_top = 1e-5
    clim.agni.real_gas = True
    clim.agni.psurf_thresh = 1e-4
    clim.agni.dx_max = 15.0
    clim.agni.solution_atol, clim.agni.solution_rtol = 0.05, 3e-4
    return cfg


def _row(p_surf, temp, gas):
    """Helpfile row of a planet of 1 Earth mass; water and helium share the rest of the gas."""
    states = json.loads((STORE / 'states.json').read_text())
    row = dict(states['states'][-1]['hf_row'])
    row = {key: 0.0 if key.endswith('_vmr') else value for key, value in row.items()}
    rest = (1 - sum(gas.values())) / 2
    row |= {f'{name}_vmr': x for name, x in {**gas, 'H2O': rest, 'He': rest}.items()}
    row |= {'P_surf': p_surf, 'T_surf': temp, 'T_magma': temp, 'albedo_pl': 0.0}
    row |= {'gravity': 9.81, 'R_int': 6.371e6, 'M_int': 5.972e24, 'hill_radius': 1.5e9}
    row['F_ins'] = F_EARTH * FLUX_SCALE
    return row, states['meta']['star_header']


def _heat_capacity(agni, atmos, level, temp):
    """Heat capacity of the gases other than S2 to S8 at a level [J K-1 mol-1]."""
    total = weight = 0.0
    for name in atmos.gas_names:
        x = float(atmos.gas_vmr[name][level])
        if name != 'S2' and x > 0:
            gas = atmos.gas_dat[name]
            total += x * float(gas.mmw) * agni.species.get_Cp(gas, temp)
            weight += x
    return total / weight


def _isentrope(agni, atmos, base, top):
    """Temperatures from level ``base`` up to ``top`` along the separate adiabat, midpoint rule."""
    p, temp = np.array(atmos.p), [float(atmos.tmp[base])]
    x = np.array(atmos.gas_vmr['S2'])
    for i in range(base, top, -1):
        step, t = np.log(p[i - 1] / p[i]), temp[-1]
        slope = closed_gradient(t, p[i], x[i], _heat_capacity(agni, atmos, i, t))
        t_mid, p_mid = t * np.exp(slope * step / 2), np.sqrt(p[i] * p[i - 1])
        slope = closed_gradient(t_mid, p_mid, x[i], _heat_capacity(agni, atmos, i, t_mid))
        temp.append(t * np.exp(slope * step))
    return np.array(temp)


def _band_fluxes(agni, atmos):
    """Band fluxes of the column, longwave and shortwave, upward and downward [W m-2]."""
    agni.energy.radtrans_b(atmos, True)
    agni.energy.radtrans_b(atmos, False)
    names = ('band_u_lw', 'band_d_lw', 'band_u_sw', 'band_d_sw')
    return np.array([np.array(getattr(atmos, name)) for name in names])


def _split_by_hand(agni, atmos):
    """Largest band flux, and its largest change in 2 columns with the setting off [W m-2].

    These columns have the layer masses and densities of the solved one. In the first, the S2 is
    lowered by hand to the share of the atoms in S2. In the second, all sulfur absorbs as S2.
    """
    solved, x = _band_fluxes(agni, atmos), np.array(atmos.gas_vmr['S2'])
    share = np.array(
        [
            agni.sulfur.sulfur_split(float(t), float(p), float(v))[1]
            for t, p, v in zip(atmos.tmp, atmos.p, x)
        ]
    )
    mass, density = np.array(atmos.layer_σ), np.array(atmos.layer_ρ)
    atmos.sulfur_vapour = False
    atmos.layer_S2[:] = 1.0
    agni.atmosphere.calc_layer_props_b(atmos)
    atmos.layer_σ[:], atmos.layer_ρ[:] = mass, density
    changes = []
    for vmr in (x * share, x):
        atmos.gas_vmr['S2'][:] = vmr
        changes.append(np.max(np.abs(_band_fluxes(agni, atmos) - solved)))
    return np.max(np.abs(solved)), *changes


def _solve(name, start):
    """Solve one state from one start column, and return its heat loss and its column."""
    from juliacall import Main as jl

    p_surf, temp, gas = STATES[name]
    # A short temporary folder: the SOCRATES tools read file names of at most 132 bytes.
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _config(str(Path(tmp) / 'out'))
        dirs = set_directories(cfg)
        os.makedirs(os.path.join(dirs['output'], 'data'))
        if not os.path.isfile(get_spfile_path(dirs['fwl'], cfg)):
            download_spectral_file(cfg.atmos_clim.spectral_group, cfg.atmos_clim.spectral_bands)
        row, header = _row(p_surf, temp, gas)
        star = os.path.join(dirs['output'], 'data', '1.sflux')
        with np.load(STORE / 'star_0.npz') as spec:
            table = np.column_stack((spec['wl'], spec['fl'] * FLUX_SCALE))
        np.savetxt(star, table, fmt='%.8e', delimiter='\t', header=header, comments='')

        agni_mod.activate_julia(dirs, 0)
        atmos = agni_mod.init_agni_atmos(dirs, cfg, row, use_cache=False, star_file=star)
        level = np.array(atmos.p)
        atmos.tmp[:] = np.maximum(temp * (level / level[-1]) ** STARTS[start], 250.0)
        atmos = agni_mod.update_agni_atmos(atmos, row, dirs, cfg)
        atmos, output = agni_mod.run_agni(atmos, 50, dirs, cfg, row, write_data=False)

        agni, p = jl.AGNI, np.array(atmos.p)
        column = {'p': p, 'T': np.array(atmos.tmp), 'x': np.array(atmos.gas_vmr['S2'])}
        column['n'] = np.array(atmos.layer_n)
        column['split'] = np.array(
            [
                agni.sulfur.sulfur_split(*map(float, state))
                for state in zip(column['T'], p, column['x'])
            ]
        )
        base = len(p) - 2  # above the layer in which the ground limits the mixing length
        top = int(np.argmax(p >= 1e4))
        column['levels'] = slice(top, base + 1)
        column['isentrope'] = _isentrope(agni, atmos, base, top)[::-1]
        column['fluxes'] = _split_by_hand(agni, atmos)
        agni_mod.deallocate_atmos(atmos)
    assert output['agni_converged'], (name, start)
    return float(output['F_atm']), column


@pytest.fixture(scope='module')
def solved():
    """Heat loss [W m-2] and column for each state and start."""
    return {(name, start): _solve(name, start) for name in STATES for start in STARTS}


@pytest.mark.physics_invariant
def test_heat_loss_does_not_depend_on_the_start(solved):
    """The colder and the hotter start give one heat loss, to 1 W m-2 + 0.5 %."""
    for name in STATES:
        cold, hot = (solved[name, start][0] for start in STARTS)
        assert cold > 0, name
        assert abs(cold - hot) <= 1.0 + 0.005 * abs(cold), (name, cold, hot)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_solved_column_follows_the_adiabat_of_the_reacting_gas(solved, validation_plot):
    """At 0.1 bar and more, the convective column is within 1 % of the separate isentrope.

    The adiabat of S2 alone is several 100 K colder at 0.1 bar. The number of molecules, its
    change with temperature and the heat capacity agree with the separate code to 1e-4.
    """
    for (name, start), (_, column) in solved.items():
        levels, temp, p = column['levels'], column['T'], column['p']
        case = f'{name}, {start}'
        np.testing.assert_allclose(temp[levels], column['isentrope'], rtol=0.01, err_msg=case)
        np.testing.assert_allclose(column['n'], column['split'][:, 0], rtol=1e-6, err_msg=case)
        states = zip(np.maximum(temp, 200.0), p, column['x'])
        separate = [closed_split(*state) for state in states]
        np.testing.assert_allclose(
            column['split'][:, [0, 2, 3]], separate, rtol=1e-4, err_msg=case
        )

    column = solved['900 bar', 'colder'][1]
    levels, temp, p = column['levels'], column['T'], column['p']
    s2_only = 1700.0 * (p / p[-1]) ** R_CP_S2
    top = levels.start
    assert temp[top] > s2_only[top] + 300.0

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(layout='constrained')
        ax.plot(temp, p / 1e5, label='AGNI, S2 to S8')
        ax.plot(column['isentrope'][::3], p[levels][::3] / 1e5, 'o', ms=5, label='Isentrope')
        ax.plot(s2_only[levels], p[levels] / 1e5, '--', label='Adiabat, S2 alone')
        ax.set(yscale='log', xlabel='Temperature [K]', ylabel='Pressure [bar]')
        ax.invert_yaxis()
        ax.minorticks_off()
        fig.legend(loc='outside lower center', ncols=2)
        return fig

    validation_plot(figure, 'atmos_clim_sulfur_column')


@pytest.mark.physics_invariant
def test_only_the_atoms_in_s2_absorb(solved):
    """The band fluxes equal those of a column with the S2 lowered by hand, to 1e-6."""
    for (name, start), (_, column) in solved.items():
        largest, by_hand, all_s2 = column['fluxes']
        assert by_hand <= 1e-6 * largest, (name, start)
        assert np.min(column['split'][:, 1]) < 0.5
        assert all_s2 > 1e-5 * largest, (name, start, all_s2)
