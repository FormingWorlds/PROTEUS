"""Slow test: levels concentrated at the surface give the heat loss of a fine AGNI grid.

A thin atmosphere above a hot surface, close to the balance with its star, loses the small
difference of 2 large fluxes. The gas cools by about 45 K within the lowest 20 % of the pressure,
where 50 evenly spaced levels have 1 layer and the thin layer at the surface. The reference is the
same column on the finest grid: 200 levels with `surf_level_density = 5.5`. Its layers above the
thin one at the surface are 2.8 times thinner than those of the 72 levels under test.
`_write_stored(_solve(STORED_GRIDS))` writes the stored solves that the plot draws.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from helpers import PROTEUS_ROOT, assert_legend_clear

import proteus.atmos_clim.agni as agni_mod
from proteus import Proteus
from proteus.atmos_clim.common import get_spfile_path
from proteus.star.wrapper import write_spectrum
from proteus.utils.coupler import ZeroHelpfileRow
from proteus.utils.data import download_spectral_file
from tests.integration.test_integration_agni_transparent_limit import _stellar_spectrum

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

log = logging.getLogger(__name__)

RUN_NIGHTLY = os.environ.get('PROTEUS_CI_NIGHTLY', '0') == '1'

# Heat loss of a grid against that of the finest grid [1]
LIMIT = 0.15
DENSITY = 5.5  # surf_level_density under test
STORED = PROTEUS_ROOT / 'tests' / 'data' / 'agni_surface_levels.json'
STORED_GRIDS = [
    (50, 1.0),
    (100, 1.0),
    (200, 1.0),
    (72, DENSITY),
    (100, DENSITY),
    (200, DENSITY),
]

# A super-Earth at 10 % melt fraction in a coupled run, except for the starlight
STATE = {
    'T_magma': 2661.614,  # [K]
    'T_surf': 2661.614,  # [K]
    'P_surf': 72.557381,  # [bar]
    'F_ins': 1.525e6,  # [W m-2], chosen for a black-body star: a net loss far below the emission
    'gravity': 12.323950,  # [m s-2]
    'R_int': 8.1923495e6,  # [m]
    'M_int': 1.2392600e25,  # [kg]
    'M_planet': 1.2392758e25,  # [kg]
    'axial_period': 126434.1,  # [s]
    'hill_radius': 4.8151042e7,  # [m]
    'T_star': 5631.58,  # [K]
}
VMR = {
    'H2O': 0.1130304,
    'O2': 1.686661e-05,
    'H2': 0.0404954,
    'S2': 0.5910483,
    'SO2': 0.2144789,
    'H2S': 0.0409302,
}


def _solve(grids):
    """Solve the column with each grid at a fixed surface temperature.

    Parameters
    ----------
        grids : list of (int, float)
            Number of levels and `surf_level_density` of each grid.

    Returns
    ----------
        results : dict
            For each grid the net flux at the top `F_atm` [W m-2], the pressures of the
            levels `pl` [Pa] and the temperatures at the levels `tmpl` [K].
    """
    results = {}
    # A short temporary folder: the SOCRATES tools read file names of at most 132 bytes.
    with tempfile.TemporaryDirectory() as tmp:
        runner = Proteus(config_path=PROTEUS_ROOT / 'input' / 'dummy.toml')
        cfg = runner.config
        clim = cfg.atmos_clim
        clim.module, clim.surf_state, clim.rayleigh = 'agni', 'fixed', True
        cfg.interior_energetics.module = 'dummy'
        cfg.interior_struct.module = 'dummy'
        cfg.params.out.path = str(Path(tmp) / 'output')
        cfg.params.out.plot_mod = 0
        cfg.params.out.write_mod = 0
        runner.init_directories()
        dirs = runner.directories
        if not os.path.isfile(get_spfile_path(dirs['fwl'], cfg)):
            download_spectral_file(clim.spectral_group, clim.spectral_bands)
        os.makedirs(dirs['output/data'], exist_ok=True)
        write_spectrum(
            *_stellar_spectrum(t_star=STATE['T_star']),
            {'star_spec_time': 0.0, 'star_spec_age': 4.6e9},
            dirs['output'],
        )
        star = os.path.join(dirs['output/data'], '0p000.sflux')

        hf_row = ZeroHelpfileRow()
        hf_row.update(STATE)
        for gas, vmr in VMR.items():
            hf_row[f'{gas}_vmr'] = vmr
            hf_row[f'{gas}_bar'] = vmr * STATE['P_surf']
        first = Path(tmp) / 'first.nc'  # the other grids start from the profile of the first
        agni_mod.activate_julia(dirs, 0)
        for levels, density in grids:
            clim.num_levels, clim.surf_level_density = levels, density
            atmos = agni_mod.init_agni_atmos(dirs, cfg, hf_row, star)
            if first.is_file():
                agni_mod._load_stored_profile(atmos, str(first))
            atmos = agni_mod.update_agni_atmos(atmos, hf_row, dirs, cfg)
            # loops_total 0 is the first row of a run: easy start and 200 Newton steps
            atmos, output = agni_mod.run_agni(atmos, 0, dirs, cfg, hf_row, write_data=False)
            assert output['agni_converged'] is True, (levels, density)
            results[levels, density] = {
                'F_atm': output['F_atm'],
                'pl': np.array(atmos.pl, copy=True),
                'tmpl': np.array(atmos.tmpl, copy=True),
            }
            if not first.is_file():
                assert agni_mod.jl.AGNI.save.write_ncdf(atmos, str(first))
            agni_mod.deallocate_atmos(atmos)
    return results


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.skipif(
    not RUN_NIGHTLY, reason='AGNI test requires Julia/AGNI binaries (nightly only)'
)
def test_levels_at_the_surface_give_the_heat_loss_of_the_finest_grid(validation_plot):
    """72 levels with a density of 5.5 lose heat within 15 % of the finest grid; 50 evenly
    spaced levels miss it by more than 50 %, so the test fails without the denser grid."""
    grids = [(50, 1.0), (72, DENSITY), (200, DENSITY)]
    results = _solve(grids)
    even, dense, finest = (results[g]['F_atm'] for g in grids)
    log.info('net heat loss [W m-2]: %.2f, %.2f, finest %.2f', even, dense, finest)
    assert 0 < even < 0.5 * finest < np.inf
    assert dense == pytest.approx(finest, rel=LIMIT)
    # The absolute errors barely depend on the starlight, so this ratio does not either
    assert abs(dense - finest) < 0.2 * abs(even - finest)
    for grid in grids:  # the grids share both end pressures and the ground temperature
        pl = results[grid]['pl']
        assert len(pl) == grid[0] + 1
        assert np.all(np.diff(pl) > 0)
        assert pl[-1] == pytest.approx(STATE['P_surf'] * 1e5, rel=1e-6)
        assert pl[0] == pytest.approx(1e-5, rel=1e-9, abs=0)
        # The gas at the ground is within 1 K of it
        assert results[grid]['tmpl'][-1] == pytest.approx(STATE['T_surf'], abs=1.0)
    # Levels in the lowest 10 % of the pressure, with the one at the surface
    count = [int(np.sum(results[g]['pl'] > 0.9 * STATE['P_surf'] * 1e5)) for g in grids]
    assert count == [2, 3, 5]

    # The plot draws the stored solves; those of these 3 grids must be the solves above
    stored = {(r['levels'], r['density']): r for r in json.loads(STORED.read_text())}
    for grid in grids:
        solve, row = results[grid], stored[grid]
        assert solve['F_atm'] == pytest.approx(row['F_atm_W_m2'], abs=10)
        low = solve['pl'] > 0.3 * STATE['P_surf'] * 1e5
        assert solve['pl'][low] / solve['pl'][-1] == pytest.approx(
            row['p_over_p_surf'], abs=1e-5
        )
        assert solve['tmpl'][low] == pytest.approx(row['T_K'], abs=1.0)
    validation_plot(_figure, 'atmos_clim_agni_surface_levels')
    assert_legend_clear(_figure())


def _write_stored(results):
    """Write the heat loss and the lowest levels of each solve of `_solve`, 1 grid per line."""
    p_surf = STATE['P_surf'] * 1e5
    lines = []
    for (levels, density), solve in results.items():
        low = solve['pl'] > 0.3 * p_surf
        row = {
            'levels': levels,
            'density': density,
            'F_atm_W_m2': round(float(solve['F_atm']), 2),
            'p_over_p_surf': [round(float(p), 5) for p in solve['pl'][low] / p_surf],
            'T_K': [round(float(t), 2) for t in solve['tmpl'][low]],
        }
        lines.append(json.dumps(row))
    STORED.write_text('[\n' + ',\n'.join(lines) + '\n]\n')


def _figure():
    """Net heat loss against the number of levels (left) and the gas temperature above the
    surface (right), from the stored solves."""
    data = {(row['levels'], row['density']): row for row in json.loads(STORED.read_text())}
    fig, (ax, ax_t) = plt.subplots(1, 2, figsize=(9, 4.8))
    finest = data[200, DENSITY]['F_atm_W_m2']
    ax.axhspan((1 - LIMIT) * finest, (1 + LIMIT) * finest, alpha=0.15, label='Test limit')
    for density, style, label in (
        (1.0, 'o-', 'Even'),
        (DENSITY, 's--', 'Dense at the surface'),
    ):
        grids = sorted(grid for grid in data if grid[1] == density)
        ax.plot(
            [g[0] for g in grids], [data[g]['F_atm_W_m2'] for g in grids], style, label=label
        )
    ax.set_xscale('log')
    ax.set_xticks([50, 72, 100, 200], ['50', '72', '100', '200'])
    ax.minorticks_off()
    ax.set_ylim(0, 1.3 * finest)
    ax.set_xlabel('Number of levels')
    ax.set_ylabel('Net heat loss [W m$^{-2}$]')
    for grid, style, label in (
        ((50, 1.0), 'o-', '50 even'),
        ((72, DENSITY), 's--', '72 dense'),
        ((200, DENSITY), '-', '200 dense'),
    ):
        ax_t.plot(data[grid]['T_K'], data[grid]['p_over_p_surf'], style, ms=4, label=label)
    ax_t.invert_yaxis()
    ax_t.set_xlabel('Temperature [K]')
    ax_t.set_ylabel('$p/p_s$')
    for axis in (ax, ax_t):
        axis.legend(loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=1)
    fig.tight_layout()
    return fig
