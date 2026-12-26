"""Solve the pairs of ``tests/data/atmos_clim/agni_transparency.csv`` for one pure gas.

Arguments ``H2 800 0.1 0.0001``: gas, reference temperature [K] and pressures [bar], 1 row each.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from proteus import Proteus
from proteus.atmos_clim import agni
from proteus.star.wrapper import init_star
from proteus.utils.coupler import ZeroHelpfileRow


def prepare(gas, T_ref, out='agni_transparency', offline=False):
    """Return the run and the stellar spectrum of a column of ``gas`` at ``T_ref`` [K]."""
    run = Proteus(config_path=Path(__file__).parents[3] / 'input' / 'dummy.toml')
    cfg, column = run.config, run.config.atmos_clim
    cfg.params.out.path, cfg.params.out.plot_mod, cfg.params.offline = str(out), 0, offline
    cfg.star.module, cfg.star.mors.spectrum_source = 'mors', 'phoenix'
    cfg.orbit.s0_factor, cfg.orbit.zenith_angle = 0.375, 48.19
    column.module, column.surf_state, column.agni.real_gas = 'agni', 'skin', True
    column.rayleigh = column.agni.rainout = column.agni.oceans = False
    column.agni.dx_max, column.agni.max_steps = 15.0, 70
    run.init_directories()
    run.loops = {'total': 0}
    run.hf_row = row = ZeroHelpfileRow() | {'T_surf': T_ref, 'T_magma': T_ref}
    row[gas + '_vmr'] = 1.0
    row.update(
        separation=14959787070.0, semimajorax=14959787070.0, Time=1.0, age_star=1.0e7 + 1
    )
    row.update(M_int=5.971726289518844e24, R_int=6798175.579516274, gravity=8.624214743277909)
    row.update(axial_period=997956.241265176, hill_radius=149652005.7893043, albedo_pl=0.1)
    row.update(boundary_layer_thickness=0.01, boundary_layer_conductivity=2.0)
    star = run.directories['output/data'] + '/1p000.sflux'
    os.makedirs(run.directories['output/data'], exist_ok=True)
    init_star(run)
    run._run_stellar_step()
    row['F_ins'] = 64588.009054288326  # [W/m2], a fixed input of the stored data
    agni.activate_julia(run.directories, 1)
    return run, star


def solve(run, star, pressure, limit, fixed=False):
    """Surface temperature [K], net flux, residual, tolerance [W/m2] and bound flag of a column."""
    row, cfg, column = run.hf_row, run.config, run.config.atmos_clim
    row['P_surf'], column.agni.psurf_thresh = pressure, limit
    atmos = agni.init_agni_atmos(run.directories, cfg, row, star)
    atmos = agni.update_agni_atmos(atmos, row, run.directories, cfg)
    if fixed:  # the flux of a transparent column at the reference temperature
        atmos, _ = agni._solve_transparent(atmos, cfg, sol_type=1)
        return float(atmos.flux_tot[0])
    agni.run_agni(atmos, 10, run.directories, cfg, row, write_data=False)
    assert atmos.is_converged
    flux, skin = np.array(atmos.flux_tot), agni.jl.AGNI.energy.skin_flux(atmos)
    cost = np.linalg.norm(np.r_[np.diff(flux), flux[-1] - skin], ord=4)
    tolerance = column.agni.solution_atol + column.agni.solution_rtol * max(abs(flux[-4:]))
    return atmos.tmp_surf, flux[0], cost, tolerance, all(atmos.layer_isbound)


if __name__ == '__main__':
    gas, T_ref, pressures = sys.argv[1], float(sys.argv[2]), [float(p) for p in sys.argv[3:]]
    run, star = prepare(gas, T_ref)
    # T_ref + F d / k of the skin [K]
    run.hf_row['T_magma'] += solve(run, star, 0.1, 1.0, fixed=True) * 0.01 / 2.0
    for p in pressures:  # limit 1 bar: transparent column, 1e-5 bar: full column
        pair = *solve(run, star, p, 1.0), *solve(run, star, p, 1.0e-5)
        print(gas, T_ref, p, run.hf_row['T_magma'], *pair, sep=',', flush=True)
