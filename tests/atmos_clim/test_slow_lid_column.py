"""Heat loss of a lid below an AGNI column of constant composition and stellar flux."""

from __future__ import annotations

import math
import os
import tempfile
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from helpers import PROTEUS_ROOT

from proteus.atmos_clim.common import lid_column_slope
from proteus.atmos_clim.flux_slope import lid_column_tangent
from proteus.atmos_clim.surface_skin import update_surface_skin
from proteus.config import read_config_object
from proteus.star.wrapper import write_spectrum
from proteus.utils.constants import const_c, const_G, const_h, const_k
from proteus.utils.coupler import ZeroHelpfileRow, set_directories

pytestmark = [pytest.mark.slow, pytest.mark.timeout(1800)]


# Keep each `every`-th node of the loaded Planck table. SOCRATES reads the table at its full size,
# so the places left over continue it above its last temperature with the last value.
_COARSER = """
function (planck, every)
    table, flux = planck.theta_planck_tbl, planck.thermal_coeff
    last = div(planck.n_deg_fit, every)
    for k in 0:planck.n_deg_fit
        from = min(k, last) * every
        table[k] = k > last ? table[k-1] * 1.001 : table[from]
        flux[k, :] = k > last ? flux[last, :] : flux[from, :]
    end
end
"""

_EVEN_IN_KELVIN = """
function (planck)
    for k in 0:planck.n_deg_fit
        planck.theta_planck_tbl[k] = (25.0 + 5.0 * k) / planck.t_ref_planck
    end
end
"""


def _column(tmp):
    """Set up a 100 bar nitrogen atmosphere under a 3000 K star."""
    from proteus.atmos_clim import agni

    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    cfg.params.out.path = str(Path(tmp) / 'out')
    cfg.atmos_clim.surface_d = 0.01
    cfg.atmos_clim.surface_k = 2.0
    cfg.atmos_clim.surf_state = 'skin'
    cfg.atmos_clim.spectral_cache = 'none'
    settings = cfg.atmos_clim.agni
    settings.real_gas = settings.perturb_all = True
    settings.oceans = settings.rainout = settings.latent_heat = False
    settings.chemistry = None
    settings.dx_max, settings.max_steps = 15.0, 120
    dirs = set_directories(cfg)
    os.makedirs(dirs['output/data'])
    agni.activate_julia(dirs, 1)
    wavelength = np.geomspace(150.0, 2.5e4, 3000)  # nm
    star = wavelength**-5 / np.expm1(const_h * const_c / (const_k * wavelength * 1e-9 * 3000.0))
    row = ZeroHelpfileRow()
    row.update(age_star=5e7, Time=0.0, T_magma=2600.0, T_surf=2599.0, P_surf=100.0)
    row.update(N2_vmr=0.95, H2O_vmr=0.02, CO_vmr=0.02, H2_vmr=0.01)
    row.update(F_ins=1000.0, gravity=12.0, R_int=7.5e6, M_int=12.0 * 7.5e6**2 / const_G)
    row.update(hill_radius=1e10, axial_period=1e6)
    write_spectrum(wavelength, 1e5 * star / star.max(), row, dirs['output'])
    update_surface_skin(cfg, row)
    (spectrum,) = Path(dirs['output/data']).glob('*.sflux')
    atmos = agni.init_agni_atmos(dirs, cfg, row, str(spectrum), use_cache=False)
    return cfg, dirs, row, atmos


def _solve(atmos, cfg, dirs, row, temperature):
    """Solve at a specified surface temperature [K] and measure the flux imbalance [W/m²]."""
    from proteus.atmos_clim import agni

    row['T_surf'] = temperature
    agni.update_agni_atmos(atmos, row, dirs, cfg)
    _, out = agni.run_agni(atmos, 5, dirs, cfg, row, write_data=False)
    assert out['agni_converged'] and not out['atm_nonphysical']
    residual = float(np.max(np.abs(np.asarray(atmos.flux_tot) - out['F_atm'])))
    if cfg.atmos_clim.surf_state == 'fixed':
        assert out['T_surf'] == pytest.approx(temperature, abs=1e-8)
    else:
        skin = (atmos.tmp_magma - out['T_surf']) * atmos.skin_k / atmos.skin_d
        residual = max(residual, abs(skin - out['F_atm']))
    return out, residual


@pytest.mark.skipif(
    os.environ.get('PROTEUS_CI_NIGHTLY') != '1', reason='Requires AGNI and SOCRATES'
)
@pytest.mark.physics_invariant
def test_lid_derivative_at_fixed_composition_and_starlight():
    """Compare the matrix derivative with two central differences at fixed surface temperature."""
    from proteus.atmos_clim import agni

    with tempfile.TemporaryDirectory() as tmp:
        cfg, dirs, row, atmos = _column(tmp)
        try:
            _, first = agni.run_agni(atmos, 0, dirs, cfg, row, write_data=False)
            assert first['agni_converged'] and not first['atm_nonphysical']
            cfg.atmos_clim.agni.solution_atol = 0.01
            cfg.atmos_clim.agni.solution_rtol = 1e-6
            middle, residual = _solve(atmos, cfg, dirs, row, first['T_surf'])
            temp = middle['T_surf']
            gas = {name: np.array(atmos.gas_vmr[name]) for name in atmos.gas_names}
            star = float(atmos.instellation)
            slope, q = lid_column_tangent(atmos, cfg.atmos_clim.agni, middle)
            p = lid_column_slope(dict(atm_converged=1, F_atm_slope=slope, lid_surface_share=q))
            assert p is not None and p > 0.0
            fixed = deepcopy(cfg)
            fixed.atmos_clim.surf_state = 'fixed'
            for step in (10.0, 20.0):
                flux, errors = [], [residual]
                for t in (temp - step, temp + step):
                    out, error = _solve(atmos, fixed, dirs, row, t)
                    flux.append(out['F_atm'])
                    errors.append(error)
                    for name, reference in gas.items():
                        np.testing.assert_allclose(
                            atmos.gas_vmr[name], reference, rtol=1e-12, atol=0
                        )
                    assert float(atmos.instellation) == star
                difference = (flux[1] - flux[0]) / (2.0 * step)
                print(
                    'Surface step [K], fluxes [W/m²], residuals [W/m²], slopes [W/m²/K]',
                    step,
                    flux,
                    errors,
                    p,
                    difference,
                    slope,
                )
                assert max(errors) < 0.02 * min(abs(f - middle['F_atm']) for f in flux)
                assert p == pytest.approx(difference, rel=0.05)
                assert abs(slope - difference) > 0.05 * abs(difference)
        finally:
            agni.deallocate_atmos(atmos)


@pytest.mark.skipif(
    os.environ.get('PROTEUS_CI_NIGHTLY') != '1', reason='Requires AGNI and SOCRATES'
)
@pytest.mark.physics_invariant
@pytest.mark.parametrize(('every', 'reach', 'tol'), [(1, 20.0, 0.003), (5, 60.0, 0.02)])
def test_lid_derivative_near_a_node_of_the_planck_table(every, reach, tol):
    """The slope of the surface does not depend on the place between 2 table temperatures, for the
    table of AGNI and for a spectral file with a fifth of its nodes."""
    from juliacall import Main as jl

    from proteus.atmos_clim import agni

    with tempfile.TemporaryDirectory() as tmp:
        cfg, dirs, row, atmos = _column(tmp)
        try:
            _, first = agni.run_agni(atmos, 0, dirs, cfg, row, write_data=False)
            assert first['agni_converged'] and not first['atm_nonphysical']
            cfg.atmos_clim.agni.solution_atol = 0.01
            cfg.atmos_clim.agni.solution_rtol = 1e-6
            cfg.atmos_clim.surf_state = 'fixed'
            # AGNI tabulates the Planck function at 1196 temperatures from 25 to 6000 K
            nodes = np.geomspace(25.0, 6000.0, 1196)[::every]
            jl.seval(_COARSER)(atmos.spectrum.Planck, every)
            i = int(np.searchsorted(nodes, first['T_surf']))
            place = {'node': nodes[i], 'middle': math.sqrt(nodes[i] * nodes[i + 1])}
            ratio = {}
            for name, temperature in place.items():
                out, _ = _solve(atmos, cfg, dirs, row, temperature)
                slope, q = lid_column_tangent(atmos, cfg.atmos_clim.agni, out)
                flux = [
                    _solve(atmos, cfg, dirs, row, temperature + d)[0]['F_atm']
                    for d in (-reach, reach)
                ]
                ratio[name] = slope / q / ((flux[1] - flux[0]) / (2.0 * reach))
            print('Slope of the matrix over the slope between 2 columns', ratio)
            for temperature in place.values():
                step = jl.ProteusFluxSlope.half_node(atmos.spectrum.Planck, temperature)
                half = (nodes[i + 1] - nodes[i]) / (nodes[i + 1] + nodes[i])
                assert step == pytest.approx(half, rel=1e-6)
            assert ratio == pytest.approx({'node': 1.0, 'middle': 1.0}, abs=tol)
            # A table with a node every 5 K: the step depends on the temperature
            jl.seval(_EVEN_IN_KELVIN)(atmos.spectrum.Planck)
            for temperature, half in (
                (10.0, 2.5 / 27.5),
                (502.0, 2.5 / 502.5),
                (9e3, 2.5 / 5997.5),
            ):
                step = jl.ProteusFluxSlope.half_node(atmos.spectrum.Planck, temperature)
                assert step == pytest.approx(half, rel=1e-9)
            atmos.spectrum.Planck.l_planck_tbl = False  # a file with a polynomial has no nodes
            step = jl.ProteusFluxSlope.half_node(atmos.spectrum.Planck, 502.0)
            assert step == pytest.approx(math.tanh(math.log(240.0) / 2390.0), rel=0.005)
        finally:
            agni.deallocate_atmos(atmos)
