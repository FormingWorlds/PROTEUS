"""Slow tests: the slope of a real AGNI column against 2 more solves of the same column.

``flux_slope`` takes the slope of the net flux with the magma temperature from the Jacobian of the
converged column. The definition of a derivative gives it a second time: solve the same gas at
5 K more and 5 K less, and divide the difference of the net flux by 10 K. The test uses a thin gas,
a gas rich in H2 and CO, and a thick nitrogen atmosphere. Every column is solved
below a layer of fixed thickness and below a layer from convection. The first solve of a column
has the default tolerance of AGNI. Every solve after it is accepted at 0.01 W m-2 plus 1e-6 of
the flux. The plot comes from stored slopes, because their last digits differ between Linux and
macOS; the test compares each slope with its stored value.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from helpers import PROTEUS_ROOT

import proteus.atmos_clim.agni as agni_mod
from proteus.atmos_clim.common import get_spfile_path
from proteus.atmos_clim.flux_slope import black_body_slope, solved_flux_slope
from proteus.atmos_clim.surface_skin import update_surface_skin
from proteus.config import read_config_object
from proteus.star.wrapper import write_spectrum
from proteus.utils.constants import const_c, const_G, const_h, const_k, const_sigma
from proteus.utils.coupler import ZeroHelpfileRow, set_directories
from proteus.utils.data import download_spectral_file

pytestmark = [pytest.mark.slow, pytest.mark.timeout(7200)]

nightly = pytest.mark.skipif(
    os.environ.get('PROTEUS_CI_NIGHTLY', '0') != '1',
    reason='needs the Julia AGNI install (PROTEUS_CI_NIGHTLY=1)',
)

STEP = 5.0  # [K] distance of the 2 more solves
SLOPE_RTOL, SLOPE_ATOL = 0.03, 0.005  # the larger one counts; [W m-2 K-1]
STORED = PROTEUS_ROOT / 'tests/validation/data/surface_flux_law/column_slopes.csv'
SAME_RTOL = 0.01  # distance of each slope from its stored value
LAYERS = (0.01, 'convection')  # thickness of the surface layer [m]
THICK = ('reduced gas', 'nitrogen')  # columns far from a black body
GRAVITY, RADIUS = 12.0, 7.5e6  # [m s-2], [m]
FIRST, TIGHT = (0.5, 3e-3), (0.01, 1e-6)  # tolerance of a solve: [W m-2], share of the flux
STEADY = 0.1  # [W m-2] change of the flux at which a layer from convection is steady

# Magma temperature [K], surface pressure [bar], star light [W m-2], shares of the gas
COLUMNS = {
    'thin CO$_2$': (1900.0, 1.0, 1500.0, {'CO2': 0.9, 'N2': 0.1}),
    'reduced gas': (2100.0, 40.0, 1000.0, {'H2': 0.6, 'CO': 0.25, 'H2O': 0.1, 'N2': 0.05}),
    'nitrogen': (2600.0, 100.0, 1000.0, {'N2': 0.95, 'H2O': 0.02, 'CO': 0.02, 'H2': 0.01}),
}


@pytest.fixture(scope='module')
def setup():
    """Config and folders, with AGNI active and the spectrum of a 3000 K black body as the star."""
    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    cfg.atmos_clim.spectral_cache = 'none'
    cfg.interior_energetics.surface_flux_law = 'follow'
    agni = cfg.atmos_clim.agni
    agni.real_gas, agni.perturb_all, agni.dx_max, agni.max_steps = True, True, 15.0, 120
    # A short temporary folder: the SOCRATES tools read file names of at most 132 bytes.
    with tempfile.TemporaryDirectory() as tmp:
        cfg.params.out.path = str(Path(tmp) / 'out')
        dirs = set_directories(cfg)
        os.makedirs(dirs['output/data'])
        if not os.path.isfile(get_spfile_path(dirs['fwl'], cfg)):
            download_spectral_file(cfg.atmos_clim.spectral_group, cfg.atmos_clim.spectral_bands)
        agni_mod.activate_julia(dirs, 1)
        wavelength = np.geomspace(150.0, 2.5e4, 3000)  # [nm]
        star = wavelength**-5 / np.expm1(
            const_h * const_c / (const_k * wavelength * 1e-9 * 3000.0)
        )
        row = {'star_spec_time': 0.0, 'star_spec_age': 5e7}
        write_spectrum(wavelength, 1e5 * star / star.max(), row, dirs['output'])
        yield cfg, dirs


def _column(setup, column, layer):
    """A column after its first solve, with the tight tolerance set, and its helpfile row.

    The first solve adds convection in stages, and AGNI leaves a stage only at 10 times the
    tolerance. A tight tolerance would use up the steps before the last stage."""
    cfg, dirs = setup
    agni = cfg.atmos_clim.agni
    agni.solution_atol, agni.solution_rtol = FIRST
    cfg.atmos_clim.surface_d = layer
    T_magma, P_surf, F_ins, gas = COLUMNS[column]
    row = ZeroHelpfileRow()
    row.update({f'{name}_vmr': share for name, share in gas.items()})
    row.update(P_surf=P_surf, F_ins=F_ins, gravity=GRAVITY, R_int=RADIUS, T_surf=T_magma - 1.0)
    row.update(M_int=GRAVITY * RADIUS**2 / const_G, hill_radius=1e10, axial_period=1e6)
    row.update(T_magma=T_magma, F_atm=0.05 * const_sigma * T_magma**4)
    update_surface_skin(cfg, row)
    star = os.path.join(dirs['output/data'], '0p000.sflux')
    atmos = agni_mod.init_agni_atmos(dirs, cfg, row, star, use_cache=False)
    _, out = agni_mod.run_agni(atmos, 0, dirs, cfg, row, write_data=False)
    assert out['agni_converged'], (column, layer)
    agni.solution_atol, agni.solution_rtol = TIGHT
    return atmos, row


def _solves(setup, column, layer):
    """Slopes [W m-2 K-1] of a column: that of the code, of a black body and of 2 more solves.

    With a layer from convection each magma temperature is solved until the layer belongs to its
    own flux.
    """
    cfg, dirs = setup
    atmos, row = _column(setup, column, layer)
    T_magma = row['T_magma']
    solved = []
    try:
        for T in (T_magma, T_magma + STEP, T_magma - STEP):
            row['T_magma'] = T
            for _ in range(12):
                last = row['F_atm']
                update_surface_skin(cfg, row)
                agni_mod.update_agni_atmos(atmos, row, dirs, cfg)
                _, out = agni_mod.run_agni(atmos, 5, dirs, cfg, row, write_data=False)
                assert out['agni_converged'] and not out['atm_nonphysical'], (column, layer, T)
                for key in ('F_atm', 'F_olr', 'T_surf', 'F_atm_slope', 'F_atm_T_magma'):
                    row[key] = out[key]
                if layer != 'convection' or abs(row['F_atm'] - last) <= STEADY:
                    break
            else:
                pytest.fail(f'No steady surface layer for {column} at {T} K')
            solved.append(row.copy())
    finally:
        agni_mod.deallocate_atmos(atmos)
    middle, warm, cold = solved
    exact = (warm['F_atm'] - cold['F_atm']) / (2.0 * STEP)
    return middle['F_atm_slope'], black_body_slope(middle, cfg), exact


@nightly
def test_the_slope_leaves_the_solved_column_as_it_was(setup):
    """The slope step runs the column 2 times per unknown. Later the same column goes into the
    output file and to VULCAN, so all profiles, the contribution function and the optical depth
    must be those of the solution again."""
    cfg, dirs = setup
    atmos, row = _column(setup, 'reduced gas', 0.01)
    cfg.interior_energetics.surface_flux_law = 'held'
    try:
        _, out = agni_mod.run_agni(atmos, 5, dirs, cfg, row, write_data=False)
    finally:
        cfg.interior_energetics.surface_flux_law = 'follow'
    names = (
        'tmp tmpl p r heating_rate flux_tot flux_u_lw flux_u_sw contfunc_band tau_band'.split()
    )
    before = {name: np.array(getattr(atmos, name)) for name in names}
    assert out['agni_converged'] and all(np.any(values != 0.0) for values in before.values())
    assert 0.0 < solved_flux_slope(atmos, cfg, row, out) < cfg.atmos_clim.surface_k / 0.01
    for name, values in before.items():
        np.testing.assert_allclose(getattr(atmos, name), values, rtol=1e-9, err_msg=name)
    agni_mod.deallocate_atmos(atmos)


def _stored():
    """Stored slopes [W m-2 K-1] of each column and layer, in the order of `_solves`."""
    table = pd.read_csv(STORED, comment='#')
    assert not table.duplicated(['gas', 'layer']).any()
    layers = {str(d): d for d in LAYERS}
    rows = table.itertuples(index=False)
    return {(r.gas, layers[r.layer]): (r.code, r.black_body, r.solves) for r in rows}


def _draw(found):
    """Slope of the code against that of the solves, one panel per layer."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.2), sharey=True)
    x = np.arange(len(COLUMNS))
    for ax, layer in zip(axes, LAYERS, strict=True):
        code, black_body, exact = np.array([found[c, layer] for c in COLUMNS]).T
        limit = np.maximum(SLOPE_RTOL * np.abs(exact), SLOPE_ATOL)
        ax.errorbar(x, exact, limit, fmt='s', ms=9, mfc='none', capsize=4, label='3 solves')
        ax.plot(x, code, 'o', ms=4, label='slope of the code')
        ax.plot(x, black_body, 'x', ms=7, label='black body')
        ax.set_yscale('log')
        ax.set_xticks(x, list(COLUMNS))
        ax.set_yticks([5, 10, 20, 50, 100], ['5', '10', '20', '50', '100'])
        # Fixed: the automatic range of shared log axes differs between matplotlib versions
        ax.set(xlim=(-0.5, len(x) - 0.5), ylim=(4, 130))
        ax.set_title('(a)' if layer == 0.01 else '(b)')
    axes[0].set_ylabel(r'Slope [W m$^{-2}$ K$^{-1}$]')
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    handles, names = axes[0].get_legend_handles_labels()
    legend = fig.legend(handles, names, loc='upper center', ncols=3)
    fig.canvas.draw()
    boxes = [
        box for ax in axes for box in (ax.get_window_extent(), ax.title.get_window_extent())
    ]
    assert not legend.get_window_extent().count_overlaps(boxes)
    return fig


@nightly
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_slope_is_the_derivative_of_the_solved_flux(setup, validation_plot, caplog):
    """Validation: the slope from the matrix of the column agrees with 2 more solves at 5 K more
    and 5 K less within 3 % or 0.005 W m-2 K-1. A layer that convection sets gets thinner at a
    higher flux, which the solves repeat. The slope of a black body misses each thick column."""
    found = {(c, d): _solves(setup, c, d) for c in COLUMNS for d in LAYERS}
    assert 'No slope from this atmosphere column' not in caplog.text
    for (column, layer), (slope, black_body, exact) in found.items():
        limit = max(SLOPE_RTOL * abs(exact), SLOPE_ATOL)
        assert slope == pytest.approx(exact, abs=limit), (column, layer)
        if column in THICK:
            assert abs(black_body - exact) > 3.0 * limit, (column, layer)
    stored = _stored()
    assert stored.keys() == found.keys()
    for case, slopes in found.items():
        assert slopes == pytest.approx(stored[case], rel=SAME_RTOL), (case, STORED.name)
    validation_plot(lambda: _draw(stored), 'atmos_clim_flux_slope_columns')
