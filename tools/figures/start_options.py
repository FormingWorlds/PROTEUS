"""Draw the mantle profiles for the initial thermal conditions guide.

Run `python -m tools.figures.start_options` from the repository root with the
PALEOS tables in FWL_DATA. The calculation stops before the first cooling step.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import numpy as np
from scipy.constants import Stefan_Boltzmann, bar

from proteus.config import read_config_object
from proteus.interior_energetics.common import Interior_t
from proteus.interior_energetics.wrapper import (
    get_nlevb,
    run_interior,
    solve_structure,
    update_structure_from_interior,
)
from proteus.interior_struct.zalmoxis import _density_cache
from proteus.utils.coupler import ZeroHelpfileRow

ROOT = Path(__file__).resolve().parents[2]
SURFACE_PRESSURE_PA = bar  # Surface anchor in compute_initial_entropy.
SURFACE = ('isothermal', 'linear', 'adiabatic')
MODES = (*SURFACE, 'liquidus_super', 'adiabatic_from_cmb', 'accretion', 'isentropic')


def start(mode, directory):
    """Return the Aragog start and the corresponding pressure-entropy tables.

    Parameters
    ----------
    mode : str
        Value of planet.temperature_mode.
    directory : Path
        Empty output directory for this structure solve.

    Returns
    -------
    tuple
        Pressure [Pa], temperature [K] and melt fraction [1] at cell centres,
        and the anchor entropy [J/(kg K)].
    EntropyEOS
        Tables for the solidus and liquidus.
    """
    config = read_config_object(ROOT / 'input/minimal.toml')
    planet = config.planet
    # Keep the legend and caption tied to the inputs from minimal.toml.
    structure = config.interior_struct
    assert planet.mass_tot == 1 and structure.core_frac_mode == 'mass'
    assert structure.core_frac == 0.325 and structure.zalmoxis.mantle_eos == 'PALEOS:MgSiO3'
    assert planet.tsurf_init == 4000
    assert planet.ini_dsdr == -4.698e-6 and planet.ini_entropy == 3900
    assert planet.tcenter_init == planet.tcmb_init == 6000 and planet.delta_T_super == 500
    assert planet.f_accretion == 0.04 and planet.f_differentiation == 0.50
    planet.temperature_mode = mode
    if mode in SURFACE:
        planet.tsurf_init = 3000.0

    # The first structure call precedes the stellar update in Proteus.start.
    row = ZeroHelpfileRow()
    flux = Stefan_Boltzmann * planet.tsurf_init**4
    row.update(T_eqm=2000.0, F_atm=flux, F_int=flux)
    (directory / 'data').mkdir(parents=True)
    dirs = {'output': str(directory)}
    # These are independent starts of the same mass, which otherwise share a density seed.
    _density_cache.clear()
    solve_structure(dirs, config, None, row, str(directory), thermal_solve=False)
    interior = Interior_t(get_nlevb(config), eos_dir=config.interior_struct.eos_dir)
    interior.ic = 1
    run_interior(dirs, config, None, row, interior, write_data=False)
    state = interior.aragog_solver.get_state()
    eos = interior.aragog_solver.entropy_eos
    p, t, phi = (np.ravel(v) for v in (state.P_stag, state.T_stag, state.phi_stag))
    assert not state.failed and np.isfinite([p, t, phi]).all()
    assert np.all(np.diff(p) < 0) and p.min() > 0 and t.min() > 0
    assert 0 <= phi.min() <= phi.max() <= 1

    # Aragog applies ini_dsdr at the arithmetic midpoint of each pair of radii.
    radius = np.ravel(state.r_basic)
    depth = radius[-1] - (radius[1:] + radius[:-1]) / 2
    entropy = np.ravel(state.S_final)
    anchor = entropy + planet.ini_dsdr * depth
    np.testing.assert_allclose(anchor, anchor[0], rtol=1e-10)
    if mode == 'accretion':
        assert row['T_surface_initial'] == row['T_surf_accr'] > 0
    if mode == 'isentropic':
        np.testing.assert_allclose(anchor, planet.ini_entropy)
    elif mode != 'liquidus_super':
        pressure, target = (
            SURFACE_PRESSURE_PA,
            row['T_surf_accr'] if mode == 'accretion' else planet.tsurf_init,
        )
        if mode == 'adiabatic_from_cmb':
            pressure, target = row['P_cmb'], planet.tcmb_init
        np.testing.assert_allclose(eos.temperature(pressure, anchor[0]), target, atol=1)
    warming = t - eos.temperature(p, anchor)
    print(f'{mode}: S = {anchor[0]:.4f} J/(kg K), maximum change {warming.max():.2f} K')
    if mode == 'liquidus_super':
        from proteus.interior_energetics.common import solve_superliquidus_entropy_from_tables

        result = solve_superliquidus_entropy_from_tables(config, row, interior._spider_eos_dir)
        assert not result['clamped']
        np.testing.assert_allclose(result['S_target'], anchor[0])
        print(
            f'Uniform superheat {result["achieved_superheat"]:.2f} K at {result["binding_P"] / 1e9:.2f} GPa'
        )
        margin = t - eos.temperature(p, eos.liquidus_entropy(p))
        print(
            f'Minimum cell superheat {margin.min():.2f} K at {p[margin.argmin()] / 1e9:.2f} GPa'
        )
        assert np.all(phi == 1)
    print(f'{mode}: deepest cell {p.max() / 1e9:.2f} GPa')
    if mode in SURFACE:
        report_structure_update(dirs, config, row, interior)
    return (p, t, phi, anchor[0]), eos


def report_structure_update(dirs, config, row, interior):
    """Report the radius [m], changes in radius and interior mass [%] at zero time.

    The core table excess is the largest pressure excursion beyond the
    table as a fraction of its pressure range.

    Parameters
    ----------
    dirs : dict
        Output paths for the structure calculation.
    config : Config
        Inputs for the initial profile.
    row : dict
        Initial state, updated in place.
    interior : Interior_t
        Aragog state before the first cooling step.
    """
    mode = config.planet.temperature_mode
    initial_radius, initial_mass = row['R_int'], row['M_int']
    row.update(struct_ref_T_magma=row['T_magma'], struct_ref_Phi=row['Phi_global'])
    update_structure_from_interior(dirs, config, row, interior, force=True)
    assert not interior.structure_stale
    radius_change = 100 * (row['R_int'] / initial_radius - 1)
    mass_change = 100 * (row['M_int'] / initial_mass - 1)
    assert abs(mass_change) < 0.1, f'{mode}: mass change {mass_change:+.4f}%'
    print(
        f'{mode}: radius {initial_radius:.1f} to {row["R_int"]:.1f} m ({radius_change:+.3f}%)'
    )
    print(
        f'{mode}: mass {mass_change:+.4f}%, core table excess {row["struct_core_T_excess"]:.5f}'
    )


@mpl.rc_context()
def draw(profiles, eos, variant):
    """Plot cell temperatures [K] and melt fractions against pressure [GPa].

    Parameters
    ----------
    profiles : dict
        One entry from start per mode.
    eos : EntropyEOS
        Common PALEOS tables of the mantle.
    variant : str
        Light or dark documentation style.
    """
    import proteus_mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image
    from tools._figure_geometry import measure

    from proteus.utils.plot import style_neutral

    suffix = {'light': '', 'dark': '_dark'}[variant]
    proteus_mpl.use(variant)
    fig = Figure(figsize=(10, 7.6), dpi=180)
    canvas = FigureCanvasAgg(fig)
    temp, melt = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(bottom=0.39, top=0.92, left=0.10, right=0.97, wspace=0.10)
    labels = {
        'liquidus_super': 'liquidus_super\ndelta_T_super = 500 K',
        'adiabatic_from_cmb': 'adiabatic_from_cmb\ntcmb_init = 6000 K',
        'adiabatic': 'adiabatic, isothermal, linear\ntsurf_init = 3000 K',
        'accretion': 'accretion\nf_accretion = 0.04, f_differentiation = 0.50',
        'isentropic': 'isentropic\nini_entropy = 3900 J/(kg K)',
    }
    for index, (mode, label) in enumerate(labels.items()):
        p, t, phi, _ = profiles[mode]
        for ax, x in ((temp, t), (melt, phi)):
            ax.plot(
                x,
                p / 1e9,
                label=label,
                marker='o^sDv'[index],
                markersize=5,
                markevery=(index * 3, 16),
            )
    pressure = np.linspace(SURFACE_PRESSURE_PA, max(profiles[k][0].max() for k in labels), 500)
    for name, entropy, ls in [
        ('Solidus', eos.solidus_entropy, ':'),
        ('Liquidus', eos.liquidus_entropy, '--'),
    ]:
        temp.plot(
            eos.temperature(pressure, entropy(pressure)),
            pressure / 1e9,
            ls=ls,
            color=style_neutral(0.4),
            label=name,
        )
    temp.set(xlabel='Temperature (K)', ylabel='Pressure (GPa)')
    temp.set_title('(a) Temperature', weight=600)
    temp.invert_yaxis()
    melt.set_title('(b) Melt fraction', weight=600)
    melt.set(xlabel='Melt fraction', xlim=(-0.04, 1.04))
    for ax in (temp, melt):
        ax.tick_params(which='both', direction='in', top=True, right=True)
    legend = fig.legend(
        *temp.get_legend_handles_labels(),
        loc='lower center',
        ncols=2,
        frameon=False,
        fontsize=11,
        columnspacing=2,
        labelspacing=0.65,
    )
    geometry = measure(fig, bbox_inches='standard')
    for ax in (temp, melt):
        assert ax.xaxis.label.get_window_extent().y0 > legend.get_window_extent().y1
    print(variant, geometry)
    for key in ('cut_off', 'tick_overlaps', 'tick_crowding', 'covered'):
        assert not geometry[key], f'{key}: {geometry[key]}'
    target = ROOT / 'docs/assets' / f'start_options{suffix}.avif'
    image = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert('RGB')
    with TemporaryDirectory(dir=target.parent) as work:
        staged = Path(work) / target.name
        image.save(staged, quality=80)
        staged.replace(target)


def main():
    """Calculate all seven starts and render both documentation themes."""
    profiles = {}
    with TemporaryDirectory() as work:
        for mode in MODES:
            profiles[mode], eos = start(mode, Path(work) / mode)
    for mode in SURFACE[:-1]:
        np.testing.assert_allclose(profiles[mode][3], profiles['adiabatic'][3], rtol=1e-10)
    for variant in ('light', 'dark'):
        draw(profiles, eos, variant)


if __name__ == '__main__':
    main()
