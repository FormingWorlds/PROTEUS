from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from cmcrameri import cm
from mpl_toolkits.axes_grid1 import make_axes_locatable

from proteus.interior_energetics.wrapper import read_interior_data
from proteus.utils.plot import sample_output

if TYPE_CHECKING:
    from proteus import Proteus

log = logging.getLogger('fwl.' + __name__)


def _flux_decades(flux: np.ndarray) -> np.ndarray:
    """Powers of ten that enclose the 5th to the 95th percentile of the upward fluxes.

    The percentiles keep the very high flux of the first snapshots and the nearly zero
    flux of single cells from setting the colour scale of the whole run.

    Parameters
    ----------
    flux : np.ndarray
        Heat flux, positive upward, in any unit.

    Returns
    -------
    np.ndarray
        At least 2 increasing powers of ten in the unit of ``flux``; 1 and 10 without an
        upward flux.
    """
    upward = flux[flux > 0.0]
    if upward.size == 0:
        return np.array([1.0, 10.0])
    low, high = np.log10(np.percentile(upward, [5, 95]))
    high = int(np.ceil(high))
    return 10.0 ** np.arange(min(int(np.floor(low)), high - 1), high + 1)


def plot_interior_cmesh(
    output_dir: str,
    times: list | np.ndarray,
    data: list,
    module: str,
    use_contour: bool = True,
    cblevels: int = 24,
    numticks: int = 5,
    plot_format: str = 'pdf',
):
    if len(data) < 3:
        log.warning('Too few samples to make interior_cmesh plot')
        return

    log.info('Plot interior colourmesh')

    # Downsample data?
    if len(data) < 1000:
        stride = int(1)
    else:
        stride = int(15)
    data = data[::-stride][::-1]  # keeps the last snapshot
    times = times[::-stride][::-1]
    nfiles = len(data)

    # Initialise plot
    scale = 1.0
    fig, axs = plt.subplots(4, 1, sharex=True, figsize=(5 * scale, 7 * scale))
    ax1, ax2, ax3, ax4 = axs
    for ax in axs:
        ax.set_ylabel('Pressure [GPa]')
    ax4.set_xlabel('Time [yr]')

    # Pressure [GPa] grid
    ds = data[0]
    if module == 'aragog':
        _is_entropy = 'pres_s' in ds
        arr_yb = ds['pres_s'] if _is_entropy else ds['pres_b']
    elif module == 'spider':
        _is_entropy = False
        arr_yb = ds.get_dict_values(['data', 'pressure_b']) * 1e-9
    nlev_b = len(arr_yb)

    # Create 2D arrays
    arr_z1 = np.zeros((nfiles, nlev_b), dtype=float)
    arr_z2 = np.zeros((nfiles, nlev_b), dtype=float)
    arr_z3 = np.zeros((nfiles, nlev_b), dtype=float)
    arr_z4 = np.zeros((nfiles, nlev_b), dtype=float)

    # Populate 2D arrays
    for i in range(nfiles):
        # Get 1D data for this index
        ds = data[i]
        if module == 'aragog':
            if _is_entropy:
                y_tmp = ds['temp_s'][:]
                y_phi = ds['phi_s'][:]
                y_vis = 10 ** ds['log10visc_s'][:] if 'log10visc_s' in ds else np.ones(nlev_b)
                y_flx = (
                    0.5 * (ds['Ftotal_b'][:-1] + ds['Ftotal_b'][1:])
                    if 'Ftotal_b' in ds
                    else np.zeros(nlev_b)
                )
            else:
                y_tmp = ds['temp_b'][:]
                y_phi = ds['phi_b'][:]
                y_vis = 10 ** ds['log10visc_b'][:]
                y_flx = ds['Fconv_b'][:]
        elif module == 'spider':
            y_tmp = ds.get_dict_values(['data', 'temp_b'])
            y_phi = ds.get_dict_values(['data', 'phi_b'])
            y_vis = ds.get_dict_values(['data', 'visc_b'])
            y_flx = ds.get_dict_values(['data', 'Jtot_b'])

        # Store these data in the 2D array
        for j in range(nlev_b):
            arr_z1[i, j] = y_tmp[j]
            arr_z2[i, j] = y_phi[j]
            arr_z3[i, j] = y_vis[j]
            arr_z4[i, j] = y_flx[j] / 1e3

    # Ensure that all values are float
    for a in (arr_z1, arr_z2, arr_z3, arr_z4, arr_yb):
        a = np.array(a, dtype=float)

    # Y-axis ticks
    yticks = np.linspace(np.amin(arr_yb), np.amax(arr_yb), 4)
    yticks = [round(v) for v in yticks]
    for ax in axs:
        ax.set_ylim([yticks[-1], yticks[0]])
        ax.set_yticks(yticks)

    # Plot panel label
    panel_labels = ['(a)', '(b)', '(c)', '(d)']
    for i in range(4):
        axs[i].text(
            0.015,
            0.97,
            panel_labels[i],
            transform=axs[i].transAxes,
            verticalalignment='top',
            horizontalalignment='left',
            fontsize=12,
            bbox=dict(boxstyle='square,pad=0.1', fc='white', alpha=0.4, linewidth=0),
        )

    # Plot temperature
    cmap = cm.lajolla
    cax = make_axes_locatable(ax1).append_axes('right', size='5%', pad=0.05)
    norm = mpl.colors.Normalize(vmin=np.amin(arr_z1), vmax=np.amax(arr_z1))
    if use_contour:
        cf = ax1.contourf(times, arr_yb, arr_z1.T, cmap=cmap, norm=norm, levels=cblevels)
    else:
        cf = ax1.pcolormesh(times, arr_yb, arr_z1.T, cmap=cmap, norm=norm, rasterized=True)
    cb = fig.colorbar(cf, cax=cax, orientation='vertical')
    cb.set_label('Temperature [K]')
    cb.set_ticks(
        [float(round(v, -2)) for v in np.linspace(np.amin(arr_z1), np.amax(arr_z1), numticks)]
    )

    # Plot melt fraction
    cmap = cm.grayC
    cax = make_axes_locatable(ax2).append_axes('right', size='5%', pad=0.05)
    norm = mpl.colors.Normalize(vmin=0.0, vmax=1.0, clip=True)
    if use_contour:
        cf = ax2.contourf(
            times,
            arr_yb,
            arr_z2.T,
            cmap=cmap,
            norm=norm,
            levels=np.linspace(0.0, 1.0, cblevels),
        )
    else:
        cf = ax2.pcolormesh(times, arr_yb, arr_z2.T, cmap=cmap, norm=norm, rasterized=True)
    cb = fig.colorbar(cf, cax=cax, orientation='vertical')
    cb.set_label('Melt fraction')
    cb.set_ticks(list(np.linspace(0.0, 1.0, numticks)))

    # Plot viscosity
    cmap = cm.imola_r
    cax = make_axes_locatable(ax3).append_axes('right', size='5%', pad=0.05)
    if np.amax(arr_z3) > 100.0 * np.amin(arr_z3):
        norm = mpl.colors.LogNorm(vmin=np.amin(arr_z3), vmax=np.amax(arr_z3))
    else:
        norm = mpl.colors.Normalize(vmin=np.amin(arr_z3), vmax=np.amax(arr_z3))
    if use_contour:
        cf = ax3.contourf(times, arr_yb, arr_z3.T, cmap=cmap, norm=norm, levels=cblevels)
    else:
        cf = ax3.pcolormesh(times, arr_yb, arr_z3.T, cmap=cmap, norm=norm, rasterized=True)
    cb = fig.colorbar(cf, cax=cax, orientation='vertical')
    cb.set_label('Viscosity [Pa s]')

    # Plot heat flux; black is a downward flux, or one below the colour scale
    cmap = cm.acton.with_extremes(under='k')
    cax = make_axes_locatable(ax4).append_axes('right', size='5%', pad=0.05)
    decades = _flux_decades(arr_z4)
    norm = mpl.colors.LogNorm(vmin=decades[0], vmax=decades[-1])
    arr_z4 = np.maximum(arr_z4, 0.5 * decades[0])
    if use_contour:
        levels = np.geomspace(decades[0], decades[-1], cblevels)
        cf = ax4.contourf(
            times, arr_yb, arr_z4.T, cmap=cmap, norm=norm, levels=levels, extend='both'
        )
    else:
        cf = ax4.pcolormesh(times, arr_yb, arr_z4.T, cmap=cmap, norm=norm, rasterized=True)
    cb = fig.colorbar(
        cf,
        cax=cax,
        orientation='vertical',
        extend='both',
        ticks=decades,
        format=mpl.ticker.LogFormatterMathtext(),
    )
    cb.set_label('Heat flux \n [kW m$^{-2}$]')
    ax4.set_xticks(np.linspace(times[0], times[-1], 5))

    fig.subplots_adjust(top=0.98, bottom=0.07, right=0.85, left=0.13, hspace=0.11)

    # Save plot
    fname = os.path.join(output_dir, 'plots', 'plot_interior_cmesh.%s' % plot_format)
    fig.savefig(fname, dpi=200, bbox_inches='tight')


def plot_interior_cmesh_entry(handler: Proteus):
    # Which module was used?
    module = handler.config.interior_energetics.module
    if module == 'spider':
        extension = '.json'
    elif module == 'aragog':
        extension = '_int.nc'
    else:
        log.warning(f"Cannot make interior_cmesh plot for module '{module}'")
        return

    # Get data
    plot_times, _ = sample_output(handler, extension=extension, nsamp=99999)
    data = read_interior_data(handler.directories['output'], module, plot_times)

    # Plot fixed set from above
    plot_interior_cmesh(
        output_dir=handler.directories['output'],
        times=plot_times,
        data=data,
        module=module,
        plot_format=handler.config.params.out.plot_fmt,
    )


if __name__ == '__main__':
    from proteus.plot._cpl_helpers import get_handler_from_argv

    handler = get_handler_from_argv()
    plot_interior_cmesh_entry(handler)
