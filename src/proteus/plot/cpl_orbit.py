from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cmcrameri import cm
from mpl_toolkits.axes_grid1 import make_axes_locatable

from proteus.orbit.satellite import _solve_e_stationary
from proteus.orbit.wrapper import read_tides_data
from proteus.utils.constants import (
    AU,
    M_earth,
    R_earth,
    const_G,
    secs_per_day,
    secs_per_hour,
    secs_per_year,
)
from proteus.utils.plot import FADE_MID_GREY, sample_output, style_neutral

if TYPE_CHECKING:
    from proteus import Proteus

log = logging.getLogger('fwl.' + __name__)


def plot_orbit(
    hf_all: pd.DataFrame,
    output_dir: str,
    has_sat: bool,
    plot_format: str = 'pdf',
    t0: float = 100.0,
):
    time = np.array(hf_all['Time'])
    if np.amax(time) <= t0:
        log.debug('Insufficient data to make plot_orbit')
        return

    log.info('Plot orbit')

    # Plotting parameters
    lw = 2.0
    figscale = 1.2
    yext = 1.05

    # 3 Rows (Semi-major axis, Eccentricity, Timescales)
    # 2 Columns (Planet on left, Satellite on right)
    fig, axs = plt.subplots(3, 2, figsize=(11 * figscale, 9 * figscale), sharex=True)

    # ----------------- COLUMN 0: PLANET -----------------
    # Panel 0,0: Planet Semi-major Axis
    y_a_pl = hf_all['semimajorax'] / AU
    axs[0, 0].plot(time, y_a_pl, lw=lw, color=style_neutral())
    axs[0, 0].set_ylabel('Semi-major Axis [AU]')
    axs[0, 0].set_ylim(np.amin(y_a_pl) / yext, np.amax(y_a_pl) * yext)
    axs[0, 0].set_title('Planet Orbiting Star')
    axs[0, 0].grid(alpha=0.2)

    # Panel 1,0: Planet Eccentricity
    y_e_pl = hf_all['eccentricity']
    axs[1, 0].plot(time, y_e_pl, lw=lw, color='tab:blue')
    axs[1, 0].set_ylabel('Eccentricity')
    ymin_e_pl = np.amin(y_e_pl) / yext
    ymax_e_pl = max(np.amax(y_e_pl) * yext, ymin_e_pl + 0.01)
    axs[1, 0].set_ylim(ymin_e_pl, ymax_e_pl)
    axs[1, 0].grid(alpha=0.2)

    # Panel 2,0: Planet Rotational & Orbital Periods (Time comparison)
    p_orb_pl = hf_all['orbital_period'] / secs_per_day
    p_spin_pl = hf_all['axial_period'] / secs_per_hour

    # Left Y-axis: Orbital Period
    ax_left = axs[2, 0]
    l1 = ax_left.plot(time, p_orb_pl, lw=lw, label='Orbital Period', color='tab:orange')
    ax_left.set_ylabel('Orbital Period [days]', color='tab:orange')
    ax_left.tick_params(axis='y', labelcolor='tab:orange')
    ax_left.set_yscale('log')
    # Add a small buffer to the y-limits to avoid clipping the data points
    ax_left.set_ylim(np.amin(p_orb_pl) / yext, np.amax(p_orb_pl) * yext)
    ax_left.grid(alpha=0.2, which='both')

    # Right Y-axis: Spin Period
    ax_right = ax_left.twinx()
    l2 = ax_right.plot(time, p_spin_pl, lw=lw, label='Axial Spin Period', color='tab:red')
    ax_right.set_ylabel('Axial Spin Period [hours]', color='tab:red')
    ax_right.tick_params(axis='y', labelcolor='tab:red')
    ax_right.set_yscale('log')

    # Above the panel: loc='best' would not see the line of the right axis
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax_left.legend(lines, labels, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncols=2)

    # ----------------- COLUMN 1: SATELLITE -----------------
    if has_sat:
        # Panel 0,1: Satellite Semi-major Axis
        # Using AU to keep consistent scale, or feel free to use e.g. 1e6 meters or Earth-Radii
        y_a_sat = hf_all['semimajorax_sat'] / R_earth
        axs[0, 1].plot(time, y_a_sat, lw=lw, color=style_neutral())
        axs[0, 1].set_ylabel('Semi-major Axis [R_earth]')
        axs[0, 1].set_ylim(np.amin(y_a_sat) / yext, np.amax(y_a_sat) * yext)
        axs[0, 1].set_title('Satellite Orbiting Planet')
        axs[0, 1].grid(alpha=0.2)

        # Panel 1,1: Satellite Eccentricity
        y_e_sat = hf_all['eccentricity_sat']
        axs[1, 1].plot(time, y_e_sat, lw=lw, color='tab:blue')
        axs[1, 1].set_ylabel('Eccentricity')
        ymin_e_sat = np.amin(y_e_sat) / yext
        ymax_e_sat = max(np.amax(y_e_sat) * yext, ymin_e_sat + 0.01)
        axs[1, 1].set_ylim(ymin_e_sat, ymax_e_sat)
        axs[1, 1].grid(alpha=0.2)

        # Panel 2,1: Satellite Periods & Optional Precession
        p_orb_sat = hf_all['orbital_period_sat'] / secs_per_hour
        p_spin_sat = hf_all['axial_period_sat'] / secs_per_hour

        axs[2, 1].plot(time, p_orb_sat, lw=lw, label='Orbital Period', color='tab:orange')
        axs[2, 1].plot(time, p_spin_sat, lw=lw, label='Axial Spin Period', color='tab:red')
        axs[2, 1].set_ylabel('Periods [hours]')
        axs[2, 1].set_yscale('log')
        axs[2, 1].legend(loc='best')
        axs[2, 1].grid(alpha=0.2, which='both')
    else:
        # Gracefully leave satellite panels blank/notate if not simulated
        for row in range(3):
            axs[row, 1].text(
                0.5,
                0.5,
                'No Satellite Data',
                transform=axs[row, 1].transAxes,
                ha='center',
                va='center',
                color=style_neutral(FADE_MID_GREY),
            )

    # ----------------- SHARED X-AXIS CONFIG -----------------
    for ax in axs.flat:
        ax.set_xscale('log')
        ax.set_xlim(left=t0, right=np.amax(time))

    axs[2, 0].set_xlabel('Time [yr]')
    axs[2, 1].set_xlabel('Time [yr]')

    fig.tight_layout()

    # Save the figure
    fpath = os.path.join(output_dir, 'plots', 'plot_orbit.%s' % plot_format)
    fig.savefig(fpath, dpi=200, bbox_inches='tight')

    plt.close(fig)
    plt.ioff()


def plot_orbit_system(
    hf_all: pd.DataFrame,
    output_dir: str,
    is_satellite_system: bool,
    plot_format: str = 'pdf',
    t0=1e3,
):
    """Plot the orbit(s) actually being evolved, as seen from the body they
    orbit -- either the planet around the star (``star_planet_model``
    active) or the satellite around the planet (``planet_satellite_model``
    active). ``orbit.star_planet_model`` and ``orbit.planet_satellite_model``
    are mutually exclusive (enforced at config load), so exactly one of
    these two views is ever meaningful for a given run: plotting both in one
    AU-scaled panel previously buried the satellite's orbit (~400x smaller
    than a 1 AU planet-star separation) as an invisible speck. ``is_satellite_system``
    picks the one that actually evolves, each drawn in its own natural
    length unit (AU around the star, R_earth around the planet).
    """
    if np.amax(hf_all['Time']) <= t0 + 1:
        log.debug('Insufficient data to make plot_system')
        return

    log.info('Plot orbit_system')

    if is_satellite_system:
        center_label = 'Planet'
        center_marker = 'o'
        center_color = 'tab:blue'
        sma_col = 'semimajorax_sat'
        ecc_col = 'eccentricity_sat'
        roche_col = 'roche_limit_sat'
        length_unit = R_earth
        length_unit_label = 'R_earth'
        orbit_label = 'Satellite orbit'
    else:
        center_label = 'Star'
        center_marker = '*'
        center_color = 'orange'
        sma_col = 'semimajorax'
        ecc_col = 'eccentricity'
        roche_col = 'roche_limit'
        length_unit = AU
        length_unit_label = 'AU'
        orbit_label = 'Planet orbit'

    # Plotting parameters
    lw_orb = 1.2
    figscale = 1.4
    fig, ax = plt.subplots(1, 1, figsize=(4 * figscale, 4 * figscale))

    # plot central body
    ax.scatter(
        0, 0, color=center_color, s=60, zorder=4, label=center_label, marker=center_marker
    )

    # Colors
    times = np.array(hf_all['Time'][:])
    norm = mpl.colors.LogNorm(vmin=t0, vmax=times[-1])
    sm = plt.cm.ScalarMappable(cmap=cm.batlow, norm=norm)
    sm.set_array([])

    # plot orbit at time
    t = np.linspace(0, np.pi * 2, 80)

    def _plot_orbit_snapshot(i):
        hf_row = hf_all.iloc[i]
        col = sm.to_rgba(hf_row['Time'])

        # orbit parameters
        a = hf_row[sma_col] / length_unit
        e = hf_row[ecc_col]
        b = a * np.sqrt(1 - e * e)

        # location of focus
        f = a * e

        # plot orbit ellipse
        x = a * np.cos(t) - f
        y = b * np.sin(t)
        ax.plot(x, y, color=col, alpha=0.8, zorder=5, lw=lw_orb)

        return max(rmax, np.amax(np.abs(x)))

    # make orbits
    rmax = 0.01
    for i in range(len(hf_all)):
        rmax = max(_plot_orbit_snapshot(i), rmax)

    # roche radius of the central body
    roche = hf_all.iloc[-1][roche_col] / length_unit
    ax.plot(roche * np.cos(t), roche * np.sin(t), ls='dashed', c='tab:red', label='Roche limit')

    # Plot colourbar
    divider = make_axes_locatable(ax)
    cax = divider.append_axes('bottom', size='5%', pad=-0.2)
    cbar = fig.colorbar(sm, cax=cax, orientation='horizontal')
    cbar.set_label('Time [yr]')

    # dummy label
    ax.plot([], [], label=orbit_label, c='purple', lw=lw_orb)

    # decorate
    rmax *= 1.2
    lims = (-rmax, rmax)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xticklabels([])
    ax.set_ylabel(f'Distance [{length_unit_label}]')
    ax.grid(zorder=0, alpha=0.3)
    ax.legend(loc='upper right')

    plt.close()
    plt.ioff()

    fig.tight_layout()

    fpath = os.path.join(output_dir, 'plots', 'plot_orbit_system.%s' % plot_format)
    fig.savefig(fpath, dpi=200, bbox_inches='tight')


def plot_evection(
    hf_all: pd.DataFrame,
    output_dir: str,
    plot_format: str = 'pdf',
    t0: float = 100.0,
    xscale: str = 'linear',
    t_max: float = 1e5,
    fine_t=None,
    fine_phi=None,
    filter_toggle_t=None,
):
    """Plot the evection diagnostics."""
    time = np.array(hf_all['Time'])
    if np.amax(time) <= t0:
        log.debug('Insufficient data to make plot_evection')
        return

    log.info('Plot evection')

    lw = 2.0
    figscale = 1.2
    yext = 1.05

    fig, axs = plt.subplots(4, 1, figsize=(11 * figscale, 9 * figscale), sharex=True)

    Omega_earth = np.sqrt(const_G * M_earth / R_earth**3)
    Omega_sun = 2 * np.pi / secs_per_year
    J_star = 0.315
    Lambda = np.sqrt(1.5 * J_star * Omega_earth / Omega_sun)
    Omega_ratio = Omega_sun / Omega_earth

    a_prime = (hf_all['semimajorax_sat'] / R_earth).to_numpy()
    e_arr = hf_all['eccentricity_sat'].to_numpy()
    s_prime = (2 * np.pi / hf_all['axial_period'].to_numpy()) / Omega_earth

    with np.errstate(invalid='ignore'):
        a_res = (Lambda * s_prime / (1.0 - e_arr**2)) ** (4.0 / 7.0)

    e_s = np.array(
        [
            _solve_e_stationary(a_prime[i], s_prime[i], Lambda, Omega_ratio)
            for i in range(len(a_prime))
        ]
    )

    # Panel (a): a' and a'_res
    y_a_sat = hf_all['semimajorax_sat'] / R_earth
    axs[0].plot(
        time, a_res, lw=lw, ls='--', color='#a8c6e8', label="a'_res (evection)", zorder=2
    )
    axs[0].plot(time, y_a_sat, lw=lw, color=style_neutral(), label="a' (satellite)", zorder=3)
    axs[0].set_ylabel('Semi-major Axis [R_Earth]')
    axs[0].set_ylim(np.amin(y_a_sat) / yext, np.amax(y_a_sat) * yext)
    axs[0].set_title('Satellite Orbiting Planet')
    axs[0].legend(loc='best', fontsize=9, framealpha=0.9)
    axs[0].grid(alpha=0.2)

    # Panel (b): e_s and e
    y_e_sat = hf_all['eccentricity_sat']
    axs[1].plot(time, y_e_sat, lw=lw, color='tab:blue', label='e', zorder=2)
    axs[1].plot(
        time, e_s, lw=lw, ls='--', color='#ff8c00', label='e_s (stable stationary)', zorder=3
    )
    axs[1].set_ylabel('Eccentricity')
    ymin_e_sat = np.amin(y_e_sat) / yext
    ymax_e_sat = max(np.amax(y_e_sat) * yext, ymin_e_sat + 0.01)
    axs[1].set_ylim(ymin_e_sat, ymax_e_sat)
    axs[1].legend(loc='best', fontsize=9, framealpha=0.9)
    axs[1].grid(alpha=0.2)

    # Panel (c): Resonance/evection angle.
    if fine_t is not None and fine_phi is not None:
        y_evec = np.mod(np.asarray(fine_phi), 2 * np.pi)
        t_evec = np.asarray(fine_t)
    else:
        y_evec = hf_all['evection_angle'].to_numpy().copy()
        if np.ptp(y_evec) < 2 * np.pi - 1e-9:
            pass  # pure libration: bounded already, no wrap needed
        else:
            y_evec = np.mod(y_evec, 2 * np.pi)
        t_evec = time
        log.debug(
            'plot_evection: no fine phi trace supplied -- panel (c) uses '
            'the coarse, potentially aliased evection_angle column'
        )

    axs[2].plot(t_evec, y_evec, lw=0.8 if fine_t is not None else lw, color='tab:green')
    axs[2].set_ylabel('Evection Angle [rad]')
    axs[2].set_yticks([0, np.pi, 2 * np.pi])
    axs[2].set_yticklabels(['0', r'$\pi$', r'$2\pi$'])
    axs[2].set_ylim(-0.1, 2 * np.pi + 0.1)
    axs[2].grid(alpha=0.2)
    if filter_toggle_t is not None:
        axs[2].axvline(
            filter_toggle_t,
            color='crimson',
            ls=':',
            lw=1.2,
            alpha=0.7,
            label=f'filter activates (t~{filter_toggle_t:.0f} yr)',
        )
        axs[2].legend(loc='upper right', fontsize=9, framealpha=0.9)
    if fine_t is None:
        pass

    # Panel (d): total AM and normalized planet spin
    norm_SR = Omega_earth
    norm_MoI = 0.335 * M_earth * R_earth**2
    norm_AM = norm_MoI * norm_SR

    y_AM = hf_all['plan_sat_am'] / norm_AM
    axs[3].plot(
        time, y_AM, lw=lw, label='Normalized Angular Momentum', color='tab:orange', zorder=3
    )

    Omega_p_arr = 2 * np.pi / hf_all['axial_period'].to_numpy()
    s_p_prime = Omega_p_arr / norm_SR
    axs[3].plot(
        time,
        s_p_prime,
        lw=lw,
        ls='-.',
        label="Planet Spin, s_p' (normalized)",
        color='tab:red',
        zorder=2,
    )

    axs[3].set_ylabel('Normalized AM / Spin')
    axs[3].set_ylim(0.0, 1.0)
    axs[3].legend(loc='best', fontsize=9, framealpha=0.9)
    axs[3].grid(alpha=0.2)

    for ax in (axs[0], axs[1], axs[3]):
        if filter_toggle_t is not None:
            ax.axvline(filter_toggle_t, color='crimson', ls=':', lw=1.0, alpha=0.5)

    if xscale == 'log':
        for ax in axs.flat:
            ax.set_xscale('log')
            ax.set_xlim(left=t0, right=t_max)
        axs[3].set_xlabel('Time [log10(yr)]')
    else:
        import matplotlib.ticker as mticker

        for ax in axs.flat:
            ax.set_xscale('linear')
            ax.set_xlim(left=0.0, right=t_max)
            ax.xaxis.set_major_locator(mticker.MultipleLocator(1e4))
        axs[3].set_xlabel('Time [yr]')

    fig.tight_layout()

    # Save figure
    os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)
    fpath = os.path.join(output_dir, 'plots', 'plot_evection.%s' % plot_format)
    fig.savefig(fpath, dpi=200, bbox_inches='tight')

    plt.close(fig)
    plt.ioff()


def plot_lovenumber(
    output_dir: str, times: list | np.ndarray, data: list, plot_format: str = 'pdf'
):
    if times is None or len(times) == 0:
        log.debug('No times provided for plot_lovenumber')
        return

    if np.amax(times) < 2:
        log.debug('Insufficient data to make plot_lovenumber')
        return

    log.info('Plot Lovenumber')

    # Structure data by unique mode across all time steps
    # Key: (n, m, k), Value: dict of array lists
    modes = {}

    for i, time in enumerate(times):
        ds = data[i]

        n_arr = ds['n'][:]
        m_arr = ds['m'][:]
        k_arr = ds['k'][:]
        sigma_arr = ds['sigma_range'][:]
        raw_imag = ds['knms_total']
        knms_total = raw_imag[0, :] + 1j * raw_imag[1, :]

        # Group data per mode index
        for j in range(len(n_arr)):
            mode_key = (int(n_arr[j]), int(m_arr[j]), int(k_arr[j]))
            if mode_key not in modes:
                modes[mode_key] = {
                    'time': [],
                    'sigma': [],
                    'real_log': [],
                    'imag_log': [],
                    'real_raw': [],
                    'imag_raw': [],
                }

            real_val = (
                np.log10(np.abs(knms_total[j].real)) if knms_total[j].real != 0 else -np.inf
            )
            imag_val = (
                np.log10(np.abs(knms_total[j].imag)) if knms_total[j].imag != 0 else -np.inf
            )

            modes[mode_key]['time'].append(time)
            modes[mode_key]['sigma'].append(np.abs(sigma_arr[j]))
            modes[mode_key]['real_log'].append(real_val)
            modes[mode_key]['imag_log'].append(imag_val)
            modes[mode_key]['real_raw'].append(knms_total[j].real)
            modes[mode_key]['imag_raw'].append(knms_total[j].imag)

    # Determine global colorbar bounds across all mode points
    all_real_log = [
        val for mode in modes.values() for val in mode['real_log'] if np.isfinite(val)
    ]
    all_imag_log = [
        val for mode in modes.values() for val in mode['imag_log'] if np.isfinite(val)
    ]

    if not all_real_log or not all_imag_log:
        log.warning('No valid non-zero Love numbers to plot.')
        return

    vmin_real, vmax_real = np.min(all_real_log), np.max(all_real_log)
    vmin_imag, vmax_imag = np.min(all_imag_log), np.max(all_imag_log)

    # Thresholds beyond which a Love number is likely dominated by a
    # normal-mode (seismic) resonance in the body's rheological structure
    real_resonance_thresh = 1.5
    imag_resonance_thresh = 1.0

    # Setup Figure
    scale = 1.0
    fig, axs = plt.subplots(1, 2, figsize=(14 * scale, 6 * scale), sharey=True)

    cmap_real = cm.batlow
    cmap_imag = cm.imola

    # Plot connecting lines and mode markers
    for mode_key, mode_data in modes.items():
        # Sort trajectories chronologically by time
        sort_idx = np.argsort(mode_data['time'])
        t_sorted = np.array(mode_data['time'])[sort_idx]
        y_vals = np.array(mode_data['sigma'])[sort_idx]
        real_vals = np.array(mode_data['real_log'])[sort_idx]
        imag_vals = np.array(mode_data['imag_log'])[sort_idx]
        real_raw = np.array(mode_data['real_raw'])[sort_idx]
        imag_raw = np.array(mode_data['imag_raw'])[sort_idx]

        # Drop t=0: log10(0) is -inf, and a single instant at the very
        # start of the run adds nothing to this log-time plot.
        keep = t_sorted > 0
        t_sorted = t_sorted[keep]
        x_vals = np.log10(t_sorted)
        y_vals = y_vals[keep]
        real_vals = real_vals[keep]
        imag_vals = imag_vals[keep]
        real_raw = real_raw[keep]
        imag_raw = imag_raw[keep]

        # Points where the Love number is likely near a normal-mode resonance
        near_resonance = (real_raw > real_resonance_thresh) | (imag_raw > imag_resonance_thresh)

        # Draw connecting trajectory lines across time
        grey = style_neutral(FADE_MID_GREY)
        axs[0].plot(
            x_vals, y_vals, color=grey, linestyle='-', linewidth=0.8, alpha=0.4, zorder=1
        )
        axs[1].plot(
            x_vals, y_vals, color=grey, linestyle='-', linewidth=0.8, alpha=0.4, zorder=1
        )

        # Overlay scatter points colored by magnitude
        sc_real = axs[0].scatter(
            x_vals,
            y_vals,
            c=real_vals,
            cmap=cmap_real,
            vmin=vmin_real,
            vmax=vmax_real,
            edgecolors='none',
            s=20,
            alpha=0.8,
            zorder=2,
        )

        sc_imag = axs[1].scatter(
            x_vals,
            y_vals,
            c=imag_vals,
            cmap=cmap_imag,
            vmin=vmin_imag,
            vmax=vmax_imag,
            edgecolors='none',
            s=20,
            alpha=0.8,
            zorder=2,
        )

        # Ring out points beyond the resonance thresholds, on both panels
        if np.any(near_resonance):
            for ax in axs:
                ax.scatter(
                    x_vals[near_resonance],
                    y_vals[near_resonance],
                    facecolors='none',
                    edgecolors='red',
                    marker='o',
                    s=70,
                    linewidths=1.2,
                    zorder=3,
                )

    # Formatting & Colorbars
    for ax in axs:
        ax.set_yscale('log')
        ax.set_xlabel(r'$\log_{10}(\text{Time [yr]})$')
        ax.grid(True, which='both', ls='--', alpha=0.5)

    axs[0].set_ylabel(r'Forcing Frequency $|\sigma|$ (Log Scale)')
    axs[0].set_title(r'Real Part: $\log_{10}(|\text{Re}(k_{nm})|)$')
    axs[1].set_title(r'Imaginary Part: $\log_{10}(|\text{Im}(k_{nm})|)$')

    resonance_proxy = mpl.lines.Line2D(
        [],
        [],
        marker='o',
        markerfacecolor='none',
        markeredgecolor='red',
        linestyle='none',
        markersize=8,
        label=rf'Seismic resonance ($\text{{Re}}>{real_resonance_thresh:g}$ or '
        rf'$\text{{Im}}>{imag_resonance_thresh:g}$)',
    )
    fig.legend(
        handles=[resonance_proxy],
        loc='lower center',
        bbox_to_anchor=(0.5, 1.0),
        ncol=1,
        frameon=False,
    )

    fig.colorbar(
        sc_real,
        ax=axs[0],
        orientation='vertical',
        shrink=0.8,
        label=r'$\log_{10}(|\text{Re}(k_{nm})|)$',
    )
    fig.colorbar(
        sc_imag,
        ax=axs[1],
        orientation='vertical',
        shrink=0.8,
        label=r'$\log_{10}(|\text{Im}(k_{nm})|)$',
    )

    fig.tight_layout()

    # Save figure
    os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)
    fpath = os.path.join(output_dir, 'plots', f'plot_lovenumber.{plot_format}')
    fig.savefig(fpath, dpi=200, bbox_inches='tight')

    plt.close(fig)
    plt.ioff()


def plot_orbit_entry(handler: Proteus):
    # read helpfile
    hf_all = pd.read_csv(
        os.path.join(handler.directories['output'], 'runtime_helpfile.csv'), sep=r'\s+'
    )

    # plots for orbit
    # make plot
    plot_orbit(
        hf_all,
        handler.directories['output'],
        handler.config.orbit.satellite.include_satellite,
        plot_format=handler.config.params.out.plot_fmt,
    )
    plot_orbit_system(
        hf_all,
        handler.directories['output'],
        handler.config.orbit.planet_satellite_model is not None,
        plot_format=handler.config.params.out.plot_fmt,
    )

    if handler.config.orbit.planet_satellite_model == 'ps1d_evec':
        # get data from fine output for evection angle
        fine_t, fine_phi = None, None
        fine_path = os.path.join(handler.directories['output/data'], 'fine_evection_data.csv')

        if os.path.exists(fine_path):
            try:
                fine_t, fine_phi = np.loadtxt(fine_path, skiprows=1, delimiter=',').T
            except Exception as e:
                log.warning(f'Failed to load fine evection data: {e}')

        plot_evection(
            hf_all,
            handler.directories['output'],
            plot_format=handler.config.params.out.plot_fmt,
            t0=1e1,
            xscale='linear',
            t_max=1e5,
            fine_t=fine_t,
            fine_phi=fine_phi,
        )

    # plots for tides
    # if obliqua plot the Lovenumber spectrum evolution
    if handler.config.orbit.module == 'obliqua':
        extension = '_obliqua.nc'

        plot_times, _ = sample_output(handler, extension=extension, tmin=1e3)
        log.info('Snapshots: %s', plot_times)

        data = read_tides_data(handler.directories['output'], 'obliqua', plot_times)

        plot_lovenumber(
            output_dir=handler.directories['output'],
            times=plot_times,
            data=data,
            plot_format=handler.config.params.out.plot_fmt,
        )


if __name__ == '__main__':
    from proteus.plot._cpl_helpers import get_handler_from_argv

    handler = get_handler_from_argv()
    plot_orbit_entry(handler)
