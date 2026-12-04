from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.ticker import FormatStrFormatter, NullFormatter

from proteus.observe.common import read_eclipse, read_transit
from proteus.utils.plot import FADE_MID_GREY, latexify, style_neutral

if TYPE_CHECKING:
    from proteus import Proteus

log = logging.getLogger('fwl.' + __name__)

WAVE_KEY = 'Wavelength/um'


def _column_species_label(colname: str) -> tuple[str, bool]:
    """Return a normalized species label and whether it is the baseline spectrum."""

    stem = str(colname).split('/')[0]

    # Legacy format used in tests and older output tables.
    if stem.startswith('depth_'):
        stem = stem[len('depth_') :]

    if stem == 'None':
        return 'None', True

    # New leave-one-out format: <SPECIES>_removed/ppm
    if stem.endswith('_removed'):
        return stem[: -len('_removed')], False

    # Fallback for any other non-baseline series.
    return stem, False


def _in_range(df: pd.DataFrame | None, wlmin: float, wlmax: float) -> pd.DataFrame | None:
    """Return the rows of a spectrum table with wlmin <= wavelength <= wlmax [um]."""
    if df is None:
        return None
    wl = df[WAVE_KEY]
    return df[(wl >= wlmin) & (wl <= wlmax)]


def _split_columns(df: pd.DataFrame) -> tuple[str | None, dict[str, str]]:
    """Return the baseline column and a map from species to its leave-one-out column."""
    baseline, removed = None, {}
    for key in df.keys():
        if key == WAVE_KEY:
            continue
        lbl, is_baseline = _column_species_label(key)
        if is_baseline:
            baseline = key
        else:
            removed[lbl] = key
    return baseline, removed


def _plot_depth(ax, df: pd.DataFrame | None, kind: str, lw: float) -> None:
    """Draw the full-atmosphere depth [ppm] of one geometry, or a note when it is absent."""
    ax.set_ylabel(f'{kind.capitalize()} depth [ppm]')
    baseline = None if df is None else _split_columns(df)[0]
    if baseline is None:
        ax.text(0.5, 0.5, f'No {kind} spectrum', transform=ax.transAxes, ha='center')
        return
    ax.plot(df[WAVE_KEY], df[baseline], lw=lw, color=style_neutral(), zorder=6)


# Gas colours from the proteus-mpl palette, each the closest to the PROTEUS species
# colour of utils.plot; the second value is the lighter one for a dark background.
GAS_COLOURS = {
    'H2O': ('#1B6FA8', '#4FA3D9'),  # ocean, azure
    'CO2': ('#E23D28', '#E23D28'),  # magma
    'CO': ('#C8860F', '#E0A32E'),  # solar_deep, solar
    'CH4': ('#593E74', '#9B7BBE'),  # plum
    'H2': ('#57A05C', '#57C08A'),  # verdant
    'NH3': ('#A38F7A', '#A38F7A'),  # clay
    'H2S': ('#A03123', '#E08373'),  # outgassing red
    'SO2': ('#14406B', '#A8D4E8'),  # abyss, ice
    'N2': ('#7A8894', '#9FB0BE'),  # fog, mist
}


def _dark_background() -> bool:
    """Return True when the active style draws light text on a dark background."""
    r, g, b = style_neutral()
    return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.5


def cycle_hues(exclude=()) -> list[tuple[float, float, float]]:
    """Return the colours of the active colour cycle that differ from the excluded ones.

    The neutral colour of the style is always excluded, as it draws the models.
    Falls back to the neutral colour when no hue is left.
    """
    neutral = np.array(style_neutral())
    refs = [neutral, *(np.array(to_rgb(c)) for c in exclude)]
    cycle = plt.rcParams['axes.prop_cycle'].by_key().get('color', [])
    hues = [
        to_rgb(c)
        for c in cycle
        if all(np.abs(np.array(to_rgb(c)) - ref).max() > 0.1 for ref in refs)
    ]
    return hues or [tuple(neutral)]


def _gas_styles(gases: list[str]) -> list[tuple[tuple[float, float, float], str]]:
    """Return a (colour, line style) pair per gas.

    A gas in ``GAS_COLOURS`` keeps its colour, light or dark to suit the background.
    Other gases take the hues of the active colour cycle that are neither the neutral
    colour of the style nor already in use; past those hues the line style changes.
    """
    dark = _dark_background()
    fixed = {g: to_rgb(GAS_COLOURS[g][dark]) for g in gases if g in GAS_COLOURS}
    hues = cycle_hues(exclude=fixed.values())
    dashes = ['-', '--', ':', '-.']
    styles, k = [], 0
    for gas in gases:
        if gas in fixed:
            styles.append((fixed[gas], '-'))
        else:
            styles.append((hues[k % len(hues)], dashes[(k // len(hues) + 1) % len(dashes)]))
            k += 1
    return styles


@contextmanager
def spectra_style(style: str | None):
    """Draw inside the proteus-mpl ``style`` when it is installed, else the active style.

    ``None`` keeps the active style. The matplotlib settings are restored on exit.
    """
    with plt.rc_context():
        if style is not None:
            try:
                import proteus_mpl
            except ImportError:
                log.info('proteus-mpl is not installed; the spectra use the matplotlib style')
            else:
                proteus_mpl.use(style)
        yield


def _plot_contributions(ax, df: pd.DataFrame | None, kind: str, lw: float) -> None:
    """Draw, per gas, the full depth minus the depth without that gas [ppm].

    The legend lists the gases by their largest contribution, strongest first.
    """
    ax.set_ylabel(f'{kind.capitalize()} depth\nfrom each gas [ppm]')
    baseline, removed = (None, {}) if df is None else _split_columns(df)
    if baseline is None or not removed:
        ax.text(0.5, 0.5, 'No spectra with a gas removed', transform=ax.transAxes, ha='center')
        return
    diff = {gas: df[baseline] - df[col] for gas, col in removed.items()}
    order = sorted(diff, key=lambda gas: -float(np.nanmax(np.abs(diff[gas]), initial=0.0)))
    ax.axhline(0.0, color=style_neutral(FADE_MID_GREY), lw=0.6, zorder=2)
    for gas, (colour, dash) in zip(order, _gas_styles(order)):
        ax.plot(df[WAVE_KEY], diff[gas], lw=lw, ls=dash, color=colour, label=latexify(gas))
    leg = ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), frameon=False)
    for line in leg.get_lines():
        line.set_linewidth(3.0)


def plot_spectra(
    output_dir: str,
    plot_format: str = 'pdf',
    wlmin: float = 0.5,
    wlmax: float = 20.0,
    source: str = 'profile',
    style: str | None = 'light',
) -> str | None:
    """
    Plot the transit and eclipse spectra and the contribution of each gas.

    The top panel is the transit depth and the middle panel the eclipse depth of
    the full atmosphere. The bottom panel shows, per gas, the full transit depth
    minus the transit depth with that gas removed (the eclipse depth when there is
    no transit spectrum). Only wlmin to wlmax is drawn, so each panel scales its
    y axis to the data shown.

    Parameters
    ----------
    output_dir : str
        Output directory for the PROTEUS run.
    plot_format : str
        Format of the plot.
    wlmin : float
        Minimum wavelength to plot [um].
    wlmax : float
        Maximum wavelength to plot [um].
    source : str
        Method for setting atmospheric composition: "outgas", "profile", "offchem".
    style : str or None
        proteus-mpl variant ('light', 'dark' or 'white') to draw in when proteus-mpl
        is installed; without it, or with None, the active matplotlib style is kept.

    Returns
    -------
    str or None
        Path of the saved figure, or None when neither spectrum file exists.
    """

    log.info('Plot transit and eclipse spectra')

    try:
        df_transit = read_transit(output_dir, source, 'synthesis')
    except FileNotFoundError:
        log.warning(f'Could not read synthetic transit spectrum ({source}) file')
        df_transit = None

    try:
        df_eclipse = read_eclipse(output_dir, source, 'synthesis')
    except FileNotFoundError:
        log.warning(f'Could not read synthetic eclipse spectrum ({source}) file')
        df_eclipse = None

    if df_transit is None and df_eclipse is None:
        return None

    df_transit = _in_range(df_transit, wlmin, wlmax)
    df_eclipse = _in_range(df_eclipse, wlmin, wlmax)

    with spectra_style(style):
        return _draw_and_save(
            df_transit, df_eclipse, wlmin, wlmax, output_dir, source, plot_format
        )


def _draw_and_save(
    df_transit, df_eclipse, wlmin, wlmax, output_dir, source, plot_format
) -> str:
    """Draw the three panels of ``plot_spectra`` and save the figure; return its path."""
    lw = 0.8
    fig, axs = plt.subplots(
        3, 1, figsize=(8, 10.5), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 1.15])
    )
    _plot_depth(axs[0], df_transit, 'transit', lw)
    _plot_depth(axs[1], df_eclipse, 'eclipse', lw)
    if df_transit is not None:
        _plot_contributions(axs[2], df_transit, 'transit', lw)
    else:
        _plot_contributions(axs[2], df_eclipse, 'eclipse', lw)

    for ax in axs:
        ax.ticklabel_format(axis='y', style='plain', useOffset=False)
        ax.margins(y=0.06)
        ax.grid(zorder=-2, alpha=0.3)

    axb = axs[-1]
    axb.set_xlabel(r'Wavelength [$\mu$m]')
    axb.set_xscale('log')
    ticks = [0.3, 0.5, 0.7, 1, 1.5, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 30, 50]
    axb.set_xticks([t for t in ticks if wlmin <= t <= wlmax])
    axb.set_xlim(left=wlmin, right=wlmax)
    axb.xaxis.set_major_formatter(FormatStrFormatter('%g'))
    axb.xaxis.set_minor_formatter(NullFormatter())
    fig.align_ylabels(axs)

    fpath = os.path.join(output_dir, 'plots', f'plot_spectra_{source}.{plot_format}')
    fig.savefig(fpath, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return fpath


def plot_spectra_entry(handler: Proteus):
    # make plots
    plot_spectra(
        handler.directories['output'],
        plot_format=handler.config.params.out.plot_fmt,
    )


if __name__ == '__main__':
    from proteus.plot._cpl_helpers import get_handler_from_argv

    handler = get_handler_from_argv()
    plot_spectra_entry(handler)
