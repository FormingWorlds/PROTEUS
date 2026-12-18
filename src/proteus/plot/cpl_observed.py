"""Plot the synthetic JWST spectra that PandExo wrote, binned for display."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FormatStrFormatter, NullFormatter

from proteus.observe.common import OBS_SOURCES, read_eclipse, read_transit
from proteus.observe.pandexo import instrument_slug
from proteus.plot.cpl_spectra import cycle_hues, spectra_style
from proteus.utils.plot import style_neutral

if TYPE_CHECKING:
    from proteus import Proteus

log = logging.getLogger('fwl.' + __name__)

WAVE_KEY = 'Wavelength/um'

# Display resolution per JWST mode; modes not listed use DEFAULT_RESOLUTION.
RESOLUTION = {'MIRI LRS': 50}
DEFAULT_RESOLUTION = 100


def bin_spectrum(
    wave: np.ndarray, value: np.ndarray, error: np.ndarray, resolution: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin a spectrum at constant resolving power, weighting each point by 1/error**2.

    Parameters
    ----------
    wave : np.ndarray
        Wavelength of each point [um], positive.
    value : np.ndarray
        Value of each point, for example a depth [ppm].
    error : np.ndarray
        1-sigma error of each point, in the unit of ``value``, positive.
    resolution : float
        Resolving power R = wavelength / bin width of the bins.

    Returns
    -------
    tuple of np.ndarray
        Mean wavelength [um], weighted mean value and its 1-sigma error, per bin
        that holds at least one finite point with a positive error.
    """
    ok = np.isfinite(wave) & np.isfinite(value) & np.isfinite(error) & (error > 0)
    wave, value, error = wave[ok], value[ok], error[ok]
    if wave.size == 0:
        return np.array([]), np.array([]), np.array([])
    idx = np.floor(np.log(wave / wave.min()) * resolution).astype(int)
    weight = error**-2.0
    centres, means, errors = [], [], []
    for k in np.unique(idx):
        m = idx == k
        w = weight[m]
        centres.append(wave[m].mean())
        means.append(np.sum(value[m] * w) / w.sum())
        errors.append(w.sum() ** -0.5)
    return np.array(centres), np.array(means), np.array(errors)


def _read_mode(output_dir: str, source: str, kind: str, instrument: str):
    """Read the PandExo file of one geometry and mode, or return None when it is absent."""
    reader = read_transit if kind == 'transit' else read_eclipse
    try:
        return reader(output_dir, source, instrument_slug(instrument))
    except FileNotFoundError:
        return None


def _plot_kind(
    ax, tables: dict, kind: str, colours: dict, res_map: dict, lw: float
) -> list[np.ndarray]:
    """Draw the binned noisy points and the binned model of each mode.

    Returns the binned noisy depths, their errors and the binned model depths [ppm]
    of all modes, concatenated, or an empty list when no mode has a file.
    """
    neutral = style_neutral()
    drawn = []
    for instrument, df in tables.items():
        if df is None:
            continue
        res = res_map.get(instrument, DEFAULT_RESOLUTION)
        wave, err = df[WAVE_KEY].values, df['Error/ppm'].values
        wb, noisy, eb = bin_spectrum(wave, df['Noisy/ppm'].values, err, res)
        _, model, _ = bin_spectrum(wave, df['Depth/ppm'].values, err, res)
        if wb.size == 0:  # every point saturated (NaN error)
            log.warning(f'No finite {kind} point for {instrument}; it is left out of the plot')
            continue
        ax.plot(wb, model, color=neutral, lw=lw, zorder=3)
        ax.errorbar(
            wb,
            noisy,
            yerr=eb,
            fmt='o',
            ms=3.5,
            lw=1.0,
            color=colours[instrument],
            label=f'{instrument} (R = {res})',
            zorder=4,
        )
        drawn.append((noisy, eb, model))
    ax.set_ylabel(f'{kind.capitalize()} depth [ppm]')
    if not drawn:
        ax.text(0.5, 0.5, f'No simulated {kind} spectrum', transform=ax.transAxes, ha='center')
        return []
    return [np.concatenate(parts) for parts in zip(*drawn)]


def y_range(noisy: np.ndarray, error: np.ndarray, model: np.ndarray, pad: float = 0.08):
    """Return y limits [ppm] that hold the model and the points with errors at most 3 times the median.

    The few bins at the noisy end of a mode would otherwise stretch the axis until
    the spectrum is flat; their error bars run off the plot instead.
    """
    good = error <= 3.0 * np.median(error)
    lo = min(float(np.min(noisy[good] - error[good])), float(np.min(model)))
    hi = max(float(np.max(noisy[good] + error[good])), float(np.max(model)))
    span = hi - lo if hi > lo else max(abs(hi), 1.0)
    return lo - pad * span, hi + pad * span


def plot_observed(
    output_dir: str,
    instruments: list[str],
    plot_format: str = 'pdf',
    source: str = 'profile',
    n_occultations: int | None = None,
    style: str | None = 'light',
    resolution: dict[str, float] | None = None,
) -> str | None:
    """
    Plot the simulated JWST transit and eclipse spectra that PandExo wrote.

    Each mode is binned for display at its resolution in ``RESOLUTION`` (or ``resolution``) with
    1/error**2 weights: the noisy draw as points with their errors, and the
    noise-free depth binned the same way as a line. The errors are those of
    PandExo, with no systematic noise added. Each y axis holds the points whose
    errors are at most 3 times the median; larger error bars run off the plot.

    Parameters
    ----------
    output_dir : str
        Output directory for the PROTEUS run.
    instruments : list of str
        PandExo mode names, as in ``observe.pandexo.instruments``.
    plot_format : str
        Format of the plot.
    source : str
        Method for setting atmospheric composition: "outgas", "profile", "offchem".
    n_occultations : int or None
        Number of transits and of eclipses simulated, shown in the legend title.
    style : str or None
        proteus-mpl variant to draw in when proteus-mpl is installed; with None,
        or without proteus-mpl, the active matplotlib style is kept.
    resolution : dict or None
        Display resolving power per mode name, overriding ``RESOLUTION`` for the
        modes it names.

    Returns
    -------
    str or None
        Path of the saved figure, or None when no PandExo file exists.
    """
    log.info('Plot simulated JWST spectra')
    tables = {
        kind: {ins: _read_mode(output_dir, source, kind, ins) for ins in instruments}
        for kind in ('transit', 'eclipse')
    }
    if all(df is None for per_kind in tables.values() for df in per_kind.values()):
        log.info(f'No PandExo spectra ({source}) to plot')
        return None
    res_map = {**RESOLUTION, **(resolution or {})}
    with spectra_style(style):
        return _draw_and_save(
            tables, instruments, res_map, output_dir, source, plot_format, n_occultations
        )


# Text of this figure relative to the active style, which sizes text for single panels.
FONT_SCALE = 0.85
_FONT_KEYS = (
    'font.size',
    'axes.labelsize',
    'xtick.labelsize',
    'ytick.labelsize',
    'legend.fontsize',
    'legend.title_fontsize',
)


def _scaled_fonts(scale: float) -> dict[str, float]:
    """Return the text sizes of the active style times ``scale`` [pt], for ``rc_context``."""
    base = plt.rcParams['font.size']
    sizes = {}
    for key in _FONT_KEYS:
        value = plt.rcParams[key]
        if value is None:  # legend.title_fontsize follows font.size when unset
            value = base
        sizes[key] = scale * FontProperties(size=value).get_size_in_points()
    return sizes


def _draw_and_save(
    tables, instruments, res_map, output_dir, source, plot_format, n_occultations
) -> str:
    """Draw the two panels of ``plot_observed`` and save the figure; return its path."""
    with plt.rc_context(_scaled_fonts(FONT_SCALE)):
        return _draw_panels(
            tables, instruments, res_map, output_dir, source, plot_format, n_occultations
        )


def _legend_title(tables, n_occultations) -> str | None:
    """Name the observed occultations, only of the kinds that have a spectrum to draw."""
    if n_occultations is None:
        return None
    kinds = [
        k for k in ('transit', 'eclipse') if any(v is not None for v in tables[k].values())
    ]
    parts = [f'{n_occultations} {k}{"" if n_occultations == 1 else "s"}' for k in kinds]
    return ' and '.join(parts) or None


def _draw_panels(
    tables, instruments, res_map, output_dir, source, plot_format, n_occultations
) -> str:
    """Draw and save the figure of ``_draw_and_save`` under the text sizes it sets."""
    hues = cycle_hues()
    colours = {ins: hues[i % len(hues)] for i, ins in enumerate(instruments)}
    fig, axs = plt.subplots(2, 1, figsize=(8, 7.5), sharex=True)
    for ax, kind in zip(axs, ('transit', 'eclipse')):
        drawn = _plot_kind(ax, tables[kind], kind, colours, res_map, lw=1.2)
        if drawn:
            ax.set_ylim(*y_range(*drawn))
        ax.ticklabel_format(axis='y', style='plain', useOffset=False)
        ax.grid(zorder=-2, alpha=0.3)

    waves = [df[WAVE_KEY] for t in tables.values() for df in t.values() if df is not None]
    wmin = min(float(w.min()) for w in waves)
    wmax = max(float(w.max()) for w in waves)
    axb = axs[-1]
    axb.set_xscale('log')
    axb.set_xlim(wmin / 1.03, wmax * 1.03)
    ticks = [0.6, 0.8, 1, 1.5, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14]
    axb.set_xticks([t for t in ticks if wmin / 1.03 <= t <= wmax * 1.03])
    axb.xaxis.set_major_formatter(FormatStrFormatter('%g'))
    axb.xaxis.set_minor_formatter(NullFormatter())
    axb.set_xlabel(r'Wavelength [$\mu$m]')
    title = _legend_title(tables, n_occultations)
    handles = {}
    for ax in axs:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    fig.align_ylabels(axs)
    axs[0].legend(
        list(handles.values()),
        list(handles),
        loc='lower center',
        bbox_to_anchor=(0.5, 1.0),
        ncols=max(len(handles), 1),
        title=title,
        labelspacing=1.2,  # also the gap between the title and the entries
        frameon=False,
    )

    fpath = os.path.join(output_dir, 'plots', f'plot_observed_{source}.{plot_format}')
    fig.savefig(fpath, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return fpath


def plot_observed_entry(handler: Proteus):
    """Plot the simulated JWST spectra of a run, one figure per composition source."""
    pdx = handler.config.observe.pandexo
    for source in OBS_SOURCES:
        plot_observed(
            handler.directories['output'],
            list(pdx.instruments),
            plot_format=handler.config.params.out.plot_fmt,
            source=source,
            n_occultations=pdx.n_occultations,
        )


if __name__ == '__main__':
    from proteus.plot._cpl_helpers import get_handler_from_argv

    handler = get_handler_from_argv()
    plot_observed_entry(handler)
