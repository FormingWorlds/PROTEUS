"""Figure of docs/Tutorials/young_star.md: the light of a young star in the files of a run.

`tools/make_docs_figures.py` calls `make_run` with the folder of the tutorial run.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from mors.phoenix import light_between

from proteus.observe.common import read_spectrum
from proteus.utils.coupler import read_helpfile_table
from proteus.utils.helper import spectrum_files


def _band_means(wl, fl, edges):
    """Middle of each pair of `edges` [nm], and wavelength times mean flux there [W m-2]."""
    middle = np.sqrt(edges[1:] * edges[:-1])
    return middle, middle * light_between(wl, fl, edges) / np.diff(edges) * 1e-3


def make_run(run_dirs, out_path) -> None:
    """Spectrum files of a run: 4 spectra, and 2 parts of the light against the age of the star."""
    files = [f for f in spectrum_files(str(run_dirs[0] / 'data')) if f[0] >= 0]
    rows = read_helpfile_table(run_dirs[0] / 'runtime_helpfile.csv')
    ages = np.interp([time for time, _ in files], rows['Time'], rows['age_star'])  # yr
    spectra, fine = [read_spectrum(path) for _, path in files], np.geomspace(300.1, 1e4, 181)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.0, 5.4))
    for age in (3e6, 1e7, 2.5e7, 1e8):
        i = np.abs(ages - age).argmin()
        left.plot(*_band_means(*spectra[i], fine), label=f'{ages[i] / 1e6:.0f} Myr')
    light = np.array(
        [light_between(*spectrum, [0.0, 700.0, 2500.0, 1e7]) for spectrum in spectra]
    )
    blue, _, infrared = 100 * light.T / light.sum(axis=1)
    right.plot(ages / 1e6, blue, 'o-', ms=4, label='below 700 nm')
    right.plot(ages / 1e6, infrared, 's-', ms=4, label=r'above 2.5 $\mu$m')
    left.set(xscale='log', xlabel='Wavelength [nm]', xlim=(300, 1e4))
    left.set(ylabel='Wavelength $\\times$ flux [W m$^{-2}$]')
    left.set_xticks([300, 1000, 3000, 10000], ['300', '1000', '3000', '10$^4$'])
    left.minorticks_off()
    right.set(xscale='log', xlabel='Age of the star [Myr]', ylabel='Share of the light [%]')
    right.set_ylim(0, None)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    for ax, letter in ((left, 'a'), (right, 'b')):
        ax.set_title(f'({letter})', fontsize=12, loc='left')
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.03), ncols=2, fontsize=11)
    fig.savefig(out_path)
