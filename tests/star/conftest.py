"""Shared fixtures for the star tests: a small PHOENIX grid of toy spectra and a toy track."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from proteus.observe.common import planck_lambda
from proteus.star.phoenix import PhoenixGrid

TOY_WL = np.geomspace(300.012, 2499.776, 700)  # wavelengths of the toy files [nm]


def toy_surface(wl, teff, logg):
    """Toy flux at the stellar surface [erg s-1 cm-2 nm-1] at `wl` [nm]: a black body with an
    absorption at 500 nm that is deeper for a cooler star and a higher log g, and a band from
    2350 nm that grows to the end of the file and is deeper for a cooler star."""
    depth = 0.15 * (4500.0 / teff) * (logg / 4.5) * np.exp(-((wl / 100 - 5) ** 2))
    band = 0.22 * (4500.0 / teff) ** 3 * np.clip((wl - 2350.0) / 150.0, 0.0, 1.0) ** 2
    return 1e-6 * np.pi * planck_lambda(wl, teff) * (1 - depth - np.minimum(band, 0.5))


@pytest.fixture
def phoenix_files(tmp_path, monkeypatch):
    """Factory of a PHOENIX folder of toy spectra under `tmp_path`, which becomes the data root."""
    import proteus.star.phoenix as phoenix
    from proteus.data import STELLAR_SPECTRA_PHOENIX, dataset_dir
    from proteus.utils.phoenix_helper import phoenix_filename

    monkeypatch.setattr(phoenix, 'GetFWLData', lambda: tmp_path)

    def write(teffs=(5800,), loggs=(4.0, 4.5, 5.0), composition=('-0.0', '+0.0')):
        FeH, alpha = composition
        folder = dataset_dir(STELLAR_SPECTRA_PHOENIX, data_root=tmp_path)
        folder = folder / f'FeH{FeH}_alpha{alpha}'
        folder.mkdir(parents=True, exist_ok=True)
        wl = TOY_WL
        for teff in teffs:
            for logg in loggs:
                name = phoenix_filename(teff, logg, float(FeH), float(alpha))
                data = np.column_stack([wl, toy_surface(wl, teff, logg)])
                np.savetxt(folder / name, data, header='toy spectrum', fmt='%.8e')
        return folder

    return write


class ToyTrack:
    """A star of 1 solar mass that warms and contracts until 1 Gyr, with the call names of both
    track classes of MORS. X-ray and extreme-ultraviolet light fall faster than all light."""

    def __init__(self, Mstar=1.0, **_):
        self.mass = Mstar
        teff = np.array([self.at(age)[0] for age in (1e6, 1e7, 1e8, 1e9, 5e9)])
        self.Tracks, self.track = {'Teff': teff}, {'Teff': teff}

    @staticmethod
    def at(age):
        """Teff [K], radius [R_sun] and luminosity [erg s-1] at `age` [yr]."""
        x = np.clip(np.log10(age / 1e7) / 2, -0.5, 1.0)  # 0 at 10 Myr, 1 from 1 Gyr on
        teff, radius = 4400 + 1400 * x, 1.4 - 0.4 * x
        area = 4 * np.pi * (radius * 6.957e10) ** 2
        return teff, radius, area * 5.670374419e-5 * teff**4

    def Value(self, age_Myr, name):
        """Property `name` at `age_Myr` [Myr], as `mors.Star.Value`."""
        teff, radius, lum = self.at(age_Myr * 1e6)
        xuv = lum * 1e-3 * age_Myr**-0.5
        values = {'Teff': teff, 'Rstar': radius, 'Lbol': lum}
        values |= {'Lx': xuv, 'Leuv1': 0.5 * xuv * age_Myr**0.2, 'Leuv2': 0.1 * lum**0.5}
        return values[name]

    def BaraffeStellarTeff(self, age):
        """Teff [K] at `age` [yr]."""
        return self.at(age)[0]

    def BaraffeStellarRadius(self, age):
        """Radius [R_sun] at `age` [yr]."""
        return self.at(age)[1]

    def BaraffeSolarConstant(self, age, sep):
        """Bolometric flux [W m-2] at `age` [yr] and `sep` [au]."""
        return self.at(age)[2] * 1e-7 / (4 * np.pi * (sep * 1.495978707e11) ** 2)


class ToyStar(ToyTrack):
    """The toy star with the calls of `mors.Star` alone."""

    BaraffeStellarTeff = BaraffeStellarRadius = BaraffeSolarConstant = None


class ToyBaraffeTrack(ToyTrack):
    """The toy star with the calls of `mors.BaraffeTrack` alone."""

    Value = None


@pytest.fixture
def grid(phoenix_files):
    """Toy PHOENIX grid for every age of the toy star, plus the cool and the hot edge."""
    phoenix_files(teffs=(2300, 2400, 11800, 12000), loggs=(3.0, 3.5, 4.0, 5.5, 6.0))
    return PhoenixGrid(phoenix_files(teffs=range(3700, 5901, 100), loggs=(4.0, 4.5)), 0.0, 0.0)


@pytest.fixture
def star_data(monkeypatch, phoenix_files):
    """Toy MORS tracks and the PHOENIX files for the toy star today."""
    fake = SimpleNamespace(Star=ToyStar, BaraffeTrack=ToyBaraffeTrack)
    monkeypatch.setitem(sys.modules, 'mors', fake)
    phoenix_files()
    return fake
