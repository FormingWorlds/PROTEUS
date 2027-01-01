"""Shared fixtures for the star tests: a small PHOENIX grid of toy spectra and a toy track."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import mors
import numpy as np
import pytest
from mors.data import phoenix_composition, phoenix_data_dir

from proteus.observe.common import planck_lambda

TOY_WL = np.geomspace(300.012, 2499.776, 700)  # wavelengths of the toy files [nm]


def toy_surface(wl, teff, logg):
    """Toy flux at the stellar surface [erg s-1 cm-2 nm-1] at `wl` [nm]: a black body with an
    absorption at 500 nm that is deeper for a cooler star and a higher log g."""
    depth = 0.15 * (4500.0 / teff) * (logg / 4.5) * np.exp(-((wl / 100 - 5) ** 2))
    return 1e-6 * np.pi * planck_lambda(wl, teff) * (1 - depth)


@pytest.fixture
def phoenix_files(tmp_path, monkeypatch):
    """Factory of a PHOENIX folder of toy spectra under `tmp_path`, which becomes the data root."""
    monkeypatch.setattr('proteus.star.wrapper.GetFWLData', lambda: tmp_path)

    def write(teffs=(5800,), loggs=(4.0, 4.5, 5.0), FeH=0.0, alpha=0.0):
        folder = phoenix_data_dir(FeH, alpha, tmp_path)
        folder.mkdir(parents=True, exist_ok=True)
        composition = phoenix_composition(FeH, alpha)
        for teff in teffs:
            for logg in loggs:
                name = f'LTE_T{teff:05d}_logg{logg:.2f}_{composition}_phoenixMedRes_R05000.txt'
                data = np.column_stack([TOY_WL, toy_surface(TOY_WL, teff, logg)])
                np.savetxt(folder / name, data, header='toy spectrum', fmt='%.8e')
        return folder

    return write


def toy_star_at(age):
    """Teff [K], radius [R_sun] and luminosity [erg s-1] at `age` [Myr] of a star of 1 solar
    mass that warms and contracts from 1 Myr to 1 Gyr."""
    x = np.clip(np.log10(age / 10) / 2, -0.5, 1.0)  # 0 at 10 Myr, 1 from 1 Gyr on
    teff, radius = 4400 + 1400 * x, 1.4 - 0.4 * x
    return teff, radius, 4 * np.pi * (radius * 6.957e10) ** 2 * 5.670374419e-5 * teff**4


TOY_TEFFS = {'Teff': np.array([toy_star_at(age)[0] for age in (1, 10, 100, 1000, 5000)])}


class ToyStar:
    """The toy star with the calls of `mors.Star`."""

    Tracks = TOY_TEFFS

    def __init__(self, Mstar=1.0, **_):
        self.Mstar = Mstar

    def Value(self, age, name):
        """Property `name` at `age` [Myr]."""
        teff, radius, lum = toy_star_at(age)
        xuv = lum * 1e-3 * age**-0.5
        values = {'Teff': teff, 'Rstar': radius, 'Lbol': lum}
        return (values | {'Lx': xuv, 'Leuv1': 0.5 * xuv, 'Leuv2': 0.1 * xuv})[name]


class ToyBaraffeTrack(mors.BaraffeTrack):
    """The toy star with the calls of `mors.BaraffeTrack`, with ages in yr."""

    track = TOY_TEFFS

    def __init__(self, Mstar=1.0):
        self.mstar = Mstar

    def BaraffeStellarTeff(self, tstar):
        return toy_star_at(tstar / 1e6)[0]

    def BaraffeStellarRadius(self, tstar):
        return toy_star_at(tstar / 1e6)[1]

    def BaraffeLuminosity(self, tstar):
        return toy_star_at(tstar / 1e6)[2] / 3.828e33


@pytest.fixture
def star_data(monkeypatch, phoenix_files):
    """`mors` with the toy tracks, and the PHOENIX files for the toy star today."""
    fake = SimpleNamespace(
        Star=ToyStar,
        BaraffeTrack=ToyBaraffeTrack,
        StarLight=mors.StarLight,
        LoadPhoenixGrid=mors.LoadPhoenixGrid,
    )
    monkeypatch.setitem(sys.modules, 'mors', fake)
    phoenix_files()
    return fake
