"""Slow tests: Rayleigh scattering below the first wavelength of the stellar spectrum.

SOCRATES averages the scattering coefficient of a gas over a band with the stellar spectrum as
the weight. The stellar spectrum of these tests starts at 300 nm (PHOENIX), so the first 4 bands
of the default spectral file (200 to 290 nm) hold no stellar flux, and PROTEUS sets their
coefficients with Planck weights at the effective temperature of the star
(`proteus.atmos_clim.rayleigh`). The tests build the atmosphere with `init_agni_atmos` and the
real AGNI and SOCRATES.
"""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from helpers import assert_legend_clear
from scipy import constants

import proteus.atmos_clim.agni as agni_mod
from proteus.atmos_clim.common import get_spfile_path
from proteus.config import read_config_object
from proteus.config._atmos_clim import AtmosClim
from proteus.utils.coupler import set_directories
from proteus.utils.data import download_spectral_file

RUN_NIGHTLY = os.environ.get('PROTEUS_CI_NIGHTLY', '0') == '1'
pytestmark = [
    pytest.mark.slow,
    pytest.mark.timeout(1800),
    pytest.mark.skipif(
        not RUN_NIGHTLY, reason='needs the Julia AGNI install (PROTEUS_CI_NIGHTLY=1)'
    ),
]

DATA = Path(__file__).parents[1] / 'data' / 'agni_band_count'
T_STAR = 5722.0  # [K] star of star_0.npz: 1 solar mass at 100 Myr (Spada tracks in MORS)
N_DARK = 4  # bands of the default spectral file below 300 nm without stellar flux
P_STP, T_STP = 101325.0, 273.15  # [Pa], [K]

# Gas: molar mass [g/mol], depolarisation factor, measured range [um], pressure [Pa] and
# temperature [K] of the measurement, refractive index minus 1 against 1/wavelength^2 [um^-2]
GASES = {
    'H2O': (18.0153, 0.0, (0.35, 1.2), 1333.0, 293.15, lambda s: 1.022e-8 * (295.235 + 2.6422 * s - 0.03238 * s**2 + 0.004028 * s**3)),
    'H2': (2.01588, 0.0221, (0.168, 1.6945), P_STP, T_STP, lambda s: 0.0148956 / (180.7 - s) + 0.0049037 / (92.0 - s)),
    'CO2': (44.01, 0.0922, (0.1807, 1.6945), P_STP, T_STP, lambda s: 6.991e-2 / (166.175 - s) + 1.4472e-3 / (79.609 - s) + 6.42941e-5 / (56.3064 - s) + 5.21306e-5 / (46.0196 - s) + 1.46847e-6 / (0.0584738 - s)),
    'N2': (28.0134, 0.0305, (0.4679, 2.0587), P_STP, T_STP, lambda s: 6.8552e-5 + 3.243157e-2 / (144.0 - s)),
}  # fmt: skip
INDEX = {'H2O': 0, 'H2': 1, 'CO2': 2, 'N2': 11}  # place in the gas list of the default file


def _law(gas, wl):
    """Rayleigh scattering coefficient of a gas [m2 kg-1] at wavelengths `wl` [m]:
    8 pi^3 / 3 (n^2 - 1)^2 / (lambda^4 N^2) F_K per molecule, N the number density at STP.

    The refractive index n is from Ciddor (1996) for H2O, Peck & Huang (1977) for H2,
    Bideau-Mehu et al. (1973) for CO2 and Peck & Khanna (1966) for N2. Outside the measured
    range SOCRATES keeps the index of the nearest measured wavelength."""
    mass, depol, (lo, hi), p, t, index = GASES[gas]
    n1 = index(np.clip(wl * 1e6, lo, hi) ** -2) * P_STP / p * t / T_STP
    number = P_STP / (constants.k * T_STP)  # [m-3]
    king = (6 + 3 * depol) / (6 - 7 * depol)
    sigma = 8 * np.pi**3 / 3 * (n1 * (n1 + 2)) ** 2 / (wl**4 * number**2) * king  # [m2]
    return sigma * constants.N_A / (mass * 1e-3)


def _planck(wl, temp):
    """Planck function of wavelength, not normalised."""
    return wl**-5 / np.expm1(constants.h * constants.c / (constants.k * temp * wl))


def _average(gas, wl, weight):
    """Band mean of the scattering coefficient [m2 kg-1] on a wavelength grid [m]."""
    return np.trapezoid(weight * _law(gas, wl), wl) / np.trapezoid(weight, wl)


def _continued_average(gas, short, wl_star, f_star, long):
    """Band average with the stellar spectrum, continued below its first wavelength as a black
    body at `T_STAR` that has the mean flux of the first 4 nm."""
    inside = wl_star < long
    first = wl_star < wl_star[0] + 4e-9
    scale = f_star[first].mean() / _planck(wl_star[first], T_STAR).mean()
    below = np.linspace(short, wl_star[0], 500)[:-1]
    wl = np.concatenate([below, wl_star[inside]])
    return _average(gas, wl, np.concatenate([scale * _planck(below, T_STAR), f_star[inside]]))


@contextmanager
def _atmosphere(mix, p_surf, t_surf, start=None, state=None, **options):
    """AGNI atmosphere from `init_agni_atmos` with the default spectral file, a black ground at
    `t_surf` [K] below `p_surf` [bar] of gas, and the stored PHOENIX spectrum. With `start`, the
    temperatures [K] at the cell centres, `run_agni` first solves the temperature profile with
    the ground held at `t_surf`. `state` replaces entries of the planet state, `options` entries
    of the atmosphere config."""
    states = json.loads((DATA / 'states.json').read_text())
    # A short temporary folder: the SOCRATES tools read file names of at most 132 bytes.
    with tempfile.TemporaryDirectory() as tmp:
        cfg = read_config_object(DATA / 'config_dense.toml')
        cfg.params.out.path = str(Path(tmp) / 'out')
        clim, default = cfg.atmos_clim, AtmosClim()
        clim.spectral_group, clim.spectral_bands = (
            default.spectral_group,
            default.spectral_bands,
        )
        clim.spectral_cache = options.pop('cache', 'none')
        clim.surf_greyalbedo = 0.0
        clim.agni.ini_profile = 'isothermal'
        for name, value in options.items():
            setattr(clim if hasattr(clim, name) else clim.agni, name, value)
        dirs = set_directories(cfg)
        os.makedirs(os.path.join(dirs['output'], 'data'))
        if not os.path.isfile(get_spfile_path(dirs['fwl'], cfg)):
            download_spectral_file(clim.spectral_group, clim.spectral_bands)
        star = os.path.join(dirs['output'], 'data', '0.sflux')
        with np.load(DATA / 'star_0.npz') as spec:
            assert 300.0 < spec['wl'][0] < 300.1
            lines = ''.join(f'{w:.8e}\t{f:.8e}\n' for w, f in zip(spec['wl'], spec['fl']))
        Path(star).write_text(states['meta']['star_header'] + '\n' + lines)
        row = {
            k: 0.0 if k.endswith('_vmr') else v
            for k, v in states['states'][0]['hf_row'].items()
        }
        row.update({f'{gas}_vmr': x for gas, x in mix.items()})
        row.update(P_surf=p_surf, T_surf=t_surf, T_magma=t_surf, T_star=T_STAR, **(state or {}))
        row['M_int'] = (
            row['gravity'] * row['R_int'] ** 2 / constants.G
        )  # the mass for this gravity
        agni_mod.activate_julia(dirs, 0)
        atmos = agni_mod.init_agni_atmos(dirs, cfg, row, star_file=star)
        try:
            if start is not None:
                assert len(atmos.tmp) == len(start)
                for i, temp in enumerate(start):
                    atmos.tmp[i] = temp
                atmos = agni_mod.update_agni_atmos(atmos, row, dirs, cfg)
                atmos, out = agni_mod.run_agni(atmos, 9, dirs, cfg, row, write_data=False)
                assert out['agni_converged']
            yield atmos
        finally:
            agni_mod.deallocate_atmos(atmos)


def _coefficients(atmos):
    """Rayleigh coefficients in the memory of SOCRATES [m2 kg-1], shape (gas, band)."""
    return np.array(atmos.spectrum.Rayleigh.rayleigh_coeff_gas)


def _band_limits(atmos):
    """Short and long wavelength limits of each band [m]."""
    basic = atmos.spectrum.Basic
    return np.array(basic.wavelength_short), np.array(basic.wavelength_long)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'group, bands', [('Proudspire', '64'), ('Proudspire', '256'), ('Snowline', '64')]
)
def test_the_dark_bands_of_each_spectral_file_hold_the_water_law(group, bands):
    """In a file with another band grid and in a file with H2O as its only gas, each band below
    the stellar spectrum also holds the Planck average of the H2O law (index of Ciddor 1996)
    within 1e-3. AGNI asks for a gas with opacity that does not condense; with H2O alone there
    is none, so the test turns that check off."""
    options = {'spectral_group': group, 'spectral_bands': bands, 'check_safe_gas': False}
    with _atmosphere({'H2O': 1.0}, 1.0, 1000.0, **options) as atmos:
        short, long = _band_limits(atmos)
        dark = np.flatnonzero(np.asarray(atmos.spectrum.Solar.solar_flux_band) == 0)
        rayleigh = atmos.spectrum.Rayleigh
        # SOCRATES stores the coefficients of a file with 1 gas without a gas index.
        table = rayleigh.rayleigh_coeff if group == 'Snowline' else rayleigh.rayleigh_coeff_gas
        water = np.atleast_2d(np.array(table))[INDEX['H2O'], dark]
    assert len(short) == int(bands)
    assert np.array_equal(dark, np.flatnonzero(long < 300e-9))
    assert dark.size >= N_DARK
    waves = [np.linspace(short[band], long[band], 5001) for band in dark]
    expected = [_average('H2O', wl, _planck(wl, T_STAR)) for wl in waves]
    np.testing.assert_allclose(water, expected, rtol=1e-3)


def _finish(fig, ax, xlabel, ylabel):
    """Label the axes in the size of the tick labels and put the legend beside them."""
    size = ax.get_xticklabels()[0].get_fontsize()
    ax.set_xlabel(xlabel, fontsize=size)
    ax.set_ylabel(ylabel, fontsize=size)
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=size)
    fig.tight_layout()
    return fig


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_each_band_holds_the_average_of_the_published_scattering_law(validation_plot):
    """Below 2 um the coefficients of H2O, H2, CO2 and N2 equal the band average of the
    published refractive indices within 1e-3: with Planck weights in the 4 bands without
    stellar flux, with the stellar spectrum elsewhere. Band 5 (290 to 318 nm), which the
    stellar spectrum covers in part, keeps the value of SOCRATES, 4 to 5 % below the average
    with the spectrum continued as a black body to 290 nm."""
    with _atmosphere({'N2': 1.0}, 1.0, 1000.0, load_all_opacities=True) as atmos:
        table = _coefficients(atmos)
        short, long = _band_limits(atmos)
        flux = np.array(atmos.spectrum.Solar.solar_flux_band)
    assert np.array_equal(np.flatnonzero(flux == 0), np.arange(N_DARK))
    with np.load(DATA / 'star_0.npz') as spec:
        wl_star, f_star = spec['wl'] * 1e-9, spec['fl']
    bands = np.flatnonzero(long < 2e-6)
    assert bands.size == 24
    for gas in GASES:
        expected = []
        for band in bands:
            if band < N_DARK:
                wl = np.linspace(short[band], long[band], 5001)
                weight = _planck(wl, T_STAR)
            else:
                inside = (wl_star > short[band]) & (wl_star < long[band])
                wl = np.concatenate([[short[band]], wl_star[inside], [long[band]]])
                weight = np.interp(wl, wl_star, f_star, left=0.0)
            expected.append(_average(gas, wl, weight))
        got = table[INDEX[gas], bands]
        np.testing.assert_allclose(got, expected, rtol=1e-3, err_msg=gas)
        assert np.all(np.diff(got) < 0), gas  # shorter waves scatter more
        # A flat weight in the dark bands misses the Planck average by more than the tolerance.
        wl = np.linspace(short[0], long[0], 5001)
        assert abs(_average(gas, wl, np.ones_like(wl)) / got[0] - 1) > 1e-2
        full = _continued_average(gas, short[4], wl_star, f_star, long[4])
        assert -0.05 < got[4] / full - 1 < -0.04
    assert_legend_clear(_coefficient_figure(short[bands], long[bands], table[:, bands]))
    validation_plot(
        lambda: _coefficient_figure(short[bands], long[bands], table[:, bands]),
        'atmos_clim_rayleigh_coefficients',
    )


def _coefficient_figure(short, long, table):
    """Band coefficients of 4 gases against the published law; the grey range has no star flux."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.axvspan(
        1e9 * short[0],
        1e9 * long[N_DARK - 1],
        alpha=0.12,
        color=plt.rcParams['text.color'],
        lw=0,
    )
    wl = np.geomspace(short[0], long[-1], 400)
    centre = np.sqrt(short * long)
    for k, gas in enumerate(('H2', 'CO2', 'H2O', 'N2')):
        got = table[INDEX[gas]]
        ax.loglog(1e9 * wl, _law(gas, wl), color=f'C{k}', lw=1, label=gas.replace('2', '$_2$'))
        ax.loglog(1e9 * centre[N_DARK:], got[N_DARK:], 'o', ms=4, mfc='none', color=f'C{k}')
        ax.loglog(1e9 * centre[:N_DARK], got[:N_DARK], 'D', ms=5, color=f'C{k}')
    grey = {'color': plt.rcParams['text.color'], 'ls': 'none'}
    ax.plot([], [], marker='D', ms=5, label='Black-body weight', **grey)
    ax.plot([], [], marker='o', ms=4, mfc='none', label='Star weight', **grey)
    ax.set_xticks([200, 300, 500, 1000, 2000], ['200', '300', '500', '1000', '2000'])
    ax.minorticks_off()
    return _finish(fig, ax, 'Wavelength [nm]', '$\\kappa_\\mathrm{sca}$ [m$^2$ kg$^{-1}$]')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_scattering_gas_above_a_hot_ground_follows_the_two_stream_solution(validation_plot):
    """Below 290 nm N2 and H2 only scatter, and so does CO at 1000 K, while hot CO also absorbs.
    The share of the light of a black ground at 3500 K that leaves is 1 / (1 + 0.83 tau) per
    band, the exact two-stream solution with the Elsasser diffusivity 1.66, within 1 %. The extra
    column at 0.02 bar gives optically thin H2. With the coefficient 0, as CO has without its
    option, the share is 1."""
    tau, share = {}, {}
    for gas, pressures, t_gas, law in [
        ('N2', (0.1, 1.0, 10.0), 3500.0, _law),
        ('H2', (0.02, 0.1, 1.0, 10.0), 3500.0, _law),
        ('CO', (0.1, 1.0, 10.0), 1000.0, _dispersive_law),
    ]:
        tau[gas], share[gas] = [], []
        for p_surf in pressures:
            options = {'scatter_missing_gases': gas == 'CO'}
            with _atmosphere({gas: 1.0}, p_surf, 3500.0, **options) as atmos:
                short, long = _band_limits(atmos)
                assert agni_mod.jl.AGNI.setpt.isothermal_b(atmos, t_gas)
                agni_mod.jl.AGNI.energy.radtrans_b(atmos, True)
                up = np.array(atmos.band_u_lw)[:, :N_DARK]
                column = np.array(getattr(atmos, 'layer_σ')).sum()  # [kg m-2]
            ground = [
                np.pi * np.trapezoid(2 * constants.h * constants.c**2 * _planck(wl, 3500.0), wl)
                for wl in np.linspace(short[:N_DARK], long[:N_DARK], 5001).T
            ]
            np.testing.assert_allclose(up[-1], ground, rtol=2e-3)
            for band in range(N_DARK):
                wl = np.linspace(short[band], long[band], 5001)
                mean = np.average(law(gas, wl), weights=_planck(wl, T_STAR))
                tau[gas].append(column * mean)
            share[gas].extend(up[0] / up[-1])
        exact = 1 / (1 + 0.83 * np.array(tau[gas]))
        np.testing.assert_allclose(share[gas], exact, rtol=1e-2)
        assert min(tau[gas]) < 0.3 and max(tau[gas]) > 40
        # Without the factor 0.83, and without scattering, the share is outside the tolerance.
        assert np.max(np.abs(1 / (1 + np.array(tau[gas])) / exact - 1)) > 0.15
        assert max(share[gas]) < 0.95
    assert_legend_clear(_column_figure(tau, share))
    validation_plot(lambda: _column_figure(tau, share), 'atmos_clim_rayleigh_column')


def _column_figure(tau, share):
    """Share of the ground light that leaves against the scattering optical depth."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.geomspace(0.05, 1000, 200)
    ax.loglog(x, 1 / (1 + 0.83 * x), color='C0', label='Two-stream solution')
    for k, (gas, marker) in enumerate((('N2', 'o'), ('H2', 's'), ('CO', '^')), start=1):
        ax.loglog(
            tau[gas],
            share[gas],
            marker,
            mfc='none',
            color=f'C{k}',
            label=gas.replace('2', '$_2$'),
        )
    return _finish(
        fig, ax, 'Scattering optical depth $\\tau$', '$F_\\mathrm{top} / F_\\mathrm{ground}$'
    )


@pytest.mark.physics_invariant
def test_the_star_light_at_the_planet_keeps_its_bits(monkeypatch):
    """The repair changes the scattering coefficients of the 4 dark bands and nothing else: the
    band fluxes of the star, the light that enters the top and the coefficients of all other
    bands are the same bits with and without it."""

    def state():
        with _atmosphere({'H2O': 0.8, 'N2': 0.2}, 10.0, 2000.0) as atmos:
            agni_mod.jl.AGNI.energy.radtrans_b(atmos, False)
            star = np.array(atmos.spectrum.Solar.solar_flux_band)
            down, up = np.array(atmos.band_d_sw), np.array(atmos.band_u_sw)
            return _coefficients(atmos), star, down, up

    new = state()
    monkeypatch.setattr(agni_mod, 'fill_dark_bands', lambda *args: None)
    old = state()
    assert np.all(old[0][:, :N_DARK] == 0)
    assert np.all(new[0][INDEX['H2O'], :N_DARK] > 1e-4)
    assert np.array_equal(old[0][:, N_DARK:], new[0][:, N_DARK:])
    for before, after in zip(old[1:], new[1:]):
        assert np.array_equal(before, after)
    assert new[2][0].sum() > 100  # [W m-2] there is star light to compare


@pytest.mark.physics_invariant
def test_an_old_cached_spectral_file_gives_the_same_coefficients(tmp_path, monkeypatch):
    """A cache entry that a run without the repair wrote gives the bits of a fresh start."""
    with _atmosphere({'N2': 1.0}, 1.0, 1000.0) as atmos:
        fresh = _coefficients(atmos)
    with monkeypatch.context() as patch:
        patch.setattr(agni_mod, 'fill_dark_bands', lambda *args: None)
        with _atmosphere({'N2': 1.0}, 1.0, 1000.0, cache=str(tmp_path)) as atmos:
            assert np.all(_coefficients(atmos)[:, :N_DARK] == 0)
    assert len(list(tmp_path.iterdir())) == 2
    seeded = []
    seed = agni_mod.seed_from_cache
    monkeypatch.setattr(
        agni_mod, 'seed_from_cache', lambda *a: seeded.append(seed(*a)) or seeded[-1]
    )
    with _atmosphere({'N2': 1.0}, 1.0, 1000.0, cache=str(tmp_path)) as atmos:
        assert np.array_equal(_coefficients(atmos), fresh)
    assert seeded == [True]
    assert np.all(fresh[INDEX['N2'], :N_DARK] > 0)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_scattering_holds_back_the_ultraviolet_light_of_a_hot_ground(
    monkeypatch, validation_plot
):
    """Two equilibria above a ground at 3528 K under 1.5e5 bar of steam and helium: with the
    Planck weights and with the coefficient 0 in the bands below 290 nm. In both, the net flux is
    the same at every level. The gas absorbs almost nothing below 290 nm, so with the
    coefficient 0 the planet also loses all light that Planck's law gives for the ground there."""
    mix = {'H2O': 0.78, 'He': 0.17, 'O2': 0.04, 'CO2': 0.005, 'SO2': 0.003, 'H2': 0.002}
    options = dict(
        real_gas=True, rainout=False, oceans=False, conduction=False, sens_heat=False
    )
    options.update(surf_state='fixed', p_top=1e-5, solution_rtol=1e-3, solution_atol=0.1)
    options.update(ls_default=3, dx_max=30.0)
    stored = json.loads((DATA.parent / 'agni_rayleigh' / 'dense_column.json').read_text())

    def balance(start):
        """Heat loss [W m-2], thermal light per band at the top and at the ground, band limits."""
        with _atmosphere(
            mix, 1.5e5, 3528.0, start, state={'F_ins': 4650.0, 'gravity': 9.5}, **options
        ) as atmos:
            net, up = np.array(atmos.flux_tot), np.array(atmos.band_u_lw)
            absorbed = atmos.flux_d_sw[0] - atmos.flux_u_sw[0]
            assert net[0] == pytest.approx(up[0].sum() - absorbed, abs=1e-6)
            np.testing.assert_allclose(net, net[0], atol=0.5, rtol=1e-3)
            return net[0], up[0], up[-1], _band_limits(atmos)

    net, top, ground, limits = balance(stored['scattering'])
    monkeypatch.setattr(agni_mod, 'fill_dark_bands', lambda *args: None)
    net_clear, top_clear, _, _ = balance(stored['coefficient_0'])
    assert net == pytest.approx(stored['heat_loss'], rel=1e-2)
    # The thermal light alone, without the absorbed starlight, changes far less than the net flux.
    assert top.sum() == pytest.approx(991.0, rel=5e-3)
    assert top_clear.sum() == pytest.approx(4645.0, rel=5e-3)
    wl = np.linspace(limits[0][0], limits[1][N_DARK - 1], 2000)
    light = 2 * np.pi * constants.h * constants.c**2 * np.trapezoid(_planck(wl, 3528.0), wl)
    assert net_clear - net == pytest.approx(light, rel=1e-2)
    assert top[:N_DARK].sum() < 0.01 * light
    np.testing.assert_allclose(top_clear[:N_DARK], ground[:N_DARK], rtol=0.01)
    assert_legend_clear(_dense_column_figure(limits, ground, top, top_clear))
    validation_plot(
        lambda: _dense_column_figure(limits, ground, top, top_clear),
        'atmos_clim_rayleigh_dense_column',
    )


def _dense_column_figure(limits, ground, top, top_clear):
    """Light of the ground and of the top of two equilibria, per wavelength interval of a band."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    short, long = (1e6 * x for x in limits)
    grey = plt.rcParams['text.color']
    ax.axvspan(short[0], long[N_DARK - 1], alpha=0.12, color=grey, lw=0)
    edges = np.append(short, long[-1])
    for light, label, style in [
        (ground, 'Ground', {'color': grey, 'ls': ':'}),
        (top_clear, 'Top, coefficient 0', {'color': 'C1', 'ls': '--'}),
        (top, 'Top, with scattering', {'color': 'C2'}),
    ]:
        ax.stairs(light / (long - short), edges, label=label, baseline=None, **style)
    ax.set(xscale='log', yscale='log', xlim=(0.2, 30), ylim=(1e-1, 1e8))
    ax.set_xticks(
        [0.2, 0.3, 0.5, 1, 2, 5, 10, 20], ['0.2', '0.3', '0.5', '1', '2', '5', '10', '20']
    )
    ax.minorticks_off()
    return _finish(fig, ax, 'Wavelength [$\\mu$m]', 'Upward light [W m$^{-2}$ $\\mu$m$^{-1}$]')


# Cross section of each dispersion fit [m2] at 500 nm, its denominator and the molar mass
# [kg/mol]. test_rayleigh.py compares the fits with measurements; here they test the averages.
_EXTRA = {
    'CO': (8.519971e-31, 11124, 0.028010),
    'SO2': (3.486448e-30, 8929, 0.064058),
    'H2S': (3.097643e-30, 7808, 0.034076),
    'NH3': (1.071681e-30, 8135.3, 0.017031),
    'S2': (9.434989e-30, 4600, 0.064120),
}


def _dispersive_law(gas, wl):
    """Dilute limit [m2/kg] normalised at 532 nm for methane and 500 nm for the other gases."""
    if gas == 'CH4':
        # He et al. (2021), Table 2, at 532 nm, with the SOCRATES dispersion across the band.
        index = 0.00042607 + 6.1396687e-6 / np.clip(wl * 1e6, 0.529, 0.6585) ** 2
        at_532 = 0.00042607 + 6.1396687e-6 / 0.532**2
        return 1.13e-30 * constants.N_A / 0.016043 * (532e-9 / wl) ** 4 * (index / at_532) ** 2
    sigma, denominator, mass = _EXTRA[gas]
    ratio = (denominator - 360) / (denominator - 90 / (wl * 1e6) ** 2)
    return sigma * constants.N_A / mass * (500e-9 / wl) ** 4 * ratio**2


def _stellar_means(gas, short, long):
    """Integrate over the part of each band covered by the measured wavelengths [m]."""
    with np.load(DATA / 'star_0.npz') as star:
        wave, flux = star['wl'] * 1e-9, star['fl']
    means = []
    for lo, hi in zip(short, long, strict=True):
        left, right = max(lo, wave[0]), min(hi, wave[-1])
        if left < right:
            inside = wave[(wave > left) & (wave < right)]
            wl = np.r_[left, inside, right]
            weight = np.interp(wl, wave, flux)
        else:
            wl = np.geomspace(lo, hi, 4097)
            weight = _planck(wl, T_STAR)
        means.append(
            np.trapezoid(weight * _dispersive_law(gas, wl), wl) / np.trapezoid(weight, wl)
        )
    return np.array(means)


def _extra_figure(short, long, table):
    """Compare the mass coefficients with molecular data and a direct measurement."""
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    wl = np.geomspace(short[0], 1.1e-6, 24)
    centre = np.sqrt(short * long)
    visible = np.flatnonzero(centre <= wl[-1])
    for i, gas in enumerate(_EXTRA):
        label = gas.replace('2', '$_2$').replace('3', '$_3$')
        ax.loglog(wl * 1e9, _dispersive_law(gas, wl), color=f'C{i}', lw=1, label=label)
        # Leave the band with the laboratory measurements clear for CO and SO2.
        bands = visible[1::2] if gas in ('CO', 'SO2') else visible[::2]
        ax.plot(centre[bands] * 1e9, table[gas][bands], 'o', ms=4, mfc='none', color=f'C{i}')
    # Cross sections [m2] from the polarisabilities at 514.5 nm (Bogaard et al. 1978).
    for gas, sigma in (('CO', 7.56761e-31), ('SO2', 3.08274e-30)):
        ax.plot(
            514.5,
            sigma * constants.N_A / _EXTRA[gas][2],
            '+',
            ms=8,
            color=plt.rcParams['text.color'],
            label='Polarisability' if gas == 'CO' else None,
        )
    scale = constants.N_A / _EXTRA['CO'][2]
    ax.errorbar(
        532.2,
        6.19e-31 * scale,
        yerr=0.4e-31 * scale,
        fmt='s',
        ms=3,
        capsize=3,
        color=plt.rcParams['text.color'],
        label='CO measurement',
    )
    ax.set_xlim(185, 1180)
    ax.set_xticks([200, 300, 500, 700, 1000], ['200', '300', '500', '700', '1000'])
    ax.minorticks_off()
    return _finish(fig, ax, 'Wavelength [nm]', r'Scattering coefficient [m$^2$ kg$^{-1}$]')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_agni_scatters_with_carbon_monoxide_and_sulfur_dioxide(
    tmp_path, monkeypatch, validation_plot
):
    """All 64 bands hold the average of the dispersion law, also when AGNI takes the spectral
    file from the cache, which the option does not change."""
    seeded = []
    seed = agni_mod.seed_from_cache
    monkeypatch.setattr(
        agni_mod, 'seed_from_cache', lambda *a: seeded.append(seed(*a)) or seeded[-1]
    )
    mix = {'N2': 0.5, 'CO': 0.4, 'SO2': 0.1}
    with _atmosphere(mix, 1.0, 1000.0, cache=str(tmp_path)) as atmos:
        before = _coefficients(atmos)
        flux = np.array(atmos.spectrum.Solar.solar_flux_band)
    files = {f.name: f.read_bytes() for f in tmp_path.iterdir()}
    with _atmosphere(
        mix, 1.0, 1000.0, cache=str(tmp_path), scatter_missing_gases=True
    ) as atmos:
        short, long = _band_limits(atmos)
        names = list(atmos.gas_soc_names)
        assert len(short) == len(long) == 64
        assert set(_EXTRA) | {'CH4'} <= set(names)
        indices = np.array(atmos.spectrum.Rayleigh.index_rayleigh)[: len(names)]
        np.testing.assert_array_equal(indices, np.arange(1, len(names) + 1))
        after = _coefficients(atmos)
        np.testing.assert_array_equal(atmos.spectrum.Solar.solar_flux_band, flux)
    assert seeded == [False, True]
    assert files and files == {f.name: f.read_bytes() for f in tmp_path.iterdir()}
    table = {}
    for i, gas in enumerate(names):
        if gas in _EXTRA:
            assert np.all(before[i] == 0)
            table[gas] = after[i]
            np.testing.assert_allclose(
                after[i], _stellar_means(gas, short, long), rtol=1e-3, err_msg=gas
            )
        elif gas == 'CH4':
            assert np.all(before[i] > 0)
            np.testing.assert_allclose(after[i], before[i] * (273.15 / 293.15) ** 2, rtol=1e-12)
            band = (short < 532e-9) & (long > 532e-9)
            (target,) = _stellar_means(gas, short[band], long[band])
            assert after[i, band].item() == pytest.approx(target, rel=0.05, abs=0)
            assert before[i, band].item() > 1.05 * target
        else:
            np.testing.assert_array_equal(after[i], before[i])
    assert_legend_clear(_extra_figure(short, long, table))
    validation_plot(
        lambda: _extra_figure(short, long, table), 'atmos_clim_rayleigh_missing_gases'
    )
