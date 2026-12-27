"""AGNI transparent-atmosphere solve against the Stefan-Boltzmann limit.

Modules under test: src/proteus/atmos_clim/agni.py, src/proteus/atmos_clim/dummy.py,
src/proteus/star/wrapper.py

Contract clauses exercised:
- `update_agni_atmos` selects the transparent branch when P_surf falls
  below `atmos_clim.agni.psurf_thresh`.
- `run_agni` reports the top-of-atmosphere upward longwave flux as
  `F_olr`, and the net upward flux as `F_atm`.
- Transparent mode collapses the column to zero opacity (AGNI forces
  tau = 0 for the grey-gas scheme whenever atmos.transparent), so with no
  instellation a black surface emits the analytical limit
  `F_olr = sigma * T_surf**4` and a surface of albedo a emits
  `sigma * T_surf**4 * (1 - a)`, unattenuated between surface and TOA.
- With starlight, a surface of albedo a absorbs 1 - a of the light that
  reaches it and reflects a, in AGNI and in the dummy atmosphere.
- `update_equilibrium_temperature` gives the T_eqm whose emission equals the
  starlight that AGNI absorbs, at each zenith angle and `s0_factor`.

Invariants asserted: analytical limit (Stefan-Boltzmann), positivity,
monotonicity in T_surf, radiative energy balance at zero instellation,
and the split of the starlight at the surface.

Integration tier: the Julia runtime boot, the AGNI package load, and the
SOCRATES spectral-file build dominate the wall time; each transparent
solve itself is milliseconds.

Documentation: For testing standards, see:
- docs/How-to/testing.md
- docs/Explanations/test_framework.md
Validation records: docs/Validation/atmos_clim/agni.md and dummy.md
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from helpers import PROTEUS_ROOT

from proteus import Proteus
from proteus.atmos_clim.agni import (
    activate_julia,
    deallocate_atmos,
    init_agni_atmos,
    run_agni,
    update_agni_atmos,
)
from proteus.atmos_clim.common import get_spfile_path
from proteus.atmos_clim.dummy import RunDummyAtm
from proteus.star.wrapper import update_equilibrium_temperature, write_spectrum
from proteus.utils.constants import const_sigma
from proteus.utils.coupler import ZeroHelpfileRow

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300)]

# Run the AGNI coupling only in nightly CI (requires compiled binaries)
RUN_NIGHTLY_SMOKE = os.environ.get('PROTEUS_CI_NIGHTLY', '0') == '1'

# CODATA 2018 Stefan-Boltzmann constant [W m-2 K-4]. AGNI carries the same
# value, so the analytical limit is pinned against the physical constant
# rather than against a repeat of the model's own arithmetic.
SIGMA_SB = 5.670374419e-8


def _grey_law(t, emissivity=1.0, power=4):
    """Grey-body emission ``emissivity * SIGMA_SB * t**power``; the asserts and the plots share it."""
    return emissivity * SIGMA_SB * t**power


# Surface temperatures spanning magma-ocean conditions. The 3x span gives a
# factor 81 in T**4 against 27 in T**3, which resolves the exponent far
# above any tolerance used here.
T_SURF_GRID = (1000.0, 1500.0, 2000.0, 3000.0)

# Transparent mode holds the column isothermal at T_surf, so a black surface
# recovers sigma T**4 whatever residual opacity remains: what the column
# absorbs it re-emits. The tolerance covers arithmetic only.
RTOL_GREYGAS = 1.0e-5

# The banded scheme evaluates the Planck function at band centres and
# truncates outside the spectral range, so it recovers the black-body flux
# to a few times 1e-5. The tolerance keeps a factor of about 6 in hand.
RTOL_SOCRATES = 5.0e-4

# Surface albedos of the starlight comparison, and its tolerance on a share of the light.
ALBEDO_GRID = (0.0, 0.1, 0.6)
ATOL_LIGHT = 1.0e-6


def _stellar_spectrum(n_points: int = 2000, t_star: float = 5772.0):
    """Build a black-body stellar spectrum in the units of a `.sflux` file.

    The spectrum exists only so AGNI can insert the solar and Planck blocks
    into its copy of the spectral file. The tests pin longwave fluxes at zero
    instellation and shares of the starlight that a grey surface keeps, so the
    shape of the stellar spectrum does not enter the result.

    Parameters
    ----------
        n_points : int
            Number of wavelength samples.
        t_star : float
            Stellar effective temperature [K].

    Returns
    ----------
        wl_arr : np.ndarray
            Wavelength [nm].
        fl_arr : np.ndarray
            Flux density [erg s-1 cm-2 nm-1].
    """
    h_planck = 6.62607015e-34  # [J s]
    c_light = 2.99792458e8  # [m s-1]
    k_boltz = 1.380649e-23  # [J K-1]

    wl_arr = np.logspace(np.log10(0.5), np.log10(1.0e6), n_points)  # nm
    wl_m = wl_arr * 1.0e-9

    # Planck radiance [W m-2 m-1 sr-1], then flux at the stellar surface.
    # The exponent is capped so the shortest wavelengths underflow to zero
    # instead of overflowing.
    exponent = np.minimum(h_planck * c_light / (wl_m * k_boltz * t_star), 700.0)
    radiance = (2.0 * h_planck * c_light**2 / wl_m**5) / np.expm1(exponent)
    flux_si = np.pi * radiance  # [W m-2 m-1]

    # 1 W m-2 m-1 = 1e-6 erg s-1 cm-2 nm-1, then dilute to 1 AU
    dilution = (6.957e8 / 1.495978707e11) ** 2
    return wl_arr, flux_si * 1.0e-6 * dilution


def _make_runner(tmpdir: str, *, spectral_file, surf_greyalbedo: float):
    """Configure a Proteus runner for a transparent AGNI solve.

    Parameters
    ----------
        tmpdir : str
            Directory that receives the run output tree.
        spectral_file : str or None
            `'greygas'` for the analytic two-stream scheme, or None to let
            AGNI build a banded file from FWL_DATA.
        surf_greyalbedo : float
            Grey surface albedo; the surface emissivity is one minus this.

    Returns
    ----------
        runner : Proteus
            Runner with directories initialised.
    """
    runner = Proteus(config_path=PROTEUS_ROOT / 'input' / 'dummy.toml')
    cfg = runner.config

    cfg.atmos_clim.module = 'agni'
    cfg.atmos_clim.agni.spectral_file = spectral_file
    cfg.atmos_clim.agni.surf_material = 'greybody'
    cfg.atmos_clim.agni.solve_energy = False
    cfg.atmos_clim.agni.chemistry = 'none'
    cfg.atmos_clim.agni.rainout = False
    cfg.atmos_clim.agni.oceans = False
    cfg.atmos_clim.surf_greyalbedo = surf_greyalbedo
    cfg.atmos_clim.surf_state = 'fixed'
    cfg.interior_energetics.module = 'dummy'
    cfg.interior_struct.module = 'dummy'
    cfg.params.out.path = str(Path(tmpdir) / 'output')
    cfg.params.out.plot_mod = 0
    cfg.params.out.write_mod = 0
    runner.init_directories()
    return runner


def _make_hf_row(t_surf: float, p_surf: float = 1.0e-5):
    """Build a helpfile row that drives AGNI into transparent mode.

    Parameters
    ----------
        t_surf : float
            Surface temperature [K].
        p_surf : float
            Surface pressure [bar], below `agni.psurf_thresh` so that the
            transparent branch is selected.

    Returns
    ----------
        hf_row : dict
            Helpfile row with the fields the AGNI wrapper reads.
    """
    hf_row = ZeroHelpfileRow()
    hf_row['Time'] = 0.0
    hf_row['T_surf'] = t_surf
    hf_row['T_magma'] = t_surf
    hf_row['P_surf'] = p_surf
    hf_row['gravity'] = 9.81
    hf_row['R_int'] = 6.371e6
    hf_row['R_xuv'] = 6.371e6
    hf_row['p_xuv'] = 1.0e-5
    hf_row['F_ins'] = 0.0
    hf_row['albedo_pl'] = 0.0
    hf_row['H2O_vmr'] = 1.0
    return hf_row


def _sweep_transparent(runner, t_surf_grid=T_SURF_GRID):
    """Solve a transparent atmosphere at each surface temperature.

    Parameters
    ----------
        runner : Proteus
            Runner returned by `_make_runner`.
        t_surf_grid : tuple of float
            Surface temperatures to solve [K].

    Returns
    ----------
        results : list of tuple
            One `(t_surf, output, state)` entry per temperature, where
            `state` copies the atmosphere arrays read by the assertions.
            The solver mutates one struct in place, so the arrays must be
            copied at each step rather than referenced afterwards.
    """
    dirs = runner.directories
    cfg = runner.config

    activate_julia(dirs, 0)
    # Only the banded case reads the spectrum, which it writes at t = 0 yr
    star_file = os.path.join(dirs['output'], 'data', '0.sflux')
    atmos = init_agni_atmos(dirs, cfg, _make_hf_row(t_surf_grid[0]), star_file)
    assert bool(atmos.is_alloc), 'AGNI atmosphere struct was not allocated'

    results = []
    for t_surf in t_surf_grid:
        hf_row = _make_hf_row(t_surf)
        atmos = update_agni_atmos(atmos, hf_row, dirs, cfg)
        assert bool(atmos.transparent), (
            f'P_surf={hf_row["P_surf"]} bar is below '
            f'psurf_thresh={cfg.atmos_clim.agni.psurf_thresh} bar, '
            'so the transparent branch must be selected'
        )
        atmos, output = run_agni(atmos, 1, dirs, cfg, hf_row, write_data=False)
        state = {
            'flux_u_lw': np.array(atmos.flux_u_lw, copy=True),
            'tau_band': np.array(atmos.tau_band, copy=True),
            'nbands': int(atmos.nbands),
        }
        results.append((t_surf, output, state))

    return results


def _assert_blackbody_limit(results, *, rtol: float):
    """Assert the Stefan-Boltzmann limit and its discrimination guards.

    Parameters
    ----------
        results : list of tuple
            Output of `_sweep_transparent`, solved above a black surface.
        rtol : float
            Relative tolerance on the pinned flux.
    """
    for t_surf, output, state in results:
        expected = _grey_law(t_surf)
        assert output['F_olr'] == pytest.approx(expected, rel=rtol), (
            f'transparent OLR at T_surf={t_surf} K must equal the black-body '
            f'emission {expected:.6e} W m-2'
        )

        # Sign guard: emitted flux leaves the planet in every case.
        assert output['F_olr'] > 0.0

        # Exponent guard: a T**3 law sits a factor T below the pinned value.
        assert abs(output['F_olr'] - _grey_law(t_surf, power=3)) > rtol * expected

        # An isothermal column re-emits what it absorbs, so above a black
        # surface the upward longwave flux does not change with height.
        lw_up = state['flux_u_lw']
        assert lw_up[0] == pytest.approx(lw_up[-1], rel=rtol)

        # No shortwave source, so the net upward flux is the emitted flux
        # and no reflected shortwave leaves the planet.
        assert output['F_atm'] == pytest.approx(output['F_olr'], rel=rtol)
        assert output['F_sct'] == pytest.approx(0.0, abs=1e-6)

    # Scale guard: a Kelvin-vs-Celsius or a W-vs-erg regression moves the
    # 1000 K flux off 5.67e4 W m-2 by orders of magnitude.
    assert 1.0e4 < results[0][1]['F_olr'] < 1.0e5

    # Monotonicity: hotter surfaces emit more, across the whole sweep.
    fluxes = [output['F_olr'] for _, output, _ in results]
    assert all(np.diff(fluxes) > 0.0)

    # Ratio pin: the 3x temperature span gives 81 under T**4 and 27 under
    # T**3, so the ratio alone separates the two laws.
    t_span = results[-1][0] / results[0][0]
    ratio = fluxes[-1] / fluxes[0]
    assert ratio == pytest.approx(t_span**4, rel=2.0 * rtol)
    assert abs(ratio - t_span**3) > 1.0


def _plot_olr(validation_plot, results, name, *, albedo=0.0):
    """Draw the asserted F_olr of a transparent sweep against the grey-body law."""

    def figure():
        import matplotlib.pyplot as plt

        t = np.linspace(900.0, 3200.0, 47)
        t_s = [r[0] for r in results]
        fig, ax = plt.subplots(figsize=(6, 4))
        law = f'$(1 - {albedo})\\,\\sigma T_s^4$' if albedo else '$\\sigma T_s^4$'
        ax.plot(t, _grey_law(t, 1.0 - albedo), label=law)
        if albedo:
            ax.plot(t, _grey_law(t), '--', label='$\\sigma T_s^4$, emissivity dropped')
            ax.plot(
                t,
                _grey_law(t, albedo),
                ':',
                label=f'${albedo}\\,\\sigma T_s^4$, albedo as emissivity',
            )
            ax.plot(
                t_s,
                [r[2]['flux_u_lw'][-1] for r in results],
                's',
                mfc='none',
                ms=10,
                label='Upward flux at the surface',
            )
        else:
            ax.plot(t, _grey_law(t, power=3), '--', label='$\\sigma T_s^3$')
        ax.plot(t_s, [r[1]['F_olr'] for r in results], 'o', zorder=3, label='$F_\\mathrm{olr}$')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Surface temperature $T_s$ [K]')
        ax.set_ylabel('Flux [W m$^{-2}$]')
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig

    validation_plot(figure, name)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.skipif(
    not RUN_NIGHTLY_SMOKE,
    reason='AGNI coupling test requires Julia/AGNI binaries (nightly only)',
)
def test_transparent_greygas_olr_equals_blackbody_emission(validation_plot):
    """A transparent grey-gas atmosphere emits the black-body surface flux.

    Physical scenario: a bare rocky surface with a negligible atmosphere and
    no instellation. With the opacity removed the outgoing longwave
    radiation must equal the black-body emission of the surface,
    `F_olr = sigma * T_surf**4`, which is the analytical limit of any
    radiative transfer scheme.

    Analytical limit: Stefan-Boltzmann law with unit emissivity, pinned
    against the CODATA 2018 constant at four surface temperatures.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        runner = _make_runner(tmpdir, spectral_file='greygas', surf_greyalbedo=0.0)
        results = _sweep_transparent(runner)

        # Headline pin at both ends of the sweep, 5.67e4 W m-2 at 1000 K and
        # 4.59e6 W m-2 at 3000 K.
        assert results[0][1]['F_olr'] == pytest.approx(
            _grey_law(T_SURF_GRID[0]), rel=RTOL_GREYGAS
        )
        assert results[-1][1]['F_olr'] == pytest.approx(
            _grey_law(T_SURF_GRID[-1]), rel=RTOL_GREYGAS
        )

        _assert_blackbody_limit(results, rtol=RTOL_GREYGAS)
        _plot_olr(validation_plot, results, 'atmos_clim_agni_greygas_blackbody')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.skipif(
    not RUN_NIGHTLY_SMOKE,
    reason='AGNI coupling test requires Julia/AGNI binaries (nightly only)',
)
def test_transparent_greygas_olr_scales_with_surface_emissivity(validation_plot):
    """A grey surface emits exactly the black-body flux reduced by its emissivity.

    Physical scenario: the same bare surface, now with a grey albedo of 0.3.
    Kirchhoff's law fixes the emissivity at 1 minus the albedo, so the
    surface emits 70 per cent of the black-body flux. Transparent mode
    collapses the column to zero opacity: AGNI's grey-gas scheme forces
    `tau = 0` whenever `atmos.transparent` (and uses constant gravity in the
    hydrostatic profile, since the near-vacuum, near-zero-thickness column
    that `make_transparent!` builds has no meaningful self-gravity
    structure to integrate). With zero optical depth the surface's own
    emission reaches the top of atmosphere completely unattenuated -- there
    is no slab above it to add or subtract flux.

    Analytical limit: `F_olr = sigma * T_surf**4 * (1 - albedo)`, the
    Stefan-Boltzmann grey-body limit with unit transmission.
    """
    albedo = 0.3
    with tempfile.TemporaryDirectory() as tmpdir:
        runner = _make_runner(tmpdir, spectral_file='greygas', surf_greyalbedo=albedo)
        results = _sweep_transparent(runner)

        for t_surf, output, state in results:
            blackbody = _grey_law(t_surf)
            greybody = _grey_law(t_surf, 1.0 - albedo)

            # Column optical depth accumulated down to the surface: a
            # transparent atmosphere is opacity-free by construction, not
            # merely thin.
            tau = float(state['tau_band'][-1, 0])
            assert tau == pytest.approx(0.0, abs=1.0e-12), (
                f'transparent column at T_surf={t_surf} K must carry zero '
                f'optical depth, got tau={tau:.4e}'
            )

            assert output['F_olr'] == pytest.approx(greybody, rel=1.0e-9), (
                f'grey surface at T_surf={t_surf} K must emit exactly the '
                f'grey-body flux {greybody:.6e} W m-2 through a zero-opacity column'
            )

            # The surface boundary condition itself is the exact grey-body
            # emission, and it reaches the top of atmosphere unattenuated.
            assert state['flux_u_lw'][-1] == pytest.approx(greybody, rel=1.0e-9)
            assert output['F_olr'] == pytest.approx(state['flux_u_lw'][-1], rel=1.0e-12)

            # Guard against a dropped emissivity: the black-body flux is 43
            # per cent above the value measured here. (This is the failure
            # mode of the bug this test was written to catch: a divergent
            # hydrostatic profile floored the layer gravity, which spuriously
            # inflated tau and pulled F_olr up to the pure black-body limit.)
            assert abs(output['F_olr'] - blackbody) > 0.25 * output['F_olr']

            # Guard against a sign-flipped emissivity (using `albedo` in place
            # of `1 - albedo`): that wrong formula gives ~30% of black-body,
            # far outside tolerance of the correct ~70%.
            assert output['F_olr'] != pytest.approx(_grey_law(t_surf, albedo), rel=1.0e-2)

            # Sign and ordering: emission leaves the planet, strictly below
            # the unit-emissivity black-body limit.
            assert 0.0 < output['F_olr'] < blackbody

        _plot_olr(
            validation_plot, results, 'atmos_clim_agni_greygas_grey_surface', albedo=albedo
        )


@pytest.mark.skipif(
    not RUN_NIGHTLY_SMOKE,
    reason='AGNI coupling test requires Julia/AGNI binaries (nightly only)',
)
@pytest.mark.parametrize('continua', [None, False], ids=['default', 'off'])
def test_the_continuum_switch_reaches_the_live_agni_atmosphere(continua):
    """The SOCRATES control of the live atmosphere has the generalised continuum on by default
    and off with `continua = false`, for a spectral file that holds continuum data (block 19)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        runner = _make_runner(tmpdir, spectral_file=None, surf_greyalbedo=0.0)
        if continua is not None:
            runner.config.atmos_clim.continua = continua
        dirs = runner.directories
        if not os.path.isfile(get_spfile_path(dirs['fwl'], runner.config)):
            pytest.skip('spectral file not present in FWL_DATA')
        os.makedirs(dirs['output/data'], exist_ok=True)
        write_spectrum(*_stellar_spectrum(), {'Time': 0.0, 'age_star': 4.6e9}, dirs['output'])

        activate_julia(dirs, 0)
        star_file = os.path.join(dirs['output'], 'data', '0.sflux')
        atmos = init_agni_atmos(dirs, runner.config, _make_hf_row(1000.0), star_file)
        assert bool(atmos.spectrum.Basic.l_present[19])
        assert bool(atmos.control.l_cont_gen) is (continua is None)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.skipif(
    not RUN_NIGHTLY_SMOKE,
    reason='AGNI coupling test requires Julia/AGNI binaries (nightly only)',
)
def test_transparent_banded_olr_recovers_blackbody_emission(validation_plot):
    """The banded radiative transfer chain recovers the black-body limit.

    Physical scenario: the same transparent surface, solved with the
    spectral file and the SOCRATES two-stream solver that coupled runs use.
    The band integration evaluates the Planck function at band centres and
    truncates outside the spectral range, so the recovered flux is close to
    but not identical with `sigma * T_surf**4`. Pinning that agreement
    validates the spectral file, the band integration, and the surface
    boundary condition together.

    Analytical limit: Stefan-Boltzmann law with unit emissivity, recovered
    to better than 1e-4 relative across 1000 K to 3000 K.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        runner = _make_runner(tmpdir, spectral_file=None, surf_greyalbedo=0.0)

        spfile = get_spfile_path(runner.directories['fwl'], runner.config)
        if not os.path.isfile(spfile):
            pytest.skip(f'spectral file not present in FWL_DATA: {spfile}')

        # AGNI copies the spectral file and inserts the solar and Planck
        # blocks, which needs a stellar spectrum in the output tree.
        os.makedirs(runner.directories['output/data'], exist_ok=True)
        wl_arr, fl_arr = _stellar_spectrum()
        spectrum_row = {'Time': 0.0, 'age_star': 4.6e9}
        write_spectrum(wl_arr, fl_arr, spectrum_row, runner.directories['output'])

        results = _sweep_transparent(runner)

        # The banded solve must use more than one band, otherwise the grey
        # scheme has been selected and the chain under test is not exercised.
        assert results[0][2]['nbands'] > 1

        _assert_blackbody_limit(results, rtol=RTOL_SOCRATES)

        # The band discretisation is a deficit, never a surplus: truncation
        # and midpoint evaluation only lose flux against the exact integral.
        for t_surf, output, _ in results:
            assert output['F_olr'] < _grey_law(t_surf)

        _plot_olr(validation_plot, results, 'atmos_clim_agni_banded_blackbody')


def _plot_kept_light(validation_plot, kept):
    """Draw the share of the light that each atmosphere keeps against the surface albedo."""

    def figure():
        import matplotlib.pyplot as plt

        a = np.linspace(0.0, 0.65, 2)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(a, 1.0 - a, label='$1 - a$')
        ax.plot(a, 1.0 - 2.0 * a, '--', label='$1 - 2a$, albedo counted twice')
        ax.plot(ALBEDO_GRID, kept['agni'], 's', mfc='none', ms=10, label='AGNI, transparent')
        ax.plot(ALBEDO_GRID, kept['dummy'], 'o', zorder=3, label='Dummy atmosphere')
        ax.set_xlabel('Surface albedo $a$')
        ax.set_ylabel('Absorbed share of the light')
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'atmos_clim_dummy_kept_light')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.skipif(
    not RUN_NIGHTLY_SMOKE,
    reason='AGNI coupling test requires Julia/AGNI binaries (nightly only)',
)
def test_dummy_atmosphere_keeps_the_light_of_a_transparent_column(validation_plot):
    """The dummy atmosphere keeps the same share of the starlight as a transparent AGNI column.

    Without gas opacity a surface of albedo a absorbs 1 - a of the light that reaches it and
    reflects a. The dummy atmosphere and the SOCRATES two-stream solver get the same row, and
    `F_olr - F_atm` is the absorbed starlight of each.
    """
    row = _make_hf_row(1000.0)
    row.update(F_ins=5444.0, albedo_pl=0.2, atm_kg_per_mol=0.018)
    kept = {'agni': [], 'dummy': []}
    for albedo in ALBEDO_GRID:
        # SOCRATES cuts long paths, so the run folder is not below tmp_path
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = _make_runner(tmpdir, spectral_file=None, surf_greyalbedo=albedo)
            dirs, cfg = runner.directories, runner.config
            if not os.path.isfile(get_spfile_path(dirs['fwl'], cfg)):
                pytest.skip('spectral file not present in FWL_DATA')
            os.makedirs(dirs['output/data'], exist_ok=True)
            spectrum_row = {'Time': 0.0, 'age_star': 4.6e9}
            write_spectrum(*_stellar_spectrum(), spectrum_row, dirs['output'])
            activate_julia(dirs, 0)
            star_file = os.path.join(dirs['output'], 'data', '0.sflux')
            atmos = init_agni_atmos(dirs, cfg, dict(row), star_file)
            try:
                atmos = update_agni_atmos(atmos, dict(row), dirs, cfg)
                assert bool(atmos.transparent)
                _, agni = run_agni(atmos, 1, dirs, cfg, dict(row), write_data=False)
            finally:
                deallocate_atmos(atmos)
            cfg.atmos_clim.dummy.gamma = 0.0  # transparent, like the AGNI column
            dummy = RunDummyAtm(dirs, cfg, dict(row))

        # Starlight that reaches the surface [W m-2]
        zenith = np.cos(np.radians(cfg.orbit.zenith_angle))
        light = row['F_ins'] * (1.0 - row['albedo_pl']) * cfg.orbit.s0_factor * zenith
        for name, out in (('agni', agni), ('dummy', dummy)):
            kept[name].append((out['F_olr'] - out['F_atm']) / light)
            assert out['F_sct'] / light == pytest.approx(albedo, abs=ATOL_LIGHT)
            assert out['albedo'] == pytest.approx(albedo, abs=ATOL_LIGHT)
        # emissivity 1 at every albedo, without attenuation
        assert dummy['F_olr'] == pytest.approx(const_sigma * 1000.0**4, rel=1e-12)

    absorbed = 1.0 - np.array(ALBEDO_GRID)
    assert kept['agni'] == pytest.approx(absorbed, abs=ATOL_LIGHT)
    assert kept['dummy'] == pytest.approx(kept['agni'], abs=ATOL_LIGHT)
    _plot_kept_light(validation_plot, kept)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.skipif(
    not RUN_NIGHTLY_SMOKE, reason='The pressure grid needs the Julia AGNI module'
)
def test_real_agni_grid_at_transparency_limit(tmp_path):
    """At 10 Pa the full grid reaches both boundaries. Only lower pressures collapse."""
    runner = _make_runner(tmp_path, spectral_file='greygas', surf_greyalbedo=0.0)
    dirs, cfg = runner.directories, runner.config
    activate_julia(dirs, 0)
    star = os.path.join(dirs['output'], 'data', '0.sflux')
    for pressure in (np.nextafter(1e-4, 1), 1e-4, np.nextafter(1e-4, 0)):
        row = _make_hf_row(800.0, pressure)
        column = init_agni_atmos(dirs, cfg, row, star)
        try:
            column = update_agni_atmos(column, row, dirs, cfg)
            assert bool(column.transparent) == bool(pressure < 1e-4)
            assert np.all(np.diff(column.pl) > 0)
            if column.transparent:
                assert column.p_boa == pytest.approx(1.1 * column.p_toa, rel=1e-12)
            else:
                assert column.pl[0] == pytest.approx(
                    1e5 * cfg.atmos_clim.p_top, rel=1e-12, abs=0
                )
                assert column.pl[-1] == pytest.approx(1e5 * pressure, rel=1e-12)
        finally:
            deallocate_atmos(column)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.skipif(
    not RUN_NIGHTLY_SMOKE,
    reason='AGNI coupling test requires Julia/AGNI binaries (nightly only)',
)
def test_absorbed_starlight_equals_the_equilibrium_emission(validation_plot):
    """AGNI absorbs `sigma * T_eqm**4` of starlight at the top of the atmosphere.

    The star step writes `T_eqm` and AGNI scales the stellar beam on its own, both from
    `orbit.zenith_angle` and `orbit.s0_factor`. A black surface under a transparent column
    absorbs the whole SOCRATES beam, 1361 W m-2 at an albedo of 0.3.
    """
    angles = (0.0, 48.19, 54.74, 75.0)  # [deg]
    absorbed, emitted = {}, {}

    with tempfile.TemporaryDirectory() as tmpdir:
        runner = _make_runner(tmpdir, spectral_file=None, surf_greyalbedo=0.0)
        cfg, dirs = runner.config, runner.directories
        cfg.atmos_clim.albedo_pl = 0.3
        if not os.path.isfile(get_spfile_path(dirs['fwl'], cfg)):
            pytest.skip('spectral file not present in FWL_DATA')
        os.makedirs(dirs['output/data'], exist_ok=True)
        write_spectrum(*_stellar_spectrum(), {'Time': 0.0, 'age_star': 4.6e9}, dirs['output'])
        star_file = os.path.join(dirs['output'], 'data', '0.sflux')
        activate_julia(dirs, 0)

        def solve(angle, s0_factor):
            """Net downward starlight at the top in AGNI, and `sigma * T_eqm**4` [W m-2]."""
            cfg.orbit.zenith_angle, cfg.orbit.s0_factor = angle, s0_factor
            hf_row = _make_hf_row(300.0) | {'F_ins': 1361.0, 'albedo_pl': 0.3}
            star_row = dict(hf_row)  # AGNI does not see this T_eqm
            update_equilibrium_temperature(star_row, cfg)
            atmos = init_agni_atmos(dirs, cfg, hf_row, star_file)
            try:
                atmos = update_agni_atmos(atmos, hf_row, dirs, cfg)
                assert atmos.transparent
                atmos, _ = run_agni(atmos, 1, dirs, cfg, hf_row, write_data=False)
                return atmos.flux_d_sw[0] - atmos.flux_u_sw[0], _grey_law(star_row['T_eqm'])
            finally:
                deallocate_atmos(atmos)

        for s0 in (0.375, 0.25):
            absorbed[s0], emitted[s0] = np.transpose([solve(a, s0) for a in angles])

    for s0 in absorbed:
        # The constant of PROTEUS is 2.4e-5 above CODATA.
        np.testing.assert_allclose(emitted[s0], absorbed[s0], rtol=3e-5)
        assert np.all(np.diff(absorbed[s0]) < 0.0)
    # A quarter of 952.7 W m-2 for the planet mean; 357.3 W m-2 without the cosine.
    assert absorbed[0.375][angles.index(48.19)] == pytest.approx(952.7 / 4, rel=1e-5)
    assert absorbed[0.25][angles.index(54.74)] == pytest.approx(137.4955, rel=1e-5)

    def figure():
        import matplotlib.pyplot as plt

        fine = np.linspace(0.0, 85.0, 86)
        fig, ax = plt.subplots(figsize=(6, 4))
        for s0, marker in zip(absorbed, 'os', strict=True):
            (line,) = ax.plot(
                fine,
                952.7 * s0 * np.cos(np.radians(fine)),
                label=f'$\\cos$ law, s0_factor = {s0}',
            )
            style = dict(ls='none', color=line.get_color())
            ax.plot(angles, absorbed[s0], marker, mfc='none', ms=10, label='AGNI', **style)
            ax.plot(angles, emitted[s0], '.', label='$\\sigma T_\\mathrm{eqm}^4$', **style)
        ax.set_xlabel('Zenith angle [deg]')
        ax.set_ylabel('Absorbed stellar flux [W m$^{-2}$]')
        ax.set_ylim(0.0, 400.0)
        legend = ax.legend(fontsize=8, loc='lower left')
        fig.tight_layout()
        fig.canvas.draw()
        assert ax.yaxis.label.get_window_extent().height <= ax.bbox.height
        for line in ax.lines:
            points = ax.transData.transform(line.get_xydata())
            for text in (legend, ax.xaxis.label, ax.yaxis.label):
                assert not text.get_window_extent().count_contains(points)
        return fig

    validation_plot(figure, 'atmos_clim_agni_absorbed_starlight')
