"""Tests of the tidal response at the present rotation (``proteus.orbit.response``)
and of the ``sp1d`` step that follows it (``proteus.orbit.orbit``).

Invariants: the loss -Im k2 is odd in the forcing frequency and never does negative work;
a step that follows it conserves angular momentum; a step without a resonance keeps the
Love numbers of the last tidal call; the first run of a repeated step leaves no trace.

The analytic bodies stand in for Obliqua: a homogeneous Maxwell or Andrade sphere and a
body with a constant time lag. See docs/Validation/orbit/response.md.
"""

from __future__ import annotations

import csv
import re
from math import gamma
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.optimize import brentq

from proteus.config._orbit import OrbitSolver
from proteus.orbit import hansen
from proteus.orbit import orbit as orbit_mod
from proteus.orbit.common import Tides_t
from proteus.orbit.response import (
    ResponseTable,
    first_trusted_sample,
    lowest_frequencies,
    planet_response,
    response_outdated,
)
from proteus.utils import julia_env
from proteus.utils.constants import const_G, secs_per_year
from proteus.utils.helper import ReadStatus, UpdateStatusfile

pytest.importorskip('hypothesis')
from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

DATA = Path(__file__).parents[1] / 'validation' / 'data' / 'orbit_response'

# An Earth-size planet with a period of 9.24 days around a star of 1 solar mass
MSTAR, MASS, RADIUS = 1.989e30, 5.97e24, 6.371e6
MOTION = 2 * np.pi / (9.24 * 86400)
SMA = (const_G * (MSTAR + MASS) / MOTION**2) ** (1 / 3)
INERTIA = 0.33 * MASS * RADIUS**2
MODES = np.array([(2, 0, k) for k in range(9)] + [(2, 2, k) for k in range(-6, 17)])
HARMONICS = np.arange(-16, 41)
SP1D_RATES = orbit_mod._sp1d_rates
ECCENTRICITIES = [0.0, 0.0099, 0.01, 0.0288, 0.05, 0.0995, 0.1, 0.199, 0.2, 0.21, 0.4]
ECCENTRICITIES += [0.79, 0.8, 0.81]


@pytest.fixture
def patch_spectrum(monkeypatch):
    """Replace the Obliqua spectrum by an analytic loss; returns the list of the calls."""
    pytest.importorskip('juliacall')
    from proteus.orbit import obliqua

    def patch(loss):
        calls = []

        def spectrum(hf_row, dirs, interior_o, config, lowest, highest, samples):
            calls.append((hf_row['orbital_period'], lowest, highest, samples))
            sigma = np.geomspace(lowest, highest, samples)
            return sigma, 1 - 1j * loss(sigma)

        monkeypatch.setattr(obliqua, 'run_love_spectrum', spectrum)
        return calls

    return patch


@pytest.fixture(scope='module', autouse=True)
def hansen_nodes():
    """Tabulate the Hansen coefficients at the eccentricities of this file."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hansen, '_hansen_table', None)
        hansen.init_hansen_table(e_grid=ECCENTRICITIES, kmin=-16, kmax=40, force=True)
        yield


def rigidity_ratio(shear, mass=MASS, radius=RADIUS):
    """Ratio of elastic to gravitational stress of a homogeneous sphere at degree 2."""
    return 38 * np.pi * radius**4 * shear / (3 * const_G * mass**2)


def maxwell_loss(sigma, visc, shear, **body):
    """Loss -Im k2 of a homogeneous Maxwell sphere (Makarov 2015, Eq. 11)."""
    ratio, lag = rigidity_ratio(shear, **body), visc / shear * sigma
    return 1.5 * ratio * lag / ((lag * (1 + ratio)) ** 2 + 1)


def andrade_loss(sigma, visc, shear, alpha=0.3, **body):
    """Loss -Im k2 of a homogeneous Andrade sphere with an Andrade time equal to visc / shear."""
    lag = 1j * sigma * visc / shear
    compliance = 1 + gamma(1 + alpha) * lag**-alpha + 1 / lag
    return -(1.5 / (1 + rigidity_ratio(shear, **body) / compliance)).imag


def sampled(loss, lowest=1e-15, highest=1e-3, per_decade=4):
    """Response table of an analytic loss."""
    sigma = np.geomspace(lowest, highest, int(per_decade * np.log10(highest / lowest)) + 1)
    return ResponseTable(sigma, loss(sigma))


def planet_row(spin, ecc, **changes):
    """Runtime variables of a planet with the given spin in units of its orbital frequency."""
    row = {
        'Time': 1e3,
        'axial_period': 2 * np.pi / (spin * MOTION),
        'orbital_period': 2 * np.pi / MOTION,
        'semimajorax': SMA,
        'eccentricity': ecc,
        'M_int': MASS,
        'M_planet': MASS,
        'M_star': MSTAR,
        'R_int': RADIUS,
        'R_star': 7e8,
        'C_int': INERTIA,
    }
    return row | changes


def spin_ratio(row):
    """Spin of the planet in units of its present orbital frequency."""
    motion = MOTION * (SMA / row['semimajorax']) ** 1.5
    return 2 * np.pi / row['axial_period'] / motion


def kept_modes(loss=lambda sigma: 0 * sigma, spin=1.0):
    """Tides object of a tidal call at the given spin, with 0 loss for a static mode."""
    tides = Tides_t()
    entry = tides.add(primary='planet', perturber='star')
    entry.nmk = MODES
    sigma = (MODES[:, 1] * spin - MODES[:, 2]) * MOTION
    entry.LNk = 1.0 - 1j * np.array([loss(s) if s else 0.0 for s in np.abs(sigma)]) * np.sign(
        sigma
    )
    return tides


def present_loss(table):
    """Loss of all modes of order 0 and 2 from a response table, for ``_sp1d_rates``."""
    return lambda sigma_0, sigma_2, mean_motion: (table(sigma_0), table(sigma_2))


def rate_parameters(**changes):
    """Parameters of ``_sp1d_rates`` for the planet of this file."""
    body = {'M_p': MASS, 'M_s': MSTAR, 'R_p': RADIUS, 'C_p': INERTIA, 'G': const_G}
    return body | {'kmin': HARMONICS[0], 'kmax': HARMONICS[-1], 'spin_up': 0.0} | changes


def orbit_config(**solver):
    """Configuration of an sp1d planet with Obliqua tides."""
    return SimpleNamespace(
        orbit=SimpleNamespace(
            star_planet_model='sp1d',
            module='obliqua',
            solver=OrbitSolver(**solver),
            obliqua=SimpleNamespace(visc_sus=5e5, module_solid='solid1d'),
        ),
        interior_energetics=SimpleNamespace(module='aragog'),
    )


def evolve(
    monkeypatch,
    loss,
    spin,
    ecc,
    dt_yr,
    steps,
    follow=True,
    inertia=INERTIA,
    dt_0=None,
    lowest=1e-15,
    **solver,
):
    """Advance the planet with a fresh tidal call after every step.

    The first substep takes dt_0 years. A step that resolves its resonance needs at most
    21,000 evaluations of the rates. Returns the spin ratio after each step and the number of
    repeated steps.
    """
    response = Mock(return_value=sampled(loss, lowest) if follow else None)

    def set_inertia(row, *_):
        row['C_int'] = inertia

    def counted(*args):
        nonlocal calls
        calls += 1
        assert calls < 60_000, 'the solver does not resolve the resonance'
        return SP1D_RATES(*args)

    warning = Mock()
    monkeypatch.setattr('proteus.orbit.common.log.warning', warning)
    monkeypatch.setattr(orbit_mod, '_sp1d_rates', counted)
    monkeypatch.setattr(orbit_mod, 'planet_response', response)
    monkeypatch.setattr('proteus.orbit.common.get_C_planet', set_inertia)
    row, spins, dt_solver = planet_row(spin, ecc), [], dt_0
    for _ in range(steps):
        calls = 0
        row['orbital_period'] = 2 * np.pi / MOTION * (row['semimajorax'] / SMA) ** 1.5
        tides = kept_modes(loss, spin_ratio(row))
        tides.dt_yr = dt_solver
        interior = SimpleNamespace(impact_reset=False, dt=dt_yr)
        orbit_mod.evolve_orbit_star(row, orbit_config(**solver), {}, tides, interior)
        dt_solver = tides.dt_yr
        assert 'only advanced' not in str(warning.call_args_list), 'the step is incomplete'
        spins.append(spin_ratio(row))
    return np.array(spins), response.call_count


# ---------------------------------------------------------------------------
# ResponseTable
# ---------------------------------------------------------------------------

positive = st.floats(1e-14, 1e2, allow_nan=False)


@pytest.mark.physics_invariant
@settings(max_examples=60, deadline=None)
@given(
    exponents=st.lists(
        st.floats(-15, 0), min_size=2, max_size=12, unique_by=lambda x: round(x, 1)
    ),
    data=st.data(),
    probe=st.floats(-30, 30),
)
def test_response_is_odd_finite_and_never_gains_energy(exponents, data, probe):
    """For any positive samples the loss is odd, finite and has the sign of the frequency, and
    it stays between the neighbouring samples."""
    sigma = 10 ** np.sort(exponents)
    loss = np.array([data.draw(positive) for _ in sigma])
    table = ResponseTable(sigma, loss)
    x = 10**probe
    forward, backward = table(np.array([x, -x]))
    assert forward == -backward
    assert np.isfinite(forward)
    assert x * forward >= 0
    np.testing.assert_allclose(table(sigma), loss, rtol=1e-9)
    middle = table(np.sqrt(sigma[1:] * sigma[:-1]))
    assert np.all(middle <= np.maximum(loss[1:], loss[:-1]) * (1 + 1e-9))
    assert np.all(middle >= np.minimum(loss[1:], loss[:-1]) * (1 - 1e-9))


@pytest.mark.physics_invariant
def test_response_is_a_straight_line_through_zero_below_the_samples():
    """Below the lowest sample the loss is proportional to the frequency, down to 0 at 0."""
    table = ResponseTable([1e-10, 1e-8, 1e-6], [0.02, 0.3, 0.05])
    np.testing.assert_allclose(table([1e-12, 1e-20, -1e-13]), [2e-4, 2e-12, -2e-5], rtol=1e-12)
    assert table(0.0) == 0.0
    # Above the highest sample the last slope continues, so the loss keeps falling
    assert 0 < table(1e-4) < 0.05


@pytest.mark.physics_invariant
def test_response_does_not_rise_above_the_samples():
    """A loss that rises at the highest sample keeps the value of this sample. With its slope
    it would pass 1.5, the largest loss of a relaxing fluid body."""
    rising = ResponseTable([1e-10, 1e-8], [1e-4, 1e-1])
    np.testing.assert_allclose(rising([1e-8, 1e-4, -1e-4]), [0.1, 0.1, -0.1], rtol=1e-9)
    # A falling loss follows its slope, but never faster than 1 / frequency
    falling = ResponseTable([1e-10, 1e-8], [1e-1, 1e-5])
    assert falling(1e-6) == pytest.approx(1e-7, rel=1e-9)


@pytest.mark.physics_invariant
def test_response_keeps_both_peaks_of_a_body_with_2_relaxation_times():
    """A stiff and a soft layer give 2 maxima of the loss; 4 samples per decade keep both."""

    def loss(sigma):
        return 0.3 * maxwell_loss(sigma, 1e21, 8e10) + 0.7 * maxwell_loss(sigma, 1e16, 8e10)

    table = sampled(loss)
    fine = np.geomspace(1e-13, 1e-4, 3000)
    np.testing.assert_allclose(table(fine), loss(fine), rtol=0.04)
    peaks = np.flatnonzero(np.diff(np.sign(np.diff(table(fine)))) < 0)
    assert len(peaks) == 2


@pytest.mark.parametrize(
    'sigma,loss,message',
    [
        ([1e-8], [0.1], '2 or more'),
        ([1e-8, 1e-7], [0.1], '2 or more'),
        ([[1e-8, 1e-7]], [[0.1, 0.1]], '2 or more'),
        ([1e-8, 1e-7], [0.1, 0.0], 'loss'),
        ([1e-8, 1e-7], [0.1, -0.1], 'loss'),
        ([1e-8, 1e-7], [np.nan, 0.1], 'loss'),
        ([1e-8, 1e-7], [0.1, np.inf], 'loss'),
        ([0.0, 1e-7], [0.1, 0.1], 'frequency'),
        ([-1e-8, 1e-7], [0.1, 0.1], 'frequency'),
        ([1e-8, np.inf], [0.1, 0.1], 'frequency'),
        ([1e-7, 1e-8], [0.1, 0.1], 'increase'),
        ([1e-8, 1e-8], [0.1, 0.1], 'increase'),
        (['a', 'b'], [0.1, 0.1], 'could not convert'),
    ],
)
def test_response_rejects_samples_that_are_not_a_loss(sigma, loss, message):
    """A table from too few, unordered, non-finite or non-positive samples stops with a message."""
    with pytest.raises(ValueError, match=message):
        ResponseTable(sigma, loss)
    # The neighbouring valid input passes, so the check is not a blanket refusal
    assert ResponseTable([1e-8, 1e-7], [0.1, 0.1])(1e-8) == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# Range and trust of the samples
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
@pytest.mark.parametrize('visc,shear', [(1e21, 8e10), (1e18, 6e10), (1e15, 4e10)])
def test_samples_start_far_below_the_first_loss_maximum(visc, shear):
    """The lowest frequency lies in the viscous limit, a factor 100 below the maximum."""
    lowest, unsafe = lowest_frequencies(
        np.full(5, visc), np.full(5, shear), 5e5, MASS, RADIUS, 1.0
    )
    fine = np.geomspace(1e-16, 1e-2, 20000)
    peak = fine[np.argmax(maxwell_loss(fine, visc, shear))]
    assert lowest == pytest.approx(0.01 * peak, rel=2e-3, abs=0)
    # The loss is proportional to the frequency there
    slope = maxwell_loss(2 * lowest, visc, shear) / maxwell_loss(lowest, visc, shear)
    assert slope == pytest.approx(2, rel=1e-3)
    assert unsafe == pytest.approx(1e8 / visc, rel=1e-6, abs=0)


@pytest.mark.physics_invariant
def test_samples_of_a_layered_planet_follow_the_stiffest_and_the_softest_layer():
    """The stiffest solid layer sets the range and the softest one the numerical limits; a
    liquid layer and a layer without rigidity count for neither."""
    visc = np.array([1e21, 1e18, 1e2, 1e20])
    shear = np.array([8e10, 8e10, 1e9, 0.0])
    stiff, _ = lowest_frequencies(visc[:1], shear[:1], 5e5, MASS, RADIUS, 1e-3)
    lowest, unsafe = lowest_frequencies(visc, shear, 5e5, MASS, RADIUS, 1e-3)
    assert lowest == pytest.approx(stiff, rel=1e-6, abs=0)
    assert unsafe == pytest.approx(1e-10, rel=1e-6, abs=0)
    # Without a solid layer the range starts at 1e-4 of the orbital frequency
    assert lowest_frequencies(visc[2:3], shear[2:3], 5e5, MASS, RADIUS, 1e-5) == (1e-9, 0.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'noise,first',
    [([], 0), ([0.0, -0.0, 0.0], 3), ([np.nan, 0.3, 0.2], 3), ([0.0, 1e-9], 2)],
    ids=['clean', 'zero', 'falls', 'jumps_up'],
)
def test_noise_of_the_layer_solver_is_dropped(noise, first):
    """Noise at the lowest frequencies is dropped: zeros, numbers that are not finite, and a
    loss that changes faster than the frequency, down or up. The good samples stay."""
    sigma = np.geomspace(1e-14, 1e-6, 33)
    loss = maxwell_loss(sigma, 1e21, 8e10)
    loss[: len(noise)] = noise
    assert first_trusted_sample(sigma, loss, unsafe=100.0) == first
    # From the unsafe frequency on, a sample only needs a positive loss
    positive = 3 if noise == [0.0, -0.0, 0.0] else min(len(noise), 1)
    assert first_trusted_sample(sigma, loss, unsafe=0.0) == positive


@pytest.mark.physics_invariant
def test_round_off_in_a_flat_power_is_not_noise():
    """Far above its relaxation frequency a Maxwell layer loses the same power at each
    frequency, so only round-off separates the samples; a rise of 2 % is noise."""
    sigma = np.geomspace(1e-9, 1e-5, 17)
    loss = 1e-12 / sigma
    assert np.any(np.diff(sigma * loss) < 0)
    assert first_trusted_sample(sigma, loss, unsafe=1e-4) == 0
    loss[3] *= 1.02
    assert first_trusted_sample(sigma, loss, unsafe=1e-4) == 4


@pytest.mark.physics_invariant
def test_noise_of_real_layer_spectra_is_dropped():
    """The rule keeps no noise of 6 spectra of the Obliqua layer solver, wherever the samples
    start, and it loses less than half a decade of good samples."""
    with (DATA / 'layer_solver_noise.csv').open() as file:
        rows = list(csv.DictReader(line for line in file if not line.startswith('#')))
    spectra = {}
    for row in rows:
        spectra.setdefault((row['case'], float(row['noise_ends'])), []).append(
            (float(row['sigma']), float(row['loss']))
        )
    assert len(spectra) == 6
    for (case, noise_ends), samples in spectra.items():
        for offset in (0, 1):  # PROTEUS takes 4 samples per decade, the file has 8
            sigma, loss = np.transpose(samples)[:, offset::2]
            noisy = np.sum(sigma < noise_ends)
            assert noisy >= 3, case
            for start in range(noisy):
                first = start + first_trusted_sample(sigma[start:], loss[start:], unsafe=100.0)
                assert noise_ends <= sigma[first] < 3.2 * noise_ends, (case, offset, start)


def layered(sigma):
    """A Maxwell mantle of 1e21 Pa s and a resonance of 10 % width at 5e-6 rad/s."""
    peak = 0.2 / (1 + ((sigma - 5e-6) / 5e-7) ** 2)
    return maxwell_loss(sigma, 1e21, 8e10) + peak


@pytest.mark.physics_invariant
@pytest.mark.parametrize('visc', [1e21, 1e13, 1e6], ids=['cold', 'warm_layer', 'soft_layer'])
def test_resonance_does_not_remove_the_mantle(patch_spectrum, visc):
    """The power falls above a resonance, which no relaxing body does. The clean samples below
    show that it is real, also when a soft solid layer makes the whole band unsafe."""
    patch_spectrum(layered)
    interior = SimpleNamespace(visc=np.array([1e21, visc]), shear=np.full(2, 8e10))
    table = planet_response(planet_row(1.7, 0.1), {}, interior, orbit_config(), MODES)
    peak = 8e10 / 1e21 / (1 + rigidity_ratio(8e10))
    assert table.sigma[0] < 0.02 * peak
    assert table(peak) == pytest.approx(maxwell_loss(peak, 1e21, 8e10), rel=0.05)
    assert table.loss.max() > 5 * maxwell_loss(5e-6, 1e21, 8e10)


@pytest.mark.physics_invariant
def test_only_a_layer_solver_has_noise_to_drop(patch_spectrum):
    """A loss that falls with frequency below 1e-9 rad/s is noise of a layer solver, unless its
    rigidity is above 1e8 Pa there. The analytic modules of Obliqua have no noise."""

    def noisy(sigma):
        loss = maxwell_loss(sigma, 1e21, 8e10)
        return np.where(sigma < 1e-9, 0.5 * (1e-9 / sigma) ** 2, loss)

    patch_spectrum(noisy)
    config, lowest = orbit_config(), {}
    for case in (('none', 1e13), ('solid0d', 1e13), ('solid1d', 1e21), ('solid1d', 1e13)):
        config.orbit.obliqua.module_solid, visc = case
        interior = SimpleNamespace(visc=np.array([1e21, visc]), shear=np.full(2, 8e10))
        table = planet_response(planet_row(1.7, 0.1), {}, interior, config, MODES)
        lowest[case] = table.sigma[0]
    assert lowest['none', 1e13] < 1e-12
    assert lowest['solid0d', 1e13] < 1e-12
    assert lowest['solid1d', 1e21] < 1e-12
    assert 1e-9 <= lowest['solid1d', 1e13] < 2e-9


def test_planet_response_covers_the_modes_and_reports_an_unusable_spectrum(
    patch_spectrum, caplog
):
    """The table spans twice the highest mode frequency. Without 2 usable samples it is None,
    and a warning gives the reason."""
    calls = patch_spectrum(lambda sigma: maxwell_loss(sigma, 1e21, 8e10))
    interior = SimpleNamespace(visc=np.full(4, 1e21), shear=np.full(4, 8e10))
    row = planet_row(1.7, 0.1)
    table = planet_response(row, {}, interior, orbit_config(), MODES)
    _, lowest, highest, samples = calls[0]
    # The fastest mode is (2, 2, 16): |2 * 1.7 - 16| = 12.6 orbital frequencies
    assert highest == pytest.approx(2 * 12.6 * MOTION, rel=1e-12)
    assert samples - 1 == pytest.approx(4 * np.log10(highest / lowest), abs=1)
    assert table(1e-9) == pytest.approx(maxwell_loss(1e-9, 1e21, 8e10), rel=0.03)
    assert 'Love numbers' not in caplog.text
    patch_spectrum(lambda sigma: -maxwell_loss(sigma, 1e21, 8e10))
    with caplog.at_level('WARNING'):
        assert planet_response(row, {}, interior, orbit_config(), MODES) is None
    assert '0 samples of the tidal loss' in caplog.text
    assert 'keeps the Love numbers' in caplog.text


@pytest.mark.physics_invariant
@pytest.mark.parametrize('visc,first', [(1e15, 1e-7), (1e10, None)], ids=['stiff', 'soft'])
def test_failure_of_the_layer_solver_does_not_stop_the_run(
    patch_spectrum, monkeypatch, caplog, tmp_path, visc, first
):
    """solid1d fails where viscosity times frequency of a mush is below 1e4 Pa. The samples then
    start at 1e8 Pa; without a frequency above that, the step keeps the Love numbers."""
    dirs = {'output': str(tmp_path)}
    UpdateStatusfile(dirs, 1)

    def loss(sigma):
        if sigma[0] * visc < 1e4:
            UpdateStatusfile(dirs, 26)
            raise RuntimeError('Encountered problem when running Obliqua module')
        return maxwell_loss(sigma, 1e21, 8e10)

    calls, config = patch_spectrum(loss), orbit_config()
    config.orbit.obliqua.module_solid = 'solid1d'
    interior = SimpleNamespace(visc=np.array([1e21, visc]), shear=np.full(2, 8e10))
    with caplog.at_level('WARNING'):
        table = planet_response(planet_row(1.7, 0.1), dirs, interior, config, MODES)
    assert ReadStatus(tmp_path) == 1
    assert calls[0][1] * visc < 1e4
    assert 'Obliqua cannot sample' in caplog.text
    if first is None:
        assert table is None
        assert 'keeps the Love numbers' in caplog.text
    else:
        assert table.sigma[0] == pytest.approx(first, rel=1e-9)
        assert table(1e-6) == pytest.approx(maxwell_loss(1e-6, 1e21, 8e10), rel=0.03)
    # A failure from a stop signal ends the run
    with monkeypatch.context() as stopped, pytest.raises(SystemExit):
        stopped.setattr(julia_env, 'STOP_SIGNAL', 15)
        planet_response(planet_row(1.7, 0.1), dirs, interior, config, MODES)
    assert ReadStatus(tmp_path) == 25
    # The analytic modules have no such limit, so their failure is an error
    config.orbit.obliqua.module_solid = 'solid0d'
    with pytest.raises(RuntimeError, match='Obliqua'):
        planet_response(planet_row(1.7, 0.1), dirs, interior, config, MODES)
    assert ReadStatus(tmp_path) == 26


@pytest.mark.physics_invariant
@pytest.mark.parametrize('spin', [1.0, 1.00001])
def test_planet_response_of_a_layered_planet_near_synchronism(patch_spectrum, spin):
    """A stiff and a soft layer give 2 maxima of the loss, and the table holds both. A circular
    orbit has only the modes (2, 0, 0) and (2, 2, 2), which are both static at synchronism."""

    def loss(sigma):
        return 0.5 * (maxwell_loss(sigma, 1e21, 8e10) + maxwell_loss(sigma, 1e16, 8e10))

    patch_spectrum(loss)
    interior = SimpleNamespace(visc=np.array([1e21, 1e16]), shear=np.full(2, 8e10))
    circular = np.array([(2, 0, 0), (2, 2, 2)])
    table = planet_response(planet_row(spin, 0.0), {}, interior, orbit_config(), circular)
    for visc in (1e21, 1e16):
        peak = 8e10 / visc / (1 + rigidity_ratio(8e10))
        assert table(peak) == pytest.approx(loss(peak), rel=0.05)
    # The spin can leave the resonance by an orbital frequency within the step
    assert table.sigma[-1] >= 2 * MOTION * (1 - 1e-12)


# ---------------------------------------------------------------------------
# The rule for a repeated step
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'spins,expected',
    [
        ([1.0, 1.0, 1.0], False),
        ([1.0, 1.0 + 1e-13], False),
        ([1.0, 1.0 + 1e-11], True),
        ([1.0, 1.3], True),
        ([1.0 + 1e-9, 1.0 + 1e-9], True),
        ([1.0 + 4.9e-4 / 2], True),
        ([1.0 + 5.1e-4 / 2], False),
        ([1.7, 1.7 + 0.0039], False),
        ([1.7, 1.7 + 0.0041], True),
        ([1.7, 1.7 - 0.0039], False),
        ([1.7, 1.5, 1.7], True),
    ],
    ids=[
        'locked',
        'locked_to_roundoff',
        'leaves_the_lock',
        'jumps_out_of_the_lock',
        'inside_the_smoothed_core',
        'just_inside_5_widths',
        'just_outside_5_widths',
        'shift_below_2_percent',
        'shift_above_2_percent',
        'shift_down_below_2_percent',
        'goes_out_and_comes_back',
    ],
)
def test_kept_love_numbers_are_outdated_near_a_resonance(spins, expected):
    """The rule at its limits. At a spin of 1.7 the slowest mode is (2, 2, 3) with 0.4
    orbital frequencies, so 2 % is a spin change of 0.004."""
    spins = np.array(spins) * MOTION
    motion = np.full(spins.shape, MOTION)
    assert response_outdated(spins, motion, MODES) is expected
    # The rule depends on frequency ratios only, above the absolute width of 1e-12 rad/s
    assert response_outdated(3 * spins, 3 * motion, MODES) is expected


@pytest.mark.physics_invariant
def test_kept_love_numbers_are_outdated_when_the_orbit_moves():
    """An orbital frequency that changes by more than 2 % moves the modes of order 0 too; modes
    that the orbit does not use have no effect."""
    spins = np.full(2, 2.25 * MOTION)
    order_0 = np.array([(2, 0, k) for k in range(5)])
    assert not response_outdated(spins, MOTION * np.array([1, 1.019]), order_0)
    assert response_outdated(spins, MOTION * np.array([1, 1.021]), order_0)
    diurnal = np.array([(2, 1, 2), (2, 1, 3)])
    assert not response_outdated(MOTION * np.array([2.25, 1.0]), np.full(2, MOTION), diurnal)


@pytest.mark.physics_invariant
@settings(max_examples=60, deadline=None)
@given(spin=st.floats(0.05, 6), shift=st.floats(-0.5, 0.5), motion=st.floats(1e-10, 1e-3))
@example(spin=1.5001, shift=-0.0001, motion=1e-5)
@example(spin=1.5, shift=0.0001, motion=1e-5)
@example(spin=2.0, shift=0.0, motion=1e-5)
def test_rule_agrees_with_the_forcing_frequencies(spin, shift, motion):
    """For any 2 states the rule matches a direct count over the modes."""
    path = np.array([spin, spin + shift]) * motion
    zero, width = 1e-12 * motion, 5 * max(1e-12, 1e-4 * motion)
    expected = False
    for _, order, harmonic in MODES:
        start, end = order * path - harmonic * motion
        expected |= zero < abs(start) < width or zero < abs(end) < width
        if abs(start) <= zero:
            expected |= abs(end) > zero
        else:
            expected |= abs(end - start) > 0.02 * abs(start)
    assert response_outdated(path, np.full(2, motion), MODES) is bool(expected)
    # A path that comes back to its start is judged by the point far from it
    there_and_back = path[[0, 1, 0]]
    assert response_outdated(there_and_back, np.full(3, motion), MODES) is bool(expected)


# ---------------------------------------------------------------------------
# Steps of sp1d
# ---------------------------------------------------------------------------


def cold(sigma):
    """Loss of a cold Andrade mantle, with its maximum at 1e-6 of the orbital frequency."""
    return andrade_loss(sigma, 1e21, 8e10)


def ocean(sigma):
    """Loss of a body with a constant time lag of 1000 s."""
    return 1e3 * sigma


def test_incomplete_step_does_not_count(monkeypatch):
    """The steps of this file must end at the requested time."""
    with pytest.raises(AssertionError, match='incomplete'):
        evolve(monkeypatch, cold, 1.5, 0.01, 100.0, 1, max_substeps=1)
    assert evolve(monkeypatch, cold, 1.5, 0.01, 100.0, 1)[1] == 1


@pytest.mark.physics_invariant
def test_circular_lock_stays_exact_without_a_repeat(monkeypatch):
    """At zero eccentricity a synchronous planet feels no torque: the spin does not change by
    a single bit and no step needs the response."""
    spins, repeats = evolve(monkeypatch, cold, 1.0, 0.0, 1e4, 5)
    assert repeats == 0
    np.testing.assert_array_equal(spins, np.full(5, spins[0]))
    # With an eccentric orbit the same planet leaves exact synchronism, so it does need it
    _, repeats = evolve(monkeypatch, cold, 1.0, 0.1, 1e4, 1)
    assert repeats == 1


@pytest.mark.physics_invariant
@pytest.mark.parametrize('escaped', [0.0, 1e-5])
def test_circular_lock_holds_under_an_atmosphere(monkeypatch, escaped):
    """The orbital period includes the mass of the atmosphere, here 10 % of the planet, and the
    tide uses the mass of the interior. The synchronous planet still stays synchronous, also
    when a part of the atmosphere escaped after the period was set."""
    response = Mock(return_value=sampled(cold))
    monkeypatch.setattr(orbit_mod, 'planet_response', response)
    monkeypatch.setattr('proteus.orbit.common.get_C_planet', lambda *_: None)
    period = 2 * np.pi / np.sqrt(const_G * (MSTAR + 1.1 * MASS) / SMA**3)
    row = planet_row(1.0, 0.0, orbital_period=period, axial_period=period)
    row['M_planet'] = (1.1 - escaped) * MASS
    orbit_mod.evolve_orbit_star(
        row, orbit_config(), {}, kept_modes(cold), SimpleNamespace(impact_reset=False, dt=1e4)
    )
    response.assert_not_called()
    assert row['axial_period'] == pytest.approx(period, rel=1e-15)


@pytest.mark.physics_invariant
def test_circular_lock_returns_after_the_mantle_contracts(monkeypatch):
    """A change of the moment of inertia turns the planet out of synchronism, and the tide at
    the present rotation brings it back. The kept response is 0 there, so it cannot."""
    changed = dict(inertia=INERTIA * (1 - 1e-4))
    spins, repeats = evolve(monkeypatch, cold, 1.0, 0.0, 1e3, 3, **changed)
    # The changing inertia holds the spin 3e-12 away from 1; the second step removes this
    assert repeats == 2
    np.testing.assert_allclose(spins, 1.0, rtol=1e-11)
    np.testing.assert_allclose(spins[1:], 1.0, rtol=1e-14)
    spins, _ = evolve(monkeypatch, cold, 1.0, 0.0, 1e3, 1, follow=False, **changed)
    assert spins[-1] == pytest.approx(1 + 1e-4, rel=1e-6)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['obliqua', 'lovepy'])
def test_step_far_from_a_resonance_keeps_the_love_numbers(monkeypatch, module):
    """A step that changes no frequency by 2 % does not ask for the response. Its numbers are
    those of a constant loss per mode, here from an independent run of that solver."""
    response = Mock(return_value=None)
    monkeypatch.setattr(orbit_mod, 'planet_response', response)
    monkeypatch.setattr('proteus.orbit.common.get_C_planet', lambda *_: None)
    row, tides, config = planet_row(1.7, 0.1), kept_modes(cold, 1.7), orbit_config()
    config.orbit.module = module
    orbit_mod.evolve_orbit_star(
        row, config, {}, tides, SimpleNamespace(impact_reset=False, dt=4.0)
    )
    response.assert_not_called()
    assert 2 * np.pi / row['axial_period'] / MOTION == pytest.approx(
        1.6992485302008398, rel=1e-11
    )
    assert row['eccentricity'] - 0.1 == pytest.approx(3.234487e-11, rel=1e-4, abs=0)
    assert row['semimajorax'] / SMA - 1 == pytest.approx(1.282592e-10, rel=1e-4, abs=0)
    assert tides.dt_yr == pytest.approx(0.15575727179886253, rel=1e-9)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'factor,spin,ecc',
    [(1 + 1e-8, 1.0, 0.0), (0.99998, 1.0, 0.0), (0.9, 1.0001, 0.1), (0.5, 2.829, 0.0)],
)
def test_step_after_an_impact_follows_the_new_orbit(
    monkeypatch, patch_spectrum, factor, spin, ecc
):
    """An impact moves the planet to another orbit and leaves the period of the old one in the
    row. The repeated step is that of a row with the new period, with the response sampled at
    the frequencies of the new orbit. On a circular orbit the planet becomes synchronous."""
    calls = patch_spectrum(cold)
    monkeypatch.setattr('proteus.orbit.common.get_C_planet', lambda *_: None)
    interior = SimpleNamespace(
        impact_reset=False, dt=1e3, visc=np.full(3, 1e21), shear=np.full(3, 8e10)
    )
    rows = []
    for period in (1.0, factor**1.5):
        rows.append(planet_row(spin, ecc, semimajorax=factor * SMA))
        rows[-1]['orbital_period'] *= period
        orbit_mod.evolve_orbit_star(rows[-1], orbit_config(), {}, kept_modes(cold), interior)
    assert len(calls) == 2
    np.testing.assert_allclose(calls[0], calls[1], rtol=1e-9)
    assert rows[0]['axial_period'] == pytest.approx(rows[1]['axial_period'], rel=1e-9)
    if ecc:
        assert 2 * np.pi / rows[0]['axial_period'] > (spin + 1e-6) * MOTION
    else:
        assert spin_ratio(rows[0]) == pytest.approx(1, abs=1e-12)


@pytest.mark.physics_invariant
def test_repeated_step_keeps_the_orders_of_the_tidal_call():
    """A configuration can select 1 order of the tide. Order 0 gives no torque on the spin, and
    order 2 alone changes the eccentricity less than both orders do."""

    def change(*orders):
        """Change of the spin ratio and of the eccentricity."""
        row, tides = planet_row(1.3, 0.1), kept_modes(ocean, 1.3)
        entry = tides.get('planet', 'star')
        chosen = np.isin(entry.nmk[:, 1], orders)
        entry.nmk, entry.LNk = entry.nmk[chosen], entry.LNk[chosen]
        orbit_mod.sp1d(row, tides, 100.0, orbit_config(), sampled(ocean), MOTION**2 * SMA**3)
        return np.array([spin_ratio(row) - 1.3, row['eccentricity'] - 0.1])

    order_0, order_2, both = change(0), change(2), change(0, 2)
    assert abs(order_0[0]) < 1e-9
    assert order_2[0] < -0.01
    assert order_0[1] < 0
    np.testing.assert_allclose(order_0 + order_2, both, rtol=1e-3)


@pytest.mark.physics_invariant
def test_repeated_step_keeps_the_harmonics_of_the_tidal_call():
    """The mode (2, 2, 3) holds the spin at 3:2. A tidal call without this mode gives no torque
    there, and the planet passes."""
    ends = []
    for omitted in ([], [3]):
        row, tides = planet_row(1.5005, 0.1), kept_modes()
        entry = tides.get('planet', 'star')
        chosen = ~np.isin(entry.nmk[:, 2], omitted)
        entry.nmk, entry.LNk = entry.nmk[chosen], entry.LNk[chosen]
        orbit_mod.sp1d(row, tides, 100.0, orbit_config(), sampled(cold), MOTION**2 * SMA**3)
        ends.append(spin_ratio(row))
    assert ends[0] == pytest.approx(1.5, abs=1e-6)
    assert ends[1] < 1.4999


@pytest.mark.parametrize(
    'config,used',
    [((1e-6, 1e-9), (1e-8, 1e-13)), ((1e-11, 1e-15), (1e-11, 1e-15))],
    ids=['default', 'stricter'],
)
def test_repeated_step_takes_the_stricter_tolerances(monkeypatch, config, used):
    """A step with the response needs tight tolerances, and the configuration can only make them
    tighter; a step with the kept Love numbers takes the configured ones."""
    solve = Mock(side_effect=orbit_mod.solve_ivp)
    monkeypatch.setattr(orbit_mod, 'solve_ivp', solve)
    solver = orbit_config(rtol=config[0], atol=config[1])
    for response, expected in ((sampled(ocean), used), (None, config)):
        row, tides = planet_row(1.3, 0.1), kept_modes(ocean, 1.3)
        orbit_mod.sp1d(row, tides, 0.1, solver, response, MOTION**2 * SMA**3)
        assert solve.call_args[1]['rtol'] == expected[0]
        assert solve.call_args[1]['atol'] == expected[1]


@pytest.mark.parametrize('method', ['Radau', 'BDF', 'LSODA', 'RK45'])
def test_repeated_step_takes_an_implicit_method(monkeypatch, method):
    """A step with the response takes the configured method when it is implicit, else Radau; a
    step with the kept Love numbers takes the configured one. The planet spins down in both."""
    solve = Mock(side_effect=orbit_mod.solve_ivp)
    monkeypatch.setattr(orbit_mod, 'solve_ivp', solve)
    implicit = 'Radau' if method == 'RK45' else method
    for response, expected in ((sampled(ocean), implicit), (None, method)):
        row, tides = planet_row(1.3, 0.1), kept_modes(ocean, 1.3)
        solver = orbit_config(method=method)
        orbit_mod.sp1d(row, tides, 0.1, solver, response, MOTION**2 * SMA**3)
        assert solve.call_args[1]['method'] == expected
        assert spin_ratio(row) < 1.3


def test_absolute_tolerance_resolves_the_lowest_sample(monkeypatch):
    """The loss of a very stiff body has its maximum below the usual tolerance of 1e-13."""
    solve = Mock(side_effect=orbit_mod.solve_ivp)
    monkeypatch.setattr(orbit_mod, 'solve_ivp', solve)
    used = []
    for lowest in (1e-20, 1e-15):
        row, table = planet_row(1.3, 0.1), sampled(ocean, lowest)
        orbit_mod.sp1d(row, kept_modes(), 0.1, orbit_config(), table, MOTION**2 * SMA**3)
        used.append(solve.call_args[1]['atol'])
    assert used[0] == pytest.approx(1e-20 / (1.3 * MOTION), rel=1e-9, abs=0)
    assert used[1] == pytest.approx(1e-13, rel=1e-12, abs=0)


def test_first_run_of_a_repeated_step_leaves_no_trace(monkeypatch):
    """The repeated step starts from the state and the solver step size before the first run,
    and the row holds only the repeated step."""
    starts = []
    advance = orbit_mod._advance_sp1d

    def record(row, config, dirs, tides, interior, *response, **options):
        starts.append((dict(row), tides.dt_yr, bool(response)))
        return advance(row, config, dirs, tides, interior, *response, **options)

    monkeypatch.setattr(orbit_mod, '_advance_sp1d', record)
    monkeypatch.setattr(orbit_mod, 'planet_response', lambda *_: sampled(ocean))
    monkeypatch.setattr('proteus.orbit.common.get_C_planet', lambda *_: None)
    row, tides = planet_row(1.3, 0.1), kept_modes(ocean, 1.3)
    tides.dt_yr = 0.25
    interior = SimpleNamespace(impact_reset=False, dt=300.0)
    orbit_mod.evolve_orbit_star(row, orbit_config(), {}, tides, interior)
    assert [response for *_, response in starts] == [False, True]
    assert starts[0][:2] == starts[1][:2]
    assert starts[1][1] == pytest.approx(0.25, rel=1e-15)
    direct, tides_direct = planet_row(1.3, 0.1), kept_modes(ocean, 1.3)
    tides_direct.dt_yr = 0.25
    advance(
        direct, orbit_config(), {}, tides_direct, interior, sampled(ocean), MOTION**2 * SMA**3
    )
    assert row == direct
    assert tides.dt_yr == tides_direct.dt_yr


@pytest.mark.physics_invariant
def test_step_keeps_the_love_numbers_when_the_response_is_unusable(monkeypatch):
    """Without a usable response a repeated step gives the numbers of the kept Love numbers."""
    spins, repeats = evolve(monkeypatch, ocean, 1.3, 0.1, 300.0, 1, follow=False)
    row, tides = planet_row(1.3, 0.1), kept_modes(ocean, 1.3)
    orbit_mod._advance_sp1d(
        row, orbit_config(), {}, tides, SimpleNamespace(impact_reset=False, dt=300.0)
    )
    assert repeats == 1
    assert spins[0] == spin_ratio(row)


@pytest.mark.physics_invariant
def test_step_with_a_missing_love_number_keeps_the_orbit(monkeypatch):
    """A Love number that is not a number far from a resonance leaves the orbit unchanged, as
    the solver rejects every rate; the response is not asked for."""
    response = Mock(return_value=None)
    monkeypatch.setattr(orbit_mod, 'planet_response', response)
    monkeypatch.setattr('proteus.orbit.common.get_C_planet', lambda *_: None)
    row, tides = planet_row(1.7, 0.1), kept_modes(cold, 1.7)
    tides.get('planet', 'star').LNk[10] = complex(np.nan, np.nan)
    before = dict(row)
    orbit_mod.evolve_orbit_star(
        row, orbit_config(), {}, tides, SimpleNamespace(impact_reset=False, dt=10.0)
    )
    assert row == before
    response.assert_not_called()


@pytest.mark.physics_invariant
@pytest.mark.parametrize('tolerance', [1e-6, 1e-8, 1e-10])
def test_narrow_resonance_holds_the_spin(monkeypatch, tolerance):
    """A maximum of the loss at 3e-8 of the orbital frequency still holds the spin at 3:2, for
    any solver tolerance: a substep that jumps over it is repeated with a shorter one."""
    peak = 3e-8 * MOTION
    visc = 8e10 / (peak * (1 + rigidity_ratio(8e10)))
    table = sampled(lambda sigma: maxwell_loss(sigma, visc, 8e10), 1e-3 * peak)
    ratio = rigidity_ratio(8e10)
    assert table(peak) == pytest.approx(0.75 * ratio / (1 + ratio), rel=0.02)
    solve = orbit_mod.solve_ivp

    def loose(*args, **options):
        return solve(*args, **(options | {'rtol': tolerance}))

    monkeypatch.setattr(orbit_mod, 'solve_ivp', loose)
    monkeypatch.setattr('proteus.orbit.common.get_C_planet', lambda *_: None)
    row = planet_row(1.5005, 0.1)
    rate = abs(
        orbit_mod._sp1d_rates(
            (1.5005 * MOTION, SMA, 0.1), rate_parameters(), present_loss(table)
        )[0][0]
    )
    crossing = 0.0005 * MOTION / rate / secs_per_year
    orbit_mod._advance_sp1d(
        row,
        orbit_config(),
        {},
        kept_modes(),
        SimpleNamespace(impact_reset=False, dt=1.1 * crossing),
        table,
        MOTION**2 * SMA**3,
    )
    assert spin_ratio(row) == pytest.approx(1.5, abs=1e-7)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'visc,method', [(1e25, 'LSODA'), (1e25, 'Radau'), (1e25, 'RK45'), (1e30, 'Radau')]
)
def test_spin_stays_in_a_resonance_that_holds_it(monkeypatch, visc, method):
    """A very cold planet starts exactly at 3:2. The torque of the other modes pulls on it, and
    the maximum of the loss, at 1e-10 or 1e-15 of the orbital frequency, is larger. A solver
    step that leaves zero and jumps over the maximum on one side is repeated with a shorter
    one, and the step is completed with an explicit method in the configuration too."""

    def loss(sigma):
        return andrade_loss(sigma, visc, 8e10)

    spins, repeats = evolve(monkeypatch, loss, 1.5, 0.01, 100.0, 1, lowest=1e-21, method=method)
    assert repeats == 1
    assert spins[0] == pytest.approx(1.5, abs=1e-8)


@pytest.mark.physics_invariant
def test_resonance_holds_a_planet_whose_moment_of_inertia_grows(monkeypatch):
    """The moment of inertia grows by 0.1 % within one substep. Without a tide the spin falls
    from 3:2 to 1.4985; the resonance is far narrower than that and holds the planet."""
    grown = INERTIA * 1.001
    ends = []
    for years in (100.0, 0.1):
        spins, repeats = evolve(
            monkeypatch, cold, 1.50001, 0.1, years, 1, inertia=grown, dt_0=years
        )
        assert repeats == 1
        ends.append(spins[0])
    assert ends[0] == pytest.approx(1.5, abs=1e-6)
    # A growth 1000 times faster is stronger than the tide
    assert ends[1] == pytest.approx(1.50001 / 1.001, abs=1e-4)


@pytest.mark.physics_invariant
def test_angular_momentum_is_continuous_over_a_repeated_step(monkeypatch):
    """The orbital frequency of a planet includes its atmosphere, here 10 % of its mass. The
    recorded angular momentum does not change when a repeated step follows a kept one."""
    monkeypatch.setattr(orbit_mod, 'planet_response', lambda *_: sampled(ocean))
    monkeypatch.setattr('proteus.orbit.common.get_C_planet', lambda *_: None)
    row = planet_row(1.3, 0.1, M_planet=1.1 * MASS)
    tides, recorded = kept_modes(ocean, 1.3), []
    motion = np.sqrt(const_G * (MSTAR + 1.1 * MASS) / SMA**3)
    for years in (0.01, 300.0, 0.01):
        row['orbital_period'] = 2 * np.pi / motion * (row['semimajorax'] / SMA) ** 1.5
        orbit_mod.evolve_orbit_star(
            row, orbit_config(), {}, tides, SimpleNamespace(impact_reset=False, dt=years)
        )
        recorded.append(row['plan_star_am'])
    np.testing.assert_allclose(recorded, recorded[0], rtol=1e-12)
    assert spin_ratio(row) < 1.26


@pytest.mark.physics_invariant
def test_solver_step_over_a_resonance_is_refused(monkeypatch):
    """A solver result that jumped over a resonance raises the error that makes the substep
    controller take a shorter step, and leaves the row unchanged."""
    monkeypatch.setattr(orbit_mod, '_missed_resonance', lambda *_: True)
    row = planet_row(1.7, 0.1)
    before = dict(row)
    with pytest.raises(FloatingPointError, match='resonance'):
        orbit_mod.sp1d(
            row, kept_modes(), 1.0, orbit_config(), sampled(cold), MOTION**2 * SMA**3
        )
    assert row == before


def missed(states, loss, samples, inertia=(1.0, 1.0), sigma=None, **changes):
    """Call ``_missed_resonance`` for 2 points of spin, semi-major axis and eccentricity."""
    states, parameters = np.transpose(states), rate_parameters(**changes)
    if sigma is None:
        motion = np.sqrt(const_G * (MASS + MSTAR) / states[1] ** 3)
        sigma = 2 * states[0] - HARMONICS[:, None] * motion
    return orbit_mod._missed_resonance(
        sigma, states, np.array(inertia), parameters, present_loss(loss), np.array(samples)
    )


@pytest.mark.physics_invariant
def test_spin_that_jumps_over_a_resonance_is_found():
    """A path across a resonance that holds the spin is refused; the same path across one that
    is too weak passes, and so does a path that stays on one side."""
    table = sampled(cold)

    def cross(ecc, *spins):
        return missed([(s * MOTION, SMA, ecc) for s in spins], table, table.sigma)

    assert cross(0.1, 1.51, 1.49)
    assert not cross(0.01, 1.51, 1.49)
    assert not cross(0.1, 1.52, 1.51)
    # A constant time lag has no resonance. Its spin without a torque, 1 + 6 e^2 orbital
    # frequencies, falls with the eccentricity from above to below the sample at 1.0597
    lag, sample = sampled(ocean), [2 * 0.0597 * MOTION]
    before, after = (1.0598 * MOTION, SMA, 0.1), (1.0596 * MOTION, SMA, 0.0995)
    assert not missed([before, after], lag, sample)
    assert missed([before, (*after[:2], 0.1)], lag, sample)
    # Free at the first point and held only at the second one
    assert not missed([(*before[:2], 0.0995), (*after[:2], 0.1)], lag, sample)
    # With a large moment of inertia the spin stays and the orbit widens, so the slower mean
    # motion raises the frequency of the mode (2, 2, 3) over the sample
    before, after = ((1.51 * MOTION, sma, 0.1) for sma in (SMA, 1.0023 * SMA))
    heavy, sample = 1e12 * INERTIA, [0.025 * MOTION]
    assert not missed([before, after], lag, sample, C_p=heavy)
    assert missed([after, before], lag, sample, C_p=heavy)


@pytest.mark.physics_invariant
def test_jump_over_a_resonance_below_the_precision_of_the_spin_is_found():
    """The maximum of the loss is at 1e-17 of the orbital frequency, so the spin is the same
    number on both sides. The forcing frequencies of the solver still show the jump."""
    peak = 1e-17 * MOTION
    visc = 8e10 / (peak * (1 + rigidity_ratio(8e10)))
    table = sampled(lambda sigma: maxwell_loss(sigma, visc, 8e10), 0.01 * peak)
    states = [(1.5 * MOTION, SMA, 0.1)] * 2
    sigma = (3 - HARMONICS)[:, None] * MOTION * np.ones(2)
    assert not missed(states, table, table.sigma, sigma=sigma)
    sigma[HARMONICS == 3] = [3 * peak, -3 * peak]
    assert missed(states, table, table.sigma, sigma=sigma)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('drift,jumped', [(2e-4, False), (-2e-4, True)])
def test_drift_over_a_resonance_uses_the_present_moment_of_inertia(drift, jumped):
    """The spin follows a widening orbit while the planet contracts, so the 2 parts of the
    drift of the forcing frequency nearly cancel. A moment of inertia 0.1 % above that at the
    end of the step makes the first part smaller by 0.1 %, which decides the direction."""
    lag, sample, contracted = sampled(ocean), 0.4 * MOTION, 1.001
    state = ((sample + 3 * MOTION) / 2, SMA, 0.2)
    (spin_rate, sma_rate, _), _ = orbit_mod._sp1d_rates(
        state, rate_parameters(), present_loss(lag)
    )
    orbital = 1.5 * 3 * MOTION * sma_rate / SMA
    assert orbital > 0
    spin_up = ((drift - 1) * orbital * contracted / 2 - spin_rate) / state[0]
    path = [((1 + shift) * state[0], *state[1:]) for shift in (-1e-9, 1e-9)]
    args = path, lag, [sample], (contracted, contracted)
    assert missed(*args, spin_up=spin_up) is jumped


@pytest.mark.physics_invariant
def test_orbit_is_scanned_with_little_memory():
    """A planet near an eccentricity of 0.95 has 2,500 harmonics and a stiff step 1,000 points."""
    import tracemalloc

    samples, k = np.geomspace(1e-15, 1e-3, 61), np.arange(-1062, 1433)
    states = np.tile([[1.5 * MOTION], [SMA], [0.4]], 1000)
    sigma = (3.0 - k)[:, None] * MOTION * np.ones(1000)
    parameters = rate_parameters(kmin=k[0], kmax=k[-1])
    traced = tracemalloc.is_tracing()
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        assert not orbit_mod._missed_resonance(
            sigma, states, np.ones(1000), parameters, present_loss(sampled(cold)), samples
        )
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        if not traced:
            tracemalloc.stop()
    assert peak < 5 * sigma.nbytes


@pytest.mark.physics_invariant
@pytest.mark.parametrize('loss', [cold, ocean], ids=['cold_mantle', 'constant_time_lag'])
@pytest.mark.parametrize('spin', [0.7, 1.0, 1.4, 2.6])
def test_step_with_the_response_conserves_angular_momentum(loss, spin):
    """Spin and orbit exchange angular momentum without a loss, and the tide takes energy."""
    row, table, tides = planet_row(spin, 0.2), sampled(loss), kept_modes()
    parameters = rate_parameters()

    def momenta():
        state = (2 * np.pi / row['axial_period'], row['semimajorax'], row['eccentricity'])
        total = orbit_mod._angular_momentum(state, parameters)
        return np.array([INERTIA * state[0], total]), orbit_mod._sp1d_rates(
            state, parameters, present_loss(table)
        )[1]

    before, power = momenta()
    path, (changes, *_) = orbit_mod.sp1d(
        row, tides, 3e3, orbit_config(), table, MOTION**2 * SMA**3
    )
    after, _ = momenta()
    exchanged = after[0] - before[0]
    assert abs(exchanged) > 1e-4 * before[0] or abs(spin - 1) < 1e-9
    assert after[1] == pytest.approx(before[1], rel=1e-13)
    assert abs(changes[0]) < 1e-8
    assert changes[1] < 0
    assert power > 0
    assert path.shape[0] == 2
    assert path[0, -1] == pytest.approx(2 * np.pi / row['axial_period'], rel=1e-15)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('fault', ['spin_rate', 'negative_loss', 'reversed_rates'])
def test_step_stops_when_a_tide_breaks_a_conservation_law(monkeypatch, fault):
    """A spin rate that does not match the orbit, or rates that raise the energy of spin and
    orbit, stop the run and leave the row unchanged; the message names the size of the error."""
    table, rates = sampled(ocean), orbit_mod._sp1d_rates

    def wrong(*args):
        (spin, sma, ecc), power = rates(*args)
        if fault == 'spin_rate':
            return [1.17 * spin, sma, ecc], power
        return [-spin, -sma, -ecc], power if fault == 'reversed_rates' else -power

    monkeypatch.setattr(orbit_mod, '_sp1d_rates', wrong)
    monkeypatch.setattr(orbit_mod, 'planet_response', lambda *_: table)
    monkeypatch.setattr('proteus.orbit.common.get_C_planet', lambda *_: None)
    row = planet_row(2.4, 0.2)
    before = dict(row)
    with pytest.raises(RuntimeError, match='angular momentum') as error:
        orbit_mod.evolve_orbit_star(
            row,
            orbit_config(),
            {},
            kept_modes(ocean, 2.4),
            SimpleNamespace(impact_reset=False, dt=1e4),
        )
    momentum, energy = map(float, re.findall(r'by (\S+)', str(error.value)))
    assert (abs(momentum) if fault == 'spin_rate' else energy) > 1e-4
    assert row == before


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'changes', [(2.1, 0.0), (-2.1, 0.0), (0.0, 3.1), (np.nan, 0.0), (0.0, np.nan)]
)
def test_conservation_check_stops_at_its_limits(changes):
    """An error above its limit, or one that is not a number, stops the run; a smaller error
    and any loss of energy pass."""
    limits = (2.0, 3.0)
    with pytest.raises(RuntimeError, match='must not rise'):
        orbit_mod._check_conserved({}, (None, (changes, limits, 0.0)))
    assert orbit_mod._check_conserved({}, (None, ((-1.9, 2.9), limits, 0.0))) is None
    assert orbit_mod._check_conserved({}, (None, ((0.0, -50.0), limits, 0.0))) is None


@pytest.fixture
def eccentric_planet(monkeypatch):
    """Run a step of a planet of 0.3 Earth radii at 0.2 au with an eccentricity of 0.8, where
    the orbit has 4e7 times the angular momentum of the spin. The spin starts in equilibrium."""
    size, sma, ecc = 0.3, 0.2 * 1.496e11, 0.8
    mass, radius = size**3 * MASS, size * RADIUS
    motion = np.sqrt(const_G * (MSTAR + mass) / sma**3)
    tides = Tides_t()
    entry = tides.add(primary='planet', perturber='star')
    entry.nmk = np.array([(2, 0, k) for k in range(17)] + [(2, 2, k) for k in range(-6, 41)])
    table = sampled(lambda sigma: maxwell_loss(sigma, 1e15, 6e10, mass=mass, radius=radius))
    spin = 10.5145 * motion
    entry.LNk = 1 - 1j * table(entry.nmk[:, 1] * spin - entry.nmk[:, 2] * motion)
    present, steps = orbit_mod._sp1d_present, []

    def record(*args):
        result = present(*args)
        steps.append(result[2])
        return result

    monkeypatch.setattr(orbit_mod, '_sp1d_present', record)
    monkeypatch.setattr(orbit_mod, 'planet_response', lambda *_: table)
    monkeypatch.setattr('proteus.orbit.common.get_C_planet', lambda *_: None)

    def advance(method):
        row = planet_row(1.0, ecc, semimajorax=sma, M_int=mass, M_planet=mass, R_int=radius)
        row |= {'C_int': 0.33 * mass * radius**2, 'orbital_period': 2 * np.pi / motion}
        row['axial_period'] = 2 * np.pi / spin
        tides.dt_yr = 1.1e7
        interior = SimpleNamespace(impact_reset=False, dt=1.1e7)
        orbit_mod.evolve_orbit_star(row, orbit_config(method=method), {}, tides, interior)
        return row, steps

    return advance


@pytest.mark.physics_invariant
def test_solver_error_of_an_eccentric_orbit_does_not_stop_the_run(eccentric_planet):
    """LSODA is less exact than Radau here: its error is more than 10 times the limit for the
    spin alone. The step is right all the same, and the limit holds this error."""
    exact, _ = eccentric_planet('Radau')
    row, steps = eccentric_planet('LSODA')
    (momentum, energy), limits, _ = steps[-1]
    assert abs(momentum) > 1e-3
    assert energy < 0
    assert 1e-4 < limits[0] < 1
    assert row['semimajorax'] < 0.995 * 0.2 * 1.496e11
    for key in ('semimajorax', 'eccentricity', 'axial_period'):
        assert row[key] == pytest.approx(exact[key], rel=1e-8)


@pytest.mark.physics_invariant
def test_wrong_orbit_rate_still_stops_an_eccentric_planet(monkeypatch, eccentric_planet):
    """A change of the semi-major axis that is wrong by 1e-5 breaks the conservation of angular
    momentum by more than the solver error, also where the limit is widest."""

    def wrong(*args):
        rates, power = SP1D_RATES(*args)
        rates[1] *= 1 + 1e-5
        return rates, power

    with monkeypatch.context() as patch, pytest.raises(RuntimeError, match='angular momentum'):
        patch.setattr(orbit_mod, '_sp1d_rates', wrong)
        eccentric_planet('Radau')
    # The same step with the right rate keeps the limit by a factor of 1000
    (momentum, _), limits, _ = eccentric_planet('Radau')[1][-1]
    assert abs(momentum) < 1e-3 * limits[0]


@pytest.mark.physics_invariant
def test_planet_that_turns_backwards_is_followed():
    """A negative spin gives the solver a positive tolerance; the tide slows the spin and the
    check uses the size of the spin."""
    row, table = planet_row(-1.5, 0.1), sampled(ocean)
    config, grav_param = orbit_config(), MOTION**2 * SMA**3
    _, (changes, limits, energy) = orbit_mod.sp1d(
        row, kept_modes(), 3e2, config, table, grav_param
    )
    assert -1.49 < spin_ratio(row) < -0.5
    assert abs(changes[0]) < 1e-8
    assert changes[1] < 0
    assert energy == pytest.approx(changes[1] * INERTIA * (1.5 * MOTION) ** 2, rel=1e-6)
    assert np.all((limits > 1e-4) & (limits < 2e-4))


@pytest.mark.physics_invariant
def test_too_long_trial_substep_does_not_stop_the_run(monkeypatch):
    """A trial substep that changes the eccentricity by more than 30 % can have a large error.
    The step control refuses it because of the change, so its error does not stop the run."""
    present, refused = orbit_mod._sp1d_present, []

    def inexact(*args):
        states, power, changes = present(*args)
        if states[2, -1] < 0.7 * states[2, 0]:
            refused.append(states[2, -1])
            changes = ((1.0, 1.0), *changes[1:])
        return states, power, changes

    star, sma, ecc = 0.1 * MSTAR, 1e9, 0.4
    period = 2 * np.pi / np.sqrt(const_G * (star + MASS) / sma**3)
    row = planet_row(1.0, ecc, M_star=star, semimajorax=sma)
    row |= {'orbital_period': period, 'axial_period': period}
    config = orbit_config(max_rel_da=0.2, max_rel_de=0.2, max_rel_dOmega=0.2)
    monkeypatch.setattr(orbit_mod, '_sp1d_present', inexact)
    monkeypatch.setattr(orbit_mod, 'planet_response', lambda *_: sampled(ocean))
    monkeypatch.setattr('proteus.orbit.common.get_C_planet', lambda *_: None)
    tides = kept_modes(ocean)
    tides.dt_yr = 200.0
    orbit_mod.evolve_orbit_star(
        row, config, {}, tides, SimpleNamespace(impact_reset=False, dt=200.0)
    )
    assert refused
    assert row['eccentricity'] == pytest.approx(refused[0], rel=1e-4)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('size', [0.02, 0.05])
def test_small_planet_on_a_wide_orbit_passes_the_conservation_check(size):
    """The orbit of a body of 100 to 300 km at 1 au has 1e12 times the angular momentum of its
    spin, so the rounding error of the total is larger than the limit of the check."""
    sma, mass, radius = 1.496e11, size**3 * MASS, size * RADIUS
    motion = np.sqrt(const_G * (MSTAR + mass) / sma**3)
    row = planet_row(1.0, 0.1, semimajorax=sma, M_int=mass, M_planet=mass, R_int=radius)
    row |= {'C_int': 0.33 * mass * radius**2, 'axial_period': 2 * np.pi / (1.0002 * motion)}
    table = sampled(lambda sigma: maxwell_loss(sigma, 1e17, 6e10, mass=mass, radius=radius))
    _, ((momentum, energy), *_) = orbit_mod.sp1d(
        row, kept_modes(), 2e3, orbit_config(), table, motion**2 * sma**3
    )
    assert abs(momentum) < 1e-10
    assert -1 < energy < 0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('growth', [1.0001, 0.999])
def test_very_stiff_resonance_holds_a_planet_whose_moment_of_inertia_changes(
    monkeypatch, growth
):
    """The maximum of the loss is at 1e-15 of the orbital frequency. The tide balances the
    change of the moment of inertia inside this width."""

    def loss(sigma):
        return andrade_loss(sigma, 1e30, 8e10)

    grown = dict(inertia=growth * INERTIA, dt_0=100.0, lowest=2.5e-22)
    spins, repeats = evolve(monkeypatch, loss, 1.5, 0.1, 100.0, 1, **grown)
    assert repeats == 1
    assert spins[0] == pytest.approx(1.5, abs=1e-12)


@pytest.mark.physics_invariant
def test_static_mode_starts_without_a_torque_when_the_inertia_changes(monkeypatch):
    """At synchronism on a circular orbit the tide gives no torque, also when the moment of
    inertia changes in the step. The search for a missed resonance gets the same change."""
    first, guard = [], []

    def rates(state, p, loss, sigma_2):
        first.append(sigma_2[2 - p['kmin']])
        return SP1D_RATES(state, p, loss, sigma_2)

    def search(sigma, states, inertia, *_):
        guard.append(inertia)
        return False

    monkeypatch.setattr(orbit_mod, '_sp1d_rates', rates)
    monkeypatch.setattr(orbit_mod, '_missed_resonance', search)
    row, start = planet_row(1.001, 0.0), 2 * np.pi / MOTION * (1 + 1e-15)
    table = sampled(lambda sigma: andrade_loss(sigma, 1e30, 8e10), 2.5e-22)
    orbit_mod.sp1d(row, kept_modes(), 100.0, orbit_config(), table, MOTION**2 * SMA**3, start)
    assert first[0] == 0.0
    (inertia,) = guard
    np.testing.assert_allclose(inertia[[0, -1]], [1.001, 1.0], rtol=1e-12)
    assert np.all(np.diff(inertia) <= 0)


@pytest.mark.physics_invariant
def test_first_run_ends_at_the_first_point_that_needs_the_response(monkeypatch):
    """An explicit method needs 1e5 evaluations for a planet near its star. The first run ends
    when a point fails, so the response comes before that."""
    calls = 0

    def counted(*args):
        nonlocal calls
        calls += 1
        return SP1D_RATES(*args)

    def soft(sigma):
        return maxwell_loss(sigma, 1e15, 8e10)

    star, sma, before = 0.1 * MSTAR, 1e9, []
    motion = np.sqrt(const_G * (star + MASS) / sma**3)
    row = planet_row(1.0, 0.0, M_star=star, semimajorax=sma)
    row |= {'orbital_period': 2 * np.pi / motion, 'axial_period': 2 * np.pi / (1.3 * motion)}
    monkeypatch.setattr(orbit_mod, '_sp1d_rates', counted)
    monkeypatch.setattr(
        orbit_mod, 'planet_response', lambda *_: before.append(calls) or sampled(soft)
    )
    monkeypatch.setattr('proteus.orbit.common.get_C_planet', lambda *_: None)
    tides = kept_modes()
    tides.get('planet', 'star').LNk = 1 - 1j * np.array(
        [soft(s) for s in (MODES[:, 1] * 1.3 - MODES[:, 2]) * motion]
    )
    orbit_mod.evolve_orbit_star(
        row, orbit_config(method='RK45'), {}, tides, SimpleNamespace(impact_reset=False, dt=0.1)
    )
    assert before[0] < 5_000
    assert 2 * np.pi / row['axial_period'] < 1.3 * motion


# ---------------------------------------------------------------------------
# Validation: published spin states and rates
# ---------------------------------------------------------------------------


def read_figure(name):
    """Columns of a digitised figure; an empty field is not a number."""
    with open(DATA / name) as file:
        rows = list(csv.DictReader(line for line in file if not line.startswith('#')))
    return {key: np.array([float(row[key] or 'nan') for row in rows]) for key in rows[0]}


def assert_text_is_clear(fig):
    """No legend covers a line or marker."""
    fig.canvas.draw()
    boxes = [ax.get_legend().get_window_extent() for ax in fig.axes if ax.get_legend()]
    assert boxes
    for box in boxes:
        for line in (line for ax in fig.axes for line in ax.lines):
            path = line.get_path().transformed(line.get_transform())
            assert not path.intersects_bbox(box, filled=False)
            assert not np.any([box.contains(*point) for point in path.vertices])


def finish_figure(fig, legend_ax):
    """Put the legend outside the axes and check that it covers nothing."""
    legend_ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    assert_text_is_clear(fig)
    return fig


def hut_polynomials(ecc):
    """Eccentricity functions f1 to f5 of Hut (1981), Eq. 11."""
    x = ecc**2
    return (
        1 + 31 / 2 * x + 255 / 8 * x**2 + 185 / 16 * x**3 + 25 / 64 * x**4,
        1 + 15 / 2 * x + 45 / 8 * x**2 + 5 / 16 * x**3,
        1 + 15 / 4 * x + 15 / 8 * x**2 + 5 / 64 * x**3,
        1 + 3 / 2 * x + x**2 / 8,
        1 + 3 * x + 3 / 8 * x**2,
    )


def hut_equilibrium(ecc):
    """Spin without a torque for a constant time lag, in orbital frequencies (Hut 1981, Eq. 42)."""
    _, f2, _, _, f5 = hut_polynomials(ecc)
    return f2 / ((1 - ecc**2) ** 1.5 * f5)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_spin_of_titan_matches_makarov_2015(validation_plot):
    """Equilibrium spin of a homogeneous Maxwell Titan against its Maxwell time.

    Makarov (2015), ApJ 810, 12, DOI 10.1088/0004-637X/810/1/12, Fig. 2, with the body of
    Table 1. The spin rate of ``sp1d`` with the loss of Eq. 11, sampled at 4 frequencies per
    decade, is 0 at the spin of the figure within 2 % of 6 e^2. A loss with a constant time
    lag gives 6 e^2 for every Maxwell time and misses the figure.
    """
    mass, radius, saturn, sma, ecc, shear = 1.3452e23, 2.576e6, 5.68e26, 1.2219e9, 0.0288, 3e9
    motion = np.sqrt(const_G * (saturn + mass) / sma**3)
    body = dict(M_p=mass, M_s=saturn, R_p=radius, C_p=0.34 * mass * radius**2)
    figure_data = read_figure('makarov2015_fig2.csv')

    def offset(log_lag):
        visc = 10**log_lag / motion * shear
        table = sampled(
            lambda sigma: maxwell_loss(sigma, visc, shear, mass=mass, radius=radius),
            1e-6 * motion,
            1e3 * motion,
        )
        loss = present_loss(table)
        return brentq(
            lambda spin: orbit_mod._sp1d_rates(
                ((1 + spin) * motion, sma, ecc), rate_parameters(**body), loss
            )[0][0],
            1e-9,
            0.02,
            xtol=1e-12,
        )

    computed = np.array([offset(x) for x in figure_data['log10_tau_n']])
    limit = 0.02 * 6 * ecc**2
    for read in ('offset_read_1', 'offset_read_2'):
        error = np.abs(computed - figure_data[read])
        assert np.nanmax(error) < limit
    reads = [figure_data[f'offset_read_{read}'] for read in (1, 2)]
    assert [np.isfinite(read).sum() for read in reads] == [54, 61]
    assert np.nanmax(np.abs(reads[0] - reads[1])) < limit
    # The constant time lag misses the figure by 100 % of 6 e^2 at a long Maxwell time
    assert hut_equilibrium(ecc) - 1 - figure_data['offset_read_2'][-1] > 40 * limit

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        x = figure_data['log10_tau_n']
        band = ax.fill_between(x, 1e3 * (computed - limit), 1e3 * (computed + limit), alpha=0.2)
        band.set_label('Tolerance')
        ax.plot(x, 1e3 * computed, label='PROTEUS')
        ax.plot(
            x[::3],
            1e3 * figure_data['offset_read_2'][::3],
            'o',
            fillstyle='none',
            label='Makarov (2015), Fig. 2',
        )
        ax.axhline(1e3 * (hut_equilibrium(ecc) - 1), ls='--', color='grey')
        ax.set_ylim(-0.3, 9)
        ax.set_xlabel(r'$\log_{10}(\tau_\mathrm{M}\, n)$')
        ax.set_ylabel(r'$10^3\,(\omega / n - 1)$')
        ax.legend(loc='upper right')
        fig.tight_layout()
        assert_text_is_clear(fig)
        return fig

    validation_plot(figure, 'orbit_response_titan_spin')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_spin_settles_at_the_constant_time_lag_equilibrium(validation_plot):
    """A body with a constant time lag settles at the pseudo-synchronous spin.

    Hut (1981), A&A 99, 126, Eqs. 11 and 42: 1.0006000, 1.0600588 and 1.2419063 orbital
    frequencies at an eccentricity of 0.01, 0.1 and 0.2. The planet starts at 1.3 and its
    step follows the response; the tolerance is 1e-4. A step from synchronism with the kept
    Love numbers has no loss in the mode (2, 2, 2), so the spin drifts away, up to the next
    resonance at 1.5 for the last 2 values.
    """
    eccentricities, table = np.array([0.01, 0.1, 0.2]), sampled(ocean)
    expected = [1.0006000, 1.0600588, 1.2419063]
    np.testing.assert_allclose(hut_equilibrium(eccentricities), expected, rtol=1e-7)
    settled, kept = [], []
    for ecc in eccentricities:
        row = planet_row(1.3, ecc)
        orbit_mod.sp1d(row, kept_modes(), 2e5, orbit_config(), table, MOTION**2 * SMA**3)
        settled.append(spin_ratio(row))
        assert row['eccentricity'] == pytest.approx(ecc, rel=1e-3)
        row = planet_row(1.0, ecc)
        orbit_mod.sp1d(row, kept_modes(ocean), 2e5, orbit_config())
        kept.append(spin_ratio(row))
    np.testing.assert_allclose(settled, expected, rtol=0, atol=1e-4)
    assert np.all(np.abs(np.array(kept) - expected) > 0.05)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4))
        line = np.linspace(0, 0.25, 100)
        ax.plot(line, hut_equilibrium(line), label='Hut (1981), Eq. 42')
        ax.plot(line, 1 + 6 * line**2, ':', label=r'$1 + 6e^2$')
        ax.plot(eccentricities, settled, 'o', label='At the present rotation')
        ax.plot(eccentricities, kept, 's', fillstyle='none', label='Kept Love numbers')
        ax.set_ylim(0.97, 1.55)
        ax.set_xlabel('Eccentricity $e$')
        ax.set_ylabel(r'Final spin $\omega / n$')
        return finish_figure(fig, ax)

    validation_plot(figure, 'orbit_response_time_lag_spin')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_despinning_planet_stops_at_the_resonance_of_walterova_2020(validation_plot):
    """Highest spin-orbit resonance that holds a planet which spins down from 5.6.

    Walterova & Behounkova (2020), ApJ 900, 24, DOI 10.3847/1538-4357/aba8a5, Fig. 3, left
    panel (eccentricity 0.2): the mantle viscosity above which the planet ends at 3:2, 2:1
    and 5:2, for a rigidity of 1e9, 1e11 and 1e13 Pa. With a viscosity 0.3 dex below each
    boundary the planet must end below that resonance, and 0.3 dex above it must end in it.
    The body here is homogeneous, without the elastic lid of 50 km of the paper.
    """
    core = 1500 / 7800  # volume fraction for a core mass fraction of 0.3
    radius, star, sma, ecc = 6.371e6, 0.1 * MSTAR, 0.04 * 1.495978707e11, 0.2
    mass = 4 / 3 * np.pi * radius**3 * (9000 * core + 5000 * (1 - core))
    motion = np.sqrt(const_G * (star + mass) / sma**3)
    body = dict(
        M_int=mass, M_star=star, R_int=radius, R_star=1e8, C_int=0.33 * mass * radius**2
    )
    data = read_figure('walterova2020_fig3.csv')
    # The 2 independent reads of the figure agree within the stated error of the second
    assert np.max(np.abs(data['read_1'] - data['read_2'])) < 0.19
    chosen = np.isin(data['log10_rigidity'], (9, 11, 13))
    assert sorted(zip(data['log10_rigidity'][chosen], data['spin'][chosen])) == [
        (rigidity, spin) for rigidity in (9, 11, 13) for spin in (1.5, 2.0, 2.5)
    ]
    boundary = (data['read_1'] + data['read_2'])[chosen] / 2
    runs = []
    for log_shear, resonance, edge in zip(
        data['log10_rigidity'][chosen], data['spin'][chosen], boundary
    ):
        for side in (-0.3, 0.3):
            visc, shear = 10 ** (edge + side), 10**log_shear
            lowest, _ = lowest_frequencies(
                np.array([visc]), np.array([shear]), 5e5, mass, radius, motion
            )
            table = sampled(
                lambda sigma: andrade_loss(sigma, visc, shear, mass=mass, radius=radius),
                lowest,
                40 * motion,
            )
            row = planet_row(1.0, ecc, semimajorax=sma, orbital_period=2 * np.pi / motion)
            row |= body | {'axial_period': 2 * np.pi / (5.6 * motion)}
            parameters = rate_parameters(M_p=mass, M_s=star, R_p=radius, C_p=row['C_int'])
            (rate, *_), _ = orbit_mod._sp1d_rates(
                (5.6 * motion, sma, ecc), parameters, present_loss(table)
            )
            # 20 times the despinning time at the start; the orbit changes 1000 times slower
            years = 20 * 5.6 * motion / abs(rate) / secs_per_year
            orbit_mod.sp1d(row, kept_modes(), years, orbit_config(), table, motion**2 * sma**3)
            end = 2 * np.pi / row['axial_period'] / (motion * (sma / row['semimajorax']) ** 1.5)
            assert row['eccentricity'] == pytest.approx(ecc, abs=1e-3)
            # The highest resonance that the figure gives for this viscosity, or else 1:1
            here = data['log10_rigidity'] == log_shear
            edges = (data['read_1'] + data['read_2'])[here] / 2
            expected = max([1.0, *data['spin'][here][edges < edge + side]])
            assert (expected == resonance) == (side > 0)
            # A soft mantle settles up to 0.01 below a resonance and up to 0.05 above 1:1
            allowed = 0.05 if expected == 1 else 0.02
            assert end == pytest.approx(expected, abs=allowed), (log_shear, edge + side)
            runs.append((edge + side, log_shear, end))
    assert len(runs) == 18

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for style, state, name in zip(('-', '--', ':'), (1.5, 2.0, 2.5), ('3:2', '2:1', '5:2')):
            row = data['spin'] == state
            edge = (data['read_1'] + data['read_2'])[row] / 2
            ax.plot(edge, data['log10_rigidity'][row], style, color='grey', label=f'to {name}')
        ends = np.array(runs)
        for marker, state, name in zip(
            'osD^', (1.0, 1.5, 2.0, 2.5), ('below 3:2', '3:2', '2:1', '5:2')
        ):
            here = np.abs(ends[:, 2] - state) < 0.05
            ax.plot(*ends[here, :2].T, marker, label=f'ends {name}')
        ax.set_xlim(13.5, 22)
        ax.set_ylim(7.5, 13.5)
        ax.set_xlabel(r'$\log_{10}$ viscosity [Pa s]')
        ax.set_ylabel(r'$\log_{10}$ rigidity [Pa]')
        return finish_figure(fig, ax)

    validation_plot(figure, 'orbit_response_resonance_map')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_cold_planet_stops_in_the_3_2_resonance_only_when_its_peak_wins(
    monkeypatch, validation_plot
):
    """A cold Andrade planet spins down from 1.7 orbital frequencies.

    The spin stops at 3:2 when the largest torque of the mode (2, 2, 3) is larger than the
    torque of all other modes there, the rule of Makarov, Berghea & Efroimsky (2018), ApJ
    857, 142, for a planet without a permanent bulge. The ratio is above 1 at an
    eccentricity of 0.1 and below 1 at 0.01, where the planet reaches 1:1. The tolerance is
    1e-4. With the kept Love numbers the planet runs through 3:2 in both cases.
    """
    table, motion = sampled(cold), MOTION
    tracks, kept = {}, {}
    for ecc, final, captured in ((0.1, 1.5, True), (0.01, 1.0, False)):
        parameters = rate_parameters()
        below, above = (
            orbit_mod._sp1d_rates(
                (1.5 * motion + sign * table.sigma[np.argmax(table.loss)] / 2, SMA, ecc),
                parameters,
                present_loss(table),
            )[0][0]
            for sign in (-1, 1)
        )
        strength = (below - above) / -(below + above)
        assert (strength > 1) == captured
        tracks[ecc], repeats = evolve(monkeypatch, cold, 1.7, ecc, 700.0, 8)
        assert tracks[ecc][-1] == pytest.approx(final, abs=1e-4)
        assert repeats == 8
        kept[ecc], _ = evolve(monkeypatch, cold, 1.7, ecc, 700.0, 8, follow=False)
        assert kept[ecc][-1] == pytest.approx(1.0, abs=0.02)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        time = 0.7 * np.arange(9)
        for ecc, marker in ((0.1, 'o'), (0.01, 's')):
            (line,) = ax.plot(
                time, [1.7, *tracks[ecc]], '-', marker=marker, label=f'$e$ = {ecc}'
            )
            ax.plot(
                time,
                [1.7, *kept[ecc]],
                ':',
                marker=marker,
                fillstyle='none',
                color=line.get_color(),
                label=f'$e$ = {ecc}, kept',
            )
        ax.set_ylim(0.95, 1.75)
        ax.set_xlabel('Time [kyr]')
        ax.set_ylabel(r'Spin $\omega / n$')
        return finish_figure(fig, ax)

    validation_plot(figure, 'orbit_response_capture')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_torque_and_power_match_hut_1981(validation_plot):
    """Rates of spin, orbit and eccentricity and the tidal power for a constant time lag.

    Hut (1981), A&A 99, 126, Eqs. 9 to 11, with k / T = k2 tau G M / R^3 for the time lag
    tau: the loss is k2 tau sigma. The power is minus the rate of the spin and orbital
    energy. The states are 1.0 and 1.5 orbital frequencies at eccentricities from 0.01 to
    0.4, and the tolerance is 2e-4. The part of order 0 alone has the closed form
    (9/8) I n^2 k2 tau e^2 f3 / (1 - e^2)^(15/2), which this test derives from the variation
    of (a / r)^3 along the orbit.
    """
    lag = 1e3
    table, parameters = sampled(lambda sigma: lag * sigma), rate_parameters()
    loss = present_loss(table)
    motion = np.sqrt(const_G * (MSTAR + MASS) / SMA**3)
    mass_ratio, size = MSTAR / MASS, RADIUS / SMA
    strength = lag * const_G * MASS / RADIUS**3 * mass_ratio
    tide = const_G * MSTAR**2 * RADIUS**5 / SMA**6 * lag * motion**2

    def hut(spin, ecc):
        f1, f2, f3, f4, f5 = hut_polynomials(ecc)
        y = 1 - ecc**2
        orbit = strength * (1 + mass_ratio) * size**8
        sma_rate = -6 * orbit * SMA / y**7.5 * (f1 - y**1.5 * f2 * spin)
        ecc_rate = -27 * orbit * ecc / y**6.5 * (f3 - 11 / 18 * y**1.5 * f4 * spin)
        gyration = INERTIA / (MASS * RADIUS**2)
        spin_rate = (
            3
            * strength
            * mass_ratio
            / gyration
            * size**6
            * motion
            / y**6
            * (f2 - y**1.5 * f5 * spin)
        )
        power = -INERTIA * spin * motion * spin_rate
        power -= const_G * MSTAR * MASS / (2 * SMA**2) * sma_rate
        return np.array([spin_rate, sma_rate, ecc_rate, power])

    eccentricities = np.array([0.01, 0.05, 0.1, 0.2, 0.4])
    computed, reference, order_0 = {}, {}, []
    for spin in (1.0, 1.5):
        rows = []
        for ecc in eccentricities:
            rates, power = orbit_mod._sp1d_rates((spin * motion, SMA, ecc), parameters, loss)
            rows.append([*rates, power])
        computed[spin] = np.array(rows).T
        reference[spin] = np.array([hut(spin, ecc) for ecc in eccentricities]).T
        np.testing.assert_allclose(computed[spin], reference[spin], rtol=2e-4)
        assert np.all(computed[spin][3] > 0)
    for ecc in eccentricities:
        _, power = orbit_mod._sp1d_rates(
            (motion, SMA, ecc), parameters, lambda s0, s2, _: (table(s0), 0 * s2)
        )
        closed = 9 / 8 * tide * ecc**2 * hut_polynomials(ecc)[2] / (1 - ecc**2) ** 7.5
        assert power == pytest.approx(closed, rel=2e-4)
        order_0.append(power)
    # The order-0 part is a tenth of the heat of a synchronous planet at small eccentricity
    share = order_0 / computed[1.0][3]
    np.testing.assert_allclose(share[:3], 0.1, atol=0.01)

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
        line = np.linspace(0.005, 0.42, 25)
        for spin, style, marker in ((1.0, '-', 'o'), (1.5, '--', 's')):
            curve = np.array([hut(spin, ecc) for ecc in line]).T
            for ax, index, scale in ((axes[0], 0, INERTIA), (axes[1], 3, 1)):
                (drawn,) = ax.plot(line, scale * np.abs(curve[index]), style, label='_')
                drawn.set_label('Hut (1981)' if marker == 'o' else '_')
                ax.plot(
                    eccentricities,
                    scale * np.abs(computed[spin][index]),
                    marker,
                    color=drawn.get_color(),
                    label=rf'$\omega / n$ = {spin}',
                )
        for ax, name in zip(axes, ('Torque on the spin [N m]', 'Tidal power [W]')):
            ax.set_yscale('log')
            ax.minorticks_off()
            ax.set_xlabel('Eccentricity $e$')
            ax.set_ylabel(name)
        return finish_figure(fig, axes[1])

    validation_plot(figure, 'orbit_response_torque_power')
