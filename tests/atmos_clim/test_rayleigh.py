"""Unit tests for src/proteus/atmos_clim/rayleigh.py.

`prep_spec` of SOCRATES is replaced by a function that reads the same 2 files and writes the
same block 3, with a scattering law that is known in closed form (coefficient of gas j equal to
j / wavelength**4). The tests with the real `prep_spec` and the real AGNI are in
tests/integration/test_slow_agni_rayleigh.py.
"""

from __future__ import annotations

import logging
import re
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import constants
from scipy.integrate import quad

from proteus.atmos_clim import rayleigh

pytest.importorskip('hypothesis')
from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

EDGES = np.array([200.0, 219.5, 240.9, 264.3, 290.1, 318.3, 500.0]) * 1e-9  # [m]
N_BAND = EDGES.size - 1
T_STAR = 3300.0  # [K]


def _law(gas, wl):
    """Scattering coefficient of gas number `gas` (from 1), scaled to about 1 at 250 nm."""
    return gas * (250e-9 / wl) ** 4


def _spectral_file(path, n_gas):
    """Write a spectral file with the blocks that the module keeps and 2 that it leaves out."""
    limits = ''.join(
        f'{i:5d}       {lo:.9E}     {hi:.9E}\n'
        for i, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:]), start=1)
    )
    blocks = {
        0: f'Number of spectral bands = {N_BAND:5d}\n'
        f'Total number of gaseous absorbers = {n_gas:5d}\n',
        1: f'Limits of spectral intervals (wavelengths in m.)\n{limits}',
        4: 'Gaseous absorbers in each interval\n',
        5: 'k-terms\n',
        18: 'Generalised continua in each interval\n',
        19: 'Continuum k-terms\n',
    }
    path.write_text(
        ''.join(
            f'*BLOCK: TYPE = {n:4d}: SUBTYPE =    0: VERSION =    0\n{text}*END\n'
            for n, text in blocks.items()
        )
    )
    return str(path)


def _band_average(gas, lo, hi, t_star):
    """Average of the law over a band with the Planck function as the weight, by quadrature."""
    c2 = constants.h * constants.c / constants.k / t_star

    def weight(wl):
        return (250e-9 / wl) ** 5 * np.exp(c2 / 250e-9 - c2 / wl) / -np.expm1(-c2 / wl)

    # The range [lo, hi] maps on [0, 1], so quad sees numbers near 1.
    span = hi - lo
    top = quad(lambda u: weight(lo + span * u) * _law(gas, lo + span * u), 0, 1)[0]
    return top / quad(lambda u: weight(lo + span * u), 0, 1)[0]


@pytest.fixture
def prep_spec(monkeypatch):
    """Stand-in for the `prep_spec` program; `calls` holds the input of each run."""
    tool = SimpleNamespace(calls=[], change=lambda table: table, write=True)

    def run(cmd, *, input, cwd, **kwargs):
        text = Path(cwd, 'band.sf').read_text()
        star = Path(cwd, 'star.dat').read_text()
        tool.calls.append(SimpleNamespace(cmd=cmd, input=input, file=text, star=star, **kwargs))
        n_gas = int(re.search(r'gaseous absorbers = +(\d+)', text)[1])
        rows = star.partition('*BEGIN_DATA\n')[2].partition('*END')[0]
        wl, weight = np.array([row.split() for row in rows.splitlines()], dtype=float).T
        table = np.zeros((N_BAND, n_gas))
        for i, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:])):
            grid = np.concatenate([[lo], wl[(wl > lo) & (wl < hi)], [hi]])
            # Above the last weight, SOCRATES takes the irradiance of the Sun in W m-3.
            w = np.interp(grid, wl, weight, left=0.0, right=1e9)
            for gas in range(1, n_gas + 1):
                total = max(np.trapezoid(w, grid), 1e-300)
                table[i, gas - 1] = np.trapezoid(w * _law(gas, grid), grid) / total
        if not tool.write:
            return
        block = '*BLOCK: TYPE =    3: SUBTYPE =    1: VERSION =    0\n'
        block += (
            f'Number of Rayleigh scattering gases = {n_gas:5d}\nIndexing numbers of gases\n'
        )
        block += ''.join(f'{g:5d}' for g in range(1, n_gas + 1)) + '\n'
        for i, row in enumerate(tool.change(table), start=1):
            block += f'Band = {i:5d}     Rayleigh scattering coefficient for each gas:\n'
            for k in range(0, n_gas, 4):  # SOCRATES writes 4 values per line
                block += ''.join(f'{v:19.9E}' for v in row[k : k + 4]) + '\n'
        Path(cwd, 'band.sf').write_text(text + block + '*END\n')

    monkeypatch.setenv('RAD_DIR', '/fake/socrates')
    monkeypatch.setattr(rayleigh.subprocess, 'run', run)
    return tool


class _JuliaArray:
    """Array of juliacall on the memory of SOCRATES: an assignment to its items changes the
    memory, while numpy gets a copy."""

    def __init__(self, memory):
        self.memory = memory

    def __array__(self, dtype=None, copy=None):
        return np.array(self.memory, dtype=dtype)

    def __setitem__(self, index, value):
        self.memory[index] = value


def _spectrum(n_gas, dark):
    """Spectral data in memory: coefficient -1 in every band, star flux 0 in the dark bands.
    The arrays have room for 1 more gas than the file holds."""
    flux = np.full(N_BAND, 0.1)
    flux[dark] = 0.0
    return SimpleNamespace(
        Solar=SimpleNamespace(solar_flux_band=flux),
        Basic=SimpleNamespace(wavelength_short=EDGES[:-1], wavelength_long=EDGES[1:]),
        Rayleigh=SimpleNamespace(
            index_rayleigh=np.arange(1, n_gas + 2),
            rayleigh_coeff_gas=_JuliaArray(np.full((n_gas + 1, N_BAND), -1.0)),
            rayleigh_coeff=_JuliaArray(np.full(N_BAND, -1.0)),
        ),
    )


@pytest.mark.physics_invariant
@given(t_star=st.floats(1.0, 1e6), wl_min=st.floats(1e-7, 1e-6), width=st.floats(1.01, 5.0))
@settings(max_examples=60, deadline=None)
def test_planck_weights_follow_the_planck_function_at_every_temperature(t_star, wl_min, width):
    """The weights stay finite and between the floor and 1 at 1 to 1e6 K, reach 1, and keep the
    ratio of the Planck function between any point and the largest one above the floor."""
    wl = np.geomspace(wl_min, wl_min * width, 50)
    w = rayleigh.planck_weights(wl, t_star)
    assert np.all(np.isfinite(w))
    assert w.min() >= rayleigh.MIN_WEIGHT
    assert w.max() == pytest.approx(1.0, rel=1e-12)
    top = np.argmax(w)
    x = constants.h * constants.c / (constants.k * t_star) / wl
    log_ratio = 5 * np.log(wl[top] / wl) + x[top] - x
    log_ratio += np.log(np.expm1(-x[top]) / np.expm1(-x))
    above = w > 10 * rayleigh.MIN_WEIGHT
    # The Planck constants of PROTEUS and scipy differ by about 1e-5 in c2.
    np.testing.assert_allclose(np.log(w[above]), log_ratio[above], atol=1e-3 + 1e-5 * x.max())


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('t_star', [2500.0, 3300.0, 5800.0, 40000.0])
def test_coefficients_equal_the_planck_average_of_the_scattering_law(
    prep_spec, tmp_path, t_star
):
    """Each covered band holds the Planck average of the law by quadrature within 1e-5, and the
    average over a flat spectrum differs by more than 100 times this tolerance."""
    source = _spectral_file(tmp_path / 'x.sf', n_gas=6)
    coeff, gases = rayleigh.rayleigh_coefficients(source, 198e-9, 325e-9, t_star)
    assert coeff.shape == (N_BAND, 6)
    assert list(gases) == [1, 2, 3, 4, 5, 6]
    for band in range(5):
        lo, hi = EDGES[band], EDGES[band + 1]
        expected = _band_average(1, lo, hi, t_star)
        assert coeff[band] == pytest.approx(expected * np.arange(1, 7), rel=1e-5)
        flat = quad(lambda u: _law(1, lo + (hi - lo) * u), 0, 1)[0]
        assert abs(flat / expected - 1) > 1e-3


def test_prep_spec_gets_short_names_and_the_4_blocks_that_it_needs(prep_spec, tmp_path):
    """The reduced file holds blocks 0, 1, 4 and 18 and no opacities, the header of the star
    file states flux per metre of wavelength, and every file name in the input is relative,
    because SOCRATES reads at most 132 bytes of a name."""
    folder = tmp_path / ('long' * 40)
    folder.mkdir()
    rayleigh.rayleigh_coefficients(
        _spectral_file(folder / 'x.sf', n_gas=2), 198e-9, 325e-9, T_STAR
    )
    (call,) = prep_spec.calls
    assert re.findall(r'BLOCK: TYPE = +(\d+)', call.file) == ['0', '1', '4', '18']
    assert call.input.split() == ['band.sf', 'a', '3', 'star.dat', 'c', 'a', '-1']
    assert call.star.splitlines()[1:4] == ['W m-3', 'm', '*BEGIN_DATA']
    assert call.cmd == ['/fake/socrates/bin/prep_spec']
    assert call.check and call.timeout == 60


@pytest.mark.parametrize('n_gas, extra', [(1, ['n']), (2, []), (11, [])])
def test_a_file_with_one_gas_answers_the_extra_question(prep_spec, tmp_path, n_gas, extra):
    """prep_spec asks 1 more question for a file with 1 gas; the answer keeps the gas index.
    A file with 11 gases, whose number starts with 1, gets no answer that nobody asked for."""
    source = _spectral_file(tmp_path / 'x.sf', n_gas)
    coeff, gases = rayleigh.rayleigh_coefficients(source, 198e-9, 325e-9, T_STAR)
    answers = ['band.sf', 'a', '3', 'star.dat', 'c', 'a', *extra, '-1']
    assert prep_spec.calls[0].input.split() == answers
    assert coeff.shape == (N_BAND, n_gas) and gases.size == n_gas


def test_a_run_without_block_3_stops_with_the_file_name(prep_spec, tmp_path):
    """prep_spec returns 0 also when it writes nothing, so a missing block is an error."""
    prep_spec.write = False
    source = _spectral_file(tmp_path / 'x.sf', n_gas=2)
    with pytest.raises(RuntimeError, match='no Rayleigh coefficients.*x.sf'):
        rayleigh.rayleigh_coefficients(source, 198e-9, 325e-9, T_STAR)
    assert len(prep_spec.calls) == 1


@pytest.mark.physics_invariant
@pytest.mark.parametrize('n_gas', [1, 2, 14])
@pytest.mark.parametrize('dark', [[0], [0, 1, 2, 3], [2, 4], list(range(N_BAND))])
def test_only_the_bands_without_stellar_flux_change(prep_spec, tmp_path, n_gas, dark):
    """The dark bands get the Planck average of each gas; all other bands and the band fluxes of
    the star keep their bits. A file with 1 gas uses the array without a gas index. The weights
    reach past both ends of the dark bands, where prep_spec has no Planck function."""
    spectrum = _spectrum(n_gas, dark)
    flux = spectrum.Solar.solar_flux_band.copy()
    rayleigh.fill_dark_bands(spectrum, _spectral_file(tmp_path / 'x.sf', n_gas), T_STAR)

    assert len(prep_spec.calls) == 1
    rows = prep_spec.calls[0].star.partition('*BEGIN_DATA\n')[2].splitlines()[:-1]
    assert float(rows[0].split()[0]) < 0.999 * EDGES[dark[0]]
    assert float(rows[-1].split()[0]) > 1.001 * EDGES[dark[-1] + 1]
    table = spectrum.Rayleigh.rayleigh_coeff_gas.memory
    other = spectrum.Rayleigh.rayleigh_coeff.memory
    if n_gas == 1:
        table, other = other[None, :], table
    else:
        assert np.all(table[n_gas] == -1.0)
        table = table[:n_gas]
    assert np.all(other == -1.0)
    assert np.array_equal(spectrum.Solar.solar_flux_band, flux)
    for band in range(N_BAND):
        if band in dark:
            expected = _band_average(1, EDGES[band], EDGES[band + 1], T_STAR)
            assert table[:, band] == pytest.approx(expected * np.arange(1, n_gas + 1), rel=1e-4)
        else:
            assert np.all(table[:, band] == -1.0)


def test_the_log_names_the_bands_in_spectral_file_order(prep_spec, tmp_path, caplog):
    """The log lists each band once, with the band numbers of the spectral file."""
    with caplog.at_level('INFO', logger=rayleigh.log.name):
        rayleigh.fill_dark_bands(
            _spectrum(2, [0, 3]), _spectral_file(tmp_path / 'x.sf', 2), T_STAR
        )
    messages = [r.getMessage() for r in caplog.records if r.name == rayleigh.log.name]
    assert len(messages) == 1
    assert 'bands 1, 4' in messages[0] and '3300 K' in messages[0]


def test_a_spectrum_that_covers_all_bands_runs_no_tool(prep_spec, tmp_path):
    """With flux in every band, however small, nothing changes and prep_spec does not run."""
    spectrum = _spectrum(3, [])
    spectrum.Solar.solar_flux_band[0] = 5e-324  # the smallest number above 0
    rayleigh.fill_dark_bands(spectrum, _spectral_file(tmp_path / 'x.sf', 3), T_STAR)
    assert prep_spec.calls == []
    assert np.all(spectrum.Rayleigh.rayleigh_coeff_gas.memory == -1.0)


def test_a_gas_that_does_not_scatter_in_a_band_keeps_the_coefficient_0(prep_spec, tmp_path):
    """Below the first wavelength of the law of a gas its coefficient is 0, a valid value."""

    def change(table):
        table[0, 1] = 0.0
        return table

    prep_spec.change = change
    spectrum = _spectrum(2, [0, 1])
    rayleigh.fill_dark_bands(spectrum, _spectral_file(tmp_path / 'x.sf', 2), T_STAR)
    table = spectrum.Rayleigh.rayleigh_coeff_gas.memory
    assert table[1, 0] == 0.0
    assert table[0, 0] > 0 and table[1, 1] == pytest.approx(2 * table[0, 1], rel=1e-9)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('bad', [np.nan, np.inf, -1e-12])
def test_an_invalid_coefficient_stops_the_run_and_changes_nothing(prep_spec, tmp_path, bad):
    """A scattering coefficient is finite and at least 0; any other value never gets into the
    memory of SOCRATES."""

    def change(table):
        table[1, 1] = bad
        return table

    prep_spec.change = change
    spectrum = _spectrum(2, [0, 1])
    with pytest.raises(RuntimeError, match='invalid Rayleigh coefficients'):
        rayleigh.fill_dark_bands(spectrum, _spectral_file(tmp_path / 'x.sf', 2), T_STAR)
    assert np.all(spectrum.Rayleigh.rayleigh_coeff_gas.memory == -1.0)


@given(t_star=st.floats(max_value=0.0) | st.sampled_from([np.nan, np.inf]))
def test_no_planck_weights_without_a_positive_temperature(t_star):
    """A temperature of 0, below 0, NaN or infinity has no Planck function."""
    with pytest.raises(ValueError, match='temperature above 0 K') as error:
        rayleigh.planck_weights(EDGES, t_star)
    assert str(error.value).endswith(f'not {t_star}')


@pytest.mark.parametrize('t_star', [0.0, np.nan])
def test_a_star_without_a_temperature_stops_the_run(prep_spec, tmp_path, t_star):
    """The run stops before prep_spec, whose build flags can turn NaN into a coefficient 0."""
    spectrum = _spectrum(2, [0])
    with np.errstate(all='ignore'), pytest.raises(ValueError, match='temperature above 0 K'):
        rayleigh.fill_dark_bands(spectrum, _spectral_file(tmp_path / 'x.sf', 2), t_star)
    assert prep_spec.calls == []
    assert np.all(spectrum.Rayleigh.rayleigh_coeff_gas.memory == -1.0)


def test_another_gas_list_in_memory_stops_the_run(prep_spec, tmp_path):
    """The columns of the new table belong to gases, so another order in memory is an error."""
    spectrum = _spectrum(3, [0])
    spectrum.Rayleigh.index_rayleigh = np.array([1, 3, 2])
    with pytest.raises(RuntimeError, match='not those that AGNI uses'):
        rayleigh.fill_dark_bands(spectrum, _spectral_file(tmp_path / 'x.sf', 3), T_STAR)
    assert np.all(spectrum.Rayleigh.rayleigh_coeff_gas.memory == -1.0)


def test_a_write_that_does_not_reach_socrates_stops_the_run(prep_spec, tmp_path):
    """If each access returns a copy of the memory, the write is lost; the run must not go on
    with the coefficient 0."""

    class Copies:
        index_rayleigh = np.array([1, 2])

        @property
        def rayleigh_coeff_gas(self):
            return np.zeros((2, N_BAND))

    spectrum = _spectrum(2, [0])
    spectrum.Rayleigh = Copies()
    with pytest.raises(RuntimeError, match='did not take'):
        rayleigh.fill_dark_bands(spectrum, _spectral_file(tmp_path / 'x.sf', 2), T_STAR)
    assert len(prep_spec.calls) == 1


def test_a_relative_socrates_folder_works(prep_spec, tmp_path, monkeypatch):
    """`prep_spec` runs in a temporary folder, so a RAD_DIR relative to the folder of the run
    must become absolute before."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('RAD_DIR', 'socrates')
    rayleigh.fill_dark_bands(_spectrum(3, [0]), _spectral_file(tmp_path / 'b.sf', 3), T_STAR)
    ((program,),) = [call.cmd for call in prep_spec.calls]
    assert Path(program) == tmp_path / 'socrates' / 'bin' / 'prep_spec'
    assert Path(program).is_absolute()


def test_a_row_without_the_temperature_of_its_spectrum_keeps_the_first_one(caplog):
    """A helpfile from before the column takes T_star of the row in which the atmosphere is
    built, says so once, and later builds of the run keep that value while T_star changes."""
    row = {'T_star': 3300.0, 'star_spec_temp': 0.0}
    with caplog.at_level(logging.INFO, logger='fwl'):
        first = rayleigh.spectrum_temperature(row)
        row['T_star'] = 3310.0
        second = rayleigh.spectrum_temperature(row)
    assert (first, second) == (3300.0, 3300.0)
    assert row == {'T_star': 3310.0, 'star_spec_temp': 3300.0}
    assert len([r for r in caplog.records if 'star_spec_temp' in r.message]) == 1


@settings(max_examples=200, deadline=None)
@given(
    stored=st.one_of(st.none(), st.floats(allow_nan=True, allow_infinity=False)),
    t_star=st.floats(1e-3, 1e6),
)
def test_the_temperature_of_the_spectrum_is_the_stored_one_when_it_is_positive(stored, t_star):
    """Any stored temperature above 0 K is used as it is. An absent column, 0, a negative
    number and NaN give T_star of the row, so the weights always get a temperature above 0."""
    row = {'T_star': t_star} | ({} if stored is None else {'star_spec_temp': stored})
    good = stored is not None and stored > 0
    assert rayleigh.spectrum_temperature(row) == (stored if good else t_star)
    assert rayleigh.spectrum_temperature(row) > 0
    assert row['T_star'] == t_star


# Polarisability [C m2 V-1] and depolarisation ratio at 514.5 nm: Bogaard et al. (1978), Table 1
POLARISABILITY = {
    'CO': (2.223e-40, 0.00519),
    'SO2': (4.389e-40, 0.01850),
    'H2S': (4.267e-40, 0.00061),
}
CO_MEASURED = (6.19e-31, 0.40e-31)  # [m2] at 532.2 nm: Sneep and Ubachs (2005), Table 2


def from_polarisability(gas):
    """Cross section [m2] of a gas at 514.5 nm from its polarisability and polarised ratio."""
    alpha, ratio = POLARISABILITY[gas]
    volume = alpha / (4 * np.pi * constants.epsilon_0)
    delta = 2 * ratio / (1 + ratio)
    king = (6 + 3 * delta) / (6 - 7 * delta)
    return 8 * np.pi / 3 * (2 * np.pi / 514.5e-9) ** 4 * volume**2 * king


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_carbon_monoxide_and_sulfur_dioxide_scatter_as_measured():
    """Bogaard et al. (1978), Table 1, with H2S, and Sneep and Ubachs (2005), Table 2.

    The direct CO measurement at 532.2 nm has an uncertainty of 6.5 percent.
    """
    for gas, mass in (('CO', 0.028010), ('SO2', 0.064058), ('H2S', 0.034076)):
        target = from_polarisability(gas)
        sigma = rayleigh.mass_scattering(gas, 514.5e-9) * mass / constants.N_A
        assert sigma == pytest.approx(target, rel=0.05, abs=0)
        # The gas density at 293.15 K in place of 273.15 K is outside the tolerance.
        assert abs(sigma * (293.15 / 273.15) ** 2 / target - 1) > 0.1
    co = rayleigh.mass_scattering('CO', 532.2e-9) * 0.028010 / constants.N_A
    assert co == pytest.approx(CO_MEASURED[0], abs=CO_MEASURED[1])


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'gas, mass, king, volume, measured',
    [
        ('CO', 0.028010, 1.01609, 0.0224140, {670.8: 333.27, 546.1: 336.40, 480.0: 339.20}),
        ('SO2', 0.064058, 1.06323, 0.0224288, {670.0: 656.40, 546.1: 663.97, 500.0: 668.63}),
        ('H2S', 0.034076, 1.00203, 0.0224288, {656.3: 636.22, 546.1: 644.03, 486.1: 650.98}),
        ('NH3', 0.017031, 1.00361, 0.0224288, {670.8: 373.76, 546.1: 378.60, 480.0: 383.00}),
        ('S2', 0.064120, 1.0, 0.0224288, {690.0: 1091.5, 546.1: 1120.5, 508.6: 1132.5}),
    ],
)
def test_each_extra_gas_follows_its_measured_refractivity(gas, mass, king, volume, measured):
    """Cuthbertson and Cuthbertson (1910, 1914, 1920) print the measured refractivity [1e-6]
    beside each fit. The law gives the cross section of these values within 0.1 percent, and
    for S2 within 0.4 percent, as its fit is 0.3 percent below its own table."""
    for wave, value in measured.items():
        n2 = (1 + value * 1e-6) ** 2
        lorentz = (n2 - 1) / (n2 + 2)
        target = 24 * np.pi**3 * (lorentz * volume / constants.N_A) ** 2 * king
        target /= (wave * 1e-9) ** 4
        sigma = rayleigh.mass_scattering(gas, wave * 1e-9) * mass / constants.N_A
        assert sigma == pytest.approx(target, rel=4e-3 if gas == 'S2' else 1e-3, abs=0)
        # The fit without its dispersion term misses the value.
        a, b = rayleigh._DISPERSION[gas][:2]
        assert abs((a / b) ** 2 / (value * 1e-6) ** 2 - 1) > 0.02


def _gas_table(gases):
    """One dark and one illuminated band with the gases in reverse index order."""
    table = np.zeros((len(gases), 2))
    table[gases[::-1].index('CH4')] = (0.001, 4.96027171904576e-5)
    table[gases[::-1].index('N2')] = (0.002, 2e-5)
    spec = SimpleNamespace(
        Basic=SimpleNamespace(
            wavelength_short=np.array([200e-9, 500e-9]),
            wavelength_long=np.array([240e-9, 550e-9]),
        ),
        Rayleigh=SimpleNamespace(
            n_gas_rayleigh=len(gases),
            index_rayleigh=np.arange(len(gases), 0, -1),
            rayleigh_coeff_gas=_JuliaArray(table),
        ),
    )
    return SimpleNamespace(gas_soc_names=gases, spectrum=spec), table


@pytest.mark.physics_invariant
def test_stellar_and_planck_weights_follow_the_rayleigh_indices(tmp_path):
    """A red star weights only its measured part of the second band."""
    names = ['CH4', 'NH3', 'H2S', 'CO', 'S2', 'SO2', 'N2']
    atmos, table = _gas_table(names)
    before = table.copy()
    star = tmp_path / 'star.sflux'
    star.write_text('# nm flux\n510 1\n520 3\n530 5\n540 7\n560 11\n')
    rayleigh.add_missing_gases(atmos, star, T_STAR)
    np.testing.assert_array_equal(table[0], before[0])
    np.testing.assert_allclose(table[-1], before[-1] * (273.15 / 293.15) ** 2, rtol=1e-13)
    # He et al. (2021), Table 2, CH4 at 532 nm, with the SOCRATES coefficient at this wavelength.
    sigma = table[-1, 1] * 0.016043 / constants.N_A
    assert sigma == pytest.approx(1.13e-30, rel=0.05, abs=0)
    assert before[-1, 1] * 0.016043 / constants.N_A > 1.05 * 1.13e-30
    for i, gas in enumerate(names[::-1][1:-1], 1):
        wl = np.linspace(200e-9, 240e-9, 5001)
        w = wl**-5 / np.expm1(constants.h * constants.c / (wl * constants.k * T_STAR))
        dark = np.trapezoid(w * rayleigh.mass_scattering(gas, wl), wl) / np.trapezoid(w, wl)
        assert table[i, 0] == pytest.approx(dark, rel=1e-4)
        wl = np.linspace(510e-9, 550e-9, 5001)
        w = np.interp(wl * 1e9, [510, 520, 530, 540, 560], [1, 3, 5, 7, 11])
        light = np.trapezoid(w * rayleigh.mass_scattering(gas, wl), wl) / np.trapezoid(w, wl)
        assert table[i, 1] == pytest.approx(light, rel=1e-4)
        assert abs(rayleigh.mass_scattering(gas, 525e-9) / light - 1) > 0.01


@pytest.mark.physics_invariant
@pytest.mark.parametrize('bad', [0.0, -1.0, np.inf, np.nan])
def test_short_waves_keep_the_inverse_fourth_power_to_the_grid_limit(bad):
    """Below 200 nm only the refractivity stays constant, down to positive wavelengths."""
    uv = rayleigh.mass_scattering('S2', np.array([100, 200, 500]) * 1e-9)
    assert uv[0] / uv[1] == pytest.approx(16, rel=1e-12)
    assert uv[1] / uv[2] > (500 / 200) ** 4
    with pytest.raises(ValueError, match='wavelength'):
        rayleigh.mass_scattering('CO', [500e-9, bad])


@pytest.mark.parametrize('bad', [0, -1, 1, 4])
def test_bad_rayleigh_indices_leave_the_table_untouched(tmp_path, bad):
    """Reject duplicate or out-of-range gas indices before the first write."""
    atmos, table = _gas_table(['CH4', 'CO', 'N2'])
    before = table.copy()
    atmos.spectrum.Rayleigh.index_rayleigh[0] = bad
    with pytest.raises(RuntimeError, match='indices'):
        rayleigh.add_missing_gases(atmos, tmp_path / 'unused', T_STAR)
    np.testing.assert_array_equal(table, before)


@pytest.mark.parametrize('fault', ['repeated gas', 'gas count', 'methane without scattering'])
def test_a_wrong_gas_table_is_refused_before_the_first_write(tmp_path, fault):
    """Each gas needs 1 row of its own, SOCRATES must count the same gases, and methane needs a
    coefficient above 0 to correct."""
    atmos, table = _gas_table(['CH4', 'CO', 'N2'])
    if fault == 'repeated gas':
        atmos.gas_soc_names = ['CH4', 'CO', 'CO']
    elif fault == 'gas count':
        atmos.spectrum.Rayleigh.n_gas_rayleigh = 2
    else:
        table[2, 0] = 0.0
    before = table.copy()
    star = tmp_path / 'star.sflux'
    star.write_text('500 1\n550 1')
    with pytest.raises(RuntimeError, match='CH4' if 'methane' in fault else 'indices'):
        rayleigh.add_missing_gases(atmos, star, T_STAR)
    np.testing.assert_array_equal(table, before)


def _co_average(tmp_path, data):
    """CO coefficient at 500 to 550 nm with a star file that holds `data`."""
    atmos, table = _gas_table(['N2', 'CH4', 'CO'])
    star = tmp_path / 'star.sflux'
    star.write_text(data)
    rayleigh.add_missing_gases(atmos, star, T_STAR)
    return table[0, 1]


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'star',
    ['200 1\n{lo} 1', '200 1\n210 1\n{lo} 0\n{hi} 0', '{hi} 1\n1000 1'],
    ids=['ends at the lower edge', 'is 0 from the lower edge', 'starts at the upper edge'],
)
@settings(deadline=None)
@example(edges=(2408618519, 2643217318))
@given(
    st.tuples(st.integers(2_200_000_000, 4_800_000_000), st.integers(10**8, 10**9)).map(
        lambda t: (t[0], t[0] + t[1])
    )
)
def test_starlight_that_touches_a_band_at_its_edge_gives_no_weight(star, edges):
    """Such a band takes the Planck average over its full width, for edges with the 7 decimals
    of a spectral file. The value at each edge is more than 2 percent off."""
    lo, hi = (f'{edge / 1e7:.7f}' for edge in edges)  # [nm]
    band = SimpleNamespace(
        wavelength_short=[float(f'{lo}e-9')], wavelength_long=[float(f'{hi}e-9')]
    )
    data = StringIO(star.format(lo=lo, hi=hi))
    ((wl, weights),) = rayleigh._band_weights(data, band, T_STAR)
    grid = np.linspace(float(lo) * 1e-9, float(hi) * 1e-9, 5001)
    exact = np.average(
        rayleigh.mass_scattering('CO', grid), weights=rayleigh.planck_weights(grid, T_STAR)
    )
    assert weights @ rayleigh.mass_scattering('CO', wl) == pytest.approx(exact, rel=1e-4)
    assert np.all(abs(rayleigh.mass_scattering('CO', grid[[0, -1]]) / exact - 1) > 0.02)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'end, wave, flux',
    [
        (530, [500, 530], [1, 4]),
        (550, [500, 509.99, 510, 510.01, 550], [1, 1, 1e5, 1, 1]),
    ],
    ids=['spectrum ends in the band', 'narrow line'],
)
def test_the_weight_is_the_starlight_that_the_file_holds(tmp_path, end, wave, flux):
    """Nothing counts beyond the end of the spectrum, and a line of 0.02 nm keeps its light."""
    data = '\n'.join(f'{w} {f}' for w, f in zip(wave, flux))
    nm = np.linspace(500, end, (end - 500) * 200 + 1)  # every 0.005 nm
    law = rayleigh.mass_scattering('CO', nm * 1e-9)
    exact = np.average(law, weights=np.interp(nm, wave, flux))
    assert _co_average(tmp_path, data) == pytest.approx(exact, rel=1e-4)
    # Equal light at all wavelengths of the band misses the value.
    assert abs(_co_average(tmp_path, '500 1\n550 1') / exact - 1) > 0.01


def test_negative_starlight_counts_as_none(tmp_path):
    """AGNI raises negative flux to almost 0, so such a file runs with and without the option."""
    negative, none = (_co_average(tmp_path, f'500 1\n520 {f}\n550 1') for f in (-5, 0))
    assert negative == none
    assert abs(negative / _co_average(tmp_path, '500 1\n520 1\n550 1') - 1) > 1e-3


@pytest.mark.physics_invariant
def test_a_coarse_star_spectrum_gives_the_exact_band_averages(tmp_path):
    """The dummy star writes 600 wavelengths from 0.1 nm to 10 cm, 2 to 5 per band here. The
    band averages stay within 0.1 percent of the Planck average, which a sum over these points
    alone misses by more than 1 percent."""
    atmos, table = _gas_table(['N2', 'CH4', 'CO', 'S2'])
    wave = np.geomspace(0.1, 1e8, 600)  # [nm]
    flux = rayleigh.planck_weights(wave * 1e-9, T_STAR)
    star = tmp_path / 'dummy.sflux'
    np.savetxt(star, np.column_stack((wave, flux)))
    rayleigh.add_missing_gases(atmos, star, 9999.0)
    basic = atmos.spectrum.Basic
    for row, gas in ((0, 'S2'), (1, 'CO')):
        for band, limits in enumerate(zip(basic.wavelength_short, basic.wavelength_long)):
            wl = np.linspace(*limits, 5001)
            w = wl**-5 / np.expm1(constants.h * constants.c / (wl * constants.k * T_STAR))
            exact = np.average(rayleigh.mass_scattering(gas, wl), weights=w)
            assert table[row, band] == pytest.approx(exact, rel=1e-3, abs=0)
            near = (wave * 1e-9 >= limits[0]) & (wave * 1e-9 <= limits[1])
            law = rayleigh.mass_scattering(gas, wave[near] * 1e-9)
            assert abs(np.average(law, weights=flux[near]) / exact - 1) > 0.01


@pytest.mark.parametrize('scale', [1.0, 1e-320])
def test_repeated_wavelengths_and_faint_stars_keep_the_band_averages(tmp_path, scale):
    """AGNI keeps the first of equal wavelengths. A flux near the smallest number of the
    computer has the averages of a bright star."""
    tables = []
    once = [(205, 1), (230, 2), (510, 1), (560, 1)]
    for rows in (once, once[:2] + [(230, 9)] + once[2:]):
        atmos, table = _gas_table(['N2', 'CH4', 'CO'])
        star = tmp_path / 'star.sflux'
        star.write_text(''.join(f'{w} {f * scale!r}\n' for w, f in rows))
        rayleigh.add_missing_gases(atmos, star, T_STAR)
        tables.append(table)
    np.testing.assert_array_equal(tables[0], tables[1])
    wl = np.linspace(500e-9, 550e-9, 5001)
    weight = np.interp(wl * 1e9, [230, 510], [2, 1])
    exact = np.average(rayleigh.mass_scattering('CO', wl), weights=weight)
    assert tables[0][0, 1] == pytest.approx(exact, rel=1e-2 if scale < 1 else 1e-4)


def test_the_log_names_the_gases_that_scatter(tmp_path, caplog):
    """The log names each gas with a new coefficient, and no other gas."""
    caplog.set_level(logging.INFO, logger='fwl')
    atmos, table = _gas_table(['N2', 'CH4', 'CO', 'S2'])
    star = tmp_path / 'star.sflux'
    star.write_text('200 1\n600 1')
    before = table.copy()
    rayleigh.add_missing_gases(atmos, star, T_STAR)
    assert np.all(table != before, axis=1).tolist() == [True, True, True, False]
    (record,) = caplog.records
    assert record.levelno == logging.INFO
    assert all(gas in record.getMessage() for gas in ('CO', 'S2', 'CH4'))
    assert 'NH3' not in record.getMessage()


@pytest.mark.parametrize('gas', ['CO', 'CH4'])
def test_a_file_with_1_gas_is_refused_by_name(gas):
    """SOCRATES keeps no table per gas for a file with 1 gas."""
    ray = SimpleNamespace(rayleigh_coeff=np.zeros(2))
    atmos = SimpleNamespace(gas_soc_names=[gas], spectrum=SimpleNamespace(Rayleigh=ray))
    with pytest.raises(RuntimeError, match='more than 1 gas'):
        rayleigh.add_missing_gases(atmos, 'unused', T_STAR)
    np.testing.assert_array_equal(ray.rayleigh_coeff, [0, 0])


@pytest.mark.parametrize(
    'data',
    ['500 1\n500 2', '550 1\n500 2', '500 1\n550 nan', '500 1\n500 nan\n550 1', '0 1\n550 2'],
)
def test_invalid_stellar_spectrum_cannot_change_scattering(tmp_path, data):
    """An invalid weight or wavelength must leave the methane factor intact."""
    atmos, table = _gas_table(['N2', 'CH4', 'CO'])
    before = table.copy()
    star = tmp_path / 'bad.sflux'
    star.write_text(data)
    with pytest.raises(ValueError, match='spectrum'):
        rayleigh.add_missing_gases(atmos, star, T_STAR)
    np.testing.assert_array_equal(table, before)


@pytest.mark.parametrize(
    'short, long', [(0.0, 550e-9), (550e-9, 500e-9), (500e-9, np.inf), (np.nan, 550e-9)]
)
def test_wrong_band_limits_leave_the_table_untouched(tmp_path, short, long):
    """A band limit that is no positive, finite and rising pair stops the run by its name."""
    atmos, table = _gas_table(['N2', 'CH4', 'CO'])
    before = table.copy()
    basic = atmos.spectrum.Basic
    basic.wavelength_short[1], basic.wavelength_long[1] = short, long
    star = tmp_path / 'star.sflux'
    star.write_text('500 1\n550 2')
    with pytest.raises(ValueError, match='wavelength limits'):
        rayleigh.add_missing_gases(atmos, star, T_STAR)
    np.testing.assert_array_equal(table, before)


def test_gas_table_writes_reach_socrates(tmp_path, monkeypatch):
    """Detect a write to a copy and reject a non-finite methane coefficient."""
    atmos, table = _gas_table(['N2', 'CH4'])
    before = table.copy()
    monkeypatch.setattr(_JuliaArray, '__setitem__', lambda *args: None)
    with pytest.raises(RuntimeError, match='SOCRATES'):
        rayleigh.add_missing_gases(atmos, tmp_path / 'unused', T_STAR)
    np.testing.assert_array_equal(table, before)
    table[0, 0] = np.nan
    with pytest.raises(RuntimeError, match='CH4'):
        rayleigh.add_missing_gases(atmos, tmp_path / 'unused', T_STAR)


def test_water_only_spectrum_needs_no_extra_data(caplog):
    """A water-only file has no per-gas table and keeps its total coefficient, with a warning."""
    values = np.array([3e-4, 2e-6])
    atmos = SimpleNamespace(
        gas_soc_names=['H2O'],
        spectrum=SimpleNamespace(Rayleigh=SimpleNamespace(rayleigh_coeff=values)),
    )
    rayleigh.add_missing_gases(atmos, 'unused', T_STAR)
    np.testing.assert_array_equal(values, [3e-4, 2e-6])
    (record,) = caplog.records
    assert record.levelno == logging.WARNING and 'no effect' in record.getMessage()
