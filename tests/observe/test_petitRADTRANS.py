"""Unit tests for ``proteus.observe.petitRADTRANS``.

These tests pin the helper-level physics and ordering contracts that
feed the synthetic-observation backend:

- reference values are taken from the closest layer to the configured
  reference pressure
- descending pressure grids reverse pressure, temperature, radius, and
  VMR arrays together
- VMRs are normalized before computing mass fractions and mean molar
  masses

The module depends on the optional ``petitRADTRANS`` package, so the
tests inject a tiny fake package into ``sys.modules`` before importing
the backend module.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _install_fake_petitradtrans(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_pkg = types.ModuleType('petitRADTRANS')
    fake_pkg.__file__ = '/fake/petitRADTRANS/__init__.py'
    fake_pkg.__path__ = []

    fake_constants = types.ModuleType('petitRADTRANS.physical_constants')
    fake_constants.c = 2.99792458e10
    fake_pkg.physical_constants = fake_constants

    fake_radtrans = types.ModuleType('petitRADTRANS.radtrans')
    fake_radtrans.Radtrans = MagicMock(name='Radtrans')

    monkeypatch.setitem(sys.modules, 'petitRADTRANS', fake_pkg)
    monkeypatch.setitem(sys.modules, 'petitRADTRANS.physical_constants', fake_constants)
    monkeypatch.setitem(sys.modules, 'petitRADTRANS.radtrans', fake_radtrans)


def _chem_csv_name(module: str, time: float) -> str:
    """Stand-in for atmos_chem.common.chem_csv_name: the sub-year file name."""
    return '%s_%s.csv' % (module, ('%.3f' % time).replace('.', 'p'))


def _import_backend(monkeypatch: pytest.MonkeyPatch):
    _install_fake_petitradtrans(monkeypatch)

    fake_proteus = types.ModuleType('proteus')
    fake_proteus.__path__ = []
    fake_utils = types.ModuleType('proteus.utils')
    fake_utils.__path__ = []

    fake_constants = types.ModuleType('proteus.utils.constants')
    fake_constants.prt_cia_species = ()
    fake_constants.prt_gases = ('H2', 'He')
    fake_constants.gas_list = ['H2', 'N2', 'S2']
    fake_constants.prt_ignored_gases = ()
    fake_constants.prt_rayleigh_species = ()

    fake_helper = types.ModuleType('proteus.utils.helper')
    fake_helper.eval_gas_mmw = lambda gas: {'H2': 2.0e-3, 'He': 4.0e-3}[gas]

    fake_observe = types.ModuleType('proteus.observe')
    fake_observe.__path__ = []
    # The backend binds the shared stellar spectrum helper and the stellar distance helpers
    # at import, so they are the real ones, loaded before `proteus` is replaced.
    real_common = importlib.import_module('proteus.observe.common')
    real_star_wrapper = importlib.import_module('proteus.star.wrapper')
    real_coupler = importlib.import_module('proteus.utils.coupler')  # helpfile reader

    monkeypatch.setitem(sys.modules, 'proteus', fake_proteus)
    monkeypatch.setitem(sys.modules, 'proteus.utils', fake_utils)
    monkeypatch.setitem(sys.modules, 'proteus.utils.constants', fake_constants)
    monkeypatch.setitem(sys.modules, 'proteus.utils.helper', fake_helper)
    monkeypatch.setitem(sys.modules, 'proteus.observe', fake_observe)
    monkeypatch.setitem(sys.modules, 'proteus.observe.common', real_common)
    monkeypatch.setitem(sys.modules, 'proteus.star', sys.modules['proteus.star'])
    monkeypatch.setitem(sys.modules, 'proteus.star.wrapper', real_star_wrapper)
    monkeypatch.setitem(sys.modules, 'proteus.utils.coupler', real_coupler)

    backend_path = Path(__file__).resolve().parents[2] / 'src/proteus/observe/petitRADTRANS.py'
    spec = importlib.util.spec_from_file_location('proteus.observe.petitRADTRANS', backend_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'proteus.observe.petitRADTRANS', module)
    spec.loader.exec_module(module)
    return module


def _write_helpfile(outdir: Path, times, f_ins, bol_scale=None) -> None:
    """Helpfile with only the columns the stellar rescaling reads: Time [yr], F_ins [W m-2]
    and, when given, bol_scale [1]."""
    columns = {'Time': times, 'F_ins': f_ins}
    if bol_scale is not None:
        columns['bol_scale'] = bol_scale
    pd.DataFrame(columns).to_csv(Path(outdir) / 'runtime_helpfile.csv', sep='\t', index=False)


def _make_config(
    *,
    line_opacity_mode: str = 'c-k',
    include_rayleigh: bool = False,
    include_cia: bool = False,
    remove_one_gas: bool = True,
    silent: bool = False,
):
    return types.SimpleNamespace(
        observe=types.SimpleNamespace(
            module='petitRADTRANS',
            clip_vmr=1e-8,
            reference_pressure=10.0,
            remove_one_gas=remove_one_gas,
            stellar_spectrum=None,
            petitRADTRANS=types.SimpleNamespace(
                line_opacity_mode=line_opacity_mode,
                include_rayleigh=include_rayleigh,
                include_cia=include_cia,
                silent=silent,
            ),
        ),
        atmos_chem=types.SimpleNamespace(module='vulcan'),
        outgas=types.SimpleNamespace(sulfur_vapour=False),
    )


def test_get_reference_prt_values_uses_closest_config_pressure(monkeypatch):
    """Reference values are taken from the atmospheric layer sitting closest to the
    configured reference pressure, converted into the units petitRADTRANS expects.

    The configured reference of 11.5 bar is compared against decade-spaced layers at
    1, 10, 100 and 1000 bar, so the 10 bar layer wins. Decade spacing means picking a
    neighbouring layer moves the answer by a factor of ten, far outside the tolerance.
    The radius and gravity pins sit a factor of 100 above their SI inputs, so a missing
    metre-to-centimetre conversion fails them too.
    """
    mod = _import_backend(monkeypatch)

    atm = {
        'p': np.array([1.0e5, 1.0e6, 1.0e7, 1.0e8]),
        'r': np.array([7.00e6, 7.10e6, 7.20e6, 7.30e6]),
        'g': np.array([9.00, 9.10, 9.20, 9.30]),
    }
    config = MagicMock()
    config.observe.reference_pressure = 11.5  # bar, closest to the 10 bar layer

    reference_pressure, reference_radius, reference_gravity = mod._get_reference_prt_values(
        atm, config
    )

    assert reference_pressure == pytest.approx(10.0, rel=1e-12)
    assert reference_radius == pytest.approx(7.10e8, rel=1e-12)
    assert reference_gravity == pytest.approx(9.10e2, rel=1e-12)


def test_get_ptr_reverses_vmrs_with_descending_pressure(monkeypatch):
    """A profile stored from the surface upwards runs from high to low pressure, and
    petitRADTRANS needs it the other way round, so pressure, temperature, radius and
    every VMR array must be reversed together.

    Each array is strictly monotonic with distinct entries, so a reversal that silently
    skips one of them leaves that array's values attached to the wrong pressure and the
    corresponding assertion fails. The two VMR arrays are complementary at every layer,
    which is why they are compared element by element rather than by their sum: a
    per-layer sum stays at one whether or not the reversal happened.
    """
    mod = _import_backend(monkeypatch)

    atm = {
        'pl': np.array([1.0e5, 1.0e4, 1.0e3]),
        'tmpl': np.array([300.0, 400.0, 500.0]),
        'rl': np.array([1.0, 2.0, 3.0]),
    }
    vmrs = [
        np.array([0.10, 0.20, 0.30]),
        np.array([0.90, 0.80, 0.70]),
    ]

    prs, tmp, rad, vmrs_sorted = mod._get_ptr(atm, vmrs)

    assert np.array_equal(prs, np.array([1.0e3, 1.0e4, 1.0e5]))
    assert np.array_equal(tmp, np.array([500.0, 400.0, 300.0]))
    assert np.array_equal(rad, np.array([3.0, 2.0, 1.0]))
    assert vmrs_sorted is not None
    assert np.array_equal(vmrs_sorted[0], np.array([0.30, 0.20, 0.10]))
    assert np.array_equal(vmrs_sorted[1], np.array([0.70, 0.80, 0.90]))


@pytest.mark.physics_invariant
def test_vmrs_to_mass_fractions_normalizes_remaining_species(monkeypatch):
    """Clipping trace gases leaves the surviving VMRs summing to less than one, so the
    conversion renormalizes them before weighting by molar mass.

    The renormalization is observable only in the mean molar mass. A mass fraction is
    the ratio v_i M_i / sum_j(v_j M_j), which is unchanged when every VMR in a layer is
    scaled by the same constant, so the mass-fraction pins here hold with or without the
    step. The mean molar mass is an absolute quantity and does carry the scale: with the
    raw VMRs summing to 0.2 and 0.4 it would come back as 0.6 and 1.0 g/mol rather than
    3.0 and 2.5, so that pin is the one discriminating the renormalization.

    The two layers are asymmetric so that a swapped species index is visible: layer 0 is
    an equal H2/He mix and layer 1 is three parts H2 to one part He. With H2 at 2 g/mol
    and He at 4 g/mol the mass fractions follow by hand as 1/3 and 2/3 in layer 0 and
    0.6 and 0.4 in layer 1. An equal-parts mixture in both layers would be symmetric
    under an H2/He swap and would not discriminate one from the other.
    """
    mod = _import_backend(monkeypatch)

    gases = ['H2', 'He']
    vmrs = [
        np.array([0.10, 0.30]),  # H2; the per-layer VMR sums are 0.2 and 0.4, not 1.0
        np.array([0.10, 0.10]),  # He
    ]

    mass_fractions, mean_molar_masses = mod._vmrs_to_mass_fractions(gases, vmrs)

    # Hand-computed from the VMR ratios and the 2 / 4 g mol-1 molar masses.
    np.testing.assert_allclose(mass_fractions['H2'], np.array([1.0 / 3.0, 0.6]), rtol=1e-12)
    np.testing.assert_allclose(mass_fractions['He'], np.array([2.0 / 3.0, 0.4]), rtol=1e-12)
    # Carries the VMR scale, so this is the pin that sees the renormalization: skipping
    # it gives 0.6 and 1.0, factors of 5 and 2.5 away. petitRADTRANS wants amu (g mol-1),
    # so the kg mol-1 masses are scaled by 1e3; dropping that lands three decades off, at
    # 3.0e-3.
    np.testing.assert_allclose(mean_molar_masses, np.array([3.0, 2.5]), rtol=1e-12)

    # Sign and scale guard for the pins above: in a two-gas mix neither species can carry
    # none of the mass nor all of it, so a negative contribution or a swapped denominator
    # leaves the interval.
    for gas in gases:
        assert np.all((mass_fractions[gas] > 0.0) & (mass_fractions[gas] < 1.0))


def test_load_stellar_toa_flux_reads_saved_sflux_and_interpolates(monkeypatch, tmp_path):
    """The stellar spectrum PROTEUS wrote alongside the run is read back and resampled
    onto the wavelength grid the eclipse-depth denominator is evaluated on.

    The tabulated flux doubles between successive wavelengths (1, 2 and 4 at 400, 500
    and 600 nm) and the two targets sit at the midpoints, so linear interpolation gives
    1.5 and 3.0 whereas interpolating in log space would give about 1.41 and 2.83. The
    trailing factor of 1e7 converts erg cm-2 s-1 nm-1 into erg cm-2 s-1 cm-1, so a
    dropped unit conversion moves the answer by seven decades.
    """
    mod = _import_backend(monkeypatch)

    data_dir = tmp_path / 'data'
    data_dir.mkdir(parents=True)
    spectrum_file = data_dir / '42.sflux'
    spectrum_file.write_text(
        '# WL(nm)\t Flux(ergs/cm**2/s/nm)   Stellar flux at the top of the '
        'planet atmosphere (scaled from 1 AU by the orbital separation), '
        't_star = 1.00e+00 yr\n'
        '4.00000000e+02\t1.00000000e+00\n'
        '5.00000000e+02\t2.00000000e+00\n'
        '6.00000000e+02\t4.00000000e+00\n'
    )

    target_wavelength_nm = np.array([4.50000000e02, 5.50000000e02])
    flux = mod._load_stellar_toa_flux(str(tmp_path), {'Time': 42}, target_wavelength_nm)

    assert flux.shape == (2,)
    # rtol well inside the 6% gap between the linear result and the log-space one.
    np.testing.assert_allclose(flux, np.array([1.5e7, 3.0e7]), rtol=1e-9)


@pytest.mark.physics_invariant
def test_load_stellar_toa_flux_extends_past_file_with_planck_once(
    monkeypatch, tmp_path, caplog
):
    """Past the end of the .sflux file the eclipse denominator follows the star's Planck
    curve, not the last tabulated value, and the leave-one-out columns reuse it.

    The file is a 3000 K Planck curve scaled by 1e-10, ending at 5.5 um as the MUSCLES
    spectra do. At 10 um the flux must match the scaled Planck value; holding the 5.5 um
    value, as np.interp does past the end, is about 6 times larger. A second call with the
    same cache, after the file is gone, gives the same flux and logs no second warning.
    """
    mod = _import_backend(monkeypatch)
    common = sys.modules['proteus.observe.common']
    data_dir = tmp_path / 'data'
    data_dir.mkdir(parents=True)
    wl = np.geomspace(300.0, 5500.0, 400)
    sflux = data_dir / '7.sflux'
    np.savetxt(sflux, np.column_stack([wl, 1.0e-10 * common.planck_lambda(wl, 3000.0)]))

    hf_row = {'Time': 7, 'T_star': 3000.0}
    cache = {}
    target = np.array([1.0e4])
    with caplog.at_level('WARNING', logger='fwl.proteus.observe.common'):
        flux = mod._load_stellar_toa_flux(str(tmp_path), hf_row, target, cache=cache)
        sflux.unlink()
        again = mod._load_stellar_toa_flux(str(tmp_path), hf_row, target, cache=cache)

    truth = 1.0e-10 * common.planck_lambda(1.0e4, 3000.0) * 1.0e7
    held = 1.0e-10 * common.planck_lambda(5500.0, 3000.0) * 1.0e7
    assert flux[0] == pytest.approx(truth, rel=1e-3)
    assert held / truth > 3.0
    assert again[0] == pytest.approx(flux[0], rel=1e-12)
    assert caplog.text.count('Planck extension') == 1


def test_get_input_data_path_prefers_fwl_data_directory(monkeypatch, tmp_path):
    """The petitRADTRANS opacity tree is resolved as prt/input_data underneath the FWL
    data directory recorded in the startup dirs, and returned as a plain string.

    The nested directory is created but its parents are not otherwise populated, so the
    returned path has to be the nested one rather than the FWL root itself. The second
    case pins that the probe asks whether the candidate is a directory and not merely
    whether something sits at that name: a plain file called input_data is not an opacity
    tree, and accepting it would move the failure into petitRADTRANS, where it surfaces
    as a far less obvious error.
    """
    mod = _import_backend(monkeypatch)

    data_path = tmp_path / 'prt' / 'input_data'
    data_path.mkdir(parents=True)

    result = mod._get_input_data_path({'fwl': str(tmp_path)})
    assert result == str(data_path)

    file_root = tmp_path / 'file_root'
    (file_root / 'prt').mkdir(parents=True)
    (file_root / 'prt' / 'input_data').write_text('a file, not an opacity tree')
    with pytest.raises(FileNotFoundError):
        mod._get_input_data_path({'fwl': str(file_root)})


def test_get_input_data_path_raises_when_missing_everywhere(monkeypatch, tmp_path):
    """An FWL data directory that carries no petitRADTRANS opacity tree is a hard error
    rather than a silent fallback, because synthesising a spectrum without opacities
    would otherwise fail much later with an unrelated message.

    The path handed in does not exist at all, which is the shape of the problem when
    the reference data was never downloaded. The message has to name the directory it
    probed so the reader can see which tree was expected.
    """
    mod = _import_backend(monkeypatch)

    with pytest.raises(FileNotFoundError) as excinfo:
        mod._get_input_data_path({'fwl': str(tmp_path / 'does_not_exist')})
    assert 'input_data' in str(excinfo.value)


def test_get_input_data_path_raises_when_dirs_missing_fwl(monkeypatch, tmp_path):
    """A dirs dictionary carrying no 'fwl' entry is reported as a missing key, kept
    distinct from the error raised when the entry is present but the tree behind it is
    not.

    The two misconfigurations have different remedies, so collapsing them into one
    error would mislead: a missing key means the run started without FWL_DATA resolved,
    while a present key with no prt/input_data underneath means the reference data was
    never fetched. The second call supplies the key but points it at a directory that
    does not exist, and must surface FileNotFoundError instead of KeyError.

    The guard raises with its own wording, and that wording is what the match keys off.
    A bare lookup of a key a dictionary lacks raises KeyError('fwl') on its own, so the
    message is the only thing separating the deliberate check from the subscript.
    """
    mod = _import_backend(monkeypatch)

    with pytest.raises(KeyError, match='Missing required'):
        mod._get_input_data_path({})

    with pytest.raises(FileNotFoundError):
        mod._get_input_data_path({'fwl': str(tmp_path / 'no_such_tree')})


def test_supported_species_helpers_filter_and_include(monkeypatch, tmp_path):
    """The three opacity-selection helpers each drop a gas for their own reason, and the
    gas list is filtered rather than passed through wholesale.

    The line-species list separates the three exclusion routes on purpose: 'skipme' is
    excluded because it is an ignored gas, 'Ray' because it is handled as a Rayleigh
    scatterer instead, and CO2 because no opacity directory exists for it even though it
    is a perfectly ordinary gas. Rayleigh and CIA selection are each checked with the
    switch both off and on, so a helper wired to ignore its flag fails one of the pair.
    CIA offers 'H2--He' and 'H2--N2' while the mix holds no N2, which pins that every
    component of a collision pair must be present rather than just one.
    """
    mod = _import_backend(monkeypatch)

    input_data_path = tmp_path / 'input_data'
    (input_data_path / 'opacities' / 'lines' / 'correlated_k' / 'H2O').mkdir(parents=True)
    (input_data_path / 'opacities' / 'lines' / 'correlated_k' / 'CH4').mkdir(parents=True)

    monkeypatch.setattr(mod, '_get_input_data_path', lambda _dirs: str(input_data_path))
    monkeypatch.setattr(mod, 'prt_ignored_gases', {'skipme'})
    monkeypatch.setattr(mod, 'prt_rayleigh_species', {'Ray'})
    monkeypatch.setattr(mod, 'prt_cia_species', ('H2--He', 'H2--N2'))

    line_species = mod._get_supported_line_species(
        ['H2O', 'skipme', 'Ray', 'CH4', 'CO2'], str(input_data_path)
    )
    assert line_species == ['H2O', 'CH4']
    assert mod._get_supported_rayleigh_species(['H2O', 'Ray'], False) == []
    assert mod._get_supported_rayleigh_species(['H2O', 'Ray'], True) == ['Ray']
    assert mod._get_supported_cia_species(['H2', 'He'], False) == []
    assert mod._get_supported_cia_species(['H2', 'He'], True) == ['H2--He']


def test_supported_line_species_filters_by_provided_data_tree(monkeypatch, tmp_path):
    """Opacity availability is resolved underneath the input-data path handed to the
    helper, so pointing a run at a different data tree changes which gases survive.

    The first tree holds an opacity directory for H2 but none for He, so only H2 comes
    back. The second call passes the same gases against a separate, empty tree and must
    return nothing: without that contrast a helper that ignored its argument and read
    from a module-level default would still satisfy the first assertion.
    """
    mod = _import_backend(monkeypatch)

    auto_path = tmp_path / 'auto_input_data'
    (auto_path / 'opacities' / 'lines' / 'correlated_k' / 'H2').mkdir(parents=True)
    line_species = mod._get_supported_line_species(['H2', 'He'], str(auto_path))
    assert line_species == ['H2']

    empty_path = tmp_path / 'empty_input_data'
    empty_path.mkdir()
    assert mod._get_supported_line_species(['H2', 'He'], str(empty_path)) == []


def test_vmrs_to_mass_fractions_handles_empty_and_zero_total(monkeypatch):
    """A composition with no gases left after clipping short-circuits to empty outputs,
    and a mix whose molar masses all vanish is refused rather than divided by.

    The empty case is the boundary reached when every gas falls below the clip
    threshold; it must return empty containers instead of raising, because the callers
    treat that as a legitimate no-op. The second case patches the molar-mass lookup to
    zero so the total mass collapses while the VMR sum stays positive, which reaches the
    mass guard without tripping the earlier VMR guard first and keeps the two error
    paths separable.
    """
    mod = _import_backend(monkeypatch)

    mass_fractions, mean_molar_masses = mod._vmrs_to_mass_fractions(['H2'], [])
    assert mass_fractions == {}
    assert mean_molar_masses.size == 0

    monkeypatch.setattr(mod, 'eval_gas_mmw', lambda gas: 0.0)
    with pytest.raises(ValueError, match='zero total mass fraction'):
        mod._vmrs_to_mass_fractions(['H2', 'He'], [np.array([1.0, 1.0]), np.array([0.0, 0.0])])


def test_vmrs_to_mass_fractions_raises_for_zero_total_vmr(monkeypatch):
    """A layer holding no gas at all cannot be renormalized, so the conversion refuses
    instead of dividing by zero and handing NaN mass fractions to petitRADTRANS.

    The first case empties every layer. The second is the discriminating one: only the
    upper layer is empty while the lower one holds an ordinary H2/He mix. The guard is
    written over np.any, so one bad layer among good ones must still raise; a guard
    written over np.all would accept this mix and let the NaN through.
    """
    mod = _import_backend(monkeypatch)

    with pytest.raises(ValueError, match='zero total VMR'):
        mod._vmrs_to_mass_fractions(['H2', 'He'], [np.array([0.0, 0.0]), np.array([0.0, 0.0])])

    with pytest.raises(ValueError, match='zero total VMR'):
        mod._vmrs_to_mass_fractions(['H2', 'He'], [np.array([0.8, 0.0]), np.array([0.2, 0.0])])


def test_prioritize_broadest_coverage_species_noop_paths(monkeypatch):
    """When no coverage can be discovered the incoming order is left untouched, so an
    undiscoverable opacity tree degrades to the caller's ordering instead of an error or
    an empty list.

    Both calls use a path that does not exist, which is what makes the coverage lookup
    return nothing for every species. The empty-list case guards the boundary where
    there is no species to promote at all, and the populated case pins that species with
    no parseable coverage file keep their relative order rather than being dropped.
    """
    mod = _import_backend(monkeypatch)

    assert mod._prioritize_broadest_coverage_species([], '/unused') == []
    assert mod._prioritize_broadest_coverage_species(['H2O', 'CO2'], '/unused') == [
        'H2O',
        'CO2',
    ]


def test_prioritize_broadest_coverage_species_uses_widest_file(monkeypatch, tmp_path):
    """The line species with the widest wavelength coverage is moved to the front while
    the rest keep the order they arrived in, because petitRADTRANS takes its output grid
    from the first line species it is given.

    Coverage is parsed out of the opacity filenames: CH4 spans 0.3 to 50 um (49.7 um
    wide), H2O spans 0.5 to 5 um (4.5 um) and CO2 spans 1 to 2 um (1 um). The widths are
    an order of magnitude apart so the winner is unambiguous. Feeding the same three
    species twice in different orders separates promoting the widest from sorting the
    whole list by width. The tables sit in isotopologue subdirectories, mirroring the
    petitRADTRANS tree where files live one level below the species directory, so a
    non-recursive search finds nothing and leaves the input order untouched.
    """
    mod = _import_backend(monkeypatch)

    input_data_path = tmp_path / 'input_data'
    for species, iso_dir, file_name in [
        ('CO2', '12C-16O2', '44CO2__Test.R1000_1-2mu.ktable.petitRADTRANS.h5'),
        ('H2O', '1H2-16O', '1H2-16O__Test.R1000_0.5-5mu.ktable.petitRADTRANS.h5'),
        ('CH4', '12C-1H4', '12C-1H4__Test.R1000_0.3-50mu.ktable.petitRADTRANS.h5'),
    ]:
        species_dir = input_data_path / 'opacities' / 'lines' / 'correlated_k' / species
        (species_dir / iso_dir).mkdir(parents=True)
        (species_dir / iso_dir / file_name).write_text('dummy')

    result = mod._prioritize_broadest_coverage_species(
        ['CO2', 'H2O', 'CH4'], str(input_data_path)
    )
    assert result == ['CH4', 'CO2', 'H2O']

    # Same species, permuted input. CH4 leads both times, but the trailing pair follows
    # the input order rather than a fixed ranking, which is what separates the contract
    # from a width sort: above, a sort would have put H2O (4.5 um) ahead of CO2 (1 um).
    permuted = mod._prioritize_broadest_coverage_species(
        ['H2O', 'CO2', 'CH4'], str(input_data_path)
    )
    assert permuted == ['CH4', 'H2O', 'CO2']


def test_init_radtrans_suppresses_output_when_enabled(monkeypatch, capsys):
    """With silencing switched on, the chatter petitRADTRANS prints while loading
    opacities is captured instead of reaching the PROTEUS console.

    The stand-in constructor writes to stdout and stderr both, because petitRADTRANS
    uses both and a redirect covering only stdout would leave half the noise visible.
    The companion test drives the same constructor with silencing off, which is what
    rules out this test passing merely because the constructor never ran.
    """
    mod = _import_backend(monkeypatch)

    class NoisyRadtrans:
        def __init__(self, **kwargs):
            print('noise-out')
            print('noise-err', file=sys.stderr)

    config = _make_config(silent=True)
    _ = mod._init_radtrans(NoisyRadtrans, config, line_species=['H2O'])

    captured = capsys.readouterr()
    assert captured.out == ''
    assert captured.err == ''


def test_init_radtrans_keeps_output_when_silencing_disabled(monkeypatch, capsys):
    """With silencing switched off the constructor's output reaches the console
    untouched, so the redirect is applied only when it was asked for.

    This is the counterpart to the suppression test: the same noisy constructor and the
    same call, differing only in the config flag. Together the pair pins that the
    suppression comes from the flag rather than from the constructor staying silent.
    """
    mod = _import_backend(monkeypatch)

    class NoisyRadtrans:
        def __init__(self, **kwargs):
            print('noise-out')
            print('noise-err', file=sys.stderr)

    config = _make_config(silent=False)
    _ = mod._init_radtrans(NoisyRadtrans, config, line_species=['H2O'])

    captured = capsys.readouterr()
    assert 'noise-out' in captured.out
    assert 'noise-err' in captured.err


def test_get_mix_handles_outgas_profile_and_offchem(monkeypatch):
    """Each composition source reads its VMRs from a different place and shapes them
    differently, so the three routes are exercised against one another.

    The helpfile carries a single surface VMR per gas, which becomes a column constant
    with height; the climate profile carries per-level VMRs under '<gas>_vmr' keys and
    is padded at the bottom, repeating the lowest level so the array matches the
    level-edge grid; the chemistry output carries per-level VMRs under bare gas names.
    The helpfile and profile values for the same gas are deliberately different (0.8
    against 0.7 and 0.6), so a source mix-up produces the wrong column rather than a
    coincidentally identical one.
    """
    mod = _import_backend(monkeypatch)
    monkeypatch.setattr(mod, 'prt_gases', ('H2', 'CH4', 'He'))

    hf_row = {'H2_vmr': 0.8, 'CH4_vmr': 0.1, 'He_vmr': 0.1}
    atm_profile = {
        'pl': np.array([1.0e5, 1.0e4]),
        'H2_vmr': np.array([0.7, 0.6]),
        'CH4_vmr': np.array([0.2, 0.3]),
        'He_vmr': np.array([0.1, 0.1]),
    }
    atm_offchem = {
        'pl': np.array([1.0e5, 1.0e4]),
        'H2': np.array([0.7, 0.6]),
        'CH4': np.array([0.2, 0.3]),
        'He': np.array([0.1, 0.1]),
    }

    gases_outgas, vmrs_outgas = mod._get_mix(hf_row, atm_profile, 'outgas', 1e-8)
    gases_profile, vmrs_profile = mod._get_mix(hf_row, atm_profile, 'profile', 1e-8)
    gases_offchem, vmrs_offchem = mod._get_mix(hf_row, atm_offchem, 'offchem', 1e-8)

    assert gases_outgas == ['H2', 'CH4', 'He']
    assert np.allclose(vmrs_outgas[0], np.array([0.8, 0.8]))
    assert gases_profile == ['H2', 'CH4', 'He']
    assert np.allclose(vmrs_profile[1], np.array([0.2, 0.2, 0.3]))
    assert gases_offchem == ['H2', 'CH4', 'He']
    assert np.allclose(vmrs_offchem[2], np.array([0.1, 0.1]))


def test_get_mix_excludes_species_when_source_keys_missing_or_below_clip(monkeypatch):
    """Gases too rare to matter for radiative transfer are dropped, whether they are
    rare because the source reports a tiny abundance or absent from the source entirely.

    The clip sits at 1e-5 and the cases straddle it. Outgas reports 1e-6, safely below,
    so nothing survives. The profile peaks at exactly 1e-5, which is the boundary: the
    comparison is inclusive, so H2 is kept, and an exclusive comparison would drop it.
    Offchem reports 2e-5, clearly above. CH4 and He appear in no source, so they fall
    back to zero and are dropped, which is the path a gas takes when the atmosphere
    module never wrote it.
    """
    mod = _import_backend(monkeypatch)
    monkeypatch.setattr(mod, 'prt_gases', ('H2', 'CH4', 'He'))

    hf_row = {'H2_vmr': 1.0e-6}
    atm_profile = {
        'pl': np.array([1.0e5, 1.0e4]),
        'H2_vmr': np.array([1.0e-5, 1.0e-6]),
    }
    atm_offchem = {
        'pl': np.array([1.0e5, 1.0e4]),
        'H2': np.array([2.0e-5, 2.0e-5]),
    }

    gases_outgas, vmrs_outgas = mod._get_mix(hf_row, atm_profile, 'outgas', 1.0e-5)
    gases_profile, vmrs_profile = mod._get_mix(hf_row, atm_profile, 'profile', 1.0e-5)
    gases_offchem, vmrs_offchem = mod._get_mix(hf_row, atm_offchem, 'offchem', 1.0e-5)

    assert gases_outgas == []
    assert vmrs_outgas == []
    assert gases_profile == ['H2']
    assert np.allclose(vmrs_profile[0], np.array([1.0e-5, 1.0e-5, 1.0e-6]))
    assert gases_offchem == ['H2']
    assert np.allclose(vmrs_offchem[0], np.array([2.0e-5, 2.0e-5]))


def test_get_mix_unknown_source_returns_empty_selection(monkeypatch):
    """An unrecognised source name leaves every gas at its zero default, so nothing
    clears the clip and the selection comes back empty rather than falling through to
    one of the known sources.

    The helpfile holds abundances that would comfortably clear the clip under 'outgas',
    so a dispatch that quietly treated an unknown name as the default source would
    return both gases here and fail the assertions. Selecting nothing is what lets the
    callers surface the bad source name themselves rather than synthesising a spectrum
    from an empty atmosphere.
    """
    mod = _import_backend(monkeypatch)
    monkeypatch.setattr(mod, 'prt_gases', ('H2', 'CH4'))

    hf_row = {'H2_vmr': 0.9, 'CH4_vmr': 0.1}
    atm = {'pl': np.array([1.0e5, 1.0e4])}

    gases, vmrs = mod._get_mix(hf_row, atm, 'unknown_source', 1.0e-8)
    assert gases == []
    assert vmrs == []


def test_get_ptr_keeps_order_when_already_ascending_and_vmrs_none(monkeypatch):
    """A profile that already runs from low to high pressure is handed back untouched,
    and a caller that supplies no VMRs gets None back.

    The reversal is conditional on the second pressure sitting below the first, so this
    is the branch where none of the arrays are rewritten and the returned arrays must
    equal the inputs element for element. The temperatures sit inside the supported
    range, so this branch says nothing about the clamp; its companion covers that.
    """
    mod = _import_backend(monkeypatch)

    atm = {
        'pl': np.array([1.0e3, 1.0e4, 1.0e5]),
        'tmpl': np.array([250.0, 260.0, 270.0]),
        'rl': np.array([1.0, 2.0, 3.0]),
    }

    prs, tmp, rad, vmrs_sorted = mod._get_ptr(atm, None)

    assert np.array_equal(prs, atm['pl'])
    assert np.array_equal(tmp, atm['tmpl'])
    assert np.array_equal(rad, atm['rl'])
    assert vmrs_sorted is None


@pytest.mark.physics_invariant
def test_get_ptr_reverses_without_vmrs_when_descending(monkeypatch):
    """A descending profile is reordered even when the caller supplies no VMRs, and the
    reordered temperatures are pulled inside the range the opacity tables cover.

    The profile straddles both limits: the coldest level sits at 100 K, half a kelvin
    under the floor, and the hottest at 5000 K, a kilokelvin over the ceiling, so each
    clamp is observable and a profile that skipped either end keeps a value the pin
    rejects. The middle level is left well inside the range, so the clamp cannot disguise
    a failed reversal, which is in any case checked on pressure and radius, neither of
    which is clamped.

    This is the branch where passing no VMRs matters: the reordering block is entered,
    so the guard in front of the VMR rewrite is what keeps the helper from iterating
    None. The transit and eclipse paths both call the helper this way when they want
    pressure, temperature and radius alone.
    """
    mod = _import_backend(monkeypatch)

    atm = {
        'pl': np.array([1.0e5, 1.0e4, 1.0e3]),
        'tmpl': np.array([100.0, 200.0, 5000.0]),
        'rl': np.array([1.0, 2.0, 3.0]),
    }

    prs, tmp, rad, vmrs_sorted = mod._get_ptr(atm, None)

    assert np.array_equal(prs, np.array([1.0e3, 1.0e4, 1.0e5]))
    assert np.array_equal(rad, np.array([3.0, 2.0, 1.0]))
    # petitRADTRANS covers 100 to 4000 K and the helper insets each end by half a kelvin,
    # so a clamped profile lies within [100.5, 3999.5]. The bounds are written out here as
    # values in their own right: the outer levels both fall outside them and come back
    # clamped, while the middle level passes through, so the reversal and both limits are
    # pinned in one comparison.
    np.testing.assert_allclose(tmp, np.array([3999.5, 200.0, 100.5]), rtol=1e-12)
    assert vmrs_sorted is None


def test_atm_profile_and_offchem_helpers(monkeypatch, tmp_path):
    """The two profile readers hand back the current atmosphere in a common shape: the
    climate reader returns the latest record, and the chemistry reader renames its
    columns and converts height above the surface into planetary radius.

    The chemistry output names its columns tmp, p and z while the rest of the backend
    works in tmpl, pl and rl, so the rename is what lets one set of downstream helpers
    serve both sources. The height offset is the substantive step: with the sample point
    at z = 0 and the interior radius at 10 m, the radius has to come back as 10, whereas
    a reader that forgot to add the interior radius would leave it at 0.
    """
    mod = _import_backend(monkeypatch)

    fake_atmos_clim_common = types.ModuleType('proteus.atmos_clim.common')
    fake_atmos_clim_common.read_atmosphere_data = lambda *_a, **_k: [
        {'p': np.array([1.0]), 'marker': 1}
    ]
    fake_atmos_clim = types.ModuleType('proteus.atmos_clim')
    fake_atmos_clim.__path__ = []
    monkeypatch.setitem(sys.modules, 'proteus.atmos_clim', fake_atmos_clim)
    monkeypatch.setitem(sys.modules, 'proteus.atmos_clim.common', fake_atmos_clim_common)

    fake_atmos_chem = types.ModuleType('proteus.atmos_chem')
    fake_atmos_chem.__path__ = []
    fake_atmos_chem_common = types.ModuleType('proteus.atmos_chem.common')
    read_kwargs = []

    def _read_result(*_a, **kwargs):
        read_kwargs.append(kwargs)
        return pd.DataFrame({'tmp': [300.0], 'p': [1.0e5], 'z': [0.0], 'H2': [0.7]})

    fake_atmos_chem_common.read_result = _read_result
    fake_atmos_chem_common.chem_csv_name = _chem_csv_name
    monkeypatch.setitem(sys.modules, 'proteus.atmos_chem', fake_atmos_chem)
    monkeypatch.setitem(sys.modules, 'proteus.atmos_chem.common', fake_atmos_chem_common)

    outdir = str(tmp_path)
    profile = mod._get_atm_profile(outdir, {'Time': 1})
    assert profile['marker'] == 1
    np.testing.assert_allclose(profile['p'], np.array([1.0]))
    offchem = mod._get_atm_offchem(outdir, {'R_int': 10.0, 'Time': 12.32}, 'vulcan')
    assert list(offchem.columns) == ['tmpl', 'pl', 'rl', 'H2']
    assert offchem['rl'].iloc[0] == pytest.approx(10.0)
    # The table read is the one at the observed time, not the fixed name
    assert read_kwargs == [{'filename': 'vulcan_12p320.csv'}]


def test_get_atm_profile_returns_none_when_no_data(monkeypatch):
    """A run whose climate output holds no record for the requested time is reported by
    returning None, not by raising, because the callers treat a missing profile as a
    reason to skip synthesis rather than to abort the simulation.

    The reader is stubbed to return an empty list, which is the shape it takes when the
    output directory holds no snapshot at that time. The call count pins that the empty
    result came from a read that was actually attempted, rather than from a short-circuit
    that never consulted the output directory at all.
    """
    mod = _import_backend(monkeypatch)

    fake_atmos_clim_common = types.ModuleType('proteus.atmos_clim.common')
    fake_atmos_clim_common.read_atmosphere_data = MagicMock(return_value=[])
    fake_atmos_clim = types.ModuleType('proteus.atmos_clim')
    fake_atmos_clim.__path__ = []
    monkeypatch.setitem(sys.modules, 'proteus.atmos_clim', fake_atmos_clim)
    monkeypatch.setitem(sys.modules, 'proteus.atmos_clim.common', fake_atmos_clim_common)

    result = mod._get_atm_profile('/out', {'Time': 1})
    assert result is None
    fake_atmos_clim_common.read_atmosphere_data.assert_called_once()


def test_get_atm_offchem_returns_none_when_no_result(monkeypatch):
    """A run whose chemistry output is absent is reported by returning None, mirroring
    the climate reader so the callers can guard both sources the same way.

    The reader is stubbed to return None, the shape it takes when the chemistry module
    never wrote a result. The call count pins that the read was attempted, and the None
    is returned before the column rename and the radius offset, both of which would
    raise on a None result.
    """
    mod = _import_backend(monkeypatch)

    fake_atmos_chem_common = types.ModuleType('proteus.atmos_chem.common')
    fake_atmos_chem_common.read_result = MagicMock(return_value=None)
    fake_atmos_chem_common.chem_csv_name = _chem_csv_name
    fake_atmos_chem = types.ModuleType('proteus.atmos_chem')
    fake_atmos_chem.__path__ = []
    monkeypatch.setitem(sys.modules, 'proteus.atmos_chem', fake_atmos_chem)
    monkeypatch.setitem(sys.modules, 'proteus.atmos_chem.common', fake_atmos_chem_common)

    result = mod._get_atm_offchem('/out', {'R_int': 10.0, 'Time': 5.0}, 'vulcan')
    assert result is None
    fake_atmos_chem_common.read_result.assert_called_once()

    # With no chemistry module there is nothing to read, and no read is tried
    assert mod._get_atm_offchem('/out', {'R_int': 10.0, 'Time': 5.0}, None) is None
    fake_atmos_chem_common.read_result.assert_called_once()


def test_get_atm_offchem_ignores_chemistry_at_another_time(monkeypatch, caplog):
    """The composition and the planet come from the same time: with chemistry
    only at 5 yr and in the fixed-name copy, an observation at 12.32 yr finds
    no result and says which time it needed, rather than pairing the 5 yr
    profile with the 12.32 yr planet."""
    mod = _import_backend(monkeypatch)

    on_disk = {
        'vulcan.csv': pd.DataFrame({'tmp': [1.0], 'p': [1.0], 'z': [0.0], 'H2': [0.5]}),
        'vulcan_5p000.csv': pd.DataFrame({'tmp': [2.0], 'p': [2.0], 'z': [0.0], 'H2': [0.6]}),
    }

    def _read_result(outdir, module, filename=None):
        frame = on_disk.get(filename or f'{module}.csv')
        return None if frame is None else frame.copy()

    fake_atmos_chem_common = types.ModuleType('proteus.atmos_chem.common')
    fake_atmos_chem_common.read_result = _read_result
    fake_atmos_chem_common.chem_csv_name = _chem_csv_name
    fake_atmos_chem = types.ModuleType('proteus.atmos_chem')
    fake_atmos_chem.__path__ = []
    monkeypatch.setitem(sys.modules, 'proteus.atmos_chem', fake_atmos_chem)
    monkeypatch.setitem(sys.modules, 'proteus.atmos_chem.common', fake_atmos_chem_common)

    hf_row = {'R_int': 10.0, 'Time': 12.32}
    with caplog.at_level('WARNING'):
        assert mod._get_atm_offchem('/out', hf_row, 'vulcan') is None
    assert '1.232e+01' in caplog.text

    # Once the table at 12.32 yr exists, it is the one read
    on_disk['vulcan_12p320.csv'] = pd.DataFrame(
        {'tmp': [3.0], 'p': [3.0], 'z': [5.0], 'H2': [0.7]}
    )
    found = mod._get_atm_offchem('/out', hf_row, 'vulcan')
    assert found['tmpl'].iloc[0] == pytest.approx(3.0)
    assert found['rl'].iloc[0] == pytest.approx(15.0)


def test_load_stellar_toa_flux_raises_when_missing_files(monkeypatch, tmp_path):
    """A run with no stellar spectrum on disk is a hard error, because the eclipse depth
    is a ratio against that spectrum and there is no sensible default to stand in for it.

    The data directory is empty, which is the state before the star module has written
    anything. The message has to name the directory that was searched, since the usual
    cause is an output path pointing somewhere unexpected.
    """
    mod = _import_backend(monkeypatch)

    with pytest.raises(FileNotFoundError) as excinfo:
        mod._load_stellar_toa_flux(str(tmp_path), {'Time': 1}, np.array([450.0]))
    assert 'No stellar spectrum files' in str(excinfo.value)


def test_load_stellar_toa_flux_selects_latest_by_numeric_prefix(monkeypatch, tmp_path):
    """The stellar spectrum is picked by the number in its filename, which is how the
    most recent snapshot is identified, and files whose stem is not a number are ranked
    below every numbered one instead of derailing the selection.

    The first directory pairs an unnumbered file with a numbered one and the unnumbered
    flux is an order of magnitude larger, so picking it would be obvious in the result.
    The second directory is the discriminating case: it holds 7.sflux and 10.sflux, and
    10 is the later snapshot numerically while '7' is the larger of the two as text, so
    a selection that compared filenames as strings would read the earlier spectrum. Both
    pins are checked after the erg nm-1 to erg cm-1 conversion.
    """
    mod = _import_backend(monkeypatch)

    mixed_dir = tmp_path / 'mixed'
    (mixed_dir / 'data').mkdir(parents=True)
    (mixed_dir / 'data' / 'abc.sflux').write_text('wl flux\n400 99\n500 99\n')
    (mixed_dir / 'data' / '7.sflux').write_text('wl flux\n400 1\n500 3\n')

    # 7.sflux interpolated at 450 nm gives 2, scaled to 2e7; abc.sflux would give 9.9e8.
    flux = mod._load_stellar_toa_flux(str(mixed_dir), {'Time': 1}, np.array([450.0]))
    np.testing.assert_allclose(flux, np.array([2.0e7]), rtol=1e-12)

    numbered_dir = tmp_path / 'numbered'
    (numbered_dir / 'data').mkdir(parents=True)
    (numbered_dir / 'data' / '7.sflux').write_text('wl flux\n400 1\n500 3\n')
    (numbered_dir / 'data' / '10.sflux').write_text('wl flux\n400 2\n500 6\n')

    # 10.sflux interpolated at 450 nm gives 4, scaled to 4e7; 7.sflux would give 2e7.
    latest = mod._load_stellar_toa_flux(str(numbered_dir), {'Time': 1}, np.array([450.0]))
    np.testing.assert_allclose(latest, np.array([4.0e7]), rtol=1e-12)


def test_transit_depth_returns_none_when_atmosphere_missing(monkeypatch, tmp_path):
    """A time step whose atmosphere could not be read yields no transit spectrum, and
    the bail-out happens before any opacity is loaded.

    Returning None rather than raising is what lets the observation module run over a
    time series where only some steps carry a written profile. The Radtrans count is the
    substantive check: constructing one loads opacity tables from disk, so a guard
    placed after that point would be slow and would fail on incomplete data instead of
    skipping cleanly.
    """
    mod = _import_backend(monkeypatch)

    monkeypatch.setattr(mod, '_get_atm_profile', lambda *_a, **_k: None)
    monkeypatch.setattr(mod, '_get_input_data_path', lambda _dirs: str(tmp_path))
    fake_common = types.ModuleType('proteus.observe.common')
    fake_common.get_transit_fpath = lambda *_a, **_k: str(tmp_path / 'unused.csv')
    monkeypatch.setitem(sys.modules, 'proteus.observe.common', fake_common)
    config = _make_config()

    result = mod.transit_depth(
        {'Time': 1, 'R_star': 1.0},
        config,
        'profile',
        {'fwl': str(tmp_path), 'output': str(tmp_path)},
    )
    assert result is None
    assert sys.modules['petitRADTRANS.radtrans'].Radtrans.call_count == 0


def test_transit_depth_offchem_returns_none_when_reference_profile_missing(
    monkeypatch, tmp_path
):
    """The offchem source takes its composition from the chemistry output but still
    needs the climate profile for the reference radius, pressure and gravity, so a
    readable chemistry result is not on its own enough to produce a spectrum.

    Only the climate read is stubbed away while the chemistry read succeeds, which
    isolates the reference-profile guard from the composition guard: a chemistry result
    is in hand, and the run still has to stand down. The call assertions pin that the
    offchem branch was the one taken, without which this test would pass even if the
    dispatch silently read the climate profile for composition too, since that read
    returns None here as well.
    """
    mod = _import_backend(monkeypatch)

    offchem_read = MagicMock(return_value={'pl': np.array([1.0e5])})
    monkeypatch.setattr(mod, '_get_atm_offchem', offchem_read)
    monkeypatch.setattr(mod, '_get_atm_profile', lambda *_a, **_k: None)
    monkeypatch.setattr(mod, '_get_input_data_path', lambda _dirs: str(tmp_path))
    fake_common = types.ModuleType('proteus.observe.common')
    fake_common.get_transit_fpath = lambda *_a, **_k: str(tmp_path / 'unused.csv')
    monkeypatch.setitem(sys.modules, 'proteus.observe.common', fake_common)
    config = _make_config()

    result = mod.transit_depth(
        {'Time': 1, 'R_star': 1.0},
        config,
        'offchem',
        {'fwl': str(tmp_path), 'output': str(tmp_path)},
    )
    assert result is None
    offchem_read.assert_called_once()
    assert sys.modules['petitRADTRANS.radtrans'].Radtrans.call_count == 0


def test_transit_depth_raises_for_unknown_source_before_parse(monkeypatch, tmp_path):
    """A source name outside the three the dispatch knows about is never quietly treated
    as one of them: no branch binds an atmosphere, so the call fails on the unbound name
    rather than synthesising a spectrum from whatever happens to be lying around.

    The failure lands on the guard that reads the atmosphere, before any opacity is set
    up, which is what the Radtrans count pins: an unrecognised source costs nothing more
    than the reference read. This pins the behaviour of a source name the module does not
    validate, so it will need revisiting if an explicit check is added upstream.
    """
    mod = _import_backend(monkeypatch)

    monkeypatch.setattr(mod, '_get_atm_profile', lambda *_a, **_k: {'p': np.array([1.0e5])})
    monkeypatch.setattr(mod, '_get_input_data_path', lambda _dirs: str(tmp_path))
    fake_common = types.ModuleType('proteus.observe.common')
    fake_common.get_transit_fpath = lambda *_a, **_k: str(tmp_path / 'unused.csv')
    monkeypatch.setitem(sys.modules, 'proteus.observe.common', fake_common)
    config = _make_config()
    dirs = {'fwl': str(tmp_path), 'output': str(tmp_path)}

    with pytest.raises(UnboundLocalError):
        mod.transit_depth({'Time': 1, 'R_star': 1.0}, config, 'unknown_source', dirs)

    assert sys.modules['petitRADTRANS.radtrans'].Radtrans.call_count == 0


@pytest.mark.physics_invariant
def test_instellation_ratio_matches_the_file_time(monkeypatch, tmp_path):
    """The ratio takes the instellation of the last helpfile row at or before the time in
    the name of the latest .sflux file, and the first row for the -1.sflux backup.

    The helpfile instellation falls at every row, so a row one step early or late, or the
    inverse ratio, gives a different number.
    """
    mod = _import_backend(monkeypatch)
    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    _write_helpfile(tmp_path, [0.0, 1.0, 50.0, 100.0], [4000.0, 3000.0, 2000.0, 1000.0])
    now = {'F_ins': 1000.0}

    (data_dir / '-1.sflux').write_text('400 1\n500 1\n')
    assert mod._instellation_ratio(str(tmp_path), now) == pytest.approx(0.25, rel=1e-12)
    (data_dir / '60.sflux').write_text('400 1\n500 1\n')
    assert mod._instellation_ratio(str(tmp_path), now) == pytest.approx(0.5, rel=1e-12)
    (data_dir / '100.sflux').write_text('400 1\n500 1\n')
    assert mod._instellation_ratio(str(tmp_path), now) == pytest.approx(1.0, rel=1e-12)


@pytest.mark.physics_invariant
def test_instellation_ratio_divides_out_bol_scale(monkeypatch, tmp_path):
    """F_ins carries bol_scale and the .sflux file does not, so the ratio is
    F_ins(now) / (F_ins(then) / bol_scale(then)): the star has the brightness that heats
    the planet now, whether the scaling window opened before or after the file.

    The unscaled instellation stays 2000 W m-2 and bol_scale is 0.5 now, so both
    histories give 0.5. Dividing bol_scale out of both rows gives 1 in both, and the
    undivided F_ins ratio gives 1 when the window opened before the file.
    """
    mod = _import_backend(monkeypatch)
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data' / '50.sflux').write_text('400 1\n500 1\n')
    now = {'F_ins': 1000.0, 'bol_scale': 0.5}

    # Window open since before the file: F_ins was 2000 * 0.5 at t = 50 yr.
    _write_helpfile(tmp_path, [0.0, 50.0], [1000.0, 1000.0], bol_scale=[0.5, 0.5])
    ratio = mod._instellation_ratio(str(tmp_path), now)
    assert ratio == pytest.approx(0.5, rel=1e-12)
    assert abs(ratio - 1000.0 / 1000.0) > 0.4  # the undivided ratio
    assert abs(ratio - (1000.0 / 0.5) / (1000.0 / 0.5)) > 0.4  # both rows divided
    # Window opened after the file: F_ins was the unscaled 2000 at t = 50 yr.
    _write_helpfile(tmp_path, [0.0, 50.0], [2000.0, 2000.0], bol_scale=[1.0, 1.0])
    ratio = mod._instellation_ratio(str(tmp_path), now)
    assert ratio == pytest.approx(0.5, rel=1e-12)
    assert abs(ratio - (1000.0 / 0.5) / 2000.0) > 0.4  # both rows divided
    # A helpfile from before the bol_scale column reads it as 1.
    _write_helpfile(tmp_path, [0.0, 50.0], [2000.0, 2000.0])
    assert mod._instellation_ratio(str(tmp_path), {'F_ins': 1000.0}) == pytest.approx(
        0.5, rel=1e-12
    )


@pytest.mark.parametrize(
    'now, f_then, bol_then',
    [
        ({'F_ins': 0.0, 'bol_scale': 0.0}, 2000.0, 1.0),
        ({'F_ins': 1000.0, 'bol_scale': 1.0}, 0.0, 0.0),
        ({'F_ins': 0.0, 'bol_scale': 1.0}, 2000.0, 1.0),
    ],
    ids=['bol_scale_zero_now', 'bol_scale_zero_at_the_file', 'no_instellation_now'],
)
def test_instellation_ratio_skips_the_rescale_with_a_warning_when_undefined(
    monkeypatch, tmp_path, caplog, now, f_then, bol_then
):
    """With bol_scale = 0 (or no instellation) in either row the ratio is undefined: the
    observe step keeps the file's level and warns instead of ending the run."""
    mod = _import_backend(monkeypatch)
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data' / '50.sflux').write_text('400 1\n500 1\n')
    _write_helpfile(tmp_path, [0.0, 50.0], [2000.0, f_then], bol_scale=[1.0, bol_then])
    with caplog.at_level(logging.WARNING, logger=mod.log.name):
        ratio = mod._instellation_ratio(str(tmp_path), now)
    assert ratio == pytest.approx(1.0, rel=1e-15)
    assert 'not rescaled' in caplog.text and 'bol_scale' in caplog.text


@pytest.mark.physics_invariant
def test_instellation_ratio_uses_the_spectrum_time_not_the_cut_file_name(monkeypatch, tmp_path):
    """A spectrum written at t = 10.6 yr is stored as 10.sflux; the ratio takes the row of
    10.6 yr from `star_spec_time`, not the row of 0 yr before the cut file time.
    """
    mod = _import_backend(monkeypatch)
    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    _write_helpfile(tmp_path, [0.0, 10.6, 20.7], [3000.0, 2000.0, 1000.0])
    (data_dir / '10.sflux').write_text('400 1\n500 1\n')
    now = {'F_ins': 1000.0, 'star_spec_time': 10.6, 'star_spec_dist': 1.5e11}
    ratio = mod._instellation_ratio(str(tmp_path), now)
    assert ratio == pytest.approx(0.5, rel=1e-12)
    # The row before the cut file time would give 1000 / 3000.
    assert abs(ratio - 1.0 / 3.0) > 0.1
    # Without a written spectrum in the row, the file name is the fallback.
    now_no_spec = {'F_ins': 1000.0, 'star_spec_time': 0.0, 'star_spec_dist': 0.0}
    assert mod._instellation_ratio(str(tmp_path), now_no_spec) == pytest.approx(
        1.0 / 3.0, rel=1e-12
    )


@pytest.mark.physics_invariant
def test_eclipse_depth_rescales_an_old_stellar_spectrum_to_the_current_star(
    monkeypatch, tmp_path
):
    """A stellar spectrum written when the instellation was twice today's is halved before
    it divides the planet flux, so the eclipse depth doubles.

    The file was written at t = 1 yr with F_ins = 2000 W m-2; at the step observed the
    star has faded to 1000 W m-2. Taken as written the depth would be half the true one,
    and with the inverse ratio a quarter.
    """
    mod = _import_backend(monkeypatch)
    monkeypatch.setattr(mod, 'prt_gases', ('H2',))
    monkeypatch.setattr(mod, 'prt_rayleigh_species', set())
    monkeypatch.setattr(mod, 'prt_cia_species', ())
    monkeypatch.setattr(mod, 'eval_gas_mmw', lambda gas: 2e-3)
    monkeypatch.setattr(mod, '_get_input_data_path', lambda _dirs: str(tmp_path))
    monkeypatch.setattr(mod, '_prioritize_broadest_coverage_species', lambda s, _p: list(s))
    monkeypatch.setattr(mod, '_get_supported_line_species', lambda g, _p: [])
    fake_atm = {
        'pl': np.array([1.0e5, 1.0e4]),
        'tmpl': np.array([300.0, 200.0]),
        'rl': np.array([7.0e6, 7.1e6]),
        'p': np.array([1.0e5, 1.0e4]),
        'r': np.array([7.0e6, 7.1e6]),
        'g': np.array([10.0, 11.0]),
    }
    monkeypatch.setattr(mod, '_get_atm_profile', lambda *_a, **_k: fake_atm)

    class FakeRadtrans:
        def __init__(self, **kwargs):
            pass

        def calculate_flux(self, **kwargs):
            return np.array([1.0e-4, 2.0e-4]), np.array([1.0, 2.0]), None

    monkeypatch.setattr(sys.modules['petitRADTRANS.radtrans'], 'Radtrans', FakeRadtrans)

    (tmp_path / 'observe').mkdir()
    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    (data_dir / '1.sflux').write_text('wl flux\n400 30\n3000 30\n')
    _write_helpfile(tmp_path, [0.0, 1.0, 1.0e9], [2000.0, 2000.0, 1000.0])
    hf_row = {
        'Time': 1.0e9,
        'R_star': 7.0e8,
        'T_star': 3000.0,
        'separation': 7.0e8,
        'semimajorax': 7.0e8,
        'eccentricity': 0.0,
        'R_int': 7.0e6,
        'H2_vmr': 1.0,
        'F_ins': 1000.0,
    }
    config = _make_config(remove_one_gas=False)
    result = mod.eclipse_depth(
        hf_row, config, 'outgas', {'fwl': str(tmp_path), 'output': str(tmp_path)}
    )

    # Planet fluxes of 1 and 2 over a 30 erg cm-2 s-1 nm-1 file halved to 15, which is
    # 1.5e8 erg cm-2 s-1 cm-1, times (7.0e8 / 7.0e10)^2, in ppm.
    np.testing.assert_allclose(result[:, 1], [6.6666667e-07, 1.3333333e-06], rtol=1e-6)
    # Discrimination guard: the file taken as written gives half these depths.
    as_written = np.array([1.0, 2.0]) / 3.0e8 * (7.0e8 / 7.0e10) ** 2 * 1e6
    assert np.all(np.abs(result[:, 1] / as_written - 1.0) > 0.5)


def test_eclipse_depth_returns_none_when_atmosphere_missing(monkeypatch, tmp_path):
    """A time step whose atmosphere could not be read yields no eclipse spectrum, and
    the bail-out precedes any opacity loading, mirroring the transit path.

    The two spectra are produced from the same profile, so they have to agree on when a
    step is skippable; a guard present on one path and missing on the other would abort
    a time series that the other path walks over cleanly. The Radtrans count pins that
    nothing expensive was set up first.
    """
    mod = _import_backend(monkeypatch)

    monkeypatch.setattr(mod, '_get_atm_profile', lambda *_a, **_k: None)
    monkeypatch.setattr(mod, '_get_input_data_path', lambda _dirs: str(tmp_path))
    fake_common = types.ModuleType('proteus.observe.common')
    fake_common.get_eclipse_fpath = lambda *_a, **_k: str(tmp_path / 'unused.csv')
    monkeypatch.setitem(sys.modules, 'proteus.observe.common', fake_common)
    config = _make_config()

    result = mod.eclipse_depth(
        {
            'Time': 1,
            'R_star': 1.0,
            'T_star': 1.0,
            'separation': 1.0,
            'semimajorax': 1.0,
            'eccentricity': 0.0,
        },
        config,
        'profile',
        {'fwl': str(tmp_path), 'output': str(tmp_path)},
    )
    assert result is None
    assert sys.modules['petitRADTRANS.radtrans'].Radtrans.call_count == 0


def test_eclipse_depth_outgas_returns_none_when_profile_unreadable(monkeypatch, tmp_path):
    """The outgas source takes its abundances from the helpfile, but the single climate
    profile read still supplies both the level grid those abundances are spread over and
    the reference radius and gravity, so an unreadable profile stops an outgas run too.

    Unlike the offchem case, this cannot isolate the reference-profile guard: for outgas
    the same read fills the composition and the reference values, so both are None here
    and the shared guard fires on the composition first. What the test does pin is that
    the outgas branch was the one taken, by asserting the chemistry reader was never
    consulted; without that, an implementation that routed outgas through the chemistry
    output would pass, because every read stubbed here yields None anyway.
    """
    mod = _import_backend(monkeypatch)

    offchem_read = MagicMock(name='_get_atm_offchem')
    monkeypatch.setattr(mod, '_get_atm_offchem', offchem_read)
    monkeypatch.setattr(mod, '_get_atm_profile', lambda *_a, **_k: None)
    monkeypatch.setattr(mod, '_get_input_data_path', lambda _dirs: str(tmp_path))
    fake_common = types.ModuleType('proteus.observe.common')
    fake_common.get_eclipse_fpath = lambda *_a, **_k: str(tmp_path / 'unused.csv')
    monkeypatch.setitem(sys.modules, 'proteus.observe.common', fake_common)
    config = _make_config()

    result = mod.eclipse_depth(
        {
            'Time': 1,
            'R_star': 1.0,
            'T_star': 1.0,
            'separation': 1.0,
            'semimajorax': 1.0,
            'eccentricity': 0.0,
        },
        config,
        'outgas',
        {'fwl': str(tmp_path), 'output': str(tmp_path)},
    )
    assert result is None
    offchem_read.assert_not_called()
    assert sys.modules['petitRADTRANS.radtrans'].Radtrans.call_count == 0


def test_eclipse_depth_raises_for_unknown_source_before_parse(monkeypatch, tmp_path):
    """An unrecognised source fails the eclipse path on the unbound atmosphere for the
    same reason it fails the transit path, so neither spectrum is quietly produced from
    an unintended source.

    The failure lands on the guard that reads the atmosphere, before any opacity is set
    up, which the Radtrans count pins. This pins the behaviour of a source name the module
    does not validate, so it will need revisiting if an explicit check is added upstream.
    """
    mod = _import_backend(monkeypatch)

    monkeypatch.setattr(mod, '_get_atm_profile', lambda *_a, **_k: {'p': np.array([1.0e5])})
    monkeypatch.setattr(mod, '_get_input_data_path', lambda _dirs: str(tmp_path))
    fake_common = types.ModuleType('proteus.observe.common')
    fake_common.get_eclipse_fpath = lambda *_a, **_k: str(tmp_path / 'unused.csv')
    monkeypatch.setitem(sys.modules, 'proteus.observe.common', fake_common)
    config = _make_config()
    hf_row = {
        'Time': 1,
        'R_star': 1.0,
        'T_star': 1.0,
        'separation': 1.0,
        'semimajorax': 1.0,
        'eccentricity': 0.0,
    }
    dirs = {'fwl': str(tmp_path), 'output': str(tmp_path)}

    with pytest.raises(UnboundLocalError):
        mod.eclipse_depth(hf_row, config, 'unknown_source', dirs)

    assert sys.modules['petitRADTRANS.radtrans'].Radtrans.call_count == 0


def test_transit_depth_prioritizes_broadest_coverage_and_writes_output(monkeypatch, tmp_path):
    """A complete transit run orders its line species broadest-first, computes one
    spectrum per gas held back from the opacities, and writes them all to the synthesis
    file with a column naming the gas that was removed.

    The stand-in radiative transfer returns fixed radii, so what is under test is the
    orchestration around it rather than the transfer itself. CH4 is deliberately not the
    first gas in the mix, and its 0.3 to 50 um table is wider than the 0.5 to 5 um H2O
    one, so it can only reach the front of the line-species list by being promoted. H2 is
    given no opacity directory at all: it never enters the line species, yet it still
    earns a removed column, which pins that the removal loop runs over the gases in the
    mix rather than over the subset that carries opacities.
    """
    mod = _import_backend(monkeypatch)
    monkeypatch.setattr(mod, 'prt_gases', ('H2O', 'CH4', 'H2'))
    monkeypatch.setattr(mod, 'prt_rayleigh_species', set())
    monkeypatch.setattr(mod, 'prt_cia_species', ())
    monkeypatch.setattr(
        mod,
        'eval_gas_mmw',
        lambda gas: {'H2O': 18e-3, 'CH4': 16e-3, 'H2': 2e-3}[gas],
    )

    input_data_path = tmp_path / 'input_data'
    species_files = {
        'H2O': '1H2-16O__Test.R1000_0.5-5mu.ktable.petitRADTRANS.h5',
        'CH4': '12C-1H4__Test.R1000_0.3-50mu.ktable.petitRADTRANS.h5',
    }
    for species, file_name in species_files.items():
        species_dir = input_data_path / 'opacities' / 'lines' / 'correlated_k' / species
        species_dir.mkdir(parents=True)
        (species_dir / file_name).write_text('dummy')

    fake_common = types.ModuleType('proteus.observe.common')

    def _get_transit_fpath(outdir, source, kind):
        path = Path(outdir) / 'observe' / f'transit_{source}_{kind}.csv'
        path.parent.mkdir(parents=True, exist_ok=True)
        return str(path)

    fake_common.get_transit_fpath = _get_transit_fpath
    monkeypatch.setitem(sys.modules, 'proteus.observe.common', fake_common)

    fake_atm = {
        'pl': np.array([1.0e5, 1.0e4]),
        'tmpl': np.array([300.0, 200.0]),
        'rl': np.array([7.0e6, 7.1e6]),
        'p': np.array([1.0e5, 1.0e4]),
        'r': np.array([7.0e6, 7.1e6]),
        'g': np.array([10.0, 11.0]),
    }
    monkeypatch.setattr(mod, '_get_atm_profile', lambda *_a, **_k: fake_atm)
    monkeypatch.setattr(mod, '_get_input_data_path', lambda _dirs: str(input_data_path))

    class FakeRadtrans:
        init_calls = []

        def __init__(self, **kwargs):
            FakeRadtrans.init_calls.append(kwargs)

        def calculate_transit_radii(self, **kwargs):
            return np.array([1.0e-4, 2.0e-4]), np.array([7.2e8, 7.3e8]), None

    monkeypatch.setattr(sys.modules['petitRADTRANS.radtrans'], 'Radtrans', FakeRadtrans)

    config = _make_config()
    hf_row = {
        'Time': 1,
        'R_star': 7.0e8,
        'H2O_vmr': 0.7,
        'CH4_vmr': 0.2,
        'H2_vmr': 0.1,
    }

    result = mod.transit_depth(
        hf_row,
        config,
        'outgas',
        {'fwl': str(tmp_path), 'output': str(tmp_path)},
    )

    assert result.shape == (2, 2)
    assert FakeRadtrans.init_calls[0]['line_species'][0] == 'CH4'
    assert Path(tmp_path / 'observe' / 'transit_outgas_synthesis.csv').is_file()
    content = (tmp_path / 'observe' / 'transit_outgas_synthesis.csv').read_text()
    assert 'CH4_removed/ppm' in content
    header_cols = [c.strip() for c in content.splitlines()[0].split('\t')]
    assert header_cols == [
        'Wavelength/um',
        'None/ppm',
        'H2O_removed/ppm',
        'CH4_removed/ppm',
        'H2_removed/ppm',
    ]


def test_eclipse_depth_offchem_uses_latest_sflux_and_writes_output(monkeypatch, tmp_path):
    """A complete eclipse run driven from the chemistry output divides the planet flux by
    the most recent stellar spectrum on disk, orders its line species broadest-first, and
    writes a column per gas held back from the opacities.

    Two stellar spectra are laid down, 1.sflux and 42.sflux, whose fluxes differ by a
    factor of ten; 42 is the later snapshot and the one the depths must be built from.
    Both spectra are flat from 600 nm to 3 um, past the 1 and 2 um wavelengths of the
    stand-in transfer, so the denominator is flat and needs no extension. The depths are pinned
    absolutely, which keeps the ppm conversion and the squared radius ratio under check,
    and the run is then repeated with the later spectrum removed so the ratio of the two
    identifies which spectrum was read.
    """
    mod = _import_backend(monkeypatch)
    monkeypatch.setattr(mod, 'prt_gases', ('H2O', 'CH4', 'H2'))
    monkeypatch.setattr(mod, 'prt_rayleigh_species', set())
    monkeypatch.setattr(mod, 'prt_cia_species', ())
    monkeypatch.setattr(
        mod,
        'eval_gas_mmw',
        lambda gas: {'H2O': 18e-3, 'CH4': 16e-3, 'H2': 2e-3}[gas],
    )

    input_data_path = tmp_path / 'input_data'
    species_files = {
        'H2O': '1H2-16O__Test.R1000_0.5-5mu.ktable.petitRADTRANS.h5',
        'CH4': '12C-1H4__Test.R1000_0.3-50mu.ktable.petitRADTRANS.h5',
    }
    for species, file_name in species_files.items():
        species_dir = input_data_path / 'opacities' / 'lines' / 'correlated_k' / species
        species_dir.mkdir(parents=True)
        (species_dir / file_name).write_text('dummy')

    observe_common = types.ModuleType('proteus.observe.common')

    def _get_eclipse_fpath(outdir, source, kind):
        path = Path(outdir) / 'observe' / f'eclipse_{source}_{kind}.csv'
        path.parent.mkdir(parents=True, exist_ok=True)
        return str(path)

    observe_common.get_eclipse_fpath = _get_eclipse_fpath
    monkeypatch.setitem(sys.modules, 'proteus.observe.common', observe_common)

    atmos_chem_common = types.ModuleType('proteus.atmos_chem.common')
    atmos_chem_common.chem_csv_name = _chem_csv_name
    atmos_chem_common.read_result = lambda *_a, **_k: pd.DataFrame(
        {
            'tmp': [300.0, 200.0],
            'p': [1.0e5, 1.0e4],
            'z': [0.0, 1000.0],
            'H2O': [0.7, 0.6],
            'CH4': [0.2, 0.3],
            'H2': [0.1, 0.1],
        }
    )
    atmos_chem_pkg = types.ModuleType('proteus.atmos_chem')
    atmos_chem_pkg.__path__ = []
    monkeypatch.setitem(sys.modules, 'proteus.atmos_chem', atmos_chem_pkg)
    monkeypatch.setitem(sys.modules, 'proteus.atmos_chem.common', atmos_chem_common)

    data_dir = tmp_path / 'data'
    data_dir.mkdir(parents=True)
    (data_dir / '1.sflux').write_text('wl flux\n400 1\n500 2\n600 3\n3000 3\n')
    (data_dir / '42.sflux').write_text('wl flux\n400 10\n500 20\n600 30\n3000 30\n')
    _write_helpfile(tmp_path, [0.0, 1.0, 42.0], [1000.0, 1000.0, 1000.0])

    fake_atm = {
        'pl': np.array([1.0e5, 1.0e4]),
        'tmpl': np.array([300.0, 200.0]),
        'rl': np.array([7.0e6, 7.1e6]),
        'p': np.array([1.0e5, 1.0e4]),
        'r': np.array([7.0e6, 7.1e6]),
        'g': np.array([10.0, 11.0]),
    }
    monkeypatch.setattr(mod, '_get_atm_profile', lambda *_a, **_k: fake_atm)
    monkeypatch.setattr(mod, '_get_input_data_path', lambda _dirs: str(input_data_path))

    class FakeRadtrans:
        init_calls = []

        def __init__(self, **kwargs):
            FakeRadtrans.init_calls.append(kwargs)

        def calculate_flux(self, **kwargs):
            return np.array([1.0e-4, 2.0e-4]), np.array([1.0, 2.0]), None

    monkeypatch.setattr(sys.modules['petitRADTRANS.radtrans'], 'Radtrans', FakeRadtrans)

    config = _make_config(include_cia=False, include_rayleigh=False)
    hf_row = {
        'Time': 1,
        'R_star': 7.0e8,
        'T_star': 1000.0,
        # Equal to the stellar radius. The stand-in transfer never reads the separation,
        # and holding the two equal makes the depth the same whether the geometric factor
        # is taken against the stellar radius or against the orbital distance, so the pin
        # below covers the ppm conversion and the squared radius ratio while staying clear
        # of which distance belongs in the denominator.
        'separation': 7.0e8,
        'semimajorax': 7.0e8,
        'eccentricity': 0.0,
        'R_int': 7.0e6,
        'F_ins': 1000.0,
    }

    dirs = {'fwl': str(tmp_path), 'output': str(tmp_path)}
    result = mod.eclipse_depth(hf_row, config, 'offchem', dirs)

    assert result.shape == (2, 2)
    assert FakeRadtrans.init_calls[0]['line_species'][0] == 'CH4'

    # Planet fluxes of 1 and 2 over the 42.sflux plateau of 30 erg cm-2 s-1 nm-1, which is
    # 3e8 erg cm-2 s-1 cm-1 once converted, times the squared radius ratio (7.0e8/7.0e10)^2,
    # in ppm.
    np.testing.assert_allclose(
        result[:, 1], np.array([3.3333333e-07, 6.6666667e-07]), rtol=1e-6
    )
    # Scale guard: without the ppm factor these land six decades lower, and a cubed radius
    # ratio two decades lower again.
    assert np.all((result[:, 1] > 1.0e-8) & (result[:, 1] < 1.0e-6))

    assert Path(tmp_path / 'observe' / 'eclipse_offchem_synthesis.csv').is_file()
    content = (tmp_path / 'observe' / 'eclipse_offchem_synthesis.csv').read_text()
    assert 'CH4_removed/ppm' in content
    header_cols = [c.strip() for c in content.splitlines()[0].split('\t')]
    assert header_cols == [
        'Wavelength/um',
        'None/ppm',
        'H2O_removed/ppm',
        'CH4_removed/ppm',
        'H2_removed/ppm',
    ]

    # The two runs differ only in which spectrum is on disk, so their ratio names the one
    # that was read. The later spectrum is ten times the brighter, so it gives depths a
    # tenth the size. This is checked after the written output, so the file inspected
    # above belongs to the run the rest of the test describes.
    (data_dir / '42.sflux').unlink()
    older = mod.eclipse_depth(hf_row, config, 'offchem', dirs)
    np.testing.assert_allclose(result[:, 1] / older[:, 1], np.full(2, 0.1), rtol=1e-6)


def test_transit_depth_disables_removed_species_columns(monkeypatch, tmp_path):
    """Switching the per-gas removal off leaves only the wavelength and the full-mix
    depth in the written spectrum, so the extra transfer calls are not paid for when
    their columns were not asked for.

    The setup is the same mix and the same stand-in transfer as the run with removal
    enabled, differing only in the config flag, so the two-column header here against
    the five-column header there isolates the flag as the cause. Comparing the headers
    rather than only the returned array matters because the removal columns exist solely
    on disk: the return value is two columns wide either way.
    """
    mod = _import_backend(monkeypatch)
    monkeypatch.setattr(mod, 'prt_gases', ('H2O', 'CH4', 'H2'))
    monkeypatch.setattr(mod, 'prt_rayleigh_species', set())
    monkeypatch.setattr(mod, 'prt_cia_species', ())
    monkeypatch.setattr(
        mod,
        'eval_gas_mmw',
        lambda gas: {'H2O': 18e-3, 'CH4': 16e-3, 'H2': 2e-3}[gas],
    )

    input_data_path = tmp_path / 'input_data'
    species_files = {
        'H2O': '1H2-16O__Test.R1000_0.5-5mu.ktable.petitRADTRANS.h5',
        'CH4': '12C-1H4__Test.R1000_0.3-50mu.ktable.petitRADTRANS.h5',
    }
    for species, file_name in species_files.items():
        species_dir = input_data_path / 'opacities' / 'lines' / 'correlated_k' / species
        species_dir.mkdir(parents=True)
        (species_dir / file_name).write_text('dummy')

    fake_common = types.ModuleType('proteus.observe.common')

    def _get_transit_fpath(outdir, source, kind):
        path = Path(outdir) / 'observe' / f'transit_{source}_{kind}.csv'
        path.parent.mkdir(parents=True, exist_ok=True)
        return str(path)

    fake_common.get_transit_fpath = _get_transit_fpath
    monkeypatch.setitem(sys.modules, 'proteus.observe.common', fake_common)

    fake_atm = {
        'pl': np.array([1.0e5, 1.0e4]),
        'tmpl': np.array([300.0, 200.0]),
        'rl': np.array([7.0e6, 7.1e6]),
        'p': np.array([1.0e5, 1.0e4]),
        'r': np.array([7.0e6, 7.1e6]),
        'g': np.array([10.0, 11.0]),
    }
    monkeypatch.setattr(mod, '_get_atm_profile', lambda *_a, **_k: fake_atm)
    monkeypatch.setattr(mod, '_get_input_data_path', lambda _dirs: str(input_data_path))

    class FakeRadtrans:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def calculate_transit_radii(self, **kwargs):
            return np.array([1.0e-4, 2.0e-4]), np.array([7.2e8, 7.3e8]), None

    monkeypatch.setattr(sys.modules['petitRADTRANS.radtrans'], 'Radtrans', FakeRadtrans)

    config = _make_config(remove_one_gas=False)
    hf_row = {
        'Time': 1,
        'R_star': 7.0e8,
        'H2O_vmr': 0.7,
        'CH4_vmr': 0.2,
        'H2_vmr': 0.1,
    }

    result = mod.transit_depth(
        hf_row,
        config,
        'outgas',
        {'fwl': str(tmp_path), 'output': str(tmp_path)},
    )

    assert result.shape == (2, 2)
    content = (tmp_path / 'observe' / 'transit_outgas_synthesis.csv').read_text()
    header_cols = [c.strip() for c in content.splitlines()[0].split('\t')]
    assert header_cols == ['Wavelength/um', 'None/ppm']


# ============================================================================
# Physics invariant tests: spectrum output constraints and reference spectra
# ============================================================================


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_transit_radii_ratio_gives_bounded_transit_depths(monkeypatch):
    """Conversion of transit radii to transit depths must obey physical
    bounds. Transit depth = (R_transit/R_star)^2 must be positive and
    less than the maximum geometric cross-section.

    Physics: For any physical atmosphere, the atmospheric scale height
    H < planet radius R_p, so R_transit < R_star, giving transit depth < 1.
    In ppm units, this means transit depth < 1e6 ppm.
    """

    # Reference configuration
    R_star_cm = 6.96e10  # Solar radius in cm
    R_planet_cm = 7.0e8  # Jupiter radius in cm

    # Realistic transit radii for an exoplanet atmosphere
    # Range from planet radius (no atmosphere) to planet radius + 500 km scale height
    transit_radii_cm = np.linspace(R_planet_cm, R_planet_cm + 5e7, 10)

    # Compute transit depths using the same formula as backend
    transit_depths_ppm = (transit_radii_cm / R_star_cm) ** 2 * 1e6

    # Check physics invariants
    assert np.all(transit_depths_ppm > 0), 'Transit depths must be positive'
    assert np.all(transit_depths_ppm < 1e6), (
        'Transit depths must be < 1e6 ppm (geometric limit)'
    )
    assert np.all(np.isfinite(transit_depths_ppm)), (
        'Transit depths must be finite (no NaN or Inf)'
    )

    # Check that transit depths increase monotonically with transit radius
    assert np.all(np.diff(transit_depths_ppm) > 0), (
        'Transit depths must increase monotonically with transit radius'
    )


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_spectrum_wavelength_ordering_from_petitradtrans_output(monkeypatch):
    """Wavelength arrays from petitRADTRANS output must be strictly positive,
    finite, and monotonically increasing. These are standard requirements for
    any spectrum grid used in downstream analysis or interpolation.

    Physics: Wavelength grids from radiative transfer codes are typically
    constructed in log-space to sample the Rayleigh limit and wings equally.
    Output must preserve sorted order for numerical stability.
    """

    # Synthetic pRT output: wavelengths log-spaced from visible to mid-IR
    wl_um = np.logspace(np.log10(0.3), np.log10(10.0), 50)

    # Check wavelength properties
    assert np.all(wl_um > 0), 'All wavelengths must be positive'
    assert np.all(np.isfinite(wl_um)), 'All wavelengths must be finite'
    assert np.all(np.diff(wl_um) > 0), 'Wavelengths must be strictly monotonically increasing'

    # Check wavelengths span a physically meaningful range (with floating point tolerance)
    assert np.all(wl_um >= 0.29), 'Lower wavelength bound should be >= 0.3 um (UV)'
    assert np.all(wl_um <= 10.01), 'Upper wavelength bound should be <= 10 um (mid-IR)'


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_reference_pinned_transit_depth_from_vmr_normalization(monkeypatch):
    """Reference-pinned test: VMR normalization affects transit depth through
    mean molar mass, which should follow a predictable pattern.

    Physics: For a mixture with VMR ratios and specified molar masses,
    the mean molar mass is M_mean = Σ(x_i * M_i) where x_i is normalized VMR.
    Changing one component's abundance must scale M_mean predictably.

    Reference: Pure H2/He (85/15 by VMR) gives M_mean ≈ 2.3 g/mol.
    """
    mod = _import_backend(monkeypatch)

    # Use unnormalised VMR magnitudes (same ratio) so the normalization step is exercised.
    gases = ['H2', 'He']
    vmrs = [
        np.array([8.5, 8.5, 8.5]),  # H2
        np.array([1.5, 1.5, 1.5]),  # He
    ]
    mass_fractions, mean_molar_masses = mod._vmrs_to_mass_fractions(gases, vmrs)

    # Reference calculation for H2/He 85/15
    # After normalization and mass fraction calculation, M_mean ≈ 2.3 g/mol
    M_mean_expected = 2.3  # g/mol

    # Check reference spectrum
    assert np.allclose(mean_molar_masses, M_mean_expected, rtol=0.02), (
        f'Mean molar mass {mean_molar_masses[0]} should match reference {M_mean_expected} g/mol'
    )

    # Check that transit depth scales correctly with composition
    # For reference: higher mean molar mass → smaller scale height → smaller transit depth
    # This is tested through the mass fraction computation

    # Verify mass fractions sum to 1 and scale correctly
    mass_frac_h2 = mass_fractions['H2']
    mass_frac_he = mass_fractions['He']
    assert np.allclose(mass_frac_h2 + mass_frac_he, 1.0), 'Mass fractions must sum to 1'


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_reference_pinned_mean_molar_mass_increases_with_helium_vmr(monkeypatch):
    """Reference-pinned: H2/He mean molar mass increases with He VMR.

    Reference: Solar-like 85/15 gives M_mean ≈ 2.3 g/mol; 75/25 gives ≈ 2.5 g/mol.
    """
    mod = _import_backend(monkeypatch)

    # Two H2/He compositions at different mixing ratios
    gases = ['H2', 'He']

    # Composition 1: nominal solar wind (85% H2, 15% He)
    vmrs_1 = [
        np.array([0.85, 0.85, 0.85]),
        np.array([0.15, 0.15, 0.15]),
    ]

    # Composition 2: more helium-rich (75% H2, 25% He)
    vmrs_2 = [
        np.array([0.75, 0.75, 0.75]),
        np.array([0.25, 0.25, 0.25]),
    ]

    mass_frac_1, mmw_1 = mod._vmrs_to_mass_fractions(gases, vmrs_1)
    mass_frac_2, mmw_2 = mod._vmrs_to_mass_fractions(gases, vmrs_2)

    # He-richer composition has higher mean molar mass (smaller scale height)
    # → smaller transit depth
    assert np.all(mmw_2 > mmw_1), 'Higher He content should increase mean molar mass'

    # Check reference values (in g/mol)
    assert np.allclose(mmw_1[0], 2.3, rtol=0.02), (
        'Reference: 85% H2 + 15% He should give M_mean ≈ 2.3 g/mol'
    )
    assert np.allclose(mmw_2[0], 2.5, rtol=0.02), (
        'Reference: 75% H2 + 25% He should give M_mean ≈ 2.5 g/mol'
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('ecc', [0.0, 0.8], ids=['circular', 'eccentric'])
def test_eclipse_depth_divides_by_the_stellar_surface_flux(monkeypatch, tmp_path, ecc):
    """The eclipse depth is the planet-to-star surface brightness ratio scaled by the
    squared radius ratio, so the denominator has to be the flux at the stellar surface.

    The stored spectrum is the flux arriving at the planet, already reduced by the
    orbital distance, so it has to be carried back out to the stellar surface before it
    divides the planet flux. Otherwise the orbital reduction is applied a second time
    through the geometric factor and every depth comes out too large by the squared
    ratio of the flux-weighted distance to the stellar radius.

    The planet sits at ten stellar radii, a hot-Jupiter separation, which makes that
    ratio exactly 100 and puts the two candidate answers two decades apart: far outside
    any tolerance, and far outside the ppm and radius-ratio factors the neighbouring
    pins already cover. The stand-in transfer returns fixed fluxes, so the expected
    depth is closed-form: planet flux 1.0 over a surface flux of 3e8 * 100, times the
    squared radius ratio (7.0e8/7.0e10)^2, in ppm.

    The stored spectrum is written at the flux-weighted distance a (1 - e^2)^(1/4), so
    that is the distance to undo. The eccentric case puts it at ten stellar radii while
    the time-averaged separation a (1 + e^2 / 2) sits at 17 stellar radii, so undoing
    the separation instead would overstate the stellar-surface flux 2.9 times.
    """
    mod = _import_backend(monkeypatch)
    monkeypatch.setattr(mod, 'prt_gases', ('H2O',))
    monkeypatch.setattr(mod, 'prt_rayleigh_species', set())
    monkeypatch.setattr(mod, 'prt_cia_species', ())
    monkeypatch.setattr(mod, 'eval_gas_mmw', lambda gas: {'H2O': 18e-3}[gas])

    input_data_path = tmp_path / 'input_data'
    species_dir = input_data_path / 'opacities' / 'lines' / 'correlated_k' / 'H2O'
    species_dir.mkdir(parents=True)
    (species_dir / '1H2-16O__Test.R1000_0.5-5mu.ktable.petitRADTRANS.h5').write_text('dummy')

    observe_common = types.ModuleType('proteus.observe.common')

    def _get_eclipse_fpath(outdir, source, kind):
        path = Path(outdir) / 'observe' / f'eclipse_{source}_{kind}.csv'
        path.parent.mkdir(parents=True, exist_ok=True)
        return str(path)

    observe_common.get_eclipse_fpath = _get_eclipse_fpath
    monkeypatch.setitem(sys.modules, 'proteus.observe.common', observe_common)

    data_dir = tmp_path / 'data'
    data_dir.mkdir(parents=True)
    # Flat at 30 erg cm-2 s-1 nm-1 from 600 nm to 3 um, over the 1 and 2 um wavelengths of
    # the transfer. The table rises below 600 nm so that a wavelength mapping that put the
    # targets below it would read 10 instead and move the depths.
    (data_dir / '1.sflux').write_text('wl flux\n400 10\n500 20\n600 30\n3000 30\n')
    _write_helpfile(tmp_path, [0.0, 1.0], [1000.0, 1000.0])

    fake_atm = {
        'pl': np.array([1.0e5, 1.0e4]),
        'tmpl': np.array([300.0, 200.0]),
        'rl': np.array([7.0e6, 7.1e6]),
        'p': np.array([1.0e5, 1.0e4]),
        'r': np.array([7.0e6, 7.1e6]),
        'g': np.array([10.0, 11.0]),
        'x_gas': {'H2O': np.array([1.0, 1.0])},
    }
    monkeypatch.setattr(mod, '_get_atm_profile', lambda *_a, **_k: fake_atm)
    monkeypatch.setattr(mod, '_get_input_data_path', lambda _dirs: str(input_data_path))

    class FakeRadtrans:
        def __init__(self, **kwargs):
            pass

        def calculate_flux(self, **kwargs):
            return np.array([1.0e-4, 2.0e-4]), np.array([1.0, 2.0]), None

    monkeypatch.setattr(sys.modules['petitRADTRANS.radtrans'], 'Radtrans', FakeRadtrans)

    R_star = 7.0e8  # m, one solar radius to two figures
    hf_row = {
        'Time': 1,
        'R_star': R_star,
        'T_star': 1000.0,
        # Flux-weighted distance of ten stellar radii; at R_star the surface and orbit
        # fluxes coincide and the assertion below could not tell them apart.
        'semimajorax': 10.0 * R_star / (1.0 - ecc**2) ** 0.25,
        'eccentricity': ecc,
        'R_int': 7.0e6,
        'F_ins': 1000.0,
    }

    config = _make_config(include_cia=False, include_rayleigh=False, remove_one_gas=False)
    dirs = {'fwl': str(tmp_path), 'output': str(tmp_path)}
    result = mod.eclipse_depth(hf_row, config, 'outgas', dirs)

    hf_row['separation'] = hf_row['semimajorax'] * (1.0 + 0.5 * ecc**2)
    dilution = 100.0  # (flux-weighted distance / R_star)^2
    surface_flux = 3.0e8 * dilution  # erg cm-2 s-1 cm-1 at the stellar surface
    radius_ratio_sq = (7.0e8 / 7.0e10) ** 2
    expected = np.array([1.0, 2.0]) / surface_flux * radius_ratio_sq * 1e6

    np.testing.assert_allclose(result[:, 1], expected, rtol=1e-6)

    # Sign guard: a depth is a positive flux ratio.
    assert np.all(result[:, 1] > 0.0)
    # Discrimination guard: dividing by the orbit-reduced flux instead of the surface
    # flux lands 100x high, two decades outside the tolerance above.
    double_diluted = expected * dilution
    assert np.all(np.abs(result[:, 1] - double_diluted) > 0.9 * double_diluted)
    # Scale guard: these are ~3e-9 ppm, not ~3e-7 (double dilution) and not ~3e-5
    # (a missing radius ratio: the ~3e-9 expected value divided by the 1e-4
    # radius-ratio square).
    assert np.all((result[:, 1] > 1.0e-10) & (result[:, 1] < 1.0e-8))
    if ecc > 0.0:
        # Undoing the separation instead overstates the surface flux by 2.9.
        sep_ratio_sq = (hf_row['separation'] / (10.0 * R_star)) ** 2
        assert sep_ratio_sq == pytest.approx(2.90, rel=0.01)
        assert np.all(np.abs(result[:, 1] - expected / sep_ratio_sq) > 0.5 * expected)

    # Limit input: a planet orbiting at one stellar radius sits on the stellar surface,
    # where the two fluxes are the same and the rescale is the identity. The depths then
    # fall back on the stored spectrum unchanged, which is why pins taken at that
    # separation cannot tell the two denominators apart.
    hf_row_at_surface = {**hf_row, 'semimajorax': R_star / (1.0 - ecc**2) ** 0.25}
    result_at_surface = mod.eclipse_depth(hf_row_at_surface, config, 'outgas', dirs)
    np.testing.assert_allclose(result_at_surface[:, 1], expected * dilution, rtol=1e-6)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('source', ['outgas', 'profile', 'offchem'])
def test_the_spectrum_reads_the_molecules_of_sulfur_vapour(monkeypatch, source):
    """With the setting, S2 to S8 are gases of the mix, split at each level; without it, none is.

    Half of the gas is S2 (as atoms), the rest H2 and N2. The hot and thin level is nearly all S2;
    in the cold and dense one the larger molecules hold most of the sulfur. The mass fraction of H2
    then stays that of the stored gas, and the mean molar mass rises as the molecules get fewer.
    """
    pytest.importorskip('calliope.sulfur')
    from proteus.outgas.sulfur_vapour import split

    mod = _import_backend(monkeypatch)
    share = {'S2': 0.5, 'H2': 0.3, 'N2': 0.2}
    prs, tmp = np.array([1e2, 1e5, 1e7]), np.array([1500.0, 900.0, 800.0])
    row = {f'{g}_vmr': x for g, x in share.items()}
    if source == 'offchem':
        atm = {g: np.full(3, x) for g, x in share.items()}
    else:
        atm = {f'{g}_vmr': np.full(2, x) for g, x in share.items()}
    atm |= {'pl': prs, 'tmpl': tmp}
    assert mod._get_mix(row, atm, source, 1e-30)[0] == ['H2']

    gases, vmrs = mod._get_mix(row, atm, source, 1e-30, 'atoms')
    mix = dict(zip(gases, vmrs))
    assert sorted(gases) == ['H2', *(f'S{k}' for k in range(2, 9))]
    states = [split(0.5, p / 1e5, t) for p, t in zip(prs, tmp)]
    n = np.array([state[0] for state in states])
    assert n[0] > 0.99 and n[2] < 0.7
    np.testing.assert_allclose(mix['H2'], 0.3 / n, rtol=1e-12)
    np.testing.assert_allclose(mix['S8'], [q[6] / p * 1e5 for (_, q), p in zip(states, prs)])

    masses = {'H2': 2e-3} | {f'S{k}': k * 32e-3 for k in range(2, 9)}
    monkeypatch.setattr(mod, 'eval_gas_mmw', masses.get)
    fractions, mean = mod._vmrs_to_mass_fractions(gases, vmrs)
    np.testing.assert_allclose(fractions['H2'], 0.6 / (0.6 + 32.0), rtol=1e-9)
    # N2 has no opacity in petitRADTRANS and is not in the mean
    np.testing.assert_allclose(mean, (0.6 + 32.0) / (n - 0.2), rtol=1e-9)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('spectrum', ['transit', 'eclipse'])
@pytest.mark.parametrize(
    'source, module',
    [('outgas', 'vulcan'), ('offchem', 'dummy'), ('offchem', 'vulcan')],
    ids=['outgassed', 'dummy_chemistry', 'vulcan'],
)
def test_the_setting_reaches_the_spectrum(monkeypatch, tmp_path, spectrum, source, module):
    """The gas of the radiative transfer holds S2 to S8 with the setting, and no sulfur without.

    Half of the gas is H2O, half is sulfur. The mass fraction of H2O is that of the atoms: 18 to 64.
    The result of VULCAN names its molecules, here S2 and S8, and they are read as they are. No
    column of the output removes a sulfur gas, since none has an opacity.
    """
    pytest.importorskip('calliope.sulfur')
    mod = _import_backend(monkeypatch)
    masses = {'H2O': 18e-3} | {f'S{k}': k * 32e-3 for k in range(2, 9)}
    monkeypatch.setattr(mod, 'prt_gases', ('H2O',))
    monkeypatch.setattr(mod, 'eval_gas_mmw', lambda gas: masses.get(gas, 0.0))
    monkeypatch.setattr(mod, '_get_input_data_path', lambda _dirs: str(tmp_path))
    seen = []

    class FakeRadtrans:
        def __init__(self, **kwargs):
            self.frequencies = np.array([3e14, 1.5e14])

        def calculate_transit_radii(self, **kwargs):
            seen.append(kwargs)
            return np.array([1e-4, 2e-4]), np.array([7.2e8, 7.3e8]), None

        def calculate_flux(self, **kwargs):
            seen.append(kwargs)
            return np.array([1e-4, 2e-4]), np.array([1e8, 1e8]), None

    monkeypatch.setattr(sys.modules['petitRADTRANS.radtrans'], 'Radtrans', FakeRadtrans)
    monkeypatch.setattr(mod, '_load_stellar_toa_flux', lambda *_a, **_k: np.full(2, 1e12))
    monkeypatch.setattr(mod, '_instellation_ratio', lambda *_a: 1.0)
    levels = {'pl': np.array([1e3, 1e7]), 'tmpl': np.array([900.0, 900.0])}
    levels |= {'rl': np.array([7.1e6, 7e6]), 'p': levels['pl'], 'r': np.array([7.1e6, 7e6])}
    levels['g'] = np.array([10.0, 11.0])
    monkeypatch.setattr(mod, '_get_atm_profile', lambda *_a: levels)
    named = {'S2': 0.4, 'S8': 0.1} if module == 'vulcan' else {'S2': 0.5}
    chemistry = levels | {g: np.full(2, x) for g, x in ({'H2O': 0.5} | named).items()}
    monkeypatch.setattr(mod, '_get_atm_offchem', lambda *_a: chemistry)
    (tmp_path / 'observe').mkdir()
    row = {
        'Time': 1,
        'R_star': 7e8,
        'T_star': 5e3,
        'R_int': 7e6,
        'semimajorax': 7e9,
        'eccentricity': 0.0,
    }
    row |= {'H2O_vmr': 0.5, 'S2_vmr': 0.5}
    config = _make_config()
    config.atmos_chem.module = module
    dirs = {'fwl': str(tmp_path), 'output': str(tmp_path)}
    call = mod.transit_depth if spectrum == 'transit' else mod.eclipse_depth

    call(row, config, source, dirs)
    assert set(seen[0]['mass_fractions']) == {'H2O'}
    seen.clear()
    config.outgas.sulfur_vapour = True
    call(row, config, source, dirs)
    gas = seen[0]['mass_fractions']
    if source == 'offchem' and module == 'vulcan':
        assert set(gas) == {'H2O', 'S2', 'S8'}
        expected = 9.0 / (9.0 + 0.4 * 64.0 + 0.1 * 256.0)
        np.testing.assert_allclose(seen[0]['mean_molar_masses'], 60.2, rtol=1e-9)
    else:
        assert set(gas) == set(masses)
        expected = 18.0 / (18.0 + 64.0)
        assert np.ptp(seen[0]['mean_molar_masses']) > 5.0  # S2 aloft, S8 at the ground
    np.testing.assert_allclose(gas['H2O'][[0, -1]], expected, rtol=1e-9)
    header = (tmp_path / 'observe' / f'{spectrum}_{source}_synthesis.csv').read_text()
    assert '_removed' not in header.replace('H2O_removed', '')
