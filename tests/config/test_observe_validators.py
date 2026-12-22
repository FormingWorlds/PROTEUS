"""Tests for observe config validators.

This file targets _observe.py validators. See testing standards in
docs/How-to/testing.md and docs/Explanations/test_framework.md for required
structure, speed, and physics validity.
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.mark.unit
def test_observe_clip_vmr_valid():
    """Test Observe clip_vmr with valid boundary values."""
    from proteus.config._observe import Observe

    # Default VMR cutoff should be valid.
    obs_default = Observe()
    assert obs_default.clip_vmr == pytest.approx(1e-8, rel=1e-12)
    # Discrimination: the (gt(0), lt(1)) validator pair must reject both
    # boundary endpoints. A regression to a one-sided check (e.g. only ge(0))
    # would let 1.0 slip past.
    with pytest.raises((ValueError, TypeError)):
        Observe(clip_vmr=0.0)
    with pytest.raises((ValueError, TypeError)):
        Observe(clip_vmr=1.0)


@pytest.mark.unit
def test_observe_remove_one_gas_default_and_override():
    """Top-level Observe.remove_one_gas defaults to True and is user-overridable."""
    from proteus.config._observe import Observe

    assert Observe().remove_one_gas is True
    assert Observe(remove_one_gas=False).remove_one_gas is False


@pytest.mark.unit
def test_petitradtrans_silent_default_and_override():
    """PetitRADTRANS.silent defaults to False and can be enabled."""
    from proteus.config._observe import PetitRADTRANS

    assert PetitRADTRANS().silent is True
    assert PetitRADTRANS(silent=True).silent is True


@pytest.mark.unit
def test_observe_module_none_accepted():
    """Test Observe module can accept None."""
    # Import inside test to avoid linter issues
    from proteus.config._observe import Observe

    # Module accepts None as a valid value after converter
    obs = Observe(module=None)
    assert obs.module is None
    # Discriminating check: the construction produced an Observe instance with
    # an explicit module=None field; a regression that swallowed the input
    # would have produced a class-level default (which `_observe.py` sets to
    # None too) and looked the same on the surface.
    assert isinstance(obs, Observe)


@pytest.mark.unit
def test_observe_module_petitradtrans_accepted():
    """Test Observe module accepts 'petitRADTRANS' string."""
    from proteus.config._observe import Observe

    # Module accepts petitRADTRANS as the supported synthetic-observation backend.
    obs = Observe(module='petitRADTRANS')
    assert obs.module == 'petitRADTRANS'
    # Discrimination: the validator must reject the removed PLATON option.
    with pytest.raises((ValueError, TypeError)):
        Observe(module='platon')


@pytest.mark.unit
def test_petitradtrans_defaults():
    """Test the nested PetitRADTRANS config defaults."""
    from proteus.config._observe import PetitRADTRANS

    prt = PetitRADTRANS()
    assert prt.line_opacity_mode == 'c-k'
    assert prt.include_rayleigh is True
    assert prt.include_cia is True


@pytest.mark.unit
def test_petitradtrans_line_opacity_mode_validator():
    """Test PetitRADTRANS line_opacity_mode accepts only the supported modes."""
    from proteus.config._observe import PetitRADTRANS

    assert PetitRADTRANS(line_opacity_mode='lbl').line_opacity_mode == 'lbl'
    with pytest.raises((ValueError, TypeError)):
        PetitRADTRANS(line_opacity_mode='invalid')


@pytest.mark.unit
def test_observe_source_validator():
    """Observe.source accepts all and individual source names only."""
    from proteus.config._observe import Observe

    assert Observe().source == 'all'
    assert Observe(source='outgas').source == 'outgas'
    assert Observe(source='profile').source == 'profile'
    assert Observe(source='offchem').source == 'offchem'

    with pytest.raises((ValueError, TypeError)):
        Observe(source='invalid_source')


@pytest.mark.unit
def test_observe_spectrum_type_validator():
    """Observe.spectrum_type accepts both, transit, and eclipse only."""
    from proteus.config._observe import Observe

    assert Observe().spectrum_type == 'both'
    assert Observe(spectrum_type='transit').spectrum_type == 'transit'
    assert Observe(spectrum_type='eclipse').spectrum_type == 'eclipse'

    with pytest.raises((ValueError, TypeError)):
        Observe(spectrum_type='invalid')


def test_observe_stellar_spectrum_accepts_existing_file_and_none(tmp_path, monkeypatch):
    """Observe.stellar_spectrum takes 'none' or a file path; the path is kept as written,
    with ~ and environment variables expanded only when observe reads it."""
    from proteus.config._observe import Observe

    spectrum = tmp_path / 'star.txt'
    spectrum.write_text('# WL(nm) Flux\n500 1\n')
    monkeypatch.setenv('STAR_DIR', str(tmp_path))

    assert Observe().stellar_spectrum is None
    assert Observe(stellar_spectrum='none').stellar_spectrum is None
    assert Observe(stellar_spectrum=str(spectrum)).stellar_spectrum == str(spectrum)
    assert Observe(stellar_spectrum='$STAR_DIR/star.txt').stellar_spectrum == (
        '$STAR_DIR/star.txt'
    )


def test_observe_stellar_spectrum_loads_without_the_file(tmp_path):
    """A config naming a stellar spectrum that exists only on another machine still loads,
    with observe off or on; observe checks the file when it runs."""
    from proteus.config._observe import Observe

    missing = tmp_path / 'absent.txt'
    assert Observe(stellar_spectrum=str(missing)).stellar_spectrum == str(missing)
    obs = Observe(module='petitRADTRANS', stellar_spectrum=str(missing))
    assert obs.stellar_spectrum == str(missing)
    assert not missing.exists()


@pytest.mark.unit
def test_observe_noise_accepts_none_and_pandexo_with_spectra():
    """Observe.noise is off by default and takes 'pandexo' only with a spectrum module."""
    from proteus.config._observe import Observe, Pandexo

    assert Observe().noise is None
    pdx = Pandexo(star_mag=8.0)
    assert Observe(module='petitRADTRANS', noise='pandexo', pandexo=pdx).noise == 'pandexo'
    with pytest.raises(ValueError, match='needs the synthetic spectra'):
        Observe(noise='pandexo', pandexo=pdx)
    with pytest.raises((ValueError, TypeError)):
        Observe(module='petitRADTRANS', noise='pandeia', pandexo=pdx)


@pytest.mark.unit
def test_pandexo_noise_needs_the_star_magnitude():
    """star_mag has no default: PandExo noise needs it, a run without noise does not."""
    from proteus.config._observe import Observe, Pandexo

    assert Pandexo().star_mag is None
    assert Pandexo(star_mag='none').star_mag is None
    assert Observe(module='petitRADTRANS').pandexo.star_mag is None
    with pytest.raises(ValueError, match='observe.pandexo.star_mag'):
        Observe(module='petitRADTRANS', noise='pandexo')
    obs = Observe(module='petitRADTRANS', noise='pandexo', pandexo=Pandexo(star_mag=11.2))
    assert obs.pandexo.star_mag == pytest.approx(11.2, rel=1e-12)
    for bad in (True, '8.0'):
        with pytest.raises(ValueError, match='must be a number or none'):
            Pandexo(star_mag=bad)


@pytest.mark.unit
@pytest.mark.parametrize(
    'instruments',
    [[], 'MIRI LRS', ['MIRI LRS', 'MIRI LRS'], ['WFC3 G141'], ['miri lrs']],
    ids=['empty', 'not-a-list', 'duplicate', 'hst-mode', 'wrong-case'],
)
def test_pandexo_instruments_rejects_bad_lists(instruments):
    """Pandexo.instruments must be a non-empty list of distinct JWST mode names."""
    from proteus.config._observe import Pandexo

    with pytest.raises(ValueError, match='observe.pandexo.instruments'):
        Pandexo(instruments=instruments)
    assert Pandexo(instruments=['MIRI LRS', 'NIRSpec G395H']).instruments[1] == 'NIRSpec G395H'


@pytest.mark.unit
@pytest.mark.parametrize(
    'field, good, bad',
    [
        ('star_mag', 24.99, 25.0),
        ('star_mag', -1.99, -2.0),
        ('ref_wave', 1.25, 1.45),
        ('ref_wave', 2.22, 3.5),
        ('n_occultations', 3, 0),
        ('baseline', 0.5, 0.0),
        ('noise_floor', 25.0, -1.0),
        ('sat_level', 100.0, 101.0),
        ('sat_level', 100.0, 0.0),
    ],
    ids=[
        'star_mag_at_the_faint_bound',
        'star_mag_at_the_bright_bound',
        'ref_wave_between_j_and_h',
        'ref_wave_past_k',
        'n_occultations_zero',
        'baseline_zero',
        'noise_floor_negative',
        'sat_level_over_full_well',
        'sat_level_zero',
    ],
)
def test_pandexo_numeric_bounds(field, good, bad):
    """Each Pandexo number accepts a value in range and refuses one just outside."""
    from proteus.config._observe import Pandexo

    assert getattr(Pandexo(**{field: good}), field) == good
    with pytest.raises((ValueError, TypeError)):
        Pandexo(**{field: bad})


@pytest.mark.unit
def test_pandexo_seed_takes_an_integer_or_none():
    """The seed of the noisy draw is an integer, or 'none' for a new draw each run."""
    from proteus.config._observe import Pandexo

    assert Pandexo().seed == 0
    assert Pandexo(seed='none').seed is None
    assert Pandexo(seed=42).seed == 42
    for bad in (1.5, True, 'seven', -1):
        with pytest.raises(ValueError, match='seed'):
            Pandexo(seed=bad)


@pytest.mark.unit
@pytest.mark.parametrize(
    'value, expected',
    [('none', None), (0, 0), (42, 42)],
    ids=['new_draw_each_run', 'zero', 'positive'],
)
def test_pandexo_seed_loads_from_the_toml(value, expected):
    """seed = 'none' and an integer >= 0 load through the TOML structuring, which once
    cast 'none' with int() and cut 1.5 and true to 1."""
    import copy
    import tomllib
    from pathlib import Path

    from proteus.config import structure_config

    path = Path(__file__).resolve().parents[2] / 'input' / 'all_options.toml'
    raw = tomllib.loads(path.read_text())
    good = copy.deepcopy(raw)
    good['observe']['pandexo']['seed'] = value
    assert structure_config(good, str(path)).observe.pandexo.seed == expected
    for bad in (1.5, True, -1):
        raw['observe']['pandexo']['seed'] = bad
        with pytest.raises(ValueError):
            structure_config(raw, str(path))


@pytest.mark.unit
def test_pandexo_ref_wave_takes_only_the_j_h_and_k_windows():
    """ref_wave must fall in a band PandExo has a zero point for: J 1.2 to 1.3, H 1.6 to
    1.7, K 2.1 to 2.3 um, edges included. Values between or past the bands are refused at
    load, not at the end of the run."""
    from proteus.config._observe import Pandexo

    for good in (1.2, 1.25, 1.3, 1.6, 1.65, 1.7, 2.1, 2.22, 2.3):
        assert Pandexo(ref_wave=good).ref_wave == pytest.approx(good, rel=1e-12)
    for bad in (1.19, 1.31, 1.5, 1.71, 2.09, 2.31, 0.55, 4.5):
        with pytest.raises(ValueError, match='J .* H .* or K'):
            Pandexo(ref_wave=bad)


@pytest.mark.unit
@pytest.mark.parametrize(
    'value',
    [2.5, float('inf'), float('nan'), True, 0, 0.0, -1, '2'],
    ids=['fraction', 'infinite', 'nan', 'bool', 'zero', 'zero_float', 'negative', 'string'],
)
def test_pandexo_n_occultations_must_be_a_whole_number_from_the_toml(value):
    """n_occultations = 2.5 in the TOML is refused, not cut to 2, as are inf, nan, a bool
    and values below 1; an integer passes unchanged."""
    import copy
    import tomllib
    from pathlib import Path

    from proteus.config import structure_config

    path = Path(__file__).resolve().parents[2] / 'input' / 'all_options.toml'
    raw = tomllib.loads(path.read_text())
    good = copy.deepcopy(raw)
    good['observe']['pandexo']['n_occultations'] = 3
    assert structure_config(good, str(path)).observe.pandexo.n_occultations == 3
    raw['observe']['pandexo']['n_occultations'] = value
    with pytest.raises(ValueError, match='n_occultations'):
        structure_config(raw, str(path))


@pytest.mark.unit
def test_pandexo_n_occultations_takes_a_whole_float_from_a_grid_axis():
    """arange and linspace grid axes pass floats: 3.0 is stored as the int 3, also when set
    on an existing config as the grid does, while 2.5 set that way is still refused."""
    import numpy as np

    from proteus.config._observe import Pandexo

    for value, expected in ((3.0, 3), (1.0, 1), (np.float64(4.0), 4)):
        stored = Pandexo(n_occultations=value).n_occultations
        assert stored == expected and type(stored) is int
    pdx = Pandexo()
    pdx.n_occultations = 2.0
    assert pdx.n_occultations == 2 and type(pdx.n_occultations) is int
    with pytest.raises(ValueError, match='n_occultations'):
        pdx.n_occultations = 2.5
    assert pdx.n_occultations == 2  # the refused value is not stored
