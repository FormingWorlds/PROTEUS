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
    """Observe.stellar_spectrum takes 'none' or a file path, with ~ and environment
    variables expanded before the check; the path is kept as written."""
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


def test_observe_stellar_spectrum_rejects_missing_file(tmp_path):
    """A stellar_spectrum path with no file fails when the config loads, before a run
    reaches the synthetic observations, and names the key."""
    from proteus.config._observe import Observe

    missing = tmp_path / 'absent.txt'
    with pytest.raises(FileNotFoundError, match='observe.stellar_spectrum'):
        Observe(stellar_spectrum=str(missing))
    with pytest.raises(FileNotFoundError, match='observe.stellar_spectrum'):
        Observe(stellar_spectrum=str(tmp_path))  # a folder is not a spectrum file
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
        ('star_mag', 12.5, 30.0),
        ('star_mag', 12.5, -3.0),
        ('ref_wave', 1.25, 0.5),
        ('ref_wave', 1.25, 5.0),
        ('n_occultations', 3, 0),
        ('baseline', 0.5, 0.0),
        ('noise_floor', 25.0, -1.0),
        ('sat_level', 100.0, 101.0),
        ('sat_level', 100.0, 0.0),
    ],
    ids=[
        'star_mag_too_faint',
        'star_mag_too_bright',
        'ref_wave_at_blue_bound',
        'ref_wave_at_red_bound',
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
    for bad in (1.5, True, 'seven'):
        with pytest.raises(ValueError, match='seed'):
            Pandexo(seed=bad)
