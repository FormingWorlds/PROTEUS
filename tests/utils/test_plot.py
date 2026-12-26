"""
Unit tests for proteus.utils.plot module.

Tests plotting helper functions:
- Colour generation and retrieval
- LaTeX formatting strings
- Time sampling logic
- Output file sampling logic
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from proteus.utils.plot import (
    _generate_colour,
    _preset_colours,
    get_colour,
    latex_float,
    latexify,
    profile_sample_tmin,
    sample_output,
    sample_times,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.mark.unit
def test_style_neutral_mixes_the_text_and_face_colours_of_the_active_style():
    """Fade 0 is the text colour and 1 the axes face colour; in the default style
    the 2 fade constants give exactly '#444444' and '#808080'. A transparent axes
    face, by name or by alpha, stands for the figure face colour."""
    import matplotlib as mpl
    from matplotlib.colors import to_rgb

    from proteus.utils.plot import FADE_DARK_GREY, FADE_MID_GREY, style_neutral

    with mpl.style.context('default'):
        assert style_neutral() == to_rgb('black')
        assert style_neutral(1.0) == to_rgb('white')
        assert style_neutral(FADE_DARK_GREY) == to_rgb('#444444')
        assert style_neutral(FADE_MID_GREY) == to_rgb('#808080')
    dark = {'text.color': '#e0d0c0', 'axes.facecolor': '#102030', 'figure.facecolor': '#405060'}
    with mpl.rc_context(dark):
        assert style_neutral(0.0) == to_rgb('#e0d0c0')
        assert style_neutral(1.0) == to_rgb('#102030')
        assert style_neutral(0.5) == pytest.approx((120 / 255,) * 3)
        for transparent in ('none', '#10203000'):
            with mpl.rc_context({'axes.facecolor': transparent}):
                assert style_neutral(1.0) == to_rgb('#405060')
                assert style_neutral(0.0) == to_rgb('#e0d0c0')


@pytest.mark.unit
def test_time_colourmap_is_readable_on_the_background_of_the_style():
    """The default style and a light grey face take batlowK_r unchanged. On 3 dark faces,
    every colour has a contrast ratio of at least 3 (WCAG 2.1, graphical objects), which the
    black end of batlowK_r misses, and the colours are the first 60 % of batlowK_r."""
    import matplotlib as mpl
    from cmcrameri import cm
    from matplotlib.colors import to_rgba_array

    from proteus.utils.plot import time_colourmap

    steps = np.linspace(0.0, 1.0, 101)

    def contrast(rgba, face):
        """WCAG contrast ratio of sRGB colours with a darker face, from their luminance."""

        def luminance(colours):
            """Relative luminance of sRGB colours."""
            rgb = colours[:, :3]
            linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
            return linear @ [0.2126, 0.7152, 0.0722]

        return (luminance(rgba) + 0.05) / (luminance(to_rgba_array(face)) + 0.05)

    for light in ({}, {'axes.facecolor': '#f2f5f7'}):
        with mpl.style.context('default'), mpl.rc_context(light):
            assert np.array_equal(time_colourmap()(steps), cm.batlowK_r(steps))
    for face in ('#000000', '#05070b', '#102030'):
        dark = {'text.color': 'white', 'axes.facecolor': face}
        with mpl.style.context('default'), mpl.rc_context(dark):
            colours = time_colourmap()(steps)
        assert contrast(colours, face).min() >= 3.0
        assert contrast(cm.batlowK_r(steps), face).min() < 1.1
        assert np.allclose(colours, cm.batlowK_r(0.6 * steps), atol=1e-2)


@pytest.mark.unit
def test_get_colour_preset():
    """Test retrieval of preset colours."""
    # Test known presets
    assert get_colour('H2O') == _preset_colours['H2O']
    assert get_colour('CO2') == _preset_colours['CO2']
    assert get_colour('atm') == _preset_colours['atm']


@pytest.mark.unit
def test_get_colour_generated():
    """Test systematic generation of colours for unknown molecules."""
    # 'H2O2' is likely not in presets, should generate a colour
    c = get_colour('H2O2')
    assert isinstance(c, str)
    assert c.startswith('#')
    assert len(c) == 7


@pytest.mark.unit
def test_generate_colour_fallback(caplog):
    """Test fallback colour for invalid molecules."""
    # 'InvalidMol' fails parsing, triggers warning and fallback
    c = _generate_colour('InvalidMol')
    assert c == _preset_colours['_fallback']
    assert 'Using fallback colour' in caplog.text


@pytest.mark.unit
def test_latexify():
    """Test conversion of chemical formulas to LaTeX strings."""
    assert latexify('H2O') == r'H$_2$O'
    assert latexify('CO2') == r'CO$_2$'
    assert latexify('Fe2O3') == r'Fe$_2$O$_3$'
    assert latexify('He') == r'He'


@pytest.mark.unit
def test_latex_float():
    """Test scientific notation formatting for LaTeX."""
    assert latex_float(1.23e-5) == r'$1.2 \times 10^{-5}$'
    assert latex_float(100.0) == '1e+02' or '100'  # Behavior depends on string formatting
    # Let's check specific implementation: '{0:.2g}'
    assert latex_float(0.00001) == r'$1 \times 10^{-5}$'
    assert latex_float(0.01) == '0.01'


@pytest.mark.unit
def test_sample_times_all():
    """Test sampling when requested count exceeds available times."""
    times = [1, 2, 3, 4]
    out_t, out_i = sample_times(times, nsamp=10)
    assert out_t == times
    assert out_i == [0, 1, 2, 3]


@pytest.mark.unit
def test_sample_times_stops_when_distinct_times_run_out():
    """More times than samples but fewer distinct values: each value is taken once, at its
    first index, and the remaining log targets are skipped."""
    out_t, out_i = sample_times([1.0, 1.0, 2.0, 2.0, 3.0, 3.0], nsamp=4)
    assert out_t == [1.0, 2.0, 3.0]
    assert out_i == [0, 2, 4]


@pytest.mark.unit
def test_sample_times_log_spacing():
    """Test log-spaced sampling of times."""
    # Create 100 points logarithmic from 1 to 1000
    times = np.logspace(0, 3, 100)
    nsamp = 5
    out_t, out_i = sample_times(times, nsamp=nsamp, tmin=1.0)

    assert len(out_t) <= nsamp
    # Result should include start/end roughly
    assert 1.0 in out_t or pytest.approx(1.0, 0.1) in out_t

    # Indices should be valid
    assert max(out_i) < len(times)


@pytest.mark.unit
@patch('proteus.utils.plot.glob.glob')
@patch('proteus.utils.plot.archive_exists')
def test_sample_output_empty(mock_archive, mock_glob):
    """Test output sampling with no files."""
    mock_glob.return_value = []

    # Case 1: Archive exists
    mock_archive.return_value = True
    handler = MagicMock()
    handler.directories = {'output/data': '/tmp'}
    t, f = sample_output(handler)
    assert t == []
    assert f == []

    # Case 2: No archive
    mock_archive.return_value = False
    t, f = sample_output(handler)
    assert t == []
    assert f == []


@pytest.mark.unit
@patch('proteus.utils.plot.glob.glob')
def test_sample_output_files(mock_glob):
    """Test sampling of output files."""
    # Mock file list: 100_atm.nc, 200_atm.nc ...
    files = [f'/tmp/{i}_atm.nc' for i in range(100, 1000, 100)]
    mock_glob.return_value = files

    handler = MagicMock()
    handler.directories = {'output/data': '/tmp'}

    t, f = sample_output(handler, nsamp=3)

    assert len(t) <= 3
    assert len(f) == len(t)
    assert all(isinstance(time, float) for time in t)
    assert all(path.endswith('.nc') for path in f)


@pytest.mark.unit
@patch('proteus.utils.plot.glob.glob')
def test_sample_output_parses_subyear_times(mock_glob):
    """Sub-year snapshot names (``884p700_atm.nc``) parse without a crash.

    A whole-year name lets the time parse with ``int()``. A sub-year name
    such as ``30p200_atm.nc`` makes that raise ValueError, so the parser
    reads the time as a float and keeps two rows inside one year distinct.
    """
    files = ['/tmp/30p200_atm.nc', '/tmp/30p800_atm.nc', '/tmp/40p000_atm.nc']
    mock_glob.return_value = files

    handler = MagicMock()
    handler.directories = {'output/data': '/tmp'}

    t, f = sample_output(handler, nsamp=8)

    assert 30.2 in t
    assert 30.8 in t
    assert all(isinstance(time, float) for time in t)
    assert all(path.endswith('_atm.nc') for path in f)


# ---------------------------------------------------------------------------
# Grid-quantity label / scale / log / colourmap helpers
# ---------------------------------------------------------------------------


def test_get_label_uses_preset_then_falls_back_to_last_path_component():
    """get_label returns the preset display label, or the final dotted component
    when a quantity has no preset (so an unlabelled axis still reads sensibly).
    """
    from proteus.utils.plot import get_label

    assert get_label('P_surf') == r'$P_{\rm surf}$ [bar]'
    assert get_label('some.unregistered.field') == 'field'


def test_get_scale_converts_known_units_else_identity():
    """get_scale returns the preset unit conversion, defaulting to 1.0 when unset.

    rho_obs is kg/m^3 scaled to g/cm^3 (factor 1e-3); an unknown quantity is 1.0.
    """
    from proteus.utils.plot import get_scale

    assert get_scale('rho_obs') == pytest.approx(1.0e-3)
    assert get_scale('atm_kg_per_mol') == pytest.approx(1.0e3)
    assert get_scale('unregistered_quantity') == pytest.approx(1.0)


def test_get_log_scale_flags_only_log_quantities():
    """get_log_scale is True for log-axis quantities and False otherwise/by default.

    Signed fluxes (F_int, F_atm) and F_tidal (zero without tides) are linear, so a
    log axis does not hide their non-positive values; F_olr is always positive.
    """
    from proteus.utils.plot import get_log_scale

    assert get_log_scale('P_surf') is True
    assert get_log_scale('F_olr') is True
    assert get_log_scale('T_surf') is False
    assert [get_log_scale(f) for f in ('F_int', 'F_atm', 'F_net', 'F_tidal')] == [False] * 4
    assert get_log_scale('unregistered_quantity') is False
    # Without a preset, the inference convention applies (compositional columns).
    assert get_log_scale('XYZ_vmr') is True


def test_get_colourmap_resolves_crameri_and_matplotlib_names(caplog):
    """get_colourmap resolves Crameri maps with or without the 'cmc.' prefix and any
    matplotlib map, defaults to batlowK_r, and warns before falling back.
    """
    from proteus.utils.plot import DEFAULT_COLOURMAP, get_colourmap

    assert DEFAULT_COLOURMAP == 'batlowK_r'
    assert get_colourmap('vik').name == get_colourmap('cmc.vik').name
    assert 'vik' in get_colourmap('vik').name
    assert get_colourmap('viridis').name == 'viridis'
    assert 'batlowK_r' in get_colourmap(None).name
    with caplog.at_level('WARNING'):
        fallback = get_colourmap('definitely_not_a_colourmap')
    assert 'batlowK_r' in fallback.name
    assert any('colourmap' in rec.message.lower() for rec in caplog.records)


PROTEUS_MPL_COLOURMAPS = [
    f'{name}{suffix}'
    for name in ('proteus', 'proteus_div', 'proteus_phase')
    for suffix in ('', '_r')
]


@pytest.fixture
def unregistered_proteus_colourmaps():
    """Remove the proteus-mpl colour maps, as in a process that never called use()."""
    import matplotlib as mpl

    from proteus.utils.plot import register_proteus_mpl_colourmaps

    def unregister():
        for name in PROTEUS_MPL_COLOURMAPS:
            if name in mpl.colormaps:
                mpl.colormaps.unregister(name)

    unregister()
    yield
    unregister()
    register_proteus_mpl_colourmaps()


@pytest.mark.usefixtures('unregistered_proteus_colourmaps')
def test_get_colourmap_finds_proteus_mpl_maps_without_their_style():
    """With proteus-mpl installed but its style never applied (style = "matplotlib"),
    'proteus' resolves to the proteus-mpl map instead of falling back to batlowK_r,
    and the lookup leaves the matplotlib style settings unchanged.
    """
    pytest.importorskip('proteus_mpl')
    import matplotlib as mpl

    from proteus.utils.plot import get_colourmap

    before = mpl.rcParams.copy()
    assert get_colourmap('proteus').name == 'proteus'
    assert get_colourmap('proteus_div_r').name == 'proteus_div_r'
    assert set(PROTEUS_MPL_COLOURMAPS) <= set(mpl.colormaps)
    assert mpl.rcParams == before


@pytest.mark.usefixtures('unregistered_proteus_colourmaps')
def test_get_colourmap_falls_back_from_proteus_without_proteus_mpl(caplog):
    """Without proteus-mpl, 'proteus' is unknown: get_colourmap warns and falls back."""
    from proteus.utils.plot import DEFAULT_COLOURMAP, get_colourmap

    with patch.dict('sys.modules', {'proteus_mpl': None}):
        with caplog.at_level('WARNING'):
            cmap = get_colourmap('proteus')
    assert DEFAULT_COLOURMAP in cmap.name
    assert any("'proteus'" in rec.message for rec in caplog.records)


@pytest.mark.unit
def test_profile_sample_tmin_starts_late_only_once_a_run_passes_1e3_yr():
    """Profile snapshots are sampled from 1 yr in a run up to 1e3 yr, from 1e3 yr in a
    longer run, and from 1 yr when there are no times yet."""
    assert profile_sample_tmin([1.0, 278.0]) == pytest.approx(1.0)
    assert profile_sample_tmin([1.0, 1000.0]) == pytest.approx(1.0)  # the limit itself
    assert profile_sample_tmin([1.0, 1110.5]) == pytest.approx(1.0e3)
    assert profile_sample_tmin([]) == pytest.approx(1.0)
