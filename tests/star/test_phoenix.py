"""Unit tests for ``src/proteus/star/phoenix.py``.

``phoenix_params`` takes Teff, radius and log g from a stellar track or the config, and guards the
mass. It is no solver, so the tests pin closed-form log g values.

See also:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from proteus.star.phoenix import phoenix_params

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _build_handler_with_track(
    *,
    Teff_override=None,
    radius_override=None,
    logg_override=None,
    tracks='spada',
    Mstar=1.0,
    FeH=0.0,
    alpha=0.0,
):
    """Build a MagicMock Proteus handler shaped like the live config tree."""
    handler = MagicMock()
    handler.config.star.mass = Mstar
    handler.config.star.mors.age_now = 4.567
    handler.config.star.mors.phoenix_FeH = FeH
    handler.config.star.mors.phoenix_alpha = alpha
    handler.config.star.mors.phoenix_Teff = Teff_override
    handler.config.star.mors.phoenix_radius = radius_override
    handler.config.star.mors.phoenix_log_g = logg_override
    handler.config.star.mors.tracks = tracks
    return handler


def test_phoenix_params_pulls_teff_and_radius_from_spada_track():
    """When config overrides are None and tracks='spada', phoenix_params
    must call ``Value(age_Myr, 'Teff')`` and ``Value(age_Myr, 'Rstar')``.

    Discriminating: a regression that swapped the keys, used the
    baraffe entry points, or called Value with the age in Gyr instead
    of Myr would land on different numbers. Pin Teff/radius to the
    mocked Value return and assert age_Myr was passed in the call.
    """
    handler = _build_handler_with_track(tracks='spada')

    track = MagicMock()
    track.Value.side_effect = lambda age_Myr, key: {'Teff': 5778.0, 'Rstar': 1.0}[key]
    params = phoenix_params(handler, stellar_track=track, age_yr=4.567e9)

    assert params['Teff'] == pytest.approx(5778.0, rel=1e-12)
    assert params['radius'] == pytest.approx(1.0, rel=1e-12)
    # Age conversion check: 4.567 Gyr -> 4567 Myr. The Value calls
    # must receive age_Myr (~4567), not age_Gyr (~4.6) or age_yr (~5e9).
    age_call_args = [call.args[0] for call in track.Value.call_args_list]
    assert all(abs(a - 4567.0) < 1.0 for a in age_call_args)
    # Discrimination guard: a regression to age_yr would land at 4.567e9.
    assert all(a < 1.0e6 for a in age_call_args)


def test_phoenix_params_pulls_from_baraffe_track_when_tracks_is_baraffe():
    """The baraffe branch (lines 84-85, 93-94) calls different methods
    on the track object: ``BaraffeStellarTeff(age_yr)`` and
    ``BaraffeStellarRadius(age_yr)``.

    Discriminating: assert these two methods were called and the
    spada ``Value`` was not. A regression that fell through to spada
    would leave the Baraffe methods uncalled and the spada ``Value``
    method called.
    """
    handler = _build_handler_with_track(tracks='baraffe', Mstar=0.5)

    track = MagicMock()
    track.BaraffeStellarTeff.return_value = 3500.0
    track.BaraffeStellarRadius.return_value = 0.4
    params = phoenix_params(handler, stellar_track=track, age_yr=1.0e9)

    assert params['Teff'] == pytest.approx(3500.0, rel=1e-12)
    assert params['radius'] == pytest.approx(0.4, rel=1e-12)
    # Branch dispatch: Baraffe entry points were called, spada was not.
    track.BaraffeStellarTeff.assert_called_once_with(1.0e9)
    track.BaraffeStellarRadius.assert_called_once_with(1.0e9)
    assert track.Value.call_count == 0


@pytest.mark.physics_invariant
def test_phoenix_params_computes_logg_from_mass_and_radius():
    """Without a log g, `phoenix_params` takes G M / R^2 in cgs. The nominal Sun of the IAU has
    log g = 4.4381, and a star of 0.5 M_sun and 0.4 R_sun is log10(0.5 / 0.4^2) higher; with
    mass and radius swapped it is 0.29 dex off. The limit of 5e-4 holds the difference of the constants of MORS
    and is far below a factor of 100 (2 dex)."""
    for mass, radius, shift in ((1.0, 1.0, 0.0), (0.5, 0.4, np.log10(3.125))):
        handler = _build_handler_with_track(
            tracks='spada', Mstar=mass, Teff_override=5778.0, radius_override=radius
        )
        params = phoenix_params(handler, stellar_track=None, age_yr=4.567e9)
        assert params['logg'] == pytest.approx(4.4381 + shift, abs=5e-4)
        assert (params['radius'], params['Teff']) == pytest.approx((radius, 5778.0))


@pytest.mark.physics_invariant
def test_phoenix_params_rejects_mass_outside_track_range():
    """phoenix_params must raise ValueError when stellar mass is
    outside the allowed range for the chosen track type.

    Edge: spada tracks span 0.10 - 1.25 M_sun. A 2.0 M_sun star
    must fail validation.

    Discriminating: the same star with its own log g needs no mass and passes.
    """
    handler = _build_handler_with_track(
        tracks='spada',
        Mstar=2.0,
        radius_override=2.0,  # provided so logg branch runs
    )
    with pytest.raises(ValueError, match='outside of'):
        phoenix_params(handler)
    handler.config.star.mors.phoenix_log_g = 4.2
    params = phoenix_params(handler)
    assert (params['radius'], params['logg']) == (pytest.approx(2.0), pytest.approx(4.2))


def test_phoenix_params_respects_explicit_config_overrides():
    """When all of phoenix_Teff, phoenix_radius, phoenix_log_g are
    set in the config, the resolver returns them verbatim and does
    not consult the stellar track.

    Edge: ensures the config-override path short-circuits the
    track-driven calculation.
    """
    handler = _build_handler_with_track(
        Teff_override=4200.0,
        radius_override=0.7,
        logg_override=4.65,
    )
    track = MagicMock()  # would raise if consulted with unmocked .Value
    params = phoenix_params(handler, stellar_track=track, age_yr=1.0e9)
    assert params['Teff'] == pytest.approx(4200.0, rel=1e-12)
    assert params['radius'] == pytest.approx(0.7, rel=1e-12)
    assert params['logg'] == pytest.approx(4.65, rel=1e-12)
    # Discrimination: the track was passed in but should NOT have
    # been queried for Teff or radius.
    assert track.Value.call_count == 0
    assert track.BaraffeStellarTeff.call_count == 0


# ---------------------------------------------------------------------------
# PHOENIX grid
# ---------------------------------------------------------------------------
