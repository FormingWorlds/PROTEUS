"""Unit tests for the eddy diffusivity fields of ``proteus.config._interior.Interior``.

A positive value scales the mixing-length diffusivity, a negative value sets a fixed one
and 0 turns it off, so every finite value is legal; NaN and the infinities are refused.
"""

from __future__ import annotations

import pytest

from proteus.config._interior import Interior

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_FIELDS = ('eddy_diffusivity_thermal', 'eddy_diffusivity_chemical')


@pytest.mark.parametrize('name', _FIELDS)
@pytest.mark.parametrize('bad', [float('nan'), float('inf'), float('-inf')])
def test_eddy_diffusivity_rejects_non_finite_values(name, bad):
    """NaN or an infinity would give a non-finite diffusivity on every node; the field
    refuses it and the message names the field."""
    with pytest.raises(ValueError, match=f'`{name}` must be a finite number'):
        Interior(module='aragog', **{name: bad})


@pytest.mark.parametrize('name', _FIELDS)
@pytest.mark.parametrize('good', [-1.0e-3, 0.0, 2.5])
def test_eddy_diffusivity_accepts_finite_values_of_either_sign(name, good):
    """A fixed (negative), zero and scaled (positive) diffusivity stay legal."""
    i = Interior(module='aragog', **{name: good})
    assert getattr(i, name) == good
