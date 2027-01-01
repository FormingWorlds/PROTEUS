"""The viscosities of the Aragog interior: the blended one stored for trapping, the solid one written to the snapshot.

Aragog blends a solid and a melt viscosity into the bulk viscosity of each node, the
viscosity the trapping schemes compact a mush with. The melt-free solid viscosity, the
solid end of that blend, is written beside it in the interior snapshot. See ``docs/How-to/testing.md`` and
``docs/Explanations/test_framework.md`` for the test framework.
"""

from __future__ import annotations

from types import SimpleNamespace

import netCDF4 as nc
import numpy as np
import pytest

from proteus.interior_energetics.aragog import AragogRunner

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _output(n_stag: int = 4) -> SimpleNamespace:
    """A solver output stand-in for a mush: bulk viscosity 1e6 Pa s, solid 1e20-1e21 Pa s."""
    r_basic = np.linspace(3.5e6, 6.3e6, n_stag + 1)
    return SimpleNamespace(
        S_final=np.linspace(2600.0, 2500.0, n_stag),
        phi_stag=np.full(n_stag, 0.3),
        visc_stag=np.full(n_stag, 1.0e6),
        rho_stag=np.full(n_stag, 3800.0),
        r_basic=r_basic,
        r_stag=0.5 * (r_basic[:-1] + r_basic[1:]),
        mass_stag=np.full(n_stag, 1.0e23),
        T_stag=np.full(n_stag, 2500.0),
        P_stag=np.linspace(1.0e11, 1.0e9, n_stag),
        heat_flux=np.full(n_stag + 1, 1.0e2),
        heating=np.zeros(n_stag),
        Phi_global=0.3,
        visc_solid_stag=np.logspace(21.0, 20.0, n_stag),
        visc_solid_b=np.logspace(21.2, 19.8, n_stag + 1),
    )


def test_stored_profiles_give_trapping_the_blended_viscosity():
    """The interior state carries the solver's blended viscosity in ``visc``, 1e6 Pa s in
    this mush, the profile the trapping step compacts with. The melt-free solid viscosity,
    14 to 15 orders higher here, is not put on the interior state: it goes only to the
    snapshot."""
    out = _output()
    interior = SimpleNamespace()
    AragogRunner._store_profiles(interior, out, None)

    np.testing.assert_array_equal(interior.visc, out.visc_stag)
    assert not hasattr(interior, 'visc_solid') and not hasattr(interior, 'visc_solid_b')
    assert np.all(interior.visc < 1.0e-13 * out.visc_solid_stag)


@pytest.mark.parametrize('present', [True, False], ids=['solid-viscosity', 'older-aragog'])
def test_snapshot_writes_the_solid_viscosity_beside_the_bulk_one(tmp_path, present):
    """The interior snapshot holds log10 of the solid viscosity on the staggered nodes,
    beside log10 of the bulk viscosity, when the solver gives it, and only the bulk one
    when it does not."""
    (tmp_path / 'data').mkdir()
    out = _output()
    if not present:
        del out.visc_solid_stag
    AragogRunner._write_output_ncdf(str(tmp_path), 2512.69358, out)
    (path,) = (tmp_path / 'data').glob('*_int.nc')

    with nc.Dataset(path) as ds:
        np.testing.assert_allclose(ds['log10visc_s'][:], np.full(4, 6.0), rtol=0.0, atol=1e-12)
        if present:
            assert ds['log10visc_solid_s'].dimensions == ('staggered',)
            np.testing.assert_allclose(
                ds['log10visc_solid_s'][:], np.linspace(21.0, 20.0, 4), rtol=0.0, atol=1e-12
            )
        else:
            assert 'log10visc_solid_s' not in ds.variables
