"""The solid viscosity of the Aragog interior: stored for the trapping step and written to the snapshot.

Aragog blends a solid and a melt viscosity into the bulk viscosity of each node. The solid
branch of that blend, at the staggered and basic nodes, is the viscosity of the crystal
framework that the trapping schemes compact a mush with. See ``docs/How-to/testing.md`` and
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
    """A solver output stand-in for a mush: bulk viscosity 1e6 Pa s, solid branch 1e20-1e21 Pa s."""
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


def test_stored_profiles_carry_the_solid_viscosity_of_both_node_sets():
    """The solid branch of the viscosity blend reaches the interior state at the staggered
    (``visc_solid``) and basic (``visc_solid_b``) nodes, apart from the bulk viscosity, 14 to
    15 orders lower here, which stays in ``visc``. An output from an Aragog without the
    fields leaves both unset."""
    out = _output()
    interior = SimpleNamespace()
    AragogRunner._store_profiles(interior, out)

    np.testing.assert_array_equal(interior.visc_solid, out.visc_solid_stag)
    np.testing.assert_array_equal(interior.visc_solid_b, out.visc_solid_b)
    np.testing.assert_array_equal(interior.visc, out.visc_stag)
    assert interior.visc_solid_b.size == interior.visc_solid.size + 1

    del out.visc_solid_stag, out.visc_solid_b
    bare = SimpleNamespace()
    AragogRunner._store_profiles(bare, out)
    assert bare.visc_solid is None and bare.visc_solid_b is None
    np.testing.assert_array_equal(bare.visc, out.visc_stag)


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
