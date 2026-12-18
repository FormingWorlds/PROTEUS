"""Tests for ``proteus.interior_energetics.rheology_paleos`` on the production tables.

Source under test: the end members read from the installed PALEOS MgSiO3 solid and liquid
tables with elastic moduli (``K_T K_S mu`` after ``phase``) in the FWL data directory.

Invariant checked: at 50 GPa and 2000 K, the interpolated rho, K_S and mu of bridgmanite
and of the melt reproduce the PALEOS Python API (cross-implementation check), and the
solid is stiffer in shear than the melt.

The test parses the full tables, so it runs in the slow nightly tier, and it is skipped
while the installed tables lack the moduli columns. The synthetic-table tests of the same
module are in ``test_rheology_paleos.py``.

See ``docs/How-to/testing.md`` and ``docs/Validation/interior_energetics/rheology_paleos.md``.
"""

from __future__ import annotations

import pytest

from proteus.interior_energetics import rheology_paleos as rpal

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]


def _tables_with_moduli():
    """Installed PALEOS tables if they carry the moduli columns, else None."""
    try:
        paths = rpal.table_paths()
    except (KeyError, OSError):  # dataset not declared in this fwl-io, or no FWL_DATA
        return None
    for path in paths.values():
        if not path.is_file():
            return None
        with open(path) as fh:
            row = next((ln for ln in fh if ln.strip() and not ln.startswith('#')), '')
        if len(row.split()) != len(rpal.COLUMNS):
            return None
    return paths


_INSTALLED = _tables_with_moduli()


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.skipif(
    _INSTALLED is None,
    reason='installed PALEOS MgSiO3 tables have no elastic moduli columns',
)
def test_tables_match_paleos_api_for_bridgmanite_and_melt(tmp_path, validation_plot):
    """Cross-check with the PALEOS Python API at 50 GPa and 3000 K.

    The point lies inside both table extents: the liquid table starts at 2321 K at 50 GPa.
    Reference values from ``paleos.mgsio3_eos`` (Wolf15 bridgmanite, Wolf18 melt):
    brg rho 4510.50 kg/m3, K_S 397.53 GPa, mu 198.50 GPa; melt rho 4184.86 kg/m3,
    K_S 256.13 GPa, mu 60.19 GPa. Tolerance 2e-3: bilinear interpolation on the
    150 points-per-decade grid.
    """
    rpal.clear_mush_cache()
    em = rpal.load_mush(_INSTALLED['solid'], _INSTALLED['liquid'], tmp_path).endmembers(
        50e9, 3000.0
    )
    ref = {
        'rho_sol': 4510.50,
        'kappa_sol': 397.53e9,
        'mu_sol': 198.50e9,
        'rho_liq': 4184.86,
        'kappa_liq': 256.13e9,
        'mu_liq': 60.19e9,
    }
    for key, val in ref.items():
        assert float(em[key]) == pytest.approx(val, rel=2e-3), key
    # the phases are not swapped: solid and melt shear moduli differ by a factor 3
    assert float(em['mu_sol']) > 3.0 * float(em['mu_liq'])
    rpal.clear_mush_cache()

    def figure():
        import matplotlib.pyplot as plt

        keys = list(ref)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.axhspan(-2.0, 2.0, alpha=0.2, label='Tolerance, 2e-3')
        ax.plot(range(len(keys)), [1e3 * (float(em[k]) / ref[k] - 1.0) for k in keys], 'o',
                label='Tables / PALEOS API - 1')  # fmt: skip
        ax.axhline(0.0, ls='--')
        ax.set_xticks(range(len(keys)), keys)
        ax.set_ylabel('Relative difference [1e-3]')
        ax.set_xlabel('End member at 50 GPa, 3000 K')
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'rheology_paleos_api_crosscheck')
