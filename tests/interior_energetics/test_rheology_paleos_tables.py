"""Tests for ``proteus.interior_energetics.rheology_paleos`` on the production tables.

Source under test: the end members read from the installed PALEOS MgSiO3 solid and liquid
tables with elastic moduli (``K_T K_S mu`` after ``phase``) in the FWL data directory.

Invariant checked: at 50 GPa and 3000 K, inside both table extents, the interpolated rho,
K_S and mu of bridgmanite and of the melt reproduce the PALEOS Python API
(cross-implementation check), and the solid is stiffer in shear than the melt.

The test parses the full tables, so it runs in the slow nightly tier. It fails when a pinned
table is missing or lacks the moduli columns, and is skipped without the dataset or FWL_DATA. The synthetic-table tests of the same
module are in ``test_rheology_paleos.py``.

See ``docs/How-to/testing.md`` and ``docs/Validation/interior_energetics/rheology_paleos.md``.
"""

from __future__ import annotations

import pytest

from proteus.interior_energetics import rheology_paleos as rpal

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]


def _installed_tables():
    """Paths of the installed PALEOS MgSiO3 tables, or None without the dataset or FWL_DATA."""
    try:
        return rpal.table_paths()
    except (KeyError, OSError):  # dataset not declared in this fwl-io, or no FWL_DATA
        return None


@pytest.mark.parametrize('root', [None, '', 'explicit'])
def test_missing_table_directory(monkeypatch, tmp_path, root):
    """Only an empty default installation can skip the cross-check."""
    paths = {phase: tmp_path / phase for phase in ('solid', 'liquid')}
    monkeypatch.setattr(rpal, 'table_paths', lambda: paths)
    if root is None:
        monkeypatch.delenv('FWL_DATA', raising=False)
    else:
        monkeypatch.setenv('FWL_DATA', str(tmp_path) if root else '')

    assert _installed_tables() == (paths if root else None)
    paths['solid'].touch()
    assert _installed_tables() == paths
    paths['liquid'].touch()
    assert _installed_tables() == paths


_INSTALLED = _installed_tables()


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.skipif(
    _INSTALLED is None,
    reason='no PALEOS MgSiO3 dataset in this fwl-io, or no FWL_DATA',
)
def test_tables_match_paleos_api_for_bridgmanite_and_melt(tmp_path, validation_plot):
    """Cross-check with the PALEOS Python API at 50 GPa and 3000 K.

    The point lies inside both table extents: the liquid table starts at 2321 K at 50 GPa.
    Reference values from ``paleos.mgsio3_eos`` (Wolf15 bridgmanite, Wolf18 melt):
    brg rho 4510.50 kg/m3, K_S 397.53 GPa, mu 198.50 GPa; melt rho 4184.86 kg/m3,
    K_S 256.13 GPa, mu 60.19 GPa. Tolerance 2e-3: bilinear interpolation on the
    150 points-per-decade grid.
    """
    for path in _INSTALLED.values():
        assert path.is_file(), f'{path} is missing: fetch the pinned PALEOS tables'
        with open(path) as fh:
            row = next((ln for ln in fh if ln.strip() and not ln.startswith('#')), '')
        assert len(row.split()) == len(rpal.COLUMNS), f'{path} lacks the moduli columns'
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
