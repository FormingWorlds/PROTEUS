"""Check the OLR reference curves for AGNI against the lines in Hamano et al. (2015)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

ROOT = Path(__file__).resolve().parents[2]
FIGURE = ROOT / 'tests/validation/data/agni_runaway/hamano2015_fig12a.csv'
AGNI_DATA = ROOT / 'AGNI/res/literature_data/runaway'


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_runaway_curves_agree_with_hamano_figure():
    """At 260 bar the two readings of Fig. 12a agree to 1.1 W m-2 on their shared grid.

    Hamano et al. (2015), doi:10.1088/0004-637X/806/2/216. The red line starts at
    1300 K in the PDF, but the first sample in the AGNI file is at 1319 K.
    """
    figure = pd.read_csv(FIGURE, comment='#')
    curves = {'Goldblatt': 'Goldblatt13', 'Kopparapu': 'Kopparapu13', 'Hamano': 'Hamano15'}
    assert set(figure['curve']) == set(curves)
    for name, stem in curves.items():
        points = figure[figure['curve'] == name]
        grid = points['T_K'].to_numpy()
        first = 1300 if name == 'Hamano' else 400
        np.testing.assert_array_equal(grid, np.arange(first, 1501, 25))

        data = np.loadtxt(AGNI_DATA / f'{stem}_data.txt', delimiter=',')
        temperature, flux = data[np.argsort(data[:, 0], kind='stable')].T
        shared = (grid >= temperature[0]) & (grid <= temperature[-1])
        start = 1325 if name == 'Hamano' else 400
        np.testing.assert_array_equal(grid[shared], np.arange(start, 1501, 25))
        agni = np.interp(grid[shared], temperature, flux)
        pdf = points['OLR_W_m2'].to_numpy()
        assert np.isfinite(pdf).all()
        np.testing.assert_allclose(
            agni, pdf[shared], atol=1.1, rtol=0, equal_nan=False, err_msg=name
        )
