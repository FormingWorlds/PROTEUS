"""Smoke test: a coupled run refers every fO2 column to one iron-wüstite buffer.

Source: ``outgas.iw_buffer`` in ``proteus.outgas.calliope`` and ``proteus.outgas.lavatmos``, and
the loop of ``Proteus.start``. The dummy planet of ``tests/integration/dummy.toml`` runs from
the start to its first rows with a real CALLIOPE solve in every row. The rock-vapour case adds
a stand-in for LavAtmos and FastChem that returns a fixed O2 mixing ratio.

Contract clauses checked:
  - the O2 pressure of each outgassing solve is the buffer of the config plus the offset column
  - the rock-vapour offset refers to the same buffer
  - the stored config names the buffer, and the same run then refuses to resume with another
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from calliope.oxygen_fugacity import OxygenFugacity
from helpers import PROTEUS_ROOT

from proteus import Proteus
from proteus.config import read_config_object

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(120)]

VMR_O2 = 1.0e-7  # O2 mixing ratio of the rock-vapour stand-in


def _start(out, buffer, vapourise=False):
    """Run the dummy planet for 6 iterations with ``outgas.iw_buffer`` and return the runner."""
    runner = Proteus(config_path=PROTEUS_ROOT / 'tests' / 'integration' / 'dummy.toml')
    config = runner.config
    config.outgas.iw_buffer, config.outgas.vapourise = buffer, vapourise
    config.params.out.path = str(out)
    runner.init_directories()
    config.params.stop.iters.maximum = 6
    config.params.out.write_mod = 1
    config.params.out.archive_mod = 'none'
    runner.start(resume=False, offline=True)
    return runner


def _lavatmos_stand_in(monkeypatch, out):
    """Replace LavAtmos: add 1 bar of H2O to the volatile pressure and give O2 as VMR_O2.
    Return the list of the O2 pressures [bar] that the outgassing solves handed over."""
    import proteus.outgas.lavatmos as lavatmos
    import proteus.utils.coupler as coupler

    volatile = []

    def run_lavatmos(dirs, config, hf_row, nfrac, first_iter):
        volatile.append(hf_row['O2_bar'])
        folder = lavatmos.paths_importer(dirs).fastchem3_output
        with open(os.path.join(folder, 'boa_chem.dat'), 'w') as f:
            f.write(f'Pbar mu H2O1 O2\n{hf_row["P_surf"] + 1.0} 18.0 {1.0 - VMR_O2} {VMR_O2}\n')

    (out / 'input' / 'lava_compositions').mkdir(parents=True)
    monkeypatch.setenv('LAVA_DIR', str(out))
    monkeypatch.setenv('FC_DIR', str(out))
    monkeypatch.setattr(lavatmos, 'run_lavatmos', run_lavatmos)
    fractions = {e: 0.0 for e in lavatmos.element_list} | {'H': 0.6, 'O': 0.3, 'Si': 0.1}
    monkeypatch.setattr(lavatmos, 'read_in_element_fracs_normalized', lambda p: fractions)
    for name in ('_get_lavatmos_version', '_get_thermoengine_version'):
        monkeypatch.setattr(coupler, name, lambda: 'stand-in')
    return volatile


@pytest.mark.physics_invariant
@pytest.mark.parametrize('vapourise', [False, True], ids=['volatiles', 'rock vapour'])
@pytest.mark.parametrize('buffer', ['fischer', 'oneill'])
def test_every_fo2_column_of_a_run_has_one_buffer(tmp_path, monkeypatch, buffer, vapourise):
    """From the start row on, log10 of the O2 pressure of the solve is ``outgas.iw_buffer`` at
    T_magma plus ``fO2_shift_IW_derived``; with rock vapour the absolute value and the offset
    of the combined gas differ by the same buffer. The default buffer misses by more than
    0.01 dex in at least one row."""
    out = tmp_path / 'run'
    volatile = _lavatmos_stand_in(monkeypatch, tmp_path / 'lava') if vapourise else None
    runner = _start(out, buffer, vapourise)
    hf = runner.hf_all
    assert len(hf) >= 5
    iw = np.array([OxygenFugacity(buffer)(T) for T in hf['T_magma']])
    other = np.array([OxygenFugacity('sastre27')(T) for T in hf['T_magma']])
    p_O2 = np.array(volatile[-len(hf) :]) if vapourise else hf['O2_bar'].to_numpy()
    solved = np.log10(p_O2) - hf['fO2_shift_IW_derived']
    np.testing.assert_allclose(solved, iw, rtol=0, atol=1e-9)
    assert np.abs(solved - other).max() > 0.01
    # The O seed at the reference temperature [K] passed its check.
    np.testing.assert_allclose(hf['T_O_seed'], 2173.0, rtol=0, atol=1e-9)
    if vapourise:
        gas = hf['fO2_vapourise_derived'] - hf['fO2_vapourise_shift_IW_derived']
        np.testing.assert_allclose(gas, iw, rtol=0, atol=1e-9)
        np.testing.assert_allclose(
            hf['fO2_vapourise_derived'], np.log10(VMR_O2 * hf['P_surf']), rtol=0, atol=1e-9
        )
    assert read_config_object(out / 'init_coupler.toml').outgas.iw_buffer == buffer

    resumed = Proteus(config_path=PROTEUS_ROOT / 'tests' / 'integration' / 'dummy.toml')
    resumed.config.params.out.path = str(out)
    resumed.init_directories()
    with pytest.raises(ValueError, match=f'set outgas.iw_buffer = "{buffer}"'):
        resumed.start(resume=True, offline=True)
