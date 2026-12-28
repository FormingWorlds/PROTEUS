"""Check: flux of stored band-count states with a chosen band count and AGNI commit; writes probe.json."""

import json
import os
import subprocess

import numpy as np
import pytest

import proteus.atmos_clim.agni as agni_mod
from tests.integration import test_slow_agni_band_count as T

pytestmark = [pytest.mark.slow, pytest.mark.timeout(20000)]


def test_probe(monkeypatch):
    names, bands = os.environ['PROBE_STATES'].split(','), os.environ['PROBE_BANDS'].split(',')
    keep, out = {}, []
    real_free, real_default = agni_mod.deallocate_atmos, T.AtmosClim

    def free(atmos):
        keep['p'] = [float(atmos.p[i]) for i in range(len(atmos.p))]
        keep['tmp'] = [float(atmos.tmp[i]) for i in range(len(atmos.tmp))]
        real_free(atmos)

    monkeypatch.setattr(agni_mod, 'deallocate_atmos', free)
    real_read = T.read_config_object

    def read(path):
        cfg = real_read(path)
        cfg.atmos_clim.continua = False
        return cfg

    monkeypatch.setattr(T, 'read_config_object', read)
    ref = subprocess.run(
        ['git', '-C', 'AGNI', 'rev-parse', 'HEAD'], capture_output=True, text=True
    ).stdout.strip()
    for rec in T.STORE['states']:
        if rec['name'] not in names:
            continue
        for nb in bands:

            def default():
                d = real_default()
                d.spectral_bands = nb
                return d

            monkeypatch.setattr(T, 'AtmosClim', default)
            r = T._resolve(rec)
            dT = np.abs(np.array(keep['tmp']) - np.array(rec['tmp']))
            row = dict(agni=ref, state=rec['name'], bands=nb, **r, stored_F_2048=rec['F_2048'])
            row |= dict(stored_dev=rec['dev'], dev=r['F_atm'] / rec['F_2048'] - 1, dT_max=float(dT.max()))
            row |= dict(P_dT_max=float(np.array(rec['p'])[dT.argmax()]))
            print('PROBE', json.dumps(row), flush=True)
            out.append(row | dict(p=list(keep['p']), tmp=list(keep['tmp'])))
            json.dump(out, open('probe.json', 'w'))
    assert len(out) == len(names) * len(bands)
