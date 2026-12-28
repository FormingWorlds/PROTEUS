"""Run the 2 planets of the heat-loss tutorial and the code blocks of its page."""

import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from helpers import PROTEUS_ROOT


@pytest.mark.slow
@pytest.mark.timeout(12000)
def test_tutorial(monkeypatch):
    monkeypatch.chdir(PROTEUS_ROOT)
    from proteus import Proteus
    from proteus.utils.data import download_sufficient_data

    page = (PROTEUS_ROOT / 'docs/Tutorials/surface_heat_loss_steps.md').read_text()
    blocks = re.findall(r'```python\n(.*?)\n```', page, re.S)
    (PROTEUS_ROOT / 'output').mkdir(exist_ok=True)
    first = 'input/tutorials/tutorial_heat_loss.toml'
    exec(blocks[0], {})
    planet = Proteus(config_path=PROTEUS_ROOT / first)
    planet.init_directories()
    download_sufficient_data(planet.config)
    jobs = [
        subprocess.Popen(
            [Path(sys.executable).with_name('proteus'), 'start', '--offline', '-c', c],
            stdout=open(f'{k}.log', 'w'),
            stderr=subprocess.STDOUT,
        )
        for k, c in (('follow', first), ('held', 'output/tutorial_heat_loss_held.toml'))
    ]
    codes = [j.wait() for j in jobs]
    for k in ('follow', 'held'):
        print(k, open(f'{k}.log').read()[-1500:])
    print('PROBE codes', codes)
    rows = [
        pd.read_csv(f'output/tutorial_heat_loss{n}/runtime_helpfile.csv', sep=r'\s+').assign(run=n)
        for n in ('', '_held')
    ]
    pd.concat(rows).to_csv('probe.json', index=False)
    space = {}
    print('PROBE BLOCKS')
    for b in blocks[1:]:
        exec(b, space)
        print('PROBE ---')
