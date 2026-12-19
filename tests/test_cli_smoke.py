"""The NPROC default of proteus.cli caps the jaxlib CPU thread pool in a new process.

jaxlib names its XLA CPU pool threads tf_XLAEigen and starts NPROC of them, or one per
visible core when NPROC is unset. The tests read the thread names from /proc (Linux).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import proteus

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.timeout(120),
    pytest.mark.skipif(not Path('/proc/self/task').is_dir(), reason='needs /proc thread names'),
]

_SRC = str(Path(proteus.__file__).resolve().parents[1])

_COUNT_POOL = """
import os, sys
if sys.argv[1] == 'cli':
    import proteus.cli
import jax.numpy as jnp
x = jnp.ones((64, 64))
(x @ x).block_until_ready()
names = [open(f'/proc/self/task/{t}/comm').read().strip() for t in os.listdir('/proc/self/task')]
print(os.environ.get('NPROC'), names.count('tf_XLAEigen'))
"""


def _pool(importer, nproc):
    """Return NPROC and the number of XLA CPU pool threads after one JAX computation."""
    env = {k: v for k, v in os.environ.items() if k != 'NPROC'}
    if nproc is not None:
        env['NPROC'] = nproc
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (_SRC, env.get('PYTHONPATH'))))
    res = subprocess.run(
        [sys.executable, '-c', _COUNT_POOL, importer],
        env=env,
        capture_output=True,
        text=True,
        timeout=100,
    )
    assert res.returncode == 0, res.stderr[-2000:]
    seen, workers = res.stdout.split()[-2:]
    return seen, int(workers)


def test_jaxlib_sizes_its_cpu_pool_from_nproc():
    """jaxlib starts NPROC pool threads, and one per visible core without NPROC; a jaxlib
    that stops reading NPROC fails here, and the PROTEUS default no longer caps the pool."""
    assert _pool('jax', '1') == ('1', 1)
    assert _pool('jax', '2') == ('2', 2)
    assert _pool('jax', None) == ('None', len(os.sched_getaffinity(0)))


def test_cli_import_gives_one_pool_thread_without_nproc():
    """With NPROC unset, importing proteus.cli sets NPROC=1 before the first JAX computation
    creates the CPU pool, so the pool has one thread."""
    seen, workers = _pool('cli', None)
    assert seen == '1'
    assert workers == 1


def test_cli_import_keeps_a_user_nproc():
    """A user NPROC survives the proteus.cli import and sizes the pool."""
    seen, workers = _pool('cli', '2')
    assert seen == '2'
    assert workers == 2
