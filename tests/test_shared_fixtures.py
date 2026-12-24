"""Tests of the fixtures in ``tests/conftest.py`` that every test uses.

See ``docs/How-to/testing.md``.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

pytest_plugins = ['pytester']

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

RUN_IN_A_MODULE_FIXTURE = """
import logging
import pytest
from proteus.utils.logs import setup_logger

@pytest.fixture(scope='module')
def run(tmp_path_factory):
    setup_logger(str(tmp_path_factory.mktemp('run') / 'run.log'), level='INFO')

@pytest.mark.parametrize('number', [1, 2])
def test_run(run, number):
    logger = logging.getLogger('fwl')
    assert logger.level == logging.INFO
    assert len(logger.handlers) == 2
"""


def test_a_run_in_a_module_fixture_does_not_change_the_logger_of_later_modules(pytester):
    """A module-scoped fixture that starts a run sets the ``fwl`` logger for all tests of its
    module; after the module the level, the handlers and the exception hook are the old ones."""

    def state():
        logger = logging.getLogger('fwl')
        return logger.level, list(logger.handlers), sys.excepthook

    logging.getLogger('fwl').setLevel(logging.ERROR)
    before = state()
    conftest = Path(__file__).with_name('conftest.py')
    pytester.makeconftest(conftest.read_text(encoding='utf-8'))
    pytester.makepyfile(RUN_IN_A_MODULE_FIXTURE)
    pytester.runpytest_inprocess('-p', 'no:cacheprovider').assert_outcomes(passed=2)
    assert logging.getLogger('fwl').level == logging.ERROR
    assert state() == before
