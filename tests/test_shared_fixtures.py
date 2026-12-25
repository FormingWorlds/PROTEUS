"""Tests of the fixtures in ``tests/conftest.py`` that restore the logger.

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

RUN_IN_A_TEST = """
import logging
import sys
from proteus.utils.logs import setup_logger

before, handlers = [], []

def state():
    logger = logging.getLogger('fwl')
    return logger.level, list(logger.handlers), sys.excepthook

def test_run(tmp_path):
    before.append(state())
    setup_logger(str(tmp_path / 'run.log'), level='INFO')
    handlers.extend(logging.getLogger('fwl').handlers)

def test_after_the_run():
    log_file = next(h for h in handlers if isinstance(h, logging.FileHandler))
    assert state() == before[0]
    assert log_file.stream is None
"""


def test_a_run_does_not_change_the_logger_of_later_tests(pytester):
    """A run in a test changes the ``fwl`` logger for this test only, and a run in a module
    fixture for the tests of its module only: then the level, the handlers and the exception
    hook are the old ones, and the log file is closed."""

    logger = logging.getLogger('fwl')
    logger.setLevel(logging.ERROR)
    logger.addHandler(logging.NullHandler())
    before = list(logger.handlers), sys.excepthook
    conftest = Path(__file__).with_name('conftest.py')
    pytester.makeconftest(conftest.read_text(encoding='utf-8'))
    pytester.makepyfile(
        test_module_fixture=RUN_IN_A_MODULE_FIXTURE, test_in_a_test=RUN_IN_A_TEST
    )
    pytester.runpytest_inprocess('-p', 'no:cacheprovider').assert_outcomes(passed=4)
    assert logger.level == logging.ERROR
    assert (logger.handlers, sys.excepthook) == before
