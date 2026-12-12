"""Archived trace-oxygen cases for the escape, outgas and integration tests.

Each case under ``tests/data/escape/o_trace_case*`` holds the config and the last
helpfile row of an atmodeller run under ``planet.fO2_source = 'from_O_budget'``:
``o_trace_case32`` is the 1 Earth-mass run, ``o_trace_case106`` the 10 Earth-mass run.
"""

from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).parents[1] / 'data' / 'escape'

# Capped escape loss [kg] and length [yr] of the case 32 step, as the run logged them.
CASE32_ESC_STEP_KG = 4.337e17
CASE32_DT_YR = 0.169


def o_trace_case(name: str = 'o_trace_case32'):
    """Config and last helpfile row of an archived trace-oxygen case."""
    from proteus.config import read_config_object

    config = read_config_object(DATA / name / 'config.toml')
    return config, json.loads((DATA / name / 'row.json').read_text())
