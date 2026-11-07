# Author: Vaclav Petras
# Copyright (C) 2026 by the GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Tests of the range and statistics stored when writing raster rows"""

import json
import subprocess
import sys

import numpy as np
import pytest

from grass.tools import Tools

ROWS = 3
COLS = 9

NULLS = "row() == 1 || (row() == 2 && col() < 4)"
TYPES = {
    "CELL": ("int", np.int32),
    "FCELL": ("float", np.float32),
    "DCELL": ("double", np.float64),
}


# Prints what reading the stored range and statistics of a map returns.
READ_SCRIPT = """
import ctypes
import json
import sys

from grass.lib.gis import G_gisinit, G_mapset
from grass.lib.raster import (
    FPRange,
    R_stats,
    Range,
    Rast_read_fp_range,
    Rast_read_range,
    Rast_read_rstats,
)

G_gisinit("lib_raster_range_test")
name, map_type = sys.argv[1].encode(), sys.argv[2]
if map_type == "CELL":
    range_status = Rast_read_range(name, G_mapset(), ctypes.byref(Range()))
else:
    range_status = Rast_read_fp_range(name, G_mapset(), ctypes.byref(FPRange()))
stats_status = Rast_read_rstats(name, G_mapset(), ctypes.byref(R_stats()))
print(json.dumps([range_status, stats_status]))
"""


def assert_stored(session, name, map_type, status):
    """The range and statistics are stored, so r.info does not compute them

    The library returns -1 when the range or statistics file is missing,
    1 when it holds values and 2 when the map has only nulls.
    """
    result = subprocess.run(
        [sys.executable, "-c", READ_SCRIPT, name, map_type],
        env=session.env,
        stdout=subprocess.PIPE,
        check=True,
    )
    assert json.loads(result.stdout) == [status, status]


# Row 1 has only nulls and row 2 starts with nulls, so the range starts
# with a value in the middle of a row. That first value is the maximum
# (sign 1) or the minimum (sign -1). All values have the same sign, so
# a minimum or maximum which wrongly starts at 0 would show.
@pytest.mark.parametrize("sign", [1, -1], ids=["positive", "negative"])
@pytest.mark.parametrize("map_type", TYPES)
def test_range_and_stats(session, map_type, sign):
    """Range and statistics written with the map match its values"""
    func, dtype = TYPES[map_type]
    tools = Tools(session=session)
    tools.g_region(n=ROWS, s=0, w=0, e=COLS, res=1)
    tools.r_mapcalc(
        expression=f"values = if({NULLS}, null(), "
        f"{func}({sign} * (100.25 - 10 * row() - col())))"
    )
    row, col = np.mgrid[1 : ROWS + 1, 1 : COLS + 1]
    values = (sign * (100.25 - 10 * row - col)).astype(dtype)
    expected = values[(row > 2) | ((row == 2) & (col >= 4))].astype(np.float64)
    assert_stored(session, "values", map_type, 1)

    info = tools.r_info(map="values", flags="gr").keyval
    assert info["min"] == pytest.approx(expected.min(), rel=1e-6)
    assert info["max"] == pytest.approx(expected.max(), rel=1e-6)

    stats = json.loads(tools.r_info(map="values", flags="s", format="json").text)
    assert stats["n"] == expected.size
    assert stats["sum"] == pytest.approx(expected.sum())
    assert stats["mean"] == pytest.approx(expected.mean())
    assert stats["stddev"] == pytest.approx(expected.std())


@pytest.mark.parametrize("map_type", TYPES)
def test_all_null(session, map_type):
    """A map with only nulls has no range and no values in its statistics"""
    func = TYPES[map_type][0]
    tools = Tools(session=session)
    tools.g_region(n=ROWS, s=0, w=0, e=COLS, res=1)
    tools.r_mapcalc(expression=f"values = {func}(null())")
    assert_stored(session, "values", map_type, 2)

    info = tools.r_info(map="values", flags="gr").keyval
    assert info["min"] == "NULL"
    assert info["max"] == "NULL"

    stats = json.loads(tools.r_info(map="values", flags="s", format="json").text)
    assert stats["n"] == 0
    assert stats["sum"] is None
