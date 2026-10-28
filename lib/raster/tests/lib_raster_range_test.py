"""Tests of the range and statistics stored when writing raster rows"""

import json
from pathlib import Path

import numpy as np
import pytest

from grass.tools import Tools

ROWS = 3
COLS = 9

# Row 1 has only nulls and row 2 starts with nulls, so the range starts
# with a value in the middle of a row. Values are negative and positive.
EXPRESSIONS = {
    "CELL": "if(row() == 1 || (row() == 2 && col() < 4), null(), "
    "row() * col() * 3 - 25)",
    "FCELL": "if(row() == 1 || (row() == 2 && col() < 4), null(), "
    "float(row() * col() * 0.75 - 6.5))",
    "DCELL": "if(row() == 1 || (row() == 2 && col() < 4), null(), "
    "double(row() * col() * 1.25 - 11.1))",
}
DTYPES = {"CELL": np.int32, "FCELL": np.float32, "DCELL": np.float64}


def expected_values(map_type):
    """Non-null values of the map of EXPRESSIONS in row-major order"""
    row, col = np.mgrid[1 : ROWS + 1, 1 : COLS + 1]
    if map_type == "CELL":
        values = row * col * 3 - 25
    elif map_type == "FCELL":
        values = (row * col * 0.75 - 6.5).astype(np.float32)
    else:
        values = row * col * 1.25 - 11.1
    valid = (row > 2) | ((row == 2) & (col >= 4))
    return values[valid].astype(np.float64)


def assert_files_stored(tools, name, map_type):
    """The range and statistics files exist, so r.info does not compute them"""
    misc = Path(
        tools.g_findfile(element="cell_misc", file=name).keyval["file"].strip("'")
    )
    assert (misc / ("range" if map_type == "CELL" else "f_range")).is_file()
    assert (misc / "stats").is_file()


@pytest.mark.parametrize("map_type", ["CELL", "FCELL", "DCELL"])
def test_range_and_stats(session, map_type):
    """Range and statistics written with the map match its values"""
    tools = Tools(session=session)
    tools.g_region(n=ROWS, s=0, w=0, e=COLS, res=1)
    tools.r_mapcalc(expression=f"values = {EXPRESSIONS[map_type]}")
    expected = expected_values(map_type)
    assert_files_stored(tools, "values", map_type)

    info = tools.r_info(map="values", flags="gr").keyval
    assert info["min"] == pytest.approx(expected.min(), rel=1e-6)
    assert info["max"] == pytest.approx(expected.max(), rel=1e-6)

    stats = json.loads(tools.r_info(map="values", flags="s", format="json").text)
    assert stats["n"] == expected.size
    assert stats["sum"] == pytest.approx(expected.sum())
    assert stats["mean"] == pytest.approx(expected.mean())
    assert stats["stddev"] == pytest.approx(expected.std())
