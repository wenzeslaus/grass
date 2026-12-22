"""Tests of r.watershed with a map of real depressions"""

import os

import numpy as np
import pytest

import grass.script as gs
from grass.tools import Tools

# Row and column of the lowest cell of the pit as array indices
PIT = (4, 4)

# Row and column steps for the drainage directions 1 to 8, which go
# counterclockwise from northeast.
STEPS = {
    1: (-1, 1),
    2: (-1, 0),
    3: (-1, -1),
    4: (0, -1),
    5: (1, -1),
    6: (1, 0),
    7: (1, 1),
    8: (0, 1),
}


@pytest.fixture
def pit_session(tmp_path):
    """Active session with a pit and its lowest cell marked as a depression

    The elevation is a 9x9 cone-shaped pit with the lowest cell in the
    middle (row 5, column 5). A second elevation raster has additionally
    a NULL cell just west of the lowest cell.
    """
    project = tmp_path / "xy_test"
    gs.create_project(project)
    with (
        gs.setup.init(project, env=os.environ.copy()) as session,
        Tools(session=session) as tools,
    ):
        tools.g_region(s=0, n=9, w=0, e=9, res=1)
        tools.r_mapcalc(expression="elevation = abs(row() - 5) + abs(col() - 5)")
        tools.r_mapcalc(
            expression=(
                "elevation_with_null = if(row() == 5 && col() == 4, null(), elevation)"
            )
        )
        tools.r_mapcalc(
            expression="depression = if(row() == 5 && col() == 5, 1, null())"
        )
        yield session


def compute_drainage(session, elevation, flags, depression="depression"):
    """Return drainage direction as an array"""
    with Tools(session=session) as tools:
        return tools.r_watershed(
            elevation=elevation,
            depression=depression,
            drainage=np.array,
            flags=flags,
        )


def flow_end(drainage, row, col):
    """Follow the drainage directions from a cell and return the last cell"""
    for _ in range(drainage.size):
        direction = drainage[row, col]
        if direction <= 0:
            return row, col
        row_step, col_step = STEPS[int(direction)]
        row += row_step
        col += col_step
    msg = "Drainage directions form a loop"
    raise AssertionError(msg)


@pytest.mark.parametrize("flags", ["", "m"], ids=["ram", "segmented"])
def test_all_flow_ends_in_depression(pit_session, flags):
    """Check that a real depression is a sink which all cells drain to"""
    drainage = compute_drainage(pit_session, "elevation", flags)
    assert drainage[PIT] == 0
    rows, cols = drainage.shape
    for row in range(rows):
        for col in range(cols):
            assert flow_end(drainage, row, col) == PIT


def test_pit_drains_out_without_depression_map(pit_session):
    """Check that the same pit is not a sink without the depression map"""
    drainage = compute_drainage(pit_session, "elevation", flags="", depression=None)
    assert drainage[PIT] > 0


@pytest.mark.parametrize("flags", ["", "m"], ids=["ram", "segmented"])
def test_depression_cell_next_to_null_cell(pit_session, flags):
    """Check drainage around a depression cell which has a NULL neighbor

    A cell next to a NULL cell drains off the map, which takes precedence
    over the cell being a depression. The segmented mode used to add such
    a cell to the search twice and ended with an error.
    """
    drainage = compute_drainage(pit_session, "elevation_with_null", flags)
    # The depression cell drains west to the NULL cell, off the map.
    assert drainage[PIT] == -4
    # Its eastern neighbor drains west to the depression cell.
    assert drainage[4, 5] == 4


@pytest.mark.parametrize("elevation", ["elevation", "elevation_with_null"])
def test_segmented_same_as_ram(pit_session, elevation):
    """Check that both modes give the same drainage direction"""
    ram = compute_drainage(pit_session, elevation, flags="")
    segmented = compute_drainage(pit_session, elevation, flags="m")
    assert np.array_equal(ram, segmented, equal_nan=True)
