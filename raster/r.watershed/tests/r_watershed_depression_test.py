"""Tests of r.watershed with a map of real depressions"""

import os

import numpy as np
import pytest

import grass.script as gs
from grass.tools import Tools


@pytest.fixture
def pit_session(tmp_path):
    """Active session with a pit which has a NULL cell next to its lowest cell

    The elevation is a 9x9 cone-shaped pit with the lowest cell in the
    middle (row 5, column 5) and a NULL cell just west of it. The depression
    raster marks the lowest cell as a real depression.
    """
    project = tmp_path / "xy_test"
    gs.create_project(project)
    with (
        gs.setup.init(project, env=os.environ.copy()) as session,
        Tools(session=session) as tools,
    ):
        tools.g_region(s=0, n=9, w=0, e=9, res=1)
        tools.r_mapcalc(
            expression=(
                "elevation = if(row() == 5 && col() == 4, null(),"
                " abs(row() - 5) + abs(col() - 5))"
            )
        )
        tools.r_mapcalc(
            expression="depression = if(row() == 5 && col() == 5, 1, null())"
        )
        yield session


def compute_drainage(session, flags):
    """Return drainage direction as an array"""
    with Tools(session=session) as tools:
        return tools.r_watershed(
            elevation="elevation",
            depression="depression",
            drainage=np.array,
            flags=flags,
        )


@pytest.mark.parametrize("flags", ["", "m"], ids=["ram", "segmented"])
def test_depression_cell_next_to_null_cell(pit_session, flags):
    """Check drainage around a depression cell which has a NULL neighbor

    A cell next to a NULL cell drains off the map, which takes precedence
    over the cell being a depression. The segmented mode used to add such
    a cell to the search twice and ended with an error.
    """
    drainage = compute_drainage(pit_session, flags)
    # The depression cell drains west to the NULL cell, off the map.
    assert drainage[4, 4] == -4
    # Its eastern neighbor drains west to the depression cell.
    assert drainage[4, 5] == 4


def test_depression_segmented_same_as_ram(pit_session):
    """Check that both modes give the same drainage direction"""
    ram = compute_drainage(pit_session, flags="")
    segmented = compute_drainage(pit_session, flags="m")
    assert np.array_equal(ram, segmented, equal_nan=True)
