# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test reading of 3D raster maps in regions which differ from the map"""

import os

import numpy as np
import pytest

import grass.script as gs
from grass.tools import Tools

DEPTHS, ROWS, COLS = 5, 7, 6


@pytest.fixture
def tools(tmp_path):
    """Tools in an XY project with the 3D region set (scope: function)"""
    project = tmp_path / "xy_test"
    gs.create_project(project)
    with (
        gs.setup.init(project, env=os.environ.copy()) as session,
        Tools(session=session) as tools,
    ):
        tools.g_region(n=ROWS, s=0, e=COLS, w=0, t=DEPTHS, b=0, res=1, res3=1)
        yield tools


def test_change_window_of_open_map(tools):
    """Window of an open map and its resampling function can be changed

    No tool sets a resampling function, so this is tested in C.
    """
    tools.run("test.raster3d.lib", unit="window")


@pytest.mark.parametrize("map_type", ["float", "double"])
def test_region_with_more_depths(tools, tmp_path, map_type):
    """Each cell is read twice when only the number of depths is different"""
    tools.r3_mapcalc(
        expression=f"volume = {map_type}(col() + 10 * row() + 100 * depth())"
    )
    tools.g_region(tbres=0.5)
    filename = tmp_path / "volume.bin"
    tools.r3_out_bin(input="volume", output=filename, bytes=8)

    depth, row, col = np.indices((DEPTHS, ROWS, COLS)) + 1
    expected = np.repeat(col + 10 * row + 100 * depth, 2, axis=0)
    values = np.fromfile(filename, dtype=np.float64)
    np.testing.assert_array_equal(values.reshape(expected.shape), expected)
