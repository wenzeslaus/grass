# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test that the 3D raster mask is applied at the right place in any region

The mask is applied to tiles when they are read. It is written directly as a map
instead of using r3.mask, so that only the library is tested.
"""

import os

import numpy as np
import pytest

import grass.script as gs
from grass.tools import Tools

# Map with 6 depths, 8 rows, and 10 columns, and cubes of size 10 as cells
REGION = {"n": 80, "s": 0, "e": 100, "w": 0, "t": 60, "b": 0, "res": 10, "res3": 10}
SHAPE = (6, 8, 10)


@pytest.fixture(scope="module")
def tools(tmp_path_factory):
    """Tools in a new XY project with a map and a mask (scope: module)"""
    project = tmp_path_factory.mktemp("raster3d_mask") / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        tools = Tools(session=session)
        tools.g_region(**REGION)
        tools.r3_mapcalc(expression="volume = 10000 * depth() + 100 * row() + col()")
        tools.r3_mapcalc(
            expression="RASTER3D_MASK = "
            "if((col() + 3 * row() + 5 * depth()) % 7 < 3, null(), 0)"
        )
        yield tools


@pytest.fixture(scope="module")
def masked():
    """Array with values of the map which are not masked out and NaN elsewhere"""
    depth, row, col = np.indices(SHAPE) + 1
    values = 10000.0 * depth + 100 * row + col
    values[(col + 3 * row + 5 * depth) % 7 < 3] = np.nan
    return values


def read(tools, shape):
    """Read the map with the mask in the current region"""
    text = tools.r3_out_ascii(input="volume", null_value="nan", flags="hm").stdout
    return np.array(text.split(), dtype=np.float64).reshape(shape)


def test_region_of_map(tools, masked):
    """Cells which are null in the mask are null in the region of the map"""
    tools.g_region(**REGION)
    np.testing.assert_array_equal(read(tools, SHAPE), masked)


def test_smaller_region(tools, masked):
    """Mask is applied at the same place in a region smaller than the map"""
    tools.g_region(**{**REGION, "n": 70, "s": 20, "e": 80, "w": 30, "t": 50, "b": 10})
    np.testing.assert_array_equal(read(tools, (4, 5, 5)), masked[1:5, 1:6, 3:8])


def test_shifted_region(tools, masked):
    """Mask is applied at the same place in a region partly outside of the map"""
    tools.g_region(**{**REGION, "n": 60, "s": -20, "e": 150, "w": 50, "t": 80, "b": 20})
    expected = np.full(SHAPE, np.nan)
    expected[:4, :6, :5] = masked[2:, 2:, 5:]
    np.testing.assert_array_equal(read(tools, SHAPE), expected)


def test_finer_region(tools, masked):
    """Mask is applied at the same place in a region with a finer resolution"""
    tools.g_region(**{**REGION, "res": 5, "res3": 5})
    expected = masked.repeat(2, axis=0).repeat(2, axis=1).repeat(2, axis=2)
    np.testing.assert_array_equal(read(tools, (12, 16, 20)), expected)
