# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test reading and writing of rows in r3.mapcalc in different regions"""

import os
from pathlib import Path

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import Tools

# The maps have several tiles in each direction. The last ones are not full.
SHAPE = (25, 60, 75)
MAP_REGION = {"n": 600, "s": 0, "e": 750, "w": 0, "t": 250, "b": 0, "res3": 10}

REGIONS = [
    pytest.param({}, id="same"),
    pytest.param(
        {"n": 540, "s": 30, "w": 20, "e": 700, "b": 40, "t": 200}, id="subset"
    ),
    pytest.param(
        {"n": 700, "s": 100, "w": 50, "e": 800, "b": 30, "t": 280}, id="shifted"
    ),
    pytest.param({"w": 5, "e": 755}, id="shifted_by_half_of_cell"),
    pytest.param({"n": 100, "s": 0, "e": 150, "t": 50, "res3": 5}, id="finer"),
    pytest.param({"res3": 30, "e": 720, "t": 240}, id="coarser"),
]


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session in a new XY project (scope: module)"""
    project = tmp_path_factory.mktemp("r3_mapcalc_region") / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        yield session


@pytest.fixture(scope="module")
def volume(session):
    """Values with nulls in the maps called float and double (scope: module)"""
    rng = np.random.default_rng(1)
    values = rng.normal(0, 100, SHAPE)
    values[rng.random(SHAPE) < 0.05] = np.nan
    Tools(session=session).g_region(**MAP_REGION)
    for name, dtype in (("float", np.float32), ("double", np.float64)):
        raster = garray.array3d(dtype=dtype, env=session.env)
        raster[...] = values
        assert raster.write(name) == 0
    return values


def take_cells(values, axis, indices):
    """Get cells along the axis with NaN for indices outside of the array"""
    padding = [(0, 0)] * values.ndim
    padding[axis] = (1, 1)
    padded = np.pad(values, padding, constant_values=np.nan)
    return np.take(padded, np.clip(indices + 1, 0, values.shape[axis] + 1), axis=axis)


def resample(values, region):
    """Get the nearest cells of the map for the centers of the cells of the region"""
    size = MAP_REGION["res3"]
    depths = region["b"] + (np.arange(region["depths"]) + 0.5) * region["tbres"]
    rows = region["n"] - (np.arange(region["rows3"]) + 0.5) * region["nsres3"]
    cols = region["w"] + (np.arange(region["cols3"]) + 0.5) * region["ewres3"]
    values = take_cells(values, 0, np.floor(depths / size).astype(int))
    values = take_cells(
        values, 1, np.floor((MAP_REGION["n"] - rows) / size).astype(int)
    )
    return take_cells(values, 2, np.floor(cols / size).astype(int))


def read(name, session):
    """Read a 3D raster map as double with NaN for nulls"""
    return garray.array3d(name, null="nan", dtype=np.float64, env=session.env)


@pytest.mark.parametrize("changes", REGIONS)
@pytest.mark.parametrize(
    ("map_type", "dtype"), [("float", np.float32), ("double", np.float64)]
)
def test_region(session, volume, changes, map_type, dtype):
    """Values come from the nearest cells and neighbors are in the region"""
    tools = Tools(session=session, overwrite=True)
    tools.g_region(**(MAP_REGION | changes))
    region = gs.region(region3d=True, env=session.env)
    expected = resample(volume.astype(dtype), region)

    tools.r3_mapcalc(expression=f"copy = {map_type}")
    np.testing.assert_array_equal(read("copy", session), expected)

    # The order in the modifier is row, column, and depth.
    tools.r3_mapcalc(expression=f"neighbor = {map_type}[1,-1,1]")
    for axis, offset in ((0, 1), (1, 1), (2, -1)):
        expected = take_cells(expected, axis, np.arange(expected.shape[axis]) + offset)
    np.testing.assert_array_equal(read("neighbor", session), expected)


def test_integer(session, volume):
    """Integer output has the integer part of the values and nulls"""
    tools = Tools(session=session, overwrite=True)
    tools.g_region(**MAP_REGION)
    tools.r3_mapcalc(expression="integer = int(double)")
    np.testing.assert_array_equal(read("integer", session), np.trunc(volume))


def test_category_values(session, volume):
    """Integer input of the @ operator is replaced by its numeric label"""
    tools = Tools(session=session, overwrite=True)
    tools.g_region(**MAP_REGION)
    env = gs.gisenv(env=session.env)
    maps = Path(env["GISDBASE"], env["LOCATION_NAME"], env["MAPSET"], "grid3")
    tools.r3_mapcalc(expression="class = if(double > 0, 0, null())")
    (maps / "class" / "cats").write_text(
        "# 1 categories\n\n\n0.00 0.00 0.00 0.00\n0:0.5\n", encoding="utf-8"
    )
    tools.r3_mapcalc(expression="label = @class")
    expected = np.where(volume > 0, 0.5, np.nan)
    np.testing.assert_array_equal(read("label", session), expected)
