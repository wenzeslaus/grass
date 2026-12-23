# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test values of the 2D rasters created by r3.to.rast"""

import os

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import Tools

SHAPE = (5, 11, 13)


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session in a new XY project (scope: module)"""
    project = tmp_path_factory.mktemp("r3_to_rast") / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        yield session


def write_array(name, array, session, dtype=np.float64):
    """Write an array with NaN for null and set the region to it"""
    depths, rows, cols = array.shape
    Tools(session=session).g_region(
        n=rows, s=0, e=cols, w=0, t=depths, b=0, res=1, res3=1
    )
    raster = garray.array3d(dtype=dtype, env=session.env)
    raster[...] = array
    assert raster.write(name, overwrite=True) == 0


@pytest.fixture(scope="module")
def volume(session):
    """Array with nulls written as a double and a float map (scope: module)"""
    rng = np.random.default_rng(1)
    array = rng.normal(0, 100, SHAPE)
    array[rng.random(SHAPE) < 0.2] = np.nan
    write_array("volume_double", array, session)
    write_array("volume_float", array, session, dtype=np.float32)
    return array


def read_slices(prefix, count, session):
    """Read 2D rasters with the prefix as one array from bottom to top"""
    return np.array(
        [
            garray.array(
                f"{prefix}_{number:05}", null="nan", dtype=np.float64, env=session.env
            )
            for number in range(1, count + 1)
        ]
    )


@pytest.mark.parametrize("map_type", ["float", "double"])
def test_slices(session, volume, map_type):
    """Each depth becomes one raster with the same values"""
    tools = Tools(session=session)
    tools.g_region(raster_3d="volume_double", res=1)
    tools.r3_to_rast(input=f"volume_{map_type}", output=map_type)
    dtype = np.float32 if map_type == "float" else np.float64
    np.testing.assert_array_equal(
        read_slices(map_type, SHAPE[0], session),
        volume.astype(dtype).astype(np.float64),
    )


def test_region(session, volume):
    """Slices have the extent of the region and nulls outside of the map"""
    tools = Tools(session=session)
    tools.g_region(n=9, s=-1, e=15, w=3, t=4, b=2, res=1, res3=1)
    tools.r3_to_rast(input="volume_double", output="region")
    padded = np.pad(volume, ((0, 0), (0, 1), (0, 2)), constant_values=np.nan)
    np.testing.assert_array_equal(
        read_slices("region", 2, session), padded[2:4, 2:, 3:]
    )
