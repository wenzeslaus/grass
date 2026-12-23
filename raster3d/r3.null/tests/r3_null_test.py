# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test r3.null against the same changes done in NumPy"""

import os

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import Tools

SHAPE = (7, 11, 13)


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session in a new XY project (scope: module)"""
    project = tmp_path_factory.mktemp("r3_null") / "xy_test"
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


def read_array(name, session):
    """Read a 3D raster as an array of doubles with NaN for null"""
    return np.array(garray.array3d(name, null="nan", dtype=np.float64, env=session.env))


@pytest.fixture
def volume(session):
    """Array of whole numbers from -20 to 20 and nulls written as volume"""
    rng = np.random.default_rng(5)
    array = rng.integers(-20, 21, SHAPE).astype(np.float64)
    array[rng.random(SHAPE) < 0.2] = np.nan
    write_array("volume", array, session)
    return array


@pytest.mark.parametrize(
    ("setnull", "limits"),
    [
        ("3", [(3, 3)]),
        ("-3", [(-3, -3)]),
        ("3,5,-7", [(3, 3), (5, 5), (-7, -7)]),
        ("2-6", [(2, 6)]),
        ("6-2", [(2, 6)]),
        ("-6--2", [(-6, -2)]),
        ("-4-4,10-12,15", [(-4, 4), (10, 12), (15, 15)]),
        ("10-inf", [(10, np.inf)]),
        ("100", []),
    ],
)
def test_setnull(session, volume, setnull, limits):
    """Values in the list and in closed intervals become null"""
    expected = volume.copy()
    for low, high in limits:
        expected[(volume >= low) & (volume <= high)] = np.nan
    Tools(session=session).r3_null(map="volume", setnull=setnull)
    np.testing.assert_array_equal(read_array("volume", session), expected)


@pytest.mark.parametrize("value", [0, -10.5, 1e10])
def test_null(session, volume, value):
    """Nulls are replaced by the value"""
    Tools(session=session).r3_null(map="volume", null=value)
    np.testing.assert_array_equal(
        read_array("volume", session), np.where(np.isnan(volume), value, volume)
    )


def test_setnull_and_null(session, volume):
    """Values which become null are not replaced by the value for nulls"""
    Tools(session=session).r3_null(map="volume", setnull="1-5", null=3)
    expected = np.where(np.isnan(volume), 3, volume)
    expected[(volume >= 1) & (volume <= 5)] = np.nan
    np.testing.assert_array_equal(read_array("volume", session), expected)


def test_no_change(session, volume):
    """Map stays the same without values to change"""
    Tools(session=session).r3_null(map="volume")
    np.testing.assert_array_equal(read_array("volume", session), volume)


def test_float_map(session, volume):
    """Float map stays a float map with the same tiles"""
    values = volume.astype(np.float32) / 7
    write_array("volume_float", values, session, dtype=np.float32)
    tools = Tools(session=session, overwrite=True)
    tools.r3_retile(input="volume_float", output="tiled", tiledimension="5x4x3")
    tools.r3_null(map="tiled", setnull="-1-1", null=0.5)
    expected = np.where(np.isnan(values), 0.5, values.astype(np.float64))
    expected[(values >= -1) & (values <= 1)] = np.nan
    np.testing.assert_array_equal(read_array("tiled", session), expected)
    info = tools.r3_info(map="tiled", flags="g").keyval
    assert info["datatype"].strip('"') == "FCELL"
    assert (info["tiledimx"], info["tiledimy"], info["tiledimz"]) == (5, 4, 3)


def test_whole_map_is_changed(session, volume):
    """Changes are not limited to the current region"""
    tools = Tools(session=session)
    tools.g_region(n=5, s=2, e=9, w=4, t=3, b=1, res=1, res3=1)
    tools.r3_null(map="volume", null=99)
    tools.g_region(raster_3d="volume")
    np.testing.assert_array_equal(
        read_array("volume", session), np.where(np.isnan(volume), 99, volume)
    )


def test_small_cache(session, volume):
    """Result does not depend on the size of the tile cache"""
    env = {**session.env, "RASTER3D_MAX_CACHE_SIZE": "1"}
    tools = Tools(env=env, overwrite=True)
    tools.r3_retile(input="volume", output="tiled", tiledimension="5x4x3")
    tools.r3_null(map="tiled", null=99)
    np.testing.assert_array_equal(
        read_array("tiled", session), np.where(np.isnan(volume), 99, volume)
    )
