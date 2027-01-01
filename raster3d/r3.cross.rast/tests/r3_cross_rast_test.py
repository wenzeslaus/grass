# SPDX-FileCopyrightText: 2027 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test values of cross sections created by r3.cross.rast

The expected values are taken from the array which was written as the 3D raster
by computing the depth of each elevation in NumPy.
"""

import os

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import Tools

# The numbers of depths, rows, and columns differ, and the bottom is not zero.
SHAPE = (6, 8, 10)
REGION = {"n": 100, "s": 20, "e": 150, "w": 50, "t": 20, "b": -10}
RESOLUTION = {"res": 10, "res3": 10, "tbres": 5}


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session in a new XY project (scope: module)"""
    project = tmp_path_factory.mktemp("r3_cross_rast") / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        yield session


@pytest.fixture
def tools(session):
    """Tools with the region of the 3D raster"""
    tools = Tools(session=session, overwrite=True)
    tools.g_region(**REGION, **RESOLUTION)
    return tools


@pytest.fixture(scope="module")
def volume(session):
    """Array with nulls written as 3D rasters of both types (scope: module)

    The 3D rasters consist of several tiles.
    """
    rng = np.random.default_rng(1)
    array = rng.normal(0, 100, SHAPE)
    array[rng.random(SHAPE) < 0.1] = np.nan
    tools = Tools(session=session)
    tools.g_region(**REGION, **RESOLUTION)
    for name, dtype in (("float", np.float32), ("double", np.float64)):
        raster = garray.array3d(dtype=dtype, env=session.env)
        raster[...] = array
        assert raster.write(f"{name}_one_tile") == 0
        tools.r3_retile(
            input=f"{name}_one_tile", output=f"volume_{name}", tiledimension="4x3x2"
        )
    return array


@pytest.fixture(scope="module")
def elevation(session):
    """Array of elevations written as a 2D raster of each type (scope: module)

    Some elevations are below and above the 3D raster and some are null.
    """
    tools = Tools(session=session)
    tools.g_region(**REGION, **RESOLUTION)
    rng = np.random.default_rng(2)
    array = rng.integers(-28, 48, SHAPE[1:]) / 2
    array[rng.random(SHAPE[1:]) < 0.1] = np.nan
    # The bottom, two boundaries of depths, and the top, which is outside of the
    # highest depth and gives null in the current behavior
    array[0, :4] = [-10, -5, 15, 20]
    for name, dtype in (("fcell", np.float32), ("dcell", np.float64)):
        raster = garray.array(dtype=dtype, env=session.env)
        raster[...] = array
        assert raster.write(f"elevation_{name}") == 0
    tools.r_mapcalc(expression="elevation_cell = int(elevation_dcell)")
    return array


def cross_section(volume, elevation):
    """Get the value at each elevation, and NaN for null and outside elevations"""
    result = np.full(elevation.shape, np.nan)
    for row, col in np.ndindex(elevation.shape):
        if np.isnan(elevation[row, col]):
            continue
        # A boundary between two depths belongs to the upper one.
        depth = int((elevation[row, col] - REGION["b"]) // RESOLUTION["tbres"])
        if 0 <= depth < len(volume):
            result[row, col] = volume[depth, row, col]
    return result


def read_raster(name, session):
    """Read a 2D raster as an array of doubles with NaN for null"""
    return np.array(garray.array(name, null="nan", dtype=np.float64, env=session.env))


@pytest.mark.parametrize("elevation_type", ["cell", "fcell", "dcell"])
@pytest.mark.parametrize(
    ("volume_type", "dtype"), [("float", np.float32), ("double", np.float64)]
)
def test_types(session, tools, volume, elevation, volume_type, dtype, elevation_type):
    """Values come from the depth of the elevation and keep the type"""
    if elevation_type == "cell":
        elevation = np.trunc(elevation)
    tools.r3_cross_rast(
        input=f"volume_{volume_type}",
        elevation=f"elevation_{elevation_type}",
        output="section",
    )
    np.testing.assert_array_equal(
        read_raster("section", session),
        cross_section(volume.astype(dtype).astype(np.float64), elevation),
    )
    datatype = tools.r_info(map="section", format="json")["datatype"]
    assert datatype == ("FCELL" if dtype == np.float32 else "DCELL")


def test_shifted_region(session, tools, volume, elevation):
    """Cells outside of the maps are null in a region partly outside of them"""
    tools.g_region(n=80, s=0, e=180, w=70)
    tools.r3_cross_rast(
        input="volume_double", elevation="elevation_dcell", output="section"
    )
    expected = np.full((8, 11), np.nan)
    expected[:6, :8] = cross_section(volume, elevation)[2:, 2:]
    np.testing.assert_array_equal(read_raster("section", session), expected)


def test_finer_region(session, tools, volume, elevation):
    """Each cell is divided in a region with a finer horizontal resolution"""
    tools.g_region(res=5, res3=5, tbres=5)
    tools.r3_cross_rast(
        input="volume_double", elevation="elevation_dcell", output="section"
    )
    expected = cross_section(volume, elevation).repeat(2, axis=0).repeat(2, axis=1)
    np.testing.assert_array_equal(read_raster("section", session), expected)


def test_vertical_region(session, tools, volume, elevation):
    """Elevations are compared with the extent of the 3D raster, not of the region"""
    tools.g_region(b=0, t=10, tbres=2)
    tools.r3_cross_rast(
        input="volume_double", elevation="elevation_dcell", output="section"
    )
    np.testing.assert_array_equal(
        read_raster("section", session), cross_section(volume, elevation)
    )


def test_2d_resolution(session, tools, volume, elevation):
    """Output has the 3D resolution when the 2D resolution is different"""
    tools.g_region(res=2)
    tools.r3_cross_rast(
        input="volume_double", elevation="elevation_dcell", output="section"
    )
    info = tools.r_info(map="section", format="json")
    assert (info["rows"], info["cols"]) == SHAPE[1:]
    tools.g_region(raster="section")
    np.testing.assert_array_equal(
        read_raster("section", session), cross_section(volume, elevation)
    )


@pytest.mark.parametrize("flags", ["", "m"])
def test_mask(session, tools, volume, elevation, flags):
    """Cells which are null in the 3D mask are null only with the flag"""
    rng = np.random.default_rng(3)
    masked_out = rng.random(SHAPE) < 0.4
    # The mask is written without r3.mask, so that only reading is tested.
    mask = garray.array3d(env=session.env)
    mask[...] = np.where(masked_out, np.nan, 1)
    assert mask.write("RASTER3D_MASK") == 0
    try:
        tools.r3_cross_rast(
            input="volume_double",
            elevation="elevation_dcell",
            output="section",
            flags=flags,
        )
    finally:
        tools.g_remove(type="raster_3d", name="RASTER3D_MASK", flags="f")
    expected = np.where(masked_out, np.nan, volume) if flags else volume
    np.testing.assert_array_equal(
        read_raster("section", session), cross_section(expected, elevation)
    )
