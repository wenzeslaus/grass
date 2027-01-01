# SPDX-FileCopyrightText: 2027 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test values of 3D rasters created by r.to.rast3

The expected values are the arrays which were written as the 2D rasters.
"""

import os

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import ToolError, Tools

# The numbers of depths, rows, and columns differ, and the bottom is not zero.
SHAPE = (5, 8, 11)
REGION = {"n": 100, "s": 20, "e": 160, "w": 50, "t": 15, "b": -10}
RESOLUTION = {"res": 10, "res3": 10, "tbres": 5}
TYPES = ["cell", "fcell", "dcell"]


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session in a new XY project (scope: module)"""
    project = tmp_path_factory.mktemp("r_to_rast3") / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        yield session


@pytest.fixture
def tools(session):
    """Tools with the region of the 2D rasters"""
    tools = Tools(session=session, overwrite=True)
    tools.g_region(**REGION, **RESOLUTION)
    return tools


@pytest.fixture(scope="module")
def slices(session):
    """Arrays with nulls written as 2D rasters of each type (scope: module)

    The dictionary has one 3D array for each type with the lowest slice first.
    """
    tools = Tools(session=session)
    tools.g_region(**REGION, **RESOLUTION)
    rng = np.random.default_rng(1)
    values = rng.normal(0, 1e6, SHAPE)
    values[rng.random(SHAPE) < 0.1] = np.nan
    whole = np.round(values)
    # The largest integer is not exact as a float.
    whole[0, 0, 0] = 2**31 - 1
    arrays = {
        "cell": whole,
        "fcell": values.astype(np.float32).astype(np.float64),
        "dcell": values,
    }
    for name, array in arrays.items():
        for depth in range(SHAPE[0]):
            raster = garray.array(
                dtype=np.float32 if name == "fcell" else np.float64, env=session.env
            )
            raster[...] = array[depth]
            if name == "cell":
                assert raster.write("whole", overwrite=True) == 0
                tools.r_mapcalc(expression=f"cell_{depth} = int(whole)")
            else:
                assert raster.write(f"{name}_{depth}") == 0
    return arrays


def read_volume(name, session):
    """Read a 3D raster as an array of doubles with NaN for null"""
    return np.array(garray.array3d(name, null="nan", dtype=np.float64, env=session.env))


@pytest.mark.parametrize("tilesize", [1, 32])
@pytest.mark.parametrize("raster_type", TYPES)
def test_types(session, tools, slices, raster_type, tilesize):
    """Rasters become depths from the bottom to the top with any size of tiles"""
    tools.r_to_rast3(
        input=[f"{raster_type}_{depth}" for depth in range(SHAPE[0])],
        output="volume",
        tilesize=tilesize,
    )
    np.testing.assert_array_equal(read_volume("volume", session), slices[raster_type])
    info = tools.r3_info(map="volume", format="json")
    assert info["datatype"] == ("FCELL" if raster_type == "fcell" else "DCELL")
    if tilesize == 1:
        # There are 5 x 8 x 11 cells with 8 or 4 bytes, which is more than 1 KB.
        assert np.prod([info[f"tilenum{axis}"] for axis in "xyz"]) > 1


@pytest.mark.parametrize("count", [1, 3])
def test_last_raster_is_repeated(session, tools, slices, count):
    """Last raster fills the remaining depths up to the top"""
    tools.r_to_rast3(
        input=[f"dcell_{depth}" for depth in range(count)], output="volume"
    )
    used = np.minimum(np.arange(SHAPE[0]), count - 1)
    np.testing.assert_array_equal(read_volume("volume", session), slices["dcell"][used])


def test_shifted_region(session, tools, slices):
    """Cells outside of the rasters are null in a region partly outside of them"""
    tools.g_region(n=80, s=0, e=190, w=70)
    tools.r_to_rast3(
        input=[f"dcell_{depth}" for depth in range(SHAPE[0])], output="volume"
    )
    expected = np.full((5, 8, 12), np.nan)
    expected[:, :6, :9] = slices["dcell"][:, 2:, 2:]
    np.testing.assert_array_equal(read_volume("volume", session), expected)


def test_2d_resolution(session, tools, slices):
    """Output has the 3D resolution when the 2D resolution is different"""
    tools.g_region(res=2)
    tools.r_to_rast3(
        input=[f"dcell_{depth}" for depth in range(SHAPE[0])], output="volume"
    )
    np.testing.assert_array_equal(read_volume("volume", session), slices["dcell"])


def test_finer_region(session, tools, slices):
    """Each cell is divided in a region with a finer horizontal resolution"""
    tools.g_region(res=5, res3=5, tbres=5)
    tools.r_to_rast3(
        input=[f"dcell_{depth}" for depth in range(SHAPE[0])], output="volume"
    )
    np.testing.assert_array_equal(
        read_volume("volume", session),
        slices["dcell"].repeat(2, axis=1).repeat(2, axis=2),
    )


def test_different_types(tools, slices):
    """Rasters with different types are an error"""
    with pytest.raises(ToolError, match=r"same\s+type"):
        tools.r_to_rast3(input=["dcell_0", "fcell_1"], output="different_types")


@pytest.mark.parametrize("raster_type", TYPES)
def test_mask(session, tools, slices, raster_type):
    """Cells which are null in the 3D mask are null only with the flag"""
    masked_out = np.random.default_rng(3).random(SHAPE) < 0.4
    mask = garray.array3d(env=session.env)
    mask[...] = np.where(masked_out, np.nan, 1)
    assert mask.write("RASTER3D_MASK") == 0
    names = [f"{raster_type}_{depth}" for depth in range(SHAPE[0])]
    try:
        tools.r_to_rast3(input=names, output="all")
        tools.r_to_rast3(input=names, output="masked", flags="m")
    finally:
        tools.g_remove(type="raster_3d", name="RASTER3D_MASK", flags="f")
    values = slices[raster_type]
    np.testing.assert_array_equal(read_volume("all", session), values)
    np.testing.assert_array_equal(
        read_volume("masked", session), np.where(masked_out, np.nan, values)
    )
