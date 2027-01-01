# SPDX-FileCopyrightText: 2027 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test options of r3.to.rast which change types, values, or the region

The expected values are computed in NumPy from the array which was written as
the 3D raster.
"""

import os
from pathlib import Path

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import Tools

# The numbers of depths, rows, and columns differ, and the bottom is not zero.
SHAPE = (4, 7, 9)
REGION = {"n": 90, "s": 20, "e": 140, "w": 50, "t": 10, "b": -10}
RESOLUTION = {"res": 10, "res3": 10, "tbres": 5}


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session in a new XY project (scope: module)"""
    project = tmp_path_factory.mktemp("r3_to_rast_options") / "xy_test"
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
    """Array with nulls written as a double and a float map (scope: module)"""
    rng = np.random.default_rng(1)
    array = rng.normal(0, 100, SHAPE)
    array[rng.random(SHAPE) < 0.1] = np.nan
    Tools(session=session).g_region(**REGION, **RESOLUTION)
    for name, dtype in (("float", np.float32), ("double", np.float64)):
        raster = garray.array3d(dtype=dtype, env=session.env)
        raster[...] = array
        assert raster.write(f"volume_{name}") == 0
    return array


def read_slices(prefix, session):
    """Read 2D rasters for all depths as one array from the bottom to the top"""
    return np.array(
        [
            garray.array(
                f"{prefix}_{number:05}", null="nan", dtype=np.float64, env=session.env
            )
            for number in range(1, SHAPE[0] + 1)
        ]
    )


@pytest.mark.parametrize("output_type", ["CELL", "FCELL", "DCELL"])
@pytest.mark.parametrize("coefficients", [{}, {"multiply": 3, "add": -7.1}])
@pytest.mark.parametrize("volume_type", ["float", "double"])
def test_types_and_coefficients(
    session, tools, volume, volume_type, coefficients, output_type
):
    """Values are changed in the type of the 3D raster and then converted"""
    tools.r3_to_rast(
        input=f"volume_{volume_type}", output="slice", type=output_type, **coefficients
    )
    dtype = np.float32 if volume_type == "float" else np.float64
    expected = volume.astype(dtype)
    if coefficients:
        expected = (
            coefficients["multiply"] * expected.astype(np.float64) + coefficients["add"]
        ).astype(dtype)
    if output_type == "CELL":
        # Conversion to CELL truncates. The documentation recommends add=0.5 for
        # rounding.
        expected = np.trunc(expected)
    elif output_type == "FCELL":
        expected = expected.astype(np.float32)
    actual = read_slices("slice", session)
    if coefficients:
        # Compilers can fuse the multiplication and addition of doubles.
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    else:
        np.testing.assert_array_equal(actual, expected)
    assert tools.r_info(map="slice_00001", format="json")["datatype"] == output_type


@pytest.mark.parametrize("option", ["multiply", "add"])
def test_one_coefficient(session, tools, volume, option):
    """Each coefficient can be used without the other one"""
    tools.r3_to_rast(input="volume_double", output="slice", **{option: -2.5})
    np.testing.assert_array_equal(
        read_slices("slice", session),
        volume * -2.5 if option == "multiply" else volume - 2.5,
    )


def test_2d_resolution(session, tools, volume):
    """Slices have the 2D resolution when the 3D resolution is different"""
    tools.g_region(res=5)
    tools.r3_to_rast(input="volume_double", output="slice")
    np.testing.assert_array_equal(
        read_slices("slice", session), volume.repeat(2, axis=1).repeat(2, axis=2)
    )


def test_resolution_of_input(session, tools, volume):
    """Slices have the region of the 3D raster with the flag"""
    tools.g_region(n=300, s=0, e=300, w=100, t=40, b=0, res=50, res3=50, tbres=20)
    tools.r3_to_rast(input="volume_double", output="slice", flags="r")
    info = tools.r_info(map="slice_00001", format="json")
    assert {key: info[key] for key in ("north", "south", "east", "west")} == {
        "north": REGION["n"],
        "south": REGION["s"],
        "east": REGION["e"],
        "west": REGION["w"],
    }
    assert (info["rows"], info["cols"]) == SHAPE[1:]
    tools.g_region(raster="slice_00001")
    np.testing.assert_array_equal(read_slices("slice", session), volume)


def test_mask(session, tools, volume):
    """Cells which are null in the 3D mask are null only with the flag"""
    masked_out = np.random.default_rng(3).random(SHAPE) < 0.4
    # The mask is written without r3.mask, so that only reading is tested.
    mask = garray.array3d(env=session.env)
    mask[...] = np.where(masked_out, np.nan, 1)
    assert mask.write("RASTER3D_MASK") == 0
    try:
        tools.r3_to_rast(input="volume_double", output="all")
        tools.r3_to_rast(input="volume_double", output="masked", flags="m")
    finally:
        tools.g_remove(type="raster_3d", name="RASTER3D_MASK", flags="f")
    np.testing.assert_array_equal(read_slices("all", session), volume)
    np.testing.assert_array_equal(
        read_slices("masked", session), np.where(masked_out, np.nan, volume)
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="History is written under a name without leading zeros",
)
def test_history_exists(tools, volume):
    """History of each slice has its level"""
    tools.r3_to_rast(input="volume_double", output="slice")
    for level in range(1, SHAPE[0] + 1):
        history = tools.r_info(map=f"slice_{level:05}", flags="h").text
        assert f"Level {level} of {SHAPE[0]}" in history


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Top of each slice is computed from its number without the resolution",
)
def test_history_z_range(session, tools, volume):
    """History of each slice has the bottom and the top of the slice"""
    tools.r3_to_rast(input="volume_double", output="levels")
    env = gs.gisenv(env=session.env)
    directory = Path(env["GISDBASE"], env["LOCATION_NAME"], env["MAPSET"], "hist")
    for level, (bottom, top) in enumerate(
        [(-10, -5), (-5, 0), (0, 5), (5, 10)], start=1
    ):
        # Read the files, because the history can have a name without leading zeros.
        history = "".join(
            path.read_text() for path in directory.glob(f"levels_*{level}")
        )
        assert f"Level {level} of {SHAPE[0]}" in history
        assert f"Level z-range: {bottom:.6f} to {top:.6f}" in history
