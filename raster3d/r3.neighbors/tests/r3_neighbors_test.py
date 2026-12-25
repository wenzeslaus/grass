# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test r3.neighbors against neighborhood operations in NumPy"""

import os

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import ToolError, Tools

SHAPE = (7, 9, 11)
QUANTILE = 0.35

# Sizes in x, y, and z, small enough for neighborhoods with only nulls in the volume
WINDOW = (5, 3, 3)


def quantile(values, fraction):
    """Interpolate linearly between the two closest sorted values"""
    values = np.sort(values)
    position = fraction * (len(values) - 1)
    low = int(np.floor(position))
    high = int(np.ceil(position))
    if low == high:
        return values[low]
    return values[low] * (high - position) + values[high] * (position - low)


def mode(values):
    """Get the most frequent value and the lowest one of equally frequent ones"""
    unique, counts = np.unique(values, return_counts=True)
    return unique[np.argmax(counts)]


METHODS = {
    # Accumulate adds one value after another, unlike sum.
    "average": lambda values: np.add.accumulate(values)[-1] / len(values),
    "median": lambda values: quantile(values, 0.5),
    "mode": mode,
    "minimum": np.min,
    "maximum": np.max,
    "range": lambda values: np.max(values) - np.min(values),
    "stddev": np.std,
    "sum": lambda values: np.add.accumulate(values)[-1],
    "count": len,
    "variance": np.var,
    "diversity": lambda values: len(np.unique(values)),
    "quart1": lambda values: quantile(values, 0.25),
    "quart3": lambda values: quantile(values, 0.75),
    "perc90": lambda values: quantile(values, 0.9),
    "quantile": lambda values: quantile(values, QUANTILE),
}

# Methods which multiply and add, which some compilers fuse to one operation
WITH_TOLERANCE = {
    "median",
    "stddev",
    "variance",
    "quart1",
    "quart3",
    "perc90",
    "quantile",
}


def neighborhood(array, depth, row, col, window):
    """Get the non-null values in the part of the window inside of the array"""
    slices = tuple(
        slice(max(center - size // 2, 0), center - size // 2 + size)
        for center, size in zip((depth, row, col), window[::-1], strict=True)
    )
    values = array[slices].ravel()
    return values[~np.isnan(values)]


def apply_method(array, method, window):
    """Compute the expected output, which is null only without any values"""
    result = np.full(array.shape, np.nan)
    for index in np.ndindex(array.shape):
        values = neighborhood(array, *index, window)
        if len(values):
            result[index] = METHODS[method](values)
    return result


def assert_same(actual, expected, method):
    """Compare all values, exactly when the method allows that"""
    if method in WITH_TOLERANCE:
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
    else:
        np.testing.assert_array_equal(actual, expected)


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session in a new XY project (scope: module)"""
    project = tmp_path_factory.mktemp("r3_neighbors") / "xy_test"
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


@pytest.fixture(scope="module")
def volume(session):
    """Array with repeated values and nulls written as volume (scope: module)"""
    rng = np.random.default_rng(7)
    array = rng.integers(-5, 6, SHAPE) * 0.1
    array[rng.random(SHAPE) < 0.2] = np.nan
    # A block without values has neighborhoods without values in it.
    array[1:6, 2:7, 3:8] = np.nan
    write_array("volume", array, session)
    return array


@pytest.mark.parametrize("method", METHODS)
def test_method(session, volume, method):
    """Output is the method applied to the non-null values in the window"""
    tools = Tools(session=session, overwrite=True)
    tools.g_region(raster_3d="volume")
    tools.r3_neighbors(
        input="volume", output="result", method=method, window=WINDOW, quantile=QUANTILE
    )
    assert_same(
        read_array("result", session), apply_method(volume, method, WINDOW), method
    )


@pytest.mark.parametrize(
    "window",
    [
        (1, 1, 1),
        (3, 3, 3),
        (5, 1, 3),
        (3, 19, 3),
        (3, 3, 15),
        (25, 3, 5),
        (23, 19, 15),
        (2, 4, 2),
        (3, 2, 6),
    ],
)
def test_window_size(session, volume, window):
    """Windows can be larger than the region in any direction

    The documentation asks for odd sizes, but even ones are accepted. The
    additional cell is then on the side of the lower indices.
    """
    tools = Tools(session=session, overwrite=True)
    tools.g_region(raster_3d="volume")
    tools.r3_neighbors(input="volume", output="result", method="sum", window=window)
    np.testing.assert_array_equal(
        read_array("result", session), apply_method(volume, "sum", window)
    )


@pytest.mark.parametrize("window", [(0, 3, 3), (3, 3, -1)])
def test_window_size_below_one(session, volume, window):
    """Window sizes below 1 are an error"""
    tools = Tools(session=session, overwrite=True)
    tools.g_region(raster_3d="volume")
    with pytest.raises(ToolError, match="at least 1"):
        tools.r3_neighbors(input="volume", output="result", method="sum", window=window)


@pytest.mark.parametrize("window", [(3, 3, 1), (3, 3, 3), (3, 3, 5)])
def test_one_depth(session, volume, window):
    """A region with one depth does not use other depths of the map"""
    tools = Tools(session=session, overwrite=True)
    tools.g_region(raster_3d="volume")
    tools.g_region(b=2, t=3)
    tools.r3_neighbors(input="volume", output="result", method="sum", window=window)
    np.testing.assert_array_equal(
        read_array("result", session), apply_method(volume[2:3], "sum", window)
    )


def test_wide_region(session):
    """Regions with many cells in one depth are computed correctly

    With this number of columns, the current size of the buffer in the tool holds
    only some of the rows, so the tool computes the rows in several parts. The
    values are integers, so the sums do not depend on the order.
    """
    array = np.random.default_rng(5).integers(0, 1000, (2, 8, 50_000)).astype(float)
    write_array("wide", array, session)
    tools = Tools(session=session, overwrite=True)
    tools.r3_neighbors(input="wide", output="result", method="sum", window=(3, 3, 3))
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(array, 1), (3, 3, 3))
    np.testing.assert_array_equal(
        read_array("result", session), windows.sum(axis=(3, 4, 5))
    )


@pytest.mark.parametrize("nprocs", [1, SHAPE[1] + 3])
def test_nprocs(session, volume, nprocs):
    """Output does not depend on the number of threads

    One of the numbers is larger than the number of rows.
    """
    tools = Tools(session=session, overwrite=True)
    tools.g_region(raster_3d="volume")
    tools.r3_neighbors(
        input="volume", output="result", method="median", window=WINDOW, nprocs=nprocs
    )
    assert_same(
        read_array("result", session), apply_method(volume, "median", WINDOW), "median"
    )


def test_float_input(session, volume):
    """Output for a float map is computed in double precision"""
    values = volume.astype(np.float32)
    write_array("volume_float", values, session, dtype=np.float32)
    tools = Tools(session=session, overwrite=True)
    tools.r3_neighbors(
        input="volume_float", output="result", method="sum", window=(3, 3, 3)
    )
    expected = apply_method(values.astype(np.float64), "sum", (3, 3, 3))
    np.testing.assert_array_equal(read_array("result", session), expected)
    assert (
        tools.r3_info(map="result", flags="g").keyval["datatype"].strip('"') == "DCELL"
    )


def test_small_cache(session, volume):
    """Output does not depend on the size of the tile cache"""
    env = {**session.env, "RASTER3D_MAX_CACHE_SIZE": "1"}
    tools = Tools(env=env, overwrite=True)
    tools.g_region(raster_3d="volume")
    tools.r3_retile(input="volume", output="small_tiles", tiledimension="3x4x2")
    tools.r3_neighbors(
        input="small_tiles", output="result", method="sum", window=(3, 5, 3)
    )
    np.testing.assert_array_equal(
        read_array("result", session), apply_method(volume, "sum", (3, 5, 3))
    )


def test_region(session, volume):
    """Neighborhoods consist of cells of the current region

    The region is shifted and extends outside of the map.
    """
    tools = Tools(session=session, overwrite=True)
    tools.g_region(n=8, s=-2, e=13, w=2, t=9, b=1, res=1, res3=1)
    padded = np.pad(volume, ((0, 2), (0, 2), (0, 2)), constant_values=np.nan)
    expected = apply_method(padded[1:, 1:, 2:], "average", (3, 3, 3))
    tools.r3_neighbors(
        input="volume", output="result", method="average", window=(3, 3, 3)
    )
    np.testing.assert_array_equal(read_array("result", session), expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_coarser_region(session, volume, dtype):
    """Neighborhoods consist of resampled cells in a region with larger cells"""
    values = volume.astype(dtype)
    write_array("fine", values, session, dtype=dtype)
    tools = Tools(session=session, overwrite=True)
    tools.g_region(n=9, s=0, e=9, w=0, t=6, b=0, res=3, res3=3, tbres=3)
    # The cell in the middle of each block of 3 x 3 x 3 cells
    sampled = values[1:6:3, 1::3, 1:9:3].astype(np.float64)
    tools.r3_neighbors(input="fine", output="result", method="sum", window=(3, 3, 3))
    np.testing.assert_array_equal(
        read_array("result", session), apply_method(sampled, "sum", (3, 3, 3))
    )


def interspersion(array, window):
    """Percentage of the other values different from the center value, plus 1

    The result is null for a null center and 0 for a center without other values.
    """
    result = np.full(array.shape, np.nan)
    for index in np.ndindex(array.shape):
        if np.isnan(array[index]):
            continue
        values = neighborhood(array, *index, window)
        others = len(values) - 1
        if not others:
            result[index] = 0
            continue
        different = np.count_nonzero(values != array[index])
        result[index] = (100 * different + others // 2) / others + 1
    return result


@pytest.fixture(scope="module")
def classes(session):
    """Array with four different values and no nulls (scope: module)"""
    array = np.random.default_rng(3).integers(1, 5, SHAPE).astype(np.float64)
    write_array("classes", array, session)
    return array


def test_interspersion(session, classes):
    """Values are compared with the center value also at the edges"""
    tools = Tools(session=session, overwrite=True)
    tools.g_region(raster_3d="classes")
    tools.r3_neighbors(
        input="classes", output="result", method="interspersion", window=(3, 3, 3)
    )
    np.testing.assert_allclose(
        read_array("result", session), interspersion(classes, (3, 3, 3)), rtol=1e-14
    )


@pytest.mark.parametrize("window", [(3, 3, 3), (5, 1, 3)])
def test_interspersion_nulls(session, classes, window):
    """Null center gives null and other nulls are ignored"""
    array = classes.copy()
    array[np.random.default_rng(4).random(SHAPE) < 0.5] = np.nan
    # A cell without any other value in the window
    array[0:2, 0:2, 0:3] = np.nan
    array[0, 0, 0] = 1
    write_array("classes_nulls", array, session)
    tools = Tools(session=session, overwrite=True)
    tools.g_region(raster_3d="classes_nulls")
    tools.r3_neighbors(
        input="classes_nulls", output="result", method="interspersion", window=window
    )
    expected = interspersion(array, window)
    assert expected[0, 0, 0] == 0
    np.testing.assert_allclose(read_array("result", session), expected, rtol=1e-14)
