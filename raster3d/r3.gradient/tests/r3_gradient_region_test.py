# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test r3.gradient in computational regions which differ from the input map"""

import os

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import Tools

# The map has more columns than the default processing block.
SHAPE = (9, 14, 38)
MAP_REGION = {"n": 140, "s": 0, "e": 380, "w": 0, "t": 90, "b": 0, "res3": 10}


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session in a new XY project (scope: module)"""
    project = tmp_path_factory.mktemp("r3_gradient") / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        yield session


@pytest.fixture(scope="module")
def volume(session):
    """Random values with nulls in the 3D raster map called volume (scope: module)"""
    rng = np.random.default_rng(1)
    values = rng.normal(0, 100, SHAPE)
    values[rng.random(SHAPE) < 0.02] = np.nan
    Tools(session=session).g_region(**MAP_REGION)
    raster = garray.array3d(dtype=np.float64, env=session.env)
    raster[...] = values
    assert raster.write("volume") == 0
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


def difference(values, resolution, axis):
    """Compute the differences of cells along the axis the way r3.gradient does"""
    size = values.shape[axis]
    if size == 1:
        return np.zeros(values.shape)
    # The second order at the edges needs three cells.
    return np.gradient(values, resolution, axis=axis, edge_order=min(size - 1, 2))


def gradient(values, region):
    """Compute the x, y, and z components the way r3.gradient does

    Null cells stay null and cells with a null neighbor have a zero component.
    This is the current behavior, which is not documented.
    """
    z = difference(values, region["tbres"], axis=0)
    y = difference(values, region["nsres3"], axis=1)
    x = difference(values, region["ewres3"], axis=2)
    return [
        np.where(np.isnan(values), np.nan, np.nan_to_num(component))
        for component in (x, -y, z)
    ]


@pytest.mark.parametrize("blocksize", ["30,30,20", "5,4,3"])
@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({}, id="same"),
        pytest.param({"e": 340, "s": 30, "t": 60}, id="subset_same_origin"),
        pytest.param({"w": 30, "n": 120, "b": 20}, id="subset_other_origin"),
        pytest.param(
            {"w": 50, "e": 450, "n": 200, "s": 60, "b": 30, "t": 120}, id="shifted"
        ),
        pytest.param(
            {"w": -20, "e": 400, "n": 160, "s": -30, "b": -20, "t": 130}, id="larger"
        ),
        pytest.param({"w": 1000, "e": 1050, "n": 90, "s": 50, "t": 40}, id="outside"),
        pytest.param({"res3": 5}, id="finer"),
        pytest.param({"w": 20, "e": 380, "s": 20, "res3": 30}, id="coarser"),
        pytest.param({"w": 40, "nsres": 5, "tbres": 15}, id="other_resolutions"),
    ],
)
def test_region(session, volume, changes, blocksize):
    """Gradient is computed from the map resampled to the region"""
    tools = Tools(session=session, overwrite=True)
    tools.g_region(**(MAP_REGION | changes))
    region = gs.region(region3d=True, env=session.env)
    names = ["gradient_x", "gradient_y", "gradient_z"]
    tools.r3_gradient(input="volume", output=names, blocksize=blocksize)
    expected = gradient(resample(volume, region), region)
    for name, component in zip(names, expected, strict=True):
        np.testing.assert_allclose(
            garray.array3d(name, null="nan", dtype=np.float64, env=session.env),
            component,
            rtol=1e-12,
            atol=1e-12,
            err_msg=name,
        )


@pytest.mark.parametrize("cells", [1, 2, 3, 4])
@pytest.mark.parametrize("direction", ["we", "sn", "bt", "wesnbt"])
def test_small_region(session, volume, direction, cells):
    """Gradient in regions with few cells uses only the cells in the region"""
    changes = {}
    for lower, upper in zip(direction[::2], direction[1::2], strict=True):
        changes |= {lower: 30, upper: 30 + 10 * cells}
    tools = Tools(session=session, overwrite=True)
    tools.g_region(**(MAP_REGION | changes))
    region = gs.region(region3d=True, env=session.env)
    names = ["small_x", "small_y", "small_z"]
    # The smallest block, so a region with 4 cells has a last block with one cell.
    tools.r3_gradient(input="volume", output=names, blocksize=[3, 3, 3])
    expected = gradient(resample(volume, region), region)
    for name, component in zip(names, expected, strict=True):
        np.testing.assert_allclose(
            garray.array3d(name, null="nan", dtype=np.float64, env=session.env),
            component,
            rtol=1e-12,
            atol=1e-12,
            err_msg=name,
        )
