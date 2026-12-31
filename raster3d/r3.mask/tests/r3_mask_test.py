# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test r3.mask by applying the mask with r3.out.ascii"""

import os

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import ToolError, Tools

SHAPE = (7, 11, 13)


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session in a new XY project (scope: module)"""
    project = tmp_path_factory.mktemp("r3_mask") / "xy_test"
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
    """Array of whole numbers from -20 to 20 and nulls (scope: module)"""
    rng = np.random.default_rng(5)
    array = rng.integers(-20, 21, SHAPE).astype(np.float64)
    array[rng.random(SHAPE) < 0.2] = np.nan
    write_array("volume", array, session)
    return array


@pytest.fixture
def tools(session, volume):
    """Tools which start and end without a mask"""
    tools = Tools(session=session)
    yield tools
    tools.g_remove(type="raster_3d", name="RASTER3D_MASK", flags="f")


def read_masked(tools):
    """Read the volume with the mask"""
    text = tools.r3_out_ascii(
        input="volume", precision=0, null_value="nan", flags="hm"
    ).stdout
    return np.array(text.split(), dtype=np.float64).reshape(SHAPE)


def test_all_values(session, tools):
    """Mask with all cells masked out makes all cells null"""
    write_array("ones", np.ones(SHAPE), session)
    tools.r3_mask(map="ones", maskvalues=1)
    assert np.isnan(read_masked(tools)).all()


def test_existing_mask(tools):
    """Existing mask is not replaced"""
    tools.r3_mask(map="volume", maskvalues=1)
    with pytest.raises(ToolError, match="already exists"):
        tools.r3_mask(map="volume", maskvalues=2)


@pytest.mark.parametrize(
    ("maskvalues", "limits"),
    [
        ("3", [(3, 3)]),
        ("3,5,-7", [(3, 3), (5, 5), (-7, -7)]),
        ("-4-4,10-12,15", [(-4, 4), (10, 12), (15, 15)]),
        ("100", []),
    ],
)
def test_maskvalues(tools, volume, maskvalues, limits):
    """Cells with values in the list and in closed intervals are masked out"""
    expected = volume.copy()
    for low, high in limits:
        expected[(volume >= low) & (volume <= high)] = np.nan
    tools.r3_mask(map="volume", maskvalues=maskvalues)
    np.testing.assert_array_equal(read_masked(tools), expected)
