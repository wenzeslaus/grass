# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test values exported by r3.out.v5d in different computational regions"""

import os
import shutil

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import Tools

SHAPE = (5, 7, 8)
MAP_REGION = {"n": 70, "s": 0, "e": 80, "w": 0, "t": 50, "b": 0, "res3": 10}
MISSING = np.float32(1e35)


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session in a new XY project (scope: module)"""
    project = tmp_path_factory.mktemp("r3_out_v5d") / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        if not shutil.which("r3.out.v5d", path=session.env["PATH"]):
            pytest.skip("r3.out.v5d is not available")
        yield session


@pytest.fixture(scope="module", params=[np.float32, np.float64])
def volume(session, request):
    """Different values in all cells and two nulls in a map called volume"""
    values = np.arange(np.prod(SHAPE), dtype=request.param).reshape(SHAPE) + 0.5
    values[2, 3, 4] = np.nan
    values[4, 0, 7] = np.nan
    Tools(session=session).g_region(**MAP_REGION)
    raster = garray.array3d(dtype=request.param, env=session.env)
    raster[...] = values
    assert raster.write("volume", overwrite=True) == 0
    return values


def resample(values, region):
    """Get the nearest cells of the map for the cells of the region"""
    size = MAP_REGION["res3"]
    depths = region["b"] + (np.arange(region["depths"]) + 0.5) * region["tbres"]
    rows = region["n"] - (np.arange(region["rows3"]) + 0.5) * region["nsres3"]
    cols = region["w"] + (np.arange(region["cols3"]) + 0.5) * region["ewres3"]
    # Cells outside of the map come from the null cells added around it.
    padded = np.pad(values, 1, constant_values=np.nan)
    indices = [depths / size, (MAP_REGION["n"] - rows) / size, cols / size]
    return padded[
        np.ix_(
            *(
                np.clip(np.floor(index).astype(int) + 1, 0, count + 1)
                for index, count in zip(indices, values.shape, strict=True)
            )
        )
    ]


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({}, id="same"),
        pytest.param({"w": 20, "n": 50, "b": 10}, id="subset"),
        pytest.param(
            {"w": -20, "e": 60, "n": 90, "s": 30, "b": -10, "t": 40}, id="shifted"
        ),
        pytest.param({"w": 20, "e": 60, "s": 20, "res3": 5}, id="finer"),
        pytest.param({"n": 60, "t": 40, "res3": 20}, id="coarser"),
    ],
)
def test_region(session, volume, changes, tmp_path):
    """Exported values are those of the map resampled to the region"""
    tools = Tools(session=session, overwrite=True)
    tools.g_region(**(MAP_REGION | changes))
    expected = resample(volume, gs.region(region3d=True, env=session.env))
    output = tmp_path / "volume.v5d"
    tools.r3_out_v5d(input="volume", output=output)

    # The values of the only grid are at the end of the file. They are ordered by
    # levels, columns, and rows.
    depths, rows, cols = expected.shape
    values = np.frombuffer(output.read_bytes()[-expected.size * 4 :], dtype=">f4")
    np.testing.assert_array_equal(
        values.reshape(depths, cols, rows).transpose(0, 2, 1),
        np.where(np.isnan(expected), MISSING, expected).astype(np.float32),
    )
