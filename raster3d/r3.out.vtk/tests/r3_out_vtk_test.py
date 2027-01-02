# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test structure and values of files written by r3.out.vtk"""

import os

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import Tools

SHAPE = (3, 4, 5)


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session in a new XY project (scope: module)"""
    project = tmp_path_factory.mktemp("r3_out_vtk") / "xy_test"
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
    """Array with a null written as volume (scope: module)"""
    array = np.arange(60, dtype=np.float64).reshape(SHAPE) / 8
    array[1, 2, 3] = np.nan
    write_array("volume", array, session)
    return array


@pytest.mark.parametrize(
    ("flags", "dimensions", "origin", "kind"),
    [
        ("", "6 5 4", "0.000 0.000 0.000", "CELL_DATA"),
        ("p", "5 4 3", "0.500 0.500 0.500", "POINT_DATA"),
    ],
)
def test_structured_points(session, volume, flags, dimensions, origin, kind):
    """Rows are written from south to north as cell or point data"""
    lines = (
        Tools(session=session)
        .r3_out_vtk(input="volume", null=-1, precision=3, flags=flags)
        .text.splitlines()
    )
    assert lines[0] == "# vtk DataFile Version 3.0"
    assert lines[2:10] == [
        "ASCII",
        "DATASET STRUCTURED_POINTS",
        f"DIMENSIONS {dimensions}",
        "SPACING 1.000 1.000 1.000",
        f"ORIGIN {origin}",
        f"{kind} 60",
        "SCALARS volume float 1",
        "LOOKUP_TABLE default",
    ]
    values = np.array(" ".join(lines[10:]).split(), dtype=np.float64)
    np.testing.assert_array_equal(
        values.reshape(SHAPE), np.where(np.isnan(volume), -1, volume)[:, ::-1]
    )
