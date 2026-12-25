# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test r3.out.bin by reading the files with NumPy"""

import os

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import Tools

SHAPE = (5, 7, 11)


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session in a new XY project (scope: module)"""
    project = tmp_path_factory.mktemp("r3_out_bin") / "xy_test"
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
    array = rng.uniform(0, 100, SHAPE)
    array[rng.random(SHAPE) < 0.2] = np.nan
    write_array("volume_double", array, session)
    write_array("volume_float", array, session, dtype=np.float32)
    return array


def export(session, tmp_path, name, dtype, **options):
    """Export a map and read the file as an array"""
    tools = Tools(session=session)
    tools.g_region(raster_3d="volume_double")
    filename = tmp_path / "volume.bin"
    dtype = np.dtype(dtype)
    tools.r3_out_bin(input=name, output=filename, bytes=dtype.itemsize, **options)
    return np.fromfile(filename, dtype=dtype).reshape(SHAPE)


@pytest.mark.parametrize("order", ["big", "little", "native", "swap"])
@pytest.mark.parametrize("dtype", ["f4", "f8"])
@pytest.mark.parametrize("map_type", ["float", "double"])
def test_floating_point(session, volume, tmp_path, map_type, dtype, order):
    """Values are exported with both sizes and all byte orders"""
    swap = {"big": ">", "little": "<", "native": "=", "swap": "S"}[order]
    result = export(
        session,
        tmp_path,
        f"volume_{map_type}",
        np.dtype(dtype).newbyteorder(swap),
        order=order,
        null=-99.5,
    )
    stored = volume.astype("f4") if map_type == "float" else volume
    np.testing.assert_array_equal(
        result, np.where(np.isnan(stored), -99.5, stored).astype(dtype)
    )


@pytest.mark.parametrize("order", ["native", "swap"])
@pytest.mark.parametrize("dtype", ["u1", "i2", "i4", "i8"])
def test_integer(session, volume, tmp_path, dtype, order):
    """Values are truncated to integers"""
    swap = "S" if order == "swap" else "="
    result = export(
        session,
        tmp_path,
        "volume_double",
        np.dtype(dtype).newbyteorder(swap),
        order=order,
        null=111,
        flags="i",
    )
    np.testing.assert_array_equal(
        result, np.trunc(np.where(np.isnan(volume), 111, volume))
    )


@pytest.mark.parametrize(
    ("flags", "steps"), [("r", (1, -1)), ("d", (-1, 1)), ("rd", (-1, -1))]
)
def test_order_of_rows_and_depths(session, volume, tmp_path, flags, steps):
    """Flags reverse the order of rows and depths"""
    result = export(session, tmp_path, "volume_double", "f8", null="nan", flags=flags)
    np.testing.assert_array_equal(result, volume[:: steps[0], :: steps[1]])


def test_default_null(session, volume, tmp_path):
    """Nulls are exported as zeros by default"""
    result = export(session, tmp_path, "volume_double", "f8")
    np.testing.assert_array_equal(result, np.nan_to_num(volume))
