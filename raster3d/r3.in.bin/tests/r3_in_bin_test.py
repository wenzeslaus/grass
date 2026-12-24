# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test r3.in.bin with files written by NumPy

The imported values are read with r3.out.ascii, so that the tests do not depend
on r3.out.bin, which shares its approach with the tested tool.
"""

import os

import numpy as np
import pytest

import grass.script as gs
from grass.tools import ToolError, Tools

SHAPE = (5, 7, 11)
EXTENT = {"north": 7, "south": 0, "east": 11, "west": 0, "top": 5, "bottom": 0}
SIZES = {"depths": 5, "rows": 7, "cols": 11}


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session with the region of the imported data (scope: module)"""
    project = tmp_path_factory.mktemp("r3_in_bin") / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        Tools(session=session).g_region(n=7, s=0, e=11, w=0, t=5, b=0, res=1, res3=1)
        yield session


def import_array(session, tmp_path, array, **options):
    """Import an array and get the values and type of the new map"""
    filename = tmp_path / "volume.bin"
    array.tofile(filename)
    tools = Tools(session=session, overwrite=True)
    tools.r3_in_bin(
        input=filename,
        output="imported",
        bytes=array.dtype.itemsize,
        **EXTENT,
        **SIZES,
        **options,
    )
    text = tools.r3_out_ascii(
        input="imported", precision=20, null_value="nan", flags="h"
    ).stdout
    values = np.array(text.split(), dtype=np.float64).reshape(SHAPE)
    datatype = tools.r3_info(map="imported", flags="g").keyval["datatype"]
    return values, datatype.strip('"')


@pytest.mark.parametrize("order", ["big", "little", "native", "swap"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_floating_point(session, tmp_path, dtype, order):
    """Floating point values are imported in all byte orders"""
    array = np.random.default_rng(1).normal(0, 1000, SHAPE).astype(dtype)
    swap = {"big": ">", "little": "<", "native": "=", "swap": "S"}[order]
    stored = array.astype(array.dtype.newbyteorder(swap))
    values, datatype = import_array(session, tmp_path, stored, order=order)
    np.testing.assert_array_equal(values, array.astype(np.float64))
    assert datatype == ("FCELL" if dtype == np.float32 else "DCELL")


@pytest.mark.parametrize("order", ["native", "swap"])
@pytest.mark.parametrize(
    "dtype", ["int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"]
)
def test_integer(session, tmp_path, dtype, order):
    """Integers are imported including the limits of their types"""
    limits = np.iinfo(dtype)
    # Double precision represents all integers only up to this limit.
    low = max(limits.min, -(2**53))
    high = min(limits.max, 2**53)
    array = np.random.default_rng(1).integers(
        low, high, SHAPE, dtype=dtype, endpoint=True
    )
    array[0, 0, :2] = [low, high]
    stored = array.astype(array.dtype.newbyteorder("S" if order == "swap" else "="))
    values, datatype = import_array(
        session, tmp_path, stored, order=order, flags="is" if limits.min else "i"
    )
    np.testing.assert_array_equal(values, array.astype(np.float64))
    assert datatype == ("FCELL" if array.dtype.itemsize < 4 else "DCELL")


@pytest.mark.parametrize(
    ("flags", "steps"), [("r", (1, -1)), ("d", (-1, 1)), ("rd", (-1, -1))]
)
def test_order_of_rows_and_depths(session, tmp_path, flags, steps):
    """Flags reverse the order of rows and depths"""
    array = np.arange(np.prod(SHAPE), dtype=np.float64).reshape(SHAPE)
    values, _ = import_array(session, tmp_path, array, flags=flags)
    np.testing.assert_array_equal(values, array[:: steps[0], :: steps[1]])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_null(session, tmp_path, dtype):
    """Value for null and NaN become null"""
    array = np.arange(np.prod(SHAPE), dtype=dtype).reshape(SHAPE) % 9
    array[2, 3, 4] = np.nan
    values, _ = import_array(session, tmp_path, array, null=5)
    np.testing.assert_array_equal(values, np.where(array == 5, np.nan, array))


def test_wrong_size(session, tmp_path):
    """File with a size different from the dimensions is an error"""
    with pytest.raises(ToolError, match="Bytes do not match file size"):
        import_array(session, tmp_path, np.zeros((5, 7, 10)))
