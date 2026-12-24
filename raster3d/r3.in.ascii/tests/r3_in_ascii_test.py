# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test r3.in.ascii"""

import os
from io import StringIO

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import ToolError, Tools

SHAPE = (3, 4, 5)
HEADER = (
    "north: 40\nsouth: 0\neast: 50\nwest: 0\ntop: 30\nbottom: 0\n"
    "rows: 4\ncols: 5\nlevels: 3\n"
)


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session with the region of the imported data (scope: module)"""
    project = tmp_path_factory.mktemp("r3_in_ascii") / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        Tools(session=session).g_region(
            n=40, s=0, e=50, w=0, t=30, b=0, res=10, res3=10
        )
        yield session


def read_array(name, session):
    """Read a 3D raster as an array of doubles with NaN for null"""
    return np.array(garray.array3d(name, null="nan", dtype=np.float64, env=session.env))


def to_text(array, null="*"):
    """Format an array as the values part of the file"""
    return "\n".join(
        " ".join(null if np.isnan(value) else repr(float(value)) for value in row)
        for row in array.reshape(-1, array.shape[-1])
    )


@pytest.fixture(scope="module")
def values():
    """Array with nulls (scope: module)"""
    array = np.arange(np.prod(SHAPE), dtype=np.float64).reshape(SHAPE) + 0.5
    array[0, 1, 2] = array[2, 3, 4] = array[1, 0, 0] = np.nan
    return array


@pytest.mark.parametrize("map_type", ["float", "double"])
@pytest.mark.parametrize(
    ("order", "steps"),
    [
        (None, (1, 1)),
        ("nsbt", (1, 1)),
        ("snbt", (1, -1)),
        ("nstb", (-1, 1)),
        ("sntb", (-1, -1)),
    ],
)
def test_order(session, values, order, steps, map_type):
    """Order in the header determines the order of depths and rows"""
    version = f"version: grass7\norder: {order}\n" if order else ""
    text = f"{version}{HEADER}{to_text(values[:: steps[0], :: steps[1]])}\n"
    Tools(session=session, overwrite=True).r3_in_ascii(
        input=StringIO(text), output="imported", type=map_type
    )
    np.testing.assert_array_equal(read_array("imported", session), values)


def test_file_and_extent(session, values, tmp_path):
    """File is imported with its extent regardless of the current region"""
    filename = tmp_path / "volume.txt"
    filename.write_text(f"{HEADER}{to_text(values)}\n")
    env = {**session.env, "GRASS_REGION": gs.region_env(n=7, s=0, env=session.env)}
    tools = Tools(env=env)
    tools.r3_in_ascii(input=filename, output="from_file")
    info = tools.r3_info(map="from_file", flags="g").keyval
    assert [info[key] for key in ("north", "south", "east", "west")] == [40, 0, 50, 0]
    assert [info[key] for key in ("top", "bottom")] == [30, 0]
    assert [info[key] for key in ("depths", "rows", "cols")] == [3, 4, 5]
    np.testing.assert_array_equal(read_array("from_file", session), values)


@pytest.mark.parametrize("null", ["-9999", "nodata"])
def test_null_value(session, values, null):
    """Custom text is used for null"""
    Tools(session=session, overwrite=True).r3_in_ascii(
        input=StringIO(f"{HEADER}{to_text(values, null=null)}\n"),
        output="imported",
        null_value=null,
    )
    np.testing.assert_array_equal(read_array("imported", session), values)


@pytest.mark.parametrize(
    ("null_value", "numbers"),
    [
        ("0", "0.5 0.25 -0.5 05"),
        ("-9", "-99.5 -9.5 -90 -9e1"),
        ("-9999", "-99990 -9999.5 9999 -999"),
    ],
)
def test_other_numbers_are_not_null(session, null_value, numbers):
    """Numbers which only start like the null value or are close to it stay"""
    array = np.full(SHAPE, 1.0)
    array[0, 0, :4] = [float(number) for number in numbers.split()]
    text = f"{numbers} {'1 ' * (np.prod(SHAPE) - 4)}"
    Tools(session=session, overwrite=True).r3_in_ascii(
        input=StringIO(f"{HEADER}{text}\n"), output="imported", null_value=null_value
    )
    np.testing.assert_array_equal(read_array("imported", session), array)


@pytest.mark.parametrize("text", ["-9999", "-9999.000", "-9.999e3"])
def test_null_value_in_other_notation(session, text):
    """The null value is recognized when the number is written differently"""
    array = np.full(SHAPE, 1.0)
    array[0, 0, 0] = np.nan
    text = f"{text} {'1 ' * (np.prod(SHAPE) - 1)}"
    Tools(session=session, overwrite=True).r3_in_ascii(
        input=StringIO(f"{HEADER}{text}\n"), output="imported", null_value="-9999"
    )
    np.testing.assert_array_equal(read_array("imported", session), array)


@pytest.mark.parametrize("last_value", ["", "text"])
def test_bad_data(session, last_value):
    """Missing and invalid values are errors"""
    text = f"{HEADER}{'1 ' * (np.prod(SHAPE) - 1)}{last_value}\n"
    with pytest.raises(ToolError, match="read failed"):
        Tools(session=session, overwrite=True).r3_in_ascii(
            input=StringIO(text), output="bad"
        )
