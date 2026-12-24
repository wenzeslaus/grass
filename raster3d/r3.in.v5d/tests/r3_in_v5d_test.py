# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test r3.in.v5d with files written by r3.out.v5d"""

import os
import sys

import pytest

import grass.script as gs
from grass.tools import ToolError, Tools

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="The V5D tools are not built with MSVC"
)

ROWS, COLS, DEPTHS = 5, 4, 3
# All numbers of cells and resolutions differ, so mixed up axes are noticed.
REGION = {
    "s": 20,
    "n": 30,
    "w": 100,
    "e": 112,
    "b": 8,
    "t": 9.5,
    "nsres3": 2,
    "ewres3": 3,
    "tbres": 0.5,
}


def cell_value(depth, row, col):
    """Value of a cell of the test map, indices start with 1"""
    return 100 * depth + 10 * row + col + 0.5


def is_null(row, col):
    """Tell which cells are null in the map with nulls"""
    return row == 2 and col != 3


def expected_values(nulls=False):
    """Values in the order of r3.out.ascii (bottom to top, north to south)"""
    return [
        "*" if nulls and is_null(row, col) else f"{cell_value(depth, row, col):.1f}"
        for depth in range(1, DEPTHS + 1)
        for row in range(1, ROWS + 1)
        for col in range(1, COLS + 1)
    ]


def read_values(tools, name):
    """Read all values of a 3D raster as text"""
    tools.g_region(raster_3d=name)
    text = tools.r3_out_ascii(input=name, precision=1, flags="h").stdout
    return text.split()


@pytest.fixture(scope="module")
def v5d_dir(tmp_path_factory):
    """Directory with V5D files and a project next to them (scope: module)"""
    path = tmp_path_factory.mktemp("r3_in_v5d")
    gs.create_project(path / "xy_test")
    with (
        gs.setup.init(path / "xy_test", env=os.environ.copy()) as session,
        Tools(session=session) as tools,
    ):
        tools.g_region(**REGION)
        tools.r3_mapcalc(
            expression="full = float(100 * depth() + 10 * row() + col() + 0.5)"
        )
        tools.r3_mapcalc(
            expression="nulls = if(row() == 2 && col() != 3, null(), full)"
        )
        tools.r3_out_v5d(input="full", output=path / "map.v5d", flags="m")
        tools.r3_out_v5d(input="full", output=path / "cells.v5d")
        tools.r3_out_v5d(input="nulls", output=path / "nulls.v5d", flags="m")
    return path


@pytest.fixture
def tools(v5d_dir):
    """Tools with a region which differs from the extents in the files"""
    with (
        gs.setup.init(v5d_dir / "xy_test", env=os.environ.copy()) as session,
        Tools(session=session, overwrite=True) as tools,
    ):
        tools.g_region(s=0, n=7, w=0, e=6, b=0, t=2, res=1, res3=1, tbres=1)
        yield tools


@pytest.mark.parametrize("map_type", ["default", "double", "float"])
def test_values(tools, v5d_dir, map_type):
    """Check that each cell has the value from the file for all output types"""
    tools.r3_in_v5d(input=v5d_dir / "map.v5d", output="imported", type=map_type)
    info = tools.r3_info(map="imported", flags="g", format="shell").keyval
    assert info["datatype"].strip('"') == ("FCELL" if map_type == "float" else "DCELL")
    assert read_values(tools, "imported") == expected_values()


def test_nulls(tools, v5d_dir):
    """Check that missing values become nulls with null_value"""
    tools.r3_in_v5d(input=v5d_dir / "nulls.v5d", output="imported", null_value=0)
    assert read_values(tools, "imported") == expected_values(nulls=True)


MAP_EXTENT = {
    "north": 30,
    "south": 20,
    "west": 100,
    "east": 112,
    "bottom": 8,
    "top": 9.5,
    "nsres": 2,
    "ewres": 3,
    "tbres": 0.5,
}
CELLS_EXTENT = {
    "north": 0,
    "south": -ROWS,
    "west": 0,
    "east": COLS,
    "bottom": 0,
    "top": DEPTHS,
    "nsres": 1,
    "ewres": 1,
    "tbres": 1,
}


@pytest.mark.parametrize(
    ("name", "extent"), [("map.v5d", MAP_EXTENT), ("cells.v5d", CELLS_EXTENT)]
)
def test_extent(tools, v5d_dir, name, extent):
    """Check that the extent and resolution come from the file, not the region"""
    tools.r3_in_v5d(input=v5d_dir / name, output="imported")
    info = tools.r3_info(map="imported", flags="g", format="shell").keyval
    assert {key: info[key] for key in extent} == extent
    assert (info["rows"], info["cols"], info["depths"]) == (ROWS, COLS, DEPTHS)


def test_missing_values_without_null_value(tools, v5d_dir):
    """Check that missing values stay large numbers without null_value"""
    tools.r3_in_v5d(input=v5d_dir / "nulls.v5d", output="imported")
    tools.g_region(raster_3d="imported")
    stats = tools.r3_univar(map="imported", flags="g", format="shell").keyval
    assert stats["null_cells"] == 0
    assert stats["max"] > 1e30


def test_tile_dimensions(tools, v5d_dir):
    """Check that the tile dimensions are used"""
    tools.r3_in_v5d(input=v5d_dir / "map.v5d", output="imported", tiledimension="2x3x1")
    info = tools.r3_info(map="imported", flags="g", format="shell").keyval
    assert [info[f"tiledim{axis}"] for axis in "xyz"] == [2, 3, 1]
    assert read_values(tools, "imported") == expected_values()


def test_not_a_v5d_file(tools, v5d_dir):
    """Check that a file in another format is an error and creates no map"""
    path = v5d_dir / "text.v5d"
    path.write_text("not a V5D file\n" * 10)
    with pytest.raises(ToolError, match="Unable to open V5D file"):
        tools.r3_in_v5d(input=path, output="from_text")
    assert "from_text" not in tools.g_list(type="raster_3d").text.split()
