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


@pytest.fixture(scope="module")
def surfaces(session, volume):
    """Arrays written as 2D rasters top and bottom (scope: module)"""
    generator = np.random.default_rng(1)
    arrays = {
        "bottom": generator.integers(0, 5, SHAPE[1:]).astype(np.float64),
        "top": generator.integers(10, 15, SHAPE[1:]).astype(np.float64),
    }
    for name, array in arrays.items():
        raster = garray.array(dtype=np.float64, env=session.env)
        raster[...] = array
        assert raster.write(name) == 0
    return arrays["bottom"], arrays["top"]


def read_section(lines, header, count):
    """Return an array of numbers from count lines which follow the header"""
    start = lines.index(header) + 1
    return np.array([line.split() for line in lines[start : start + count]], float)


@pytest.mark.parametrize("depths", [1, 3])
def test_surfaces_points(session, volume, surfaces, depths):
    """Points are at centers of 2D cells, evenly spaced from the bottom to the top"""
    bottom, top = surfaces
    with gs.RegionManager(t=depths, env=session.env.copy()) as region:
        lines = (
            Tools(session=session, env=region.env)
            .r3_out_vtk(input="volume", top="top", bottom="bottom", null=-1, flags="sp")
            .text.splitlines()
        )
    _, rows, cols = SHAPE
    count = depths * rows * cols
    assert lines[3:5] == [
        "DATASET STRUCTURED_GRID",
        f"DIMENSIONS {cols} {rows} {depths}",
    ]
    points = read_section(lines, f"POINTS {count} float", count)
    # One depth is in the middle between the surfaces.
    position = np.linspace(0, 1, depths) if depths > 1 else np.array([0.5])
    z, y, x = np.meshgrid(
        position, rows - 0.5 - np.arange(rows), 0.5 + np.arange(cols), indexing="ij"
    )
    expected = np.stack([x, y, bottom + z * (top - bottom)], axis=-1)
    np.testing.assert_allclose(points, expected.reshape(-1, 3), rtol=0, atol=1e-11)
    assert f"POINT_DATA {count}" in lines
    values = read_section(lines, "LOOKUP_TABLE default", depths * rows)
    np.testing.assert_array_equal(
        values.reshape(depths, rows, cols), np.nan_to_num(volume[:depths], nan=-1)
    )


def test_surfaces_cells(session, volume, surfaces):
    """Each cell is a voxel with its part of the height between the surfaces"""
    bottom, top = surfaces
    lines = (
        Tools(session=session)
        .r3_out_vtk(input="volume", top="top", bottom="bottom", null=-1, flags="s")
        .text.splitlines()
    )
    depths, rows, cols = SHAPE
    assert lines[3] == "DATASET UNSTRUCTURED_GRID"
    points = read_section(lines, "POINTS 480 float", 480)
    cells = read_section(lines, "CELLS 60 540", 60).astype(int)
    assert np.all(cells[:, 0] == 8)
    np.testing.assert_array_equal(read_section(lines, "CELL_TYPES 60", 60), 11)
    # Corners of a voxel in VTK are ordered by x, then y, then z.
    corners = points[cells[:, 1:]].reshape(*SHAPE, 2, 2, 2, 3)
    expected = np.empty_like(corners)
    for index in np.ndindex(*corners.shape[:-1]):
        depth, row, col, up, north, east = index
        height = (top - bottom)[row, col] / depths
        expected[index] = (
            col + east,
            rows - row - 1 + north,
            bottom[row, col] + (depth + up) * height,
        )
    np.testing.assert_allclose(corners, expected, rtol=0, atol=1e-11)
    assert "CELL_DATA 60" in lines
    values = read_section(lines, "LOOKUP_TABLE default", depths * rows)
    np.testing.assert_array_equal(values.reshape(SHAPE), np.nan_to_num(volume, nan=-1))


@pytest.mark.parametrize("flags", ["", "s"])
def test_colors_and_vectors(session, volume, surfaces, flags):
    """Three volumes are written as colors from 0 to 1 and as vectors"""
    names = ["first", "second", "third"]
    arrays = np.random.default_rng(2).integers(0, 256, (3, *SHAPE)).astype(np.float64)
    for name, array in zip(names, arrays, strict=True):
        write_array(name, array, session)
    lines = (
        Tools(session=session)
        .r3_out_vtk(
            rgbmaps=names, vectormaps=names, top="top", bottom="bottom", flags=flags
        )
        .text.splitlines()
    )
    # Cells between surfaces are from north to south, others from south to north.
    expected = arrays if flags else arrays[:, :, ::-1]
    expected = expected.reshape(3, -1).T
    np.testing.assert_allclose(
        read_section(lines, "COLOR_SCALARS RGB_Voxel 3", 60),
        expected / 255,
        rtol=0,
        atol=1e-11,
    )
    np.testing.assert_array_equal(
        read_section(lines, "VECTORS Vector_Data float", 60), expected
    )
