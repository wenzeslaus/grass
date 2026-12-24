# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Tests of the input_srs option of r.in.pdal

The project is in EPSG:3358 and reprojected points are in EPSG:3747. Both use
the same datum, so the results do not depend on datum transformation grids.
Expected coordinates were computed with cs2cs EPSG:3747 EPSG:3358 (PROJ 9).
"""

import os
import pathlib
import struct

import pytest

import grass.script as gs
from grass.tools import ToolError, Tools

DATA = pathlib.Path(__file__).parent.parent / "testsuite" / "data"

PROJECT_SRS = "EPSG:3358"
UTM_SRS = "EPSG:3747"

# Points as x, y, z
PROJECT_POINTS = [
    (637500.55, 222000.15, 100),
    (637503.25, 222004.75, 101),
    (637507.85, 222002.45, 102),
]
# The same points in UTM
UTM_POINTS = [
    (708729.3297, 3958771.2897, 100),
    (708731.9357, 3958775.9449, 101),
    (708736.5828, 3958773.7389, 102),
]
# The first and fourth point from points_6346.las as if the file coordinates
# were in EPSG:3747 and reprojected to the project
LAS_POINTS = [(637509.7730, 222000.7818, 100), (637499.7751, 222004.7861, 103)]
# Extent of points_6346.las reprojected in the same way (from its corners)
LAS_EXTENT = {"n": 222012.8826, "s": 222000.7434, "e": 637511.8954, "w": 637499.6974}
# Extent of points_6346.las as stored in the file
LAS_RAW_EXTENT = {"n": 3958784.01, "s": 3958772.11, "e": 708740.42, "w": 708728.46}

LAS_VLR_COUNT_OFFSET = 100

COORDINATE_TOLERANCE = 0.01  # meters


def write_text_file(path, points):
    lines = ["X,Y,Z", *(f"{x},{y},{z}" for x, y, z in points)]
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        file.write("\n".join(lines) + "\n")
    return path


@pytest.fixture
def project_text_file(tmp_path):
    """Text file with coordinates in the CRS of the project"""
    return write_text_file(tmp_path / "project.csv", PROJECT_POINTS)


@pytest.fixture
def utm_text_file(tmp_path):
    """Text file with coordinates in UTM"""
    return write_text_file(tmp_path / "utm.csv", UTM_POINTS)


@pytest.fixture
def las_with_wrong_crs(tmp_path):
    """LAS file with UTM coordinates and with CRS of the project in metadata"""
    content = (DATA / "points_6346.las").read_bytes()
    # GeoTIFF key for a projected CRS and its value
    key = struct.pack("<4H", 3072, 0, 1, 6346)
    assert content.count(key) == 1
    path = tmp_path / "wrong_crs.las"
    path.write_bytes(content.replace(key, struct.pack("<4H", 3072, 0, 1, 3358)))
    return path


@pytest.fixture
def las_without_crs(tmp_path):
    """LAS file with UTM coordinates and without variable length records"""
    content = bytearray((DATA / "points_6346.las").read_bytes())
    struct.pack_into("<I", content, LAS_VLR_COUNT_OFFSET, 0)
    path = tmp_path / "no_crs.las"
    path.write_bytes(content)
    return path


def assert_points_imported(tools, points, **kwargs):
    """Check that each point is close to its expected coordinates"""
    distance = COORDINATE_TOLERANCE
    for x, y, z in points:
        # One cell with the expected coordinates in its center
        tools.g_region(
            n=y + distance,
            s=y - distance,
            e=x + distance,
            w=x - distance,
            res=2 * distance,
        )
        tools.r_in_pdal(**kwargs, output="point", method="mean", overwrite=True)
        stats = tools.r_univar(map="point", format="json")
        assert stats["n"] == 1
        assert stats["mean"] == pytest.approx(z)


def print_extent(tools, **kwargs):
    """Get horizontal extent printed by the -g flag"""
    text = tools.r_in_pdal(**kwargs, flags="g").text
    extent = dict(item.split("=") for item in text.split())
    return {key: float(extent[key]) for key in "nsew"}


def test_text_without_crs(session, project_text_file):
    """Missing CRS is an error when input_srs is not used"""
    with pytest.raises(ToolError, match="undefined projection"):
        Tools(session=session).r_in_pdal(
            input=project_text_file, output="no_crs", method="n"
        )


def test_text_in_project_crs(session, project_text_file):
    """Coordinates are not changed when input_srs is the CRS of the project"""
    assert_points_imported(
        Tools(session=session),
        PROJECT_POINTS,
        input=project_text_file,
        input_srs=PROJECT_SRS,
    )


def test_text_reprojected(session, utm_text_file):
    """Points are reprojected from input_srs to the CRS of the project"""
    assert_points_imported(
        Tools(session=session), PROJECT_POINTS, input=utm_text_file, input_srs=UTM_SRS
    )


def test_wrong_crs_in_metadata(session, las_with_wrong_crs):
    """input_srs is used instead of the CRS in the file

    The CRS in the file matches the project, so the points would not be
    reprojected based on the file only.
    """
    assert_points_imported(
        Tools(session=session), LAS_POINTS, input=las_with_wrong_crs, input_srs=UTM_SRS
    )


def test_multiple_files(session, tmp_path, utm_text_file, las_with_wrong_crs):
    """input_srs is used for all files regardless of their metadata"""
    file_list = tmp_path / "list.txt"
    with open(file_list, "w", encoding="utf-8", newline="\n") as file:
        file.write(f"{utm_text_file}\n{las_with_wrong_crs}\n")
    assert_points_imported(
        Tools(session=session),
        [*PROJECT_POINTS, *LAS_POINTS],
        file=file_list,
        input_srs=UTM_SRS,
    )


@pytest.mark.parametrize("las_fixture", ["las_with_wrong_crs", "las_without_crs"])
def test_extent(session, request, las_fixture):
    """Extent is reprojected from input_srs with a wrong and a missing CRS"""
    path = request.getfixturevalue(las_fixture)
    tools = Tools(session=session)
    extent = print_extent(tools, input=path, input_srs=UTM_SRS)
    assert extent == pytest.approx(LAS_EXTENT, abs=COORDINATE_TOLERANCE)


def test_extent_in_project_crs(session):
    """Extent is not reprojected when input_srs is the CRS of the project"""
    extent = print_extent(
        Tools(session=session), input=DATA / "points_6346.las", input_srs=PROJECT_SRS
    )
    assert extent == pytest.approx(LAS_RAW_EXTENT, abs=COORDINATE_TOLERANCE)


def test_region_from_extent(session, las_without_crs):
    """The -e flag uses the reprojected extent and all points are imported"""
    tools = Tools(session=session)
    tools.r_in_pdal(
        input=las_without_crs,
        input_srs=UTM_SRS,
        output="extent",
        method="n",
        resolution=1,
        flags="e",
    )
    tools.g_region(raster="extent")
    assert tools.r_univar(map="extent", format="json")["sum"] == 10


@pytest.mark.parametrize("input_srs", [UTM_SRS, "unknown"])
def test_override_ignores_input_srs(session, las_without_crs, input_srs):
    """With the -o flag, coordinates are used as they are and any value is ignored"""
    tools = Tools(session=session)
    tools.g_region(n=3958785, s=3958772, e=708741, w=708728, res=1)
    tools.r_in_pdal(
        input=las_without_crs,
        input_srs=input_srs,
        output="override",
        method="n",
        flags="o",
        overwrite=True,
    )
    assert tools.r_univar(map="override", format="json")["sum"] == 10


@pytest.mark.parametrize("input_srs", ["unknown", 'PROJCS["incomplete'])
def test_invalid_input_srs(session, project_text_file, input_srs):
    """input_srs which is not a CRS is an error, also when it looks like WKT"""
    with pytest.raises(ToolError, match="Invalid input_srs"):
        Tools(session=session).r_in_pdal(
            input=project_text_file, input_srs=input_srs, output="invalid", method="n"
        )


def test_project_without_crs(session, tmp_path, project_text_file):
    """Reprojection to a project without a CRS is an error"""
    project = tmp_path / "xy"
    gs.create_project(project)
    with (
        gs.setup.init(project, env=os.environ.copy()) as xy_session,
        pytest.raises(ToolError, match="project has no CRS"),
    ):
        Tools(session=xy_session).r_in_pdal(
            input=project_text_file, input_srs=PROJECT_SRS, output="xy", method="n"
        )
