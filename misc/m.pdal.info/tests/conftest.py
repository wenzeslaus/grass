# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Fixtures for m.pdal.info tests"""

import os
import pathlib
import shutil
import struct
import subprocess

import pytest

import grass.script as gs

# LAS files with the same 10 points in two CRSs
DATA = pathlib.Path(__file__).parent / "data"

# Positions of fields in the LAS file header
SOFTWARE_ID_OFFSET = 58
VLR_COUNT_OFFSET = 100
EXTENT_OFFSET = 179  # Maximum and minimum of X, then Y, then Z


def skip_without_tool(session):
    if shutil.which("m.pdal.info", path=session.env["PATH"]) is None:
        pytest.skip("m.pdal.info not available (GRASS built without PDAL)")


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Active session in a project with EPSG:3358"""
    project = tmp_path_factory.mktemp("m_pdal_info") / "epsg_3358"
    gs.create_project(project, epsg="3358")
    with gs.setup.init(project, env=os.environ.copy()) as session:
        skip_without_tool(session)
        yield session


@pytest.fixture(scope="module")
def xy_session(tmp_path_factory):
    """Active session in a project without a CRS"""
    project = tmp_path_factory.mktemp("m_pdal_info") / "xy"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        skip_without_tool(session)
        yield session


@pytest.fixture(scope="module")
def ll_session(tmp_path_factory):
    """Active session in a project with EPSG:4326"""
    project = tmp_path_factory.mktemp("m_pdal_info") / "epsg_4326"
    gs.create_project(project, epsg="4326")
    with gs.setup.init(project, env=os.environ.copy()) as session:
        skip_without_tool(session)
        yield session


@pytest.fixture(scope="session")
def las_3358():
    """LAS file with 10 points in EPSG:3358"""
    return DATA / "points_3358.las"


@pytest.fixture(scope="session")
def las_6346():
    """LAS file with 10 points in EPSG:6346"""
    return DATA / "points_6346.las"


def patch_file(source, target, offset, data):
    content = bytearray(source.read_bytes())
    content[offset : offset + len(data)] = data
    target.write_bytes(content)
    return target


@pytest.fixture
def las_without_crs(las_3358, tmp_path):
    """LAS file with no variable length records which is where the CRS is stored"""
    return patch_file(
        las_3358, tmp_path / "no_crs.las", VLR_COUNT_OFFSET, struct.pack("<I", 0)
    )


@pytest.fixture
def las_with_wrong_header(las_3358, tmp_path):
    """LAS file with X maximum in the header not matching the points"""
    return patch_file(
        las_3358,
        tmp_path / "wrong_header.las",
        EXTENT_OFFSET,
        struct.pack("<d", 640000),
    )


@pytest.fixture
def las_not_reprojectable(las_6346, tmp_path):
    """LAS file with east side of the extent far outside of the UTM projection"""
    return patch_file(
        las_6346,
        tmp_path / "not_reprojectable.las",
        EXTENT_OFFSET,
        struct.pack("<d", 1e8),
    )


@pytest.fixture
def las_wide(las_6346, tmp_path):
    """LAS file with 600 km wide extent in UTM symmetrical around central meridian"""
    return patch_file(
        las_6346,
        tmp_path / "wide.las",
        EXTENT_OFFSET,
        struct.pack("<4d", 800000, 200000, 4000000, 3900000),
    )


@pytest.fixture
def las_with_invalid_text(las_3358, tmp_path):
    """LAS file with bytes which are not UTF-8 text in the header"""
    return patch_file(
        las_3358, tmp_path / "invalid_text.las", SOFTWARE_ID_OFFSET, b"\xff\xfe\xff"
    )


@pytest.fixture
def text_file(tmp_path):
    """Text file with 3 points"""
    path = tmp_path / "points.csv"
    path.write_text("X,Y,Z,Intensity\n1.5,20,-3,10\n4,25.25,7,20\n2,22,0.5,30\n")
    return path


@pytest.fixture
def translate(tmp_path):
    """Function converting a file to another format using the pdal program"""
    if shutil.which("pdal") is None:
        pytest.skip("pdal command line tool not available")

    def run_pdal_translate(source, name, *options):
        target = tmp_path / name
        result = subprocess.run(
            ["pdal", "translate", "-i", str(source), "-o", str(target), *options],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            pytest.skip(f"pdal cannot create {name}: {result.stderr}")
        return target

    return run_pdal_translate
