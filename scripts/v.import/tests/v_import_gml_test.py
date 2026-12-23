# Copyright (C) 2026 by the GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Tests of v.import with GML files"""

import io
import os

import pytest

import grass.script as gs
from grass.tools import Tools

# Points in NAD83(HARN) (EPSG:4152) as longitude and latitude, keyed by their
# order in the file
GEOGRAPHIC_CRS = "4152"
POINTS = {1: (-78.66, 35.73), 2: (-78.67, 35.74), 3: (-78.68, 35.75)}
# The same points in NAD83(HARN) / North Carolina (EPSG:3358) in meters,
# computed with cs2cs from PROJ. The CRSs have the same datum, so the
# coordinates do not depend on the choice of a datum transformation.
PROJECTED_CRS = "3358"
PROJECTED_POINTS = {
    1: (640358.118, 219697.206),
    2: (639449.819, 220803.586),
    3: (638541.743, 221910.062),
}


@pytest.fixture(scope="module")
def gml_file(tmp_path_factory):
    """GML file with points in EPSG:4152 (scope: module)"""
    tmp_path = tmp_path_factory.mktemp("v_import_gml")
    project = tmp_path / "geographic"
    gs.create_project(project, epsg=GEOGRAPHIC_CRS)
    gml = tmp_path / "points.gml"
    points = "\n".join(f"{x}|{y}" for x, y in POINTS.values())
    with (
        gs.setup.init(project, env=os.environ.copy()) as session,
        Tools(session=session) as tools,
    ):
        tools.v_in_ascii(input=io.StringIO(points), output="points")
        tools.v_out_ogr(input="points", output=str(gml), format="GML")
    return gml


def import_points(tmp_path, epsg, gml):
    """Import the GML file with v.import into a new project

    Returns the coordinates by category.
    """
    project = tmp_path / "project"
    gs.create_project(project, epsg=epsg)
    with (
        gs.setup.init(project, env=os.environ.copy()) as session,
        Tools(session=session) as tools,
    ):
        tools.v_import(input=str(gml), output="imported")
        text = tools.v_out_ascii(input="imported", separator="comma").text
    coordinates = {}
    for line in text.splitlines():
        x, y, cat = line.split(",")
        coordinates[int(cat)] = (float(x), float(y))
    return coordinates


def test_gml_with_reprojection(tmp_path, gml_file):
    """GML in a CRS other than the project CRS is reprojected on import"""
    coordinates = import_points(tmp_path, PROJECTED_CRS, gml_file)
    assert coordinates.keys() == PROJECTED_POINTS.keys()
    for cat, expected in PROJECTED_POINTS.items():
        assert coordinates[cat] == pytest.approx(expected, abs=0.01)


def test_gml_in_project_crs(tmp_path, gml_file):
    """GML in the project CRS is imported with unchanged coordinates"""
    coordinates = import_points(tmp_path, GEOGRAPHIC_CRS, gml_file)
    assert coordinates.keys() == POINTS.keys()
    for cat, expected in POINTS.items():
        assert coordinates[cat] == pytest.approx(expected, abs=1e-6)
