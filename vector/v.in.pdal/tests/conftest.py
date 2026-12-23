"""Fixtures for v.in.pdal tests

SPDX-FileCopyrightText: 2015 Vaclav Petras
SPDX-FileCopyrightText: GRASS Development Team
SPDX-License-Identifier: GPL-2.0-or-later
"""

import os
import shutil
from pathlib import Path

import pytest

import grass.script as gs

# Source of data/points.las (X, Y, Z, ReturnNumber, NumberOfReturns,
# Classification), converted with:
# pdal translate -i points.csv -o points.las -r text -w las
#   --writers.las.minor_version=2 --writers.las.dataformat_id=0
#   --writers.las.a_srs=EPSG:3358
POINTS = """\
17.47,18.67,143,1,1,2
20.94,17.45,125,1,1,2
18.90,14.18,130,1,1,3
15.92,10.67,126,1,1,3
21.27,11.04,128,1,2,3
22.24,13.90,123,2,2,3
23.80,17.12,151,1,2,3
17.22,16.35,124,2,2,4
17.14,14.10,134,1,3,4
19.88,11.82,146,2,3,4
18.49,11.49,140.6,2,3,4
21.27,15.73,147,3,3,5
21.18,19.33,138,1,3,5
23.92,18.84,144,2,3,5
23.51,13.65,143,3,3,5
23.55,11.33,123,1,4,5
18.41,14.52,140.4,2,4,5
22.14,17.23,147,3,4,5
21.41,11.05,132,4,4,5
"""


@pytest.fixture(scope="module")
def points():
    """Rows of data/points.las as tuples of numbers"""
    return [
        tuple(float(value) for value in line.split(",")) for line in POINTS.splitlines()
    ]


@pytest.fixture(scope="module")
def las_file():
    """Path to a LAS file with 19 points in EPSG:3358"""
    return Path(__file__).parent / "data" / "points.las"


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Active session in a project with the CRS of the test data"""
    tmp_path = tmp_path_factory.mktemp("v_in_pdal_project")
    project = tmp_path / "test"
    gs.create_project(project, epsg="3358")
    with gs.setup.init(project, env=os.environ.copy()) as session:
        if shutil.which("v.in.pdal", path=session.env["PATH"]) is None:
            pytest.skip("v.in.pdal not available (GRASS built without PDAL)")
        yield session
