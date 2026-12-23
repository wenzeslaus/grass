# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Fixtures for v.out.pdal tests"""

import csv
import io
import json
import os
import shutil
import subprocess

import pytest

import grass.script as gs
from grass.tools import Tools, ToolError

# Columns are x, y, z, category, return number, number of returns, class,
# color, and red, green, and blue.
POINTS = """\
634000.123|4220000.45|10.5|1|1|1|2|10:20:30|10|20|30
634010.5|4220010|20.25|2|2|3|5|1:2:3|1|2|3
634020|4220020|30|3|3|3|200|255:0:128|255|0|128
"""

# The first point has category 1 in layer 1 and category 300 in layer 2.
# The second point has only category 2 in layer 1.
POINTS_WITH_LAYERS = """\
P 1 2
1 2 3
1 1
2 300
P 1 1
4 5 6
1 2
"""


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Active session in a project with a 3D and a 2D map with points"""
    project = tmp_path_factory.mktemp("v_out_pdal_project") / "test"
    gs.create_project(project, epsg="3358")
    with gs.setup.init(project, env=os.environ.copy()) as session:
        if shutil.which("v.out.pdal", path=session.env["PATH"]) is None:
            pytest.skip("v.out.pdal not available (GRASS built without PDAL)")
        tools = Tools(session=session)
        tools.v_in_ascii(
            input=io.StringIO(POINTS),
            output="points",
            flags="z",
            x=1,
            y=2,
            z=3,
            cat=4,
            columns=(
                "x double precision, y double precision, z double precision, "
                "cat integer, return_n integer, n_returns integer, class integer, "
                "rgb text, red integer, green integer, blue integer"
            ),
        )
        tools.v_in_ascii(
            input=io.StringIO("634000|4220000\n"), output="points_2d", format="point"
        )
        tools.v_in_ascii(
            input=io.StringIO(POINTS_WITH_LAYERS),
            output="points_with_layers",
            format="standard",
            flags="nz",
        )
        yield session


@pytest.fixture(scope="module")
def copc_support(session, tmp_path_factory):
    """Skip when the PDAL library used by the tool cannot write COPC files"""
    output = tmp_path_factory.mktemp("copc") / "points.copc.laz"
    try:
        Tools(session=session).v_out_pdal(input="points", output=output)
    except ToolError as error:
        if "does not provide writers.copc" in " ".join(str(error).split()):
            pytest.skip("PDAL does not support writing COPC")
        raise


@pytest.fixture
def extension(request):
    """File extension from the test parameters, skips COPC if not supported"""
    if request.param == "copc.laz":
        request.getfixturevalue("copc_support")
    return request.param


@pytest.fixture(scope="module")
def pdal():
    """Path to the PDAL command line tool, which reads the files without GRASS"""
    path = shutil.which("pdal")
    if path is None:
        pytest.skip("pdal command line tool not available")
    return path


@pytest.fixture
def read_points(pdal, tmp_path):
    """Function returning points in a file as dictionaries with numbers"""

    def read(filename):
        csv_file = tmp_path / "read_points.csv"
        subprocess.run(
            [pdal, "translate", filename, csv_file, "--writers.text.precision=4"],
            check=True,
            capture_output=True,
        )
        with csv_file.open() as file:
            return [
                {key: float(value) for key, value in row.items()}
                for row in csv.DictReader(file)
            ]

    return read


@pytest.fixture
def read_metadata(pdal):
    """Function returning metadata from the header of a file"""

    def read(filename):
        result = subprocess.run(
            [pdal, "info", "--metadata", filename],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(result.stdout)["metadata"]

    return read
