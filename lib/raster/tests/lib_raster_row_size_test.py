# SPDX-FileCopyrightText: 2026 Vaclav Petras
# SPDX-FileCopyrightText: GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test reading of compressed rows which do not have the expected size"""

import os
import shutil

import pytest

import grass.script as gs
from grass.lib.gis import G_check_compressor, G_compressor_number
from grass.tools import ToolError, Tools

COMPRESSORS = [
    pytest.param(
        name,
        marks=pytest.mark.skipif(
            G_check_compressor(G_compressor_number(name.encode())) != 1,
            reason=f"no {name} support",
        ),
    )
    for name in ["ZLIB", "LZ4", "BZIP2", "ZSTD"]
]


@pytest.fixture(scope="module")
def project_session(tmp_path_factory):
    """Session in a new XY project (scope: module)"""
    project = tmp_path_factory.mktemp("row_size") / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        yield project, session


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("col()", "Error uncompressing raster data"),
        ("float(col())", r"got 4000\s+bytes,\s+expected 4004"),
        ("double(col())", r"got 8000\s+bytes,\s+expected 8008"),
    ],
)
@pytest.mark.parametrize("compressor", COMPRESSORS)
def test_short_row(project_session, compressor, expression, message):
    """Row with fewer values than the header says is an error"""
    project, session = project_session
    tools = Tools(env={**session.env, "GRASS_COMPRESSOR": compressor}, overwrite=True)
    # Rows need to be long enough to be compressed.
    tools.g_region(rows=2, cols=1000)
    tools.r_mapcalc(expression=f"short = {expression}")
    assert tools.r_univar(map="short", format="json")["n"] == 2000
    header = project / "PERMANENT/cellhd/short"
    text = header.read_text()
    assert text.count("1000\n") == 1
    header.write_text(text.replace("1000\n", "1001\n"))
    # One thread, so that the message is from this row.
    with pytest.raises(ToolError, match=message):
        tools.r_univar(map="short", nprocs=1)


def test_short_null_row(project_session):
    """Row of the null file with fewer cells than the raster has is an error"""
    project, session = project_session
    tools = Tools(session=session, overwrite=True)
    for name, cols in (("narrow", 1000), ("wide", 2000)):
        tools.g_region(rows=2, cols=cols)
        tools.r_mapcalc(expression=f"{name} = if(col() < 500, null(), 1)")
    assert tools.r_univar(map="wide", format="json")["n"] == 2 * 1501
    directory = project / "PERMANENT/cell_misc"
    shutil.copy(directory / "narrow/nullcmpr", directory / "wide/nullcmpr")
    with pytest.raises(ToolError, match="Error uncompressing null data"):
        tools.r_univar(map="wide", nprocs=1)
