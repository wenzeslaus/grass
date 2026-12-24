# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test r3.support"""

import os
from pathlib import Path

import numpy as np
import pytest

import grass.script as gs
import grass.script.array as garray
from grass.tools import Tools


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session in a new XY project (scope: module)"""
    project = tmp_path_factory.mktemp("r3_support") / "xy_test"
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


def read_array(name, session):
    """Read a 3D raster as an array of doubles with NaN for null"""
    return np.array(garray.array3d(name, null="nan", dtype=np.float64, env=session.env))


@pytest.fixture
def volume(session):
    """Array with nulls written as volume"""
    array = np.arange(60, dtype=np.float64).reshape(3, 4, 5)
    array[1, 2, 3] = np.nan
    write_array("volume", array, session)
    return array


def test_units(session, volume):
    """Units are changed and the values stay the same"""
    tools = Tools(session=session)
    tools.r3_support(map="volume", unit="mg", vunit="meters")
    info = tools.r3_info(map="volume", flags="g").keyval
    assert info["units"].strip('"') == "mg"
    assert info["vertical_units"].strip('"') == "meters"
    np.testing.assert_array_equal(read_array("volume", session), volume)


def test_metadata(session, volume):
    """Title, sources, and description are in the output of r3.info"""
    tools = Tools(session=session)
    tools.r3_support(
        map="volume",
        title="Test title",
        source1="First source",
        source2="Second source",
        description="Test description",
    )
    text = tools.r3_info(map="volume").text
    for value in ("Test title", "First source", "Second source", "Test description"):
        assert value in text


def test_history(session, volume, tmp_path):
    """History is appended, saved, and replaced by the content of a file"""
    tools = Tools(session=session, overwrite=True)
    saved = tmp_path / "saved.txt"
    tools.r3_support(map="volume", history="Appended line")
    tools.r3_support(map="volume", savehistory=saved)
    assert saved.read_text().splitlines()[-1] == "Appended line"
    replacement = tmp_path / "replacement.txt"
    replacement.write_text("Line one\nLine two\n")
    tools.r3_support(map="volume", loadhistory=replacement)
    tools.r3_support(map="volume", savehistory=saved)
    assert saved.read_text() == replacement.read_text()


def test_categories(session, volume):
    """Category table is copied from another 3D raster

    The table is written and read as a file because no tool sets or prints
    categories of 3D rasters.
    """
    write_array("source", volume, session)
    gisenv = gs.gisenv(env=session.env)
    maps = Path(gisenv["GISDBASE"], gisenv["LOCATION_NAME"], gisenv["MAPSET"], "grid3")
    categories = "# 2 categories\nTitle\n\n0.00 0.00 0.00 0.00\n1:low\n2:high\n"
    (maps / "source" / "cats").write_text(categories)
    Tools(session=session).r3_support(map="volume", raster="source")
    copied = (maps / "volume" / "cats").read_text().splitlines()
    assert "Title" in copied
    assert copied[-2:] == ["1:low", "2:high"]
