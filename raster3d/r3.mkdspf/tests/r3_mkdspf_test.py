# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test r3.mkdspf in computational regions which differ from the input map"""

import hashlib
import os
import struct
from pathlib import Path

import pytest

import grass.script as gs
from grass.tools import Tools

MAP_REGION = {"n": 70, "s": 0, "e": 80, "w": 0, "t": 50, "b": 0, "res3": 10}


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Session in a new XY project with a map called volume (scope: module)"""
    project = tmp_path_factory.mktemp("r3_mkdspf") / "xy_test"
    gs.create_project(project)
    with gs.setup.init(project, env=os.environ.copy()) as session:
        tools = Tools(session=session)
        tools.g_region(**MAP_REGION)
        # The pattern repeats, so all tested regions have the same range of values.
        # The display file contains the range of the whole map.
        tools.r3_mapcalc(
            expression="volume = float((col() + 2 * row()^2 + 3 * depth()) % 7)"
        )
        yield session


def display_file(session, name):
    """Create a display file for the 3D raster map and get its content"""
    Tools(session=session, overwrite=True).r3_mkdspf(
        input=name, dspf="surfaces", levels=[1.5, 4.5]
    )
    names = gs.gisenv(env=session.env)
    mapset = Path(names["GISDBASE"], names["LOCATION_NAME"], names["MAPSET"])
    return (mapset / "grid3" / name / "dsp" / "surfaces").read_bytes()


def test_same_region(session):
    """The surfaces for a region which matches the map do not change

    The map is not symmetric, so this detects also a changed orientation. The
    checksum is that of the current output, not of an independent result.
    """
    Tools(session=session).g_region(**MAP_REGION)
    # The header with two levels ends with two offsets of the platform-dependent
    # type long.
    header_size = 46 + 2 * struct.calcsize("l")
    data = display_file(session, "volume")[header_size:]
    assert (
        hashlib.sha256(data).hexdigest()
        == "8436baf27055417bef6c32387ecb1157569bc40a57f1e66467b50b78d3431d27"
    )


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"w": 20, "n": 50, "b": 10}, id="subset"),
        pytest.param({"w": 20, "e": 60, "s": 20, "res3": 5}, id="finer"),
        pytest.param({"n": 60, "t": 40, "res3": 20}, id="coarser"),
    ],
)
def test_region(session, changes):
    """Surfaces are the same as for a map which was resampled to the region before

    Both maps are read in the same way, so this does not test the orientation.
    """
    tools = Tools(session=session, overwrite=True)
    tools.g_region(**(MAP_REGION | changes))
    tools.r3_mapcalc(expression="resampled = volume")
    assert tools.r3_info(map="volume", flags="r").text == (
        tools.r3_info(map="resampled", flags="r").text
    )
    assert display_file(session, "volume") == display_file(session, "resampled")
