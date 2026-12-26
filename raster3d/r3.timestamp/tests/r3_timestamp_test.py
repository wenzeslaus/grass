# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test r3.timestamp"""

import os

import pytest

import grass.script as gs
from grass.tools import ToolError, Tools


@pytest.fixture
def tools(tmp_path):
    """Tools in a new project with a 3D raster called volume"""
    project = tmp_path / "xy_test"
    gs.create_project(project)
    with (
        gs.setup.init(project, env=os.environ.copy()) as session,
        Tools(session=session) as tools,
    ):
        tools.g_region(n=2, s=0, e=2, w=0, t=2, b=0, res=1, res3=1)
        tools.r3_mapcalc(expression="volume = 1.0")
        yield tools


@pytest.mark.parametrize(
    ("date", "expected"),
    [
        ("15 jan 1994", "15 Jan 1994"),
        ("15 jan 1994 10:20:30", "15 Jan 1994 10:20:30"),
        (
            "15 jan 1994 10:20:30/16 feb 1995 01:02:03",
            "15 Jan 1994 10:20:30 / 16 Feb 1995 01:02:03",
        ),
        ("5 days", "5 days"),
    ],
)
def test_set_and_print(tools, date, expected):
    """Timestamp is stored and printed"""
    tools.r3_timestamp(map="volume", date=date)
    assert tools.r3_timestamp(map="volume").text == expected


def test_remove(tools):
    """Removed timestamp cannot be printed"""
    tools.r3_timestamp(map="volume", date="15 jan 1994")
    tools.r3_timestamp(map="volume", date="none")
    with pytest.raises(ToolError):
        tools.r3_timestamp(map="volume")


def test_invalid(tools):
    """Invalid timestamp is an error and does not change the current one"""
    tools.r3_timestamp(map="volume", date="15 jan 1994")
    with pytest.raises(ToolError, match="Timestamp format is invalid"):
        tools.r3_timestamp(map="volume", date="yesterday")
    assert tools.r3_timestamp(map="volume").text == "15 Jan 1994"
