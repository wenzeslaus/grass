# SPDX-FileCopyrightText: 2026 GRASS Development Team
# SPDX-License-Identifier: GPL-2.0-or-later

"""Test writing rows of cells of 3D raster maps"""

import os

import pytest

import grass.script as gs
from grass.tools import Tools


@pytest.fixture
def tools(tmp_path):
    """Tools in an XY project (scope: function)"""
    project = tmp_path / "xy_test"
    gs.create_project(project)
    with (
        gs.setup.init(project, env=os.environ.copy()) as session,
        Tools(session=session) as tools,
    ):
        yield tools


def test_put_row(tools):
    """Maps written by rows have the values, nulls, and range of the rows

    The types and the sizes of tiles and caches which matter cannot be set in
    tools, so this is tested in C.
    """
    tools.run("test.raster3d.lib", unit="putrow")
